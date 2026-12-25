"""Tests for a batch that ends early: a Ctrl-C, or a reader of the JSON that goes away."""

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch
lazy from pathlib import Path

import pytest
from loguru import logger
from pipeline_helpers import (
    _FAKE_AGENT,
    _ctx,
    _outcomes_of_a_batch,
    _real_process_photo,
    _session_plan,
)

from photo_tagger.errors import BatchError
from photo_tagger.pacing import Pacer, PacingPlan
from photo_tagger.pipeline import BatchTotals, ImageOutcome, ProcessingOptions, run_batch
from photo_tagger.pipeline.context import BatchContext
from photo_tagger.pipeline.passes import _drain_after_stop
from photo_tagger.vocabulary.sessions import SessionPlan


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


def test_run_batch_still_reports_on_ctrl_c_during_the_retry_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A Ctrl-C during the pre-retry pause still emits a BatchTotals, like one mid-pass does.

    Regression test: the sleep before the retry pass sat outside any KeyboardInterrupt handling,
    unlike the passes on either side of it, so this exact window could propagate the interrupt
    straight out of run_batch, skipping on_complete and the summary file entirely.
    """

    def interrupted_sleep(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("photo_tagger.pipeline.batch.time.sleep", interrupted_sleep)
    image = tmp_path / "img.cr3"
    image.write_text("x")

    received: list[Any] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", return_value=False),
        pytest.raises(BatchError),
    ):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received.append,
            retry_delay=5.0,
        )

    assert len(received) == 1
    totals = received[0]
    assert totals.failed_files == [str(image)]
    assert totals.retry_successes == 0


def test_a_photo_that_failed_before_a_ctrl_c_is_still_reported(tmp_path: Path) -> None:
    """
    The retry pass it waited for never comes.

    A photo the run never tried has no report.
    """
    failed, _in_flight, _queued = images = [tmp_path / f"{i}.cr3" for i in range(3)]

    outcomes = _outcomes_of_a_batch(images, [RuntimeError("no answer"), KeyboardInterrupt])

    assert [(o.file, o.success, o.error) for o in outcomes] == [(failed, False, "no answer")]


def test_a_ctrl_c_in_the_retry_pause_reports_the_failed_photo_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The photo has its first failure to report, and no retry."""
    monkeypatch.setattr(
        "photo_tagger.pipeline.batch.time.sleep",
        MagicMock(side_effect=KeyboardInterrupt),
    )

    outcomes = _outcomes_of_a_batch(
        [tmp_path / "a.cr3"],
        [RuntimeError("no answer")],
        retry_delay=5.0,
    )

    assert [(o.success, o.retry, o.error) for o in outcomes] == [(False, False, "no answer")]


def test_a_ctrl_c_in_the_retry_pass_reports_each_failed_photo_once(tmp_path: Path) -> None:
    """One was tried again and one was not: each has one report."""
    retried, waiting = images = [tmp_path / "a.cr3", tmp_path / "b.cr3"]
    error = RuntimeError("no answer")

    outcomes = _outcomes_of_a_batch(
        images,
        [error, error, error, KeyboardInterrupt],
        retry_delay=0,
    )

    assert [(o.file, o.success, o.retry) for o in outcomes] == [
        (retried, False, True),
        (waiting, False, False),
    ]


def test_run_batch_serial_handles_keyboard_interrupt(tmp_path: Path) -> None:
    """Ctrl-C in the serial path stops scheduling and lands remaining files in failed."""
    files = [tmp_path / f"img{i}.cr3" for i in range(3)]
    for f in files:
        f.write_text("x")

    call_count = {"n": 0}
    interrupt_after = 1

    def fake_process_photo(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401
        call_count["n"] += 1
        if call_count["n"] > interrupt_after:
            raise KeyboardInterrupt
        return True

    received_totals: list[Any] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=fake_process_photo),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received_totals.append,
        )

    totals = received_totals[0]
    assert totals.success == interrupt_after
    # The two photos after the first should appear as failed so a future
    # --skip-from rerun can pick them up. on_complete still fires so a
    # --summary-file is written even when the run was aborted.
    assert len(totals.failed_files) >= 1
    assert totals.interrupted is True


def test_run_batch_concurrent_handles_keyboard_interrupt(tmp_path: Path) -> None:
    """Ctrl-C in the concurrent path cancels futures and lands pending files in failed."""
    files = [tmp_path / f"img{i}.cr3" for i in range(4)]
    for f in files:
        f.write_text("x")

    call_count = {"n": 0}
    interrupt_after = 1

    def fake_process_photo(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401
        call_count["n"] += 1
        if call_count["n"] > interrupt_after:
            raise KeyboardInterrupt
        return True

    received_totals: list[Any] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=fake_process_photo),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received_totals.append,
            workers=2,
        )

    assert len(received_totals) == 1
    totals = received_totals[0]
    # Some files were processed, some should be in failed. The exact split
    # depends on scheduling, but we must see at least one failure and on_complete
    # must have fired so the summary file is written.
    assert len(totals.failed_files) >= 1


def _stopped_batch(images: list[Path], process: Any, **kwargs: Any) -> BatchTotals:  # noqa: ANN401
    """Run a batch that a Ctrl-C stops, and return its totals."""
    for size, image in enumerate(images, start=1):
        image.write_text("x" * size)
    options = ProcessingOptions()
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        pytest.raises(BatchError) as stopped,
    ):
        run_batch(images, agent=_FAKE_AGENT, options=options, retry_delay=0, **kwargs)
    totals = stopped.value.totals
    assert isinstance(totals, BatchTotals)
    assert totals.interrupted
    return totals


def test_a_ctrl_c_tells_the_photos_not_reached_from_the_ones_that_failed(tmp_path: Path) -> None:
    """
    All of them are in failed_files, for a resume.

    Only one was tried and failed.
    """
    images = [tmp_path / f"{i}.cr3" for i in range(5)]
    records: list[Any] = []
    handler = logger.add(lambda message: records.append(message.record), level="INFO")
    try:
        totals = _stopped_batch(images, [True, RuntimeError("no answer"), KeyboardInterrupt])
    finally:
        logger.remove(handler)

    not_reached = [str(path) for path in images[2:]]
    assert totals.failed_files == [str(images[1]), *not_reached]
    assert totals.not_reached == len(not_reached)
    [summary] = [r["extra"] for r in records if r["message"] == "processing_summary"]
    assert (summary["successful"], summary["failed"], summary["not_reached"]) == (1, 1, 3)
    assert summary["initial_failures"] == 1
    [failures] = [r["extra"] for r in records if r["message"] == "files_failed_after_retry"]
    assert failures["files"] == [str(images[1])]


def test_a_ctrl_c_before_any_failure_lists_no_failed_file(tmp_path: Path) -> None:
    """The end of the log was an error with the path of every photo the run had not started."""
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        _stopped_batch([tmp_path / f"{i}.cr3" for i in range(3)], [True, KeyboardInterrupt])
    finally:
        logger.remove(handler)

    assert "files_failed_after_retry" not in messages
    assert "photos_not_reached" in messages


def test_photos_queued_for_a_worker_at_a_ctrl_c_are_not_reached(tmp_path: Path) -> None:
    """A pool cancels what no worker took, and never gets the rest."""
    images = [tmp_path / f"{i}.cr3" for i in range(4)]
    failing = threading.Event()

    class InterruptingPool(ThreadPoolExecutor):
        def submit(self, fn: Any, image: Path, index: str) -> Any:  # type: ignore[override, ty:incompatible-method-override]  # noqa: ANN401
            if image == images[2]:
                failing.wait(timeout=30)
                raise KeyboardInterrupt
            return super().submit(fn, image, index)

    def process(path: Path, *_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        if path == images[0]:
            failing.set()
            return False
        return True

    with patch("photo_tagger.pipeline.passes.ThreadPoolExecutor", InterruptingPool):
        totals = _stopped_batch(images, process, workers=2)

    # The second photo was done or cancelled, as the threads had it. Only the first one failed.
    assert totals.success + totals.not_reached == len(images) - 1
    assert len(totals.failed_files) - totals.not_reached == 1


def test_a_photo_whose_rest_a_ctrl_c_cancelled_is_not_reached(tmp_path: Path) -> None:
    """Its worker comes back with a False that is no failure."""
    pacer = Pacer(PacingPlan(duty_percent=50))
    pacer.cancel()
    images = [tmp_path / f"{i}.cr3" for i in range(3)]

    class InterruptingPool(ThreadPoolExecutor):
        def submit(self, fn: Any, image: Path, index: str) -> Any:  # type: ignore[override, ty:incompatible-method-override]  # noqa: ANN401
            if image == images[-1]:
                raise KeyboardInterrupt
            return super().submit(fn, image, index)

    with patch("photo_tagger.pipeline.passes.ThreadPoolExecutor", InterruptingPool):
        totals = _stopped_batch(images, [], workers=2, pacer=pacer)

    assert totals.not_reached == len(totals.failed_files) == len(images)


def test_a_session_photo_that_was_analyzed_but_not_written_is_not_reached(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Its write was refused no more than the shoot after it was tried."""
    refused, _unwritten, later = images = [tmp_path / f"{i}.cr3" for i in range(3)]
    patched_pipeline["write"].side_effect = [False, KeyboardInterrupt]
    plan = SessionPlan(
        sessions=[images[:2], [later]],
        index_of={**dict.fromkeys(images[:2], 0), later: 1},
    )

    totals = _stopped_batch(images, _real_process_photo, session_plan=plan)

    assert str(refused) in totals.failed_files
    assert len(totals.failed_files) == len(images)
    assert totals.not_reached == len(images) - 1


def test_photos_waiting_for_the_retry_at_a_ctrl_c_did_fail(tmp_path: Path) -> None:
    """The first pass reached them all."""
    error = RuntimeError("no answer")

    totals = _stopped_batch(
        [tmp_path / f"{i}.cr3" for i in range(2)],
        [error, error, KeyboardInterrupt],
    )

    assert totals.initial_failures == len(totals.failed_files) == 2  # noqa: PLR2004 - both photos
    assert totals.not_reached == 0


def test_run_batch_concurrent_interrupt_during_submission(tmp_path: Path) -> None:
    """
    Ctrl-C while futures are still being queued takes the cancel-and-drain path.

    Regression test: submission used to sit outside the KeyboardInterrupt handler, so an early
    Ctrl-C fell through to the blocking shutdown(wait=True) and the batch ground on to the end with
    no summary accounting.
    """
    files = [tmp_path / f"img{i}.cr3" for i in range(4)]
    for f in files:
        f.write_text("x")
    interrupt_after = 2

    class InterruptingPool(ThreadPoolExecutor):
        submissions = 0

        def submit(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            type(self).submissions += 1
            if type(self).submissions > interrupt_after:
                raise KeyboardInterrupt
            return super().submit(*args, **kwargs)

    received_totals: list[Any] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.passes.ThreadPoolExecutor", InterruptingPool),
        patch("photo_tagger.pipeline.photo._process_photo", return_value=True),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received_totals.append,
            workers=2,
        )

    totals = received_totals[0]
    # The two submitted photos settle during the drain; the two never-submitted ones must be
    # reported as failed so a --skip-from rerun picks them up.
    assert totals.success == interrupt_after
    assert len(totals.failed_files) == len(files) - interrupt_after


def test_drain_after_stop_counts_completed_work(tmp_path: Path) -> None:
    """Photos finished during the interrupt drain are successes; cancelled ones stay pending."""
    done_ok: Future[bool] = Future()
    done_ok.set_result(True)
    done_bad: Future[bool] = Future()
    done_bad.set_result(False)
    exploded: Future[bool] = Future()
    exploded.set_exception(RuntimeError("worker blew up"))
    never_started: Future[bool] = Future()
    never_started.cancel()

    notified: list[Path] = []
    ctx = _ctx()
    ctx.on_success = notified.append
    successes, failures, cancelled = _drain_after_stop(
        {
            done_ok: tmp_path / "ok.cr3",
            done_bad: tmp_path / "bad.cr3",
            exploded: tmp_path / "boom.cr3",
            never_started: tmp_path / "pending.cr3",
        },
        ctx,
    )

    assert successes == 1
    assert notified == [tmp_path / "ok.cr3"]
    assert failures == [tmp_path / "bad.cr3", tmp_path / "boom.cr3"]
    assert cancelled == [tmp_path / "pending.cr3"]


def test_run_batch_interrupted_after_every_photo_still_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted batch is an error even with every photo done, so a watch stops on it."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    monkeypatch.setattr("photo_tagger.pipeline.batch.run_pass", lambda *_a, **_k: (1, [], True))

    options = ProcessingOptions()

    with pytest.raises(BatchError) as exc_info:
        run_batch([image], agent=_FAKE_AGENT, options=options)

    assert exc_info.value.args[0].interrupted


def test_run_batch_concurrent_interrupt_cancels_the_pacer(tmp_path: Path) -> None:
    """
    Ctrl-C wakes every worker asleep in a rest.

    Without this the drain that follows the interrupt would wait out the whole rest, which can be
    minutes, before the run could report and exit.
    """
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for f in files:
        f.write_text("x")
    pacer = Pacer(PacingPlan(duty_percent=50))
    options = ProcessingOptions()

    class InterruptingPool(ThreadPoolExecutor):
        def submit(self, *_args: Any, **_kwargs: Any) -> Any:  # noqa: ANN401 - pool signature.
            raise KeyboardInterrupt

    with (
        patch("photo_tagger.pipeline.passes.ThreadPoolExecutor", InterruptingPool),
        patch("photo_tagger.pipeline.photo._process_photo", return_value=True),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            workers=2,
            pacer=pacer,
        )

    assert pacer.wait_before_next() is False


def test_a_ctrl_c_in_the_retry_pass_marks_the_batch_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watch stops on an interrupted batch, so the retry pass must report its Ctrl-C too."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    passes = iter([(0, [image], False), (0, [image], True)])
    monkeypatch.setattr("photo_tagger.pipeline.batch.run_pass", lambda *_a, **_k: next(passes))

    options = ProcessingOptions()

    with pytest.raises(BatchError) as exc_info:
        run_batch([image], agent=_FAKE_AGENT, options=options, retry_delay=0)

    assert exc_info.value.args[0].interrupted


@pytest.mark.parametrize("by_session", [False, True])
@pytest.mark.parametrize("workers", [1, 3])
def test_a_reader_of_the_json_that_goes_away_stops_the_batch_with_its_books_done(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    *,
    workers: int,
    by_session: bool,
) -> None:
    """
    A closed pipe left run_batch at once: no totals, and written photos missing from the skip list.

    Tagging still stops, but every photo written by then counts as done.
    """
    images = [tmp_path / f"img_{i:02}.jpg" for i in range(20)]
    for size, image in enumerate(images, start=1):
        image.write_text("x" * size)
    patched_pipeline["write"].return_value = True
    reported: list[Path] = []
    recorded: list[Path] = []
    completed: list[BatchTotals] = []

    def _reader_leaves_after_one(outcome: ImageOutcome) -> None:
        reported.append(outcome.file)
        if len(reported) > 1:
            raise BrokenPipeError

    options = ProcessingOptions()
    first, second = images[:4], images[4:]
    plan = SessionPlan(
        sessions=[first, second],
        index_of=dict.fromkeys(first, 0) | dict.fromkeys(second, 1),
    )
    with pytest.raises(BatchError):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=options,
            workers=workers,
            session_plan=plan if by_session else None,
            on_image_result=_reader_leaves_after_one,
            on_success=recorded.append,
            on_complete=completed.append,
        )

    written = [call.args[0] for call in patched_pipeline["write"].call_args_list]
    assert sorted(recorded) == sorted(reported) == sorted(written)
    assert 1 < len(written) < len(images)
    if by_session:
        # The model has answered for the whole shoot, so all of it is written.
        assert sorted(written) == first
    totals = completed[0]
    assert len(completed) == 1
    assert totals.success == len(written)
    assert sorted(totals.failed_files) == [str(path) for path in images if path not in written]
    assert totals.output_closed
    assert totals.interrupted


@pytest.mark.parametrize("workers", [1, 3])
def test_a_json_reader_that_leaves_in_the_retry_pass_ends_the_batch_there(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    workers: int,
) -> None:
    """
    The retry of the shoots that failed whole started all the same, on threads that had stopped.

    Two workers or more crashed the run with no totals, and one worker reported a photo it never
    tried as failed again.
    """
    steady, *flaky = first = [tmp_path / name for name in ("a.cr3", "b.cr3", "c.cr3")]
    second = [tmp_path / "d.cr3", tmp_path / "e.cr3"]
    images = [*first, *second]
    for size, image in enumerate(images, start=1):
        image.write_text("x" * size)
    patched_pipeline["write"].return_value = True
    failed_once: set[Path] = set()

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        if path != steady and path not in failed_once:
            failed_once.add(path)
            msg = "model still loading"
            raise RuntimeError(msg)
        return _real_process_photo(path, ctx, **kwargs)

    def _reader_leaves_in_the_retry(outcome: ImageOutcome) -> None:
        if outcome.retry:
            raise BrokenPipeError

    ticks: list[Path] = []
    completed: list[BatchTotals] = []
    options = ProcessingOptions()
    plan = SessionPlan(
        sessions=[first, second],
        index_of=dict.fromkeys(first, 0) | dict.fromkeys(second, 1),
    )
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        pytest.raises(BatchError),
    ):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=options,
            workers=workers,
            session_plan=plan,
            on_image_result=_reader_leaves_in_the_retry,
            progress=lambda path, _ok: ticks.append(path),
            on_complete=completed.append,
        )

    [totals] = completed
    assert totals.output_closed
    written = {call.args[0] for call in patched_pipeline["write"].call_args_list}
    assert steady in written
    assert written & set(flaky)
    assert sorted(totals.failed_files) == [str(path) for path in images if path not in written]
    assert not set(second) & {*written, *ticks}


def test_a_ctrl_c_counts_as_one_though_the_json_reader_left_with_it(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Ctrl-C reaches every program of the shell's pipeline, so the reader is often gone too."""
    first, second = tmp_path / "a.cr3", tmp_path / "b.cr3"
    for size, path in enumerate((first, second), start=1):
        path.write_text("x" * size)
    answer = patched_pipeline["analyze"].return_value
    patched_pipeline["analyze"].side_effect = [answer, KeyboardInterrupt]
    patched_pipeline["write"].return_value = True
    options = ProcessingOptions()
    plan = _session_plan([first, second])

    with pytest.raises(BatchError) as stopped:
        run_batch(
            [first, second],
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
            on_image_result=MagicMock(side_effect=BrokenPipeError),
        )

    totals = stopped.value.totals
    assert isinstance(totals, BatchTotals)
    assert totals.success == 1
    assert totals.interrupted
    assert not totals.output_closed


@pytest.mark.parametrize("stopped_by", [KeyboardInterrupt, BrokenPipeError])
def test_a_ctrl_c_while_the_photos_in_flight_finish_keeps_the_summary(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    stopped_by: type[BaseException],
) -> None:
    """
    The run was already stopping, by a first Ctrl-C or because the --json reader had left.

    The next Ctrl-C got out of the batch: no totals, and a written photo missing from the skip list.
    """
    first, in_flight, *_queued = images = [tmp_path / f"{i}.cr3" for i in range(4)]
    for size, image in enumerate(images, start=1):
        image.write_text("x" * size)
    patched_pipeline["write"].return_value = True
    started, stopping = threading.Event(), threading.Event()

    class Pool(ThreadPoolExecutor):
        def shutdown(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            super().shutdown(*args, **kwargs)
            stopping.set()

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        if path == first:
            started.wait(timeout=30)
            if stopped_by is KeyboardInterrupt:
                raise KeyboardInterrupt
        else:
            started.set()
            stopping.wait(timeout=30)
        return _real_process_photo(path, ctx, **kwargs)

    # The batch asks for this only once it stops: the Ctrl-C lands in that wait.
    settled = Future.exception
    presses = iter([KeyboardInterrupt])

    def pressed_while_waiting(future: Future[bool]) -> BaseException | None:
        for press in presses:
            raise press
        return settled(future)

    monkeypatch.setattr(Future, "exception", pressed_while_waiting)
    monkeypatch.setattr("photo_tagger.pipeline.passes.ThreadPoolExecutor", Pool)
    recorded: list[Path] = []
    completed: list[BatchTotals] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        # A KeyboardInterrupt that got out would stop pytest itself, so it is caught here as well.
        pytest.raises((BatchError, KeyboardInterrupt)),
    ):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=options,
            workers=2,
            on_image_result=MagicMock(side_effect=BrokenPipeError),
            on_success=recorded.append,
            on_complete=completed.append,
        )

    written = sorted(call.args[0] for call in patched_pipeline["write"].call_args_list)
    assert in_flight in written
    assert sorted(recorded) == written
    [totals] = completed
    assert totals.success == len(written)
    assert sorted(totals.failed_files) == [str(path) for path in images if path not in written]
    assert totals.interrupted
    assert not totals.output_closed
