"""Tests for run_batch: the passes, the retry, the callbacks, the totals, and the pacing."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Generator
lazy from pathlib import Path

import pytest
from pipeline_helpers import (
    _FAKE_AGENT,
    _MIXED_SCRIPT_RESULT,
    _REPAIRED_RESULT,
    _WITH_REPAIR,
    _ctx,
    _outcomes_of_a_batch,
    _patch_helpers,
)
from pydantic_ai.exceptions import ModelHTTPError

from photo_tagger.errors import BatchError
from photo_tagger.failures import FAILURE_MODEL_API
from photo_tagger.metadata import PhotoChanges, PhotoWrite
from photo_tagger.models import InferenceResult
from photo_tagger.pacing import Pacer, PacingPlan
from photo_tagger.pipeline import BatchTotals, ImageOutcome, ProcessingOptions, run_batch
from photo_tagger.pipeline.context import PhotoRecord, UsageAccumulator
from photo_tagger.pipeline.passes import _WorkerHelperPool
from photo_tagger.vocabulary import Vocabulary
from photo_tagger.vocabulary.matcher import MAX_REPORTED_DROPPED_TERMS


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


_BATCH_SIZE = 3


def test_run_batch_succeeds_when_all_pass(tmp_path: Path) -> None:
    """If every file processes successfully, run_batch returns totals without raising."""
    files = [tmp_path / f"img{i}.cr3" for i in range(_BATCH_SIZE)]
    for f in files:
        f.write_text("x")

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        totals = run_batch(files, agent=_FAKE_AGENT, options=ProcessingOptions())
    assert totals.success == _BATCH_SIZE
    assert totals.initial_failures == 0


def test_run_batch_raises_system_exit_when_any_fails_after_retry(tmp_path: Path) -> None:
    """A file that keeps failing raises BatchError so CI marks the run as failed."""
    files = [tmp_path / "img.cr3"]
    files[0].write_text("x")

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", return_value=False),
        pytest.raises(BatchError),
    ):
        run_batch(files, agent=_FAKE_AGENT, options=options)


def test_run_batch_retry_recovers_a_failure(tmp_path: Path) -> None:
    """A first-pass failure that succeeds on retry is counted in retry_successes."""
    files = [tmp_path / "img.cr3"]
    files[0].write_text("x")

    call_count = {"n": 0}
    succeed_after = 2

    def fake_process_photo(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401
        call_count["n"] += 1
        return call_count["n"] >= succeed_after  # fail first call, succeed on retry

    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=fake_process_photo):
        totals = run_batch(files, agent=_FAKE_AGENT, options=ProcessingOptions())
    assert totals.success == 1
    assert totals.initial_failures == 1
    assert totals.retry_successes == 1


def test_run_batch_pauses_before_the_retry_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The retry pass waits instead of immediately re-hitting a struggling server.

    No pause happens when the first pass was clean (nothing pending to retry).
    """
    sleeps: list[float] = []
    monkeypatch.setattr("photo_tagger.pipeline.batch.time.sleep", sleeps.append)
    image = tmp_path / "img.cr3"
    image.write_text("x")

    calls = {"n": 0}

    def fail_once(*_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        calls["n"] += 1
        return calls["n"] > 1

    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=fail_once):
        run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions(), retry_delay=5.0)
    assert sleeps == [5.0]

    sleeps.clear()
    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions(), retry_delay=5.0)
    assert sleeps == []


def test_run_batch_skips_retry_for_a_rejected_credential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A 401/403 from the provider is not retried: waiting and asking again cannot fix it.

    Regression test: the retry pass used to retry every first-pass failure uniformly, so a batch
    failing on a bad or revoked API key paid for a second full round of doomed requests before
    reporting.
    """
    sleeps: list[float] = []
    monkeypatch.setattr("photo_tagger.pipeline.batch.time.sleep", sleeps.append)
    image = tmp_path / "img.cr3"
    image.write_text("x")
    calls = {"n": 0}

    def unauthorized(*_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        calls["n"] += 1
        raise ModelHTTPError(status_code=401, model_name="test-model")

    received: list[Any] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=unauthorized),
        pytest.raises(BatchError),
    ):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received.append,
            retry_delay=5.0,
        )

    assert calls["n"] == 1  # never retried
    assert sleeps == []  # no pause paid for a doomed retry
    totals = received[0]
    assert totals.failed_files == [str(image)]
    assert totals.permanently_failed_files == [str(image)]  # a watch must not offer it again
    assert totals.retry_successes == 0
    assert totals.failure_kinds == {FAILURE_MODEL_API: 1}
    assert totals.failure_types == {"ModelHTTPError(401)": 1}


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_a_missing_or_locked_file_skips_the_retry_pass_but_not_the_watch(
    tmp_path: Path,
    error: type[OSError],
) -> None:
    """A shared folder that drops comes back in minutes, not in the seconds a retry pass waits."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    received: list[Any] = []
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=error("gone")) as process,
        pytest.raises(BatchError),
    ):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_complete=received.append,
            retry_delay=0,
        )

    assert process.call_count == 1
    assert received[0].failed_files == [str(image)]
    assert received[0].permanently_failed_files == []


@pytest.mark.parametrize(("status_on_retry", "permanent"), [(401, True), (503, False)])
def test_run_batch_names_the_failures_only_the_retry_pass_showed_to_be_permanent(
    tmp_path: Path,
    status_on_retry: int,
    permanent: bool,  # noqa: FBT001 - a parametrized expectation
) -> None:
    """A server that is down first and refuses the key next is as hopeless as one that did."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    statuses = iter([503, status_on_retry])

    def failing(*_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        raise ModelHTTPError(status_code=next(statuses), model_name="test-model")

    received: list[Any] = []
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=failing),
        pytest.raises(BatchError),
    ):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_complete=received.append,
            retry_delay=0,
        )

    totals = received[0]
    assert totals.failed_files == [str(image)]
    assert totals.permanently_failed_files == ([str(image)] if permanent else [])
    assert totals.failure_types == {f"ModelHTTPError({status_on_retry})": 1}


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("on_retry", [True, False])
def test_a_retried_photo_is_reported_once(
    tmp_path: Path,
    *,
    on_retry: bool,
    workers: int,
) -> None:
    """The CSV and --json listed a photo that the retry pass saved as failed, and then as ok."""
    flaky, steady = images = [tmp_path / "flaky.cr3", tmp_path / "steady.cr3"]
    tries: list[Path] = []

    def process(path: Path, *_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        tries.append(path)
        if path == flaky and tries.count(flaky) == 1:
            raise ModelHTTPError(status_code=500, model_name="test-model")
        return path == steady or on_retry

    outcomes = _outcomes_of_a_batch(images, process, workers=workers, retry_delay=0)

    assert [(o.file, o.success, o.retry) for o in outcomes] == [
        (steady, True, False),
        (flaky, on_retry, True),
    ]


def test_a_failure_that_no_retry_can_fix_is_reported_at_once(tmp_path: Path) -> None:
    """Its report does not wait for the end of the batch."""
    refused, fine = images = [tmp_path / "a.cr3", tmp_path / "b.cr3"]
    error = ModelHTTPError(status_code=401, model_name="test-model")

    outcomes = _outcomes_of_a_batch(images, [error, True])

    assert [(o.file, o.success) for o in outcomes] == [(refused, False), (fine, True)]


def test_run_batch_calls_on_success_for_each_completed_file(tmp_path: Path) -> None:
    """on_success fires for first-pass and retry-pass successes, never for failures."""
    success_first = tmp_path / "ok.cr3"
    success_retry = tmp_path / "retry.cr3"
    failure = tmp_path / "fail.cr3"
    for path in (success_first, success_retry, failure):
        path.write_text("x")

    # Map (filename, attempt_number) -> outcome. The retry file fails first then succeeds.
    attempts: dict[str, int] = {}
    retry_attempt_threshold = 2  # success_retry passes from its second attempt onwards.

    def fake_process_photo(image: Path, *_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        attempts[image.name] = attempts.get(image.name, 0) + 1
        if image.name == success_first.name:
            return True
        if image.name == failure.name:
            return False
        return attempts[image.name] >= retry_attempt_threshold

    notified: list[Path] = []

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=fake_process_photo),
        pytest.raises(BatchError),
    ):
        run_batch(
            [success_first, success_retry, failure],
            agent=_FAKE_AGENT,
            options=options,
            on_success=notified.append,
        )

    assert notified == [success_first, success_retry]


def test_run_batch_dry_run_never_fires_on_success(tmp_path: Path) -> None:
    """
    A dry run must not report photos as done to the caller's callback.

    Regression test: the CLI wires on_success to the --append-to-skip-file appender, and a dry run
    used to append every previewed photo, so a later real run silently skipped them.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")

    notified: list[Path] = []
    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        totals = run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(dry_run=True),
            on_success=notified.append,
        )

    assert totals.success == 1
    assert notified == []


def test_run_batch_swallows_on_success_callback_errors(tmp_path: Path) -> None:
    """A callback that raises must not abort the batch; success count still reflects work."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    def boom(_path: Path) -> None:
        msg = "callback exploded"
        raise RuntimeError(msg)

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        totals = run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_success=boom,
        )
    assert totals.success == 1


_CONCURRENT_BATCH_SIZE = 4


def test_run_batch_concurrent_processes_all_files(tmp_path: Path) -> None:
    """``workers>1`` dispatches to a thread pool and reports the same totals as serial."""
    files = [tmp_path / f"img{i}.cr3" for i in range(_CONCURRENT_BATCH_SIZE)]
    for f in files:
        f.write_text("x")

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True) as proc:
        totals = run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            workers=2,
        )

    assert totals.success == _CONCURRENT_BATCH_SIZE
    # Each worker thread receives a reusable thread-local ExifTool helper (at most `workers` open).
    helpers = {id(call.kwargs["et"]) for call in proc.call_args_list}
    assert all(call.kwargs["et"] is not None for call in proc.call_args_list)
    assert len(helpers) <= 2  # noqa: PLR2004 - workers=2 above


def test_run_batch_concurrent_calls_on_success_per_image(tmp_path: Path) -> None:
    """on_success fires once per image regardless of completion order."""
    files = [tmp_path / f"img{i}.cr3" for i in range(_CONCURRENT_BATCH_SIZE)]
    for f in files:
        f.write_text("x")

    notified: list[Path] = []
    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_success=notified.append,
            workers=2,
        )

    assert sorted(p.name for p in notified) == sorted(p.name for p in files)


def test_run_batch_reports_failure_kinds_in_totals(tmp_path: Path) -> None:
    """Final failures land in BatchTotals.failure_kinds, bucketed by cause."""
    timeout_file = tmp_path / "slow.cr3"
    write_file = tmp_path / "readonly.cr3"
    for path in (timeout_file, write_file):
        path.write_text("x")

    def fake_process_photo(image: Path, *_a: Any, **_kw: Any) -> bool:  # noqa: ANN401
        if image.name == timeout_file.name:
            raise TimeoutError
        return False  # metadata write failed

    received: list[Any] = []
    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=fake_process_photo),
        pytest.raises(BatchError),
    ):
        run_batch(
            [timeout_file, write_file],
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received.append,
        )

    assert received[0].failure_kinds == {"timeout": 1, "metadata-write": 1}
    # A write that returned False raised nothing, so only the timeout has a type to report.
    assert received[0].failure_types == {"TimeoutError": 1}


def test_run_batch_progress_callback_fires_per_image(tmp_path: Path) -> None:
    """``progress=callable`` fires once per image with ``(path, ok)`` for serial and concurrent."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    received: list[tuple[str, bool]] = []

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            progress=lambda path, ok: received.append((path.name, ok)),
        )

    assert received == [(image.name, True)]


def test_progress_callback_fires_once_per_image_with_flaky_files(tmp_path: Path) -> None:
    """A first-pass failure must not tick; a retry-pass success ticks exactly once."""
    images = [tmp_path / f"img{i}.cr3" for i in range(3)]
    for f in images:
        f.write_text("x")
    received: list[tuple[str, bool]] = []

    # First call fails for every image, retry pass succeeds.
    call_count: dict[str, int] = {}

    def _flaky_process(image_path: Path, *args: object, **kwargs: object) -> bool:
        name = image_path.name
        call_count[name] = call_count.get(name, 0) + 1
        return call_count[name] > 1  # fail first attempt, succeed on retry

    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=_flaky_process):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            progress=lambda path, ok: received.append((path.name, ok)),
        )

    # Each image ticks exactly once, with the retry-pass success outcome (ok=True).
    assert len(received) == len(images)
    assert all(ok for _name, ok in received)
    assert sorted(name for name, _ok in received) == sorted(p.name for p in images)


def test_progress_callback_ticks_on_final_failure_after_retry(tmp_path: Path) -> None:
    """A file that fails in both passes must tick exactly once (on the retry failure)."""
    images = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for f in images:
        f.write_text("x")
    received: list[tuple[str, bool]] = []

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", return_value=False),
        pytest.raises(
            BatchError,
        ),
    ):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=options,
            progress=lambda path, ok: received.append((path.name, ok)),
        )

    # Bar reaches 100% (one tick per file) even on permanent failures.
    assert len(received) == len(images)
    assert all(not ok for _name, ok in received)


@pytest.mark.usefixtures("patched_pipeline")
def test_run_batch_aggregates_token_usage_from_inference(tmp_path: Path) -> None:
    """Per-call token counts add up into the BatchTotals returned to the CLI."""
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    # Two sizes: two files of one size may be copies, which share one model call.
    for size, f in enumerate(files, start=1):
        f.write_text("x" * size)

    totals = run_batch(files, agent=_FAKE_AGENT, options=ProcessingOptions())

    expected_input = 10 * 2
    expected_output = 5 * 2
    expected_total = 15 * 2
    expected_calls = 2
    assert totals.input_tokens == expected_input
    assert totals.output_tokens == expected_output
    assert totals.total_tokens == expected_total
    assert totals.inference_calls == expected_calls
    assert sorted(totals.successful_files) == sorted(str(f) for f in files)
    assert totals.failed_files == []


def test_run_batch_calls_on_complete_with_totals_even_on_failure(tmp_path: Path) -> None:
    """on_complete fires before BatchError so the CLI can persist a summary file."""
    files = [tmp_path / "img.cr3"]
    files[0].write_text("x")
    received: list[Any] = []

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", return_value=False),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            on_complete=received.append,
        )

    assert len(received) == 1
    totals = received[0]
    assert totals.success == 0
    assert totals.failed_files == [str(files[0])]


def test_run_batch_swallows_on_complete_errors(tmp_path: Path) -> None:
    """An on_complete that raises is logged but does not change the exit semantics."""
    files = [tmp_path / "img.cr3"]
    files[0].write_text("x")

    def boom(_totals: BatchTotals) -> None:
        msg = "summary writer crashed"
        raise RuntimeError(msg)

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        totals = run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_complete=boom,
        )
    assert totals.success == 1


def test_run_batch_concurrent_records_worker_exception(tmp_path: Path) -> None:
    """An exception raised inside a worker thread is caught and counted as a failure."""
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for f in files:
        f.write_text("x")

    def _exploding_process(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401
        msg = "worker blew up"
        raise RuntimeError(msg)

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=_exploding_process),
        pytest.raises(BatchError),
    ):
        run_batch(files, agent=_FAKE_AGENT, options=options, workers=2)


def test_run_batch_concurrent_catches_future_result_exception(tmp_path: Path) -> None:
    """An error from future.result() (execute_process itself raising) counts as a failure."""
    files = [tmp_path / f"img{i}.cr3" for i in range(_CONCURRENT_BATCH_SIZE)]
    for f in files:
        f.write_text("x")

    def _exploding_execute(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401
        msg = "execute_process blew up"
        raise RuntimeError(msg)

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.passes.execute_process", side_effect=_exploding_execute),
        pytest.raises(BatchError),
    ):
        run_batch(files, agent=_FAKE_AGENT, options=options, workers=2)


def test_run_batch_concurrent_progress_callback_fires_per_image(tmp_path: Path) -> None:
    """Progress fires once per image on the concurrent path too."""
    files = [tmp_path / f"img{i}.cr3" for i in range(_CONCURRENT_BATCH_SIZE)]
    for f in files:
        f.write_text("x")
    received: list[tuple[str, bool]] = []

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            progress=lambda path, ok: received.append((path.name, ok)),
            workers=2,
        )

    assert sorted(received) == sorted((f.name, True) for f in files)


def test_run_batch_reports_what_the_vocabulary_changed(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The totals name the rewrites and the rejections, which is what the summary file shows."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["ospreys", "Golden Hour"],
    )

    totals = run_batch(
        [image],
        agent=_FAKE_AGENT,
        options=ProcessingOptions(
            vocabulary=Vocabulary.from_entries(["Osprey"]),
            vocabulary_strict=True,
        ),
    )

    assert totals.vocabulary_mapped == 1
    assert totals.vocabulary_dropped == {"Golden Hour": 1}


def test_run_batch_reports_the_busiest_rejections_not_the_first_ones(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """One-off terms filled the tally, and a term rejected on every later photo was not named."""
    one_offs = [f"Odd {number}" for number in range(MAX_REPORTED_DROPPED_TERMS)]
    images = [tmp_path / f"{number}.cr3" for number in range(4)]
    for image in images:
        image.write_text(image.name)
    patched_pipeline["analyze"].side_effect = [
        InferenceResult(title="T", description="D", keywords=keywords)
        for keywords in (one_offs, *[["Ospray", "Tractor"]] * 3)
    ]

    totals = run_batch(
        images,
        agent=_FAKE_AGENT,
        options=ProcessingOptions(
            vocabulary=Vocabulary.from_entries(["Osprey"]),
            vocabulary_strict=True,
        ),
    )

    assert list(totals.vocabulary_dropped.items())[:2] == [("Ospray", 3), ("Tractor", 3)]
    assert len(totals.vocabulary_dropped) == MAX_REPORTED_DROPPED_TERMS
    assert totals.vocabulary_near == {"Ospray": "Osprey"}


def test_run_batch_names_the_unmatched_keywords_close_to_a_term(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A typo the matcher will not snap is named with its term, so the user can add a synonym."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Ospray", "Tractor", "Osprey"],
    )

    totals = run_batch(
        [image],
        agent=_FAKE_AGENT,
        options=ProcessingOptions(vocabulary=Vocabulary.from_entries(["Animal|Bird|Osprey"])),
    )

    assert totals.vocabulary_near == {"Ospray": "Osprey"}
    written = patched_pipeline["write"].call_args.args[1]
    assert "Ospray" in written.subject, "a near match is reported, never written as the term"


def test_run_batch_leaves_the_vocabulary_totals_at_zero_when_nothing_changed(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Keywords that already match the catalog are not reported as rewrites."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Osprey"],
    )

    totals = run_batch(
        [image],
        agent=_FAKE_AGENT,
        options=ProcessingOptions(vocabulary=Vocabulary.from_entries(["Osprey"])),
    )

    assert totals.vocabulary_mapped == 0
    assert totals.vocabulary_dropped == {}
    assert totals.vocabulary_near == {}


def test_run_batch_lists_the_photos_worth_a_second_look(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The flagged files reach BatchTotals, so the summary file and the console can name them."""
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for path in files:
        path.write_text("x")
    patched_pipeline["analyze"].return_value = _MIXED_SCRIPT_RESULT
    outcomes: list[ImageOutcome] = []

    totals = run_batch(
        files,
        agent=_FAKE_AGENT,
        options=ProcessingOptions(),
        on_image_result=outcomes.append,
    )

    assert totals.flagged_files == sorted(str(path) for path in files)
    assert [outcome.foreign_terms for outcome in outcomes] == [["陶笛"], ["陶笛"]]


def test_a_photo_analyzed_twice_is_one_photo_to_review(tmp_path: Path) -> None:
    """A write failure sends the photo back through the retry pass; the flag must not double."""
    image = tmp_path / "img.cr3"
    usage = UsageAccumulator()
    usage.add_review(image)
    usage.add_review(image)
    assert usage.flagged_for_review == {image}


def test_run_batch_counts_the_repair_calls(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The extra calls show in the totals, so the cost of the option is visible in the summary."""
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for size, path in enumerate(files, start=1):
        path.write_text("x" * size)
    patched_pipeline["analyze"].side_effect = [
        _MIXED_SCRIPT_RESULT,
        _REPAIRED_RESULT,
        _MIXED_SCRIPT_RESULT,
        _REPAIRED_RESULT,
    ]

    totals = run_batch(
        files,
        agent=_FAKE_AGENT,
        options=ProcessingOptions(repair_language=True),
    )

    assert totals.language_repairs == _WITH_REPAIR
    assert totals.flagged_files == []


class _TickingClock:
    """A clock the test moves by hand, so a paced run takes no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        """Return the current fake time."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance the fake time instead of waiting."""
        self.now += seconds


_PHOTO_SECONDS = 60.0


def test_run_batch_rests_between_work_windows(tmp_path: Path) -> None:
    """A paced run rests at photo boundaries, and the totals say what that cost."""
    files = [tmp_path / f"img{i}.cr3" for i in range(_BATCH_SIZE)]
    for f in files:
        f.write_text("x")
    clock = _TickingClock()

    def work(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401 - stands in for _process_photo.
        clock.sleep(_PHOTO_SECONDS)
        return True

    pacer = Pacer(
        PacingPlan(duty_percent=50, work_seconds=_PHOTO_SECONDS),
        battery_reader=lambda: None,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=work):
        totals = run_batch(files, agent=_FAKE_AGENT, options=ProcessingOptions(), pacer=pacer)

    assert totals.success == _BATCH_SIZE
    # The first photo only starts the clock; the two after it each earn a full window of rest.
    assert totals.rests_taken == _BATCH_SIZE - 1
    assert totals.rested_seconds == pytest.approx(2 * _PHOTO_SECONDS)


def test_run_batch_without_a_pacer_reports_no_rest(tmp_path: Path) -> None:
    """A run with no pacer works flat out and says so in its totals."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        totals = run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions())

    assert totals.rested_seconds == 0
    assert totals.rests_taken == 0


def test_run_batch_reports_only_its_own_rests(tmp_path: Path) -> None:
    """
    A watch shares one pacer across batches, so each batch reports the rests it took itself.

    Reading the pacer's running totals would count every earlier rest again in each summary.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    pacer = Pacer(PacingPlan(duty_percent=50))
    pacer._rested_seconds = 120.0  # noqa: SLF001 - an earlier batch of the same watch.
    pacer._rests_taken = 2  # noqa: SLF001

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        totals = run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions(), pacer=pacer)

    assert totals.rested_seconds == 0
    assert totals.rests_taken == 0


def test_concurrent_exiftool_start_failure_emits_outcome_and_failure_bucket(
    tmp_path: Path,
) -> None:
    """With workers > 1, ExifTool startup failure still reports outcomes and failure buckets."""
    images = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    for img in images:
        img.write_text("x")
    outcomes: list[ImageOutcome] = []

    with (
        _patch_helpers(MagicMock(side_effect=FileNotFoundError("no exiftool"))),
        pytest.raises(BatchError) as exc_info,
    ):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            workers=2,
            on_image_result=outcomes.append,
        )

    from photo_tagger.pipeline import BatchTotals  # noqa: PLC0415

    # A missing program is a permanent failure: a retry pass would meet the same error.
    assert not [o for o in outcomes if o.retry]
    assert all(not o.success and "no exiftool" in o.error for o in outcomes)
    assert isinstance(exc_info.value.totals, BatchTotals)
    assert exc_info.value.totals.failure_kinds


def test_worker_helper_pool_gives_each_thread_one_helper_and_closes_them_all() -> None:
    """A thread reuses its helper across photos, and close() shuts down every one it opened."""
    opened: list[object] = []
    closed: list[object] = []

    @contextlib.contextmanager
    def fake_helper(_et: object | None) -> Generator[object]:
        helper = object()
        opened.append(helper)
        yield helper
        closed.append(helper)

    pool = _WorkerHelperPool()
    with (
        _patch_helpers(fake_helper),
        ThreadPoolExecutor(max_workers=1) as other,
    ):
        mine = pool.get()
        assert pool.get() is mine
        theirs = other.submit(pool.get).result()

    assert theirs is not mine
    assert closed == []
    pool.close()
    assert sorted(map(id, closed)) == sorted(map(id, opened)) == sorted([id(mine), id(theirs)])
    pool.close()  # A second close has nothing left to shut down.
    assert len(closed) == 2  # noqa: PLR2004 - one helper per thread


def test_a_failed_write_is_retried_without_asking_the_model_again(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Without a cache file, the retry pass ran the model again for a photo whose write failed.

    That paid twice for one answer. The pass now writes the kept answer again.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["write"].side_effect = [False, True]
    totals = run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions())
    assert patched_pipeline["analyze"].call_count == 1
    assert patched_pipeline["write"].call_count == 2  # noqa: PLR2004 - the first try and the retry
    assert totals.retry_successes == 1


def test_a_write_that_raises_keeps_the_answer_for_the_retry(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry pass writes the answer again; it does not pay for a second model call."""
    monkeypatch.setattr("photo_tagger.pipeline.batch.time.sleep", lambda _s: None)
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["write"].side_effect = [RuntimeError("a bug"), True]

    totals = run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions(), retry_delay=5.0)

    assert totals.success == 1
    assert patched_pipeline["analyze"].call_count == 1


def test_a_failure_text_hides_the_key_the_agent_sends(tmp_path: Path) -> None:
    """An echoed Bearer token reached --json, the CSV, and the log's traceback in the clear."""
    from types import SimpleNamespace  # noqa: PLC0415

    from photo_tagger.pipeline.photo import _record_processing_exception  # noqa: PLC0415

    ctx = _ctx()
    client = SimpleNamespace(api_key="sk-run")
    ctx.analyzer.agent = SimpleNamespace(model=SimpleNamespace(client=client))  # type: ignore[assignment, ty:invalid-assignment]
    record = PhotoRecord()
    exc = RuntimeError("401 from proxy: Authorization: Bearer sk-run")

    _record_processing_exception(tmp_path / "a.cr3", ctx, record, exc, retry=False)

    assert record.error == "401 from proxy: Authorization: Bearer [REDACTED]"


def test_a_gateway_s_error_page_does_not_fill_the_report(tmp_path: Path) -> None:
    """The CSV and the JSON held the whole page, for each photo."""
    error = ModelHTTPError(status_code=400, model_name="test-model", body="<p>no</p>" * 20_000)

    [outcome] = _outcomes_of_a_batch([tmp_path / "a.cr3"], [error, error], retry_delay=0)

    assert "status_code: 400" in outcome.error
    assert len(outcome.error) < 1000  # noqa: PLR2004 - under 1 KB


def test_a_refused_write_is_not_written_again_by_the_retry_pass(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    ExifTool refused a value: the retry pass would refuse it again, after a second write.

    It waited, rewrote the file, and added a second history event, to fail the same way.
    """
    image = tmp_path / "img.jpg"
    image.write_text("x")
    calls: list[Path] = []

    def refusing_write(path: Path, *_args: object, **kwargs: Any) -> PhotoWrite:  # noqa: ANN401
        calls.append(path)
        kwargs["on_refused"](path)
        return PhotoWrite(saved=False, written=[], landed=PhotoChanges())

    with (
        patch("photo_tagger.pipeline.photo.write_photo", side_effect=refusing_write),
        pytest.raises(BatchError) as error,
    ):
        run_batch([image], agent=_FAKE_AGENT, options=ProcessingOptions())

    assert calls == [image]
    assert patched_pipeline["analyze"].call_count == 1
    totals = error.value.totals
    assert isinstance(totals, BatchTotals)
    assert totals.retry_successes == 0
    assert totals.failure_kinds == {"metadata-write": 1}
