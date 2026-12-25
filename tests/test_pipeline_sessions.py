"""Tests for session mode: analyze a whole shoot, harmonize it, then write."""

import contextlib
from typing import Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Generator
lazy from pathlib import Path

import pytest
from pipeline_helpers import _FAKE_AGENT, _patch_helpers, _real_process_photo, _session_plan

from photo_tagger.errors import BatchError
from photo_tagger.failures import FAILURE_METADATA_WRITE
from photo_tagger.fields import ExtraFields
from photo_tagger.metadata import FieldSources, ImageContext
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.pipeline import BatchTotals, ImageOutcome, ProcessingOptions, run_batch
from photo_tagger.pipeline.context import BatchContext
from photo_tagger.vocabulary import Vocabulary
from photo_tagger.vocabulary.sessions import SessionPlan


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


@pytest.fixture
def two_photo_session(tmp_path: Path, patched_pipeline: dict[str, Any]) -> dict[str, Any]:
    """Two photos of one subject that the model described inconsistently."""
    first = tmp_path / "a.cr3"
    second = tmp_path / "b.cr3"
    for size, path in enumerate((first, second), start=1):
        path.write_text("x" * size)
    by_file = {
        first: InferenceResult(title="T1", description="D1", keywords=["Osprey<Bird<Animal"]),
        second: InferenceResult(title="T2", description="D2", keywords=["ospreys<Raptor"]),
    }
    written: list[tuple[Path, KeywordSet]] = []
    current: list[Path] = [first]

    def fake_write(image_path: Path, keywords: KeywordSet, **_kwargs: Any) -> bool:  # noqa: ANN401
        written.append((image_path, keywords))
        return True

    patched_pipeline["write"].side_effect = fake_write
    # _process_photo runs per file; hand each one the inference recorded for it.
    patched_pipeline["analyze"].side_effect = lambda **_kw: by_file[current[0]]

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        current[0] = path
        return _real_process_photo(path, ctx, **kwargs)

    return {"files": [first, second], "written": written, "process": process}


def test_run_batch_harmonizes_a_session_before_writing(
    two_photo_session: dict[str, Any],
) -> None:
    """Both photos of one shoot are written with the session's majority term and hierarchy."""
    files = two_photo_session["files"]
    with patch(
        "photo_tagger.pipeline.photo._process_photo",
        side_effect=two_photo_session["process"],
    ):
        totals = run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            session_plan=_session_plan(files),
        )

    assert totals.success == len(files)
    written = dict(two_photo_session["written"])
    for path in files:
        assert written[path].subject == ["Animal", "Bird", "Osprey"]
        assert written[path].hierarchical == ["Animal|Bird", "Animal|Bird|Osprey"]


def test_a_session_whose_exiftool_will_not_start_fails_its_photos_and_the_batch_goes_on(
    two_photo_session: dict[str, Any],
) -> None:
    """The start failure escaped run_batch after the model calls, and lost their answers."""
    files = two_photo_session["files"]
    outcomes: list[ImageOutcome] = []
    options = ProcessingOptions()
    plan = _session_plan(files)
    with (
        patch(
            "photo_tagger.pipeline.photo._process_photo",
            side_effect=two_photo_session["process"],
        ),
        patch(
            "photo_tagger.pipeline.sessions.managed_helper",
            MagicMock(side_effect=FileNotFoundError("exiftool is not on PATH")),
        ),
        pytest.raises(BatchError) as raised,
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
            on_image_result=outcomes.append,
        )

    assert isinstance(raised.value.totals, BatchTotals)
    assert raised.value.totals.success == 0
    assert [o.file for o in outcomes] == files
    assert all(not o.success and "not on PATH" in o.error for o in outcomes)


def test_the_flush_helper_falls_back_to_its_own_when_the_crew_s_will_not_start() -> None:
    """None makes the write open a helper itself, and report its failure photo by photo."""
    from photo_tagger.pipeline.sessions import _flush_helper  # noqa: PLC0415

    crew = MagicMock()
    crew.helpers.get.side_effect = FileNotFoundError("exiftool is not on PATH")
    assert _flush_helper(None, crew) is None
    own = MagicMock()
    assert _flush_helper(own, crew) is own


def test_run_batch_session_defers_success_until_the_write(
    two_photo_session: dict[str, Any],
) -> None:
    """The resume skip list and the per-photo outcome only fire once the file is on disk."""
    files = two_photo_session["files"]
    notified: list[Path] = []
    outcomes: list[ImageOutcome] = []

    def failing_write(image_path: Path, _keywords: KeywordSet, **_kwargs: Any) -> bool:  # noqa: ANN401
        return image_path != files[1]

    options = ProcessingOptions()
    plan = _session_plan(files)

    with (
        patch(
            "photo_tagger.pipeline.photo._process_photo",
            side_effect=two_photo_session["process"],
        ),
        patch("photo_tagger.metadata.photo_write.write_metadata", side_effect=failing_write),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            on_success=notified.append,
            on_image_result=outcomes.append,
            session_plan=plan,
        )

    assert notified == [files[0]]
    assert [(o.file, o.success) for o in outcomes] == [(files[0], True), (files[1], False)]
    # The outcome carries the merged keywords, which only exist after the deferred write.
    assert outcomes[0].written_keywords == ["Animal", "Bird", "Osprey"]
    # The failed write says why, so the report does not show a failure with no reason.
    assert outcomes[1].error == "metadata write failed"


def test_run_batch_session_write_failure_is_final(
    two_photo_session: dict[str, Any],
) -> None:
    """A failed write is not re-inferred: the model work is done and exiftool is the problem."""
    files = two_photo_session["files"]
    calls: list[Path] = []

    def counting_process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        calls.append(path)
        return bool(two_photo_session["process"](path, ctx, **kwargs))

    options = ProcessingOptions()
    plan = _session_plan(files)

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=counting_process),
        patch("photo_tagger.metadata.photo_write.write_metadata", return_value=False),
        pytest.raises(BatchError) as batch_error,
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
        )

    totals = batch_error.value.args[0]
    assert calls == files  # analyzed once each, never retried
    assert totals.success == 0
    assert totals.failure_kinds == {FAILURE_METADATA_WRITE: len(files)}
    assert sorted(totals.failed_files) == sorted(str(f) for f in files)


def test_run_batch_session_progress_reports_the_write_not_the_analysis(
    two_photo_session: dict[str, Any],
) -> None:
    """
    In session mode a photo is finished when it is written, so that is when the bar moves.

    Ticking at analysis time reported a photo as done and successful while its write was still to
    come, which for a write that then failed is a green bar over a failed run.
    """
    files = two_photo_session["files"]
    ticks: list[tuple[Path, bool]] = []

    options = ProcessingOptions()
    plan = _session_plan(files)

    with (
        patch(
            "photo_tagger.pipeline.photo._process_photo",
            side_effect=two_photo_session["process"],
        ),
        patch("photo_tagger.metadata.photo_write.write_metadata", return_value=False),
        pytest.raises(BatchError),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
            progress=lambda path, ok: ticks.append((path, ok)),
        )

    # Once per photo, and each one says the write failed.
    assert ticks == [(files[0], False), (files[1], False)]


def test_run_batch_session_progress_ticks_once_per_written_photo(
    two_photo_session: dict[str, Any],
) -> None:
    """The bar still reaches 100% on a healthy session, without overshooting."""
    files = two_photo_session["files"]
    ticks: list[tuple[Path, bool]] = []

    with (
        patch(
            "photo_tagger.pipeline.photo._process_photo",
            side_effect=two_photo_session["process"],
        ),
        patch("photo_tagger.metadata.photo_write.write_metadata", return_value=True),
    ):
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            session_plan=_session_plan(files),
            progress=lambda path, ok: ticks.append((path, ok)),
        )

    assert ticks == [(files[0], True), (files[1], True)]


def test_run_batch_session_retry_reuses_the_session_vocabulary(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A photo that only succeeds on retry still lands on its shoot's agreed terms."""
    steady = tmp_path / "steady.cr3"
    flaky = tmp_path / "flaky.cr3"
    for path in (steady, flaky):
        path.write_text("x")
    written: dict[Path, KeywordSet] = {}
    attempts = {"flaky": 0}

    def fake_write(image_path: Path, keywords: KeywordSet, **_kwargs: Any) -> bool:  # noqa: ANN401
        written[image_path] = keywords
        return True

    patched_pipeline["write"].side_effect = fake_write

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        if path == flaky:
            attempts["flaky"] += 1
            if attempts["flaky"] == 1:
                msg = "model hiccup"
                raise RuntimeError(msg)
            patched_pipeline["analyze"].return_value = InferenceResult(
                title="T",
                description="D",
                keywords=["ospreys<Raptor"],
            )
        else:
            patched_pipeline["analyze"].return_value = InferenceResult(
                title="T",
                description="D",
                keywords=["Osprey<Bird<Animal"],
            )
        return _real_process_photo(path, ctx, **kwargs)

    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=process):
        totals = run_batch(
            [steady, flaky],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            session_plan=_session_plan([steady, flaky]),
        )

    assert totals.retry_successes == 1
    assert written[flaky].subject == ["Animal", "Bird", "Osprey"]


def test_run_batch_session_retry_leaves_a_term_of_the_vocabulary_alone(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The shoot's "Short" (a sound) took the "Shorts" of a photo that the retry pass recovered."""
    steady, flaky = tmp_path / "steady.cr3", tmp_path / "flaky.cr3"
    for path in (steady, flaky):
        path.write_text(path.name)
    patched_pipeline["write"].return_value = True
    answer = InferenceResult(title="T", description="D", keywords=["Beep<Short<Sound"])
    retried = InferenceResult(title="T", description="D", keywords=["Shorts"])
    patched_pipeline["analyze"].side_effect = [answer, RuntimeError("model hiccup"), retried]

    totals = run_batch(
        [steady, flaky],
        agent=_FAKE_AGENT,
        options=ProcessingOptions(
            vocabulary=Vocabulary.from_entries(["Clothing|Shorts", "Sound|Short"]),
        ),
        session_plan=_session_plan([steady, flaky]),
    )

    assert totals.retry_successes == 1
    assert patched_pipeline["write"].call_args.args[1].subject == ["Clothing", "Shorts"]


@pytest.mark.parametrize("workers", [1, 2])
def test_run_batch_harmonizes_a_session_that_only_the_retry_pass_recovers(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    workers: int,
) -> None:
    """
    A shoot that failed whole in the first pass still agrees on its keywords before it is written.

    It had no vocabulary for the retry pass to apply, so each photo was written with its own terms.
    """
    files = [tmp_path / "a.cr3", tmp_path / "b.cr3"]
    for size, path in enumerate(files, start=1):
        path.write_text("x" * size)
    # The first two calls fail (one per photo); the retries answer with two spellings.
    patched_pipeline["analyze"].side_effect = [
        RuntimeError("model still loading"),
        RuntimeError("model still loading"),
        InferenceResult(title="T1", description="D1", keywords=["Osprey<Bird<Animal"]),
        InferenceResult(title="T2", description="D2", keywords=["ospreys<Raptor"]),
    ]
    outcomes: list[ImageOutcome] = []
    ticks: list[tuple[Path, bool]] = []

    totals = run_batch(
        files,
        agent=_FAKE_AGENT,
        options=ProcessingOptions(),
        session_plan=_session_plan(files),
        workers=workers,
        on_image_result=outcomes.append,
        progress=lambda path, ok: ticks.append((path, ok)),
    )

    assert totals.success == totals.retry_successes == totals.initial_failures == len(files)
    written = [call.args[1].subject for call in patched_pipeline["write"].call_args_list]
    assert written == [["Animal", "Bird", "Osprey"]] * 2
    assert [(o.file, o.retry) for o in outcomes if o.success] == [(path, True) for path in files]
    assert ticks == [(path, True) for path in files]


def test_run_batch_session_retry_counts_each_photo_that_fails_again(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A retried shoot reports a second failed analysis and a failed write once each, as final."""
    files = [tmp_path / "a.cr3", tmp_path / "b.cr3"]
    for size, path in enumerate(files, start=1):
        path.write_text("x" * size)
    # Only the second photo's retry gets an answer, and then its write fails.
    patched_pipeline["analyze"].side_effect = [
        *[RuntimeError("model still loading")] * 3,
        InferenceResult(title="T", description="D", keywords=["Osprey"]),
    ]
    patched_pipeline["write"].return_value = False
    outcomes: list[ImageOutcome] = []
    ticks: list[tuple[Path, bool]] = []

    options = ProcessingOptions()
    plan = _session_plan(files)
    with pytest.raises(BatchError) as failed:
        run_batch(
            files,
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
            on_image_result=outcomes.append,
            progress=lambda path, ok: ticks.append((path, ok)),
        )

    totals = failed.value.totals
    assert isinstance(totals, BatchTotals)
    assert (totals.success, totals.retry_successes) == (0, 0)
    assert totals.initial_failures == len(files)
    assert totals.failed_files == [str(path) for path in files]
    assert sorted(ticks) == [(path, False) for path in files]
    assert [outcome.file for outcome in outcomes if outcome.retry] == files


def test_run_batch_ctrl_c_in_the_retry_leaves_the_other_shoots_pending(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A Ctrl-C while one shoot's photo is retried still reports the shoots not yet retried."""
    steady, flaky, other = (tmp_path / name for name in ("a.cr3", "b.cr3", "c.cr3"))
    for size, path in enumerate((steady, flaky, other), start=1):
        path.write_text("x" * size)
    patched_pipeline["write"].return_value = True
    failed_once: set[Path] = set()

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        if path == steady:
            return _real_process_photo(path, ctx, **kwargs)
        if path in failed_once:
            raise KeyboardInterrupt
        failed_once.add(path)
        msg = "model still loading"
        raise RuntimeError(msg)

    options = ProcessingOptions()
    plan = SessionPlan(
        sessions=[[steady, flaky], [other]],
        index_of={steady: 0, flaky: 0, other: 1},
    )
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        pytest.raises(BatchError) as stopped,
    ):
        run_batch([steady, flaky, other], agent=_FAKE_AGENT, options=options, session_plan=plan)

    totals = stopped.value.totals
    assert isinstance(totals, BatchTotals)
    assert totals.interrupted
    assert totals.success == 1
    assert totals.failed_files == [str(flaky), str(other)]


def test_run_batch_session_skips_empty_and_filtered_sessions(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A plan that mentions photos outside this batch processes only the batch's own."""
    kept = tmp_path / "kept.cr3"
    absent = tmp_path / "absent.cr3"
    kept.write_text("x")
    patched_pipeline["write"].return_value = True
    plan = SessionPlan(sessions=[[absent], [kept]], index_of={absent: 0, kept: 1})

    totals = run_batch(
        [kept],
        agent=_FAKE_AGENT,
        options=ProcessingOptions(),
        session_plan=plan,
    )

    assert totals.success == 1
    assert totals.total_files == 1


def test_run_batch_session_with_no_usable_analysis_writes_nothing(tmp_path: Path) -> None:
    """When every photo in a session fails, there is nothing to harmonize and nothing to write."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    options = ProcessingOptions()
    plan = _session_plan([image])

    with (
        patch("photo_tagger.pipeline.photo._process_photo", return_value=False),
        patch("photo_tagger.metadata.photo_write.write_metadata") as write,
        pytest.raises(BatchError),
    ):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
        )

    write.assert_not_called()


def test_run_batch_session_interrupt_stops_after_the_session_in_flight(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Ctrl-C during a session still writes what that session analyzed, and skips the rest."""
    first = tmp_path / "a.cr3"
    second = tmp_path / "b.cr3"
    for size, path in enumerate((first, second), start=1):
        path.write_text("x" * size)
    patched_pipeline["write"].return_value = True
    plan = SessionPlan(sessions=[[first], [second]], index_of={first: 0, second: 1})

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        if path == second:  # pragma: no cover - the interrupt lands before this session runs
            msg = "should not be reached"
            raise AssertionError(msg)
        _real_process_photo(path, ctx, **kwargs)
        raise KeyboardInterrupt

    options = ProcessingOptions()

    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        pytest.raises(BatchError) as batch_error,
    ):
        run_batch(
            [first, second],
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
        )

    totals = batch_error.value.args[0]
    # The interrupted photo had already been analyzed, so the flush wrote it and it counts as a
    # success; only the session that never started is reported as pending.
    assert totals.success == 1
    assert totals.failed_files == [str(second)]


def test_a_session_is_written_with_a_new_exiftool_after_a_ctrl_c(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The terminal stops the batch's ExifTool too, so the first photo written with it was lost."""
    image = tmp_path / "a.cr3"
    image.write_text("x")
    patched_pipeline["write"].return_value = True
    batch_helpers: list[object] = []

    @contextlib.contextmanager
    def helper(et: object | None = None) -> Generator[object]:
        yield et if et is not None else object()

    def process(path: Path, ctx: BatchContext, *, et: object, **kwargs: Any) -> bool:  # noqa: ANN401
        batch_helpers.append(et)
        _real_process_photo(path, ctx, et=et, **kwargs)  # type: ignore[arg-type, ty:invalid-argument-type]
        raise KeyboardInterrupt

    with (
        _patch_helpers(helper),
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        pytest.raises(BatchError),
    ):
        run_batch(
            [image],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            session_plan=SessionPlan(sessions=[[image]], index_of={image: 0}),
        )

    assert patched_pipeline["write"].call_args.kwargs["et"] is not batch_helpers[0]


def test_run_batch_harmonizes_a_session_in_the_configured_language(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Session harmonization uses the run's output language, not English by default."""
    first = tmp_path / "a.cr3"
    second = tmp_path / "b.cr3"
    for size, path in enumerate((first, second), start=1):
        path.write_text("x" * size)
    by_file = {
        first: InferenceResult(title="T", description="D", keywords=["Alle"]),
        second: InferenceResult(title="T", description="D", keywords=["Alles"]),
    }
    written: dict[Path, KeywordSet] = {}
    current = [first]

    patched_pipeline["analyze"].side_effect = lambda **_kw: by_file[current[0]]
    patched_pipeline["write"].side_effect = lambda path, keywords, **_kw: bool(
        written.setdefault(path, keywords) or True,
    )

    def process(path: Path, ctx: BatchContext, **kwargs: Any) -> bool:  # noqa: ANN401
        current[0] = path
        return _real_process_photo(path, ctx, **kwargs)

    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=process):
        run_batch(
            [first, second],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(output_language="German"),
            session_plan=_session_plan([first, second]),
        )

    assert written[first].subject == ["Alle"]
    assert written[second].subject == ["Alles"]


def test_session_mode_keeps_each_photo_its_own_copyright_year(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A deferred write still carries the year of the photo it belongs to, not of its session."""
    old = tmp_path / "old.cr3"
    new = tmp_path / "new.cr3"
    for path in (old, new):
        path.write_text("x")
    years = {
        old: ImageContext(
            field_sources=FieldSources(image={"EXIF:DateTimeOriginal": "2011:01:02 03:04:05"}),
        ),
        new: ImageContext(
            field_sources=FieldSources(image={"EXIF:DateTimeOriginal": "2025:01:02 03:04:05"}),
        ),
    }

    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        side_effect=lambda path, **_kwargs: years[path],
    ):
        run_batch(
            [old, new],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(
                extra_fields=ExtraFields(notice="(c) {year}"),
                # One session for the batch, so both writes are deferred to the same flush.
                output_language="English",
            ),
            session_plan=SessionPlan(sessions=[[old, new]], index_of={old: 0, new: 0}),
        )

    written = {
        call.args[0]: call.kwargs["extra"]["EXIF:Copyright"]
        for call in patched_pipeline["write"].call_args_list
    }
    assert written == {old: "(c) 2011", new: "(c) 2025"}


def test_a_batch_of_sessions_opens_its_helpers_once_whatever_the_sessions(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Every pass of a batch shares one crew of threads and their ExifTool helpers.

    Each session (and each one-photo session twice over) used to start a new pool and new ExifTool
    processes: dozens of Perl processes for a batch of short shoots.
    """
    files = [tmp_path / f"{name}.cr3" for name in "abcdef"]
    for path in files:
        path.write_text("x")
    groups = [[0, 1], [2], [3, 4], [5]]
    plan = SessionPlan(
        sessions=[[files[i] for i in group] for group in groups],
        index_of={files[i]: n for n, group in enumerate(groups) for i in group},
    )
    opened: list[object] = []
    closed: list[object] = []

    @contextlib.contextmanager
    def fake_helper(et: object | None) -> Generator[object]:
        if et is not None:
            yield et
            return
        helper = object()
        opened.append(helper)
        yield helper
        closed.append(helper)

    with _patch_helpers(fake_helper):
        totals = run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            workers=2,
            session_plan=plan,
            agent_factory=lambda: _FAKE_AGENT,
        )

    assert totals.success == len(files)
    # At most one helper per worker thread and one for the calling thread, all closed at the end.
    assert 1 <= len(opened) <= 3  # noqa: PLR2004 - two workers and the calling thread
    assert sorted(map(id, closed)) == sorted(map(id, opened))
    assert patched_pipeline["write"].call_count == len(files)


def test_a_ctrl_c_while_a_session_is_written_ends_the_run_as_interrupted(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    A Ctrl-C during the session's writes escaped run_batch.

    The batch summary and on_complete never ran. Now the writes made so far count, and the run ends
    interrupted.
    """
    first, second = tmp_path / "a.cr3", tmp_path / "b.cr3"
    for size, path in enumerate((first, second), start=1):
        path.write_text("x" * size)
    patched_pipeline["write"].side_effect = [True, KeyboardInterrupt]
    completed: list[BatchTotals] = []
    options = ProcessingOptions()
    plan = _session_plan([first, second])
    with pytest.raises(BatchError) as stopped:
        run_batch(
            [first, second],
            agent=_FAKE_AGENT,
            options=options,
            session_plan=plan,
            on_complete=completed.append,
        )
    totals = stopped.value.totals
    assert isinstance(totals, BatchTotals)
    assert totals.interrupted
    assert totals.success == 1
    # The photo whose write never finished is unfinished work, not silently dropped.
    assert totals.total_files == 2  # noqa: PLR2004 - both photos of the batch
    assert len(totals.failed_files) == 1
    assert totals.failed_files[0].endswith("b.cr3")
    assert completed


def test_a_write_that_raises_in_a_session_fails_that_photo_not_the_batch(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    An unexpected error from one photo's write escaped the shoot's flush and ended run_batch.

    No totals, no on_complete, and the shoot's other analyzed photos were never written. A first-
    pass write that raises is one failed photo; a session write is now the same.
    """
    first, second = tmp_path / "a.cr3", tmp_path / "b.cr3"
    for size, path in enumerate((first, second), start=1):
        path.write_text("x" * size)
    patched_pipeline["write"].side_effect = [RuntimeError("a bug"), True]
    completed: list[BatchTotals] = []
    with pytest.raises(BatchError) as failed:
        run_batch(
            [first, second],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            session_plan=_session_plan([first, second]),
            on_complete=completed.append,
        )
    totals = failed.value.totals
    assert isinstance(totals, BatchTotals)
    assert not totals.interrupted
    assert totals.success == 1
    assert len(totals.failed_files) == 1
    assert totals.failed_files[0].endswith("a.cr3")
    assert completed
