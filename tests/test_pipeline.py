"""Tests for the photo processing pipeline using lightweight stubs."""

import contextlib
import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch
lazy from collections.abc import Generator, Iterator, Sequence
lazy from pathlib import Path

import pytest
from fakes import ANALYSIS_SETTINGS
from loguru import logger
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.exceptions import ModelHTTPError

from photo_tagger.ai import _attach_partial_usage
from photo_tagger.cache import content_cache_key, open_memory_cache
from photo_tagger.errors import BatchError, MetadataReadError
from photo_tagger.failures import FAILURE_METADATA_WRITE, FAILURE_MODEL_API
from photo_tagger.fields import ExtraFields
from photo_tagger.metadata import (
    FIELD_TITLE,
    SOURCE_SIDECAR,
    CaptionValue,
    FieldSources,
    ImageContext,
    PhotoChanges,
    PhotoWrite,
)
from photo_tagger.metadata.undo import UndoJournal
from photo_tagger.models import GeneratedMetadata, InferenceResult, KeywordSet
from photo_tagger.pacing import Pacer, PacingPlan
from photo_tagger.pipeline import (
    AnalysisCallbacks,
    AnalysisConfig,
    BatchTotals,
    ImageOutcome,
    ProcessingOptions,
    analyze_photo,
    run_batch,
)
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.answers import AnswerRequest, CacheSlot, resolve_answer
from photo_tagger.pipeline.batch import _may_hold_copies
from photo_tagger.pipeline.context import (
    BatchContext,
    PhotoRecord,
    UsageAccumulator,
    emit_outcome,
    notify_success,
)
from photo_tagger.pipeline.pairs import EarlierPhotos
from photo_tagger.pipeline.passes import _drain_after_stop, _WorkerHelperPool
from photo_tagger.pipeline.photo import _process_photo, execute_process
from photo_tagger.pipeline.pixels import PhotoPixels
from photo_tagger.settings import (
    InferenceSettings,
    OutputSettings,
    VideoScanSettings,
    VideoSettings,
    to_processing_options,
)
from photo_tagger.vocabulary import Vocabulary
from photo_tagger.vocabulary.matcher import MAX_REPORTED_DROPPED_TERMS
from photo_tagger.vocabulary.sessions import SessionPlan


# Pipeline tests patch every IO call, so the agent value never gets touched.
_FAKE_AGENT = cast("Agent[None, GeneratedMetadata]", object())


def _ctx(
    *,
    options: ProcessingOptions | None = None,
    cache: object | None = None,
    usage: UsageAccumulator | None = None,
) -> BatchContext:
    """Build a minimal BatchContext for unit tests."""
    options = options or ProcessingOptions()
    return BatchContext(
        analyzer=Analyzer(_FAKE_AGENT, options.analysis_config(""), cache=cache),  # type: ignore[arg-type, ty:invalid-argument-type]
        options=options,
        usage=usage or UsageAccumulator(),
    )


@contextlib.contextmanager
def _stub_helper(_et: object | None = None) -> Generator[object]:
    """Stand-in for photo_tagger.metadata.managed_helper that never spawns an exiftool process."""
    yield object()


# The batch modules that open an ExifTool helper of their own.
_HELPER_MODULES = ("batch", "passes", "photo", "sessions")


@contextlib.contextmanager
def _patch_helpers(fake: object) -> Generator[None]:
    """Stand *fake* in for managed_helper in every batch module that opens a helper."""
    with contextlib.ExitStack() as stack:
        for name in _HELPER_MODULES:
            stack.enter_context(patch(f"photo_tagger.pipeline.{name}.managed_helper", fake))
        yield


@pytest.fixture(autouse=True)
def _no_real_exiftool() -> Iterator[None]:
    """Make every test in this file safe to run without an exiftool binary on PATH."""
    with (
        patch("photo_tagger.pipeline.analysis.managed_helper", _stub_helper),
        _patch_helpers(_stub_helper),
    ):
        yield


@pytest.fixture
def stub_image_bytes() -> BinaryContent:
    """Return a tiny placeholder JPEG payload used to short-circuit image preparation."""
    return BinaryContent(data=b"\xff\xd8stub", media_type="image/jpeg")


@pytest.fixture
def patched_pipeline(stub_image_bytes: BinaryContent) -> Any:  # noqa: ANN401
    """Patch every IO collaborator the pipeline uses with deterministic stubs."""
    with (
        patch(
            "photo_tagger.pipeline.pixels.prepare_image_for_agent",
            return_value=stub_image_bytes,
        ),
        patch("photo_tagger.pipeline.pixels.decodes", return_value=True),
        patch(
            "photo_tagger.pipeline.analysis.read_image_context",
            return_value=ImageContext(),
        ),
        patch(
            "photo_tagger.pipeline.answers.analyze_image_with_ai",
            return_value=InferenceResult(
                title="Title",
                description="Description.",
                keywords=["Beach", "Sunset"],
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                seconds=0.1,
            ),
        ) as analyze,
        patch("photo_tagger.metadata.photo_write.write_metadata", return_value=True) as write,
    ):
        yield {"analyze": analyze, "write": write}


def test_process_photo_writes_metadata(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Happy path passes the merged keywords and AI fields to write_metadata."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions()

    assert _process_photo(image, _ctx(options=options)) is True

    write_call = patched_pipeline["write"].call_args
    kwargs = write_call.kwargs
    # Every equality assert in this file is actual-first. The only literal-first comparisons are
    # membership tests (`"Beach" in ...`), which cannot be written the other way round.
    assert kwargs["description"] == "Description."  # NOSONAR S3415
    assert kwargs["title"] == "Title"
    assert kwargs["use_sidecar"] is True
    # Preserving keywords also keeps what a photo sharing the sidecar wrote since the read.
    assert kwargs["keep_current"] is True
    keywords = write_call.args[1]
    assert "Beach" in keywords.subject


@pytest.mark.parametrize(
    ("name", "sidecar"),
    [("img.dng", True), ("img.jpg", False)],
)
def test_process_photo_raw_mode_picks_the_target_per_photo(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    name: str,
    *,
    sidecar: bool,
) -> None:
    """One run over a mixed folder: the DNG gets a sidecar, the JPEG is written in place."""
    image = tmp_path / name
    image.write_text("x")

    assert _process_photo(image, _ctx(options=ProcessingOptions(sidecar_mode="raw"))) is True

    assert patched_pipeline["write"].call_args.kwargs["use_sidecar"] is sidecar


def test_process_photo_both_mode_writes_the_photo_and_the_sidecar(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Mode "both" writes each photo twice, with the payload a sidecar can hold in the .xmp."""
    image = tmp_path / "img.dng"
    image.write_text("x")

    assert _process_photo(image, _ctx(options=ProcessingOptions(sidecar_mode="both"))) is True

    calls = patched_pipeline["write"].call_args_list
    assert [call.kwargs["use_sidecar"] for call in calls] == [False, True]


def test_process_photo_skips_optional_fields_when_disabled(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Disabling write_title / write_description nulls the corresponding kwargs."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(write_description=False, write_title=False)

    _process_photo(image, _ctx(options=options))

    kwargs = patched_pipeline["write"].call_args.kwargs
    assert kwargs["description"] is None
    assert kwargs["title"] is None


@pytest.mark.parametrize(
    ("existing", "written"),
    [
        (("Camera Title", "default"), (None, None)),
        ((None, None), ("Title", "Description.")),
    ],
    ids=["photo-has-both", "photo-has-neither"],
)
def test_process_photo_keeps_a_preserved_caption_the_photo_already_has(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    existing: tuple[str | None, str | None],
    written: tuple[str | None, str | None],
) -> None:
    """Preserving a field keeps what the photo has, and still fills it in where there is none."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(
        preserve_existing_title=True,
        preserve_existing_description=True,
    )
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(existing_title=existing[0], existing_description=existing[1]),
    ):
        _process_photo(image, _ctx(options=options))

    kwargs = patched_pipeline["write"].call_args.kwargs
    assert (kwargs["title"], kwargs["description"]) == written  # NOSONAR S3415


@pytest.mark.parametrize(("mode", "written"), [("raw", "Title"), ("all", None)])
def test_process_photo_keeps_only_a_caption_in_a_file_it_writes(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    mode: str,
    written: str | None,
) -> None:
    """In raw mode a JPEG writes into itself, so its RAW's title in IMG.xmp is not its own."""
    image = tmp_path / "img.jpg"
    image.write_text("x")
    options = ProcessingOptions(preserve_existing_title=True, sidecar_mode=mode)  # type: ignore[arg-type, ty:invalid-argument-type]
    context = ImageContext(
        existing_title="RAW Title",
        captions={FIELD_TITLE: [CaptionValue(value="RAW Title", source=SOURCE_SIDECAR)]},
    )
    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=context):
        _process_photo(image, _ctx(options=options))

    assert patched_pipeline["write"].call_args.kwargs["title"] == written


def test_process_photo_replaces_an_existing_caption_by_default(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Each field answers for itself: keywords merge while the placeholder caption is replaced."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(
            existing_keywords=KeywordSet(subject=["Old"]),
            existing_description="default",
        ),
    ):
        _process_photo(image, _ctx(options=ProcessingOptions()))

    write_call = patched_pipeline["write"].call_args
    assert write_call.kwargs["description"] == "Description."
    assert "Old" in write_call.args[1].subject


def test_process_photo_writes_no_keywords_when_disabled(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """write_keywords=False hands write_metadata an empty KeywordSet, keeping existing tags."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(write_keywords=False)

    _process_photo(image, _ctx(options=options))

    write_call = patched_pipeline["write"].call_args
    written_keywords = write_call.args[1]
    assert written_keywords.subject == []
    assert written_keywords.hierarchical == []
    # Title and description still flow through, so only keywords are suppressed.
    assert write_call.kwargs["title"] == "Title"
    assert write_call.kwargs["description"] == "Description."


def test_a_photo_with_nothing_left_to_write_succeeds_without_a_write(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The empty write failed the photo, and the retry pass paid for a second answer."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(write_keywords=False, write_title=False, write_description=False)

    assert _process_photo(image, _ctx(options=options))

    patched_pipeline["write"].assert_not_called()


def test_process_photo_returns_false_when_write_fails(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """write_metadata returning False bubbles up as a False _process_photo result."""
    patched_pipeline["write"].return_value = False
    image = tmp_path / "img.cr3"
    image.write_text("x")
    assert _process_photo(image, _ctx()) is False


def test_process_photo_fails_without_writing_when_the_metadata_read_fails(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A photo whose metadata could not be read must not get keywords written over it."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    ctx = _ctx()
    with (
        patch(
            "photo_tagger.pipeline.analysis.read_image_context",
            side_effect=MetadataReadError("broken pipe"),
        ) as read,
        pytest.raises(MetadataReadError),
    ):
        _process_photo(image, ctx)
    assert read.call_args.kwargs["strict"] is True
    patched_pipeline["write"].assert_not_called()


@pytest.mark.usefixtures("patched_pipeline")
def test_process_photo_folds_token_usage_into_accumulator(tmp_path: Path) -> None:
    """Passing a shared accumulator records the InferenceResult's tokens and latency."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    usage = UsageAccumulator()

    _process_photo(image, _ctx(usage=usage))

    expected_input = 10
    expected_output = 5
    expected_total = 15
    expected_calls = 1
    assert usage.input_tokens == expected_input
    assert usage.output_tokens == expected_output
    assert usage.total_tokens == expected_total
    assert usage.inference_calls == expected_calls


def test_run_model_folds_partial_usage_when_the_call_fails(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Tokens burned by attempts that ultimately failed still land in the batch's usage totals.

    Regression test: _run_model only called ctx.usage.add() on success, so a run that raised after
    billing several internally-retried attempts silently lost that cost from the summary.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    usage = UsageAccumulator()

    def boom(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        exc = ValueError("model returned invalid structured output")
        _attach_partial_usage(
            exc,
            SimpleNamespace(input_tokens=50, output_tokens=10, total_tokens=60),  # type: ignore[arg-type, ty:invalid-argument-type]
        )
        raise exc

    patched_pipeline["analyze"].side_effect = boom
    ok = execute_process(image, _ctx(usage=usage), index="1/1")

    expected_input = 50
    expected_output = 10
    expected_total = 60
    assert ok is False
    assert usage.input_tokens == expected_input
    assert usage.output_tokens == expected_output
    assert usage.total_tokens == expected_total
    assert usage.inference_calls == 0  # not a completed, usable call


def test_process_photo_dry_run_skips_write_metadata(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """dry_run=True logs the preview and reports success without touching the writer."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(dry_run=True)

    assert _process_photo(image, _ctx(options=options)) is True
    patched_pipeline["write"].assert_not_called()


def test_execute_process_returns_false_on_exception(tmp_path: Path) -> None:
    """Unexpected exceptions inside _process_photo become a logged False result."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    with patch("photo_tagger.pipeline.photo._process_photo", side_effect=RuntimeError("boom")):
        ok = execute_process(image, _ctx(), index="1/1")
    assert ok is False


def test_execute_process_logs_retry_path(tmp_path: Path) -> None:
    """The retry branch is exercised when retry=True is passed."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True):
        ok = execute_process(
            image,
            _ctx(),
            index="1/1",
            retry=True,
        )
    assert ok is True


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


def _outcomes_of_a_batch(images: list[Path], process: Any, **kwargs: Any) -> list[ImageOutcome]:  # noqa: ANN401
    """Run a batch over *images*, whatever it comes to, and return the outcomes it reported."""
    for image in images:
        image.write_text("x")
    outcomes: list[ImageOutcome] = []
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        contextlib.suppress(BatchError),
    ):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_image_result=outcomes.append,
            **kwargs,
        )
    return outcomes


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


class _DictCache:
    """A dict-backed stand-in for InferenceCache used by the stampede tests."""

    def __init__(self) -> None:
        self.store: dict[str, InferenceResult] = {}

    def get(self, key: str) -> InferenceResult | None:
        return self.store.get(key)

    def put(self, key: str, result: InferenceResult, **_kw: object) -> None:
        self.store[key] = result


class _InflightTable(dict[str, threading.Event]):
    """An in-flight table that says when *followers* workers each found a leader to wait for."""

    def __init__(self, followers: int) -> None:
        super().__init__()
        self._followers = followers
        self.all_wait = threading.Event()

    def get(self, key: object, default: Any = None, /) -> Any:  # noqa: ANN401 - as dict.get
        leader = super().get(key, default)
        if leader is not None:
            self._followers -= 1
            if self._followers == 0:
                self.all_wait.set()
        return leader


def _resolve_for_ctx(
    path: Path,
    ctx: BatchContext,
    *,
    contextual_prompt: str,
    content_key: str,
) -> tuple[InferenceResult, bool]:
    assert ctx.analyzer.cache is not None
    request = AnswerRequest(
        source=PhotoPixels(path, None, ctx.analyzer.config),
        agent=ctx.analyzer.agent,
        config=ctx.analyzer.config,
        prompt=contextual_prompt,
        callbacks=AnalysisCallbacks(
            on_inference=ctx.usage.add,
            on_failed_usage=ctx.usage.add_failed_usage,
            on_cache_hit=ctx.usage.add_cache_hit,
            on_repair=ctx.usage.add_repair,
        ),
    )
    resolution = resolve_answer(
        request,
        CacheSlot(ctx.analyzer.cache, content_key),
        (ctx.analyzer.inflight, ctx.analyzer.inflight_lock),
    )
    return resolution.inference, resolution.from_cache


def test_resolve_inference_coordinates_duplicate_content(tmp_path: Path) -> None:
    """
    Concurrent misses on the same content key share one model call.

    Regression test: two workers with identical pixels (burst duplicates, one image in two folders)
    used to both miss the cache and each pay a full inference; only the last put mattered. The first
    worker now leads, the second waits and replays the cache. The leader is held until the follower
    waits for it, so this exercises the real wait-then-replay path rather than a lucky plain cache
    hit.
    """
    calls = {"n": 0}
    leader_started = threading.Event()
    release_leader = threading.Event()

    def slow_analyze(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls["n"] += 1
        leader_started.set()
        release_leader.wait(timeout=5.0)
        return InferenceResult(title="T", description="D", keywords=["K"])

    ctx = _ctx(cache=_DictCache())
    ctx.analyzer.inflight = inflight = _InflightTable(followers=1)
    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=slow_analyze),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        leader = pool.submit(
            _resolve_for_ctx,
            tmp_path / "a.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        assert leader_started.wait(timeout=5.0)
        follower = pool.submit(
            _resolve_for_ctx,
            tmp_path / "b.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        assert inflight.all_wait.wait(timeout=5.0)
        release_leader.set()
        leader_result, leader_from_cache = leader.result(timeout=10.0)
        follower_result, follower_from_cache = follower.result(timeout=10.0)

    assert calls["n"] == 1  # one model call for two photos
    assert leader_from_cache is False
    assert follower_from_cache is True
    assert follower_result.title == leader_result.title == "T"
    assert ctx.usage.cache_hits == 1
    assert ctx.analyzer.inflight == {}  # the coordination entry was cleaned up


def test_resolve_inference_follower_falls_back_when_leader_fails(tmp_path: Path) -> None:
    """A waiting follower takes the lead and pays the call when the leader's inference raises."""
    calls = {"n": 0}
    leader_started = threading.Event()
    release_leader = threading.Event()

    def flaky_analyze(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls["n"] += 1
        if calls["n"] == 1:
            leader_started.set()
            release_leader.wait(timeout=5.0)
            msg = "model exploded"
            raise RuntimeError(msg)
        return InferenceResult(title="Recovered", description="D", keywords=[])

    cache = _DictCache()
    ctx = _ctx(cache=cache)
    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=flaky_analyze),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        leader = pool.submit(
            _resolve_for_ctx,
            tmp_path / "a.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        assert leader_started.wait(timeout=5.0)
        follower = pool.submit(
            _resolve_for_ctx,
            tmp_path / "b.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        release_leader.set()
        assert isinstance(leader.exception(timeout=10.0), RuntimeError)
        follower_result, follower_from_cache = follower.result(timeout=10.0)

    assert calls["n"] == 2  # noqa: PLR2004 - leader failed, follower paid its own call
    assert follower_from_cache is False
    assert follower_result.title == "Recovered"
    assert ctx.analyzer.inflight == {}
    # Cached like a leader's answer, so the next photo with these pixels does not pay again.
    assert cache.store["same-pixels"].title == "Recovered"


def test_one_waiter_takes_over_from_a_failed_leader(tmp_path: Path) -> None:
    """When the leader fails, one waiter calls the model and the others replay its answer."""
    calls = {"n": 0}
    calls_lock = threading.Lock()
    leader_started = threading.Event()
    release_leader = threading.Event()

    def flaky_analyze(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        with calls_lock:
            calls["n"] += 1
            first = calls["n"] == 1
        if first:
            leader_started.set()
            release_leader.wait(timeout=5.0)
            msg = "rate limited"
            raise RuntimeError(msg)
        time.sleep(0.2)  # a real call is slow: the other waiters wake while this one runs
        return InferenceResult(title="Recovered", description="D", keywords=[])

    ctx = _ctx(cache=_DictCache())
    ctx.analyzer.inflight = inflight = _InflightTable(followers=3)
    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=flaky_analyze),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        leader = pool.submit(
            _resolve_for_ctx,
            tmp_path / "a.cr3",
            ctx,
            contextual_prompt="p",
            content_key="px",
        )
        assert leader_started.wait(timeout=5.0)
        waiters = [
            pool.submit(
                _resolve_for_ctx,
                tmp_path / f"{n}.cr3",
                ctx,
                contextual_prompt="p",
                content_key="px",
            )
            for n in range(3)
        ]
        assert inflight.all_wait.wait(timeout=5.0)
        release_leader.set()
        assert isinstance(leader.exception(timeout=10.0), RuntimeError)
        results = [waiter.result(timeout=10.0) for waiter in waiters]

    assert calls["n"] == 2  # noqa: PLR2004 - the failed leader and one new leader
    assert sorted(from_cache for _, from_cache in results) == [False, True, True]
    assert {result.title for result, _ in results} == {"Recovered"}
    assert ctx.analyzer.inflight == {}


def test_a_waiter_pays_its_own_call_when_the_leader_hangs(tmp_path: Path) -> None:
    """A leader still busy past the wait bound does not hold its waiters forever."""
    cache = _DictCache()
    ctx = _ctx(cache=cache)
    hung = threading.Event()
    ctx.analyzer.inflight["px"] = hung  # a leader that never finishes
    answer = InferenceResult(title="Own", description="D", keywords=[])
    with (
        patch("photo_tagger.pipeline.answers._leader_wait_seconds", return_value=0.01),
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", return_value=answer),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
    ):
        result, from_cache = _resolve_for_ctx(
            tmp_path / "b.cr3",
            ctx,
            contextual_prompt="p",
            content_key="px",
        )

    assert (result.title, from_cache) == ("Own", False)
    assert cache.store["px"].title == "Own"
    assert ctx.analyzer.inflight == {"px": hung}  # the leader's entry is still its own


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


def test_process_photo_skips_ai_call_on_cache_hit(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A cache hit reuses the stored InferenceResult and never calls analyze_image_with_ai."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    cached = InferenceResult(
        title="Cached Title",
        description="Cached description.",
        keywords=["Cached"],
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        seconds=2.5,
    )

    class _StubCache:
        def __init__(self) -> None:
            self.put_calls = 0

        def get(self, _key: str) -> InferenceResult:
            return cached

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            self.put_calls += 1

    cache = _StubCache()
    options = ProcessingOptions()

    assert _process_photo(image, _ctx(options=options, cache=cache)) is True

    # The AI call must have been skipped entirely.
    patched_pipeline["analyze"].assert_not_called()
    # And the write call must have used the cached title.
    write_kwargs = patched_pipeline["write"].call_args.kwargs
    assert write_kwargs["title"] == "Cached Title"
    # Cache hits do not re-store the entry.
    assert cache.put_calls == 0


def test_process_photo_writes_to_cache_on_miss(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A cache miss runs the AI call and persists the result via cache.put."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _StubCache:
        def __init__(self) -> None:
            self.put_calls: list[Any] = []

        def get(self, _key: str) -> None:
            return None

        def put(self, key: str, result: InferenceResult, **_kw: object) -> None:
            self.put_calls.append((key, result))

    cache = _StubCache()
    _process_photo(image, _ctx(cache=cache))

    patched_pipeline["analyze"].assert_called_once()
    assert len(cache.put_calls) == 1
    _, stored = cache.put_calls[0]
    assert stored.title == "Title"


def test_process_photo_keys_cache_on_content_hash(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """When exiftool supplies an image-data hash, that is the cache key, not the file hash."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _StubCache:
        def __init__(self) -> None:
            self.put_keys: list[str] = []

        def get(self, _key: str) -> None:
            return None

        def put(self, key: str, _result: InferenceResult, **_kw: object) -> None:
            self.put_keys.append(key)

    cache = _StubCache()
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(content_hash="img-data-hash"),
    ):
        assert _process_photo(image, _ctx(cache=cache)) is True

    assert cache.put_keys == ["img-data-hash"]


def test_process_photo_cache_hit_survives_metadata_write(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A stable image-data hash lets a second embed run hit the cache and skip the model."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    store: dict[str, InferenceResult] = {}

    class _DictCache:
        def get(self, key: str) -> InferenceResult | None:
            return store.get(key)

        def put(self, key: str, result: InferenceResult, **_kw: object) -> None:
            store[key] = result

    options = ProcessingOptions(sidecar_mode="none")
    # Both runs see the same image-data hash even though embedding changed the file bytes.
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(content_hash="stable-hash"),
    ):
        assert _process_photo(image, _ctx(options=options, cache=_DictCache())) is True
        assert _process_photo(image, _ctx(options=options, cache=_DictCache())) is True

    # The model ran only on the first pass; the second was a cache hit on the same content hash.
    patched_pipeline["analyze"].assert_called_once()


def test_process_photo_reads_content_hash_only_when_caching(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """ImageDataHash is requested only when a cache is configured, to avoid wasted hashing."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _StubCache:
        def get(self, _key: str) -> None:
            return None

        def put(self, *_a: Any, **_kw: Any) -> None:  # noqa: ANN401
            return None

    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(),
    ) as read_ctx:
        _process_photo(image, _ctx(cache=_StubCache()))
        assert read_ctx.call_args.kwargs["include_content_hash"] is True

    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(),
    ) as read_ctx:
        _process_photo(image, _ctx())
        assert read_ctx.call_args.kwargs["include_content_hash"] is False


def test_process_photo_survives_cache_get_raising(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A broken cache.get is treated as a miss; the photo still gets written."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _ExplodingCache:
        def __init__(self) -> None:
            self.put_calls = 0

        def get(self, _key: str) -> None:
            msg = "database is locked"
            raise RuntimeError(msg)

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            self.put_calls += 1

    cache = _ExplodingCache()
    ok = _process_photo(image, _ctx(cache=cache))

    assert ok is True
    patched_pipeline["analyze"].assert_called_once()
    # The hash succeeded, get raised, put is still attempted with the fresh result.
    assert cache.put_calls == 1


def test_process_photo_survives_cache_put_raising(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A broken cache.put is logged and swallowed; the photo still succeeds."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _PutExploder:
        def get(self, _key: str) -> None:
            return None

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            msg = "disk full"
            raise OSError(msg)

    ok = _process_photo(image, _ctx(cache=_PutExploder()))

    assert ok is True
    patched_pipeline["write"].assert_called_once()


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


# ---------------------------------------------------------------------------
# _process_photo edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cap", "expected_subjects"),
    [
        (1, ["Alpha"]),  # below the count: excess dropped
        (3, ["Alpha", "Beta", "Gamma"]),  # exactly at the count: nothing trimmed
        (5, ["Alpha", "Beta", "Gamma"]),  # above the count: nothing trimmed
        (None, ["Alpha", "Beta", "Gamma"]),  # no cap configured
    ],
)
def test_process_photo_caps_ai_keywords_before_merging(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    cap: int | None,
    expected_subjects: list[str],
) -> None:
    """max_new_keywords trims the AI keyword list (and only it) before merging, order kept."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Alpha", "Beta", "Gamma"],
    )

    options = ProcessingOptions(max_new_keywords=cap)
    assert _process_photo(image, _ctx(options=options)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == expected_subjects


_EAGLE_PATHS = ["Animal|Bird of Prey", "Animal|Bird of Prey|Golden Eagle"]


@pytest.mark.parametrize(
    ("cap", "subject", "hierarchical"),
    [
        (2, ["Animal", "Bird of Prey", "Golden Eagle", "Cloud"], _EAGLE_PATHS),
        (
            4,
            ["Animal", "Bird of Prey", "Golden Eagle", "Cloud", "Place", "Mountain", "Fog"],
            [*_EAGLE_PATHS, "Place|Mountain"],
        ),
        (
            None,
            ["Golden Eagle", "Cloud", "Mountain", "Fog", "Animal", "Bird of Prey", "Place"],
            [*_EAGLE_PATHS, "Place|Mountain"],
        ),
    ],
)
def test_process_photo_keeps_the_hierarchies_of_the_keywords_under_the_cap(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    cap: int | None,
    subject: list[str],
    hierarchical: list[str],
) -> None:
    """
    The hierarchies come last in an answer, so the cap cut every one of them first.

    A keyword and its hierarchy count as one: the cap keeps both or neither.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=[
            *("Golden Eagle", "Cloud", "Mountain", "Fog"),
            *("Golden Eagle<Bird of Prey<Animal", "Mountain<Place"),
        ],
    )

    assert _process_photo(image, _ctx(options=ProcessingOptions(max_new_keywords=cap))) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == subject
    assert written.hierarchical == hierarchical


def test_process_photo_cuts_hierarchies_to_the_depth_limit(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """max_keyword_depth reaches the write: a 3-level chain is written with 2 levels."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Duck<Bird<Animal", "Pond"],
    )

    options = ProcessingOptions(max_keyword_depth=2)
    assert _process_photo(image, _ctx(options=options)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.hierarchical == ["Animal|Duck"]
    assert written.subject == ["Animal", "Duck", "Pond"]


def test_process_photo_snaps_keywords_onto_the_vocabulary(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A near-miss keyword is written with the catalog's spelling and hierarchy."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["ospreys", "Golden Hour"],
    )

    options = ProcessingOptions(vocabulary=Vocabulary.from_entries(["Animal|Bird|Osprey"]))
    usage = UsageAccumulator()
    assert _process_photo(image, _ctx(options=options, usage=usage)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == ["Animal", "Bird", "Osprey", "Golden Hour"]
    assert written.hierarchical == ["Animal|Bird", "Animal|Bird|Osprey"]
    assert usage.vocabulary_mapped == 1
    assert usage.vocabulary_dropped == {}


def test_process_photo_drops_unknown_keywords_in_strict_mode(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Strict mode writes only catalog terms and records what it rejected."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Osprey", "Golden Hour"],
    )

    options = ProcessingOptions(
        vocabulary=Vocabulary.from_entries(["Osprey"]),
        vocabulary_strict=True,
    )
    usage = UsageAccumulator()
    assert _process_photo(image, _ctx(options=options, usage=usage)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == ["Osprey"]
    assert usage.vocabulary_dropped == {"Golden Hour": 1}


def test_process_photo_applies_the_vocabulary_before_the_cap(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The cap counts keywords that survive the vocabulary, not ones about to be dropped."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Unknown One", "Unknown Two", "Osprey", "Mallard"],
    )

    options = ProcessingOptions(
        vocabulary=Vocabulary.from_entries(["Osprey", "Mallard"]),
        vocabulary_strict=True,
        max_new_keywords=2,
    )
    assert _process_photo(image, _ctx(options=options)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == ["Osprey", "Mallard"]


def test_process_photo_leaves_keywords_alone_without_a_vocabulary(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The snap is skipped entirely when no vocabulary is configured."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    usage = UsageAccumulator()

    assert _process_photo(image, _ctx(usage=usage)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == ["Beach", "Sunset"]
    assert usage.vocabulary_mapped == 0


def test_usage_accumulator_stops_tracking_dropped_terms_past_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run against the wrong vocabulary cannot grow the report without bound."""
    monkeypatch.setattr("photo_tagger.vocabulary.matcher.MAX_TRACKED_DROPPED_TERMS", 2)
    usage = UsageAccumulator()

    usage.add_vocabulary(mapped=0, dropped=["A", "B", "C"])
    usage.add_vocabulary(mapped=1, dropped=["A", "D"])

    assert usage.vocabulary_dropped == {"A": 2, "B": 1}
    assert usage.vocabulary_mapped == 1


def test_process_photo_discards_existing_keywords_when_preserve_false(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """preserve_existing_kw=False replaces rather than merges existing keywords."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["New"],
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        seconds=0.0,
    )
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(existing_keywords=KeywordSet(subject=["Old"])),
    ):
        _process_photo(image, _ctx(options=ProcessingOptions(preserve_existing_kw=False)))

    written_kw = patched_pipeline["write"].call_args.args[1]
    assert "Old" not in written_kw.subject
    assert "New" in written_kw.subject


# ---------------------------------------------------------------------------
# emit_outcome edge cases
# ---------------------------------------------------------------------------


def test_emit_outcome_emits_zeros_when_inference_is_absent(tmp_path: Path) -> None:
    """When _process_photo crashes before setting scratch, outcome fields default to zero."""
    received: list[ImageOutcome] = []
    image = tmp_path / "img.cr3"
    image.write_text("x")

    ctx = _ctx()
    ctx.on_image_result = received.append
    emit_outcome(ctx, image, PhotoRecord(), success=False, retry=False)

    assert len(received) == 1
    outcome = received[0]
    assert outcome.title is None
    assert outcome.keywords == []
    assert outcome.input_tokens == 0
    assert outcome.seconds == 0.0
    # The CSV-report fields fall back to empty too when the scratch is bare.
    assert outcome.written_keywords == []
    assert outcome.existing_keywords == []
    assert outcome.existing_title == ""
    assert outcome.camera_info == {}
    assert outcome.location_tags == {}
    assert outcome.gps_position is None


def test_emit_outcome_includes_context_and_merged_keywords(tmp_path: Path) -> None:
    """A populated scratch flows EXIF, existing, and merged keywords into the outcome."""
    received: list[ImageOutcome] = []
    image = tmp_path / "img.cr3"
    image.write_text("x")
    scratch = PhotoRecord(
        inference=InferenceResult(
            title="T",
            description="D",
            keywords=["Beach"],
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
            seconds=0.5,
        ),
        from_cache=True,
        context=ImageContext(
            existing_keywords=KeywordSet(subject=["Old"]),
            existing_title="Old title",
            existing_description="Old caption",
            location_tags={"XMP:City": "Hamburg"},
            gps_position="53 N, 9 E",
            camera_info={"EXIF:Model": "Canon EOS R5"},
        ),
        merged_keywords=KeywordSet(subject=["Old", "Beach"], hierarchical=["Nature|Beach"]),
    )

    ctx = _ctx()
    ctx.on_image_result = received.append
    emit_outcome(ctx, image, scratch, success=True, retry=False)

    outcome = received[0]
    assert outcome.written_keywords == ["Old", "Beach"]
    assert outcome.hierarchical_keywords == ["Nature|Beach"]
    assert outcome.existing_keywords == ["Old"]
    assert outcome.existing_title == "Old title"
    assert outcome.existing_description == "Old caption"
    assert outcome.camera_info == {"EXIF:Model": "Canon EOS R5"}
    assert outcome.location_tags == {"XMP:City": "Hamburg"}
    assert outcome.gps_position == "53 N, 9 E"
    assert outcome.from_cache is True


@pytest.mark.usefixtures("patched_pipeline")
def test_process_photo_populates_outcome_sink(tmp_path: Path) -> None:
    """_process_photo records context + merged keywords in the scratch for the CSV report."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    rich = ImageContext(
        existing_keywords=KeywordSet(subject=["Old"]),
        camera_info={"EXIF:Model": "Canon EOS R5"},
    )
    scratch = PhotoRecord()
    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=rich):
        _process_photo(image, _ctx(), record=scratch)

    assert scratch.context is rich
    assert scratch.inference is not None
    assert scratch.inference.title == "Title"
    merged = scratch.merged_keywords
    assert merged is not None
    assert "Old" in merged.subject
    assert "Beach" in merged.subject


def test_emit_outcome_swallows_callback_errors(tmp_path: Path) -> None:
    """A broken on_image_result callback must not propagate."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    def boom(_outcome: ImageOutcome) -> None:
        msg = "callback crashed"
        raise RuntimeError(msg)

    # Should not raise.
    ctx = _ctx()
    ctx.on_image_result = boom
    emit_outcome(ctx, image, PhotoRecord(), success=True, retry=False)


def test_emit_outcome_noop_when_callback_is_none(tmp_path: Path) -> None:
    """Passing None as the callback is the normal no-op path."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    emit_outcome(_ctx(), image, PhotoRecord(), success=True, retry=False)


# ---------------------------------------------------------------------------
# _cache_lookup hash failure
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patched_pipeline")
def test_process_photo_survives_hash_failure(tmp_path: Path) -> None:
    """A broken hash_image_file is treated as a cache miss with no put attempt."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _HashFailCache:
        def __init__(self) -> None:
            self.put_calls = 0

        def get(self, _key: str) -> None:
            return None

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            self.put_calls += 1

    cache = _HashFailCache()
    with patch("photo_tagger.cache.hash_image_file", side_effect=OSError("broken")):
        ok = _process_photo(image, _ctx(cache=cache))

    assert ok is True
    # hash failed -> cache_key is None -> put must be skipped.
    assert cache.put_calls == 0


# ---------------------------------------------------------------------------
# Concurrent worker exception path
# ---------------------------------------------------------------------------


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


def test_notify_success_is_a_noop_without_callback(tmp_path: Path) -> None:
    """notify_success returns immediately when no on_success callback is registered."""
    # Must not raise and must not require a callable.
    notify_success(_ctx(), tmp_path / "img.cr3")


def test_notify_success_stays_silent_while_a_session_is_pending(tmp_path: Path) -> None:
    """Nothing is on disk yet during a session's analysis, so the resume list must not grow."""
    notified: list[Path] = []
    ctx = _ctx()
    ctx.on_success = notified.append
    ctx.pending = {}

    notify_success(ctx, tmp_path / "img.cr3")
    assert notified == []

    ctx.pending = None
    notify_success(ctx, tmp_path / "img.cr3")
    assert notified == [tmp_path / "img.cr3"]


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


# The keyword-cap behavior is covered by the parametrized
# test_process_photo_caps_ai_keywords_before_merging above (below/at/above the count, and None).


# ---------------------------------------------------------------------------
# Session mode: analyze a whole shoot, harmonize it, then write
# ---------------------------------------------------------------------------


# The pipeline's own _process_photo, kept aside so tests can patch the name while still running
# the real thing underneath (session tests need the analyze/write split, not a stub).
_real_process_photo = _process_photo


def _session_plan(files: list[Path]) -> SessionPlan:
    """Put every file in one session, as plan_sessions would for a single shoot."""
    return SessionPlan(sessions=[list(files)], index_of=dict.fromkeys(files, 0))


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


def test_process_photo_writes_the_vocabulary_spelling_verbatim(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A lower-case catalog term reaches the file as the catalog spelled it."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["ПТИЦА", "gegenlicht"],
    )
    vocabulary = Vocabulary.from_entries(["птица", "gegenlicht"], fold_plurals=False)

    assert _process_photo(image, _ctx(options=ProcessingOptions(vocabulary=vocabulary))) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.subject == ["птица", "gegenlicht"]


@pytest.mark.parametrize(
    ("depth", "path"),
    [(None, ["Animal|Bird", "Animal|Bird|Osprey"]), (2, ["Animal|Osprey"])],
)
def test_process_photo_files_a_term_under_the_vocabulary_beside_an_older_chain(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    depth: int | None,
    path: list[str],
) -> None:
    """A photo tagged before the vocabulary kept its old chain and got the new parents flat."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    old = ["Wildlife|Raptor", "Wildlife|Raptor|Osprey"]
    context = ImageContext(
        existing_keywords=KeywordSet(
            subject=["Wildlife", "Raptor", "Osprey"],
            hierarchical=list(old),
        ),
    )
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Osprey", "Osprey<Raptor<Wildlife"],
    )
    options = ProcessingOptions(
        vocabulary=Vocabulary.from_entries(["Animal|Bird|Osprey"]),
        max_keyword_depth=depth,
    )

    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=context):
        assert _process_photo(image, _ctx(options=options)) is True

    written = patched_pipeline["write"].call_args.args[1]
    assert written.hierarchical == [*old, *path]


@pytest.mark.parametrize("on_photo", [["Animal|Bird|Sea Hawk"], ["Wildlife|Sea Hawk"]])
def test_process_photo_adds_no_term_for_a_synonym_the_photo_has(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    on_photo: list[str],
) -> None:
    """A photo tagged Wildlife|Sea Hawk gained Wildlife|Osprey, which nothing had generated."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    context = ImageContext(existing_keywords=KeywordSet(hierarchical=list(on_photo)))
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Sky"],
    )
    vocabulary = Vocabulary.from_entries(["Animal|Bird|Osprey {Sea Hawk}"])

    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=context):
        assert _process_photo(image, _ctx(options=ProcessingOptions(vocabulary=vocabulary))) is True

    written = patched_pipeline["write"].call_args.args[1].hierarchical
    assert not [path for path in written if path.endswith("Osprey")]


@pytest.mark.parametrize(
    ("line", "on_photo", "added"),
    [
        # The photo has the whole hierarchy, or a longer cut of it.
        ("Animal|Bird|Osprey", ["Animal|Bird", "Animal|Bird|Osprey"], []),
        ("Animal|Bird|Raptor|Osprey", ["Animal|Bird", "Animal|Bird|Osprey"], []),
        # The vocabulary itself has the short one, so nothing was cut.
        ("Animal|Osprey", ["Animal|Bird", "Animal|Bird|Osprey"], ["Animal|Osprey"]),
    ],
)
def test_process_photo_adds_no_cut_copy_of_a_hierarchy_the_photo_has(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    line: str,
    on_photo: list[str],
    added: list[str],
) -> None:
    """A depth limit filed Osprey a second time, right under Animal, on a photo tagged before it."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    context = ImageContext(existing_keywords=KeywordSet(hierarchical=list(on_photo)))
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="T",
        description="D",
        keywords=["Osprey"],
    )
    options = ProcessingOptions(vocabulary=Vocabulary.from_entries([line]), max_keyword_depth=2)

    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=context):
        assert _process_photo(image, _ctx(options=options)) is True

    written = patched_pipeline["write"].call_args.args[1].hierarchical
    assert [path for path in written if path.endswith("|Osprey") and path not in on_photo] == added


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


def test_process_photo_records_the_write_in_the_undo_journal(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Each successful write is recorded, with whether the target already existed."""
    fresh = tmp_path / "fresh.cr3"
    existing = tmp_path / "existing.cr3"
    for path in (fresh, existing):
        path.write_text("x")
    existing.with_suffix(".xmp").write_text("older sidecar")
    journal = UndoJournal(tmp_path / "run.jsonl")
    ctx = _ctx()
    ctx.journal = journal

    # write_metadata is stubbed, so create the sidecar the way exiftool would.
    def fake_write(image_path: Path, _keywords: KeywordSet, **_kwargs: Any) -> bool:  # noqa: ANN401
        image_path.with_suffix(".xmp").write_text("written")
        return True

    patched_pipeline["write"].side_effect = fake_write
    assert _process_photo(fresh, ctx) is True
    assert _process_photo(existing, ctx) is True

    lines = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert [entry["created"] for entry in lines] == [True, False]
    assert lines[0]["target"] == str(fresh.with_suffix(".xmp"))


def test_process_photo_journals_both_targets(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Undo has to know about each file a "both" save wrote, the photo included."""
    image = tmp_path / "img.dng"
    image.write_text("x")
    journal = UndoJournal(tmp_path / "run.jsonl")
    ctx = _ctx(options=ProcessingOptions(sidecar_mode="both"))
    ctx.journal = journal

    def fake_write(image_path: Path, _keywords: KeywordSet, **kwargs: Any) -> bool:  # noqa: ANN401
        if kwargs["use_sidecar"]:  # the photo's own write makes no sidecar
            image_path.with_suffix(".xmp").write_text("written")
        return True

    patched_pipeline["write"].side_effect = fake_write
    assert _process_photo(image, ctx) is True

    lines = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert [entry["target"] for entry in lines] == [str(image), str(image.with_suffix(".xmp"))]
    # The photo was there before the run; the sidecar is this run's, so undo deletes it.
    assert [entry["created"] for entry in lines] == [False, True]


def test_process_photo_journals_nothing_when_the_write_fails(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Undo must never be told about a write that did not happen."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["write"].return_value = False
    journal = UndoJournal(tmp_path / "run.jsonl")
    ctx = _ctx()
    ctx.journal = journal

    assert _process_photo(image, ctx) is False
    assert journal.entries == 0


_MIXED_SCRIPT_RESULT = InferenceResult(
    title="Decorated陶笛 with Geometric Pattern",
    description="A陶笛 with a geometric pattern rests on a plain white surface.",
    keywords=["陶笛<Wind Instrument", "Geometric Pattern"],
)


def test_process_photo_flags_mixed_script_output(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A model that answered in two writing systems marks the photo for review."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = _MIXED_SCRIPT_RESULT
    ctx = _ctx()
    scratch = PhotoRecord()

    assert _process_photo(image, ctx, record=scratch) is True

    assert scratch.foreign_terms == ["陶笛"]
    assert ctx.usage.flagged_for_review == {image}


def test_process_photo_leaves_clean_output_unflagged(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The usual case costs nothing and says nothing."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    ctx = _ctx()
    scratch = PhotoRecord()

    assert _process_photo(image, ctx, record=scratch) is True

    assert scratch.foreign_terms == []
    assert ctx.usage.flagged_for_review == set()


def test_a_flagged_photo_is_still_written(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Mixed script is sometimes right, so the flag reports rather than withholds the metadata."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = _MIXED_SCRIPT_RESULT

    assert _process_photo(image, _ctx()) is True

    assert patched_pipeline["write"].call_args.kwargs["title"] == _MIXED_SCRIPT_RESULT.title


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


# One first answer plus one repair: the whole point of the option is that it is exactly two.
_WITH_REPAIR = 2

_REPAIRED_RESULT = InferenceResult(
    title="Decorated Ocarina with Geometric Pattern",
    description="An ocarina with a geometric pattern rests on a plain white surface.",
    keywords=["Ocarina<Wind Instrument", "Geometric Pattern"],
    input_tokens=7,
    output_tokens=3,
    total_tokens=10,
    seconds=0.2,
)


def test_repair_is_off_by_default(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A mixed-script answer costs one call and is written as it came unless repair is asked for."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = _MIXED_SCRIPT_RESULT

    assert _process_photo(image, _ctx()) is True

    assert patched_pipeline["analyze"].call_count == 1


def test_repair_costs_nothing_on_a_clean_answer(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Turning the option on must not put a second call on every photo in the batch."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    assert _process_photo(image, _ctx(options=ProcessingOptions(repair_language=True))) is True

    assert patched_pipeline["analyze"].call_count == 1


def test_repair_asks_the_model_again_with_the_same_image(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    stub_image_bytes: BinaryContent,
) -> None:
    """The follow-up quotes the previous answer, names the terms, and carries the photo."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _REPAIRED_RESULT]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    assert _process_photo(image, ctx, record=scratch) is True

    repair_call = patched_pipeline["analyze"].call_args_list[1].kwargs
    assert repair_call["image_bytes"] is stub_image_bytes
    assert "陶笛" in repair_call["user_prompt"]
    assert _MIXED_SCRIPT_RESULT.title in repair_call["user_prompt"]
    assert "English" in repair_call["user_prompt"]
    # The repaired text is what lands on the file, and the flag is gone with it.
    assert patched_pipeline["write"].call_args.kwargs["title"] == _REPAIRED_RESULT.title
    assert scratch.foreign_terms == []
    assert ctx.usage.flagged_for_review == set()


def test_repair_rewrites_the_prompt_in_the_chosen_language(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The follow-up asks for --output-language, not for English."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _REPAIRED_RESULT]
    options = ProcessingOptions(repair_language=True, output_language="Brazilian Portuguese")

    _process_photo(image, _ctx(options=options))

    assert "Brazilian Portuguese" in patched_pipeline["analyze"].call_args.kwargs["user_prompt"]


def test_repair_reports_what_both_calls_cost(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A repaired photo's row must not understate its spend by hiding the first call."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    first = InferenceResult(
        title=_MIXED_SCRIPT_RESULT.title,
        description=_MIXED_SCRIPT_RESULT.description,
        keywords=list(_MIXED_SCRIPT_RESULT.keywords),
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        seconds=0.1,
    )
    patched_pipeline["analyze"].side_effect = [first, _REPAIRED_RESULT]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    _process_photo(image, ctx, record=scratch)

    merged = scratch.inference
    assert merged is not None
    assert merged.total_tokens == first.total_tokens + _REPAIRED_RESULT.total_tokens
    assert merged.seconds == pytest.approx(0.3)
    # Both calls were counted once each on the batch, not folded into one.
    assert ctx.usage.inference_calls == _WITH_REPAIR
    assert ctx.usage.language_repairs == 1


def test_a_repair_that_fails_keeps_the_original_answer(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A photo tagged imperfectly beats a photo not tagged, so the follow-up may fail quietly."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, RuntimeError("boom")]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    assert _process_photo(image, ctx, record=scratch) is True

    assert patched_pipeline["write"].call_args.kwargs["title"] == _MIXED_SCRIPT_RESULT.title
    # Still flagged: nothing was fixed, so the photo is still one to go back to.
    assert scratch.foreign_terms == ["陶笛"]
    assert ctx.usage.language_repairs == 0


def test_a_repair_that_does_not_help_leaves_the_photo_flagged(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A model that answers in two scripts twice gets no third try; the flag does the rest."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _MIXED_SCRIPT_RESULT]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    _process_photo(image, ctx, record=scratch)

    assert patched_pipeline["analyze"].call_count == _WITH_REPAIR
    assert scratch.foreign_terms == ["陶笛"]


def test_a_repair_that_mixes_scripts_again_keeps_the_original_text(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    The photo keeps the answer it was flagged on, and its row counts both calls.

    A second answer that mixes scripts too is no better, and replacing the flagged text with a
    different, also flagged one would leave the person reviewing something the check never saw.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    mixed_again = replace(
        _REPAIRED_RESULT,
        title="Painted陶器 Ocarina",
        description="A painted ocarina.",
    )
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, mixed_again]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    _process_photo(image, ctx, record=scratch)

    inference = scratch.inference
    assert inference is not None
    assert inference.title == _MIXED_SCRIPT_RESULT.title
    assert inference.total_tokens == _MIXED_SCRIPT_RESULT.total_tokens + mixed_again.total_tokens


def test_a_repair_that_came_back_mixed_is_not_paid_for_again_on_a_rerun(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    A photo that shows foreign text (a sign) comes back mixed every time it is asked again.

    The original stays cached, so each rerun with --repair-language paid the repair once more.
    """
    from photo_tagger.cache import InferenceCache  # noqa: PLC0415

    image = tmp_path / "img.cr3"
    image.write_text("x")
    mixed_again = replace(_REPAIRED_RESULT, title="Painted陶器 Ocarina")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, mixed_again]
    options = ProcessingOptions(repair_language=True)
    with (
        InferenceCache(tmp_path / "cache.sqlite", model_name="m") as cache,
        patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"),
    ):
        _process_photo(image, _ctx(options=options, cache=cache))
        assert cache.repair_tried("key") is True
        rerun = PhotoRecord()
        _process_photo(image, _ctx(options=options, cache=cache), record=rerun)

    # The model call and its one repair; the rerun replays the cache with no call at all.
    assert patched_pipeline["analyze"].call_count == _WITH_REPAIR
    assert rerun.from_cache is True
    assert rerun.inference is not None
    assert rerun.inference.title == _MIXED_SCRIPT_RESULT.title


def _mixed_cache() -> tuple[Any, dict[str, InferenceResult]]:
    """Return a cache already holding a mixed-script answer under "key", and its store."""
    stored: dict[str, InferenceResult] = {"key": _MIXED_SCRIPT_RESULT}
    cache = cast(
        "Any",
        SimpleNamespace(
            get=stored.get,
            put=lambda key, result, **_kw: stored.__setitem__(key, result),
        ),
    )
    return cache, stored


def test_a_cached_mixed_answer_is_repaired_when_the_setting_is_on(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """An answer cached before --repair-language was turned on is fixed, and the fix is stored."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_REPAIRED_RESULT]
    cache, stored = _mixed_cache()
    ctx = _ctx(options=ProcessingOptions(repair_language=True), cache=cache)
    scratch = PhotoRecord()

    with patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"):
        _process_photo(image, ctx, record=scratch)

    assert patched_pipeline["analyze"].call_count == 1
    assert stored["key"].title == _REPAIRED_RESULT.title
    assert scratch.inference is not None
    assert scratch.inference.total_tokens == _REPAIRED_RESULT.total_tokens
    assert scratch.from_cache is False
    # A repaired answer paid for a call, so it is no cache hit as well.
    assert ctx.usage.cache_hits == 0


def test_a_cached_mixed_answer_of_one_shot_is_repaired_once(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Two workers that replay one cached answer (a RAW+JPEG pair) pay for one repair of it.

    Each repaired it for itself: the shot cost two calls, and could get two different answers.
    """
    from photo_tagger.cache import InferenceCache  # noqa: PLC0415

    files = [tmp_path / "a.cr3", tmp_path / "b.cr3"]
    for path in files:
        path.write_text("x")
    calls: list[str] = []
    second_call = threading.Event()

    def repair(**kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls.append(kwargs["user_prompt"])
        if len(calls) > 1:
            second_call.set()
        second_call.wait(timeout=0.3)  # long enough for the other worker to ask as well
        return _REPAIRED_RESULT

    patched_pipeline["analyze"].side_effect = repair
    with (
        InferenceCache(tmp_path / "cache.sqlite", model_name="m") as cache,
        patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"),
    ):
        cache.put("key", _MIXED_SCRIPT_RESULT)
        totals = run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(repair_language=True),
            cache=cache,
            workers=2,
        )

    assert len(calls) == 1
    assert (totals.language_repairs, totals.cache_hits) == (1, 1)
    titles = [call.kwargs["title"] for call in patched_pipeline["write"].call_args_list]
    assert titles == [_REPAIRED_RESULT.title] * 2


def test_a_cached_mixed_answer_is_replayed_as_is_without_the_setting(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """With repair off, a cache hit costs nothing, mixed or not."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    cache, stored = _mixed_cache()
    ctx = _ctx(options=ProcessingOptions(), cache=cache)

    with patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"):
        _process_photo(image, ctx)

    patched_pipeline["analyze"].assert_not_called()
    assert stored["key"] is _MIXED_SCRIPT_RESULT


def test_the_cache_stores_the_repaired_answer(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A rerun replays the fixed text and never pays for the second call again."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _REPAIRED_RESULT]
    stored: dict[str, InferenceResult] = {}
    cache = cast(
        "Any",
        SimpleNamespace(
            get=stored.get,
            put=lambda key, result, **_kw: stored.__setitem__(key, result),
        ),
    )
    ctx = _ctx(options=ProcessingOptions(repair_language=True), cache=cache)

    with patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"):
        _process_photo(image, ctx)

    assert stored["key"].title == _REPAIRED_RESULT.title


def test_run_batch_pays_one_model_call_for_copies_without_a_cache_file(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Two files of one size are keyed by their pixels in memory, and the copy reuses the answer."""
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for path in files:
        path.write_text("x")

    totals = run_batch(files, agent=_FAKE_AGENT, options=ProcessingOptions())

    assert totals.success == len(files)
    assert patched_pipeline["analyze"].call_count == 1
    assert totals.cache_hits == 1


def test_run_batch_hashes_nothing_when_no_two_files_share_a_size(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Without a possible copy, the run opens no cache, so no photo pays for an image hash."""
    files = [tmp_path / f"img{i}.cr3" for i in range(2)]
    for size, path in enumerate(files, start=1):
        path.write_text("x" * size)

    with patch("photo_tagger.pipeline.batch.open_memory_cache") as opened:
        run_batch(files, agent=_FAKE_AGENT, options=ProcessingOptions())

    opened.assert_not_called()
    assert patched_pipeline["analyze"].call_count == len(files)


def _pair(tmp_path: Path) -> tuple[Path, Path]:
    """Make a RAW and a JPEG of one name, of different sizes so they are no copies."""
    raw, jpeg = tmp_path / "IMG_1.NEF", tmp_path / "IMG_1.JPG"
    raw.write_text("raw bytes")
    jpeg.write_text("jpeg")
    return raw, jpeg


def test_run_batch_analyzes_a_raw_jpeg_pair_once_from_the_jpeg(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Both files get the one answer, and the model sees the JPEG, the camera's own rendering."""
    raw, jpeg = _pair(tmp_path)
    taken = {raw: 1, jpeg: 1}

    with (
        patch("photo_tagger.pipeline.pairs._camera_times", return_value=taken),
        patch("photo_tagger.pipeline.pixels.read_content_hash", return_value=None),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent") as prepare,
    ):
        totals = run_batch([raw, jpeg], agent=_FAKE_AGENT, options=ProcessingOptions())

    assert totals.success == 2  # noqa: PLR2004 - the two files of the pair
    assert patched_pipeline["analyze"].call_count == 1
    assert totals.cache_hits == 1
    assert [call.args[0] for call in prepare.call_args_list] == [jpeg]
    titles = {call.kwargs["title"] for call in patched_pipeline["write"].call_args_list}
    assert titles == {"Title"}


@pytest.mark.parametrize("workers", [1, 2])
def test_run_batch_pays_one_call_for_a_pair_in_either_order(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    workers: int,
) -> None:
    """NEF sorts after JPG, so the JPEG often runs first; on two workers the two run at once."""
    raw, jpeg = _pair(tmp_path)

    with (
        patch("photo_tagger.pipeline.pairs._camera_times", return_value={raw: 1, jpeg: 1}),
        patch("photo_tagger.pipeline.pixels.read_content_hash", return_value=None),
    ):
        totals = run_batch(
            [jpeg, raw],
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            workers=workers,
            agent_factory=lambda: _FAKE_AGENT,
        )

    assert totals.success == 2  # noqa: PLR2004 - the two files of the pair
    assert patched_pipeline["analyze"].call_count == 1


def test_a_raw_whose_jpeg_does_not_decode_is_analyzed_from_itself(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A JPEG cut short by a card copy fails alone; its RAW is still tagged, from its own pixels."""
    raw, jpeg = _pair(tmp_path)

    with (
        patch("photo_tagger.pipeline.pairs._camera_times", return_value={raw: 1, jpeg: 1}),
        patch("photo_tagger.pipeline.pixels.decodes", return_value=False),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent") as prepare,
    ):
        analyzer = Analyzer(
            _FAKE_AGENT,
            ProcessingOptions().analysis_config(""),
            stand_ins={raw: jpeg},
        )
        analyzer.analyze(raw)

    assert [call.args[0] for call in prepare.call_args_list] == [raw]


def test_run_batch_tells_the_writer_which_raw_a_jpeg_shares_its_sidecar_with(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """By name alone, pairing on or off: the sidecar is shared by name either way."""
    raw, jpeg = _pair(tmp_path)

    run_batch([jpeg, raw], agent=_FAKE_AGENT, options=ProcessingOptions(pair_raw_jpeg=False))

    seeds = {
        call.args[0]: call.kwargs["seed_from"] for call in patched_pipeline["write"].call_args_list
    }
    assert seeds == {jpeg: raw, raw: None}


def _shared_sidecar_warnings(
    photos: list[Path],
    options: ProcessingOptions,
    *,
    taken: dict[Path, Any] | None = None,
    earlier: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    """Run a batch, and return what each warning about a shared sidecar says."""
    warnings: list[dict[str, Any]] = []
    handler = logger.add(
        lambda message: warnings.append(message.record["extra"]),
        filter=lambda record: record["message"] == "photos_share_a_sidecar",
        level="WARNING",
    )
    try:
        with (
            patch("photo_tagger.pipeline.pairs._camera_times", return_value=taken or {}),
            patch("photo_tagger.pipeline.pixels.read_content_hash", return_value=None),
            contextlib.suppress(BatchError),  # a made-up clip does not decode
        ):
            answered = EarlierPhotos()
            for path in earlier:
                answered.add(path)
            run_batch(photos, agent=_FAKE_AGENT, options=options, earlier=answered)
    finally:
        logger.remove(handler)
    return warnings


@pytest.mark.usefixtures("patched_pipeline")
def test_a_batch_warns_once_about_photos_of_one_name_that_share_a_sidecar(tmp_path: Path) -> None:
    """A receipt read "A dog on a beach": the second photo's title replaced it in IMG_7.xmp."""
    names = ("IMG_7.jpg", "IMG_7.png", "IMG_8.jpg", "IMG_8.tif", "IMG_9.jpg", "IMG_9.mov")
    photos = [tmp_path / name for name in names]
    for size, photo in enumerate(photos, start=1):
        photo.write_bytes(b"x" * size)

    [warning] = _shared_sidecar_warnings(photos, ProcessingOptions())

    assert warning["photos"] == len(["IMG_7.jpg", "IMG_7.png", "IMG_8.jpg", "IMG_8.tif"])
    assert warning["example"] == ["IMG_7.jpg", "IMG_7.png"]
    assert "--sidecar-mode raw" in warning["hint"]
    # Embedded, each photo holds its own title.
    assert _shared_sidecar_warnings(photos, ProcessingOptions(sidecar_mode="raw")) == []


@pytest.mark.usefixtures("patched_pipeline")
def test_a_raw_jpeg_pair_may_share_its_sidecar(tmp_path: Path) -> None:
    """One shot has one answer; with pairing off, every pair of a folder would get the warning."""
    raw, jpeg = _pair(tmp_path)

    paired = _shared_sidecar_warnings([raw, jpeg], ProcessingOptions(), taken={raw: 1, jpeg: 1})
    assert paired == []
    unpaired = ProcessingOptions(pair_raw_jpeg=False)
    assert _shared_sidecar_warnings([raw, jpeg], unpaired) == []
    # A camera's RAW and a phone's JPEG of one name, by their capture times.
    [warning] = _shared_sidecar_warnings(
        [raw, jpeg],
        ProcessingOptions(),
        taken={raw: 1, jpeg: 2},
    )
    assert warning["example"] == ["IMG_1.NEF", "IMG_1.JPG"]


@pytest.mark.usefixtures("patched_pipeline")
@pytest.mark.parametrize(
    ("options", "together"),
    [
        # The JPEG embeds, so the two RAWs are the ones that meet.
        (ProcessingOptions(sidecar_mode="raw"), ["IMG_1.NEF", "IMG_1.DNG"]),
        (ProcessingOptions(), ["IMG_1.NEF", "IMG_1.JPG", "IMG_1.DNG"]),
        (ProcessingOptions(pair_raw_jpeg=False), ["IMG_1.NEF", "IMG_1.JPG", "IMG_1.DNG"]),
    ],
    ids=["raw mode", "one sidecar for all", "pairing off"],
)
def test_a_pair_does_not_hide_another_photo_of_its_name(
    tmp_path: Path,
    options: ProcessingOptions,
    together: list[str],
) -> None:
    """The pair was left out of the count, and with it the photo that the other one meets."""
    raw, jpeg = _pair(tmp_path)
    other = tmp_path / "IMG_1.DNG"
    other.write_text("another shot")

    [warning] = _shared_sidecar_warnings(
        [raw, jpeg, other],
        options,
        taken={raw: 1, jpeg: 1, other: 2},
    )

    assert (warning["photos"], warning["example"]) == (len(together), together)


@pytest.mark.usefixtures("patched_pipeline")
def test_a_partner_from_an_earlier_batch_does_not_hide_a_shared_sidecar(tmp_path: Path) -> None:
    """A watch pairs the JPEG with the RAW it tagged before; the PNG beside it is no part of it."""
    raw, jpeg = _pair(tmp_path)
    receipt, converted = tmp_path / "IMG_1.png", tmp_path / "IMG_1.DNG"
    receipt.write_text("a receipt")
    converted.write_text("the RAW as a DNG")
    taken = {raw: 1, jpeg: 1, converted: 1}

    [warning] = _shared_sidecar_warnings(
        [jpeg, receipt],
        ProcessingOptions(),
        taken=taken,
        earlier=[raw],
    )
    assert warning["example"] == ["IMG_1.JPG", "IMG_1.png"]
    # Three files of one shot, which get one answer.
    one_shot = [converted, jpeg]
    assert _shared_sidecar_warnings(one_shot, ProcessingOptions(), taken=taken, earlier=[raw]) == []


@pytest.mark.usefixtures("patched_pipeline")
@pytest.mark.parametrize(
    "names",
    [
        ["img_7.png", "IMG_7.jpg"],
        # In capitals its name is STRASSE: the same one on a Mac's disk, another on Windows.
        ["straße.png", "Straße.jpg"],
        ["straße.png", "STRASSE.jpg"],
        # No letter in the suffix to try in another case.
        ["img_7.001", "IMG_7.002"],
    ],
    ids=["ASCII", "sharp s", "sharp s in capitals", "digits as the suffix"],
)
def test_names_that_differ_in_case_share_a_sidecar_where_the_disk_takes_them_for_one(
    tmp_path: Path,
    names: list[str],
) -> None:
    """On macOS, img_7.xmp and IMG_7.xmp are one file; on a Linux disk they are two."""
    photos = [tmp_path / name for name in names]
    for size, photo in enumerate(photos, start=1):
        photo.write_bytes(b"x" * size)
    first, second = (photo.with_suffix(".xmp") for photo in photos)
    first.touch()
    one_sidecar = second.exists()
    first.unlink()

    warnings = _shared_sidecar_warnings(photos, ProcessingOptions())

    assert [warning["example"] for warning in warnings] == ([names] if one_sidecar else [])


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("batches", "source"),
    [
        (["JPG", "NEF"], "JPG"),
        (["NEF", "JPG"], "NEF"),
        # A file whose write failed comes again alone.
        (["NEF:unwritten JPG", "NEF"], "JPG"),
        (["NEF JPG:unwritten", "JPG"], "JPG"),
        (["JPG:unwritten", "NEF", "JPG"], "JPG"),
        (["JPG", "NEF:unwritten", "NEF"], "JPG"),
        (["NEF:unwritten", "JPG", "NEF"], "NEF"),
        (["NEF", "JPG:unwritten", "JPG"], "NEF"),
        (["NEF", "JPG:unwritten", "OTHER", "JPG"], "NEF"),
        (["NEF:unwritten", "JPG:unwritten", "NEF", "JPG"], "NEF"),
        # A file that was cut short comes again whole.
        (["NEF JPG:cut", "JPG"], "NEF"),
        (["JPG:cut", "NEF", "JPG"], "NEF"),
        (["NEF:cut", "JPG", "NEF"], "JPG"),
        # Both come together after one of them failed.
        (["NEF:unwritten", "NEF JPG"], "NEF"),
        (["NEF:down", "NEF JPG", "DNG"], "JPG"),
        # A second RAW: a DNG made from the first.
        (["NEF JPG", "DNG"], "JPG"),
        (["NEF", "JPG", "DNG"], "NEF"),
        (["NEF", "DNG", "JPG"], "NEF"),
        (["NEF JPG:cut", "DNG", "JPG"], "NEF"),
        (["JPG:cut", "NEF:unwritten", "DNG", "NEF JPG"], "NEF"),
    ],
)
def test_a_watch_asks_once_for_a_shot_however_its_files_come(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    batches: list[str],
    source: str,
    workers: int,
) -> None:
    """A second call costs money, and its answer has other words than the shot's other files."""
    files = {kind: tmp_path / f"IMG_1.{kind}" for kind in ("NEF", "JPG", "DNG")}
    files["OTHER"] = tmp_path / "IMG_2.JPG"
    for size, file in enumerate(files.values(), start=1):
        file.write_bytes(b"x" * size)
    state = dict.fromkeys(files.values(), "")
    asked: list[Path] = []
    answer = patched_pipeline["analyze"].return_value

    def _show(path: Path, **_kwargs: object) -> Path:
        if state[path] == "cut":
            msg = "image file is truncated"
            raise OSError(msg)
        return path

    def _ask(*, image_bytes: Path, **_kwargs: object) -> InferenceResult:
        if "down" in state.values():
            msg = "the server is down"
            raise ConnectionError(msg)
        asked.append(image_bytes)
        return answer

    patched_pipeline["analyze"].side_effect = _ask
    patched_pipeline["write"].side_effect = lambda path, *_a, **_k: state[path] != "unwritten"
    earlier = EarlierPhotos()
    cache = open_memory_cache()
    assert cache is not None
    with (
        cache,
        patch(
            "photo_tagger.pipeline.pairs._camera_times",
            side_effect=lambda paths, **_kwargs: dict.fromkeys(paths, 1),
        ),
        patch("photo_tagger.pipeline.pixels.read_content_hash", return_value=None),
        patch(
            "photo_tagger.pipeline.pixels.decodes",
            side_effect=lambda path, _size: state[path] != "cut",
        ),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", side_effect=_show),
    ):
        for batch in batches:
            photos = []
            for photo in batch.split():
                kind, _, trouble = photo.partition(":")
                state[files[kind]] = trouble
                photos.append(files[kind])
            with contextlib.suppress(BatchError):
                run_batch(
                    photos,
                    agent=_FAKE_AGENT,
                    options=ProcessingOptions(),
                    workers=workers,
                    agent_factory=lambda: _FAKE_AGENT,
                    cache=cache,
                    earlier=earlier,
                )

    assert [path for path in asked if path != files["OTHER"]] == [files[source]]


def test_an_answer_that_is_not_cached_is_none_to_replay(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A photo with a hint of its own skips the cache, so its RAW must not look for it there."""
    jpeg = _pair(tmp_path)[1]
    earlier = EarlierPhotos()
    config = replace(ProcessingOptions().analysis_config(""), hint="A heron", bypass_cache_all=True)
    analyzer = Analyzer(
        _FAKE_AGENT,
        config,
        cache=open_memory_cache(),
        earlier=earlier,
        owned=True,
    )

    with analyzer:
        analyzer.analyze(jpeg)

    assert patched_pipeline["analyze"].call_count == 1
    assert earlier.snapshot() == ()


def test_run_batch_keeps_a_pair_taken_at_two_times_apart(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A RAW and a JPEG that only share a name are two photos, each analyzed from itself."""
    raw, jpeg = _pair(tmp_path)

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value={raw: 1, jpeg: 2}):
        run_batch([raw, jpeg], agent=_FAKE_AGENT, options=ProcessingOptions())

    assert patched_pipeline["analyze"].call_count == 2  # noqa: PLR2004 - one call per file


def test_run_batch_without_pairing_analyzes_each_file(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """--no-pair-raw-jpeg reads no capture times and pays a call per file, as before."""
    raw, jpeg = _pair(tmp_path)

    with patch("photo_tagger.pipeline.pairs._camera_times") as read:
        run_batch([raw, jpeg], agent=_FAKE_AGENT, options=ProcessingOptions(pair_raw_jpeg=False))

    read.assert_not_called()
    assert patched_pipeline["analyze"].call_count == 2  # noqa: PLR2004 - one call per file


def test_analyzer_answers_a_raw_from_its_stand_in(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The RAW is shown the JPEG's pixels and keyed by them, so it replays the JPEG's answer."""
    raw, jpeg = tmp_path / "IMG_1.NEF", tmp_path / "IMG_1.JPG"
    raw.write_text("raw bytes")
    jpeg.write_text("jpeg")
    analyzer = Analyzer(
        _FAKE_AGENT,
        ProcessingOptions().analysis_config(""),
        cache=open_memory_cache(),
        stand_ins={raw: jpeg},
        owned=True,
    )

    with (
        patch("photo_tagger.pipeline.pixels.read_content_hash", return_value=None),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent") as prepare,
        analyzer,
    ):
        analyzer.analyze(jpeg)
        replayed = analyzer.analyze(raw)

    assert patched_pipeline["analyze"].call_count == 1
    assert replayed.from_cache is True
    assert [call.args[0] for call in prepare.call_args_list] == [jpeg]


def test_may_hold_copies_skips_a_file_it_cannot_stat(tmp_path: Path) -> None:
    """A file gone before the run starts fails later, as before; it is no copy of anything."""
    present = tmp_path / "a.cr3"
    present.write_text("x")
    assert _may_hold_copies([present, tmp_path / "gone.cr3"]) is False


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


def test_process_photo_writes_the_copyright_fields_with_the_capture_year(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The notice is filled from the photo's own tags, read with the rest of its context."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(
        extra_fields=ExtraFields(
            artist="Ada Lovelace",
            notice="Copyright (c) {year} {artist}",
            marked=True,
        ),
    )

    context = ImageContext(
        field_sources=FieldSources(image={"EXIF:DateTimeOriginal": "2019:07:14 10:32:11"}),
    )
    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=context) as read:
        assert _process_photo(image, _ctx(options=options)) is True

    assert "EXIF:DateTimeOriginal" in read.call_args.kwargs["field_tags"]
    extra = patched_pipeline["write"].call_args.kwargs["extra"]
    assert extra["EXIF:Copyright"] == "Copyright (c) 2019 Ada Lovelace"
    assert extra["XMP-dc:Creator"] == "Ada Lovelace"
    assert extra["XMP-xmpRights:Marked"] == "True"


def test_process_photo_writes_no_extra_tags_by_default(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A run that asked for no copyright touches no copyright tag."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    assert _process_photo(image, _ctx(options=ProcessingOptions())) is True

    assert patched_pipeline["write"].call_args.kwargs["extra"] == {}


def test_process_photo_keeps_a_notice_the_photo_already_has(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """With preserve on (the default), a tagged photo keeps its own notice and credit."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    options = ProcessingOptions(extra_fields=ExtraFields(artist="Ada", notice="(c) {year}"))
    kept = {"XMP:Rights": "(c) 2011", "XMP:Creator": "Grace"}
    context = ImageContext(field_sources=FieldSources(sidecar=kept))

    with patch("photo_tagger.pipeline.analysis.read_image_context", return_value=context):
        assert _process_photo(image, _ctx(options=options)) is True

    assert patched_pipeline["write"].call_args.kwargs["extra"] == {}


def test_process_photo_ignores_a_notice_in_a_file_it_does_not_write(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """An embedded save still stamps a photo whose only notice sits in a sidecar."""
    image = tmp_path / "img.jpg"
    image.write_text("x")
    options = ProcessingOptions(
        extra_fields=ExtraFields(notice="(c) {year}"),
        sidecar_mode="none",
    )
    sources = FieldSources(
        image={"EXIF:DateTimeOriginal": "2019:01:02 03:04:05"},
        sidecar={"XMP:Rights": "(c) 2011"},
    )

    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(field_sources=sources),
    ):
        assert _process_photo(image, _ctx(options=options)) is True

    assert patched_pipeline["write"].call_args.kwargs["extra"]["EXIF:Copyright"] == "(c) 2019"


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


def test_execute_process_skips_a_photo_when_the_rest_is_cancelled(
    tmp_path: Path,
) -> None:
    """A cancelled rest means the run is ending, so the photo is never touched."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    pacer = Pacer(PacingPlan(duty_percent=50))
    pacer.cancel()
    ctx = _ctx()
    ctx.pacer = pacer

    with patch("photo_tagger.pipeline.photo._process_photo", return_value=True) as proc:
        ok = execute_process(image, ctx, index="1/1")

    assert ok is False
    assert proc.call_count == 0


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


_HASHED = ImageContext(content_hash="pixels")
_FRESH = InferenceResult(title="Fresh", description="D.", keywords=["New"])
_STALE = InferenceResult(title="Stale", description="D.", keywords=["Old"])


def _analyze(
    tmp_path: Path,
    config: AnalysisConfig,
    *,
    cache: _DictCache | None = None,
    callbacks: AnalysisCallbacks | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run analyze_photo with every I/O stubbed; return the analysis and the model's arguments."""
    seen: dict[str, Any] = {}

    def fake_model(**kwargs: Any) -> InferenceResult:  # noqa: ANN401
        seen.update(kwargs)
        return _FRESH

    with (
        patch("photo_tagger.pipeline.analysis.read_image_context", return_value=_HASHED) as read,
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=fake_model),
    ):
        analysis = analyze_photo(
            tmp_path / "a.jpg",
            _FAKE_AGENT,
            config,
            cache=cast("Any", cache),
            callbacks=callbacks,
        )
    seen["include_content_hash"] = read.call_args.kwargs["include_content_hash"]
    return analysis, seen


def test_analyze_photo_refresh_skips_the_cached_answer_but_stores_the_new_one(
    tmp_path: Path,
) -> None:
    """The GUI's refresh replaces a bad cached answer instead of replaying it."""
    cache = _DictCache()
    key = content_cache_key(tmp_path / "a.jpg", "pixels")
    assert key is not None
    cache.store[key] = _STALE

    analysis, seen = _analyze(tmp_path, AnalysisConfig(bypass_cache_read=True), cache=cache)

    assert seen["user_prompt"]
    assert analysis.inference == _FRESH
    assert not analysis.from_cache
    assert cache.store[key] == _FRESH


def test_analyze_photo_with_a_one_off_hint_leaves_the_cache_alone(tmp_path: Path) -> None:
    """A per-photo hint neither replays nor overwrites the answer cached without it."""
    cache = _DictCache()
    key = content_cache_key(tmp_path / "a.jpg", "pixels")
    assert key is not None
    cache.store[key] = _STALE

    analysis, seen = _analyze(tmp_path, AnalysisConfig(bypass_cache_all=True), cache=cache)

    assert analysis.inference == _FRESH
    assert cache.store == {key: _STALE}
    # No cache key is needed, so the read skips the content hash.
    assert seen["include_content_hash"] is False


def test_analyze_photo_puts_the_hint_before_the_vocabulary(tmp_path: Path) -> None:
    """A hint rebuilds the prompt from the raw one, so the hint comes before the vocabulary."""
    vocabulary = Vocabulary.from_entries(["Osprey"])
    config = AnalysisConfig(
        user_prompt="Already built.",
        raw_user_prompt="Describe.",
        hint="Shot at dawn",
        vocabulary=vocabulary,
    )

    _analysis, seen = _analyze(tmp_path, config)

    prompt = seen["user_prompt"]
    assert "Already built." not in prompt
    assert prompt.index("Describe.") < prompt.index("Shot at dawn") < prompt.index("Osprey")


def test_analyze_photo_without_a_hint_uses_the_built_prompt(tmp_path: Path) -> None:
    """The raw prompt only matters when a hint has to be slotted in."""
    config = AnalysisConfig(user_prompt="Already built.", raw_user_prompt="Describe.")

    _analysis, seen = _analyze(tmp_path, config)

    assert "Already built." in seen["user_prompt"]
    assert "Describe." not in seen["user_prompt"]


def test_analyze_photo_hands_over_the_context_before_the_model_runs(tmp_path: Path) -> None:
    """The caller gets the read context even when the model call fails afterwards."""
    received: list[ImageContext] = []

    with (
        patch("photo_tagger.pipeline.analysis.read_image_context", return_value=_HASHED),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        patch(
            "photo_tagger.pipeline.answers.analyze_image_with_ai",
            side_effect=TimeoutError("slow"),
        ),
        pytest.raises(TimeoutError),
    ):
        analyze_photo(
            tmp_path / "a.jpg",
            _FAKE_AGENT,
            AnalysisConfig(),
            callbacks=AnalysisCallbacks(on_context=received.append),
        )

    assert received == [_HASHED]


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


def test_a_cached_answer_survives_a_repair_whose_image_cannot_be_prepared(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A good cached answer was lost to a decoder error in the optional repair step."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    cache, _stored = _mixed_cache()
    ctx = _ctx(options=ProcessingOptions(repair_language=True), cache=cache)
    with (
        patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"),
        patch(
            "photo_tagger.pipeline.pixels.prepare_image_for_agent",
            side_effect=OSError("decoder"),
        ),
    ):
        assert _process_photo(image, ctx)
    patched_pipeline["analyze"].assert_not_called()


def test_a_foreign_keyword_the_vocabulary_drops_costs_no_repair(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Nothing foreign reaches the file, so there is nothing to repair or flag.

    The check used to look at the raw keywords, so a term the strict vocabulary dropped still cost a
    second model call and flagged the photo.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="An ocarina on a table",
        description="A small clay ocarina lies on a wooden table by the window.",
        keywords=["Ocarina", "陶笛"],
    )
    options = ProcessingOptions(
        vocabulary=Vocabulary.from_entries(["Ocarina"]),
        vocabulary_strict=True,
        repair_language=True,
    )
    record = PhotoRecord()
    assert _process_photo(image, _ctx(options=options), record=record) is True
    assert patched_pipeline["analyze"].call_count == 1
    assert record.foreign_terms == []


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


def test_the_table_of_analysis_settings_is_complete() -> None:
    """The tests that follow each setting through the bundles are as good as this table."""
    # The prompt, which each frontend builds itself, what follows from the copyright templates,
    # and what one photo asks for.
    not_settings = {
        "user_prompt",
        "raw_user_prompt",
        "field_tags",
        "hint",
        "bypass_cache_read",
        "bypass_cache_all",
    }
    defaults = {spec.name: spec.default for spec in fields(AnalysisConfig)}

    assert ANALYSIS_SETTINGS.keys() == defaults.keys() - not_settings
    assert [name for name, value in ANALYSIS_SETTINGS.items() if value == defaults[name]] == []


def test_every_analysis_setting_of_a_cli_run_reaches_the_analysis() -> None:
    """Every analysis setting comes from the settings groups, and the prompt from the caller."""
    sheet = {spec.name for spec in fields(VideoSettings)} - {
        spec.name for spec in fields(VideoScanSettings)
    }
    options = to_processing_options(
        OutputSettings(
            vocabulary_strict=ANALYSIS_SETTINGS["vocabulary_strict"],
            max_keywords=ANALYSIS_SETTINGS["max_new_keywords"],
            max_keyword_depth=ANALYSIS_SETTINGS["max_keyword_depth"],
        ),
        # By the names of the groups, so a new one fails here until the options take it. The hint
        # is part of the prompt, and what a scan takes is no analysis setting.
        InferenceSettings(
            **{
                spec.name: ANALYSIS_SETTINGS[spec.name]
                for spec in fields(InferenceSettings)
                if spec.name != "hint"
            },
        ),
        vocabulary=ANALYSIS_SETTINGS["vocabulary"],
        retries=ANALYSIS_SETTINGS["retries"],
        video=VideoSettings(
            **{name: ANALYSIS_SETTINGS[name] for name in sheet},
        ),
    )

    config = options.analysis_config("Describe it.")

    assert config == AnalysisConfig(user_prompt="Describe it.", **ANALYSIS_SETTINGS)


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


def test_a_waiting_follower_repairs_the_answer_its_leader_could_not(tmp_path: Path) -> None:
    """
    A leader whose repair call failed leaves the mixed-script answer; the follower repairs it.

    The follower replayed it as written, where a later plain cache hit repaired the same answer.
    """
    cache = _DictCache()
    cache.put("same", InferenceResult(title="Ocarina 陶笛", description="D", keywords=[]))
    ctx = _ctx(
        options=ProcessingOptions(repair_language=True, output_language="English"),
        cache=cache,
    )
    ctx.analyzer.inflight = inflight = _InflightTable(followers=1)
    calls: list[str] = []

    def repair(**kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls.append(kwargs["user_prompt"])
        if len(calls) == 1:
            assert inflight.all_wait.wait(timeout=5.0)
            msg = "server busy"
            raise RuntimeError(msg)
        return InferenceResult(title="Ocarina", description="D", keywords=[])

    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=repair),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = [
            pool.submit(
                _resolve_for_ctx,
                tmp_path / name,
                ctx,
                contextual_prompt="p",
                content_key="same",
            )
            for name in ("a.cr3", "b.cr3")
        ]
        answers = {future.result(timeout=10.0)[0].title for future in futures}

    assert answers == {"Ocarina 陶笛", "Ocarina"}
    assert cache.store["same"].title == "Ocarina"


def test_an_owned_analyzer_closes_its_cache_once() -> None:
    """The GUI's run owns its cache: the analyzer closes it, and a second close does nothing."""
    cache = MagicMock()
    with (
        patch("photo_tagger.pipeline.analyzer.close_on_current_loop") as close_client,
        patch("photo_tagger.pipeline.analyzer.close_thread_loop") as close_loop,
    ):
        with Analyzer(_FAKE_AGENT, ProcessingOptions().analysis_config(""), owned=True) as analyzer:
            analyzer.cache = cache
        analyzer.close()
    cache.close.assert_called_once_with()
    close_client.assert_called_once()
    close_loop.assert_called_once_with()


def test_a_shared_analyzer_leaves_the_cache_and_agent_open() -> None:
    """The CLI keeps both across a watch's batches, so a batch's analyzer must not close them."""
    cache = MagicMock()
    with patch("photo_tagger.pipeline.analyzer.close_thread_loop") as close_loop:
        Analyzer(_FAKE_AGENT, ProcessingOptions().analysis_config(""), cache=cache).close()
    cache.close.assert_not_called()
    close_loop.assert_not_called()


def test_a_photo_s_own_config_replaces_the_run_s_for_that_photo(tmp_path: Path) -> None:
    """The GUI sends a hinted photo's settings this way; the next photo gets the run's again."""
    run_config = ProcessingOptions().analysis_config("run")
    hinted = replace(run_config, hint="a heron")
    analyzer = Analyzer(_FAKE_AGENT, run_config)
    with patch("photo_tagger.pipeline.analyzer.analyze_photo") as analyze:
        analyzer.analyze(tmp_path / "a.jpg", config=hinted)
        analyzer.analyze(tmp_path / "b.jpg")
    assert [call.args[2] for call in analyze.call_args_list] == [hinted, run_config]
