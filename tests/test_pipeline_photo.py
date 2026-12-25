"""Tests for one photo of a batch: what is written, kept, and reported, all I/O stubbed."""

import json
from typing import Any
from unittest.mock import patch
lazy from pathlib import Path

import pytest
from pipeline_helpers import _MIXED_SCRIPT_RESULT, _ctx

from photo_tagger.errors import MetadataReadError
from photo_tagger.fields import ExtraFields
from photo_tagger.metadata import (
    FIELD_TITLE,
    SOURCE_SIDECAR,
    CaptionValue,
    FieldSources,
    ImageContext,
)
from photo_tagger.metadata.undo import UndoJournal
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.pacing import Pacer, PacingPlan
from photo_tagger.pipeline import ImageOutcome, ProcessingOptions
from photo_tagger.pipeline.context import (
    PhotoRecord,
    UsageAccumulator,
    emit_outcome,
    notify_success,
)
from photo_tagger.pipeline.photo import _process_photo, execute_process
from photo_tagger.vocabulary import Vocabulary


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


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
