"""Tests for the files of one shot in a batch: copies, RAW+JPEG pairs, and shared sidecars."""

import contextlib
from typing import Any
from unittest.mock import patch
lazy from collections.abc import Sequence
lazy from pathlib import Path

import pytest
from loguru import logger
from pipeline_helpers import _FAKE_AGENT, _pair

from photo_tagger.cache import open_memory_cache
from photo_tagger.errors import BatchError
from photo_tagger.models import InferenceResult
from photo_tagger.pipeline import ProcessingOptions, run_batch
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.batch import _may_hold_copies
from photo_tagger.pipeline.pairs import EarlierPhotos


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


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


def test_may_hold_copies_skips_a_file_it_cannot_stat(tmp_path: Path) -> None:
    """A file gone before the run starts fails later, as before; it is no copy of anything."""
    present = tmp_path / "a.cr3"
    present.write_text("x")
    assert _may_hold_copies([present, tmp_path / "gone.cr3"]) is False
