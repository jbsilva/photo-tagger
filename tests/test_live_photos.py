"""Tests for leaving out the clip of an iPhone Live Photo, with the real ExifTool."""

import contextlib
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from photo_tagger import discovery, telemetry
from photo_tagger.cli import (
    app as main_module,
    fields as cli_fields,
    run as cli_run,
    telemetry as cli_telemetry,
    watch as cli_watch,
)
from photo_tagger.discovery import discover_batch, resolve_image_files, skip_live_photos
from photo_tagger.metadata import scan
from photo_tagger.metadata.exiftool_io import batched_get_tags


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool binary not on PATH"),
]

_LIVE_PHOTO = Path(__file__).parent / "data" / "video" / "live_photo"
_PLAIN_CLIP = Path(__file__).parent / "data" / "video" / "landscape.mp4"
_SCAN = "jpg,mov,mp4"


@pytest.fixture
def card(tmp_path: Path) -> Path:
    """Return a folder with a Live Photo (still and clip) and a plain clip of its own."""
    folder = tmp_path / "card"
    folder.mkdir()
    for source in _LIVE_PHOTO.iterdir():
        shutil.copy(source, folder / source.name)
    shutil.copy(_PLAIN_CLIP, folder / "IMG_0002.MOV")
    return folder


def _names(paths: list[Path]) -> list[str]:
    return sorted(path.name for path in paths)


def test_a_folder_scan_leaves_the_clip_out(card: Path) -> None:
    """The still and a plain MOV stay; the Live Photo clip goes and is counted."""
    batch = discover_batch([card], _SCAN, recursive=False, live_photos=False)

    assert _names(batch.files) == ["IMG_0001.JPG", "IMG_0002.MOV"]
    assert batch.live_photos_skipped == 1


def test_the_clip_goes_without_its_still_too(card: Path) -> None:
    """The clip carries the mark itself, so a folder without the JPEG gives the same answer."""
    (card / "IMG_0001.JPG").unlink()

    batch = discover_batch([card], _SCAN, recursive=False, live_photos=False)

    assert _names(batch.files) == ["IMG_0002.MOV"]
    assert batch.live_photos_skipped == 1


def test_the_flag_takes_the_clip(card: Path) -> None:
    """--video-live-photos tags the clip like any other video, and reads nothing for it."""
    records: list[dict[str, Any]] = []
    handler = logger.add(lambda message: records.append(message.record["extra"]), level="INFO")
    try:
        with patch.object(discovery, "find_live_photo_videos", side_effect=AssertionError("read")):
            batch = discover_batch([card], _SCAN, recursive=False, live_photos=True)
    finally:
        logger.remove(handler)

    assert _names(batch.files) == ["IMG_0001.JPG", "IMG_0001.MOV", "IMG_0002.MOV"]
    assert batch.live_photos_skipped == 0
    # tag sorts the clips later: a count of 0 here would read as "none found" in its log.
    assert records == [{"count": 3}]


def test_a_clip_named_on_the_command_line_is_taken(card: Path) -> None:
    """The user asked for that file by name."""
    clip = card / "IMG_0001.MOV"

    batch = discover_batch([clip, card], _SCAN, recursive=False, live_photos=False)

    assert _names(batch.files) == ["IMG_0001.JPG", "IMG_0001.MOV", "IMG_0002.MOV"]
    assert batch.live_photos_skipped == 0


def test_a_folder_of_clips_alone_is_an_empty_batch(card: Path) -> None:
    """Something matched, so discovery does not raise; the batch is just empty."""
    for name in ("IMG_0001.JPG", "IMG_0002.MOV"):
        (card / name).unlink()

    batch = discover_batch([card], _SCAN, recursive=False, live_photos=False)

    assert batch.files == []
    assert batch.live_photos_skipped == 1


def test_one_exiftool_read_covers_the_batch(card: Path) -> None:
    """Every video of the batch goes into a single read; the photos are not read at all."""
    with patch.object(scan, "batched_get_tags", wraps=batched_get_tags) as read:
        skip_live_photos(sorted(card.iterdir()))

    assert read.call_count == 1
    assert _names([Path(name) for name in read.call_args.kwargs["files"]]) == [
        "IMG_0001.MOV",
        "IMG_0002.MOV",
    ]


def test_a_batch_without_videos_starts_no_exiftool(card: Path) -> None:
    """A photo-only run pays nothing for the check."""
    with patch.object(discovery, "find_live_photo_videos", side_effect=AssertionError("read")):
        files, skipped = skip_live_photos([card / "IMG_0001.JPG"])

    assert files == [card / "IMG_0001.JPG"]
    assert skipped == 0


def test_resolving_files_starts_no_exiftool(card: Path) -> None:
    """The watcher polls and the GUI's UI thread call it: a file-system walk and nothing more."""
    with patch.object(discovery, "find_live_photo_videos", side_effect=AssertionError("read")):
        files = resolve_image_files([card], {".jpg", ".mov"}, recursive=False)

    assert len(files) == len(list(card.iterdir()))


def test_a_failed_read_takes_every_clip(card: Path) -> None:
    """Tagging a Live Photo costs a model call; losing a video costs more."""
    with patch.object(scan, "batched_get_tags", side_effect=OSError("exiftool died")):
        files, skipped = skip_live_photos(sorted(card.iterdir()))

    assert len(files) == len(list(card.iterdir()))
    assert skipped == 0


def _run_tag(args: list[str], built: list[Any]) -> int:
    """Run ``tag`` with the run's setup faked; *built* receives each process_batch call."""

    def process(files: list[Path], _setup: object, **kwargs: object) -> None:
        built.append((files, kwargs))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "build_run_setup", return_value=contextlib.nullcontext(MagicMock())),
        patch.object(cli_run, "log_startup"),
        patch.object(cli_run, "process_batch", side_effect=process),
    ):
        try:
            main_module.app(args)
        except SystemExit as exc:
            return int(exc.code or 0)
    return 0


def test_tag_takes_a_photo_and_a_clip_without_the_extra(
    card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without PyAV the clip goes with every other video, before any read: the photo is tagged."""
    (card / "IMG_0002.MOV").unlink()
    monkeypatch.setitem(sys.modules, "av", None)
    built: list[Any] = []

    code = _run_tag(["--input", str(card), "--videos"], built)

    assert code == 0
    [(files, kwargs)] = built
    assert _names(files) == ["IMG_0001.JPG"]
    assert kwargs == {"live_photos_skipped": 0, "videos_without_extra": 1}


def test_tag_on_clips_alone_writes_an_empty_summary(card: Path, tmp_path: Path) -> None:
    """Exit 0, as for any batch with nothing left to tag, and the summary counts the clip."""
    for name in ("IMG_0001.JPG", "IMG_0002.MOV"):
        (card / name).unlink()
    summary = tmp_path / "summary.json"
    built: list[Any] = []

    code = _run_tag(["--input", str(card), "--videos", "--summary-file", str(summary)], built)

    assert code == 0
    assert built == []
    payload = json.loads(summary.read_text())
    assert payload["total_files"] == 0
    assert payload["live_photos_skipped"] == 1


def test_watch_leaves_the_clip_out_of_a_settled_batch(card: Path) -> None:
    """The watcher yields the clip like any file; the batch it tags has the clip left out."""
    built: list[Any] = []
    named = card / "IMG_0002.MOV"

    def one_batch(*_args: object, **_kwargs: object) -> Iterator[list[Path]]:
        yield sorted(card.iterdir())
        raise KeyboardInterrupt

    def process(files: list[Path], _setup: object, **kwargs: object) -> None:
        built.append((files, kwargs))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "video_support_for", return_value=True),
        patch.object(cli_run, "build_run_setup", return_value=contextlib.nullcontext(MagicMock())),
        patch.object(cli_run, "log_startup"),
        patch.object(cli_run, "process_batch", side_effect=process),
        patch.object(cli_watch, "watch_batches", side_effect=one_batch),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(["watch", "--input", str(card), "--input", str(named), "--videos"])

    [(files, kwargs)] = built
    assert _names(files) == ["IMG_0001.JPG", "IMG_0002.MOV"]
    assert kwargs == {"live_photos_skipped": 1}


def test_a_clips_only_run_still_reports_the_skipped_clips(card: Path) -> None:
    """The empty-run beacon carries the video group, or the skip would never be counted."""
    for name in ("IMG_0001.JPG", "IMG_0002.MOV"):
        (card / name).unlink()
    sent: list[Any] = []

    with patch.object(cli_telemetry.Beacons, "emit", lambda _self, event: sent.append(event)):
        assert _run_tag(["--input", str(card), "--videos"], []) == 0

    [run] = [event for event in sent if getattr(event, "outcome", "") == "empty"]
    assert run.video == telemetry.VideoStats(live_photos_skipped=1)


@pytest.mark.parametrize("command", [["show"], ["set", "--artist", "Ada"]])
def test_show_and_set_end_cleanly_on_clips_alone(
    card: Path,
    command: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit 0 with a word on why, not a refusal or an empty write."""
    for name in ("IMG_0001.JPG", "IMG_0002.MOV"):
        (card / name).unlink()

    with patch.object(cli_fields, "managed_helper", side_effect=AssertionError("ran exiftool")):
        code = _run_tag([*command, "--input", str(card), "--videos"], [])

    assert code == 0
    assert "--video-live-photos" in " ".join(capsys.readouterr().err.split())
