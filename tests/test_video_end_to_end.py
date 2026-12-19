"""A whole video run through the CLI: the real ExifTool, the real PyAV, a FunctionModel."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fakes import fake_agent_factory
from PIL import Image

from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
)


pytest.importorskip("av")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool binary not on PATH"),
]

_DATA = Path(__file__).parent / "data" / "video"
_KEYWORD = "Eagle"


@pytest.fixture
def library(tmp_path: Path) -> Path:
    """Return a folder with a JPEG, a landscape MP4, and a Live Photo (still and clip)."""
    folder = tmp_path / "library"
    folder.mkdir()
    Image.new("RGB", (64, 48), "navy").save(folder / "IMG_1.jpg")
    shutil.copy(_DATA / "landscape.mp4", folder / "CLIP.mp4")
    for source in (_DATA / "live_photo").iterdir():
        shutil.copy(source, folder / source.name)
    return folder


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(args: list[str]) -> int:
    """Run the app with a fake model; return the exit code."""
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=fake_agent_factory(keywords=(_KEYWORD,))),
    ):
        try:
            main_module.app(args)
        except SystemExit as exc:
            return int(exc.code or 0)
    return 0


def _lines(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def _sidecars(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("*.xmp"))


def test_a_run_tags_the_photos_and_the_video_and_leaves_the_video_alone(
    library: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sidecars for each, the clip of the Live Photo skipped, and the MP4 unchanged."""
    clip = library / "CLIP.mp4"
    before = _digest(clip)
    report = tmp_path / "report.csv"
    cache = tmp_path / "cache.db"
    base = ["--input", str(library), "--videos", "--cache-file", str(cache), "--json"]

    code = _run([*base, "--csv-file", str(report)])

    out = capsys.readouterr()
    assert code == 0
    assert _sidecars(library) == ["CLIP.mp4.xmp", "IMG_0001.xmp", "IMG_1.xmp"]
    assert _digest(clip) == before
    assert "never writes" not in out.err  # The default mode is "all".
    by_name = {Path(line["file"]).name: line for line in _lines(out.out)}
    assert sorted(by_name) == ["CLIP.mp4", "IMG_0001.JPG", "IMG_1.jpg"]
    assert by_name["CLIP.mp4"]["media"] == "video"
    assert by_name["CLIP.mp4"]["frame_timestamps"]
    assert by_name["IMG_1.jpg"]["media"] == "photo"
    assert by_name["IMG_1.jpg"]["frame_timestamps"] == []
    with report.open(newline="", encoding="utf-8-sig") as handle:
        rows = {row["filename"]: row for row in csv.DictReader(handle)}
    assert rows["CLIP.mp4"]["media"] == "video"
    assert rows["CLIP.mp4"]["frame_timestamps"]
    assert list(rows["IMG_1.jpg"])[-2:] == ["media", "frame_timestamps"]

    code = _run(base)

    again = _lines(capsys.readouterr().out)
    assert code == 0
    assert [line["from_cache"] for line in again] == [True, True, True]


def test_a_dry_run_writes_nothing(library: Path) -> None:
    """No sidecar for the photos, and none for the video."""
    assert _run(["--input", str(library), "--videos", "--dry-run"]) == 0

    assert _sidecars(library) == []


def test_a_mode_that_writes_into_files_says_the_video_gets_a_sidecar(
    library: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--sidecar-mode none writes into the JPEGs; the MP4 still gets CLIP.mp4.xmp."""
    clip = library / "CLIP.mp4"
    before = _digest(clip)

    assert _run(["--input", str(clip), "--sidecar-mode", "none"]) == 0

    assert "never writes into a video file" in " ".join(capsys.readouterr().err.split())
    assert _sidecars(library) == ["CLIP.mp4.xmp"]
    assert _digest(clip) == before


def test_show_set_and_undo_work_on_the_video(
    library: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The fields land in the sidecar, show reads them back, and undo takes the sidecar away."""
    clip = library / "CLIP.mp4"
    before = _digest(clip)
    assert _run(["--input", str(clip)]) == 0
    capsys.readouterr()

    assert _run(["set", "--input", str(clip), "--artist", "Jane Doe"]) == 0
    assert _run(["show", "--input", str(clip), "--json"]) == 0

    # set prints its tally first; show's JSON is the last line.
    text = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(text)["file"] == str(clip)
    assert _KEYWORD in text
    assert "Jane Doe" in text
    assert _digest(clip) == before

    assert _run(["undo"]) == 0
    assert _run(["undo"]) == 0

    assert _sidecars(library) == []
    assert _digest(clip) == before


def test_shoot_mode_tags_a_video_in_its_own_session(
    library: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A clip with no capture time is still tagged when shoots harmonize the batch."""
    code = _run(["--input", str(library), "--videos", "--session-gap", "30", "--json"])

    names = sorted(Path(line["file"]).name for line in _lines(capsys.readouterr().out))
    assert code == 0
    assert names == ["CLIP.mp4", "IMG_0001.JPG", "IMG_1.jpg"]
    assert "CLIP.mp4.xmp" in _sidecars(library)
