"""Tests for the contact sheet layout, its JPEG, and the whole preparation on the fixture clips."""

import hashlib
import shutil
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from photo_tagger.video.sampling import choose_frames
from photo_tagger.video.sheet import compose, grid, plan_layout


VIDEOS = Path(__file__).parent / "data" / "video"
_SHEET = 1536
_SMALL_SHEET = 256
_FULL_GRID = 9


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, (1, 1)), (2, (2, 1)), (3, (2, 2)), (4, (2, 2)), (6, (3, 2)), (9, (3, 3)), (16, (4, 4))],
)
def test_the_grid_grows_columns_first(count: int, expected: tuple[int, int]) -> None:
    """Two frames sit side by side; a row is added only when the columns are full."""
    assert grid(count) == expected


@pytest.mark.parametrize("count", [1, 2, 4, 6, 9])
@pytest.mark.parametrize("frame_size", [(1920, 1080), (1080, 1920)])
def test_the_sheet_fits_its_long_side_and_keeps_the_video_shape(
    count: int,
    frame_size: tuple[int, int],
) -> None:
    """Each tile has the video's aspect ratio, and the sheet never passes its size."""
    layout = plan_layout(count, frame_size, _SHEET)

    width, height = layout.size
    assert max(width, height) <= _SHEET
    assert max(width, height) >= _SHEET - layout.columns - layout.rows
    assert layout.tile_width / layout.tile_height == pytest.approx(
        frame_size[0] / frame_size[1],
        rel=0.01,
    )


@pytest.mark.parametrize(
    ("count", "frame_size", "sheet"),
    [(9, (1, 100_000), _SHEET), (9, (100_000, 1), _SHEET), (9, (900, 1505), 1537)],
    ids=["very-tall", "very-wide", "rounding"],
)
def test_the_sheet_never_passes_its_size_for_any_shape(
    count: int,
    frame_size: tuple[int, int],
    sheet: int,
) -> None:
    """A crafted pixel aspect ratio, or plain rounding, must not make a sheet past its size."""
    width, height = plan_layout(count, frame_size, sheet).size

    assert max(width, height) <= sheet


def test_a_3x3_sheet_has_the_shape_of_the_video() -> None:
    """Nine portrait tiles make a portrait sheet, so the model sees a phone clip's shape."""
    width, height = plan_layout(9, (1080, 1920), 1536).size

    assert height > width


def test_the_sheet_is_a_jpeg_of_its_layout_with_gray_gutters() -> None:
    """The JPEG has the planned size, and an empty cell shows the gutter color."""
    layout = plan_layout(4, (160, 90), 400)
    tiles = [np.full((90, 160, 3), 200, dtype=np.uint8)] * 3

    sheet = Image.open(BytesIO(compose(tiles, layout, 90)))

    assert sheet.format == "JPEG"
    assert sheet.size == layout.size
    # The fourth cell is empty: gutter gray, not a black hole.
    width, height = layout.size
    corner = sheet.getpixel((width - layout.gutter - 2, height - layout.gutter - 2))
    assert corner == pytest.approx((128, 128, 128), abs=6)


pytest.importorskip("av")

from photo_tagger.video.prepare import (  # noqa: E402 - needs av.
    SheetSettings,
    prepare_video_for_agent,
)


def test_preparing_a_clip_twice_gives_the_same_bytes_and_hash() -> None:
    """The sheet's hash keys the cache, so nothing in it may change from run to run."""
    first = prepare_video_for_agent(VIDEOS / "landscape.mp4")
    second = prepare_video_for_agent(VIDEOS / "landscape.mp4")

    assert first.content.data == second.content.data
    assert first.sheet_hash == second.sheet_hash
    assert first.sheet_hash == hashlib.blake2b(first.content.data, digest_size=16).hexdigest()
    assert first.content.media_type == "image/jpeg"


def test_a_sheet_shows_moments_in_order_inside_the_clip() -> None:
    """The tiles are in time order and from inside the clip, as the prompt says they are."""
    prepared = prepare_video_for_agent(VIDEOS / "landscape.mp4")

    assert list(prepared.times) == sorted(prepared.times)
    assert all(0 < time < prepared.info.duration for time in prepared.times)
    assert Image.open(BytesIO(prepared.content.data)).size[0] <= _SHEET


def test_a_portrait_clip_gives_a_portrait_sheet() -> None:
    """The display matrix reaches the sheet: a phone clip is not shown on its side."""
    prepared = prepare_video_for_agent(VIDEOS / "portrait.mov", SheetSettings(sheet_size=512))

    width, height = Image.open(BytesIO(prepared.content.data)).size
    assert height >= width


def test_a_clip_with_one_keyframe_still_fills_its_sheet() -> None:
    """Every keyframe seek lands at 0 s, outside each segment, so each one seeks exactly instead."""
    from photo_tagger.video import prepare  # noqa: PLC0415 - the module whose policy is patched.

    def keep_near_copies(candidates: object) -> object:
        # The fixture's test pattern barely changes, so the usual threshold keeps one frame.
        return choose_frames(candidates, duplicate_bits=-1)  # type: ignore[arg-type, ty:invalid-argument-type]

    with patch.object(prepare, "choose_frames", keep_near_copies):
        prepared = prepare_video_for_agent(VIDEOS / "one_keyframe.mp4")

    assert len(prepared.times) == _FULL_GRID
    assert 0.0 not in prepared.times


def test_a_half_second_clip_gets_one_tile() -> None:
    """Too short for two different moments."""
    prepared = prepare_video_for_agent(VIDEOS / "short.mp4")

    assert len(prepared.times) == 1


def test_a_clip_of_one_frame_gets_one_tile(tmp_path: Path) -> None:
    """Its only frame is at 0 s, before the first segment starts, and it is still the answer."""
    av = pytest.importorskip("av")
    path = tmp_path / "one_frame.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.codec_context.width, stream.codec_context.height = 64, 48
        stream.codec_context.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 120, np.uint8), format="rgb24")
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))

    prepared = prepare_video_for_agent(path)

    assert len(prepared.times) == 1


def test_the_settings_reach_the_sheet() -> None:
    """A smaller sheet is a smaller JPEG, and a lower quality gives other bytes."""
    clip = VIDEOS / "landscape.mp4"
    small = prepare_video_for_agent(clip, SheetSettings(sheet_size=_SMALL_SHEET))
    rough = prepare_video_for_agent(
        VIDEOS / "landscape.mp4",
        SheetSettings(sheet_size=256, jpeg_quality=30),
    )

    assert max(Image.open(BytesIO(small.content.data)).size) <= _SMALL_SHEET
    assert small.sheet_hash != rough.sheet_hash


def test_a_dark_clip_still_gives_a_sheet(tmp_path: Path) -> None:
    """When no frame passes the exposure check, the sharpest one stands in."""
    with patch("photo_tagger.video.prepare.is_exposed", return_value=False):
        prepared = prepare_video_for_agent(VIDEOS / "landscape.mp4")

    assert len(prepared.times) == 1


def test_preparing_never_writes_to_the_video(tmp_path: Path) -> None:
    """A read-only clip is read, and its bytes and time stamp stay the same."""
    clip = Path(shutil.copy2(VIDEOS / "landscape.mp4", tmp_path / "clip.mp4"))
    before = (clip.read_bytes(), clip.stat().st_mtime_ns)
    clip.chmod(0o444)

    prepare_video_for_agent(clip)

    after = (clip.read_bytes(), clip.stat().st_mtime_ns)
    assert after == before


def test_a_clip_that_starts_late_reports_times_within_its_length() -> None:
    """Its timestamps start at 600 s, but the sheet's times count from its first frame."""
    prepared = prepare_video_for_agent(VIDEOS / "start_offset.mts")

    assert prepared.times
    assert all(0.0 <= time < prepared.info.duration for time in prepared.times)
