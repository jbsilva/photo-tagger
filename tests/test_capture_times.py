"""Tests for putting the capture times of photos and videos on one clock, and videos in shoots."""

import shutil
import subprocess
import time
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from loguru import logger
from PIL import Image

from photo_tagger.metadata import read_capture_times
from photo_tagger.metadata.capture_times import CaptureTimes, parse_offset
from photo_tagger.vocabulary.sessions import plan_sessions


_VIDEOS = Path(__file__).parent / "data" / "video"
_EXIFTOOL = shutil.which("exiftool")
_needs_exiftool = pytest.mark.skipif(_EXIFTOOL is None, reason="exiftool binary not on PATH")
_BERLIN_SUMMER = timedelta(hours=2)
_GAP_MINUTES = 30


def _naive(text: str) -> datetime:
    """Parse a camera clock reading: naive on purpose."""
    return datetime.strptime(text, "%Y-%m-%d %H:%M")  # noqa: DTZ007 - a camera clock reading.


@pytest.fixture
def host_zone() -> Iterator[None]:
    """Run in New York, far from the shoot in Berlin, and put the zone back after."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is POSIX only")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("TZ", "America/New_York")
            time.tzset()
            yield
    finally:
        time.tzset()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+02:00", timedelta(hours=2)),
        ("-05:30", -timedelta(hours=5, minutes=30)),
        (" +00:00 ", timedelta(0)),
        ("", None),
        ("Z", None),
        ("+2:00", None),
        ("+ab:cd", None),
        ("+02-00", None),
        ("+-1:-5", None),
        ("+ 2: 0", None),
        ("+99:99", None),
        ("+02:60", None),
        ("+15:00", None),
        ("+14:00", timedelta(hours=14)),
    ],
)
def test_an_offset_parses_only_in_the_exif_form(raw: str, expected: timedelta | None) -> None:
    """EXIF writes offsets as +HH:MM; anything else is no offset."""
    assert parse_offset(raw) == expected


def test_a_creation_date_keeps_its_wall_time() -> None:
    """A phone's CreationDate is local time already: its offset only lends itself to others."""
    clip = Path("clip.mov")
    found = CaptureTimes()

    found.add_video(clip, creation_date="2026:05:01 10:30:00+02:00", create_date="2026:05:01 08:30")

    assert found.resolve() == {clip: _naive("2026-05-01 10:30")}
    assert found.anchors == [(_naive("2026-05-01 08:30"), _BERLIN_SUMMER)]


def test_a_utc_clip_takes_the_offset_of_the_nearest_photo() -> None:
    """The nearest photo in UTC lends its zone, not one far away in another zone."""
    clip, near, far = Path("clip.mp4"), Path("near.jpg"), Path("far.jpg")
    found = CaptureTimes()
    found.add_local(near, "2026:05:01 10:20:00", "+02:00")
    found.add_local(far, "2026:05:01 02:00:00", "-07:00")

    found.add_video(clip, creation_date="", create_date="2026:05:01 08:35:00")

    assert found.resolve()[clip] == _naive("2026-05-01 10:35")


@pytest.mark.usefixtures("host_zone")
def test_a_lone_utc_clip_uses_the_host_zone_and_says_so() -> None:
    """No photo within the window: the host's zone, with a log line naming the file."""
    clip, old = Path("clip.mp4"), Path("old.jpg")
    found = CaptureTimes()
    found.add_local(old, "2026:04:01 10:00:00", "+02:00")
    found.add_video(clip, creation_date="", create_date="2026:05:01 08:30:00")
    records: list[Any] = []
    handler = logger.add(lambda message: records.append(message.record), level="INFO")
    try:
        resolved = found.resolve()
    finally:
        logger.remove(handler)

    assert resolved[clip] == _naive("2026-05-01 04:30")
    assert any(r["message"] == "video_time_in_host_zone" for r in records)


def test_a_clip_with_no_usable_time_is_left_out() -> None:
    """FFmpeg's zero date and an empty one are no time at all."""
    found = CaptureTimes()

    found.add_video(Path("a.mp4"), creation_date="", create_date="0000:00:00 00:00:00")

    assert found.resolve() == {}


def _photo(path: Path, taken: str, offset: str = "+02:00") -> Path:
    """Make a JPEG taken at *taken* (camera local) with *offset*."""
    Image.new("RGB", (32, 24), "teal").save(path)
    _exiftool(path, f"-DateTimeOriginal={taken}", f"-OffsetTimeOriginal={offset}")
    return path


def _exiftool(path: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 - a fixed command on a test file.
        [_EXIFTOOL or "exiftool", "-q", "-overwrite_original", *args, str(path)],
        check=True,
    )


@_needs_exiftool
def test_a_phone_clip_shot_between_two_photos_joins_their_shoot(tmp_path: Path) -> None:
    """The clip's CreationDate puts it at 10:30, between photos at 10:20 and 10:40."""
    before = _photo(tmp_path / "a.jpg", "2026:05:01 10:20:00")
    after = _photo(tmp_path / "b.jpg", "2026:05:01 10:40:00")
    later = _photo(tmp_path / "c.jpg", "2026:05:01 15:00:00")
    clip = Path(shutil.copy2(_VIDEOS / "context.mp4", tmp_path / "clip.mp4"))

    plan = plan_sessions([later, clip, after, before], gap_minutes=_GAP_MINUTES)

    assert plan is not None
    assert plan.sessions == [[before, clip, after], [later]]


@_needs_exiftool
@pytest.mark.usefixtures("host_zone")
def test_a_create_date_clip_takes_its_neighbors_offset(tmp_path: Path) -> None:
    """A UTC-only clip tagged in New York still lands at Berlin's 10:35, in the shoot."""
    photo = _photo(tmp_path / "a.jpg", "2026:05:01 10:20:00")
    clip = Path(shutil.copy2(_VIDEOS / "landscape.mp4", tmp_path / "clip.mp4"))
    _exiftool(clip, "-QuickTime:CreateDate=2026:05:01 08:35:00")

    times = read_capture_times([photo, clip])

    assert times[clip] == _naive("2026-05-01 10:35")


@_needs_exiftool
def test_a_clip_with_no_time_is_tagged_in_a_session_of_its_own(tmp_path: Path) -> None:
    """Its mtime is when it was copied: it stays out of the shoot, in a session of one."""
    photo = _photo(tmp_path / "a.jpg", "2026:05:01 10:20:00")
    clip = Path(shutil.copy2(_VIDEOS / "landscape.mp4", tmp_path / "clip.mp4"))

    plan = plan_sessions([clip, photo], gap_minutes=_GAP_MINUTES)

    assert plan is not None
    assert plan.sessions == [[photo], [clip]]
    assert plan.index_of[clip] == 1


@pytest.mark.parametrize(
    "creation_date",
    ["2026:05:01 08:30:00Z", "2026:05:01 08:30:00.250Z"],
)
def test_a_creation_date_in_utc_borrows_an_offset(creation_date: str) -> None:
    """Action cameras write CreationDate in UTC, marked Z: it is no wall time."""
    clip, photo = Path("clip.mp4"), Path("photo.jpg")
    found = CaptureTimes()
    found.add_local(photo, "2026:05:01 10:20:00", "+02:00")

    found.add_video(clip, creation_date=creation_date, create_date="")

    assert found.resolve()[clip] == _naive("2026-05-01 10:30")


def test_a_fraction_of_a_second_keeps_the_offset() -> None:
    """The offset after "00.123" still lends itself to a UTC-only clip."""
    phone, action = Path("phone.mov"), Path("action.mp4")
    found = CaptureTimes()
    found.add_video(phone, creation_date="2026:05:01 10:30:00.123+02:00", create_date="")

    found.add_video(action, creation_date="", create_date="2026:05:01 08:40:00")

    assert found.anchors == [(_naive("2026-05-01 08:30"), _BERLIN_SUMMER)]
    assert found.resolve()[action] == _naive("2026-05-01 10:40")


def test_a_time_with_its_own_offset_ignores_the_fallback() -> None:
    """A sidecar's corrected XMP time keeps its offset, not the file's stale EXIF one."""
    photo = Path("photo.jpg")
    found = CaptureTimes()

    found.add_local(photo, "2026:05:01 10:20:00+02:00", "-07:00")

    assert found.anchors == [(_naive("2026-05-01 08:20"), _BERLIN_SUMMER)]


@pytest.mark.usefixtures("host_zone")
def test_a_time_the_host_cannot_place_is_left_out() -> None:
    """A clock never set costs that clip its shoot, not the batch its plan."""
    clip, photo = Path("clip.mp4"), Path("photo.jpg")
    found = CaptureTimes()
    found.add_local(photo, "2026:05:01 10:20:00")
    # Year 1 in UTC is year 0 in New York, which no datetime holds.
    found.add_video(clip, creation_date="", create_date="0001:01:01 00:00:00")

    assert found.resolve() == {photo: _naive("2026-05-01 10:20")}


def test_a_year_one_time_east_of_utc_is_no_anchor() -> None:
    """Year 1 at +02:00 has no UTC time: the photo keeps its time but lends no offset."""
    photo = Path("photo.jpg")
    found = CaptureTimes()

    assert found.add_local(photo, "0001:01:01 00:00:00+02:00")
    assert found.anchors == []
    assert found.local == {photo: datetime(1, 1, 1)}  # noqa: DTZ001 - wall time, as EXIF has.


def test_a_utc_clip_past_the_calendar_is_left_out() -> None:
    """An anchor west of UTC at year 1 cannot shift a year 1 clip: the clip only loses its shoot."""
    clip, photo = Path("clip.mp4"), Path("photo.jpg")
    found = CaptureTimes()
    found.add_local(photo, "0001:01:01 05:00:00-05:00")
    # Six hours from the anchor in UTC (10:00), so it borrows -05:00 and lands before year 1.
    found.add_video(clip, creation_date="", create_date="0001:01:01 04:00:00")

    assert found.resolve() == {photo: datetime(1, 1, 1, 5)}  # noqa: DTZ001 - wall time.
