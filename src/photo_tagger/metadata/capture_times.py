"""
Put the capture times of photos and videos on one clock: the camera's local wall time.

Shoot mode compares the times of a batch, and a photo's EXIF time is the local time of the camera
with no zone. A video says its time in one of two ways. ``QuickTime:CreationDate`` (phones) is local
time with its offset, so its wall time is what a photo would say. ``QuickTime:CreateDate`` is UTC by
the spec. Converting that with the host's zone breaks a travel shoot tagged at home, so a UTC-only
clip takes the offset of the photo nearest to it in UTC, from the same batch. Only when no photo is
near does the host zone apply, with a log line.
"""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from loguru import logger

from photo_tagger.metadata.codec import parse_exif_datetime


if TYPE_CHECKING:
    from pathlib import Path


# How far in UTC a photo may be from a UTC-only clip to lend it its offset: a shoot, not a trip.
NEIGHBOR_WINDOW = timedelta(hours=6)
# EXIF's offsets are "+02:00" or "-05:30"; real zones run from -12:00 to +14:00.
_OFFSET = re.compile(r"([+-])(\d{2}):(\d{2})")
_WIDEST_ZONE = timedelta(hours=14)
_MINUTES_PER_HOUR = 60
# What follows a time's seconds (and their fraction): its offset, "Z", or nothing.
_SUFFIX = re.compile(r"\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?(.*)")
_UTC_MARKS = frozenset({"Z", "z"})


def parse_offset(raw: str) -> timedelta | None:
    """Parse an EXIF offset such as ``+02:00`` into a timedelta, or None when it is unusable."""
    match = _OFFSET.fullmatch(raw.strip())
    if match is None:
        return None
    sign, hours, minutes = match.group(1), int(match.group(2)), int(match.group(3))
    offset = timedelta(hours=hours, minutes=minutes)
    # A camera with no zone set may write "+99:99"; that is no offset.
    if minutes >= _MINUTES_PER_HOUR or offset > _WIDEST_ZONE:
        return None
    return -offset if sign == "-" else offset


def time_suffix(raw_time: str) -> str:
    """Return what follows the seconds of an EXIF time: ``+02:00``, ``Z``, or an empty string."""
    match = _SUFFIX.match(raw_time.strip())
    return match.group(1).strip() if match else ""


def _host_local(utc: datetime) -> datetime | None:
    """Return *utc* as the host's naive local wall time, or None when the host cannot place it."""
    try:
        return utc.replace(tzinfo=UTC).astimezone().replace(tzinfo=None)
    except OverflowError, OSError, ValueError:
        # Windows refuses times before 1970, and a zone west of UTC overflows year 1.
        return None


@dataclass(slots=True)
class CaptureTimes:
    """Collect a batch's times, then :meth:`resolve` the UTC-only clips against the photos."""

    local: dict[Path, datetime] = field(default_factory=dict)
    # The files that carry an offset, as (UTC time, offset): what a UTC-only clip can borrow.
    anchors: list[tuple[datetime, timedelta]] = field(default_factory=list)
    utc_only: dict[Path, datetime] = field(default_factory=dict)

    def add_local(self, path: Path, raw_time: str, fallback_offset: str = "") -> bool:
        """
        Take *path*'s time, if it parses; say whether it did.

        The time's own offset wins: an XMP date carries one, and a sidecar's corrected time must not
        borrow the stale offset of the file. *fallback_offset* serves a time with none, as EXIF's
        DateTimeOriginal is. A time marked ``Z`` is UTC and waits for :meth:`resolve`.
        """
        when = parse_exif_datetime(raw_time)
        if when is None:
            return False
        suffix = time_suffix(raw_time)
        if suffix in _UTC_MARKS:
            self.utc_only[path] = when
            return True
        self.local[path] = when
        offset = parse_offset(suffix or fallback_offset)
        # A clock never set reads year 1, and year 1 east of UTC has no UTC time: no anchor then.
        if offset is not None and (utc := _shifted(when, -offset)) is not None:
            self.anchors.append((utc, offset))
        return True

    def add_video(self, path: Path, *, creation_date: str, create_date: str) -> None:
        """Take a clip's time: its CreationDate, else its UTC CreateDate to resolve later."""
        if self.add_local(path, creation_date):
            return
        if (utc := parse_exif_datetime(create_date)) is not None:
            self.utc_only[path] = utc

    def resolve(self) -> dict[Path, datetime]:
        """
        Return every time on the local clock, giving each UTC-only clip its nearest offset.

        A clip whose time the host cannot place (a camera clock never set) is left out, so shoot
        mode tags it in a session of its own.
        """
        times = dict(self.local)
        for path, utc in self.utc_only.items():
            offset = self._neighbor_offset(utc)
            if offset is not None:
                local = _shifted(utc, offset)
            else:
                local = _host_local(utc)
                if local is not None:
                    logger.info("video_time_in_host_zone", file=path.name)
            if local is None:
                logger.warning("capture_time_unusable", file=path.name)
                continue
            times[path] = local
        return times

    def _neighbor_offset(self, utc: datetime) -> timedelta | None:
        """Return the offset of the anchor nearest *utc*, or None when none is within the window."""
        nearest = min(self.anchors, key=lambda anchor: abs(anchor[0] - utc), default=None)
        if nearest is None or abs(nearest[0] - utc) > NEIGHBOR_WINDOW:
            return None
        return nearest[1]


def _shifted(when: datetime, offset: timedelta) -> datetime | None:
    """Return *when* moved by *offset*, or None past the ends of the calendar."""
    try:
        return when + offset
    except OverflowError:
        return None
