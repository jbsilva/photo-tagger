"""
Find the RAW+JPEG pairs of a batch: one shot that the camera saved as two files.

A camera set to RAW+JPEG writes ``IMG_0001.NEF`` and ``IMG_0001.JPG`` of the same frame. Analyzed
apart, the two cost two model calls and can get two titles, one in the JPEG and one in the sidecar
beside the RAW. A pair is analyzed once, from the JPEG (the camera's own rendering, and quicker to
decode), and both files get that answer.
"""

from collections import defaultdict
from typing import TYPE_CHECKING

from loguru import logger

from photo_tagger.config import TAG_EXIF_DATE_TIME_ORIGINAL
from photo_tagger.metadata import read_field_sources
from photo_tagger.metadata.codec import parse_exif_datetime
from photo_tagger.metadata.write_plan import pairs_by_name


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping
    from datetime import datetime
    from pathlib import Path

    from photo_tagger.metadata.exiftool_io import ExifToolLike


# The times the camera wrote into each file. Not the sidecar's: the RAW and the JPEG share
# IMG.xmp, so its time would make any two files of one name look like one shot.
_CAMERA_TIME_TAGS = (TAG_EXIF_DATE_TIME_ORIGINAL, "EXIF:CreateDate")
# How many photos a watch remembers while their partner may still arrive. The two files of a shot
# land seconds apart, so this only caps a long watch of a folder that holds no pairs at all.
_EARLIER_LIMIT = 10_000


def raw_jpeg_pairs(
    image_files: Iterable[Path],
    *,
    earlier: Iterable[Path] = (),
    et: ExifToolLike | None = None,
) -> dict[Path, Path]:
    """
    Map each RAW of *image_files* to its JPEG, when the two have one name and one capture time.

    The name alone is not enough: a camera's ``IMG_1234.CR3`` and a phone's ``IMG_1234.JPG`` can
    share a folder. A pair whose capture times differ, or that lacks one, stays two photos.

    *earlier* are the photos of a watch's earlier batches. A photo whose partner came in one of
    them maps to that partner, RAW or JPEG: it replays the answer its partner got (see
    :func:`_partners_in`).
    """
    batch = list(image_files)
    candidates = pairs_by_name(batch) | _partners_in(batch, earlier)
    if not candidates:
        return {}
    times = _camera_times({*candidates, *candidates.values()}, et=et)
    pairs = {
        raw: jpeg
        for raw, jpeg in candidates.items()
        if (taken := times.get(raw)) is not None and taken == times.get(jpeg)
    }
    logger.info("raw_jpeg_pairs_found", pairs=len(pairs), unmatched=len(candidates) - len(pairs))
    return pairs


def _partners_in(batch: list[Path], earlier: Iterable[Path]) -> dict[Path, Path]:
    """
    Map each photo of *batch* to its partner among *earlier* photos, RAW or JPEG alike.

    A watch tags each batch as it settles, and the small JPEG often settles a poll before its RAW.
    The later file is then analyzed from the earlier one's pixels, under its cache key, so it
    replays that answer instead of asking for a second one.
    """
    in_batch = set(batch)
    before = set(earlier) - in_batch
    if not before:
        return {}
    found: dict[Path, Path] = {}
    for raw, jpeg in sorted(pairs_by_name([*batch, *before]).items()):
        if raw in in_batch and jpeg in before:
            found[raw] = jpeg
        elif jpeg in in_batch and raw in before:
            found.setdefault(jpeg, raw)
    return found


class EarlierPhotos:
    """
    The photos of a watch's earlier batches whose RAW+JPEG partner may still arrive.

    Each batch pairs its own photos with these (see :func:`raw_jpeg_pairs`). Both files of a pair
    are forgotten once both are done, and the oldest photo once there are more than *limit*, so a
    watch that runs for days does not pair each batch against every photo it ever saw.
    """

    def __init__(self, limit: int = _EARLIER_LIMIT) -> None:
        """Start with no photos; :meth:`add` records each batch once it ran."""
        self._limit = limit
        # A dict, not a set: it keeps the order the photos came in, so the oldest goes first.
        self._files: dict[Path, None] = {}

    def snapshot(self) -> tuple[Path, ...]:
        """Return the photos remembered now, oldest first."""
        return tuple(self._files)

    def add(self, batch: Iterable[Path], *, failed: Collection[Path] = ()) -> None:
        """
        Remember the photos of *batch*, then forget the pairs now complete and the oldest.

        A pair with a file in *failed* is kept: the watch offers that file again, and without its
        partner it would ask the model for a second, different answer.
        """
        for path in batch:
            self._files.pop(path, None)
            self._files[path] = None
        for raw, jpeg in pairs_by_name(self._files).items():
            if raw in failed or jpeg in failed:
                continue
            self._files.pop(raw, None)
            self._files.pop(jpeg, None)
        while len(self._files) > self._limit:
            del self._files[next(iter(self._files))]


def _camera_times(paths: Iterable[Path], *, et: ExifToolLike | None) -> dict[Path, datetime]:
    """Read the capture time each file carries itself, in one ExifTool call."""
    times: dict[Path, datetime] = {}
    for path, sources in read_field_sources(paths, _CAMERA_TIME_TAGS, et=et).items():
        parsed = (parse_exif_datetime(sources.image.get(tag, "")) for tag in _CAMERA_TIME_TAGS)
        if (found := next((time for time in parsed if time is not None), None)) is not None:
            times[path] = found
    return times


def jpegs_first(paths: Iterable[Path], stand_ins: Mapping[Path, Path]) -> list[Path]:
    """
    Order *paths* so that each paired RAW comes right after its JPEG, the rest as they were.

    For a run that analyzes one photo at a time (the GUI's Generate): the JPEG's answer is then
    ready when its RAW asks, even on a refresh, which reads past the cache answers from before.

    Examples:
        >>> raw, jpeg = Path("IMG_1.CR3"), Path("IMG_1.JPG")
        >>> [path.name for path in jpegs_first([raw, Path("b.jpg"), jpeg], {raw: jpeg})]
        ['b.jpg', 'IMG_1.JPG', 'IMG_1.CR3']
    """
    listed = list(paths)
    raws_of: defaultdict[Path, list[Path]] = defaultdict(list)
    for path in listed:
        if path in stand_ins:
            raws_of[stand_ins[path]].append(path)
    present = set(listed)
    ordered: list[Path] = []
    for path in listed:
        if stand_ins.get(path) in present:
            continue  # it follows its JPEG
        ordered.append(path)
        ordered.extend(raws_of.get(path, ()))
    return ordered
