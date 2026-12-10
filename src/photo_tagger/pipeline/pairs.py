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
from photo_tagger.metadata.write_plan import is_raw_file


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from datetime import datetime
    from pathlib import Path

    from photo_tagger.metadata.exiftool_io import ExifToolLike


_JPEG_SUFFIXES = frozenset({".jpg", ".jpeg", ".jpe"})
# The times the camera wrote into each file. Not the sidecar's: the RAW and the JPEG share
# IMG.xmp, so its time would make any two files of one name look like one shot.
_CAMERA_TIME_TAGS = (TAG_EXIF_DATE_TIME_ORIGINAL, "EXIF:CreateDate")


def pairs_by_name(image_files: Iterable[Path]) -> dict[Path, Path]:
    """
    Map each RAW to the JPEG in its folder with the same name, compared without case.

    A name with two JPEGs (``IMG.jpg`` and ``IMG.jpeg``) pairs with neither: which one belongs to
    the RAW is a guess. Two RAWs of one name (``IMG.CR3`` and ``IMG.DNG``) both take the JPEG.

    Examples:
        >>> pairs = pairs_by_name([Path("a/IMG_1.NEF"), Path("a/img_1.jpg"), Path("b/IMG_1.CR3")])
        >>> {raw.name: jpeg.name for raw, jpeg in pairs.items()}
        {'IMG_1.NEF': 'img_1.jpg'}
    """
    groups: defaultdict[tuple[Path, str], list[Path]] = defaultdict(list)
    for path in image_files:
        groups[path.parent, path.stem.casefold()].append(path)
    pairs: dict[Path, Path] = {}
    for members in groups.values():
        jpegs = [path for path in members if path.suffix.lower() in _JPEG_SUFFIXES]
        if len(jpegs) != 1:
            continue
        pairs.update((path, jpegs[0]) for path in members if is_raw_file(path))
    return pairs


def raw_jpeg_pairs(
    image_files: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
) -> dict[Path, Path]:
    """
    Map each RAW of *image_files* to its JPEG, when the two have one name and one capture time.

    The name alone is not enough: a camera's ``IMG_1234.CR3`` and a phone's ``IMG_1234.JPG`` can
    share a folder. A pair whose capture times differ, or that lacks one, stays two photos.
    """
    candidates = pairs_by_name(image_files)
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
