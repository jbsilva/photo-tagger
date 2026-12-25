"""
Find the RAW+JPEG pairs of a batch: one shot that the camera saved as two files.

A camera set to RAW+JPEG writes ``IMG_0001.NEF`` and ``IMG_0001.JPG`` of the same frame. Analyzed
apart, the two cost two model calls and can get two titles, one in the JPEG and one in the sidecar
beside the RAW. A pair is analyzed once, from the JPEG (the camera's own rendering, and quicker to
decode), and both files get that answer.
"""

import threading
from collections import defaultdict
lazy from collections.abc import Iterable, Mapping
lazy from datetime import datetime
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import TAG_EXIF_DATE_TIME_ORIGINAL
from photo_tagger.metadata import read_field_sources
from photo_tagger.metadata.codec import parse_exif_datetime
from photo_tagger.metadata.write_plan import JPEG_SUFFIXES, is_raw_file, pairs_by_name
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


# The times the camera wrote into each file. Not the sidecar's: the RAW and the JPEG share
# IMG.xmp, so its time would make any two files of one name look like one shot.
_CAMERA_TIME_TAGS = (TAG_EXIF_DATE_TIME_ORIGINAL, "EXIF:CreateDate")
# How many files a watch remembers while a partner may still arrive. The files of a shot land close
# together, so a file that a long watch forgets at this cap has hardly any partner left to come.
_EARLIER_LIMIT = 10_000


def raw_jpeg_pairs(
    image_files: Iterable[Path],
    *,
    earlier: EarlierPhotos | None = None,
    et: ExifToolLike | None = None,
) -> dict[Path, Path]:
    """
    Map each RAW of *image_files* to its JPEG, when the two have one name and one capture time.

    The name alone is not enough: a camera's ``IMG_1234.CR3`` and a phone's ``IMG_1234.JPG`` can
    share a folder. A pair whose capture times differ, or that lacks one, stays two photos.

    *earlier* holds the files that a watch has an answer for. A photo whose shot has one maps to
    that file, RAW or JPEG, and replays its answer. A photo that is one itself maps to nothing: it
    replays its own.
    """
    batch = list(image_files)
    choices = _answered_files_for(batch, earlier.snapshot() if earlier is not None else ())
    for raw, jpeg in pairs_by_name(batch).items():
        if raw in choices:
            choices[raw].append(jpeg)
    choices = {photo: files for photo, files in choices.items() if files}
    if not choices:
        return {}
    times = _camera_times(
        {*(photo, *files) for photo, files in choices.items()},
        et=et,
    )
    pairs: dict[Path, Path] = {}
    for photo, files in choices.items():
        taken = times.get(photo)
        partner = next((file for file in files if taken and times.get(file) == taken), None)
        if partner is not None:
            pairs[photo] = partner
    logger.info("raw_jpeg_pairs_found", pairs=len(pairs), unmatched=len(choices) - len(pairs))
    return pairs


def _name_of(path: Path) -> tuple[Path, str]:
    """Return what the files of one shot have in common: the folder, and the name in any case."""
    return path.parent, path.stem.casefold()


def _answered_files_for(batch: list[Path], earlier: Iterable[Path]) -> dict[Path, list[Path]]:
    """
    Map each photo of *batch* that is not in *earlier* to the file there that may be its shot.

    By name, and two RAWs count too: a DNG and the CR3 it was made from. Two JPEGs do not, since one
    may be an edited copy.
    """
    by_name = {_name_of(path): path for path in earlier}
    found: dict[Path, list[Path]] = {}
    for photo in batch:
        file = by_name.get(_name_of(photo))
        if file is None:
            found[photo] = []
        elif file != photo:
            # A file there is a RAW or a JPEG (see EarlierPhotos.add), and a RAW takes either.
            may_be_one = is_raw_file(photo) or pairs_by_name([photo, file])
            found[photo] = [file] if may_be_one else []
    return found


class EarlierPhotos:
    """
    The files whose pixels a watch has an answer for, so a later file of the shot can replay it.

    A watch tags each batch as it settles, and the small JPEG often settles a poll before its RAW. A
    file that failed comes again, and a second RAW (a DNG made from the first) can come later still.
    The cache holds the answer of a shot under the pixels of one file. The
    :class:`~photo_tagger.pipeline.analyzer.Analyzer` adds that file here once it has the answer,
    and each batch pairs its photos with the files here (see :func:`raw_jpeg_pairs`).

    Of each name, only the latest file is kept. A camera that starts its numbers again gives a name
    to a second shot, and the file that had the answer of the first says nothing about it.

    The oldest file is forgotten once there are more than *limit*, so a watch that runs for days
    does not pair each batch against every photo it ever saw.
    """

    def __init__(self, limit: int = _EARLIER_LIMIT) -> None:
        """Start with no files."""
        self._limit = limit
        # By folder and name, in the order the files came in, so the oldest goes first.
        self._files: dict[tuple[Path, str], Path] = {}
        # The worker threads of a batch add to it.
        self._lock = threading.Lock()

    def snapshot(self) -> tuple[Path, ...]:
        """Return the files remembered now, oldest first."""
        with self._lock:
            return tuple(self._files.values())

    def add(self, path: Path) -> None:
        """Remember that the answer of a shot is cached under the pixels of *path*."""
        if not is_raw_file(path) and path.suffix.lower() not in JPEG_SUFFIXES:
            return  # It never pairs, and it would hide the JPEG of its name: a Live Photo's clip.
        with self._lock:
            self._files.pop(_name_of(path), None)
            self._files[_name_of(path)] = path
            if len(self._files) > self._limit:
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

    In a watch it can be the other way round (see :func:`raw_jpeg_pairs`): the JPEG then follows.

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
