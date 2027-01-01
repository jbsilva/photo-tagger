"""Batched metadata scans: tagged detection, chunked field presence, and keyword census."""

from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any
lazy from collections.abc import Generator, Iterable

from loguru import logger

from photo_tagger.config import TAG_QUICKTIME_CONTENT_IDENTIFIER
from photo_tagger.errors import MetadataReadError
from photo_tagger.metadata.codec import (
    PresenceBatch,
    accumulate_keyword_blocks,
    block_has_indicator,
    dedup_keyword_set,
    keyword_blocks,
    value_is_present,
)
from photo_tagger.metadata.exiftool_io import (
    EXIFTOOL_ERRORS,
    ExifToolLike,
    ExifToolTooOldError,
    batched_get_tags,
    build_target_index,
    exiftool_reason,
    images_for_block,
    managed_helper,
    safe_exiftool_path,
    unread_images,
)
from photo_tagger.metadata.scan_cache import PhotoScan, names_sidecar, scan_stamp
from photo_tagger.metadata.tags import (
    FIELD_PRESENCE_TAGS,
    KEYWORD_TAG_TO_FIELD,
    PRESENCE_BATCH_SIZE,
    TAGGED_INDICATOR_TAGS,
)
from photo_tagger.models import KeywordSet
lazy from photo_tagger.metadata.scan_cache import ScanCache


def find_tagged_images(
    image_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
) -> set[Path]:
    """
    Return the subset of *image_paths* that already carry meaningful metadata.

    An image counts as tagged if either it or its XMP sidecar has any of the indicator tags
    populated (keywords, hierarchical keywords, description, or title). The check batches all target
    files into a single exiftool call and maps the result blocks back to source images, reducing the
    IPC cost from O(N) round-trips to O(1).

    Raises :class:`~photo_tagger.errors.MetadataReadError` when the read fails as a whole: an empty
    answer would say that no photo is tagged, and the run would replace the captions of them all.
    """
    paths = list(image_paths)
    if not paths:
        return set()

    all_targets, target_to_images = build_target_index(paths)
    if not all_targets:
        return set()

    tagged: set[Path] = set()
    try:
        blocks = batched_get_tags(et, files=all_targets, tags=list(TAGGED_INDICATOR_TAGS))
    except ExifToolTooOldError:
        raise  # its type tells a watch that no later batch can do better
    except EXIFTOOL_ERRORS as exc:
        msg = f"cannot tell which photos are already tagged: {exiftool_reason(exc)}"
        raise MetadataReadError(msg) from exc

    for block in blocks:
        if block_has_indicator([block]):
            tagged.update(images_for_block(block, target_to_images))

    if tagged:
        logger.debug("tagged_images_detected", count=len(tagged))
    return tagged


def find_live_photo_videos(
    video_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
) -> set[Path]:
    """
    Return the videos in *video_paths* that are the motion half of an iPhone Live Photo.

    Apple sets the content identifier on those clips only. One batched read covers every video. A
    read that fails finds none: tagging a Live Photo costs a model call, losing a video costs more.
    """
    by_target: dict[Path, Path] = {}
    for path in video_paths:
        try:
            by_target[Path(safe_exiftool_path(path))] = path
        except ValueError as exc:
            logger.warning("unsafe_exiftool_path_skipped", path=str(path), error=str(exc))
    if not by_target:
        return set()
    try:
        blocks = batched_get_tags(
            et,
            files=[str(target) for target in by_target],
            tags=[TAG_QUICKTIME_CONTENT_IDENTIFIER],
        )
    except EXIFTOOL_ERRORS as exc:
        logger.warning("live_photo_check_failed", error=exiftool_reason(exc))
        return set()
    return {
        by_target[source]
        for block in blocks
        if value_is_present(block.get(TAG_QUICKTIME_CONTENT_IDENTIFIER))
        and (source := Path(str(block.get("SourceFile", "")))) in by_target
    }


@dataclass(slots=True, frozen=True)
class _BatchScan:
    """What one batch of photos carries, and which of them could not be read in full."""

    scans: dict[Path, PhotoScan]
    unknown: frozenset[Path]
    # The photos whose sidecar was read with them.
    with_sidecar: frozenset[Path] = frozenset()


_PRESENCE_TAGS: tuple[str, ...] = tuple(
    sorted({*tags for tags in FIELD_PRESENCE_TAGS.values()}),
)
_KEYWORD_TAGS: tuple[str, ...] = tuple(dict.fromkeys(tag for tag, _ in KEYWORD_TAG_TO_FIELD))


def _scan_batch(
    paths: list[Path],
    *,
    tags: tuple[str, ...],
    et: ExifToolLike | None,
) -> _BatchScan:
    """
    Read *tags* off one batch of photos and their sidecars, in one call.

    Every photo gets a scan. One with a file that ExifTool skipped (gone, no permission) or could
    not parse, the photo or its sidecar, is in ``unknown`` too: its scan may miss something.
    """
    scans = {path: PhotoScan() for path in paths}
    targets, target_to_images = build_target_index(paths)
    if not targets:
        return _BatchScan(scans, frozenset(paths))
    by_image: dict[Path, list[dict[str, Any]]] = {}
    blocks = batched_get_tags(et, files=targets, tags=list(tags))
    for block in blocks:
        for image in images_for_block(block, target_to_images):
            by_image.setdefault(image, []).append(block)
    for image, image_blocks in by_image.items():
        keywords = KeywordSet()
        accumulate_keyword_blocks(keyword_blocks(image_blocks), keywords)
        dedup_keyword_set(keywords)
        fields = frozenset(
            name
            for name, field_tags in FIELD_PRESENCE_TAGS.items()
            if any(value_is_present(block.get(tag)) for block in image_blocks for tag in field_tags)
        )
        scans[image] = PhotoScan(fields, keywords)
    unread = unread_images(blocks, target_to_images)
    return _BatchScan(
        scans,
        frozenset(path for path in paths if path in unread or path not in by_image),
        frozenset(
            *images
            for target, images in target_to_images.items()
            if target.suffix.casefold() == ".xmp"
        ),
    )


def _scan_through_cache(
    paths: list[Path],
    *,
    et: ExifToolLike | None,
    cache: ScanCache,
) -> tuple[_BatchScan, Exception | None]:
    """
    Scan *paths*, asking ExifTool only for the photos whose entry in *cache* no longer holds.

    It reads every tag that either kind of scan needs, so each finds its answer in what the other
    left. When ExifTool fails, the error comes back beside what the cache knew.
    """
    stamps = {path: scan_stamp(path) for path in paths}
    known = cache.get(stamps)
    missing = [path for path in paths if path not in known]
    if not missing:
        return _BatchScan(known, frozenset()), None
    try:
        read = _scan_batch(missing, tags=_PRESENCE_TAGS, et=et)
    except EXIFTOOL_ERRORS as exc:
        return _BatchScan(known, frozenset(missing)), exc
    # Only what the read found as it was before: a sidecar written in the middle was read too, and
    # its keywords, kept under the stamp of a photo without one, would be back once it is undone. It
    # can be gone again by now, so the stamp alone does not tell.
    steady = {
        path: scan
        for path, scan in read.scans.items()
        if path not in read.unknown
        and (stamp := stamps[path]) is not None
        and names_sidecar(stamp) == (path in read.with_sidecar)
        and scan_stamp(path) == stamp
    }
    cache.put(steady, stamps)
    return _BatchScan(known | read.scans, read.unknown), None


def _read_field_presence(
    paths: list[Path],
    *,
    et: ExifToolLike | None,
    cache: ScanCache | None,
) -> dict[Path, set[str]]:
    """
    Read one batch of images; an empty result means exiftool could not be run for it.

    Only an image ExifTool answered for in full gets an entry: one with a file it skipped or could
    not parse is unknown, not untagged. A scan that called it untagged would let a later save
    overwrite what it holds. A healthy file with no tags still answers, with a block that holds only
    ``SourceFile``.
    """
    failure: Exception | None = None
    if cache is not None:
        batch, failure = _scan_through_cache(paths, et=et, cache=cache)
    else:
        try:
            batch = _scan_batch(paths, tags=_PRESENCE_TAGS, et=et)
        except EXIFTOOL_ERRORS as exc:
            batch, failure = _BatchScan({}, frozenset()), exc
    if failure is not None:
        logger.opt(exception=failure).error(
            "failed_to_open_exiftool_for_field_presence",
            error=exiftool_reason(failure),
        )
    return {path: set(s.fields) for path, s in batch.scans.items() if path not in batch.unknown}


def iter_field_presence(
    image_paths: Iterable[Path],
    *,
    batch_size: int = PRESENCE_BATCH_SIZE,
    et: ExifToolLike | None = None,
    cache: ScanCache | None = None,
) -> Generator[PresenceBatch]:
    """
    Yield which of title/description/keywords/copyright each image has, one batch at a time.

    Each batch maps its images to the set of present field names (:data:`FIELD_TITLE`,
    :data:`FIELD_DESCRIPTION`, :data:`FIELD_KEYWORDS`, :data:`FIELD_COPYRIGHT`). A field counts as
    present when any of its tags is populated on the image *or* its XMP sidecar. An empty set means
    the photo was scanned and carries none. An image that exiftool could not read is absent, so a
    caller (the GUI's Tagged column) can tell "could not read" from "read and found nothing".

    A caller that would otherwise wait minutes for a whole library gets a result every *batch_size*
    images, so it can paint progress and stop early by abandoning the iterator. All batches share
    one exiftool process, which is what keeps the split cheap.

    *image_paths* is pulled one batch at a time, never all at once, so a caller that passes a
    generator can still drop images after the read has started (the GUI does this when a folder
    leaves the list mid-scan).

    With a *cache*, an image that did not change since an earlier scan is not read again.
    """
    batches = batched(image_paths, batch_size, strict=False)  # a short last batch is normal
    batch = next(batches, None)
    if batch is None:
        return
    try:
        with managed_helper(et) as helper:
            while batch is not None:
                present = _read_field_presence(list(batch), et=helper, cache=cache)
                # Reported now: the except below must not report it again when the caller stops here
                # and ExifTool fails to close, or when the next images cannot be listed.
                scanned, batch = len(batch), None
                yield PresenceBatch(scanned, present)
                batch = next(batches, None)
    except EXIFTOOL_ERRORS as exc:
        # Opening the shared helper failed (a missing binary, most likely), so no batch can be
        # read. Empty batches leave every image absent from the results: unknown, not untagged. The
        # caller still walks its images, for what it can tell of them without exiftool.
        logger.exception("failed_to_open_exiftool_for_field_presence", error=exiftool_reason(exc))
        while batch is not None:
            yield PresenceBatch(len(batch), {})
            batch = next(batches, None)


def read_keyword_sets(
    image_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
    cache: ScanCache | None = None,
) -> dict[Path, KeywordSet]:
    """
    Read the keywords already on each of *image_paths*, image and XMP sidecar merged.

    Every input path maps to a :class:`KeywordSet`, empty when the photo carries no keyword; an
    *empty dict* means exiftool could not be run at all, which callers must tell apart from "read
    and found nothing" (see :func:`iter_field_presence`). Like the other census-style reads, this is
    one batched exiftool call rather than one per image, so a whole library can be surveyed without
    paying an IPC round-trip per photo. With a *cache*, a photo that did not change since an earlier
    scan is not read again.
    """
    paths = list(image_paths)
    try:
        if cache is None:
            batch = _scan_batch(paths, tags=_KEYWORD_TAGS, et=et)
        else:
            batch, failure = _scan_through_cache(paths, et=et, cache=cache)
            if failure is not None:
                raise failure
    except EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_open_exiftool_for_keyword_census", error=exiftool_reason(exc))
        return {}
    return {path: scan.keywords for path, scan in batch.scans.items()}
