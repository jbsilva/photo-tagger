"""Batched metadata scans: tagged detection, chunked field presence, and keyword census."""

from itertools import batched, chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from photo_tagger.config import TAG_QUICKTIME_CONTENT_IDENTIFIER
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
    batched_get_tags,
    build_target_index,
    images_for_block,
    managed_helper,
    safe_exiftool_path,
)
from photo_tagger.metadata.tags import (
    FIELD_PRESENCE_TAGS,
    KEYWORD_TAG_TO_FIELD,
    PRESENCE_BATCH_SIZE,
    TAG_EXIFTOOL_ERROR,
    TAG_EXIFTOOL_WARNING,
    TAGGED_INDICATOR_TAGS,
    block_damage,
)
from photo_tagger.models import KeywordSet


if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from photo_tagger.metadata.exiftool_io import ExifToolLike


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
    except EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_open_exiftool_for_tagged_check", error=str(exc))
        return set()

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
        logger.warning("live_photo_check_failed", error=str(exc))
        return set()
    return {
        by_target[source]
        for block in blocks
        if value_is_present(block.get(TAG_QUICKTIME_CONTENT_IDENTIFIER))
        and (source := Path(str(block.get("SourceFile", "")))) in by_target
    }


def _unknown_images(
    blocks: list[dict[str, Any]],
    target_to_images: dict[Path, list[Path]],
) -> set[Path]:
    """
    Return the images whose files did not all answer cleanly.

    One missing or damaged block, of the photo or its sidecar, makes what the image holds unknown.
    """
    answered: set[Path] = set()
    unknown: set[Path] = set()
    for block in blocks:
        images = images_for_block(block, target_to_images)
        if block_damage(block) is not None:
            unknown.update(images)
        elif images:
            answered.add(Path(str(block.get("SourceFile", ""))))
    for target, images in target_to_images.items():
        if target not in answered:
            unknown.update(images)
    return unknown


def _read_field_presence(
    paths: list[Path],
    *,
    tags: list[str],
    et: ExifToolLike | None,
) -> dict[Path, set[str]]:
    """
    Read one batch of images; an empty result means exiftool could not be run for it.

    Only an image ExifTool answered for in full gets an entry: one with a file it skipped (gone, no
    permission) or could not parse, the photo or its sidecar, is unknown, not untagged. A scan that
    called it untagged would let a later save overwrite what it holds. A healthy file with no tags
    still answers, with a block that holds only ``SourceFile``.
    """
    presence: dict[Path, set[str]] = {}
    all_targets, target_to_images = build_target_index(paths)
    if not all_targets:
        return presence

    try:
        blocks = batched_get_tags(
            et,
            files=all_targets,
            tags=[*tags, TAG_EXIFTOOL_ERROR, TAG_EXIFTOOL_WARNING],
        )
    except EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_open_exiftool_for_field_presence", error=str(exc))
        return {}

    unknown = _unknown_images(blocks, target_to_images)
    for block in blocks:
        images = [i for i in images_for_block(block, target_to_images) if i not in unknown]
        if not images:
            continue
        present_fields = {
            field_name
            for field_name, tags_for_field in FIELD_PRESENCE_TAGS.items()
            if any(value_is_present(block.get(tag)) for tag in tags_for_field)
        }
        for image_path in images:
            presence.setdefault(image_path, set()).update(present_fields)
    return presence


def iter_field_presence(
    image_paths: Iterable[Path],
    *,
    batch_size: int = PRESENCE_BATCH_SIZE,
    et: ExifToolLike | None = None,
) -> Generator[PresenceBatch]:
    """
    Yield :func:`find_field_presence` results one batch of images at a time.

    The same read, split up: a caller that would otherwise wait minutes for a whole library gets a
    result every *batch_size* images, so it can paint progress and stop early by abandoning the
    iterator. All batches share one exiftool process, which is what keeps the split cheap.

    *image_paths* is pulled one batch at a time, never all at once, so a caller that passes a
    generator can still drop images after the read has started (the GUI does this when a folder
    leaves the list mid-scan).
    """
    batches = batched(image_paths, batch_size, strict=False)  # a short last batch is normal
    first = next(batches, None)
    if first is None:
        return
    tags = sorted({tag for tags in FIELD_PRESENCE_TAGS.values() for tag in tags})
    try:
        with managed_helper(et) as helper:
            for chunk in chain((first,), batches):
                batch = list(chunk)
                yield PresenceBatch(len(batch), _read_field_presence(batch, tags=tags, et=helper))
    except EXIFTOOL_ERRORS as exc:
        # Opening the shared helper failed (a missing binary, most likely), so no batch can be
        # read. Yielding nothing leaves every image absent from the results: unknown, not untagged.
        logger.exception("failed_to_open_exiftool_for_field_presence", error=str(exc))


def find_field_presence(
    image_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
) -> dict[Path, set[str]]:
    """
    Report which of title/description/keywords/copyright each image already carries.

    Returns a mapping from every input path to the set of present field names (:data:`FIELD_TITLE`,
    :data:`FIELD_DESCRIPTION`, :data:`FIELD_KEYWORDS`, :data:`FIELD_COPYRIGHT`); an empty set means
    the photo was scanned and carries none. An image exiftool could not read at all is left out of
    the mapping entirely, so callers (the GUI's Tagged column) can tell "could not read" from "read
    and found nothing" instead of wrongly reporting it as untagged. A field counts as present when
    any of its tags is populated on the image *or* its XMP sidecar, so presence accumulates across
    both. The read is batched (see :data:`PRESENCE_BATCH_SIZE`) rather than one exiftool call per
    image.

    This is the per-field counterpart the GUI uses to deselect, say, photos that already have a
    title and description while leaving keyword-only photos selected.
    """
    presence: dict[Path, set[str]] = {}
    for batch in iter_field_presence(image_paths, et=et):
        presence.update(batch.presence)
    return presence


def read_keyword_sets(
    image_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
) -> dict[Path, KeywordSet]:
    """
    Read the keywords already on each of *image_paths*, image and XMP sidecar merged.

    Every input path maps to a :class:`KeywordSet`, empty when the photo carries no keyword; an
    *empty dict* means exiftool could not be run at all, which callers must tell apart from "read
    and found nothing" (see :func:`find_field_presence`). Like the other census-style reads, this is
    one batched exiftool call rather than one per image, so a whole library can be surveyed without
    paying an IPC round-trip per photo.
    """
    paths = list(image_paths)
    keywords = {path: KeywordSet() for path in paths}
    if not paths:
        return keywords

    all_targets, target_to_images = build_target_index(paths)
    if not all_targets:
        return keywords

    tags = list(dict.fromkeys(tag for tag, _ in KEYWORD_TAG_TO_FIELD))
    try:
        blocks = batched_get_tags(et, files=all_targets, tags=tags)
    except EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_open_exiftool_for_keyword_census", error=str(exc))
        return {}

    by_image: dict[Path, list[dict[str, Any]]] = {}
    for block in blocks:
        for image_path in images_for_block(block, target_to_images):
            by_image.setdefault(image_path, []).append(block)
    for image_path, image_blocks in by_image.items():
        accumulate_keyword_blocks(keyword_blocks(image_blocks), keywords[image_path])
    for keyword_set in keywords.values():
        dedup_keyword_set(keyword_set)
    return keywords
