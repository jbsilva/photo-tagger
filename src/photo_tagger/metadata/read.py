"""Single-photo and targeted metadata reads via ExifTool."""

from collections import defaultdict
from pathlib import Path
from typing import Any
lazy from collections.abc import Container, Iterable, Mapping, Sequence
lazy from datetime import datetime

from exiftool.exceptions import ExifToolExecuteError
from loguru import logger

from photo_tagger.config import (
    CAMERA_TAGS,
    LOCATION_TAGS,
    TAG_EXIF_DATE_TIME_ORIGINAL,
    TAG_GPS_POSITION,
    TAG_QUICKTIME_CREATE_DATE,
    TAG_QUICKTIME_CREATION_DATE,
    is_video,
)
from photo_tagger.errors import MetadataReadError
from photo_tagger.fields import COPYRIGHT_READ_TAGS, FieldSpec
from photo_tagger.metadata import exiftool_io
from photo_tagger.metadata.capture_times import CaptureTimes
from photo_tagger.metadata.codec import (
    CaptionValue,
    FieldReading,
    FieldSources,
    ImageContext,
    accumulate_keyword_blocks,
    block_has_indicator,
    caption_values,
    dedup_keyword_set,
    extract_content_hash,
    extract_gps,
    extract_named_tags,
    field_values,
    first_tag_value,
    is_sidecar_block,
    keyword_blocks,
    printable_tags,
    readings_for_field,
    sidecar_first,
    with_utf8_iptc,
)
from photo_tagger.metadata.exiftool_io import (
    EXIFTOOL_ERRORS,
    READ_PARAMS,
    ExifToolLike,
    batched_get_tags,
    build_target_index,
    exiftool_reason,
    images_for_block,
    managed_helper,
    safe_exiftool_path,
    safe_exiftool_paths,
    salvage_partial_json,
    unread_images,
)
from photo_tagger.metadata.tags import (
    DESCRIPTION_TAGS,
    FIELD_DESCRIPTION,
    FIELD_TITLE,
    IMAGE_DATA_HASH_TAG,
    IMAGE_HASH_API,
    KEYWORD_TAG_TO_FIELD,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    TAGGED_INDICATOR_TAGS,
    TITLE_TAGS,
)
from photo_tagger.models import KeywordSet


def read_fields(
    image_path: Path,
    specs: Sequence[FieldSpec],
    *,
    et: ExifToolLike | None = None,
) -> tuple[list[FieldReading], str | None]:
    """
    Read the fields in *specs* off a photo and its XMP sidecar, in one exiftool call.

    Returns ``(readings, problem)``: one entry per distinct value, in the order *specs* lists the
    fields; a field nothing carries is simply absent. This is what ``photo-tagger show`` prints, and
    it reports the tag behind every value because "which copyright does Lightroom actually see" is a
    question about the tag, not about the photo.

    The problem says which file could not be read, and why, or is None. The readings still hold what
    the other file carries: a damaged sidecar must not hide the photo's own title.
    """
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        return [], f"{image_path.name}: {_GONE}"

    tags = list(dict.fromkeys([*spec.tags for spec in specs]))
    try:
        blocks = batched_get_tags(et, files=targets, tags=tags)
    except EXIFTOOL_ERRORS as exc:
        return [], f"{image_path.name}: {exiftool_reason(exc)}"
    readings = [*readings_for_field(spec, blocks) for spec in specs]
    return readings, _read_problem(image_path, targets, blocks)


def read_all_tags(
    image_path: Path,
    *,
    et: ExifToolLike | None = None,
) -> tuple[dict[str, dict[str, str]], str | None]:
    """
    Read every tag exiftool reports, keyed by the file it came from, as ``(tags, problem)``.

    The escape hatch behind ``show --all``: the curated field list answers the usual question, and
    this answers the unusual one without making the user leave the tool. Binary payloads (thumbnail
    data, colour profiles) are left out, since a terminal cannot show them anyway. The problem is
    the one :func:`read_fields` reports.
    """
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        return {}, f"{image_path.name}: {_GONE}"

    try:
        safe_targets = safe_exiftool_paths(targets)
        with managed_helper(et) as helper:
            try:
                blocks: list[dict[str, Any]] = helper.get_metadata(
                    files=safe_targets,
                    params=list(READ_PARAMS),
                )
            except ExifToolExecuteError as exc:
                blocks = salvage_partial_json(exc, file_count=len(safe_targets))
    except EXIFTOOL_ERRORS as exc:
        return {}, f"{image_path.name}: {exiftool_reason(exc)}"

    by_file: dict[str, dict[str, str]] = {}
    for block in blocks:
        # Path() as every other reader does: ExifTool on Windows reports C:/x, not C:\x.
        source = str(Path(str(block.get("SourceFile", image_path))))
        by_file[source] = printable_tags(with_utf8_iptc(block))
    return by_file, _read_problem(image_path, targets, blocks)


def read_caption_values(
    image_path: Path,
    *,
    et: ExifToolLike | None = None,
) -> dict[str, list[CaptionValue]]:
    """
    Read every title and description on a photo, the one photo-tagger uses first.

    Keyed by :data:`FIELD_TITLE` and :data:`FIELD_DESCRIPTION`, each holding one entry per file that
    carries the field, the one in use first. :func:`first_caption` picks the value in use.

    The GUI needs the rest of the list to show that the photo itself still holds a caption the
    sidecar shadows: the value every XMP-aware tool ignores but ``exiftool photo.dng`` prints.
    """
    fields: dict[str, list[CaptionValue]] = {FIELD_TITLE: [], FIELD_DESCRIPTION: []}
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        return fields

    try:
        blocks = batched_get_tags(et, files=targets, tags=[*TITLE_TAGS, *DESCRIPTION_TAGS])
    except EXIFTOOL_ERRORS as e:
        logger.exception("failed_to_read_caption", error=exiftool_reason(e))
        return fields

    fields[FIELD_TITLE] = caption_values(blocks, TITLE_TAGS)
    fields[FIELD_DESCRIPTION] = caption_values(blocks, DESCRIPTION_TAGS)
    return fields


def read_metadata_sources(
    image_path: Path,
    *,
    et: ExifToolLike | None = None,
) -> list[str]:
    """
    Report where existing metadata lives: the image file, an XMP sidecar, or both.

    Returns a list of source labels (:data:`SOURCE_IMAGE`, :data:`SOURCE_SIDECAR`) for the targets
    that actually carry an indicator tag (keywords, title, or description), so the GUI can tell the
    user whether what it shows came from the photo or its sidecar. Returns an empty list when
    neither target has any such metadata.
    """
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        return []

    try:
        blocks = batched_get_tags(et, files=targets, tags=list(TAGGED_INDICATOR_TAGS))
    except EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_read_metadata_sources", error=exiftool_reason(exc))
        return []

    sources: list[str] = []
    for block in blocks:
        if not block_has_indicator([block]):
            continue
        label = SOURCE_SIDECAR if is_sidecar_block(block) else SOURCE_IMAGE
        if label not in sources:
            sources.append(label)
    return sources


_GONE = "the file is gone"


def _read_problem(
    image_path: Path,
    targets: Sequence[str],
    blocks: list[dict[str, Any]],
) -> str | None:
    """Say which of the photo's own *targets* could not be read, and why, or None."""
    if str(image_path) not in targets:
        # Only its sidecar is left, which would pass for the photo's whole answer.
        return f"{image_path.name}: {_GONE}"
    index = {Path(target): [image_path] for target in targets}
    return unread_images(blocks, index).get(image_path)


def read_image_context(
    image_path: Path,
    *,
    et: ExifToolLike | None = None,
    include_content_hash: bool = False,
    field_tags: Sequence[str] = (),
    strict: bool = False,
) -> ImageContext:
    """
    Fetch every read-only tag the pipeline needs in a single exiftool call.

    This is the production read path, used by both the CLI's ``_process_photo`` and the GUI worker.

    When *include_content_hash* is set, the same call also reads ImageDataHash so callers can key a
    cache on the image content rather than the whole file. It is off by default because hashing the
    image data is wasted work when no cache is configured. *field_tags* are the tags a copyright
    template reads (see :attr:`~photo_tagger.fields.ExtraFields.source_tags`).

    With *strict* set, a failed read raises :class:`~photo_tagger.errors.MetadataReadError` instead
    of returning an empty context. A caller that writes afterwards needs this: an empty context
    looks like a photo with no keywords and no title, and the write would replace them.
    """
    # The photo itself, not its targets: a sidecar left behind by a deleted photo still answers,
    # and a read of the sidecar alone would pass for the photo's whole context.
    if strict and not image_path.exists():
        msg = f"Could not read the metadata already on {image_path.name}: {_GONE}"
        raise MetadataReadError(msg)
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        logger.info("no_metadata_targets_found")
        return ImageContext()

    keyword_tags = [tag for tag, _ in KEYWORD_TAG_TO_FIELD]
    all_tags = list(
        dict.fromkeys(
            [
                *keyword_tags,
                *TITLE_TAGS,
                *DESCRIPTION_TAGS,
                *COPYRIGHT_READ_TAGS,
                *LOCATION_TAGS,
                *CAMERA_TAGS,
                TAG_GPS_POSITION,
                *field_tags,
            ],
        ),
    )
    params: list[str] = []
    if include_content_hash:
        all_tags.append(IMAGE_DATA_HASH_TAG)
        params = IMAGE_HASH_API

    try:
        blocks = batched_get_tags(et, files=targets, tags=all_tags, params=params)
    except EXIFTOOL_ERRORS as exc:
        if strict:
            reason = exiftool_reason(exc)
            msg = f"Could not read the metadata already on {image_path.name}: {reason}"
            raise MetadataReadError(msg) from exc
        logger.exception("failed_to_read_image_context", error=exiftool_reason(exc))
        return ImageContext()

    if strict and (problem := _read_problem(image_path, targets, blocks)):
        msg = f"Could not read the metadata already on {image_path.name}: {problem}"
        raise MetadataReadError(msg)

    ordered = sidecar_first(blocks)
    existing_keywords = KeywordSet()
    accumulate_keyword_blocks(keyword_blocks(ordered), existing_keywords)
    dedup_keyword_set(existing_keywords)

    location_tags = extract_named_tags(ordered, LOCATION_TAGS)
    camera_info = extract_named_tags(ordered, CAMERA_TAGS)
    gps_position = extract_gps(ordered)

    logger.debug(
        "image_context_read",
        subject_count=len(existing_keywords.subject),
        hierarchical_count=len(existing_keywords.hierarchical),
        location_tag_count=len(location_tags),
        camera_tag_count=len(camera_info),
        gps_present=gps_position is not None,
    )
    return ImageContext(
        existing_keywords=existing_keywords,
        existing_title=first_tag_value(blocks, TITLE_TAGS),
        existing_description=first_tag_value(blocks, DESCRIPTION_TAGS),
        captions={
            FIELD_TITLE: caption_values(blocks, TITLE_TAGS),
            FIELD_DESCRIPTION: caption_values(blocks, DESCRIPTION_TAGS),
        },
        existing_copyright=first_tag_value(blocks, COPYRIGHT_READ_TAGS),
        location_tags=location_tags,
        gps_position=gps_position,
        camera_info=camera_info,
        content_hash=extract_content_hash(blocks) if include_content_hash else None,
        field_sources=field_values(blocks, field_tags),
    )


def read_content_hash(image_path: Path, *, et: ExifToolLike | None = None) -> str | None:
    """
    Read the ImageDataHash of *image_path* alone, or None when ExifTool cannot hash it.

    For a photo analyzed from another file's pixels (the JPEG of a RAW+JPEG pair): its cache key
    must be the key that file's own analysis uses, which :func:`read_image_context` reads.
    """
    try:
        blocks = batched_get_tags(
            et,
            files=[str(image_path)],
            tags=[IMAGE_DATA_HASH_TAG],
            params=IMAGE_HASH_API,
        )
    except EXIFTOOL_ERRORS as exc:
        logger.warning("content_hash_read_failed", file=image_path.name, error=exiftool_reason(exc))
        return None
    return extract_content_hash(blocks)


def _is_safe_path(path: Path) -> bool:
    """
    Report whether *path* can go to ExifTool, logging the ones that cannot.

    Checked one path at a time, as the bulk scans do: a single filename with a newline in it must
    not cost every other photo its answer.
    """
    try:
        safe_exiftool_path(path)
    except ValueError as exc:
        logger.warning("unsafe_exiftool_path_skipped", path=str(path), error=str(exc))
        return False
    return True


# The tags a capture time is read from, first found wins: the time a person set (Lightroom's Edit
# Capture Time writes a RAW's new time to its sidecar's XMP), then the camera's own, then the dates
# a scan or an export carries when it has no capture time.
_CAPTURE_TIME_TAGS = (
    "XMP-exif:DateTimeOriginal",
    TAG_EXIF_DATE_TIME_ORIGINAL,
    "XMP-photoshop:DateCreated",
    "EXIF:CreateDate",
)


# EXIF's offset of DateTimeOriginal: what lets a photo lend its zone to a clip in UTC.
_OFFSET_TIME_TAG = "EXIF:OffsetTimeOriginal"
_VIDEO_TIME_TAGS = (TAG_QUICKTIME_CREATION_DATE, TAG_QUICKTIME_CREATE_DATE)


def _fallback_offset(tag: str, values: Mapping[str, str]) -> str:
    """
    Return EXIF's OffsetTimeOriginal for the one tag it belongs to, DateTimeOriginal.

    Paired with another tag (a sidecar's corrected time), the file's offset would be stale.
    """
    return values.get(_OFFSET_TIME_TAG, "") if tag == TAG_EXIF_DATE_TIME_ORIGINAL else ""


def read_capture_times(
    image_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
) -> dict[Path, datetime]:
    """
    Read the capture time of every path, from the file and its sidecar, in one exiftool call.

    Returns naive datetimes in the camera's own local time, which is what a capture timestamp means
    and what makes gaps between frames comparable. A video's QuickTime time is put on the same clock
    (see :mod:`~photo_tagger.metadata.capture_times`). Paths with no usable time are absent from the
    result, leaving the caller free to fall back to the file mtime. Reading
    ``EXIF:DateTimeOriginal`` alone, shoot mode missed a time corrected in the sidecar and dated a
    scan without one by its file.
    """
    paths = [path for path in image_paths if path.is_file() and _is_safe_path(path)]
    if not paths:
        return {}
    found = CaptureTimes()
    tags = (*_CAPTURE_TIME_TAGS, _OFFSET_TIME_TAG, *_VIDEO_TIME_TAGS)
    for path, sources in read_field_sources(paths, tags, et=et).items():
        values = sources.values  # the sidecar's answer first
        if any(
            found.add_local(path, values.get(tag, ""), _fallback_offset(tag, values))
            for tag in _CAPTURE_TIME_TAGS
        ):
            continue
        if is_video(path):
            found.add_video(
                path,
                creation_date=values.get(TAG_QUICKTIME_CREATION_DATE, ""),
                create_date=values.get(TAG_QUICKTIME_CREATE_DATE, ""),
            )
    times = found.resolve()
    logger.debug("capture_times_read", requested=len(paths), found=len(times))
    return times


def _drop_unreadable(
    paths: list[Path],
    unreadable: dict[Path, str],
    listed: Container[Path],
) -> list[Path]:
    """
    Move the photos that cannot be read at all from *paths* to *unreadable*, with the reason.

    A photo that is gone can still have a sidecar, which alone would pass for the whole answer. The
    batch read skips a name with a newline, which would pass for a photo with no tags. *listed*
    holds the files ExifTool is asked for. It decides, not a new look at the disk: a photo that goes
    later is missing from ExifTool's answer, and one that comes back later was never asked for.
    """
    kept: list[Path] = []
    for path in paths:
        try:
            safe_exiftool_path(path)  # a sidecar has the same folder and stem
        except ValueError as exc:
            unreadable[path] = str(exc)
            continue
        if path not in listed:
            unreadable[path] = _GONE
            continue
        kept.append(path)
    return kept


def read_field_sources(
    image_paths: Iterable[Path],
    tags: Sequence[str],
    *,
    et: ExifToolLike | None = None,
    unreadable: dict[Path, str] | None = None,
) -> dict[Path, FieldSources]:
    """
    Read *tags* from every photo in *image_paths* and its sidecar, in one batched exiftool call.

    For the callers that have read nothing yet, such as the ``set`` command and a GUI save. The
    pipeline reads the same tags with the rest of a photo's context instead (see
    :func:`read_image_context`). Every input path gets an answer, empty when the read failed.

    A caller that writes next passes *unreadable*: it would take "empty" for "nothing to keep" and
    overwrite the notices. Each photo that could not be read in full then goes there, with the
    reason, and gets no answer. The other photos are not affected.
    """
    paths = list(image_paths)
    targets, target_to_images = build_target_index(paths) if tags else ([], {})
    if tags and unreadable is not None:
        paths = _drop_unreadable(paths, unreadable, target_to_images)
        # The sidecar of a dropped photo is not asked for: its damage would fail the others.
        readable = set(paths)
        target_to_images = {
            target: kept
            for target, images in target_to_images.items()
            if (kept := [image for image in images if image in readable])
        }
        targets = [target for target in targets if Path(target) in target_to_images]
    answers = {path: FieldSources() for path in paths}
    if not targets:
        return answers
    try:
        blocks = batched_get_tags(et, files=targets, tags=list(tags))
    except EXIFTOOL_ERRORS as exc:
        if unreadable is None:
            logger.exception("failed_to_read_field_sources", error=exiftool_reason(exc))
            return answers
        if len(paths) == 1:
            unreadable[paths[0]] = exiftool_reason(exc)
            return {}
        # The call failed as a whole and names no photo, so ask for each one alone.
        alone: dict[Path, FieldSources] = {}
        for path in paths:
            alone |= read_field_sources([path], tags, et=et, unreadable=unreadable)
        return alone
    if unreadable is not None:
        unread = unread_images(blocks, target_to_images)
        unreadable.update(unread)
        paths = [path for path in paths if path not in unread]
    per_photo: defaultdict[Path, list[dict[str, Any]]] = defaultdict(list)
    for block in blocks:
        for path in images_for_block(block, target_to_images):
            per_photo[path].append(block)
    return {path: field_values(per_photo[path], tags) for path in paths}
