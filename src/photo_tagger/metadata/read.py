"""Single-photo and targeted metadata reads via ExifTool."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from exiftool.exceptions import ExifToolExecuteError
from loguru import logger

from photo_tagger.config import (
    CAMERA_TAGS,
    LOCATION_TAGS,
    TAG_EXIF_DATE_TIME_ORIGINAL,
    TAG_GPS_POSITION,
)
from photo_tagger.errors import MetadataReadError
from photo_tagger.fields import COPYRIGHT_READ_TAGS
from photo_tagger.metadata import exiftool_io
from photo_tagger.metadata.codec import (
    CaptionValue,
    FieldReading,
    FieldSources,
    ImageContext,
    _accumulate_keyword_blocks,
    _block_has_indicator,
    _dedup_keyword_set,
    _extract_content_hash,
    _extract_gps,
    _extract_named_tags,
    _first_tag_value,
    _is_sidecar_block,
    _parse_exif_datetime,
    _printable_tags,
    _readings_for_field,
    _sidecar_first,
    _winner_first,
    field_values,
)
from photo_tagger.metadata.exiftool_io import (
    _EXIFTOOL_ERRORS,
    READ_PARAMS,
    _batched_get_tags,
    _build_target_index,
    _images_for_block,
    _safe_exiftool_path,
    _safe_exiftool_paths,
    _salvage_partial_json,
    managed_helper,
)
from photo_tagger.metadata.tags import (
    _DESCRIPTION_TAGS,
    _IMAGE_DATA_HASH_TAG,
    _IMAGE_HASH_API,
    _KEYWORD_TAG_TO_FIELD,
    _TAGGED_INDICATOR_TAGS,
    _TITLE_TAGS,
    FIELD_DESCRIPTION,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
)
from photo_tagger.models import KeywordSet


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import datetime

    from exiftool import ExifToolHelper  # type: ignore[attr-defined]

    from photo_tagger.fields import FieldSpec


def read_fields(
    image_path: Path,
    specs: Sequence[FieldSpec],
    *,
    et: ExifToolHelper | None = None,
) -> list[FieldReading]:
    """
    Read the fields in *specs* off a photo and its XMP sidecar, in one exiftool call.

    Returns one entry per distinct value, in the order *specs* lists the fields; a field nothing
    carries is simply absent. This is what ``photo-tagger show`` prints, and it reports the tag
    behind every value because "which copyright does Lightroom actually see" is a question about the
    tag, not about the photo.
    """
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        return []

    tags = list(dict.fromkeys(tag for spec in specs for tag in spec.tags))
    try:
        blocks = _batched_get_tags(et, files=targets, tags=tags)
    except _EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_read_fields", file=str(image_path), error=str(exc))
        return []
    return [reading for spec in specs for reading in _readings_for_field(spec, blocks)]


def read_all_tags(
    image_path: Path,
    *,
    et: ExifToolHelper | None = None,
) -> dict[str, dict[str, str]]:
    """
    Read every tag exiftool reports, keyed by the file it came from.

    The escape hatch behind ``show --all``: the curated field list answers the usual question, and
    this answers the unusual one without making the user leave the tool. Binary payloads (thumbnail
    data, colour profiles) are left out, since a terminal cannot show them anyway.
    """
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        return {}

    try:
        safe_targets = _safe_exiftool_paths(targets)
        with managed_helper(et) as helper:
            try:
                blocks: list[dict[str, Any]] = helper.get_metadata(
                    files=safe_targets,
                    params=list(READ_PARAMS),
                )
            except ExifToolExecuteError as exc:
                blocks = _salvage_partial_json(exc, file_count=len(safe_targets))
    except _EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_read_all_tags", file=str(image_path), error=str(exc))
        return {}

    by_file: dict[str, dict[str, str]] = {}
    for block in blocks:
        # Path() as every other reader does: ExifTool on Windows reports C:/x, not C:\x.
        source = str(Path(str(block.get("SourceFile", image_path))))
        by_file[source] = _printable_tags(block)
    return by_file


def read_caption_values(
    image_path: Path,
    *,
    et: ExifToolHelper | None = None,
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
        blocks = _batched_get_tags(et, files=targets, tags=[*_TITLE_TAGS, *_DESCRIPTION_TAGS])
    except _EXIFTOOL_ERRORS as e:
        logger.exception("failed_to_read_caption", error=str(e))
        return fields

    ordered = _sidecar_first(blocks)
    for field_name, tags in ((FIELD_TITLE, _TITLE_TAGS), (FIELD_DESCRIPTION, _DESCRIPTION_TAGS)):
        # One block is one file, so what is left inside it is the tag priority.
        per_file = [
            CaptionValue(
                value=value,
                source=SOURCE_SIDECAR if _is_sidecar_block(block) else SOURCE_IMAGE,
            )
            for block in ordered
            if (value := _first_tag_value([block], tags)) is not None
        ]
        fields[field_name] = _winner_first(per_file, _first_tag_value(ordered, tags))
    return fields


def read_metadata_sources(
    image_path: Path,
    *,
    et: ExifToolHelper | None = None,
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
        blocks = _batched_get_tags(et, files=targets, tags=list(_TAGGED_INDICATOR_TAGS))
    except _EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_read_metadata_sources", error=str(exc))
        return []

    sources: list[str] = []
    for block in blocks:
        if not _block_has_indicator([block]):
            continue
        label = SOURCE_SIDECAR if _is_sidecar_block(block) else SOURCE_IMAGE
        if label not in sources:
            sources.append(label)
    return sources


_EXIFTOOL_WARNING = "ExifTool:Warning"
_EXIFTOOL_ERROR = "ExifTool:Error"
# Warnings that mean ExifTool could not parse the XMP. Matched in lowercase.
_DAMAGE_WARNINGS = ("format error", "invalid xmp")


def _refuse_skipped_targets(paths: list[Path]) -> None:
    """
    Raise when a file of *paths* has a name the batch read skips as unsafe (a newline, a NUL).

    The skip keeps one odd name from blinding a whole scan, but a strict read answered "no tags" for
    that photo, and the write after it replaced a notice it had never seen.
    """
    for path in paths:
        for target in exiftool_io.metadata_targets(path):
            try:
                _safe_exiftool_path(target)
            except ValueError as exc:
                msg = f"Could not read the tags already on {path.name}: {exc}"
                raise MetadataReadError(msg) from exc


def _damaged_block(blocks: list[dict[str, Any]]) -> str | None:
    """
    Name the first file ExifTool could not parse, or None.

    An error always counts. Of the warnings, only the ones that say the XMP could not be parsed do:
    ExifTool warns about many harmless things (maker notes it skips), and a truncated sidecar shows
    up only as "format error", a sidecar of NUL bytes only as "Invalid XMP".
    """
    for block in blocks:
        source = Path(str(block.get("SourceFile", ""))).name
        if error := block.get(_EXIFTOOL_ERROR):
            return f"{source}: {error}"
        warning = str(block.get(_EXIFTOOL_WARNING, ""))
        if any(marker in warning.casefold() for marker in _DAMAGE_WARNINGS):
            return f"{source}: {warning}"
    return None


def _unread_target(targets: Sequence[str], blocks: list[dict[str, Any]]) -> str | None:
    """
    Name the first of *targets* that came back without a block, or None.

    ExifTool leaves a file it cannot open (no permission, gone mid-read) out of its answer, and
    exits 1. The salvage keeps the other blocks, so a strict read must look for the gap itself: a
    missing sidecar block reads as "no keywords" and the write would replace them.
    """
    returned = {Path(str(block.get("SourceFile", ""))) for block in blocks}
    for target in targets:
        if Path(target) not in returned and Path(_safe_exiftool_path(target)) not in returned:
            return f"{Path(target).name}: ExifTool returned nothing for it"
    return None


def read_image_context(
    image_path: Path,
    *,
    et: ExifToolHelper | None = None,
    include_content_hash: bool = False,
    field_tags: Sequence[str] = (),
    strict: bool = False,
) -> ImageContext:
    """
    Fetch every read-only tag the pipeline needs in a single exiftool call.

    This is the production read path, used by both the CLI's ``process_photo`` and the GUI worker.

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
        msg = f"Could not read the metadata already on {image_path.name}: the file is gone"
        raise MetadataReadError(msg)
    targets = exiftool_io.metadata_targets(image_path)
    if not targets:
        logger.info("no_metadata_targets_found")
        return ImageContext()

    keyword_tags = [tag for tag, _ in _KEYWORD_TAG_TO_FIELD]
    all_tags = list(
        dict.fromkeys(
            [
                *keyword_tags,
                *_TITLE_TAGS,
                *_DESCRIPTION_TAGS,
                *COPYRIGHT_READ_TAGS,
                *LOCATION_TAGS,
                *CAMERA_TAGS,
                TAG_GPS_POSITION,
                *field_tags,
            ],
        ),
    )
    if strict:
        # A damaged sidecar reads as a block with no tags at all, which looks like a photo with
        # nothing on it. Only ExifTool's own complaint tells the two apart.
        all_tags += [_EXIFTOOL_WARNING, _EXIFTOOL_ERROR]
    params: list[str] = []
    if include_content_hash:
        all_tags.append(_IMAGE_DATA_HASH_TAG)
        params = _IMAGE_HASH_API

    try:
        blocks = _batched_get_tags(et, files=targets, tags=all_tags, params=params)
    except _EXIFTOOL_ERRORS as exc:
        if strict:
            msg = f"Could not read the metadata already on {image_path.name}: {exc}"
            raise MetadataReadError(msg) from exc
        logger.exception("failed_to_read_image_context", error=str(exc))
        return ImageContext()

    if strict and (problem := _damaged_block(blocks) or _unread_target(targets, blocks)):
        msg = f"Could not read the metadata already on {image_path.name}: {problem}"
        raise MetadataReadError(msg)

    ordered = _sidecar_first(blocks)
    existing_keywords = KeywordSet()
    _accumulate_keyword_blocks(ordered, existing_keywords)
    _dedup_keyword_set(existing_keywords)

    location_tags = _extract_named_tags(ordered, LOCATION_TAGS)
    camera_info = _extract_named_tags(ordered, CAMERA_TAGS)
    gps_position = _extract_gps(ordered)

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
        existing_title=_first_tag_value(blocks, _TITLE_TAGS),
        existing_description=_first_tag_value(blocks, _DESCRIPTION_TAGS),
        existing_copyright=_first_tag_value(blocks, COPYRIGHT_READ_TAGS),
        location_tags=location_tags,
        gps_position=gps_position,
        camera_info=camera_info,
        content_hash=_extract_content_hash(blocks) if include_content_hash else None,
        field_sources=field_values(blocks, field_tags),
    )


def _is_safe_path(path: Path) -> bool:
    """
    Report whether *path* can go to ExifTool, logging the ones that cannot.

    Checked one path at a time, as the bulk scans do: a single filename with a newline in it must
    not cost every other photo its answer.
    """
    try:
        _safe_exiftool_path(path)
    except ValueError as exc:
        logger.warning("unsafe_exiftool_path_skipped", path=str(path), error=str(exc))
        return False
    return True


def read_capture_times(
    image_paths: Iterable[Path],
    *,
    et: ExifToolHelper | None = None,
) -> dict[Path, datetime]:
    """
    Read ``EXIF:DateTimeOriginal`` for every path in a single exiftool call.

    Returns naive datetimes in the camera's own local time, which is what a capture timestamp means
    and what makes gaps between frames comparable. Paths whose tag is missing, blank, or malformed
    are simply absent from the result, leaving the caller free to fall back to the file mtime.
    """
    paths = [path for path in image_paths if path.is_file() and _is_safe_path(path)]
    if not paths:
        return {}

    try:
        blocks = _batched_get_tags(
            et,
            files=[str(p) for p in paths],
            tags=[TAG_EXIF_DATE_TIME_ORIGINAL],
        )
    except _EXIFTOOL_ERRORS as exc:
        logger.exception("failed_to_read_capture_times", error=str(exc))
        return {}

    by_source = {path: path for path in paths}
    times: dict[Path, datetime] = {}
    for block in blocks:
        source = block.get("SourceFile")
        raw = block.get(TAG_EXIF_DATE_TIME_ORIGINAL)
        if not source or not raw:
            continue
        image_path = by_source.get(Path(str(source)))
        parsed = _parse_exif_datetime(str(raw))
        if image_path is not None and parsed is not None:
            times[image_path] = parsed
    logger.debug("capture_times_read", requested=len(paths), found=len(times))
    return times


def read_field_sources(
    image_paths: Iterable[Path],
    tags: Sequence[str],
    *,
    et: ExifToolHelper | None = None,
    strict: bool = False,
) -> dict[Path, FieldSources]:
    """
    Read *tags* from every photo in *image_paths* and its sidecar, in one batched exiftool call.

    For the callers that have read nothing yet, such as the ``set`` command and a GUI save. The
    pipeline reads the same tags with the rest of a photo's context instead (see
    :func:`read_image_context`). Every input path gets an answer, empty when the read failed.

    With *strict*, a failed read raises :class:`~photo_tagger.errors.MetadataReadError` instead: a
    caller that writes next would take "empty" for "nothing to keep" and overwrite the notices.
    """
    paths = list(image_paths)
    answers = {path: FieldSources() for path in paths}
    if not tags:
        return answers
    targets, target_to_images = _build_target_index(paths)
    if strict and (missing := [path for path in paths if not path.exists()]):
        msg = f"Could not read the tags already on {missing[0].name}: the file is gone"
        raise MetadataReadError(msg)
    if strict:
        _refuse_skipped_targets(paths)
    if not targets:
        return answers
    # Strict reads ask for ExifTool's complaints too: a damaged sidecar reads as an empty block.
    read_tags = [*tags, _EXIFTOOL_WARNING, _EXIFTOOL_ERROR] if strict else list(tags)
    try:
        blocks = _batched_get_tags(et, files=targets, tags=read_tags)
    except _EXIFTOOL_ERRORS as exc:
        if strict:
            msg = f"Could not read the tags already on the photos: {exc}"
            raise MetadataReadError(msg) from exc
        logger.exception("failed_to_read_field_sources", error=str(exc))
        return answers
    if strict and (problem := _damaged_block(blocks) or _unread_target(targets, blocks)):
        msg = f"Could not read the tags already on the photos: {problem}"
        raise MetadataReadError(msg)
    per_photo: dict[Path, list[dict[str, Any]]] = {path: [] for path in paths}
    for block in blocks:
        for path in _images_for_block(block, target_to_images):
            per_photo[path].append(block)
    return {path: field_values(found, tags) for path, found in per_photo.items()}
