"""Diff-aware metadata writing to image files and XMP sidecars via ExifTool."""

from datetime import datetime
from typing import TYPE_CHECKING, Any

from loguru import logger

from photo_tagger.keywords import keep_current_keywords as _keep_current_keywords
from photo_tagger.metadata.codec import (
    _accumulate_keyword_blocks,
    _build_write_payload,
    _changed_payload,
    _dedup_keyword_set,
    _fit_iptc,
    _iptc_recoding,
    _read_list,
    _software_stamp,
    _writable_in,
    history_event_param,
)
from photo_tagger.metadata.exiftool_io import (
    _EXIFTOOL_ERRORS,
    READ_PARAMS,
    _safe_exiftool_path,
    _set_tags,
    _target_lock,
    managed_helper,
)
from photo_tagger.metadata.tags import WriteResult
from photo_tagger.metadata.write_plan import WriteTarget, plan_writes, write_target
from photo_tagger.models import KeywordSet


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from exiftool import ExifToolHelper  # type: ignore[attr-defined]

    from photo_tagger.config import SidecarMode, SidecarOverrides


def write_metadata_everywhere(  # noqa: PLR0913 - distinct optional fields are clearer as kwargs.
    image_path: Path,
    keywords: KeywordSet,
    *,
    description: str | None = None,
    title: str | None = None,
    extra: Mapping[str, str] | None = None,
    backup: bool = True,
    sidecar_mode: SidecarMode,
    sidecar_overrides: SidecarOverrides | None = None,
    et: ExifToolHelper | None = None,
    keep_current: bool = False,
) -> tuple[bool, list[WriteTarget]]:
    """
    Write *image_path*'s metadata everywhere *sidecar_mode* asks for.

    An entry in *sidecar_overrides* for the photo's extension wins over the mode (see
    :func:`plan_writes`). *keep_current* is passed on to :func:`write_metadata`.

    Returns whether every target was saved, and the ones that were written, for the caller's undo
    journal. A target that already carried every value counts as saved but was not touched, so it is
    left out. A partial failure under "both" still reports what landed, so undo can revert it.
    """
    targets = plan_writes(image_path, sidecar_mode, sidecar_overrides)
    # A --set of EXIF tags under "both": the photo takes them, and the sidecar has nothing to hold.
    # That is not a failure, and there is no file to write or to journal.
    idle_sidecar = len(targets) > 1 and not _build_write_payload(
        keywords,
        description,
        title,
        use_sidecar=True,
        extra=extra,
    )
    saved = 0
    written: list[WriteTarget] = []
    for target in targets:
        if target.use_sidecar and idle_sidecar:
            saved += 1
            continue
        result = write_metadata(
            image_path,
            keywords,
            description=description,
            title=title,
            extra=extra,
            backup=backup,
            use_sidecar=target.use_sidecar,
            et=et,
            keep_current=keep_current,
        )
        if not result:
            continue
        saved += 1
        if result != WriteResult.UNCHANGED:
            written.append(target)
    return (saved == len(targets), written)


def _read_current(
    helper: ExifToolHelper,
    target: Path,
    tags: Iterable[str],
) -> dict[str, Any] | None:
    """Read *tags* off *target* as it is now, or None when there is nothing to compare with."""
    tag_list = list(tags)
    if not tag_list or not target.exists():
        return None
    try:
        blocks = helper.get_tags(
            files=[_safe_exiftool_path(target)],
            tags=tag_list,
            params=list(READ_PARAMS),
        )
    except _EXIFTOOL_ERRORS as exc:
        # A failed read only costs the comparison: the write goes ahead as before.
        logger.warning("metadata_compare_read_failed", target=str(target), error=str(exc))
        return None
    return dict(blocks[0]) if blocks else None


def _target_payload(  # noqa: PLR0913 - the fields of one write as write_metadata takes them.
    target_path: Path,
    keywords: KeywordSet,
    description: str | None,
    title: str | None,
    *,
    use_sidecar: bool,
    extra: Mapping[str, str] | None,
) -> dict[str, str | list[str]]:
    """Build the tags *target_path* gets, cut to what its file type and IPTC can hold."""
    payload = _build_write_payload(
        keywords,
        description,
        title,
        use_sidecar=use_sidecar,
        extra=extra,
    )
    return payload if use_sidecar else _fit_iptc(_writable_in(target_path, payload))


def _keywords_in(current: Mapping[str, Any]) -> KeywordSet:
    """Return the keywords in *current*, one compare read of a target."""
    found = KeywordSet()
    _accumulate_keyword_blocks([dict(current)], found)
    _dedup_keyword_set(found)
    return found


def write_metadata(  # noqa: PLR0913 - distinct optional fields are clearer as kwargs.
    image_path: Path,
    keywords: KeywordSet,
    *,
    description: str | None = None,
    title: str | None = None,
    extra: Mapping[str, str] | None = None,
    backup: bool = True,
    use_sidecar: bool = True,
    et: ExifToolHelper | None = None,
    keep_current: bool = False,
) -> WriteResult:
    """
    Write tags to either the image file or an XMP sidecar in Lightroom-compatible format.

    Only the tags whose value differs from what the target already carries are written. ExifTool
    rewrites a file even for identical values, which moves its mtime, and a backup tool such as
    rsync then copies an unchanged photo again. A write that does happen also names photo-tagger as
    its software (see :data:`SOFTWARE_AGENT`).

    Args:
        image_path: Path to the image file. The sidecar shares its name with a `.xmp` extension.
        keywords: A :class:`KeywordSet` of subject, hierarchical, and weighted keywords.
        description: Optional short description to write to XMP (and, when embedding, to
            EXIF:ImageDescription, so no camera-written value survives underneath).
        title: Optional short title to write to XMP-dc:Title and IPTC:ObjectName.
        extra: Optional resolved tag map for the fields the model has no part in (copyright,
            creator, raw `--set` assignments). See :mod:`photo_tagger.fields`.
        backup: If True, let ExifTool create a backup (`_original` suffix where applicable).
        use_sidecar: If True, write to a sidecar; otherwise embed in the source file.
        et: Optional already-open ExifToolHelper to reuse across a batch.
        keep_current: If True, also keep the keywords the target holds at the time of the write.
            The pipeline sets it when it preserves keywords: another photo sharing the sidecar
            may have added some since this photo's read (see :func:`keep_current_keywords`).

    Returns:
        WRITTEN on success, UNCHANGED when the target already carried every value (it is not
        touched), and FAILED on failure.
    """
    target_path = write_target(image_path, use_sidecar=use_sidecar)
    payload = _target_payload(
        target_path,
        keywords,
        description,
        title,
        use_sidecar=use_sidecar,
        extra=extra,
    )
    if not payload:
        logger.warning("no_data_to_write", file=image_path.name)
        return WriteResult.FAILED
    if not target_path.exists() and all(value in ("", []) for value in payload.values()):
        # Only deletes (a cleared keyword list), and no file yet to delete from: creating a sidecar
        # that holds nothing but its own History would be the one change this write makes.
        logger.info("metadata_unchanged", target=str(target_path))
        return WriteResult.UNCHANGED

    try:
        safe_target = _safe_exiftool_path(target_path)
        with _target_lock(target_path), managed_helper(et) as helper:
            current = _read_current(helper, target_path, _read_list(payload))
            if keep_current and current is not None and not keywords.is_empty():
                # Under the lock, so no other writer of this file can land between read and write.
                keywords = _keep_current_keywords(keywords, _keywords_in(current))
                payload = _target_payload(
                    target_path,
                    keywords,
                    description,
                    title,
                    use_sidecar=use_sidecar,
                    extra=extra,
                )
            pending = (
                payload
                if current is None
                else _changed_payload(payload, current, use_sidecar=use_sidecar)
            )
            if not pending:
                logger.info("metadata_unchanged", target=str(target_path))
                return WriteResult.UNCHANGED
            # The stamp joins only a write that happens anyway. Compared like the rest, it would
            # never match (the history grows with every save), and no file would stay untouched.
            params: list[str] = [] if backup else ["-overwrite_original"]
            params.append(history_event_param(datetime.now().astimezone()))
            stamp = _writable_in(target_path, _software_stamp(payload, use_sidecar=use_sidecar))
            recoding = {} if use_sidecar else _iptc_recoding(pending, current)
            set_kwargs: dict[str, Any] = {
                "tags": pending | stamp | recoding,
                "files": [safe_target],
                "params": params,
            }
            _set_tags(helper, set_kwargs, target_path)
    except _EXIFTOOL_ERRORS as e:
        logger.exception("xmp_write_failed", error=str(e), target=str(target_path))
        return WriteResult.FAILED

    logger.info(
        "metadata_written_successfully",
        target=str(target_path),
        mode="sidecar" if use_sidecar else "embedded",
        subject_keywords=len(keywords.subject),
        hierarchical_keywords=len(keywords.hierarchical),
        extra_tags=len(extra or {}),
        changed_tags=len(pending),
        backup_created=backup,
    )
    return WriteResult.WRITTEN
