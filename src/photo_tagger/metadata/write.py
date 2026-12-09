"""Diff-aware metadata writing to image files and XMP sidecars via ExifTool."""

import os
import secrets
from datetime import datetime
from typing import TYPE_CHECKING, Any

from loguru import logger

from photo_tagger.atomic import copy_with_metadata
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
from photo_tagger.metadata.undo import BACKUP_SUFFIX, UndoJournal
from photo_tagger.metadata.write_plan import WriteTarget, is_raw_file, plan_writes, write_target
from photo_tagger.models import KeywordSet


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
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
    journal: UndoJournal | None = None,
    on_refused: Callable[[Path], None] | None = None,
) -> tuple[bool, list[WriteTarget]]:
    """
    Write *image_path*'s metadata everywhere *sidecar_mode* asks for.

    An entry in *sidecar_overrides* for the photo's extension wins over the mode (see
    :func:`plan_writes`). *keep_current* is passed on to :func:`write_metadata`.

    Returns whether every target was saved, and the ones that were written, for the caller's undo
    journal. A target that already carried every value counts as saved but was not touched, so it is
    left out. A partial failure under "both" still reports what landed, so undo can revert it.

    Each file is looked at, written, and recorded in *journal* under its own lock. A RAW+JPEG pair
    shares one sidecar: planned before the lock, both photos saw no sidecar and no backup, so the
    second write's backup was recorded as part of a new file, and undo left it behind.

    *on_refused* is told of each target where ExifTool refused a tag or value: the same write would
    be refused again, so a caller that retries failures must not retry this one.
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
        with _target_lock(target.path):
            now = WriteTarget.now(target.path, use_sidecar=target.use_sidecar)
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
            if result != WriteResult.UNCHANGED:
                written.append(now)
                if journal is not None:
                    journal.record_writes(image_path, [now], backup=backup)
            if result != WriteResult.REFUSED:
                saved += 1
            elif on_refused is not None:
                on_refused(target.path)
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


# Keyword lists other catalogs keep in XMP beside dc:subject (Windows, digiKam, ACDSee, MediaPro).
_FOREIGN_KEYWORD_TAGS = (
    "XMP-microsoft:LastKeywordXMP",
    "XMP-digiKam:TagsList",
    "XMP-acdsee:Categories",
    "XMP-mediapro:CatalogSets",
)


def _seed_sidecar_from_raw(helper: ExifToolHelper, image_path: Path, sidecar: Path) -> bool:
    """
    Start a new sidecar with the XMP the RAW itself carries; report whether it was made.

    Lightroom reads a RAW's metadata from its sidecar once there is one, so a sidecar that held only
    the new tags hid the rating, creator, and rights the camera wrote into the RAW. Copying the
    RAW's XMP first keeps them. ExifTool writes it to stdout, not to the sidecar's path: it reads
    codes such as %d and %f in an output name, so a folder named "100%done" sent the copy elsewhere.
    Most RAWs carry no XMP at all, which is no failure: there is nothing to copy.
    """
    try:
        packet = helper.execute(
            "-o",
            "-.xmp",
            "-tagsfromfile",
            "@",
            "-xmp:all",
            # Other programs' copies of the keyword list: this one never updates them, so in the
            # new sidecar they would hold the old keywords beside the set this write puts there.
            *(f"--{tag}" for tag in _FOREIGN_KEYWORD_TAGS),
            _safe_exiftool_path(image_path),
            # Bytes, as ExifTool wrote them: no decoding in the platform's code page, and no line
            # endings rewritten on Windows.
            raw_bytes=True,
        )
    except _EXIFTOOL_ERRORS as exc:
        logger.warning("raw_xmp_not_copied", file=image_path.name, error=str(exc))
        return False
    if not isinstance(packet, bytes) or b"x:xmpmeta" not in packet:
        logger.debug("raw_has_no_xmp", file=image_path.name)
        return False
    created = False
    try:
        # "x": the sidecar must still not exist, as the caller checked under the target's lock.
        with sidecar.open("xb") as handle:
            created = True
            handle.write(packet)
    except OSError as exc:
        logger.warning("raw_xmp_not_copied", file=image_path.name, error=str(exc))
        if created:
            # A half-written sidecar (a full disk) would be taken for this write's start.
            sidecar.unlink(missing_ok=True)
        return False
    return True


def _backup_before_write(target_path: Path) -> Path | None:
    """
    Copy *target_path* to its ``*_original`` before the first write, as ExifTool's backup did.

    Return the backup this call made, or None. An existing backup is kept, as ExifTool keeps one: it
    holds the file as it was before any of these writes. Anything at the name counts, a dangling
    symlink too, so the copy never writes through a link. A file that does not exist yet has nothing
    to back up.
    """
    backup = target_path.with_name(target_path.name + BACKUP_SUFFIX)
    if not target_path.exists() or os.path.lexists(backup):
        return None
    copy_with_metadata(target_path.resolve(), backup)
    return backup


def _safety_copy(target_path: Path) -> Path | None:
    """
    Copy *target_path* next to itself for the length of one write, or return None.

    ExifTool writes in place by copying its temporary file over the photo. A full disk or a Ctrl-C
    in that copy leaves a cut-off photo, so a write with no fresh backup keeps this copy until it
    ends. The name is visible on purpose: after a hard crash, it is what the user restores from.
    """
    if not target_path.exists():
        return None
    copy = target_path.with_name(f"{target_path.name}.photo-tagger-{secrets.token_hex(4)}.tmp")
    try:
        copy_with_metadata(target_path.resolve(), copy)
    except OSError as exc:
        # The copy only guards the write; a folder that refuses it must not refuse the write too.
        logger.warning("safety_copy_not_made", target=str(target_path), error=str(exc))
        return None
    return copy


def _file_state(path: Path) -> tuple[int, int] | None:
    """Return the size and the modification time of *path*, or None when it does not exist."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _set_tags_guarded(
    helper: ExifToolHelper,
    set_kwargs: dict[str, Any],
    target_path: Path,
    *,
    made_backup: Path | None,
    seeded: bool,
) -> list[str]:
    """
    Run the write in *set_kwargs*, and clean up after a failure in the way that keeps a good copy.

    Return what :func:`_set_tags` returns. The backup or the safety copy goes only when the target
    is still as it was: a failure that changed it leaves the only good copy, and the log names it.

    An interrupt (Ctrl-C) cleans up nothing. It stops the wait for ExifTool's answer, not ExifTool,
    which may still be about to copy its temporary file over the target: an unchanged file then
    says nothing, and the copy is all there would be to restore.
    """
    guard = made_backup or (None if seeded else _safety_copy(target_path))
    before = _file_state(target_path)
    try:
        refused = _set_tags(helper, set_kwargs, target_path)
    except Exception:
        if seeded:
            # The sidecar was this write's own start; a failed write leaves no file.
            target_path.unlink(missing_ok=True)
        elif guard is not None and _file_state(target_path) != before:
            logger.error("write_failed_file_changed", target=str(target_path), copy=str(guard))
        elif guard is not None:
            # The file is as it was, so a backup of it is no backup of a write. Left behind, it
            # made the next run's write look backed up already, and undo found nothing to restore.
            guard.unlink(missing_ok=True)
        raise
    except BaseException:
        logger.warning(
            "write_interrupted",
            target=str(target_path),
            copy=str(guard) if guard is not None else None,
        )
        raise
    if guard is not None and guard != made_backup:
        guard.unlink(missing_ok=True)
    return refused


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
            # Always in place: ExifTool's own backup renames the original away and writes a new
            # file, which dropped Finder tags and the creation date, turned a symlinked photo into
            # a separate copy, and broke hard links. The backup is made here instead, as a copy.
            made_backup = _backup_before_write(target_path) if backup else None
            seeded = (
                use_sidecar
                and not target_path.exists()
                and is_raw_file(image_path)
                and _seed_sidecar_from_raw(helper, image_path, target_path)
            )
            params: list[str] = ["-overwrite_original_in_place"]
            params.append(history_event_param(datetime.now().astimezone()))
            stamp = _writable_in(target_path, _software_stamp(payload, use_sidecar=use_sidecar))
            recoding = {} if use_sidecar else _iptc_recoding(pending, current)
            set_kwargs: dict[str, Any] = {
                "tags": pending | stamp | recoding,
                "files": [safe_target],
                "params": params,
            }
            refused = _set_tags_guarded(
                helper,
                set_kwargs,
                target_path,
                made_backup=made_backup,
                seeded=seeded,
            )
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
    return WriteResult.REFUSED if refused else WriteResult.WRITTEN
