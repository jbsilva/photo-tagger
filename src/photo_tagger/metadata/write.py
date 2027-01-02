"""Diff-aware metadata writing to image files and XMP sidecars via ExifTool."""

import os
from datetime import datetime
from typing import Any
lazy from collections.abc import Iterable, Mapping
lazy from pathlib import Path

from exiftool.exceptions import ExifToolExecuteError
from loguru import logger

from photo_tagger.atomic import copy_with_metadata, discard_copy
from photo_tagger.config import is_video
from photo_tagger.keywords import keep_current_keywords as _keep_current_keywords
from photo_tagger.metadata.codec import (
    accumulate_keyword_blocks,
    build_write_payload,
    changed_payload,
    dedup_keyword_set,
    first_tag_value,
    fit_iptc,
    history_event_param,
    iptc_digest_refresh,
    iptc_recoding,
    read_list,
    sidecar_writable,
    software_stamp,
    unkept_tags,
    with_utf8_iptc,
    writable_in,
)
from photo_tagger.metadata.exiftool_io import (
    EXIFTOOL_ERRORS,
    READ_PARAMS,
    ExifToolLike,
    apply_tags,
    batched_get_tags,
    exiftool_reason,
    managed_helper,
    safe_exiftool_path,
    target_lock,
)
from photo_tagger.metadata.tags import (
    DESCRIPTION_TAGS,
    FIELD_DESCRIPTION,
    FIELD_TITLE,
    FOREIGN_KEYWORD_TAGS,
    TAGGED_INDICATOR_TAGS,
    TITLE_TAGS,
    WriteResult,
)
from photo_tagger.metadata.undo import BACKUP_SUFFIX, RunBackups, safety_copy_path
from photo_tagger.metadata.write_plan import is_raw_file, same_stem, write_target
from photo_tagger.models import KeywordSet


def _read_current(
    helper: ExifToolLike,
    target: Path,
    tags: Iterable[str],
) -> dict[str, Any] | None:
    """Read *tags* off *target* as it is now, or None when there is nothing to compare with."""
    tag_list = list(tags)
    if not tag_list or not target.exists():
        return None
    try:
        blocks = helper.get_tags(
            files=[safe_exiftool_path(target)],
            tags=tag_list,
            params=list(READ_PARAMS),
        )
    except OSError:
        # ExifTool itself stopped, which says nothing about the file. Written blind, a shared
        # sidecar would lose the keywords another photo put there; the retry pass reads it again.
        raise
    except EXIFTOOL_ERRORS as exc:
        # A failed read only costs the comparison: the write goes ahead as before.
        logger.warning(
            "metadata_compare_read_failed",
            target=str(target),
            error=exiftool_reason(exc),
        )
        return None
    return with_utf8_iptc(blocks[0]) if blocks else None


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
    payload = build_write_payload(
        keywords,
        description,
        title,
        use_sidecar=use_sidecar,
        extra=extra,
    )
    return payload if use_sidecar else fit_iptc(writable_in(target_path, payload))


def _seed_sidecar_from_raw(helper: ExifToolLike, image_path: Path, sidecar: Path) -> bool:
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
            *(f"--{tag}" for tag in FOREIGN_KEYWORD_TAGS),
            safe_exiftool_path(image_path),
            # Bytes, as ExifTool wrote them: no decoding in the platform's code page, and no line
            # endings rewritten on Windows.
            raw_bytes=True,
        )
    except OSError:
        raise  # ExifTool itself stopped: a sidecar without the RAW's XMP would hide it for good
    except EXIFTOOL_ERRORS as exc:
        logger.warning("raw_xmp_not_copied", file=image_path.name, error=exiftool_reason(exc))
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


def _backup_before_write(target_path: Path, run_backups: RunBackups | None) -> Path | None:
    """
    Copy *target_path* to its ``*_original`` before the first write, as ExifTool's backup did.

    Return the backup this call made, or None. An existing backup is kept, as ExifTool keeps one: it
    holds the file as it was before any of these writes. Anything at the name counts, a dangling
    symlink too, so the copy never writes through a link. A file that does not exist yet has nothing
    to back up.

    With *run_backups*, a file whose ``*_original`` predates this run is copied into the run's own
    folder instead, so the undo of this run has the file as the run found it.
    """
    backup = target_path.with_name(target_path.name + BACKUP_SUFFIX)
    if not target_path.exists():
        return None
    if not os.path.lexists(backup):
        copy_with_metadata(target_path.resolve(), backup)
        if run_backups is not None:
            run_backups.note_original(target_path)
        return backup
    if run_backups is None or not run_backups.needs_copy(target_path):
        return None
    return run_backups.copy(target_path)


def _safety_copy(target_path: Path) -> Path | None:
    """
    Copy *target_path* next to itself for the length of one write, or return None.

    ExifTool writes in place by copying its temporary file over the photo. A full disk or a Ctrl-C
    in that copy leaves a cut-off photo, so a write with no fresh backup keeps this copy until it
    ends.
    """
    if not target_path.exists():
        return None
    copy = safety_copy_path(target_path)
    try:
        copy_with_metadata(target_path.resolve(), copy)
    except OSError as exc:
        # The copy only guards the write; a folder that refuses it must not refuse the write too.
        logger.warning("safety_copy_not_made", target=str(target_path), error=str(exc))
        return None
    return copy


def file_state(path: Path) -> tuple[int, int] | None:
    """Return the size and the modification time of *path*, or None when it cannot be looked at."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _drop_guard(guard: Path, run_backups: RunBackups | None) -> None:
    """Delete *guard*; a run copy gives its bytes back to the run's budget as it goes."""
    if run_backups is not None and guard.parent == run_backups.folder:
        run_backups.discard(guard)
    else:
        discard_copy(guard)


def _set_tags_guarded(  # noqa: PLR0913 - the write and each copy that may guard it.
    helper: ExifToolLike,
    set_kwargs: dict[str, Any],
    target_path: Path,
    *,
    made_backup: Path | None,
    seeded: bool,
    run_backups: RunBackups | None = None,
) -> list[str]:
    """
    Run the write in *set_kwargs*, and clean up after a failure in the way that keeps a good copy.

    Return what :func:`apply_tags` returns. The backup or the safety copy goes only when the target
    is still as it was: a failure that changed it leaves the only good copy, and the log names it.

    An interrupt (Ctrl-C) cleans up nothing. It stops the wait for ExifTool's answer, not ExifTool,
    which may still be about to copy its temporary file over the target: an unchanged file then
    says nothing, and the copy is all there would be to restore.
    """
    guard = made_backup or (None if seeded else _safety_copy(target_path))
    before = file_state(target_path)
    try:
        refused = apply_tags(helper, set_kwargs, target_path)
    except Exception:
        if seeded:
            # The sidecar was this write's own start; a failed write leaves no file.
            target_path.unlink(missing_ok=True)
        elif guard is not None and file_state(target_path) != before:
            logger.error("write_failed_file_changed", target=str(target_path), copy=str(guard))
        elif guard is not None:
            # The file is as it was, so a backup of it is no backup of a write. Left behind, it
            # made the next run's write look backed up already, and undo found nothing to restore.
            _drop_guard(guard, run_backups)
        raise
    except BaseException:
        logger.warning(
            "write_interrupted",
            target=str(target_path),
            copy=str(guard) if guard is not None else None,
        )
        raise
    if guard is not None and guard != made_backup:
        discard_copy(guard)
    return refused


def _unkept_after_write(
    helper: ExifToolLike,
    target_path: Path,
    pending: dict[str, str | list[str]],
    *,
    use_sidecar: bool,
) -> list[str]:
    """
    Read back what the write set, and name each tag the file does not hold.

    The same read as the one before the write, so it costs one ExifTool call. A failed read names
    nothing: the write itself went through.
    """
    try:
        after = _read_current(helper, target_path, read_list(pending))
    except OSError as exc:
        logger.warning("metadata_compare_read_failed", target=str(target_path), error=str(exc))
        return []
    if after is None:
        return []
    unkept, altered = unkept_tags(pending, after, use_sidecar=use_sidecar)
    if altered:
        logger.warning("tags_read_back_different", target=str(target_path), tags=altered)
    if unkept:
        logger.warning("tags_not_kept_after_write", target=str(target_path), tags=unkept)
    return unkept


def _keywords_in(current: Mapping[str, Any]) -> KeywordSet:
    """Return the keywords in *current*, one compare read of a target."""
    found = KeywordSet()
    accumulate_keyword_blocks([dict(current)], found)
    dedup_keyword_set(found)
    return found


def seed_source(image_path: Path, target_path: Path, seed_from: Path | None) -> Path | None:
    """
    Return the file whose XMP a new sidecar at *target_path* starts from, or None.

    The photo itself, when it is a RAW or a video (its embedded XMP packet). For a JPEG, the RAW of
    the same name (*seed_from*) whose sidecar this very file is: a JPEG that wrote IMG.xmp first hid
    the RAW's rating and rights behind it, since the RAW's own save then found the sidecar there and
    seeded nothing. The disk may take img.xmp for the RAW's IMG.xmp.
    """
    if is_raw_file(image_path) or is_video(image_path):
        return image_path
    if seed_from is None:
        return None
    of_raw = write_target(seed_from, use_sidecar=True)
    if of_raw == target_path:
        return seed_from
    names = {path.name.casefold() for path in (of_raw, target_path)}
    return seed_from if len(names) == 1 and same_stem(seed_from, image_path) else None


def _held_captions(
    guarded: Mapping[str, tuple[str, ...]],
    block: Mapping[str, Any],
) -> dict[str, str]:
    """Return the captions that *block*, one file's tags, holds, of the *guarded* fields."""
    found = {name: first_tag_value([dict(block)], tags) for name, tags in guarded.items()}
    return {name: value for name, value in found.items() if value}


def _held_by_raw(
    helper: ExifToolLike,
    image_path: Path,
    target_path: Path,
    seed_from: Path | None,
) -> dict[str, Any] | None:
    """
    Read the keywords and captions of the RAW whose sidecar a JPEG is about to write, or None.

    Catalogs read the sidecar first, so the JPEG's own values there would hide the RAW's.
    """
    source = seed_source(image_path, target_path, seed_from)
    if source is None or source == image_path:
        return None  # the photo's own values were read before this write
    try:
        blocks = batched_get_tags(helper, files=[str(source)], tags=list(TAGGED_INDICATOR_TAGS))
    except OSError:
        raise  # ExifTool itself stopped: written blind, the sidecar would hide the RAW's keywords
    except EXIFTOOL_ERRORS:
        return None  # a RAW deleted since the scan, say; the copy of its XMP logs the reason
    return blocks[0] if blocks else None


def _apply_write(  # noqa: PLR0913, PLR0917 - one write step; each argument is a distinct input.
    helper: ExifToolLike,
    image_path: Path,
    target_path: Path,
    payload: dict[str, str | list[str]],
    pending: dict[str, str | list[str]],
    current: Mapping[str, Any] | None,
    *,
    use_sidecar: bool,
    backup: bool,
    run_backups: RunBackups | None,
    seed_from: Path | None = None,
) -> bool:
    """Back up, stamp, and write the *pending* tags; return True when a tag was refused."""
    # Before the backup: a name that ExifTool cannot take must not leave one behind.
    files = [safe_exiftool_path(target_path)]
    # The stamp joins only a write that happens anyway. Compared like the rest, it would
    # never match (the history grows with every save), and no file would stay untouched.
    # Always in place: ExifTool's own backup renames the original away and writes a new
    # file, which dropped Finder tags and the creation date, turned a symlinked photo into
    # a separate copy, and broke hard links. The backup is made here instead, as a copy.
    made_backup = _backup_before_write(target_path, run_backups) if backup else None
    source = seed_source(image_path, target_path, seed_from)
    seeded = (
        use_sidecar
        and source is not None
        and not target_path.exists()
        and _seed_sidecar_from_raw(helper, source, target_path)
    )
    params: list[str] = ["-overwrite_original_in_place"]
    params.append(history_event_param(datetime.now().astimezone()))
    stamp = writable_in(target_path, software_stamp(payload, use_sidecar=use_sidecar))
    recoding = {} if use_sidecar else iptc_recoding(pending, current)
    digest = {} if use_sidecar else iptc_digest_refresh(payload, pending, current)
    set_kwargs: dict[str, Any] = {
        "tags": pending | stamp | recoding | digest,
        "files": files,
        "params": params,
    }
    refused = _set_tags_guarded(
        helper,
        set_kwargs,
        target_path,
        made_backup=made_backup,
        seeded=seeded,
        run_backups=run_backups,
    ) or _unkept_after_write(helper, target_path, pending, use_sidecar=use_sidecar)
    return bool(refused)


def write_metadata(  # noqa: PLR0913 - distinct optional fields are clearer as kwargs.
    image_path: Path,  # NOSONAR S107 - the same reason
    keywords: KeywordSet,
    *,
    description: str | None = None,
    title: str | None = None,
    extra: Mapping[str, str] | None = None,
    backup: bool = True,
    use_sidecar: bool = True,
    et: ExifToolLike | None = None,
    keep_current: bool = False,
    run_backups: RunBackups | None = None,
    seed_from: Path | None = None,
    keep_title: bool = False,
    keep_description: bool = False,
    kept: dict[str, str | None] | None = None,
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
        et: Optional already-open ExifTool helper to reuse across a batch.
        keep_current: If True, also keep the keywords the target holds at the time of the write.
            The pipeline sets it when it preserves keywords: another photo sharing the sidecar
            may have added some since this photo's read (see :func:`keep_current_keywords`).
        run_backups: The run's own backups, for a file whose ``*_original`` predates the run (see
            :class:`~photo_tagger.metadata.undo.RunBackups`). Only used when *backup* is set.
        seed_from: For a JPEG or a HEIF, the RAW of the same name. A new sidecar that is that RAW's
            own starts from the RAW's XMP, as it would if the RAW had written it first.
        keep_title: If True, a sidecar that holds a title at the time of the write keeps it, for the
            same reason as *keep_current*, and so does one whose RAW (*seed_from*) holds one. The
            caller decides for the photo itself.
        keep_description: The same for the description.
        kept: Filled with each caption left out for that reason, by field name: the text the sidecar
            has instead, or None when only the RAW holds one.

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
        if target_path.is_symlink():
            # write_target follows a link to a file that exists, so this one points nowhere, and
            # ExifTool would create the new sidecar wherever it points.
            msg = f"the sidecar name is a symlink to nothing: {target_path}"
            raise FileExistsError(msg)
        with target_lock(target_path), managed_helper(et) as helper:
            existed = target_path.exists()
            # Under the lock, so no other writer of this file can land between read and write.
            current = _read_current(helper, target_path, read_list(payload))
            guarded = {
                name: tags
                for name, tags, caption, keep in (
                    (FIELD_TITLE, TITLE_TAGS, title, keep_title),
                    (FIELD_DESCRIPTION, DESCRIPTION_TAGS, description, keep_description),
                )
                if use_sidecar and keep and caption is not None
            }
            # A sidecar without a title does not mean that its RAW has none: one that sits in the
            # RAW's IPTC or EXIF is left out of the sidecar by the RAW's own save.
            in_raw = (
                _held_by_raw(helper, image_path, target_path, seed_from)
                if not existed or len(_held_captions(guarded, current or {})) < len(guarded)
                else None
            )
            held = current or in_raw
            if held:
                if keep_current and not keywords.is_empty():
                    keywords = _keep_current_keywords(keywords, _keywords_in(held))
                # A new sidecar starts as a copy of the RAW's XMP.
                seeded = {} if existed else sidecar_writable(in_raw or {})
                left_out: dict[str, str | None] = {
                    **dict.fromkeys(_held_captions(guarded, in_raw or {})),
                    **_held_captions(guarded, current or seeded),
                }
                title = None if FIELD_TITLE in left_out else title
                description = None if FIELD_DESCRIPTION in left_out else description
                if kept is not None:
                    kept.update(left_out)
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
                else changed_payload(payload, current, use_sidecar=use_sidecar)
            )
            if not pending:
                logger.info("metadata_unchanged", target=str(target_path))
                return WriteResult.UNCHANGED
            refused = _apply_write(
                helper,
                image_path,
                target_path,
                payload,
                pending,
                current,
                use_sidecar=use_sidecar,
                backup=backup,
                run_backups=run_backups,
                seed_from=seed_from,
            )
    except ExifToolExecuteError as exc:
        # ExifTool refused the file. Its own words are the reason, and a traceback adds none.
        logger.error("xmp_write_failed", error=exiftool_reason(exc), target=str(target_path))
        return WriteResult.FAILED
    except EXIFTOOL_ERRORS as exc:
        logger.exception("xmp_write_failed", error=str(exc), target=str(target_path))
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
