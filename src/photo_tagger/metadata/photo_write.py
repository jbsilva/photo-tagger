"""
The one write path: put one photo's changes in every file its sidecar mode names.

The pipeline, ``photo-tagger set``, and the GUI's saves all write through :func:`write_photo`. They
used to assemble their writes each in its own way, and differed on an empty write (one failed the
photo, one skipped it), on refused values, and on what the undo journal recorded.
"""

from dataclasses import dataclass, field, replace
from typing import NamedTuple
lazy from collections.abc import Callable, Mapping, Sequence
lazy from pathlib import Path

from loguru import logger

from photo_tagger.metadata.codec import build_write_payload, sidecar_writable
from photo_tagger.metadata.exiftool_io import ExifToolLike, target_lock
from photo_tagger.metadata.tags import WriteResult
from photo_tagger.metadata.write import file_state, write_metadata
from photo_tagger.metadata.write_plan import WriteTarget, plan_writes
from photo_tagger.models import KeywordSet
lazy from photo_tagger.config import SidecarMode, SidecarOverrides
lazy from photo_tagger.metadata.undo import UndoJournal


@dataclass(frozen=True, slots=True)
class PhotoChanges:
    """
    What one save puts on a photo.

    Each caption has three states: None keeps what the file holds, "" clears it, and any other
    text replaces it. The keywords say themselves whether they merge or replace (see
    :class:`KeywordSet`). *extra* is the resolved copyright and ``--set`` tags, applied last.

    *in_photo* is what the photo itself gets instead, under "both": each file keeps its own notice
    and captions, so one that only the sidecar holds still goes into the photo. None when the two
    files get the same. :func:`changes_per_file` fills it in.
    """

    keywords: KeywordSet = field(default_factory=KeywordSet)
    title: str | None = None
    description: str | None = None
    extra: Mapping[str, str] = field(default_factory=dict)
    in_photo: PhotoChanges | None = None

    def for_target(self, target: WriteTarget) -> PhotoChanges:
        """Return what *target* gets."""
        return self if self.in_photo is None or target.use_sidecar else self.in_photo

    def with_keywords(self, keywords: KeywordSet) -> PhotoChanges:
        """Return this change with *keywords* for every file."""
        photo = None if self.in_photo is None else replace(self.in_photo, keywords=keywords)
        return replace(  # NOSONAR S5886 - replace() returns the type of self
            self,
            keywords=keywords,
            in_photo=photo,
        )

    def in_any_file(self) -> PhotoChanges:
        """
        Return everything the save writes, in whichever file, for a preview.

        Where the two files get other values, the sidecar's is shown: catalogs read it first.
        """
        photo = self.in_photo
        if photo is None:
            return self
        return PhotoChanges(
            keywords=self.keywords,
            title=photo.title if self.title is None else self.title,
            description=photo.description if self.description is None else self.description,
            extra={**photo.extra, **sidecar_writable(self.extra)},
        )

    def is_empty(self) -> bool:
        """Whether the save would change nothing: every field is kept as the photo has it."""
        return (
            not self.keywords.writes_something()
            and self.title is None
            and self.description is None
            and not self.extra
            and (self.in_photo is None or self.in_photo.is_empty())
        )


def changes_per_file(
    targets: Sequence[WriteTarget],
    changes_for: Callable[[WriteTarget], PhotoChanges],
) -> PhotoChanges:
    """Combine what *changes_for* gives each of *targets*, which :func:`plan_writes` lists."""
    *photo, last = map(changes_for, targets)  # the photo comes before its sidecar
    if not photo or photo[0] == last:
        return last
    return replace(last, in_photo=photo[0])  # NOSONAR S5886 - replace() returns the type of last


@dataclass(frozen=True, slots=True)
class WritePolicy:
    """
    Where and how a save writes, the same for every photo of a run.

    *keep_current* also keeps the keywords a target holds at the moment of the write, read under
    its lock: a RAW+JPEG pair shares one sidecar, so the second photo's save must not drop what
    the first just wrote. *seed_raws* maps a JPEG to the RAW of the same name (see
    :func:`~photo_tagger.metadata.write_plan.raws_by_jpeg`): when the JPEG makes their sidecar,
    it starts from the RAW's XMP.
    """

    sidecar_mode: SidecarMode
    sidecar_overrides: SidecarOverrides | None = None
    backup: bool = True
    keep_current: bool = False
    seed_raws: Mapping[Path, Path] = field(default_factory=dict)


class PhotoWrite(NamedTuple):
    """Whether every target was saved, and the files that were written, for the undo journal."""

    saved: bool
    written: list[WriteTarget]


def plan_photo_write(
    image_path: Path,
    changes: PhotoChanges,
    policy: WritePolicy,
) -> list[WriteTarget]:
    """
    List the files a save of *changes* writes, in order.

    An entry in the policy's sidecar overrides for the photo's extension wins over its mode (see
    :func:`plan_writes`). Under "both", a file that would get nothing is left out: a ``--set`` of
    EXIF tags lands in the photo alone, which is no failure, and no file to write or to journal. An
    empty change touches no file at all.
    """
    if changes.is_empty():
        return []
    targets = plan_writes(image_path, policy.sidecar_mode, policy.sidecar_overrides)
    if len(targets) == 1:
        return targets
    return [target for target in targets if _payload_for(target, changes)]


def _payload_for(target: WriteTarget, changes: PhotoChanges) -> dict[str, str | list[str]]:
    """Return the tags *changes* puts on *target*, empty when it has nothing for that file."""
    wanted = changes.for_target(target)
    return build_write_payload(
        wanted.keywords,
        wanted.description,
        wanted.title,
        use_sidecar=target.use_sidecar,
        extra=wanted.extra,
    )


def write_photo(  # noqa: PLR0913 - the change and the policy and three optional run helpers.
    image_path: Path,
    changes: PhotoChanges,
    policy: WritePolicy,
    *,
    et: ExifToolLike | None = None,
    journal: UndoJournal | None = None,
    on_refused: Callable[[Path], None] | None = None,
) -> PhotoWrite:
    """
    Write *changes* to every file :func:`plan_photo_write` lists for *image_path*.

    A partial failure under "both" still reports what landed, so undo can revert it. A target that
    already carried every value counts as saved but was not touched, so it is left out of the
    written files and of *journal*. An empty change saves without touching any file: it is the
    photo as asked, and failing it made the pipeline's retry pass pay for a second answer.

    Each file is looked at, written, and recorded in *journal* under its own lock. A RAW+JPEG pair
    shares one sidecar: planned before the lock, both photos saw no sidecar and no backup, so the
    second write's backup was recorded as part of a new file, and undo left it behind.

    *on_refused* is told of each target where ExifTool refused a tag or value: the same write would
    be refused again, so a caller that retries failures must not retry this one.
    """
    targets = plan_photo_write(image_path, changes, policy)
    if not targets:
        logger.info("metadata_unchanged", file=image_path.name)
        return PhotoWrite(saved=True, written=[])
    saved = 0
    written: list[WriteTarget] = []
    for target in targets:
        wanted = changes.for_target(target)
        with target_lock(target.path):
            now = WriteTarget.now(target.path, use_sidecar=target.use_sidecar)
            before = file_state(target.path)
            try:
                result = write_metadata(
                    image_path,
                    wanted.keywords,
                    description=wanted.description,
                    title=wanted.title,
                    extra=wanted.extra,
                    backup=policy.backup,
                    use_sidecar=target.use_sidecar,
                    et=et,
                    keep_current=policy.keep_current,
                    run_backups=journal.run_backups if journal is not None else None,
                    seed_from=policy.seed_raws.get(image_path),
                )
            except BaseException:
                # Ctrl-C included: it stops the wait, and the photo may be cut short by then.
                if journal is not None and file_state(target.path) != before:
                    journal.record_writes(image_path, [now], backup=policy.backup)
                raise
            # A write can fail with the file already changed (a full disk, a killed ExifTool). It
            # goes in the journal too, so undo restores it from its backup. With backups off, the
            # log names the copy that the write kept.
            touched = (
                result != WriteResult.UNCHANGED if result else file_state(target.path) != before
            )
            if touched:
                written.append(now)
                if journal is not None:
                    journal.record_writes(image_path, [now], backup=policy.backup)
            if not result:
                continue
            if result != WriteResult.REFUSED:
                saved += 1
            elif on_refused is not None:
                on_refused(target.path)
    return PhotoWrite(saved=saved == len(targets), written=written)
