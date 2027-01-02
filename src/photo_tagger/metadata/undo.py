"""
Record what a run wrote, so it can be put back.

A single bad prompt across five hundred photos used to be unwound by hand: ExifTool leaves
``*_original`` backups and photo-tagger creates sidecars, but nothing tied them to a run or knew
which sidecars existed beforehand. This module keeps that record.

Every write appends one line to a JSON-lines journal under the state directory (see
:func:`photo_tagger.config.state_dir`). ``photo-tagger undo`` reads the newest journal back and, for
each entry, either restores the ExifTool backup over the file or deletes the sidecar the run
created. Recording is on by default precisely because the runs people want to undo are the ones they
did not plan to.

Safety comes from the recorded size and mtime: an entry whose file has changed since the run is
refused rather than reverted, because that change is the user's later edit, not ours.
"""

import contextlib
import glob
import hashlib
import json
import math
import os
import secrets
import stat
import threading
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self, TypeIs
lazy from collections.abc import Container, Iterable

from loguru import logger

from photo_tagger.atomic import (
    copy_back_in_place,
    copy_with_metadata,
    discard_copy,
    unlink_when_free,
    write_text_atomic,
)
from photo_tagger.config import state_dir
from photo_tagger.errors import PhotoTaggerError
lazy from photo_tagger.metadata.write_plan import WriteTarget


# ExifTool's backup suffix. It appends this to the full name, so "IMG.xmp" backs up to
# "IMG.xmp_original" rather than "IMG_original.xmp".
BACKUP_SUFFIX = "_original"

# In the name of the copy that guards a write with no fresh backup (see safety_copy_path).
_SAFETY_MARK = ".photo-tagger-"

_JOURNAL_SUFFIX = ".jsonl"
# Added to a journal once every write in it was put back. The run is done with, so the next undo
# must step back to the run before it, yet the file stays for the record until it is pruned.
_UNDONE_SUFFIX = ".undone"
# Slack when comparing a recorded mtime with the one on disk. Float seconds do not survive a
# JSON round trip exactly, and this is far below any real edit interval.
_MTIME_TOLERANCE_SECONDS = 1e-6
# Journals are a few hundred bytes per photo, but they must not accumulate forever on a machine
# that tags every day. Both limits apply: the newest N, and nothing older than the cutoff.
_KEEP_RUNS = 50
_KEEP_DAYS = 90
# A run's own copies of the files that already had a *_original from before it, next to its
# journal (see RunBackups). Whole photos, so they are bounded harder than the journals: a run stops
# copying past the budget, and only the newest runs keep theirs.
_BACKUPS_SUFFIX = ".backups"
_RUN_BACKUP_BUDGET_BYTES = 2 * 1024**3
_KEEP_RUN_BACKUPS = 5
# A run makes its backup folder before the write that opens its journal, so a run in another
# process can find a folder with no journal yet. One that young is spared; a crashed run's goes
# with a later prune.
_ORPHAN_GRACE_SECONDS = 3600


class UndoError(PhotoTaggerError):
    """There is nothing to undo, or the journal cannot be read."""


@dataclass(slots=True, frozen=True)
class WriteRecord:
    """
    One file a run wrote, and what putting it back would take.

    ``target`` is the file that changed: the sidecar, or the photo itself when the run embeds.
    ``backup`` is ExifTool's ``*_original`` copy of its previous contents, absent when the target
    did not exist before (``created``) or when the run disabled backups. ``size`` and ``mtime``
    describe the target as we left it, so a later edit can be detected before anything is reverted.
    """

    image: str
    target: str
    created: bool
    backup: str | None = None
    size: int = 0
    mtime: float = 0.0

    @classmethod
    def from_json(cls, payload: dict[str, Any], *, run_backups: Path | None = None) -> Self | None:
        """
        Build a record from one journal line, or None when the line is unusable.

        Types are checked strictly, not coerced: ``bool("false")`` is True, and a wrong ``created``
        would make undo delete a file it should restore. A backup must be the target's
        ``*_original``, or its copy in *run_backups*, the folder of this journal's own copies: undo
        copies the backup over the target, so a line must not name any other file.
        """
        image, target = payload.get("image"), payload.get("target")
        if not isinstance(image, str) or not isinstance(target, str) or not Path(target).name:
            return None
        size, mtime = payload.get("size", 0), payload.get("mtime", 0.0)
        created = payload.get("created", False)
        if not _is_int(size) or size < 0 or not _is_finite_number(mtime):
            return None
        if not isinstance(created, bool):
            return None
        backup = payload.get("backup")
        allowed = {str(Path(target).with_name(Path(target).name + BACKUP_SUFFIX))}
        if run_backups is not None:
            allowed.add(str(run_backup_path(run_backups, Path(target))))
        if backup is not None and backup not in allowed:
            return None
        return cls(
            image=image,
            target=target,
            created=created,
            backup=backup,
            size=size,
            mtime=float(mtime),
        )


def _is_int(value: object) -> TypeIs[int]:
    """Report whether *value* is a JSON integer (a bool is not one)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> TypeIs[int | float]:
    """Report whether *value* is a JSON number that a float holds, and not NaN or infinite."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # An int too large for a float.
        return False


def run_backup_path(folder: Path, target: Path) -> Path:
    """
    Name the copy of *target* in a run's backup *folder*.

    A digest of the full path keeps two photos of one name, in two folders, apart. The name stays at
    the end, so a person looking in the folder can tell which photo a copy holds.
    """
    digest = hashlib.sha256(os.fsencode(target)).hexdigest()[:16]
    return folder / f"{digest}-{target.name}"


def safety_copy_path(target: Path) -> Path:
    """
    Name a new copy of *target* that guards one write, next to it.

    The name is visible on purpose: after a hard crash, it is what the user restores from.
    """
    return target.with_name(f"{target.name}{_SAFETY_MARK}{secrets.token_hex(4)}.tmp")


def _left_safety_copies(target: Path) -> list[str]:
    """Name the safety copies next to *target*: a write that damaged the file left them there."""
    pattern = f"{glob.escape(target.name + _SAFETY_MARK)}*.tmp"
    return sorted(copy.name for copy in target.parent.glob(pattern))


def backups_dir_for(journal: Path) -> Path:
    """Return the folder of the run copies that belong to *journal*, undone or not."""
    name = journal.name.removesuffix(_UNDONE_SUFFIX).removesuffix(_JOURNAL_SUFFIX)
    return journal.with_name(name + _BACKUPS_SUFFIX)


class RunBackups:
    """
    One run's own backups of the files that already had a ``*_original`` when it wrote them.

    ExifTool keeps the first backup it made, and so does photo-tagger: the ``*_original`` next to a
    photo holds it as it was before any run. A second run made no backup of its own, so its undo had
    nothing to restore. Such a run now copies the file into a folder next to its journal before its
    first write of it, and its undo restores from that copy. The folder of ``*_original`` files
    stays as it was. The copies stop at a budget per run, and only the newest runs keep them (see
    :func:`prune_journals`).
    """

    __slots__ = ("_folder", "_full", "_lock", "_originals", "_used")

    def __init__(self, folder: Path) -> None:
        """Keep the copies in *folder*, created on the first copy."""
        self._folder = folder
        self._lock = threading.Lock()
        self._used = 0
        self._full = False
        # Targets whose *_original this run made: a later write of them needs no copy of its own.
        self._originals: set[str] = set()

    @property
    def folder(self) -> Path:
        """Return the folder that holds the copies."""
        return self._folder

    def path_for(self, target: Path) -> Path:
        """Return where the copy of *target* goes."""
        return run_backup_path(self._folder, target)

    def note_original(self, target: Path) -> None:
        """Record that this run made the ``*_original`` of *target*."""
        with self._lock:
            self._originals.add(str(target))

    def needs_copy(self, target: Path) -> bool:
        """Say whether a write of *target*, whose ``*_original`` exists, must copy it first."""
        with self._lock:
            if str(target) in self._originals:
                return False
        # A copy that is there already was made by an earlier write of this run: it holds the file
        # as the run found it, and a second copy would hold the run's own first write.
        return not os.path.lexists(self.path_for(target))

    def copy(self, target: Path) -> Path | None:
        """
        Copy *target* into the run's folder and return the copy, or None when there is none.

        A copy that fails or does not fit the budget is logged and skipped: the ``*_original`` is
        still there, and undo of this run then says the file has no backup.
        """
        destination = self.path_for(target)
        try:
            size = target.stat().st_size
        except OSError as exc:
            logger.warning("run_backup_failed", target=str(target), error=str(exc))
            return None
        if not self._reserve(size):
            return None
        try:
            self._folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            copy_with_metadata(target.resolve(), destination)
        except OSError as exc:
            # copy_with_metadata has deleted what a copy cut off by a full disk left behind.
            logger.warning("run_backup_failed", target=str(target), error=str(exc))
            self._refund(size)
            return None
        return destination

    def discard(self, copy: Path) -> None:
        """Delete *copy*, which no write needed after all, and give its bytes back to the budget."""
        try:
            size = copy.stat().st_size
        except OSError:
            return
        if discard_copy(copy):
            self._refund(size)

    def _refund(self, size: int) -> None:
        """Give *size* bytes back to the budget."""
        with self._lock:
            self._used -= size

    def _reserve(self, size: int) -> bool:
        """Count *size* bytes against the budget, or say once that the run has used it up."""
        with self._lock:
            if self._used + size <= _RUN_BACKUP_BUDGET_BYTES:
                self._used += size
                return True
            if not self._full:
                self._full = True
                logger.warning(
                    "run_backup_budget_reached",
                    budget_bytes=_RUN_BACKUP_BUDGET_BYTES,
                    folder=str(self._folder),
                )
            return False


def runs_dir() -> Path:
    """Return the directory holding the per-run undo journals."""
    return state_dir() / "runs"


def _journal_name(started_at: datetime) -> str:
    """
    Name a journal after its start time and pid, so two runs cannot collide.

    The timestamp carries microseconds because one process can start two runs inside a second: the
    desktop GUI opens a journal per save, and two quick batches would otherwise share a name and be
    undone as one. Fixed width either way, so sorting by name still sorts by time.
    """
    return f"{started_at.strftime('%Y%m%d%H%M%S%f')}-{os.getpid()}{_JOURNAL_SUFFIX}"


def list_journals(directory: Path | None = None) -> list[Path]:
    """
    Return the undo journals, newest first.

    The name starts with a fixed-width timestamp (callers pass UTC), so sorting by name sorts by
    time without a stat of every file.
    """
    folder = runs_dir() if directory is None else directory
    try:
        return sorted(folder.glob(f"*{_JOURNAL_SUFFIX}"), key=lambda p: p.name, reverse=True)
    except OSError as exc:
        logger.warning("undo_journal_list_failed", folder=str(folder), error=str(exc))
        return []


def latest_journal(directory: Path | None = None) -> Path | None:
    """Return the most recent undo journal, or None when there is none."""
    journals = list_journals(directory)
    return journals[0] if journals else None


def prune_journals(directory: Path | None = None) -> int:
    """
    Delete journals past the retention limits; return how many went.

    Best-effort: a failure here must never disturb a run, so every error is logged and swallowed.
    """
    folder = runs_dir() if directory is None else directory
    try:
        undone = list(folder.glob(f"*{_JOURNAL_SUFFIX}{_UNDONE_SUFFIX}"))
    except OSError:  # pragma: no cover - list_journals below logs the same failure
        undone = []
    # Undone runs count toward the limits like any other, so they are pruned with them.
    journals = sorted([*list_journals(directory), *undone], key=lambda p: p.name, reverse=True)
    cutoff = datetime.now(tz=UTC).timestamp() - _KEEP_DAYS * 86400
    removed = 0
    kept: list[Path] = []
    for index, path in enumerate(journals):
        try:
            too_old = path.stat().st_mtime < cutoff
        except OSError:
            continue
        if index < _KEEP_RUNS and not too_old:
            kept.append(path)
            continue
        try:
            path.unlink()
        except OSError as exc:  # pragma: no cover - unlikely, and never worth failing a run over
            logger.warning("undo_journal_prune_failed", file=str(path), error=str(exc))
            continue
        removed += 1
    if removed:
        logger.debug("undo_journals_pruned", removed=removed)
    _prune_run_backups(folder, kept)
    return removed


def _prune_run_backups(folder: Path, journals: list[Path]) -> None:
    """
    Delete the run copies of every journal but the newest few, and of journals that are gone.

    The journal of an older run stays, so its undo still deletes the sidecars it created; for a file
    it found backed up already, it then says there is no backup. Only runs not undone count toward
    the few: an undo already used its copies.
    """
    active = [path for path in journals if not path.name.endswith(_UNDONE_SUFFIX)]
    keep = {backups_dir_for(path) for path in active[:_KEEP_RUN_BACKUPS]}
    owned = {backups_dir_for(path) for path in journals}
    try:
        folders = [path for path in folder.glob(f"*{_BACKUPS_SUFFIX}") if path.is_dir()]
    except OSError:  # pragma: no cover - list_journals already logged the same failure
        return
    for path in folders:
        if path in keep or (path not in owned and _is_recent(path)):
            continue
        _remove_run_backups(path)


def _is_recent(path: Path) -> bool:
    """Report whether *path* changed inside the grace period; one that cannot be read is not."""
    try:
        age = datetime.now(tz=UTC).timestamp() - path.stat().st_mtime
    except OSError:
        return False
    return age < _ORPHAN_GRACE_SECONDS


def _remove_run_backups(folder: Path) -> None:
    """Delete a run's copies and their folder, which holds nothing else; the next prune retries."""
    try:
        for copy in folder.iterdir():
            discard_copy(copy)
        folder.rmdir()
    except OSError as exc:
        logger.warning("run_backups_prune_failed", folder=str(folder), error=str(exc))
        return
    logger.debug("run_backups_pruned", folder=str(folder))


class UndoJournal:
    """
    Append-only record of what one run wrote.

    The file is created on the first record, so a dry run (or a run where every photo failed) leaves
    nothing behind. Writes are serialized: worker threads record concurrently, and a half-written
    line would cost the entry it belongs to.

    Every failure here is logged and swallowed. Losing the ability to undo is bad; failing a run
    that is otherwise writing metadata correctly is worse.
    """

    __slots__ = ("_broken", "_entries", "_last", "_lock", "_own_backups", "_path", "run_backups")

    def __init__(self, path: Path) -> None:
        """Prepare (but do not create) the journal at *path*."""
        self._path = path
        # The copies this run makes of files that already had a *_original (see RunBackups).
        self.run_backups = RunBackups(backups_dir_for(path))
        self._lock = threading.Lock()
        self._entries = 0
        self._broken = False
        # Targets this journal recorded a backup for. ExifTool keeps the first backup of a file, so
        # a later write of the same file in this run still owns it (see record).
        self._own_backups: set[str] = set()
        # The last record of each target, by its path (see changed_since).
        self._last: dict[str, WriteRecord] = {}

    @property
    def path(self) -> Path:
        """Return the journal's path, whether or not it exists yet."""
        return self._path

    @property
    def entries(self) -> int:
        """Return how many writes have been recorded."""
        with self._lock:
            return self._entries

    def record(
        self,
        image_path: Path,
        target: Path,
        *,
        created: bool,
        backed_up: bool = True,
    ) -> None:
        """
        Record that *target* was written for *image_path*.

        *created* says the target did not exist before the write, which is what tells undo to delete
        the file rather than look for a backup.

        *backed_up* says this write left a backup of its own: backups were on, and no ``*_original``
        was there before it (see :meth:`WriteTarget.made_backup`). ExifTool keeps an existing backup
        and writes the file anyway, so a backup that predates the write belongs to an earlier run or
        to the user's own ExifTool use. Adopting it would point undo at content this run never
        wrote, and restoring it would destroy every edit made in between.
        """
        with self._lock:
            if self._broken:
                return
            if backed_up:
                self._own_backups.add(str(target))
            elif str(target) in self._own_backups:
                # A second write of a file this run already backed up: the backup is still ours.
                backed_up = True
            try:
                info = target.stat()
            except OSError as exc:
                logger.warning("undo_record_stat_failed", file=str(target), error=str(exc))
                return
            record = WriteRecord(
                image=str(image_path),
                target=str(target),
                created=created,
                backup=self._backup_of(target, created=created, backed_up=backed_up),
                size=info.st_size,
                mtime=info.st_mtime,
            )
            self._last[record.target] = record
            self._append_locked(record)

    def changed_since(self, targets: Iterable[Path]) -> bool:
        """
        Report whether one of *targets* is no longer as this journal last wrote it.

        Undo puts a file back as it was before the *first* write of a journal, and it checks for
        later edits only after the last one. A journal that stays open between saves must not take
        another write of such a file: the edit made in between would go without a word.
        """
        with self._lock:
            return any(
                _target_state(last, target) is not None
                for target in targets
                if (last := self._last.get(str(target))) is not None
            )

    def _backup_of(self, target: Path, *, created: bool, backed_up: bool) -> str | None:
        """Name the backup undo restores *target* from: its ``*_original``, or the run's copy."""
        if created:
            return None
        original = target.with_name(target.name + BACKUP_SUFFIX)
        if backed_up:
            return str(original) if original.exists() else None
        copy = self.run_backups.path_for(target)
        return str(copy) if copy.is_file() else None

    def record_writes(
        self,
        image_path: Path,
        targets: Iterable[WriteTarget],
        *,
        backup: bool,
    ) -> None:
        """Record every file one save wrote for *image_path*, with backups set to *backup*."""
        for target in targets:
            self.record(
                image_path,
                target.path,
                created=not target.existed,
                backed_up=target.made_backup(backup=backup),
            )

    def _append_locked(self, record: WriteRecord) -> None:
        """Serialize one record to the journal while holding ``self._lock``."""
        line = _journal_line(record)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Owner only: a journal names every photo a run wrote, with its folders.
            with open(self._path, "a", opener=_owner_only) as handle:
                handle.write(line)
            self._entries += 1
        except OSError as exc:
            logger.warning("undo_journal_write_failed", file=str(self._path), error=str(exc))
            # One failure means the next will fail the same way (unwritable dir, full disk).
            # Stop trying rather than log once per photo for the rest of the run.
            self._broken = True


def _owner_only(path: str, flags: int) -> int:
    """Open *path* as :func:`open` asks, creating it readable by its owner alone."""
    return os.open(path, flags, 0o600)


def open_journal(started_at: datetime, *, enabled: bool = True) -> UndoJournal | None:
    """Return a journal for a run started at *started_at*, or None when recording is off."""
    if not enabled:
        return None
    prune_journals()
    journal = UndoJournal(runs_dir() / _journal_name(started_at))
    logger.debug("undo_journal_ready", file=str(journal.path))
    return journal


def _journal_line(record: WriteRecord) -> str:
    """
    Serialize one record as a line of plain ASCII.

    JSON escapes what a file name may hold and a text file may not: a Unicode line separator would
    split the line on reading, and a name that is not UTF-8 could not be written at all.
    """
    return json.dumps(asdict(record)) + "\n"


def read_journal(path: Path) -> list[WriteRecord]:
    """
    Read a journal into records, skipping lines that are not usable.

    A run killed mid-write can leave a truncated final line; dropping it costs one entry, while
    refusing the whole file would cost the entire undo.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"Could not read undo journal {path}: {exc}"
        raise UndoError(msg) from exc

    records: list[WriteRecord] = []
    skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        record = (
            WriteRecord.from_json(payload, run_backups=backups_dir_for(path))
            if isinstance(payload, dict)
            else None
        )
        if record is None:
            skipped += 1
            continue
        records.append(record)
    if skipped:
        logger.warning("undo_journal_lines_skipped", file=str(path), skipped=skipped)
    return records


def count_targets(records: Iterable[WriteRecord]) -> int:
    """
    Count the files *records* wrote, each file once.

    A RAW and a JPEG that share a sidecar write it twice, and undo puts it back once (see
    :func:`undo_run`). Counting journal lines would promise two files and then report one.
    """
    return len(set(_first_spellings(records).values()))


# What became of one entry. Reported per file and tallied in the summary.
RESTORED = "restored"
DELETED = "deleted"
MISSING = "missing"
CHANGED = "changed"
NO_BACKUP = "no-backup"
FAILED = "failed"


@dataclass(slots=True, frozen=True)
class UndoResult:
    """One entry's outcome, ready to print and to count."""

    target: Path
    action: str
    detail: str = ""
    # The other spellings the journal lists the file under, for settle_journal: with the file gone,
    # the disk can no longer tell that they name it.
    also: tuple[str, ...] = ()


def _target_state(record: WriteRecord, target: Path) -> str | None:
    """Return the blocking state of *target* (missing, changed, or symlink), or None if safe."""
    try:
        info = target.lstat()
    except OSError:
        return MISSING
    # From the same lstat: a second call could see a file swapped for a symlink in between.
    if stat.S_ISLNK(info.st_mode):
        return FAILED
    # Compare both: a rewrite of the same length still moves the mtime, and a filesystem with a
    # coarse mtime can leave it equal while the size changes.
    if info.st_size != record.size or abs(info.st_mtime - record.mtime) > _MTIME_TOLERANCE_SECONDS:
        return CHANGED
    return None


def _existing_backup(record: WriteRecord) -> Path | None:
    """Return the recorded backup path, or None when it was never made or has since gone."""
    if not record.backup:
        return None
    target = Path(record.target)
    backup = Path(record.backup)
    # read_journal let through only these two names (see WriteRecord.from_json).
    original = target.with_name(target.name + BACKUP_SUFFIX)
    run_copy = backup.parent.name.endswith(_BACKUPS_SUFFIX) and backup == run_backup_path(
        backup.parent,
        target,
    )
    if (backup != original and not run_copy) or backup.is_symlink() or not backup.exists():
        return None
    return backup


def _blocked(
    record: WriteRecord,
    target: Path,
    backup: Path | None,
    *,
    force: bool,
) -> UndoResult | None:
    """Return the outcome that stops this entry from being reverted, or None to go ahead."""
    state = _target_state(record, target)
    if state == MISSING:
        return UndoResult(target, MISSING, "no longer there")
    if state == FAILED:
        return UndoResult(target, FAILED, "refusing to undo a symlink")
    if state == CHANGED and not force:
        return UndoResult(target, CHANGED, "changed since the run; pass --force to revert anyway")
    if backup is None and not record.created:
        detail = "its backup is gone" if record.backup else "written without an ExifTool backup"
        if copies := _left_safety_copies(target):
            detail = f"{detail}; a failed write left this copy next to it: {', '.join(copies)}"
        return UndoResult(target, NO_BACKUP, detail)
    return None


@dataclass(slots=True, frozen=True)
class _UndoStep:
    """One collapsed target to revert."""

    record: WriteRecord
    # A later write of a file the run created: its backup is the run's own, and must go too.
    backed_up: WriteRecord | None = None
    # See UndoResult.also.
    also: tuple[str, ...] = ()


def _first_spellings(records: Iterable[WriteRecord]) -> dict[str, str]:
    """
    Map each target to the spelling its file was first written under.

    On macOS and Windows, IMG.CR3 and img.jpg share a sidecar that the journal lists as IMG.xmp and
    as img.xmp. Taken for two files, the second looked changed once the first was put back.
    """
    first: dict[str, str] = {}
    names: dict[str, str] = {}
    for target in dict.fromkeys(record.target for record in records):
        known = first.setdefault(target.casefold(), target)
        names[target] = known if known == target or _is_one_file(known, target) else target
    return names


def _is_one_file(path: str, other: str) -> bool:
    """Say whether the disk takes two paths for one file; a missing one is no file."""
    try:
        return Path(path).samefile(other)
    except OSError:
        return False


def _collapse_records(records: list[WriteRecord]) -> list[_UndoStep]:
    """
    Collapse repeated writes to the same target into one net undo step, newest-last-write first.

    A RAW+JPEG pair sharing one ``.xmp`` sidecar (or a retried save) writes the same target twice in
    one journal. Taking ``created`` and ``backup`` from the earliest record and ``size``/``mtime``
    from the latest restores the pre-run state in a single step instead of failing on the second
    record after the backup was already consumed. When the first write created the file and a later
    write in the same run backed it up, ``backed_up`` marks that run-owned ``*_original`` for
    removal too so no orphan backup is left behind (while a stale backup recorded on a single
    created entry stays untouched). Otherwise a later backup is no help: it holds the run's own
    first write, which had none (a full disk, say).
    """
    names = _first_spellings(records)
    earliest: dict[str, WriteRecord] = {}
    latest: dict[str, WriteRecord] = {}
    later_backup: dict[str, WriteRecord] = {}
    order: list[str] = []
    for record in records:
        target = names[record.target]
        if target not in earliest:
            earliest[target] = record
        elif record.backup and target not in later_backup:
            later_backup[target] = record
        latest[target] = record
        order.append(target)
    collapsed: list[_UndoStep] = []
    seen: set[str] = set()
    for target in reversed(order):
        if target in seen:
            continue
        seen.add(target)
        first = earliest[target]
        last = latest[target]
        collapsed.append(
            _UndoStep(
                record=WriteRecord(
                    image=last.image,
                    target=target,
                    created=first.created,
                    backup=first.backup,
                    size=last.size,
                    mtime=last.mtime,
                ),
                backed_up=(
                    later_backup.get(target) if first.created and not first.backup else None
                ),
                also=tuple(name for name, known in names.items() if known == target != name),
            ),
        )
    return collapsed


def _apply_undo(
    target: Path,
    backup: Path | None,
    *,
    delete_target: bool = False,
    run_backup: Path | None = None,
) -> UndoResult:
    """Delete a file the run created (and its *run_backup*), or restore *backup* over it."""
    try:
        if delete_target or backup is None:
            target.unlink()
            if run_backup is not None:
                run_backup.unlink(missing_ok=True)
            return UndoResult(target, DELETED)
        # In place, then drop the backup: the target keeps its inode, symlink, hard links, and
        # Finder tags. A failure leaves the backup there, so undo can be run again.
        copy_back_in_place(backup, target)
        # The restore just read the backup, which is when a scanner on Windows opens it too.
        unlink_when_free(backup)
    except OSError as exc:
        return UndoResult(target, FAILED, str(exc))
    return UndoResult(target, RESTORED)


def _undo_one(
    record: WriteRecord,
    *,
    force: bool,
    dry_run: bool,
    backed_up: WriteRecord | None = None,
) -> UndoResult:
    """
    Put one recorded write back, or explain why it was left alone.

    A file the run *created* is deleted rather than restored, even if some ``*_original`` sits next
    to it: "no sidecar" is what was there before. Only the backup of
    *backed_up* (a later write in the same run, of the file this run created) is deleted too; any
    stale pre-existing backup is left untouched.
    """
    target = Path(record.target)
    restore_backup = None if record.created else _existing_backup(record)
    if (blocked := _blocked(record, target, restore_backup, force=force)) is not None:
        return blocked
    if dry_run:
        return UndoResult(target, DELETED if record.created else RESTORED, "dry run")
    return _apply_undo(
        target,
        restore_backup,
        delete_target=record.created,
        run_backup=_existing_backup(backed_up) if backed_up is not None else None,
    )


def undo_run(
    records: list[WriteRecord],
    *,
    force: bool = False,
    dry_run: bool = False,
    results: list[UndoResult] | None = None,
) -> list[UndoResult]:
    """
    Undo every recorded write, newest first, collapsing duplicate writes per target.

    Each result goes into *results* (a new list by default) as soon as its file is done, so a caller
    stopped halfway (Ctrl-C) can still settle the journal with what was put back. Without that, the
    next undo found those files changed and refused them.
    """
    steps = _collapse_records(records)
    results = [] if results is None else results
    for step in steps:
        result = _undo_one(
            step.record,
            force=force,
            dry_run=dry_run,
            backed_up=step.backed_up,
        )
        results.append(replace(result, also=step.also) if step.also else result)
    counts: dict[str, int] = {}
    for result in results:
        counts[result.action] = counts.get(result.action, 0) + 1
    logger.info("undo_finished", entries=len(steps), dry_run=dry_run, counts=counts)
    return results


def settle_journal(
    path: Path,
    records: list[WriteRecord],
    results: list[UndoResult],
) -> Path | None:
    """
    Drop what an undo put back from its journal; retire the journal once nothing is left.

    A partial undo (one file edited since, say) used to keep every entry. The entries already put
    back then failed the next ``undo --force`` as missing, so the run could never be finished, and
    the runs before it were out of reach. Return the journal's path afterwards, or None when it
    could not be read again, rewritten, or renamed: that is logged and swallowed, since the files
    are already back.

    *records* is the journal as the undo read it. A run that still writes (``watch``) may have added
    entries since, and those stay (see :func:`_still_to_undo`). When they cannot be read, the
    journal stays as it is: a rewrite could lose them, or bring back a journal that is gone.
    """
    done = [result for result in results if result.action in {RESTORED, DELETED}]
    put_back = {str(result.target) for result in done}.union(*(result.also for result in done))
    if not put_back:
        return path
    try:
        added = read_journal(path)[len(records) :]
    except UndoError as exc:
        logger.warning("undo_journal_reread_failed", file=str(path), error=str(exc))
        return None
    remaining = [record for record in records if record.target not in put_back]
    remaining += _still_to_undo(added, put_back)
    if not remaining:
        return _retire_journal(path)
    text = "".join(_journal_line(record) for record in remaining)
    try:
        write_text_atomic(path, text)
    except OSError as exc:
        logger.warning("undo_journal_rewrite_failed", file=str(path), error=str(exc))
        return None
    return path


def _still_to_undo(added: list[WriteRecord], put_back: Container[str]) -> list[WriteRecord]:
    """
    Drop from *added* the writes that the undo already took back; *put_back* names its targets.

    With ``--force``, undo also takes back a write that came after it read the journal. No later
    undo can finish the entry of that write, so it would keep the runs before this one out of reach.
    A write after the undo shows: it created the file, or the file and its backup are both there.
    Undo uses up the backup of a file that it restores, and leaves no file where it deletes one. The
    entries after such a write stay with it.
    """
    kept: list[WriteRecord] = []
    written_again: set[str] = set()
    for record in added:
        if (
            record.target not in put_back
            or record.created
            or (Path(record.target).exists() and _existing_backup(record) is not None)
        ):
            written_again.add(record.target)
        if record.target in written_again:
            kept.append(record)
    return kept


def _retire_journal(path: Path) -> Path | None:
    """
    Rename a fully undone journal, so the next undo picks the run before it.

    A journal picked with ``--run`` can already carry the suffix; it keeps its name.
    """
    if path.name.endswith(_UNDONE_SUFFIX):
        return path
    retired = path.with_name(path.name + _UNDONE_SUFFIX)
    try:
        # replace, not rename: on Windows rename refuses to overwrite a leftover of the same name.
        path.replace(retired)
    except OSError as exc:
        logger.warning("undo_journal_retire_failed", file=str(path), error=str(exc))
        return None
    # Every copy went back over its file; an empty folder is all that is left.
    with contextlib.suppress(OSError):
        backups_dir_for(path).rmdir()
    return retired
