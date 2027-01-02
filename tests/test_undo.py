"""Tests for the undo journal and the restore logic behind ``photo-tagger undo``."""

import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from loguru import logger

from photo_tagger.metadata import undo as undo_module
from photo_tagger.metadata.photo_write import PhotoChanges, WritePolicy, write_photo
from photo_tagger.metadata.tags import WriteResult
from photo_tagger.metadata.undo import (
    BACKUP_SUFFIX,
    CHANGED,
    DELETED,
    FAILED,
    MISSING,
    NO_BACKUP,
    RESTORED,
    RunBackups,
    UndoError,
    UndoJournal,
    UndoResult,
    WriteRecord,
    backups_dir_for,
    count_targets,
    latest_journal,
    list_journals,
    open_journal,
    prune_journals,
    read_journal,
    run_backup_path,
    runs_dir,
    settle_journal,
    undo_run,
)
from photo_tagger.metadata.write_plan import WriteTarget


_STARTED_AT = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)


def _record_for(target: Path, *, created: bool, backup: Path | None = None) -> WriteRecord:
    """Build a record describing *target* exactly as it is on disk right now."""
    stat = target.stat()
    return WriteRecord(
        image=str(target.with_suffix(".cr3")),
        target=str(target),
        created=created,
        backup=str(backup) if backup is not None else None,
        size=stat.st_size,
        mtime=stat.st_mtime,
    )


def test_runs_dir_follows_the_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Journals live under the same state directory as the rest of the app's state."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert runs_dir() == tmp_path / "photo-tagger" / "runs"


def test_journal_is_created_on_the_first_record(tmp_path: Path) -> None:
    """A run that writes nothing leaves no journal behind."""
    journal = UndoJournal(tmp_path / "runs" / "run.jsonl")
    assert not journal.path.exists()
    assert journal.entries == 0

    target = tmp_path / "a.xmp"
    target.write_text("xmp")
    journal.record(tmp_path / "a.cr3", target, created=True)

    assert journal.entries == 1
    payload = json.loads(journal.path.read_text(encoding="utf-8").splitlines()[0])
    assert payload["target"] == str(target)
    assert payload["created"] is True
    assert payload["backup"] is None
    assert payload["size"] == len("xmp")


@pytest.mark.parametrize(
    "name",
    ["a\u2028b.cr3", "a\x85b.cr3", f"a{chr(0xDCFF)}b.cr3"],
    ids=["line-separator", "next-line", "undecodable"],
)
def test_journal_keeps_a_photo_with_an_unusual_name(tmp_path: Path, name: str) -> None:
    """Reading splits on more than a newline, and a name that is not UTF-8 cannot be encoded."""
    target = tmp_path / "a.xmp"
    target.write_text("xmp")
    journal = UndoJournal(tmp_path / "run.jsonl")

    journal.record(tmp_path / name, target, created=True)

    assert [Path(record.image) for record in read_journal(journal.path)] == [tmp_path / name]


def test_journal_records_an_exiftool_backup_when_one_exists(tmp_path: Path) -> None:
    """An overwritten file is recorded with the backup that can restore it."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")

    journal = UndoJournal(tmp_path / "run.jsonl")
    journal.record(tmp_path / "a.cr3", target, created=False)

    assert json.loads(journal.path.read_text(encoding="utf-8"))["backup"] == str(backup)


def test_journal_ignores_a_stale_backup_when_the_write_made_none(tmp_path: Path) -> None:
    """
    A write with backups off must never adopt an ``*_original`` it did not create.

    ExifTool gets ``-overwrite_original`` and writes no backup, so a file under that name is left
    over from an earlier run or from the user's own ExifTool use. Recording it would point undo at
    content this run never wrote, and restoring it would destroy every edit made since.
    """
    target = tmp_path / "a.xmp"
    target.write_text("written now")
    stale = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    stale.write_text("from some run months ago")

    journal = UndoJournal(tmp_path / "run.jsonl")
    journal.record(tmp_path / "a.cr3", target, created=False, backed_up=False)

    assert json.loads(journal.path.read_text(encoding="utf-8"))["backup"] is None


def test_journal_skips_a_target_it_cannot_stat(tmp_path: Path) -> None:
    """A vanished target records nothing rather than a half-truth."""
    journal = UndoJournal(tmp_path / "run.jsonl")
    journal.record(tmp_path / "a.cr3", tmp_path / "gone.xmp", created=True)
    assert journal.entries == 0
    assert not journal.path.exists()


def test_journal_stops_after_a_write_failure(tmp_path: Path) -> None:
    """An unwritable journal is disabled instead of logging once per photo."""
    target = tmp_path / "a.xmp"
    target.write_text("x")
    journal = UndoJournal(tmp_path / "run.jsonl")

    with patch("photo_tagger.metadata.undo._owner_only", side_effect=OSError("read-only")):
        journal.record(tmp_path / "a.cr3", target, created=True)
    assert journal.entries == 0

    # No further attempt is made, so a now-writable path still records nothing.
    journal.record(tmp_path / "a.cr3", target, created=True)
    assert journal.entries == 0


def test_open_journal_is_off_when_disabled() -> None:
    """--no-undo-log means no journal object at all."""
    assert open_journal(_STARTED_AT, enabled=False) is None


def test_open_journal_names_the_file_after_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The name starts with the UTC start time so journals sort chronologically by name."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    journal = open_journal(_STARTED_AT)
    assert journal is not None
    # Microseconds included: one process can open two journals inside a second (the GUI opens one
    # per save), and a shared name would merge two runs into one undo.
    assert journal.path.name.startswith("20260501090000000000-")
    assert journal.path.suffix == ".jsonl"


def test_two_journals_opened_in_the_same_second_do_not_collide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing one batch must not put back the batch saved a moment before it."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    first = open_journal(_STARTED_AT)
    second = open_journal(_STARTED_AT.replace(microsecond=500))
    assert first is not None
    assert second is not None
    assert first.path != second.path


def test_list_and_latest_journal_are_newest_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listing sorts by name, which is the start timestamp."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = runs_dir()
    folder.mkdir(parents=True)
    older = folder / "20260101090000-1.jsonl"
    newer = folder / "20260501090000-2.jsonl"
    for path in (older, newer):
        path.write_text("", encoding="utf-8")

    assert list_journals() == [newer, older]
    assert latest_journal() == newer


def test_list_journals_is_empty_without_a_runs_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine that never tagged anything has nothing to list and does not fail."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert list_journals() == []
    assert latest_journal() is None


def test_prune_journals_keeps_the_newest_and_drops_the_ancient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both retention limits apply: a count of recent runs, and an age cutoff."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr("photo_tagger.metadata.undo._KEEP_RUNS", 2)
    folder = runs_dir()
    folder.mkdir(parents=True)
    recent = [folder / f"2026050{i}090000-1.jsonl" for i in (1, 2, 3)]
    for path in recent:
        path.write_text("", encoding="utf-8")
    ancient = folder / "20200101090000-1.jsonl"
    ancient.write_text("", encoding="utf-8")
    old_stamp = (datetime.now(tz=UTC) - timedelta(days=365)).timestamp()
    import os  # noqa: PLC0415 - only this test needs to backdate a file

    os.utime(ancient, (old_stamp, old_stamp))

    # The third-newest (past --keep) plus the ancient one (past the age cutoff).
    expected_removed = 2
    assert prune_journals() == expected_removed
    assert sorted(p.name for p in list_journals()) == [
        "20260502090000-1.jsonl",
        "20260503090000-1.jsonl",
    ]


def test_read_journal_skips_unusable_lines(tmp_path: Path) -> None:
    """A truncated final line costs one entry, not the whole undo."""
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"image": "a.cr3", "target": "a.xmp", "created": true}\n'
        "\n"
        "not json at all\n"
        '{"no": "target"}\n'
        '["not", "an", "object"]\n',
        encoding="utf-8",
    )

    records = read_journal(path)

    assert [record.target for record in records] == ["a.xmp"]
    assert records[0].created is True


def test_read_journal_reports_an_unreadable_file(tmp_path: Path) -> None:
    """A missing journal is a clean domain error."""
    with pytest.raises(UndoError, match="Could not read"):
        read_journal(tmp_path / "nope.jsonl")


def test_journal_knows_a_file_that_changed_since_it_wrote_it(tmp_path: Path) -> None:
    """A save that goes on in this journal would hide the change from undo's own check."""
    journal = UndoJournal(tmp_path / "run.jsonl")
    sidecar, other = tmp_path / "a.xmp", tmp_path / "b.xmp"
    for path in (sidecar, other):
        path.write_text("saved", encoding="utf-8")
    journal.record(tmp_path / "a.cr3", sidecar, created=True)
    assert not journal.changed_since([sidecar, other]), "it never wrote b.xmp"

    sidecar.write_text("a caption typed in Lightroom", encoding="utf-8")
    assert not journal.changed_since([other])
    assert journal.changed_since([other, sidecar])

    journal.record(tmp_path / "a.cr3", sidecar, created=False)
    assert not journal.changed_since([sidecar]), "its last write counts"
    sidecar.unlink()
    assert journal.changed_since([sidecar])


def test_undo_restores_an_overwritten_file(tmp_path: Path) -> None:
    """The ExifTool backup goes back over the file the run wrote."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")
    record = _record_for(target, created=False, backup=backup)

    results = undo_run([record])

    assert [result.action for result in results] == [RESTORED]
    assert target.read_text(encoding="utf-8") == "old"
    assert not backup.exists()


def test_undo_deletes_a_sidecar_the_run_created(tmp_path: Path) -> None:
    """A file that did not exist before the run is removed, not restored."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    record = _record_for(target, created=True)

    results = undo_run([record])

    assert [result.action for result in results] == [DELETED]
    assert not target.exists()


def test_undo_ignores_a_stale_backup_next_to_a_created_file(tmp_path: Path) -> None:
    """A leftover *_original from an older run must not resurrect an older sidecar."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    stale = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    stale.write_text("from a previous run")
    record = _record_for(target, created=True, backup=stale)

    assert [result.action for result in undo_run([record])] == [DELETED]
    assert not target.exists()
    assert stale.exists()


def test_undo_leaves_a_changed_file_alone(tmp_path: Path) -> None:
    """An edit after the run means the file is no longer ours to revert."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")
    record = _record_for(target, created=False, backup=backup)
    target.write_text("edited in Lightroom since")

    results = undo_run([record])

    assert [result.action for result in results] == [CHANGED]
    assert target.read_text(encoding="utf-8") == "edited in Lightroom since"


def test_undo_force_reverts_a_changed_file(tmp_path: Path) -> None:
    """--force is the escape hatch for a file that changed after the run."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")
    record = _record_for(target, created=False, backup=backup)
    target.write_text("edited since")

    assert [result.action for result in undo_run([record], force=True)] == [RESTORED]
    assert target.read_text(encoding="utf-8") == "old"


def test_undo_reports_a_target_that_is_gone(tmp_path: Path) -> None:
    """Nothing to put back is not an error, but it is not a success either."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    record = _record_for(target, created=True)
    target.unlink()

    assert [result.action for result in undo_run([record])] == [MISSING]
    assert [result.action for result in undo_run([record], force=True)] == [MISSING]


def test_undo_reports_a_write_made_without_a_backup(tmp_path: Path) -> None:
    """--no-backup-xmp leaves nothing to restore, and undo says so instead of guessing."""
    target = tmp_path / "photo.jpg"
    target.write_text("tagged")
    record = _record_for(target, created=False)

    results = undo_run([record])

    assert [result.action for result in results] == [NO_BACKUP]
    assert target.read_text(encoding="utf-8") == "tagged"


def test_undo_reports_a_vanished_backup(tmp_path: Path) -> None:
    """A backup deleted since the run cannot restore anything."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")
    record = _record_for(target, created=False, backup=backup)
    backup.unlink()

    assert [result.action for result in undo_run([record])] == [NO_BACKUP]


def test_undo_reports_a_failed_restore(tmp_path: Path) -> None:
    """An OS error while reverting is reported per file, not raised."""
    target = tmp_path / "a.xmp"
    target.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")
    record = _record_for(target, created=False, backup=backup)

    with patch(
        "photo_tagger.metadata.undo.copy_back_in_place",
        side_effect=OSError("permission denied"),
    ):
        results = undo_run([record])

    assert results[0].action == FAILED
    assert "permission denied" in results[0].detail
    assert backup.exists()  # kept, so undo can be run again


def test_undo_dry_run_changes_nothing(tmp_path: Path) -> None:
    """A dry run reports the same verdicts without touching the files."""
    restored = tmp_path / "a.xmp"
    restored.write_text("new")
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    backup.write_text("old")
    created = tmp_path / "b.xmp"
    created.write_text("new")
    records = [
        _record_for(restored, created=False, backup=backup),
        _record_for(created, created=True),
    ]

    results = undo_run(records, dry_run=True)

    assert sorted(result.action for result in results) == [DELETED, RESTORED]
    assert restored.read_text(encoding="utf-8") == "new"
    assert created.exists()


def test_undo_walks_the_journal_backwards(tmp_path: Path) -> None:
    """The last write is undone first, so a file written twice ends up at its oldest state."""
    target = tmp_path / "a.xmp"
    target.write_text("second")
    order: list[str] = []
    records = [
        _record_for(target, created=True),
        WriteRecord(image="b.cr3", target=str(tmp_path / "b.xmp"), created=True),
    ]

    def spy(record: WriteRecord, **_kwargs: object) -> UndoResult:
        order.append(record.target)
        return UndoResult(Path(record.target), DELETED)

    with patch("photo_tagger.metadata.undo._undo_one", side_effect=spy):
        undo_run(records)

    assert order == [str(tmp_path / "b.xmp"), str(target)]


def test_list_journals_survives_an_unreadable_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A state directory we cannot read means "no journals", not a crash."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with patch("pathlib.Path.glob", side_effect=OSError("permission denied")):
        assert list_journals() == []


def test_prune_journals_skips_an_entry_it_cannot_stat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A journal that vanishes mid-prune is left to whoever removed it."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = runs_dir()
    folder.mkdir(parents=True)
    (folder / "20260501090000-1.jsonl").write_text("", encoding="utf-8")

    with patch("pathlib.Path.stat", side_effect=OSError("gone")):
        assert prune_journals() == 0


def test_journal_keeps_its_backup_for_a_second_write_of_the_same_file(tmp_path: Path) -> None:
    """
    A file saved twice in one run keeps the backup of its first write.

    ExifTool keeps that backup and writes the file anyway, so the second write finds it there. It is
    still this run's backup, and dropping it would leave undo nothing to restore.
    """
    target = tmp_path / "a.jpg"
    target.write_text("first save")
    (tmp_path / ("a.jpg" + BACKUP_SUFFIX)).write_text("before the run")
    journal = UndoJournal(tmp_path / "run.jsonl")
    journal.record(target, target, created=False, backed_up=True)
    target.write_text("second save")

    journal.record(target, target, created=False, backed_up=False)

    records = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["backup"] is not None


def test_record_writes_journals_each_target_of_one_save(tmp_path: Path) -> None:
    """
    One save that wrote a photo and its new sidecar journals both files.

    The photo existed and had no backup before, so this write made one; the sidecar is new, so undo
    deletes it instead of looking for a backup.
    """
    photo = tmp_path / "a.jpg"
    photo.write_text("written")
    (tmp_path / ("a.jpg" + BACKUP_SUFFIX)).write_text("before")
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("xmp")
    journal = UndoJournal(tmp_path / "run.jsonl")

    journal.record_writes(
        photo,
        [
            WriteTarget(photo, use_sidecar=False, existed=True),
            WriteTarget(sidecar, use_sidecar=True, existed=False),
        ],
        backup=True,
    )

    records = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert [(r["target"], r["created"]) for r in records] == [
        (str(photo), False),
        (str(sidecar), True),
    ]
    assert records[0]["backup"] == str(tmp_path / ("a.jpg" + BACKUP_SUFFIX))
    assert records[1]["backup"] is None


def test_record_writes_adopts_no_backup_that_predates_the_save(tmp_path: Path) -> None:
    """A backup that was already there belongs to an earlier write, so it is not recorded."""
    photo = tmp_path / "a.jpg"
    photo.write_text("written")
    (tmp_path / ("a.jpg" + BACKUP_SUFFIX)).write_text("from an earlier run")
    journal = UndoJournal(tmp_path / "run.jsonl")

    journal.record_writes(
        photo,
        [WriteTarget(photo, use_sidecar=False, existed=True, had_backup=True)],
        backup=True,
    )

    assert json.loads(journal.path.read_text(encoding="utf-8"))["backup"] is None


def test_read_journal_skips_non_finite_mtime_bad_size_and_untrusted_backup(tmp_path: Path) -> None:
    """Malformed size/mtime, NaN mtime, and mismatched backup paths are rejected cleanly."""
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"image": "a.cr3", "target": "a.xmp", "created": false, "size": "bad"}\n'
        '{"image": "a.cr3", "target": "a.xmp", "created": false, "size": -1}\n'
        '{"image": "a.cr3", "target": "a.xmp", "created": false, "mtime": NaN}\n'
        '{"image": "a.cr3", "target": "a.xmp", "created": false, "backup": "/etc/passwd"}\n'
        '{"image": "a.cr3", "target": "a.xmp", "created": true, "size": 5, "mtime": 1.0}\n',
        encoding="utf-8",
    )
    records = read_journal(path)
    assert len(records) == 1
    assert records[0].target == "a.xmp"


@pytest.mark.parametrize(
    "fields",
    [
        '"target": "/"',
        '"target": "."',
        '"target": ""',
        '"target": "a.xmp", "size": 1e400',
        '"target": "a.xmp", "size": 1.5',
        '"target": "a.xmp", "size": true',
        '"target": "a.xmp", "mtime": Infinity',
        '"target": "a.xmp", "mtime": 1' + "0" * 400,
        '"target": "a.xmp", "mtime": "1.0"',
        '"target": "a.xmp", "created": "false"',
        '"target": "a.xmp", "created": 0',
        '"target": "a.xmp", "created": null',
    ],
)
def test_read_journal_skips_a_line_with_a_wrong_type(tmp_path: Path, fields: str) -> None:
    """
    A hand-edited or damaged line is skipped, never a crash and never coerced.

    ``bool("false")`` is True, and a wrong ``created`` makes undo delete instead of restore.
    """
    path = tmp_path / "run.jsonl"
    good = '{"image": "b.cr3", "target": "b.xmp", "created": false, "size": 5, "mtime": 1}'
    path.write_text(f'{{"image": "a.cr3", {fields}}}\n{good}\n', encoding="utf-8")

    assert [record.target for record in read_journal(path)] == ["b.xmp"]


def test_undo_collapses_duplicate_writes_to_the_same_target(tmp_path: Path) -> None:
    """A file written twice in one run is restored once without failing on the earlier entry."""
    target = tmp_path / "IMG_0001.xmp"
    backup = tmp_path / ("IMG_0001.xmp" + BACKUP_SUFFIX)
    backup.write_text("before")
    target.write_text("first write")
    first = _record_for(target, created=False, backup=backup)
    target.write_text("second write (longer)")
    second = _record_for(target, created=False, backup=backup)

    results = undo_run([first, second])
    assert [r.action for r in results] == [RESTORED]
    assert target.read_text(encoding="utf-8") == "before"
    assert not backup.exists()


def test_undo_refuses_symlinks(tmp_path: Path) -> None:
    """Undo never unlinks or replaces a symlink target."""
    real = tmp_path / "real.xmp"
    real.write_text("data")
    link = tmp_path / "link.xmp"
    link.symlink_to(real)
    stat = link.lstat()
    record = WriteRecord(
        image=str(tmp_path / "a.cr3"),
        target=str(link),
        created=True,
        size=stat.st_size,
        mtime=stat.st_mtime,
    )
    results = undo_run([record])
    assert [r.action for r in results] == [FAILED]
    assert "symlink" in results[0].detail
    assert link.is_symlink()


def test_undo_removes_run_created_backup_for_new_shared_sidecar(tmp_path: Path) -> None:
    """
    A RAW+JPEG pair creating a new sidecar and updating it leaves no orphan *_original on undo.

    The first photo creates IMG.xmp (created=True, backup=None); the second writes the same IMG.xmp
    and ExifTool creates IMG.xmp_original (created=False, backup=IMG.xmp_original). Undoing must
    delete both IMG.xmp and that run-owned IMG.xmp_original.
    """
    sidecar = tmp_path / "IMG_0001.xmp"
    run_backup = tmp_path / ("IMG_0001.xmp" + BACKUP_SUFFIX)
    sidecar.write_text("first write")
    first = _record_for(sidecar, created=True, backup=None)
    run_backup.write_text("first write")
    sidecar.write_text("second write (longer)")
    second = _record_for(sidecar, created=False, backup=run_backup)

    results = undo_run([first, second])
    assert [r.action for r in results] == [DELETED]
    assert not sidecar.exists()
    assert not run_backup.exists()


def test_undo_takes_two_spellings_of_one_sidecar_for_one_file(tmp_path: Path) -> None:
    """IMG.CR3 and img.jpg share a sidecar on macOS, and undo left it: changed since the run."""
    first_name, second_name = tmp_path / "img.xmp", tmp_path / "IMG.xmp"
    first_name.write_text("first write")
    if not second_name.exists():
        pytest.skip("this disk keeps img.xmp and IMG.xmp apart")
    first = _record_for(first_name, created=True, backup=None)
    backup = tmp_path / ("IMG.xmp" + BACKUP_SUFFIX)
    backup.write_text("first write")
    second_name.write_text("second write (longer)")
    second = _record_for(second_name, created=False, backup=backup)

    assert count_targets([first, second]) == 1
    journal = tmp_path / "run.jsonl"
    journal.write_text("", encoding="utf-8")
    results = undo_run([first, second])
    settled = settle_journal(journal, [first, second], results)

    assert [result.action for result in results] == [DELETED]
    # Retired, so the next undo takes the run before it.
    assert settled == tmp_path / "run.jsonl.undone"
    assert list(tmp_path.iterdir()) == [settled]


def test_undo_removes_the_run_s_copy_made_under_another_spelling(tmp_path: Path) -> None:
    """The copy is named by the path it was made for, which is not the one undo goes by."""
    first_name, second_name = tmp_path / "img.xmp", tmp_path / "IMG.xmp"
    first_name.write_text("first write")
    if not second_name.exists():
        pytest.skip("this disk keeps img.xmp and IMG.xmp apart")
    first = _record_for(first_name, created=True, backup=None)
    folder = backups_dir_for(tmp_path / "run.jsonl")
    folder.mkdir()
    copy = run_backup_path(folder, second_name)
    copy.write_text("first write")
    second_name.write_text("second write (longer)")

    undo_run([first, _record_for(second_name, created=False, backup=copy)])

    assert not copy.exists()


def test_undo_does_not_restore_the_run_s_own_first_write(tmp_path: Path) -> None:
    """The first copy failed (a full disk), and the next one holds what the run wrote first."""
    photo = tmp_path / "a.jpg"
    photo.write_text("first write")
    first = _record_for(photo, created=False, backup=None)
    backup = tmp_path / ("a.jpg" + BACKUP_SUFFIX)
    backup.write_text("first write")
    photo.write_text("second write (longer)")
    second = _record_for(photo, created=False, backup=backup)

    results = undo_run([first, second])

    assert [result.action for result in results] == [NO_BACKUP]
    assert photo.read_text() == "second write (longer)"


def test_undo_refuses_a_symlink_by_the_mode_it_already_read(tmp_path: Path) -> None:
    """The symlink check uses the lstat it compares with, so no second look can be raced."""
    real = tmp_path / "real.xmp"
    real.write_text("data")
    link = tmp_path / "link.xmp"
    link.symlink_to(real)
    info = link.lstat()
    record = WriteRecord(
        image=str(tmp_path / "a.cr3"),
        target=str(link),
        created=True,
        size=info.st_size,
        mtime=info.st_mtime,
    )

    with patch.object(Path, "is_symlink", return_value=False):
        results = undo_run([record])

    assert [r.action for r in results] == [FAILED]
    assert link.is_symlink()


def test_count_targets_counts_a_shared_sidecar_once(tmp_path: Path) -> None:
    """A RAW+JPEG pair writes one sidecar twice; undo puts back one file, so the count says one."""
    sidecar = str(tmp_path / "IMG.xmp")
    records = [
        WriteRecord(image=str(tmp_path / "IMG.cr3"), target=sidecar, created=True),
        WriteRecord(image=str(tmp_path / "IMG.jpg"), target=sidecar, created=False),
        WriteRecord(image=str(tmp_path / "B.jpg"), target=str(tmp_path / "B.jpg"), created=False),
    ]

    # One per result undo reports, two files here.
    assert count_targets(records) == len(undo_run(records, dry_run=True)) == len(records) - 1
    assert count_targets([]) == 0


def test_read_journal_reports_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    """A journal with bytes that are not UTF-8 is an UndoError, not a traceback."""
    journal = tmp_path / "bad.jsonl"
    journal.write_bytes(b"\xff\xfe{}")
    with pytest.raises(UndoError, match="Could not read"):
        read_journal(journal)


def _plain_record(target: Path) -> WriteRecord:
    """Build a record for *target* without a file on disk: settling only reads the target name."""
    return WriteRecord(image=str(target.with_suffix(".cr3")), target=str(target), created=True)


def test_settle_journal_retires_a_fully_undone_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retired run leaves the list, so the latest journal is the run before it."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = runs_dir()
    folder.mkdir(parents=True)
    older = folder / "20260101000000000000-1.jsonl"
    newer = folder / "20260102000000000000-1.jsonl"
    older.write_text("", encoding="utf-8")
    newer.write_text("", encoding="utf-8")
    record = _plain_record(tmp_path / "a.xmp")

    settled = settle_journal(newer, [record], [UndoResult(tmp_path / "a.xmp", DELETED)])

    assert settled == folder / "20260102000000000000-1.jsonl.undone"
    assert latest_journal() == older


def test_settle_journal_keeps_only_what_a_partial_undo_left(tmp_path: Path) -> None:
    """
    The entries put back leave the journal, so a later --force finishes the run.

    Kept whole, they failed the second undo as missing, and the run could never be retired.
    """
    journal = tmp_path / "run.jsonl"
    done, left = _plain_record(tmp_path / "a.xmp"), _plain_record(tmp_path / "b.xmp")
    journal.write_text("", encoding="utf-8")
    results = [UndoResult(tmp_path / "a.xmp", DELETED), UndoResult(tmp_path / "b.xmp", CHANGED)]

    assert settle_journal(journal, [done, left], results) == journal
    assert read_journal(journal) == [left]

    assert settle_journal(journal, [left], [UndoResult(tmp_path / "b.xmp", RESTORED)]) == (
        tmp_path / "run.jsonl.undone"
    )


@pytest.mark.parametrize("edited", [False, True])
def test_undo_of_a_run_that_still_writes_keeps_its_new_entries(
    tmp_path: Path,
    *,
    edited: bool,
) -> None:
    """
    What a watch adds while undo works stays in the journal, for the next undo.

    It went away with the entries put back, whether undo renamed the journal or rewrote it.
    """
    journal = UndoJournal(tmp_path / "run.jsonl")
    sidecars = [tmp_path / name for name in ("a.xmp", "b.xmp", "c.xmp")]
    for sidecar in sidecars[:2]:
        sidecar.write_text("x", encoding="utf-8")
        journal.record(sidecar.with_suffix(".cr3"), sidecar, created=True)
    records = read_journal(journal.path)
    if edited:
        sidecars[1].write_text("edited since", encoding="utf-8")
    results = undo_run(records)
    # The run goes on: a new photo, and one that undo just put back.
    for sidecar in (sidecars[2], sidecars[0]):
        sidecar.write_text("y", encoding="utf-8")
        journal.record(sidecar.with_suffix(".cr3"), sidecar, created=True)

    assert settle_journal(journal.path, records, results) == journal.path

    left = [Path(record.target).name for record in read_journal(journal.path)]
    assert left == (["b.xmp"] if edited else []) + ["c.xmp", "a.xmp"]


@pytest.mark.parametrize("created", [True, False])
def test_undo_drops_a_new_entry_that_it_already_took_back(
    tmp_path: Path,
    *,
    created: bool,
) -> None:
    """
    A watch can write a file again just before a forced undo reaches it.

    That undo takes back both writes. The entry of the second one stayed, failed every later undo,
    and kept the runs before this one out of reach.
    """
    journal = UndoJournal(tmp_path / "run.jsonl")
    sidecar = tmp_path / "a.xmp"
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)
    if not created:
        backup.write_text("before", encoding="utf-8")
    sidecar.write_text("first", encoding="utf-8")
    journal.record(tmp_path / "a.cr3", sidecar, created=created)
    records = read_journal(journal.path)
    if created:
        backup.write_text("first", encoding="utf-8")
    sidecar.write_text("second", encoding="utf-8")
    journal.record(tmp_path / "a.cr3", sidecar, created=False)
    results = undo_run(records, force=True)

    assert settle_journal(journal.path, records, results) == tmp_path / "run.jsonl.undone"


def test_undo_keeps_a_new_write_to_a_file_made_since_it_deleted_the_old_one(tmp_path: Path) -> None:
    """An editor saved a sidecar where undo deleted one, and its backup had no entry any more."""
    journal = UndoJournal(tmp_path / "run.jsonl")
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal.record(tmp_path / "a.cr3", sidecar, created=True)
    records = read_journal(journal.path)
    results = undo_run(records)
    (tmp_path / ("a.xmp" + BACKUP_SUFFIX)).write_text("from the editor", encoding="utf-8")
    sidecar.write_text("generated again", encoding="utf-8")
    journal.record(tmp_path / "a.cr3", sidecar, created=False)

    assert settle_journal(journal.path, records, results) == journal.path
    undo_run(read_journal(journal.path))
    assert sidecar.read_text(encoding="utf-8") == "from the editor"


@pytest.mark.parametrize("created", [True, False])
def test_undo_keeps_every_new_write_of_a_file_it_put_back(
    tmp_path: Path,
    *,
    created: bool,
) -> None:
    """A RAW and its JPEG write their sidecar twice, and undo needs the size of the last write."""
    journal = UndoJournal(tmp_path / "run.jsonl")
    sidecar = tmp_path / "a.xmp"
    backup = tmp_path / ("a.xmp" + BACKUP_SUFFIX)

    def write_pair() -> None:
        """Write the sidecar as a run does: a backup of what was there, and none of a new one."""
        if not created:
            backup.write_text("before", encoding="utf-8")
        for suffix, new in ((".cr3", created), (".jpg", False)):
            sidecar.write_text(f"written for {suffix}, new: {new}", encoding="utf-8")
            journal.record(sidecar.with_suffix(suffix), sidecar, created=new, backed_up=not created)

    write_pair()
    records = read_journal(journal.path)
    results = undo_run(records)
    write_pair()

    assert settle_journal(journal.path, records, results) == journal.path
    again = undo_run(read_journal(journal.path))
    assert [result.action for result in again] == [DELETED if created else RESTORED]


@pytest.mark.parametrize("state", ["gone", "unreadable"])
def test_settle_journal_leaves_a_journal_it_cannot_read_again(tmp_path: Path, state: str) -> None:
    """
    What a watch added is unknown then, so a rewrite could lose it.

    A journal that another undo retired in the meantime must not come back either.
    """
    journal = tmp_path / "run.jsonl"
    if state == "unreadable":
        journal.write_bytes(b"\xff\n")
    records = [_plain_record(tmp_path / "a.xmp"), _plain_record(tmp_path / "b.xmp")]
    results = [UndoResult(tmp_path / "a.xmp", DELETED), UndoResult(tmp_path / "b.xmp", CHANGED)]

    assert settle_journal(journal, records, results) is None
    assert settle_journal(journal, records[:1], results[:1]) is None

    left = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert left == ({"run.jsonl": b"\xff\n"} if state == "unreadable" else {})


def test_settle_journal_leaves_a_journal_nothing_was_put_back_from(tmp_path: Path) -> None:
    """With nothing back, the journal stays as it was."""
    journal = tmp_path / "run.jsonl"
    journal.write_text("keep", encoding="utf-8")
    record = _plain_record(tmp_path / "a.xmp")
    assert settle_journal(journal, [record], [UndoResult(tmp_path / "a.xmp", CHANGED)]) == journal
    assert journal.read_text(encoding="utf-8") == "keep"


def test_settle_journal_keeps_the_name_of_a_retired_journal(tmp_path: Path) -> None:
    """An undo of a journal picked with --run that is already retired does not stack suffixes."""
    journal = tmp_path / "run.jsonl.undone"
    journal.write_text("", encoding="utf-8")
    record = _plain_record(tmp_path / "a.xmp")
    assert settle_journal(journal, [record], [UndoResult(tmp_path / "a.xmp", DELETED)]) == journal


def test_settle_journal_survives_a_failed_rename(tmp_path: Path) -> None:
    """The files are already back, so a rename that fails is only logged."""
    record = _plain_record(tmp_path / "a.xmp")
    journal = tmp_path / "run.jsonl"
    journal.write_text("", encoding="utf-8")
    with patch.object(Path, "replace", side_effect=OSError("locked")):
        assert settle_journal(journal, [record], [UndoResult(tmp_path / "a.xmp", DELETED)]) is None
    assert journal.exists()


def test_settle_journal_survives_a_failed_rewrite(tmp_path: Path) -> None:
    """The file is already back; the journal stays whole, so the other one can still be undone."""
    records = [_plain_record(tmp_path / "a.xmp"), _plain_record(tmp_path / "b.xmp")]
    journal = tmp_path / "run.jsonl"
    journal.write_text("".join(map(undo_module._journal_line, records)), encoding="utf-8")  # noqa: SLF001
    results = [UndoResult(tmp_path / "a.xmp", DELETED), UndoResult(tmp_path / "b.xmp", CHANGED)]

    with patch.object(undo_module, "write_text_atomic", side_effect=OSError("disk full")):
        assert settle_journal(journal, records, results) is None

    assert read_journal(journal) == records


def test_prune_journals_also_drops_retired_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retired run counts toward the limits, so it does not pile up forever."""
    monkeypatch.setattr(undo_module, "_KEEP_RUNS", 1)
    retired = tmp_path / "20260101000000000000-1.jsonl.undone"
    kept = tmp_path / "20260102000000000000-1.jsonl"
    retired.write_text("", encoding="utf-8")
    kept.write_text("", encoding="utf-8")

    assert prune_journals(tmp_path) == 1
    assert not retired.exists()
    assert kept.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX file modes")
def test_a_journal_is_owner_only(tmp_path: Path) -> None:
    """A journal names every photo a run wrote, with its folders."""
    import stat  # noqa: PLC0415

    target = tmp_path / "a.xmp"
    target.write_text("x")
    journal = UndoJournal(tmp_path / "run.jsonl")
    journal.record(tmp_path / "a.cr3", target, created=True)
    assert stat.S_IMODE(journal.path.stat().st_mode) == 0o600  # noqa: PLR2004 - owner read/write


def _target_with_original(tmp_path: Path, name: str = "IMG.jpg") -> Path:
    """Return a photo whose *_original an earlier run left."""
    target = tmp_path / name
    target.write_text("as found")
    target.with_name(name + BACKUP_SUFFIX).write_text("before every run")
    return target


def test_run_backups_copy_a_file_once_and_never_one_the_run_backed_up(tmp_path: Path) -> None:
    """The first copy holds the file as the run found it; a second would hold the run's write."""
    target = _target_with_original(tmp_path)
    backups = RunBackups(tmp_path / "run.backups")

    copy = backups.copy(target)

    assert copy == backups.path_for(target)
    assert copy is not None
    assert copy.read_text() == "as found"
    assert not backups.needs_copy(target)
    fresh = tmp_path / "new.jpg"
    backups.note_original(fresh)
    assert not backups.needs_copy(fresh)


def test_run_backups_stop_at_the_budget_and_say_so_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run over a whole library must not copy the library into the state folder."""
    monkeypatch.setattr(undo_module, "_RUN_BACKUP_BUDGET_BYTES", len("as found"))
    first = _target_with_original(tmp_path, "a.jpg")
    second = _target_with_original(tmp_path, "b.jpg")
    third = _target_with_original(tmp_path, "c.jpg")
    backups = RunBackups(tmp_path / "run.backups")
    warnings: list[str] = []
    handler = logger.add(lambda message: warnings.append(message.record["message"]))
    try:
        assert backups.copy(first) is not None
        assert backups.copy(second) is None
        assert backups.copy(third) is None
    finally:
        logger.remove(handler)

    assert warnings.count("run_backup_budget_reached") == 1


def test_a_failed_or_discarded_run_copy_gives_its_bytes_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counted still, a copy that is not there refused the copies after it a place in the budget."""
    monkeypatch.setattr(undo_module, "_RUN_BACKUP_BUDGET_BYTES", len("as found"))
    first = _target_with_original(tmp_path, "a.jpg")
    second = _target_with_original(tmp_path, "b.jpg")
    backups = RunBackups(tmp_path / "run.backups")

    with patch.object(undo_module, "copy_with_metadata", side_effect=OSError("disk full")):
        assert backups.copy(first) is None
    copy = backups.copy(first)
    assert copy is not None
    backups.discard(copy)

    assert not copy.exists()
    assert backups.copy(second) is not None


def test_a_run_backup_that_fails_leaves_no_partial_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy cut off by a full disk would be restored as the photo."""
    target = _target_with_original(tmp_path)
    backups = RunBackups(tmp_path / "run.backups")

    def half_copy(_source: object, destination: Any) -> None:  # noqa: ANN401 - a file object.
        destination.write(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("photo_tagger.atomic.sys.platform", "linux")
    monkeypatch.setattr("photo_tagger.atomic.shutil.copyfileobj", half_copy)

    assert backups.copy(target) is None
    assert not backups.path_for(target).exists()


def test_the_journal_names_the_run_copy_of_a_file_it_found_backed_up(tmp_path: Path) -> None:
    """With an *_original from before the run, the run's own copy is the backup to restore."""
    target = _target_with_original(tmp_path)
    journal = UndoJournal(tmp_path / "run.jsonl")
    copy = journal.run_backups.copy(target)
    target.write_text("written")

    journal.record(target, target, created=False, backed_up=False)
    records = read_journal(journal.path)
    results = undo_run(records)

    assert records[0].backup == str(copy)
    assert [result.action for result in results] == [RESTORED]
    assert target.read_text() == "as found"
    assert target.with_name("IMG.jpg" + BACKUP_SUFFIX).read_text() == "before every run"


def test_read_journal_takes_a_run_copy_only_from_its_own_folder(tmp_path: Path) -> None:
    """Undo copies the backup over the photo, so a line must not name any other file."""
    target = tmp_path / "IMG.jpg"
    journal = tmp_path / "run.jsonl"
    own = run_backup_path(backups_dir_for(journal), target)
    elsewhere = run_backup_path(tmp_path / "other.backups", target)
    lines = [
        {"image": str(target), "target": str(target), "created": False, "backup": str(own)},
        {"image": str(target), "target": str(target), "created": False, "backup": str(elsewhere)},
    ]
    journal.write_text("".join(json.dumps(line) + "\n" for line in lines))

    assert [record.backup for record in read_journal(journal)] == [str(own)]


def test_undo_says_when_a_recorded_backup_is_gone(tmp_path: Path) -> None:
    """A pruned run copy is not "written without a backup": the run made one."""
    target = tmp_path / "IMG.jpg"
    target.write_text("written")
    copy = run_backup_path(tmp_path / "run.backups", target)
    info = target.stat()
    record = WriteRecord(
        image=str(target),
        target=str(target),
        created=False,
        backup=str(copy),
        size=info.st_size,
        mtime=info.st_mtime,
    )

    (result,) = undo_run([record])

    assert (result.action, result.detail) == (NO_BACKUP, "its backup is gone")


def test_prune_keeps_the_run_copies_of_the_newest_runs_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whole photos weigh more than journals: older runs keep their journal but not their copies."""
    monkeypatch.setattr(undo_module, "_KEEP_RUN_BACKUPS", 1)
    old, new = tmp_path / "20260101000000000000-1.jsonl", tmp_path / "20260102000000000000-1.jsonl"
    for journal in (old, new):
        journal.write_text("")
        backups_dir_for(journal).mkdir()
    orphan = tmp_path / "20250101000000000000-1.backups"
    orphan.mkdir()
    os.utime(orphan, (0, 0))  # a run that crashed long ago

    prune_journals(tmp_path)

    assert old.exists()
    assert not backups_dir_for(old).exists()
    assert backups_dir_for(new).exists()
    assert not orphan.exists()


def test_prune_spares_the_copies_of_a_run_whose_journal_is_not_written_yet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run in another process copies before its first write opens its journal."""
    monkeypatch.setattr(undo_module, "_KEEP_RUN_BACKUPS", 0)
    running = tmp_path / "20260101000000000000-2.backups"
    running.mkdir()
    (running / "copy.jpg").write_text("x")

    prune_journals(tmp_path)

    assert (running / "copy.jpg").exists()


def test_undone_runs_take_no_slot_from_the_run_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An undo used its copies; newer undone runs must not push out a run still to undo."""
    monkeypatch.setattr(undo_module, "_KEEP_RUN_BACKUPS", 1)
    active = tmp_path / "20260101000000000000-1.jsonl"
    undone = tmp_path / "20260102000000000000-1.jsonl.undone"
    for journal in (active, undone):
        journal.write_text("")
        backups_dir_for(journal).mkdir()

    prune_journals(tmp_path)

    assert backups_dir_for(active).exists()
    assert not backups_dir_for(undone).exists()


def test_prune_leaves_a_run_copy_it_cannot_delete_for_the_next_prune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure to delete is logged, and the run goes on."""
    monkeypatch.setattr(undo_module, "_KEEP_RUN_BACKUPS", 0)
    folder = tmp_path / "20250101000000000000-1.backups"
    folder.mkdir()
    (folder / "copy.jpg").write_text("x")
    os.utime(folder, (0, 0))

    with patch.object(Path, "unlink", side_effect=PermissionError("locked")):
        prune_journals(tmp_path)

    assert (folder / "copy.jpg").exists()


def test_undo_succeeds_when_only_the_owner_may_set_the_times(tmp_path: Path) -> None:
    """On a share where the group may write the photo, its bytes come back; its times cannot."""
    target = tmp_path / "a.jpg"
    target.write_text("new")
    backup = tmp_path / ("a.jpg" + BACKUP_SUFFIX)
    backup.write_text("old")
    record = _record_for(target, created=False, backup=backup)

    with patch("photo_tagger.atomic.os.utime", side_effect=PermissionError("not the owner")):
        results = undo_run([record])

    assert [result.action for result in results] == [RESTORED]
    assert target.read_text(encoding="utf-8") == "old"
    assert not backup.exists()


@pytest.mark.parametrize("retried", [False, True])
def test_undo_restores_a_photo_that_a_failed_write_damaged(
    tmp_path: Path,
    *,
    retried: bool,
) -> None:
    """
    A write that fails after it changed the photo is in the journal, with the backup it made.

    Left out, undo skipped the damaged photo. A retry that worked did not help: it found a backup
    already there, and recorded that it had made none of its own.
    """
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    journal = UndoJournal(tmp_path / "run.jsonl")

    def write(result: WriteResult, content: bytes) -> object:
        def fake(*_args: object, **_kwargs: object) -> WriteResult:
            backup = tmp_path / ("img.jpg" + BACKUP_SUFFIX)
            if not backup.exists():
                backup.write_bytes(img.read_bytes())
            img.write_bytes(content)
            return result

        return fake

    attempts = [write(WriteResult.FAILED, b"ph")]
    if retried:
        attempts.append(write(WriteResult.WRITTEN, b"tagged photo"))
    for attempt in attempts:
        with patch("photo_tagger.metadata.photo_write.write_metadata", side_effect=attempt):
            write_photo(
                img,
                PhotoChanges(title="T"),
                WritePolicy(sidecar_mode="none"),
                journal=journal,
            )

    results = undo_run(read_journal(journal.path))

    assert [result.action for result in results] == [RESTORED]
    assert img.read_bytes() == b"photo"


def test_a_failed_write_that_changed_nothing_is_not_in_the_journal(tmp_path: Path) -> None:
    """There is nothing to undo then."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    journal = UndoJournal(tmp_path / "run.jsonl")

    with patch(
        "photo_tagger.metadata.photo_write.write_metadata",
        return_value=WriteResult.FAILED,
    ):
        outcome = write_photo(
            img,
            PhotoChanges(title="T"),
            WritePolicy(sidecar_mode="none"),
            journal=journal,
        )

    assert outcome[:2] == (False, [])
    assert not journal.path.exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_undo_restores_a_photo_that_an_interrupted_write_damaged(
    tmp_path: Path,
    error: type[BaseException],
) -> None:
    """Ctrl-C in the middle of a write leaves an entry too, and still ends the run."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    journal = UndoJournal(tmp_path / "run.jsonl")

    def cut_off(*_args: object, **_kwargs: object) -> WriteResult:
        (tmp_path / ("img.jpg" + BACKUP_SUFFIX)).write_bytes(img.read_bytes())
        img.write_bytes(b"ph")
        raise error

    with (
        patch("photo_tagger.metadata.photo_write.write_metadata", side_effect=cut_off),
        pytest.raises(error),
    ):
        write_photo(
            img,
            PhotoChanges(title="T"),
            WritePolicy(sidecar_mode="none"),
            journal=journal,
        )

    assert [result.action for result in undo_run(read_journal(journal.path))] == [RESTORED]
    assert img.read_bytes() == b"photo"
