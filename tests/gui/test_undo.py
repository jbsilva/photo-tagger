# mypy: ignore-errors
"""Headless window tests: the undo log and the dialog that puts files back."""

import os
import time
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _drain_save,
    _jpeg,
    _patch_gui,
    _run_undo,
    _save_one,
    _save_two_photos,
    _scan_reports,
    _select,
    _stub_reads,
    _stub_save_helper,
    _two_ready_photos,
)

from photo_tagger import gui, metadata
from photo_tagger.gui.common import COL_TAGGED, COL_TYPE
from photo_tagger.gui_state.items import (
    READY,
    SAVED,
    ProposalSnapshot,
)
from photo_tagger.metadata import (
    FIELD_KEYWORDS,
    FIELD_TITLE,
)
from photo_tagger.metadata.undo import list_journals, read_journal


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_an_undone_save_takes_the_shared_sidecar_off_the_raw_too(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The undo named only the JPEG, so the RAW kept the mark of a sidecar that was gone."""
    raw, jpeg = _jpeg(tmp_path / "IMG.dng"), _jpeg(tmp_path / "IMG.jpg")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])
    _select(window, window._tree.leaf_for(raw))  # noqa: SLF001
    item = window._items[str(raw)]  # noqa: SLF001
    item.has_sidecar, item.known_fields, item.status = True, {FIELD_TITLE}, SAVED
    window.refresh_status_cell(item)

    window._on_undone([str(jpeg)])  # noqa: SLF001

    assert (item.has_sidecar, item.known_fields) == (False, None)
    assert window._tree.leaf_for(raw).text(COL_TYPE) == "dng"  # noqa: SLF001
    assert item.status == SAVED  # its own save was not undone


def test_an_undo_leaves_an_unread_photo_unread(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The undo offered Save again for photos that no read had got through."""
    _jpeg(tmp_path / "IMG.dng")
    jpeg = _jpeg(tmp_path / "IMG.jpg")
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])
    items = window._items  # noqa: SLF001
    for item in items.values():
        item.metadata_unreadable, item.error = True, "not readable"

    window._on_undone([str(jpeg)])  # noqa: SLF001

    assert [(i.metadata_unreadable, i.error) for i in items.values()] == [
        (True, "not readable"),
    ] * 2


def test_a_save_records_what_it_wrote(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window's own writes go into a journal, so its undo covers more than CLI runs."""
    a, b = _save_two_photos(window, tmp_path, monkeypatch)

    journals = list_journals()
    assert len(journals) == 1
    records = read_journal(journals[0])
    assert {Path(record.target).name for record in records} == {"a.xmp", "b.xmp"}
    assert {Path(record.image) for record in records} == {a, b}
    assert all(record.created for record in records)  # neither sidecar existed before


def test_switching_off_the_undo_log_records_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recording is a setting, and turning it off leaves no journal behind."""
    window._settings_menu._undo_log_action.setChecked(False)  # noqa: SLF001

    _save_two_photos(window, tmp_path, monkeypatch)

    assert list_journals() == []


def test_undo_puts_back_what_a_save_wrote(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing a run deletes the sidecars it created and frees its photos to be saved again."""
    a, b = _save_two_photos(window, tmp_path, monkeypatch)
    window._undo_dialog.refresh()  # noqa: SLF001

    _run_undo(window, dry_run=False)

    assert not a.with_suffix(".xmp").exists()
    assert not b.with_suffix(".xmp").exists()
    assert "Put back 2 files." in window._status.text()  # noqa: SLF001
    assert window._items[str(a)].status == READY  # noqa: SLF001 - the proposal is still there
    assert window._items[str(a)].known_fields is None  # noqa: SLF001 - and will be re-scanned
    assert window._tree.leaf_for(a).text(COL_TYPE) == "jpg"  # noqa: SLF001
    assert list_journals() == []  # the run is retired, so the list steps back past it
    # The report of what was put back stays, though the list is now empty.
    details = window._undo_dialog._details.toPlainText()  # noqa: SLF001
    assert "No recorded runs" not in details


def test_an_undo_thread_ends_without_the_ui_loop(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its quit waited for the UI loop, which a closing window blocks in wait(): a deadlock."""
    _save_two_photos(window, tmp_path, monkeypatch)
    dialog = window._undo_dialog  # noqa: SLF001
    dialog.refresh()

    dialog._run(dry_run=True)  # noqa: SLF001
    thread = dialog._job.thread  # noqa: SLF001
    deadline = time.monotonic() + 10
    while not thread.isFinished():  # no processEvents: nothing queued can run
        assert time.monotonic() < deadline, "the thread waited for the UI loop"
        time.sleep(0.01)

    dialog.shutdown()
    _run_undo(window, dry_run=True)  # settles the dialog for the teardown


def test_a_closing_window_settles_the_journal_of_the_undo_it_waited_for(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No event loop runs after close, so the worker itself must retire the reverted run."""
    _save_two_photos(window, tmp_path, monkeypatch)
    dialog = window._undo_dialog  # noqa: SLF001
    dialog.refresh()

    dialog._run(dry_run=False)  # noqa: SLF001
    dialog.shutdown()  # no processEvents: no queued slot can run, as after app.exec()

    assert list_journals() == []


def test_an_undo_preview_holds_no_run_back(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A preview only reads, yet a run that ended during one dropped its retry pass and save."""
    _save_two_photos(window, tmp_path, monkeypatch)
    dialog = window._undo_dialog  # noqa: SLF001
    dialog.refresh()

    dialog._run(dry_run=True)  # noqa: SLF001
    assert dialog.busy()
    assert not window.runs.busy()

    _run_undo(window, dry_run=True)


def test_undo_preview_touches_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preview is how you check you picked the right run before anything is rewritten."""
    a, _b = _save_two_photos(window, tmp_path, monkeypatch)
    window._undo_dialog.refresh()  # noqa: SLF001

    _run_undo(window, dry_run=True)

    assert a.with_suffix(".xmp").exists()
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert "Preview:" in window._status.text()  # noqa: SLF001
    assert "What undoing would do:" in window._undo_dialog._details.toPlainText()  # noqa: SLF001


def test_undo_list_shows_every_recorded_run(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One row per run, newest first, saying when it ran and how much it wrote."""
    _save_two_photos(window, tmp_path, monkeypatch)

    window._undo_dialog.refresh()  # noqa: SLF001

    assert window._undo_dialog._journals.count() == 1  # noqa: SLF001
    assert "2 files" in window._undo_dialog._journals.item(0).text()  # noqa: SLF001
    assert window._undo_dialog._undo_button.isEnabled()  # noqa: SLF001


def test_undo_list_is_empty_before_anything_is_saved(window: gui.MainWindow) -> None:
    """A fresh machine has nothing to undo, and the button says so by staying off."""
    window._undo_dialog.refresh()  # noqa: SLF001

    assert window._undo_dialog._journals.count() == 0  # noqa: SLF001
    assert not window._undo_dialog._undo_button.isEnabled()  # noqa: SLF001
    assert "No recorded runs" in window._undo_dialog._details.toPlainText()  # noqa: SLF001


def test_undo_without_a_selected_run_asks_for_one(window: gui.MainWindow) -> None:
    """Undo acts on one run, so it will not guess which."""
    _run_undo(window, dry_run=False)
    assert "Pick a run first." in window._undo_dialog._details.toPlainText()  # noqa: SLF001


def test_undo_waits_for_a_run_in_progress(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save in flight is writing the very files an undo would revert, so it has to finish."""
    a, _b = _save_two_photos(window, tmp_path, monkeypatch)
    window._undo_dialog.refresh()  # noqa: SLF001
    monkeypatch.setattr(window._undo_dialog, "_busy", lambda: True)  # noqa: SLF001

    _run_undo(window, dry_run=False)

    assert a.with_suffix(".xmp").exists()
    assert "Wait for the run in progress" in window._undo_dialog._details.toPlainText()  # noqa: SLF001


def test_undo_stops_when_a_run_started_while_its_question_was_open(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watch that saves by itself would write the very files the undo is putting back."""
    a, b = _save_two_photos(window, tmp_path, monkeypatch)
    dialog = window._undo_dialog  # noqa: SLF001
    dialog.refresh()
    running: list[bool] = []

    def answer_yes_after_a_run_started(_count: int) -> bool:
        running.append(True)
        return True

    monkeypatch.setattr(dialog, "_busy", lambda: bool(running))
    monkeypatch.setattr(dialog, "_confirm", answer_yes_after_a_run_started)

    _run_undo(window, dry_run=False)

    assert running == [True]
    assert a.with_suffix(".xmp").exists()
    assert b.with_suffix(".xmp").exists()
    assert dialog._job.worker is None  # noqa: SLF001
    assert "Wait for the run in progress" in dialog._details.toPlainText()  # noqa: SLF001


def test_photo_by_photo_saves_share_one_journal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Saving one photo at a time is one session, not one run per click.

    Journals are pruned to the fifty most recent, so a journal per click would push every command-
    line run out of the undo list during an ordinary review session.
    """
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)

    def fake_write(path: Path, *_a: object, **_k: object) -> bool:
        path.with_suffix(".xmp").write_text("<xmp/>", encoding="utf-8")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    for path in (a, b):
        _select(window, window._tree.leaf_for(path))  # noqa: SLF001
        _save_one(window)

    journals = list_journals()
    assert len(journals) == 1
    assert len(read_journal(journals[0])) == 2  # noqa: PLR2004 - one entry per saved photo


@pytest.mark.parametrize("changed_by", ["another program", "a batch save"])
def test_a_photo_changed_since_its_last_single_save_starts_a_new_journal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_by: str,
) -> None:
    """One undo step over both saves deleted the caption typed in Lightroom between them."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    sidecar = a.with_suffix(".xmp")

    def fake_write(path: Path, *_a: object, **_k: object) -> bool:
        with path.with_suffix(".xmp").open("a", encoding="utf-8") as handle:
            handle.write("<saved/>")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    _save_one(window)
    _save_one(window)
    assert len(list_journals()) == 1, "nothing changed the file between these two"

    if changed_by == "another program":
        sidecar.write_text("<caption typed in Lightroom/>", encoding="utf-8")
    else:
        window.runs.saves.save_selected()
        _drain_save(window)
    journals_before = set(list_journals())
    _save_one(window)

    [newest] = set(list_journals()) - journals_before
    assert [Path(record.target) for record in read_journal(newest)] == [sidecar]


def test_a_batch_save_gets_its_own_journal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch is a run, so undoing it puts back that batch and nothing else."""
    photo = _jpeg(tmp_path / "single.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"single": photo})
    window._items[str(photo)].proposal = ProposalSnapshot()  # noqa: SLF001
    window._items[str(photo)].title = "T"  # noqa: SLF001

    def fake_write(path: Path, *_a: object, **_k: object) -> bool:
        path.with_suffix(".xmp").write_text("<xmp/>", encoding="utf-8")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _stub_save_helper(monkeypatch)
    _select(window, window._tree.leaf_for(photo))  # noqa: SLF001
    _save_one(window)  # one photo by hand first

    window.runs.saves.save_selected()
    _drain_save(window)

    assert len(list_journals()) == 2  # noqa: PLR2004 - the session's single saves, and the batch


def test_a_photo_undone_while_the_scan_ran_is_read_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the scan in flight read of a photo an undo then rewrote is stale, not a fresh try."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    key = str(img)
    window._scan._batch = {key}  # noqa: SLF001

    window._on_undone([key])  # noqa: SLF001
    _scan_reports(window, {"a.jpg": {FIELD_TITLE}})  # read before the undo, delivered after it
    window._scan._on_finished()  # noqa: SLF001

    assert window._items[key].known_fields is None  # noqa: SLF001
    assert key not in window._scan._tried  # noqa: SLF001


def test_undo_resets_session_journal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing writes drops the active single-save session journal."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window.runs.saves._session_journal = object()  # type: ignore[assignment]  # noqa: SLF001

    window._on_undone([str(img)])  # noqa: SLF001

    assert window.runs.saves._session_journal is None  # noqa: SLF001


def test_an_undo_clears_the_tagged_cell_until_the_scan_reads_again(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The Tagged column kept the marks of what the undo had just taken off the file."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.known_fields = {FIELD_KEYWORDS}
    window.refresh_status_cell(item)
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf.text(COL_TAGGED)

    item.known_fields = None
    window.refresh_status_cell(item)

    assert leaf.text(COL_TAGGED) == ""


def test_an_undo_failure_is_reported_and_a_second_undo_waits(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash read as "That run recorded no writes", and a second undo could start beside one."""
    _save_two_photos(window, tmp_path, monkeypatch)
    dialog = window._undo_dialog  # noqa: SLF001
    dialog.refresh()

    def boom(*_args: object, **_kwargs: object) -> object:
        msg = "disk gone"
        raise OSError(msg)

    _patch_gui(monkeypatch, "undo_run", boom)
    dialog._job.thread = object()  # noqa: SLF001 - as if an undo were running
    dialog._pending = (tmp_path / "run.jsonl", [], False)  # noqa: SLF001 - one that writes
    assert window.runs.busy()
    dialog._run(dry_run=True)  # noqa: SLF001
    assert dialog._job.worker is None  # noqa: SLF001 - refused, no second worker
    dialog._job.thread = None  # noqa: SLF001
    dialog._pending = None  # noqa: SLF001

    _run_undo(window, dry_run=True)

    assert "disk gone" in dialog._details.toPlainText()  # noqa: SLF001
    assert dialog._undo_button.isEnabled()  # noqa: SLF001 - the buttons come back
