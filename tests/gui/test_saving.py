# mypy: ignore-errors
"""Headless tests of the PySide6 window: saving photos, the copyright stamp, and undo."""

import json
import os
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from exiftool import ExifToolHelper


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _capture_beacons,
    _capture_write,
    _census,
    _copyright_button,
    _drain_save,
    _fill_copyright,
    _focus_copyright,
    _grid_order,
    _jpeg,
    _keyword_file,
    _patch_gui,
    _patch_save_dialog,
    _ready_pair_for_autosave,
    _run_undo,
    _save_one,
    _save_two_photos,
    _scan_reports,
    _select,
    _select_submenu,
    _services,
    _stub_generation,
    _stub_reads,
    _stub_save_helper,
    _taken,
    _two_ready_photos,
    _unwrapped,
    _use_services,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QFormLayout,
    QMessageBox,
)

from photo_tagger import gui, metadata, telemetry
from photo_tagger.errors import MetadataReadError
from photo_tagger.gui import (
    workers,
)
from photo_tagger.gui.common import COL_TAGGED, COL_TYPE, VIEW_LIST
from photo_tagger.gui_state.copyright import build_copyright_fields
from photo_tagger.gui_state.items import (
    FAILED,
    READY,
    SAVED,
    WORKING,
    PhotoItem,
    Proposal,
    ProposalSnapshot,
)
from photo_tagger.gui_state.runs import (
    RERUN_FAILED,
)
from photo_tagger.gui_state.saving import (
    SaveJob,
    SaveOptions,
    apply_write_result,
    build_save_job,
)
from photo_tagger.gui_state.selection import (
    FILTER_NO_COPYRIGHT,
    photo_matches_filter,
)
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    ImageContext,
)
from photo_tagger.metadata.undo import list_journals, open_journal, read_journal
from photo_tagger.models import KeywordSet
from photo_tagger.vocabulary.trim import (
    TrimRules,
)


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_a_photo_whose_metadata_cannot_be_read_is_not_saved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty working copy from a failed read must never overwrite the file's own keywords."""
    img = _jpeg(tmp_path / "a.jpg")

    def _unreadable(_path: Path, **_kwargs: object) -> ImageContext:
        msg = "exiftool gave no output"
        raise MetadataReadError(msg)

    _patch_gui(monkeypatch, "read_image_context", _unreadable)
    writes: list[object] = []
    _patch_gui(monkeypatch, "write_save_job", lambda *a, **_k: writes.append(a))
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - open the photo

    item = window._items[str(img)]  # noqa: SLF001
    assert item.metadata_unreadable
    assert not item.loaded
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001
    _save_one(window)
    assert writes == []
    assert "not saved" in window._status.text()  # noqa: SLF001


@pytest.mark.parametrize("answer", [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
def test_remove_and_clear_ask_before_dropping_unsaved_work(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: QMessageBox.StandardButton,
) -> None:
    """Closing asked about unsaved edits, but Remove and Clear List dropped them silently."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        return answer

    monkeypatch.setattr(QMessageBox, "question", question)
    window.library.remove_items([str(b)])
    assert asked == []
    window.library.clear()
    assert len(asked) == 1
    assert "1 photo has" in asked[0]
    kept = answer == QMessageBox.StandardButton.No
    assert (str(a) in window._items) is kept  # noqa: SLF001


@pytest.mark.parametrize("action", ["remove", "clear"])
def test_remove_and_clear_stop_when_a_run_starts_during_the_question(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """The discard question is modal; a run that starts meanwhile must not lose its photos."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001

    def question(*_a: object) -> object:
        window.runs._pending_pass = "failed"  # noqa: SLF001 - any busy phase will do
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    if action == "remove":
        window.library.remove_items([str(a)])
    else:
        window.library.clear()

    assert str(a) in window._items  # noqa: SLF001
    assert "Cancel the run in flight" in window._status.text()  # noqa: SLF001
    window.runs._pending_pass = None  # noqa: SLF001


@pytest.mark.parametrize("action", ["remove", "clear"])
def test_remove_and_clear_ask_again_about_work_done_during_the_question(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """A short watch batch can start and end behind the question, which did not count its photo."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([a, b] if action == "remove" else [a], picked=True)
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        if len(asked) > 1:
            return QMessageBox.StandardButton.No
        window.library.add_inputs([b], picked=True)  # the watch adds what it finds
        window._items[str(b)].proposal = ProposalSnapshot()  # noqa: SLF001
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    if action == "remove":
        window.library.remove_items([str(a), str(b)])
    else:
        window.library.clear()

    assert ["1 photo has" in asked[0], "2 photos have" in asked[-1]] == [True, True]
    assert set(window._items) == {str(a), str(b)}  # noqa: SLF001


def test_remove_asks_again_about_a_photo_replaced_during_the_question(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watch gives a replaced file a new row, and the work on that row was not counted."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([a, b], picked=True)
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        if len(asked) > 1:
            return QMessageBox.StandardButton.No
        window.library.drop_replaced([b])
        window.library.add_inputs([b], picked=True)
        window._items[str(b)].proposal = ProposalSnapshot()  # noqa: SLF001
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    window.library.remove_items([str(a), str(b)])

    assert len(asked) == 2  # noqa: PLR2004
    assert "2 photos have" in asked[1]
    assert set(window._items) == {str(a), str(b)}  # noqa: SLF001


def test_select_by_status_checks_only_the_photos_without_a_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Check Only > Status > No copyright leaves checked just the photos with no notice."""
    bare = _jpeg(tmp_path / "a.jpg")
    owned = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": bare, "b": owned})
    window._scan._on_done({str(bare): {FIELD_TITLE}, str(owned): {FIELD_COPYRIGHT}})  # noqa: SLF001

    status = _select_submenu(window, "Check Only").actions()[1].menu()
    next(action for action in status.actions() if action.text() == "No copyright").trigger()

    assert window._items[str(bare)].selected is True  # noqa: SLF001
    assert window._items[str(owned)].selected is False  # noqa: SLF001
    assert "Changed 1 photo (No copyright)" in window._status.text()  # noqa: SLF001


def test_save_current_writes_and_marks_saved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save merges keywords, calls write_metadata, and marks the item saved."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured: dict[str, object] = {}

    def fake_write(*_a: object, **kwargs: object) -> bool:
        captured.update(kwargs)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle\nSky")  # noqa: SLF001
    # Scanned and found bare, so the column may trust what the save wrote.
    window._items[str(img)].known_fields = set()  # noqa: SLF001
    _save_one(window)

    item = window._items[str(img)]  # noqa: SLF001
    assert item.status == SAVED
    assert captured["title"] == "New Title"
    # The Tagged column reflects the two edited fields without waiting for a rescan.
    assert item.known_fields == {FIELD_TITLE, FIELD_KEYWORDS}
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(COL_TAGGED) == "TK"


def test_save_this_photo_writes_only_the_edited_fields(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo never generated keeps the fields nobody touched, as a batch save leaves them."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    _save_one(window)

    assert captured["title"] == "New Title"
    assert captured["description"] is None
    assert not captured["keywords"].writes_something()  # type: ignore[attr-defined]


def test_save_this_photo_says_when_there_is_nothing_to_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo with no proposal, no edit, and no copyright to add starts no write."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    before = window._items[str(img)].status  # noqa: SLF001

    _save_one(window)

    assert captured == {}
    assert "Nothing to save for a.jpg" in window._status.text()  # noqa: SLF001
    assert window._items[str(img)].status == before  # noqa: SLF001
    assert not window.runs.busy()


def _stub_french_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have every photo carry a caption and a keyword with the characters Qt's plain text drops."""
    _stub_reads(
        monkeypatch,
        keywords=["Bird\u00a0Park"],
        captions={
            FIELD_DESCRIPTION: [CaptionValue("Paris\u00a0: la tour\u2028Eiffel", SOURCE_SIDECAR)],
        },
    )


def test_viewing_a_caption_with_no_break_spaces_is_not_an_edit(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opened and left, such a photo counted as edited, and a save put plain spaces in its files."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_french_caption(monkeypatch)
    _stub_save_helper(monkeypatch)
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": a, "b": b})

    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    assert "no change" in window._detail._details_toggle.text()  # noqa: SLF001
    _select(window, window._tree.leaf_for(b))  # noqa: SLF001

    item = window._items[str(a)]  # noqa: SLF001
    assert item.edited_fields == set()
    assert not item.needs_close_prompt
    window.runs.saves.save_selected()
    _drain_save(window)
    assert captured == {}


def test_an_edit_keeps_the_no_break_spaces_around_it(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A word typed in a caption changes that word alone, and Shift+Enter is a plain line break."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_french_caption(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    box = window._detail._description  # noqa: SLF001
    box.moveCursor(QTextCursor.MoveOperation.End)

    QTest.keyClick(box, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(box, "2026")
    window.commit_current()

    item = window._items[str(img)]  # noqa: SLF001
    assert item.description == "Paris\u00a0: la tour\nEiffel\n2026"
    assert item.edited_fields == {FIELD_DESCRIPTION}


def test_save_this_photo_stamps_an_unedited_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copyright is worth a write on its own, and leaves every other field alone."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2025)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    assert captured["title"] is None
    assert captured["description"] is None
    assert not captured["keywords"].writes_something()  # type: ignore[attr-defined]
    assert captured["extra"]


def test_save_writes_both_targets_and_journals_each(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write To > Both saves the photo and a sidecar, and undo is told about each."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    targets: list[bool] = []

    def fake_write(image_path: Path, *_a: object, use_sidecar: bool = True, **_k: object) -> bool:
        targets.append(use_sidecar)
        # Create the sidecar the way exiftool would, so the journal can stat it.
        image_path.with_suffix(".xmp").write_text("written")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    journal = open_journal(datetime.now(tz=UTC))
    assert journal is not None
    monkeypatch.setattr(window.runs.saves, "_single_save_journal", lambda _targets: journal)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._save_options_menu.sidecar_actions["both"].setChecked(True)  # noqa: SLF001
    _save_one(window)

    assert targets == [False, True]  # the photo, then its sidecar
    assert window._items[str(img)].status == SAVED  # noqa: SLF001
    written = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert [entry["target"] for entry in written] == [str(img), str(img.with_suffix(".xmp"))]


def test_save_keeps_a_caption_whose_overwrite_entry_is_off(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking Overwrite Existing > Description leaves it alone without touching keywords."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured: dict[str, object] = {}

    def fake_write(*args: object, **kwargs: object) -> bool:
        captured.update(kwargs)
        captured["keywords"] = args[1]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._save_options_menu.overwrite_actions[FIELD_DESCRIPTION].setChecked(False)  # noqa: SLF001
    window._detail._description.setPlainText("A new caption.")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle")  # noqa: SLF001
    _save_one(window)

    assert captured["description"] is None  # the photo keeps "Old caption."
    assert captured["title"] == "New Title"  # its own entry is still checked
    assert sorted(captured["keywords"].subject) == ["Beach", "Eagle"]  # type: ignore[attr-defined]


def test_detail_pane_names_the_caption_a_sidecar_shadows(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The camera's placeholder is named under the field instead of vanishing behind the sidecar."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(
        monkeypatch,
        keywords=[],
        captions={
            FIELD_TITLE: [CaptionValue("A Title", SOURCE_SIDECAR)],
            FIELD_DESCRIPTION: [
                CaptionValue("A real caption.", SOURCE_SIDECAR),
                CaptionValue("default", SOURCE_IMAGE),
            ],
        },
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._existing_description.toPlainText() == "A real caption."  # noqa: SLF001
    note = window._detail._description_source.text()  # noqa: SLF001
    assert 'shadows "default" in the image file' in note
    assert not window._detail._description_source.isHidden()  # noqa: SLF001
    # The title has one source, so its note says where it came from and nothing more.
    assert window._detail._title_source.text() == "from XMP sidecar"  # noqa: SLF001


def test_export_csv_without_items_shows_hint(window: gui.MainWindow) -> None:
    """Exporting with an empty list nudges the user instead of writing a file."""
    window.library.export_csv()
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_export_csv_writes_report(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export writes one CSV row per photo, folding in the edited working fields."""
    import csv as csv_module  # noqa: PLC0415 - test-local parser.

    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle\nSky")  # noqa: SLF001

    target = tmp_path / "report.csv"
    _patch_save_dialog(monkeypatch, target)
    window.library.export_csv()

    with target.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv_module.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["filename"] == "a.jpg"
    assert rows[0]["title"] == "New Title"
    assert "Eagle" in rows[0]["keywords"]
    assert "Beach" in rows[0]["keywords"]  # merged with the existing keyword
    assert rows[0]["existing_keywords"] == "Beach"
    assert "Exported 1" in window._status.text()  # noqa: SLF001


def test_export_csv_appends_missing_suffix(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chosen path without a .csv suffix gets one so the file is unambiguous."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _patch_save_dialog(monkeypatch, tmp_path / "report")  # no extension
    window.library.export_csv()
    assert (tmp_path / "report.csv").exists()


def test_export_csv_keeps_all_of_a_name_with_a_dot(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The date after the dot was cut as a suffix, and the report went over photos.csv."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    other = tmp_path / "photos.csv"
    other.write_text("keep me", encoding="utf-8")
    _patch_save_dialog(monkeypatch, tmp_path / "photos.2024-05")

    window.library.export_csv()

    assert (tmp_path / "photos.2024-05.csv").exists()
    assert other.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_export_csv_asks_before_the_name_it_completed_replaces_a_file(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    """The save dialog asked about "report", not about the report.csv it becomes."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    report = tmp_path / "report.csv"
    report.write_text("keep me", encoding="utf-8")
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        return QMessageBox.StandardButton[answer]

    monkeypatch.setattr(QMessageBox, "question", question)
    _patch_save_dialog(monkeypatch, tmp_path / "report")
    window.library.export_csv()
    assert len(asked) == 1
    assert "report.csv" in asked[0]
    assert (report.read_text(encoding="utf-8") == "keep me") is (answer == "No")

    # Picked by its full name, the file was asked about in the save dialog itself.
    _patch_save_dialog(monkeypatch, report)
    window.library.export_csv()
    assert len(asked) == 1


def test_export_csv_cancel_writes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the dialog (empty path) leaves the filesystem untouched."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _patch_save_dialog(monkeypatch, "")
    window.library.export_csv()
    assert list(tmp_path.glob("*.csv")) == []


def test_export_csv_reports_write_error(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write failure surfaces a warning dialog rather than crashing the GUI."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _patch_save_dialog(monkeypatch, tmp_path / "report.csv")

    def boom(*_a: object, **_k: object) -> None:
        msg = "disk full"
        raise OSError(msg)

    _patch_gui(monkeypatch, "write_report", boom)
    messages: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda _parent, _title, text, *_a, **_k: messages.append(text)),
    )
    window.library.export_csv()
    assert messages
    assert "disk full" in messages[0]


def test_save_selected_writes_only_checked_generated_items(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save selected writes checked photos with a proposal; an unchecked one is skipped."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    written: list[str] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_a, **_k: written.append(path.name) or True,
    )
    _add_dir(window, {"a": a, "b": b})
    # Both generated, but only "a" is checked; "b" is generated yet unchecked -> skipped.
    for name, selected in ((a, True), (b, False)):
        item = window._items[str(name)]  # noqa: SLF001
        item.proposal = ProposalSnapshot()
        item.selected = selected
        item.title = "T"
        item.keywords = ["Eagle"]

    window.runs.saves.save_selected()
    _drain_save(window)
    assert written == ["a.jpg"]
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert "Saved 1 of 1" in window._status.text()  # noqa: SLF001


def test_save_marks_failed_when_write_fails(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed write_metadata sets the item status to failed."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: False)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    _save_one(window)
    assert window._items[str(img)].status == FAILED  # noqa: SLF001


def test_a_save_that_makes_a_shared_sidecar_marks_the_raw_too(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The RAW went on as if it had no sidecar until it was removed and added again."""
    raw, jpeg = _jpeg(tmp_path / "IMG.dng"), _jpeg(tmp_path / "IMG.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])
    _select(window, window._tree.leaf_for(raw))  # noqa: SLF001
    _select(window, window._tree.leaf_for(jpeg))  # noqa: SLF001
    window._detail._title.setText("Heron")  # noqa: SLF001

    _save_one(window)

    item = window._items[str(raw)]  # noqa: SLF001
    assert (item.has_sidecar, item.loaded) == (True, False)
    assert window._tree.leaf_for(raw).text(COL_TYPE) == "dng+xmp"  # noqa: SLF001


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


def test_save_marks_failed_when_write_raises(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    write_metadata raising (e.g. exiftool missing) fails the save instead of crashing silently.

    Regression test: the single-photo save path had no try/except around write_metadata, unlike the
    batch SaveWorker path, so this exact scenario used to propagate all the way to Qt's exception
    hook: the click handler died mid-save with no status update and no error shown.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def boom(*_a: object, **_k: object) -> bool:
        message = "exiftool missing"
        raise FileNotFoundError(message)

    monkeypatch.setattr(metadata.photo_write, "write_metadata", boom)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    _save_one(window)  # must not raise
    assert window._items[str(img)].status == FAILED  # noqa: SLF001


def test_batch_save_runs_in_the_background_with_progress(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch save shows the bar and clock, locks the buttons, and frees them when done."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)

    window.runs.saves.save_selected()
    assert window.runs.saves._batch_job.thread is not None  # noqa: SLF001 - the writes happen off the UI thread
    assert window._run_bar._progress.maximum() == 2  # noqa: SLF001, PLR2004 - both photos
    assert not window._run_bar._timing.isHidden()  # noqa: SLF001
    assert not window._run_bar.generate_button.isEnabled()  # noqa: SLF001
    assert not window._run_bar.save_button.isEnabled()  # noqa: SLF001
    assert window._run_bar.cancel_button.isEnabled()  # noqa: SLF001 - a long save is cancellable

    _drain_save(window)
    assert window._run_bar._progress.isHidden()  # noqa: SLF001
    assert window._run_bar.save_button.isEnabled()  # noqa: SLF001
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert window._items[str(b)].status == SAVED  # noqa: SLF001
    assert window._items[str(a)].known_fields == {FIELD_TITLE, FIELD_KEYWORDS}  # noqa: SLF001


def test_batch_save_reports_a_failed_write_in_the_tally(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One photo failing to write leaves the rest saved and is counted in the final message."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_a, **_k: path.name != "b.jpg",
    )

    window.runs.saves.save_selected()
    _drain_save(window)
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert window._items[str(b)].status == FAILED  # noqa: SLF001
    assert "Saved 1 of 2" in window._status.text()  # noqa: SLF001


def test_batch_save_refuses_to_start_while_generating(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two runs never overlap: a save asked for mid-generation is ignored."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    written: list[str] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_a, **_k: written.append(path.name),
    )

    window.runs.run_generation([window._items[str(a)]])  # noqa: SLF001
    window.runs.saves.save_selected()
    assert window.runs.saves._batch_job.thread is None  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started
    assert written == []


def test_cancelled_save_frees_the_unwritten_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a save leaves the photos it never reached ready to save again."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].status = WORKING  # noqa: SLF001 - never reached before the cancel
    window.runs.saves._cancelling = True  # noqa: SLF001

    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert window._items[str(a)].status == READY  # noqa: SLF001 - proposal still there to save
    assert "Cancelled after saving 0 photos" in window._status.text()  # noqa: SLF001


def test_cancel_stops_a_running_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one Cancel button also covers a save: the worker is asked to stop."""
    _two_ready_photos(window, tmp_path, monkeypatch)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)

    window.runs.saves.save_selected()
    window.runs.cancel()
    assert window.runs.saves._cancelling  # noqa: SLF001
    assert not window._run_bar.cancel_button.isEnabled()  # noqa: SLF001
    _drain_save(window)


def test_save_worker_shares_one_exiftool_across_the_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every write in a batch reuses the same helper instead of spawning one process per photo."""
    helper = object()
    opened = 0

    @contextmanager
    def fake_helper(_et: object) -> Iterator[object]:
        nonlocal opened
        opened += 1
        yield helper

    _patch_gui(monkeypatch, "managed_helper", fake_helper)
    seen: list[object] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda *_a, et=None, **_k: bool(seen.append(et)),
    )
    jobs = [
        SaveJob(
            path=tmp_path / name,
            keywords=KeywordSet(subject=["K"]),
            title="T",
            description=None,
        )
        for name in ("a.jpg", "b.jpg")
    ]
    worker = workers.SaveWorker(jobs, options=SaveOptions(backup=True, sidecar_mode="all"))
    results: list[tuple[str, bool]] = []
    worker.file_done.connect(lambda path, ok: results.append((Path(path).name, ok)))

    worker.run()

    assert opened == 1
    assert seen == [helper, helper]
    assert len(results) == 2  # noqa: PLR2004 - one result per job


def test_save_worker_reports_failures_when_exiftool_cannot_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken exiftool fails every photo rather than leaving the window waiting forever."""

    def boom(_et: object) -> object:
        message = "exiftool missing"
        raise OSError(message)

    _patch_gui(monkeypatch, "managed_helper", boom)
    jobs = [SaveJob(path=tmp_path / "a.jpg", keywords=KeywordSet(), title="T", description=None)]
    worker = workers.SaveWorker(jobs, options=SaveOptions(backup=True, sidecar_mode="all"))
    results: list[bool] = []
    finished: list[bool] = []
    worker.file_done.connect(lambda _path, ok: results.append(ok))
    worker.finished.connect(lambda: finished.append(True))

    worker.run()

    assert results == [False]
    assert finished == [True]


def test_save_worker_stops_before_the_next_photo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop request takes effect at the next photo; the write in flight still completes."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    jobs = [
        SaveJob(
            path=tmp_path / name,
            keywords=KeywordSet(subject=["K"]),
            title=None,
            description=None,
        )
        for name in ("a.jpg", "b.jpg", "c.jpg")
    ]
    worker = workers.SaveWorker(jobs, options=SaveOptions(backup=True, sidecar_mode="all"))
    written: list[str] = []

    def fake_write(path: Path, *_a: object, **_k: object) -> bool:
        written.append(path.name)
        worker.stop()  # asked to cancel while the first photo is being written
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    worker.run()
    assert written == ["a.jpg"]


def test_save_writes_only_title_and_description_when_keywords_unchecked(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking 'Keywords' writes title + description and hands write_metadata no keywords."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._description.setPlainText("New description.")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle")  # noqa: SLF001
    window._save_options_menu.write_keywords.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["title"] == "New Title"
    assert captured["description"] == "New description."
    # An empty KeywordSet means write_metadata emits no keyword tags, so existing ones survive.
    assert captured["keywords"].subject == []  # type: ignore[attr-defined]


def test_save_this_photo_writes_in_the_background(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The click returns at once: the window says it is saving, and holds its runs until done."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    writing = threading.Event()
    release = threading.Event()

    def slow_write(*_args: object, **_kwargs: object) -> bool:
        writing.set()
        release.wait(10.0)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", slow_write)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    window.runs.saves.save_current()

    try:
        assert writing.wait(5.0), "the worker never reached the write"
        assert window._status.text() == "Saving a.jpg..."  # noqa: SLF001
        assert window.runs.busy()
        assert not window._detail.save_button.isEnabled()  # noqa: SLF001
        assert not window._run_bar.cancel_button.isEnabled()  # noqa: SLF001
    finally:
        release.set()
    deadline = time.monotonic() + 10.0
    while window.runs.saves._single_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the save never finished"
        QApplication.processEvents()
    assert window._status.text() == "Saved a.jpg."  # noqa: SLF001
    assert not window.runs.busy()
    assert window._detail.save_button.isEnabled()  # noqa: SLF001


def test_save_skips_title_when_title_unchecked(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking 'Title' nulls the title kwarg while the keywords still write."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle")  # noqa: SLF001
    window._save_options_menu.write_title.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["title"] is None
    assert captured["keywords"].writes_something()  # type: ignore[attr-defined]


def test_save_with_no_write_fields_nags_and_writes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every write toggle off, Save reports it and never touches the file."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    wrote: list[int] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda *_a, **_k: wrote.append(1) or True,
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    options = window._save_options_menu  # noqa: SLF001
    for checkbox in (options.write_title, options.write_description, options.write_keywords):
        checkbox.setChecked(False)

    _save_one(window)

    assert wrote == []
    assert "at least one field" in window._status.text()  # noqa: SLF001


def test_save_keeps_the_exiftool_backup_by_default(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out of the box the GUI matches the CLI default and lets ExifTool keep *_original."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    _save_one(window)

    assert window._save_options_menu.backup.isChecked()  # noqa: SLF001
    assert captured["backup"] is True


def test_unchecking_backup_writes_without_an_original_copy(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning the backup off passes backup=False, so ExifTool overwrites in place."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._save_options_menu.backup.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["backup"] is False


def test_unchecking_write_keywords_disables_overwrite_and_blanks_diff(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning keywords off grays out Overwrite and shows the diff is moot."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    window._save_options_menu.write_keywords.setChecked(False)  # noqa: SLF001 - fires _on_write_field_toggled

    assert not window._save_options_menu.overwrite_actions[FIELD_KEYWORDS].isEnabled()  # noqa: SLF001
    assert "keywords will not be written" in window._detail._diff.toPlainText().lower()  # noqa: SLF001


def test_grid_filter_no_copyright_refreshes_after_metadata_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No copyright reads the same scan as Untagged, so it re-filters when the scan reports."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_NO_COPYRIGHT))
    assert _grid_order(window) == []

    window._scan._on_done({str(a): {FIELD_TITLE}, str(b): {FIELD_COPYRIGHT}})  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg"]


def test_a_thumbnail_with_a_notice_gets_the_copyright_badge(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The C badge draws next to M, and hovering the thumbnail names it."""
    a = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    window._scan._on_done({str(a): {FIELD_TITLE, FIELD_COPYRIGHT}})  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    tip = window._folder_grid._list.item(0).toolTip()  # noqa: SLF001
    assert tip == "a.jpg\nalready has metadata\nhas a copyright notice"


def test_the_telemetry_notice_counts_as_shown_only_once_its_dialog_closed(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Marked before the dialog, a crash while it was open hid the disclosure for good."""
    due_while_open: list[bool] = []
    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda _self: due_while_open.append(telemetry.notice_due(interface="gui")),
    )

    window.maybe_show_telemetry_notice()

    assert due_while_open == [True]
    assert telemetry.notice_due(interface="gui") is False


def test_the_telemetry_notice_opens_the_page_that_names_what_is_sent(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A look at the page is no answer: the dialog comes back, and only then is it decided."""
    answers = ["Show Details", "Keep Enabled"]
    pages: list[str] = []

    def press(box: QMessageBox) -> None:
        label = answers.pop(0)
        next(button for button in box.buttons() if button.text() == label).click()

    monkeypatch.setattr(QMessageBox, "exec", press)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: pages.append(url.toString()))
    choice = telemetry.read_gui_pref()

    window.maybe_show_telemetry_notice()

    assert pages == ["https://docs.tagger.photo/telemetry/"]
    assert answers == []
    assert telemetry.read_gui_pref() == choice  # nothing was turned off


def test_a_saved_sound_survives_while_alerts_are_off(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sound box keeps its saved value, so turning alerts back on brings the sound with it."""
    config = tmp_path / "config.toml"
    config.write_text("[display]\nnotify = false\nnotify_sound = true\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    win = gui.MainWindow()
    try:
        assert win._settings_menu._notify_action.isChecked() is False  # noqa: SLF001
        sound = win._settings_menu._notify_sound_action  # noqa: SLF001
        assert sound.isChecked() is True
        assert sound.isEnabled() is False
    finally:
        win.close()


def test_finished_save_alerts_with_its_tally(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished write run announces how many photos it wrote."""
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001

    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert raised == ["Saved 0 of 0 checked photos."]


def test_telemetry_toggle_reflects_saved_off_preference(qapp: QApplication) -> None:
    """A window built after the user disabled telemetry comes up unchecked."""
    telemetry.write_gui_pref(enabled=False)
    win = gui.MainWindow()
    try:
        assert win._settings_menu._telemetry_enabled is False  # noqa: SLF001
        assert win._settings_menu._telemetry_action.isChecked() is False  # noqa: SLF001
    finally:
        win.close()


def test_close_asks_for_confirmation_when_proposals_are_unsaved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    An unsaved proposal prompts for confirmation; declining keeps the window open.

    Regression test: closeEvent used to discard every unsaved title/description/keyword edit with no
    confirmation at all.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.status = READY

    asked: list[object] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **_k: asked.append(args) or QMessageBox.StandardButton.No,
    )

    assert window.close() is False  # declining keeps the window open
    assert asked  # the confirmation dialog was shown


def test_close_proceeds_when_user_confirms_discarding_unsaved_proposals(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirming the close-anyway prompt lets the window close as normal."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.status = READY
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_a, **_k: QMessageBox.StandardButton.Yes,
    )

    assert window.close() is True


def test_close_skips_confirmation_when_nothing_unsaved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved (or never-generated) photo needs no prompt at all."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.status = SAVED
    asked: list[object] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **_k: asked.append(args) or QMessageBox.StandardButton.Yes,
    )

    assert window.close() is True
    assert not asked


def test_save_options_default_to_writing_all_fields(window: gui.MainWindow) -> None:
    """The Save options menu defaults match the CLI: write every field, merge, sidecar."""
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        assert action.isCheckable()
        assert action.isChecked()
    overwrite = window._save_options_menu.overwrite_actions  # noqa: SLF001
    assert not overwrite[FIELD_KEYWORDS].isChecked()  # merge, not overwrite
    # A title and a description hold one value each, so the generated one replaces it.
    assert overwrite[FIELD_TITLE].isChecked()
    assert overwrite[FIELD_DESCRIPTION].isChecked()
    assert window._save_options_menu.sidecar_mode() == "all"  # noqa: SLF001 - sidecar, not embed
    assert window._save_options_menu.backup.isChecked()  # noqa: SLF001 - keep ExifTool's *_original


def test_file_menu_offers_csv_export(window: gui.MainWindow) -> None:
    """The CSV export moved off the toolbar and lives in the File menu."""
    texts = [action.text() for action in window._menus.file.actions()]  # noqa: SLF001
    assert "Export CSV Report..." in texts


def test_save_buttons_share_the_options_menu(window: gui.MainWindow) -> None:
    """Both Save buttons carry the same arrow menu holding the write toggles."""
    options = window._save_options_menu  # noqa: SLF001
    actions = options.actions()
    assert options.write_title in actions
    assert options.backup in actions
    # The Write To and Overwrite Existing choices hang off submenus of that same menu.
    submenus = [action.menu() for action in actions if action.menu() is not None]
    assert any(options.sidecar_actions["raw"] in menu.actions() for menu in submenus)
    keywords = options.overwrite_actions[FIELD_KEYWORDS]
    assert any(keywords in menu.actions() for menu in submenus)


def test_save_tooltips_follow_the_chosen_options(window: gui.MainWindow) -> None:
    """Toggling a save option rewrites the Save buttons' current-options summary."""
    assert "title, description, keywords" in _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001
    assert "XMP sidecar" in _unwrapped(window._detail.save_button.toolTip())  # noqa: SLF001

    window._save_options_menu.write_description.setChecked(False)  # noqa: SLF001
    window._save_options_menu.sidecar_actions["none"].setChecked(True)  # noqa: SLF001

    tip = _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001
    assert "title, keywords" in tip
    assert "into the image file" in tip
    assert "keeping a *_original backup" in tip

    window._save_options_menu.sidecar_actions["raw"].setChecked(True)  # noqa: SLF001
    assert "to a sidecar for RAW" in _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001

    window._save_options_menu.sidecar_actions["both"].setChecked(True)  # noqa: SLF001
    tip = _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001
    assert "into the image file and an XMP sidecar" in tip

    window._save_options_menu.backup.setChecked(False)  # noqa: SLF001
    assert "with no *_original backup" in _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001


def test_the_run_bar_marks_the_write_to_choice_and_the_backup(window: gui.MainWindow) -> None:
    """Two icons, in view without a hover: one opens Write To, the other flips the backup."""
    options = window._save_options_menu  # noqa: SLF001
    bar = window._run_bar  # noqa: SLF001
    assert bar.destination.menu() is options.write_to_menu
    assert not bar.destination.text()

    options.sidecar_actions["all"].setChecked(True)
    assert "Write To: XMP Sidecar. A save writes XMP sidecars" in _unwrapped(
        bar.destination.toolTip(),
    )

    options.sidecar_actions["raw"].setChecked(True)
    assert "A save writes into photo files" in _unwrapped(bar.destination.toolTip())

    assert options.backup.isChecked()
    assert bar.backup_button.isChecked()
    assert "Keep ExifTool Backup is on" in _unwrapped(bar.backup_button.toolTip())
    bar.backup_button.click()
    assert not options.backup.isChecked()
    assert not bar.backup_button.isChecked()
    assert "Keep ExifTool Backup is off" in _unwrapped(bar.backup_button.toolTip())
    assert "keeps no backup" in _unwrapped(bar.destination.toolTip())


def test_the_run_bar_save_marks_are_off_during_a_run(window: gui.MainWindow) -> None:
    """A run writes with the options it started with, so they cannot be changed under it."""
    bar = window._run_bar  # noqa: SLF001
    window.runs.set_running(running=True, total=1)
    assert not bar.destination.isEnabled()
    assert not bar.backup_button.isEnabled()

    window.runs.set_running(running=False)
    assert bar.destination.isEnabled()
    assert bar.backup_button.isEnabled()


def test_the_list_marks_each_photo_a_save_writes_into(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A mixed folder: the mixed mode writes into the HEIC and the JPEG, but not the RAWs."""
    paths = [_jpeg(tmp_path / name) for name in ("a.dng", "a.cr3", "b.jpg", "c.heic")]
    window.library.extensions.setText("dng,cr3,jpg,heic")
    window.library.add_inputs([tmp_path])
    options = window._save_options_menu  # noqa: SLF001

    def marked() -> set[str]:
        rows = {path.name: window._tree.leaf_for(path) for path in paths}  # noqa: SLF001
        return {name for name, row in rows.items() if not row.icon(COL_TYPE).isNull()}

    assert marked() == set()
    options.sidecar_actions["raw"].setChecked(True)
    assert marked() == {"b.jpg", "c.heic"}
    row = window._tree.leaf_for(tmp_path / "c.heic")  # noqa: SLF001
    assert "*_original backup" in _unwrapped(row.toolTip(COL_TYPE))

    options.backup.setChecked(False)
    assert "keeps no backup" in _unwrapped(row.toolTip(COL_TYPE))

    # A rebuild draws the rows anew; they keep the marks, and so does a photo added later.
    window.library.view_actions[VIEW_LIST].setChecked(True)
    assert marked() == {"b.jpg", "c.heic"}
    late = _jpeg(tmp_path / "d.jpg")
    window.library.add_inputs([late])
    assert not window._tree.leaf_for(late).icon(COL_TYPE).isNull()  # noqa: SLF001


def test_the_detail_pane_names_the_file_a_save_writes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per photo: a HEIC under the mixed mode is written into, which a tooltip hid before."""
    img = _jpeg(tmp_path / "a.heic")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("heic")
    window.library.add_inputs([tmp_path])
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    options = window._save_options_menu  # noqa: SLF001
    detail = window._detail  # noqa: SLF001

    options.sidecar_actions["all"].setChecked(True)
    assert detail._destination.text() == "(saves to a sidecar)"  # noqa: SLF001
    assert detail._destination.objectName() == "hint"  # noqa: SLF001

    options.sidecar_actions["raw"].setChecked(True)
    assert detail._destination.text() == "(saves into the photo)"  # noqa: SLF001
    assert detail._destination.objectName() == "warning"  # noqa: SLF001
    assert not detail._destination_icon.pixmap().isNull()  # noqa: SLF001

    options.backup.setChecked(False)
    tip = _unwrapped(detail._destination.toolTip())  # noqa: SLF001
    assert "keeps no backup" in tip
    assert "A save of this photo writes a.heic." in tip


def test_the_detail_pane_note_follows_the_photo_on_show(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving from a photo written into to a RAW under the mixed mode dims the note again."""
    heic = _jpeg(tmp_path / "a<b>1.heic")
    raw = _jpeg(tmp_path / "b.cr3")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("heic,cr3")
    window.library.add_inputs([tmp_path])
    window._save_options_menu.sidecar_actions["raw"].setChecked(True)  # noqa: SLF001
    detail = window._detail  # noqa: SLF001

    _select(window, window._tree.leaf_for(heic))  # noqa: SLF001
    assert detail._destination.objectName() == "warning"  # noqa: SLF001
    # The name is escaped, so Qt shows it as text and does not draw it in bold.
    assert "a&lt;b&gt;1.heic" in detail._destination.toolTip()  # noqa: SLF001

    _select(window, window._tree.leaf_for(raw))  # noqa: SLF001
    assert detail._destination.text() == "(saves to a sidecar)"  # noqa: SLF001
    assert detail._destination.objectName() == "hint"  # noqa: SLF001


def test_worker_cache_survives_metadata_rewrites(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding metadata rewrites the file, but the content-hash key still hits the cache."""
    services = _stub_generation(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_image_context",
        lambda _p, **_kwargs: ImageContext(
            existing_keywords=KeywordSet(),
            content_hash="pixels-unchanged",
        ),
    )
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"

    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    first.file_done.connect(lambda _p: None)
    first.run()

    # Simulate "Embed in Photo": the file bytes change, the image data does not.
    img.write_bytes(img.read_bytes() + b"embedded-metadata")

    def boom(**_k: object) -> object:
        msg = "the model was called although the pixels did not change"
        raise AssertionError(msg)

    _patch_gui(monkeypatch, "analyze_image_with_ai", boom)
    second = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    done: list[Proposal] = []
    second.file_done.connect(done.append)
    second.run()

    assert len(done) == 1
    assert done[0].from_cache is True


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_a_secret_in_the_base_url_is_asked_about_before_it_is_saved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    """The warning came after the write, when the password was already in the file."""
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    asked: list[str] = []

    def ask(*_args: object, **_kwargs: object) -> object:
        asked.append("asked")
        assert not target.exists()  # asked first
        return getattr(QMessageBox.StandardButton, answer)

    monkeypatch.setattr(QMessageBox, "question", ask)
    window._connection_bar._url.setText("https://gw.example/v1?api-key=hunter2")  # noqa: SLF001

    window._config_saver.save()  # noqa: SLF001

    assert asked == ["asked"]
    assert target.exists() is (answer == "Yes")


def test_save_config_writes_the_gui_choices(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save Settings as Defaults writes a TOML file load_defaults understands, sans API key."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    target = tmp_path / "config.toml"
    # The file does not exist yet, so the save creates it from the template.
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    window._connection_bar._model.setCurrentText("qwen/qwen3-vl-30b")  # noqa: SLF001
    window._connection_bar._api_key.setText("sk-secret")  # noqa: SLF001 - must NOT be written
    window.library.extensions.setText("jpg,cr3")
    window._save_options_menu.sidecar_actions["raw"].setChecked(True)  # noqa: SLF001
    window._save_options_menu.backup.setChecked(False)  # noqa: SLF001

    window._config_saver.save()  # noqa: SLF001

    text = target.read_text(encoding="utf-8")
    assert "sk-secret" not in text
    data = tomllib.loads(text)
    assert data["provider"]["model_name"] == "qwen/qwen3-vl-30b"
    assert data["extensions"] == "jpg,cr3"
    assert data["output"]["sidecar_mode"] == "raw"
    assert data["output"]["backup_xmp"] is False
    assert data["telemetry"]["enabled"] is True
    assert data["display"]["notify"] is False


def test_save_config_refuses_a_copyright_template_with_an_error(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A template the CLI would refuse is never saved, or every later CLI run would stop."""
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    warned: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args, **_k: warned.append(str(args[-1]))),
    )
    _fill_copyright(window, notice="Copyright (c) {shot_at}")
    assert window._copyright_dialog.fields is None  # noqa: SLF001 - the dialog shows the error

    window._config_saver.save()  # noqa: SLF001

    assert warned
    assert not target.exists()


def test_a_config_that_starts_with_a_bom_can_be_saved_over(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Windows editor puts a BOM there; both ways of saving read past it."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    warned: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args, **_k: warned.append(str(args[-1]))),
    )
    window.library.extensions.setText("jpg")
    for save in (
        window._config_saver.save,  # noqa: SLF001
        lambda: window._settings_menu.set_output_language("Swahili"),  # noqa: SLF001
    ):
        target.write_text("[filter]\nskip_tagged = true\n", encoding="utf-8-sig")
        save()
        assert not warned
        data = tomllib.loads(target.read_text(encoding="utf-8"))
        assert data["filter"]["skip_tagged"] is True
        assert len(data) > 1  # the save added its own keys


def test_save_config_merges_into_the_config_in_effect(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving over an existing config updates GUI keys but keeps comments and other tables."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    target = tmp_path / "config.toml"
    target.write_text(
        '# hands off\nextensions = "cr3"\n\n[filter]\nskip_tagged = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    window.library.extensions.setText("jpg")

    window._config_saver.save()  # noqa: SLF001

    text = target.read_text(encoding="utf-8")
    assert "# hands off" in text
    data = tomllib.loads(text)
    assert data["extensions"] == "jpg"
    assert data["filter"]["skip_tagged"] is True  # untouched table survives
    assert "preserved" in window._status.text()  # noqa: SLF001


def test_save_config_says_that_it_removed_the_key_of_another_provider(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key may be the user's only copy, so its removal is said, without showing the key."""
    target = tmp_path / "config.toml"
    target.write_text(
        '[provider]\nprovider_name = "openai"\napi_key = "sk-test"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))

    window._config_saver.save()  # noqa: SLF001 - the window is on LM Studio

    assert "sk-test" not in target.read_text(encoding="utf-8")
    status = window.status_text()
    assert "API key" in status
    assert "sk-test" not in status

    window._config_saver.save()  # noqa: SLF001

    assert "API key" not in window.status_text()  # nothing left to remove


def test_clearing_the_vocabulary_writes_keywords_as_they_come(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Clearing is how you get the model's own wording back."""
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path))  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001

    window._keyword_rules_dialog.load_vocabulary(None)  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary_path is None  # noqa: SLF001
    assert window._keyword_rules_dialog._vocabulary_field.text() == ""  # noqa: SLF001
    assert "No vocabulary" in window._keyword_rules_dialog._vocabulary_label.text()  # noqa: SLF001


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


def test_the_end_of_a_run_keeps_save_off_for_an_unreadable_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run's end turned Save This Photo on for a photo whose metadata could not be read."""
    a, _b = _save_two_photos(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    window._items[str(a)].metadata_unreadable = True  # noqa: SLF001

    window.runs.set_running(running=True)
    window.runs.set_running(running=False)

    assert not window._detail.save_button.isEnabled()  # noqa: SLF001
    assert window._detail.generate_button.isEnabled()  # noqa: SLF001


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


def test_save_after_generating_writes_the_run_it_just_finished(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unattended batch: the photos a run generated are written without a second click."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._continue_after_run()  # noqa: SLF001

    # Only the run's own photo: a proposal left over from an earlier one is still for review.
    assert saved == [[a]]
    assert window.runs._generated_keys == []  # noqa: SLF001 - and it cannot be written twice


def test_a_cancelled_run_writes_nothing_even_with_save_after_generating(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel means stop, not "write the part that finished"."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )
    window.runs._cancelling = True  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001

    assert saved == []


def test_both_generate_menus_hold_the_one_set_of_save_options(
    window: gui.MainWindow,
) -> None:
    """A button that writes has to show what it writes with, not point at the other button."""
    options = window._save_options_menu  # noqa: SLF001
    for menu in (window._run_bar.generate_menu, window._detail.generate_menu):  # noqa: SLF001
        assert options.menuAction() in menu.actions()
    # The very same menu, so a field unchecked here is unchecked for every save there is.
    assert window._detail.save_button.menu() is options  # noqa: SLF001
    assert window._run_bar.save_button.menu() is options  # noqa: SLF001
    assert options.title() == "Save Options"


def test_the_generate_tooltip_names_what_a_chained_save_writes(
    window: gui.MainWindow,
) -> None:
    """The mode's whole risk is writing something you did not mean to, so the button says it."""
    window._autosave_action.setChecked(True)  # noqa: SLF001
    window._save_options_menu.write_description.setChecked(False)  # noqa: SLF001

    tip = _unwrapped(window._run_bar.generate_button.toolTip())  # noqa: SLF001

    assert "as Save Selected would" in tip
    assert "Currently writes title, keywords" in tip
    assert "Save Options" in tip


def test_turning_the_toggle_on_with_nothing_to_write_says_so(
    window: gui.MainWindow,
) -> None:
    """Promising an unattended write the save options cannot make is worth catching early."""
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)

    window._autosave_action.setChecked(True)  # noqa: SLF001

    assert "Pick at least one field" in window._status.text()  # noqa: SLF001


def test_fields_unchecked_during_a_chained_save_keep_its_tally(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save had written; the "pick a field" line that replaced its tally was about nothing."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)
    window.runs._continue_after_run()  # noqa: SLF001 - starts the chained save
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)
    window._status.setText("Saved 2 photos.")  # noqa: SLF001 - the save's tally

    window.runs._continue_after_run()  # noqa: SLF001 - the chain after the save

    assert window._status.text() == "Saved 2 photos."  # noqa: SLF001


def test_a_chained_save_carries_what_the_run_wants_reviewed(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save's tally replaces the generation's line, so it has to say what that line said."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._items[str(a)].foreign_terms = ["陶笛"]  # noqa: SLF001
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)

    window.runs._continue_after_run()  # noqa: SLF001
    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert "mixes writing systems" in window._status.text()  # noqa: SLF001
    assert window.runs.saves.note == ""  # consumed, so the next save starts clean


def test_a_chained_save_raises_one_alert_for_the_whole_job(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate-and-save is one job to the user, so the finished write is the one alert."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001
    assert raised == []  # the run is not over: its photos are still to be written

    window.runs.saves._on_save_finished()  # noqa: SLF001
    assert raised == ["Saved 0 of 0 checked photos."]


def test_save_after_generating_persists_to_the_config_file(
    window: gui.MainWindow,
) -> None:
    """Set once for overnight runs, and the next launch still knows it."""
    window._autosave_action.setChecked(True)  # noqa: SLF001

    assert window._current_config_values().save_after_generating is True  # noqa: SLF001


def test_a_window_built_from_that_config_comes_up_ready_to_write(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The saved choice is back before the first click, button label and all."""
    _patch_gui(monkeypatch, "load_config", lambda: {"gui": {"save_after_generating": True}})
    win = gui.MainWindow()
    try:
        assert win._autosave_action.isChecked() is True  # noqa: SLF001
        assert win._run_bar.generate_button.text() == "Generate and Save Selected"  # noqa: SLF001
    finally:
        win.close()


def test_a_window_follows_the_config_file_sidecar_overrides(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save writes into each DNG as the CLI would, and the tooltip and the run bar say so."""
    _patch_gui(
        monkeypatch,
        "load_config",
        lambda: {"output": {"sidecar_overrides": ["dng=photo"]}},
    )
    win = gui.MainWindow()
    try:
        assert win.save_options().sidecar_overrides == {".dng": "photo"}
        assert "but DNG into the image file" in win._save_options_summary()  # noqa: SLF001
        # The Lightroom Classic setup: sidecars by default, but DNG files are written into.
        tip = _unwrapped(win._run_bar.destination.toolTip())  # noqa: SLF001
        assert "Write To: XMP Sidecar, but DNG into the image file." in tip
        assert "A save writes into photo files" in tip
    finally:
        win.close()


def test_a_window_opens_despite_a_bad_sidecar_override(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo the CLI refuses leaves the window usable, following the Write To mode alone."""
    _patch_gui(
        monkeypatch,
        "load_config",
        lambda: {"output": {"sidecar_overrides": ["dng=embed"]}},
    )
    win = gui.MainWindow()
    try:
        assert win.save_options().sidecar_overrides == {}
    finally:
        win.close()


def test_vocabulary_build_worker_writes_a_file_and_a_report(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build keeps what earns its place and says what it dropped, without touching a photo."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: _census())
    output = tmp_path / "vocabulary.txt"
    report = tmp_path / "dropped.csv"
    worker = workers.VocabularyBuildWorker(
        [Path("/a.jpg")],
        None,
        output,
        rules=TrimRules(min_uses=2),
        report_file=report,
    )
    done: list[tuple[str, int]] = []
    worker.done.connect(lambda message, kept: done.append((message, kept)))

    worker.run()

    text = output.read_text(encoding="utf-8")
    assert "# photo-tagger vocabulary: 3 keywords kept, 1 dropped." in text
    assert "Animal|Bird" in text
    assert "Fluke" not in text
    assert "Fluke,1,rare,used 1x" in report.read_text(encoding="utf-8")
    assert done[0][1] == 3  # noqa: PLR2004 - Animal, Bird, Sunset


def test_vocabulary_build_worker_reads_an_export_too(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalog that is not on this machine is still a source, through its keyword export."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: _census())
    export = tmp_path / "export.txt"
    export.write_text("Osprey\nOsprey\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"
    worker = workers.VocabularyBuildWorker(
        [Path("/a.jpg")],
        export,
        output,
        rules=TrimRules(min_uses=2),
    )

    worker.run()

    text = output.read_text(encoding="utf-8")
    assert "Osprey" in text
    assert "keyword export export.txt" in text
    assert "photo(s)" in text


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


def test_saving_writes_the_vocabulary_spelling_verbatim(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lower-case catalog must survive the save, or the window seeds the duplicate it prevents."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path, "gegenlicht\n"))  # noqa: SLF001
    captured = _capture_write(monkeypatch)
    _select(window, window._tree.leaf_for(photo))  # noqa: SLF001
    window._detail._keywords.setPlainText("gegenlicht")  # noqa: SLF001

    _save_one(window)

    keywords = captured["keywords"]
    assert keywords is not None
    assert keywords.subject == ["gegenlicht"]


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


def test_a_pending_pass_is_dropped_when_autosave_was_turned_off_meanwhile(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The passes exist for a run that saves by itself; switched off in the pause, none runs."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window._items[str(img)].status = FAILED  # noqa: SLF001
    window.runs._generated_keys = [str(img)]  # noqa: SLF001
    window.runs._pending_pass = RERUN_FAILED  # noqa: SLF001
    monkeypatch.setattr(window.runs, "run_generation", lambda *_a, **_k: pytest.fail("no pass"))
    monkeypatch.setattr(window.runs, "_after_generation", lambda: None)

    window.runs._run_pending_pass()  # noqa: SLF001


def test_the_repair_toggle_lands_in_the_saved_settings(window: gui.MainWindow) -> None:
    """Flipping the Settings entry is what a config save then writes."""
    window._settings_menu._repair_action.setChecked(True)  # noqa: SLF001
    assert window._current_config_values().repair_language is True  # noqa: SLF001
    window._settings_menu._repair_action.setChecked(False)  # noqa: SLF001
    assert window._current_config_values().repair_language is False  # noqa: SLF001


def test_copyright_dialog_previews_the_resolved_tags(window: gui.MainWindow) -> None:
    """Typing a template shows what it becomes, which is how a wrong one is caught."""
    _fill_copyright(window, rights="© {year} {artist}")

    preview = window._copyright_dialog._preview.toPlainText()  # noqa: SLF001
    year = datetime.now(tz=UTC).astimezone().year
    assert f"EXIF:Copyright = Copyright (c) {year} Ada Lovelace" in preview
    assert f"XMP-dc:Rights = © {year} Ada Lovelace" in preview
    assert "XMP-xmpRights:Marked = True" in preview


def test_copyright_dialog_reports_a_template_it_cannot_fill(window: gui.MainWindow) -> None:
    """A placeholder it does not know says so, and nothing is written."""
    _fill_copyright(window, notice="Copyright (c) {year} {shot_at}")

    assert "{shot_at}" in window._copyright_dialog._preview.toPlainText()  # noqa: SLF001
    assert window._copyright_dialog.fields is None  # noqa: SLF001
    assert not window._writes_copyright()  # noqa: SLF001


def test_copyright_reaches_the_save_options_summary(window: gui.MainWindow) -> None:
    """The Save button says the copyright is part of what it writes."""
    assert "copyright" not in window._save_options_summary()  # noqa: SLF001

    _fill_copyright(window)

    assert "copyright" in window._save_options_summary()  # noqa: SLF001


def test_save_writes_the_copyright_dated_by_the_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single save stamps the credit, with the year read off that photo."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    extra = captured["extra"]
    assert extra["EXIF:Copyright"] == "Copyright (c) 2011 Ada Lovelace"  # type: ignore[index]
    assert extra["XMP-dc:Creator"] == "Ada Lovelace"  # type: ignore[index]


def test_a_photo_generated_before_it_was_opened_reads_its_copyright_tags(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proposal fills the existing metadata, not the tags the row needs, so opening reads them."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    context = ImageContext(field_sources=_taken(2011, XMP_Rights="(c) 2019 Someone Else"))
    _patch_gui(monkeypatch, "read_image_context", lambda _p, **_k: context)
    _add_dir(window, {"a": img})
    _fill_copyright(window)
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=img,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="T",
            description="D",
            keywords=[],
        ),
    )

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._planned_copyright.text() == "(keeps the notice it has)"  # noqa: SLF001


def test_the_copyright_row_compares_the_file_with_what_a_save_writes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing shows the notice on the file; New follows the settings, dated by the photo."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    context = ImageContext(
        existing_copyright="(c) 2019 Someone Else",
        field_sources=_taken(2011, XMP_Rights="(c) 2019 Someone Else"),
    )
    _patch_gui(monkeypatch, "read_image_context", lambda _p, **_k: context)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._existing_copyright.text() == "(c) 2019 Someone Else"  # noqa: SLF001
    assert window._detail._planned_copyright.text() == "(not written)"  # noqa: SLF001

    _fill_copyright(window)
    assert window._detail._planned_copyright.text() == "(keeps the notice it has)"  # noqa: SLF001

    window._copyright_dialog._preserve_copyright_box.setChecked(False)  # noqa: SLF001
    assert window._detail._planned_copyright.text() == "Copyright (c) 2011 Ada Lovelace"  # noqa: SLF001

    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001
    assert window._detail._planned_copyright.text() == "(not written)"  # noqa: SLF001


def test_the_copyright_row_says_none_for_a_photo_without_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare photo reads '(none)' on the Existing side, like the other empty fields."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._existing_copyright.text() == "(none)"  # noqa: SLF001


def test_a_saved_notice_takes_the_photo_out_of_no_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save records the notice it wrote, so the filter lets go of the photo with no rescan."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011)),
    )
    _add_dir(window, {"a": img})
    window._scan._on_done({str(img): set()})  # noqa: SLF001
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    assert not photo_matches_filter(window._items[str(img)], FILTER_NO_COPYRIGHT)  # noqa: SLF001


def test_save_reads_the_photo_right_before_the_write(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single save reads what the templates need fresh, and keeps a notice the photo has."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    asked: list[tuple[str, ...]] = []

    def fake_read(paths: list[Path], tags: tuple[str, ...], **_k: object) -> dict[Path, object]:
        asked.append(tags)
        return dict.fromkeys(paths, _taken(2019, EXIF_Copyright="(c) 2011 Grace"))

    _patch_gui(monkeypatch, "read_field_sources", fake_read)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    assert "EXIF:DateTimeOriginal" in asked[0]
    extra = captured["extra"]
    assert "EXIF:Copyright" not in extra  # type: ignore[operator]
    assert extra["EXIF:Artist"] == "Ada Lovelace"  # type: ignore[index]


def test_save_writes_nothing_extra_without_a_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The usual save is unchanged: no copyright configured, no extra tags."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    _save_one(window)

    assert captured["extra"] == {}


def test_a_copyright_alone_is_enough_to_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every generated field off, the save still stamps the credit rather than nagging."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2025)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)

    _save_one(window)

    assert captured["title"] is None
    assert captured["extra"]["EXIF:Artist"] == "Ada Lovelace"  # type: ignore[index]


def test_save_selected_stamps_a_copyright_on_photos_never_generated(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An already-tagged photo gets the notice alone; the generated one gets its text as well."""
    fresh = _jpeg(tmp_path / "a.jpg")
    tagged = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=["Old"])
    _stub_save_helper(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011)),
    )
    written: dict[str, dict[str, object]] = {}

    def fake_write(path: Path, keywords: KeywordSet, **kwargs: object) -> bool:
        written[path.name] = {"keywords": keywords, **kwargs}
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": fresh, "b": tagged})
    item = window._items[str(fresh)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.title = "New Title"
    _select(window, window._tree.leaf_for(tagged))  # noqa: SLF001 - opened, so its fields are seeded
    _fill_copyright(window)

    window.runs.saves.save_selected()
    _drain_save(window)

    assert written["a.jpg"]["title"] == "New Title"
    assert written["b.jpg"]["title"] is None
    assert written["b.jpg"]["description"] is None
    assert written["b.jpg"]["keywords"].is_empty()  # type: ignore[attr-defined]
    extra = written["b.jpg"]["extra"]
    assert extra["EXIF:Copyright"] == "Copyright (c) 2011 Ada Lovelace"  # type: ignore[index]
    # A stamp says nothing about generation, so the tagged photo keeps its status word.
    assert window._items[str(tagged)].status != SAVED  # noqa: SLF001
    assert window._items[str(fresh)].status == SAVED  # noqa: SLF001


def test_save_selected_without_a_copyright_still_needs_a_proposal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing to stamp, a photo never generated has nothing to save, and the line says how."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})

    window.runs.saves.save_selected()

    assert window.runs.saves._batch_job.thread is None  # noqa: SLF001
    assert "Settings > Copyright" in window._status.text()  # noqa: SLF001


def test_save_worker_dates_each_photo_in_the_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch save reads every capture year once, then stamps each photo with its own."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    old, new = tmp_path / "old.jpg", tmp_path / "new.jpg"
    reads: list[list[Path]] = []

    def fake_sources(paths: list[Path], _tags: object, **_kwargs: object) -> dict[Path, object]:
        reads.append(list(paths))
        return {old: _taken(2011), new: _taken(2025)}

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    written: dict[str, object] = {}

    def fake_write(path: Path, _keywords: object, **kwargs: object) -> bool:
        written[path.name] = kwargs["extra"]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {year} {artist}",
        rights="",
        marked=None,
    )
    jobs = [
        SaveJob(path=path, keywords=KeywordSet(), title=None, description=None)
        for path in (old, new)
    ]

    workers.SaveWorker(jobs, options=SaveOptions(extra_fields=fields)).run()

    assert reads == [[old, new]]  # one batched read for the whole save
    assert written["old.jpg"]["EXIF:Copyright"] == "(c) 2011 Ada"  # type: ignore[index]
    assert written["new.jpg"]["EXIF:Copyright"] == "(c) 2025 Ada"  # type: ignore[index]


def test_a_long_save_keeps_a_notice_added_to_a_later_photo_meanwhile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save read the tags of every photo at its start, and wrote over the newer notice."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    photos = [tmp_path / f"{number}.jpg" for number in range(100)]
    held = {path: _taken(2011) for path in photos}
    written: dict[Path, dict[str, object]] = {}

    def fake_sources(paths: list[Path], _tags: object, **_kwargs: object) -> dict[Path, object]:
        return {path: held[path] for path in paths}

    def fake_write(path: Path, _keywords: object, **kwargs: object) -> bool:
        written[path] = kwargs["extra"]  # type: ignore[assignment]
        # Another app gives the last photo a notice while the first ones are written.
        held[photos[-1]] = _taken(2011, EXIF_Copyright="(c) 2011 Grace")
        return True

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {year} {artist}",
        rights="",
        marked=None,
    )
    jobs = [
        SaveJob(path=path, keywords=KeywordSet(), title=None, description=None) for path in photos
    ]

    workers.SaveWorker(jobs, options=SaveOptions(extra_fields=fields)).run()

    assert written[photos[0]]["EXIF:Copyright"] == "(c) 2011 Ada"
    assert "EXIF:Copyright" not in written[photos[-1]]


def test_a_save_stopped_while_it_reads_the_copyright_tags_ends_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel and closing waited until the tags of every photo in the save had been read."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    photos = [tmp_path / f"{number}.jpg" for number in range(1000)]
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {year}",
        rights="",
        marked=None,
    )
    worker = workers.SaveWorker(
        [
            SaveJob(path=path, keywords=KeywordSet(), title=None, description=None)
            for path in photos
        ],
        options=SaveOptions(extra_fields=fields),
    )
    read: list[Path] = []

    def fake_sources(paths: list[Path], _tags: object, **_kwargs: object) -> dict[Path, object]:
        read.extend(paths)
        worker.stop()  # Cancel, pressed during the first read
        return {path: _taken(2011) for path in paths}

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    written: list[Path] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_args, **_kwargs: bool(written.append(path)) or True,
    )

    worker.run()

    assert 0 < len(read) < 100  # noqa: PLR2004 - a small part of the save
    assert written == []


def test_save_worker_skips_only_the_photo_whose_notice_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable notice would be taken for none and written over; the other photo saves."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    good, bad = tmp_path / "good.jpg", tmp_path / "bad.jpg"

    def fake_sources(
        _paths: list[Path],
        _tags: object,
        *,
        unreadable: dict[Path, str],
        **_kwargs: object,
    ) -> dict[Path, object]:
        unreadable[bad] = "bad.xmp: format error"
        return {good: _taken(2011)}

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    written: list[str] = []

    def fake_write(path: Path, _keywords: object, **_kwargs: object) -> bool:
        written.append(path.name)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {artist}",
        rights="",
        marked=None,
    )
    jobs = [
        SaveJob(path=path, keywords=KeywordSet(), title=None, description=None)
        for path in (good, bad)
    ]
    worker = workers.SaveWorker(jobs, options=SaveOptions(extra_fields=fields))
    results: dict[str, bool] = {}
    worker.file_done.connect(lambda path, ok, *_rest: results.__setitem__(Path(path).name, ok))

    worker.run()

    assert written == ["good.jpg"]
    assert results == {"good.jpg": True, "bad.jpg": False}


def test_save_worker_counts_a_photo_that_keeps_its_notice_as_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copyright-only save of a photo that has one writes nothing, and reports success."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    image = tmp_path / "a.jpg"
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011, EXIF_Copyright="(c) 2011")),
    )

    def _refuse(*_a: object, **_k: object) -> bool:
        message = "nothing to write, so no write"
        raise AssertionError(message)

    monkeypatch.setattr(metadata.photo_write, "write_metadata", _refuse)
    fields, _error = build_copyright_fields(artist="", notice="(c) {year}", rights="", marked=None)
    job = SaveJob(path=image, keywords=KeywordSet(), title=None, description=None)
    worker = workers.SaveWorker([job], options=SaveOptions(extra_fields=fields))
    done: list[tuple[str, bool]] = []
    worker.file_done.connect(lambda path, ok: done.append((path, ok)))

    worker.run()

    assert done == [(str(image), True)]


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not on PATH")
def test_a_save_records_the_title_and_the_notice_that_the_files_hold(tmp_path: Path) -> None:
    """The window showed the user's title and notice, though the sidecar and the RAW kept theirs."""
    raw, jpeg = tmp_path / "IMG.orf", _jpeg(tmp_path / "IMG.jpg")
    with ExifToolHelper() as et:
        et.set_tags([str(jpeg)], {"XMP-dc:Rights": "(c) Grace"}, params=["-overwrite_original"])
        jpeg.rename(raw)
        # Since the JPEG was read, the RAW's save made the sidecar with a title of its own.
        et.execute("-o", str(tmp_path / "IMG.xmp"), "-XMP-dc:Title=Dawn", str(_jpeg(jpeg)))
    item = PhotoItem(
        path=jpeg,
        title="Heron",
        keywords=["Bird"],
        edited_fields={FIELD_TITLE, FIELD_KEYWORDS},
        known_fields=set(),
    )
    fields, _error = build_copyright_fields(artist="", notice="(c) Ada", rights="", marked=None)
    options = SaveOptions(overwrite_title=False, extra_fields=fields)
    worker = workers.SaveWorker(
        [build_save_job(item, options)],
        options=options,
        seed_raws={jpeg: raw},
    )
    worker.file_done.connect(lambda _path, ok, job, _kept: apply_write_result(item, job, ok=ok))

    worker.run()

    assert (item.status, item.disk.title, item.disk.copyright) == (SAVED, "Dawn", None)
    assert item.known_fields == {FIELD_TITLE, FIELD_KEYWORDS}
    # The next save with Overwrite Title on writes the one that was typed.
    assert item.fields_to_save == {FIELD_TITLE}


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not on PATH")
@pytest.mark.parametrize(
    ("keywords", "made_sidecar", "existing"),
    [([], False, ("Heron", "(c) Ada")), (["Bird"], True, ("Heron", None))],
    ids=["no sidecar", "a sidecar without them"],
)
def test_a_save_into_both_files_counts_what_only_the_photo_took(
    tmp_path: Path,
    keywords: list[str],
    existing: tuple[str | None, str | None],
    *,
    made_sidecar: bool,
) -> None:
    """The RAW kept its title and notice out of the sidecar, and the JPEG passed for bare."""
    raw, jpeg = tmp_path / "IMG.orf", _jpeg(tmp_path / "IMG.jpg")
    with ExifToolHelper() as et:
        own = {"IPTC:ObjectName": "Dawn", "EXIF:Copyright": "(c) Grace"}
        et.set_tags([str(jpeg)], own, params=["-overwrite_original"])
    jpeg.rename(raw)
    _jpeg(jpeg)
    item = PhotoItem(
        path=jpeg,
        title="Heron",
        keywords=keywords,
        edited_fields={FIELD_TITLE, FIELD_KEYWORDS} if keywords else {FIELD_TITLE},
        known_fields=set(),
    )
    fields, _error = build_copyright_fields(artist="", notice="(c) Ada", rights="", marked=None)
    options = SaveOptions(sidecar_mode="both", overwrite_title=False, extra_fields=fields)
    worker = workers.SaveWorker(
        [build_save_job(item, options)],
        options=options,
        seed_raws={jpeg: raw},
    )
    worker.file_done.connect(lambda _path, ok, job, _kept: apply_write_result(item, job, ok=ok))

    worker.run()

    assert (tmp_path / "IMG.xmp").exists() is made_sidecar
    assert item.known_fields >= {FIELD_TITLE, FIELD_COPYRIGHT}
    # The new sidecar may hold the RAW's notice, so the next read of the photo says which is in use.
    assert (item.disk.title, item.disk.copyright) == existing


def test_save_worker_skips_the_capture_read_without_a_copyright(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save that writes no copyright costs exactly what it always did."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))

    def _refuse(*_a: object, **_k: object) -> dict[Path, int]:
        message = "no copyright, no capture-date read"
        raise AssertionError(message)

    _patch_gui(monkeypatch, "read_field_sources", _refuse)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)
    jobs = [SaveJob(path=tmp_path / "a.jpg", keywords=KeywordSet(), title="T", description=None)]

    workers.SaveWorker(jobs, options=SaveOptions()).run()


def test_saving_settings_persists_the_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save Settings as Defaults writes the [copyright] table CLI runs read too."""
    config = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    _fill_copyright(window, rights="© {year} {artist}")
    window._copyright_dialog._preserve_copyright_box.setChecked(False)  # noqa: SLF001

    window._config_saver.save()  # noqa: SLF001

    import tomllib  # noqa: PLC0415 - test-local parser.

    saved = tomllib.loads(config.read_text(encoding="utf-8"))["copyright"]
    assert saved["artist"] == "Ada Lovelace"
    assert saved["copyright_notice"] == "Copyright (c) {year} {artist}"
    assert saved["rights"] == "© {year} {artist}"
    assert saved["marked"] is True
    assert saved["preserve_copyright"] is False
    assert window._copyright_dialog.fields is not None  # noqa: SLF001
    assert not window._copyright_dialog.fields.preserve  # noqa: SLF001


def test_copyright_fields_fill_the_dialog(window: gui.MainWindow) -> None:
    """
    The form grows its fields, whatever the platform style says.

    QMacStyle leaves them at their size hint, which cut the notice field down to a couple of hundred
    pixels and hid the example template it carries.
    """
    form = window._copyright_dialog.findChild(QFormLayout)  # noqa: SLF001
    assert form is not None
    assert form.fieldGrowthPolicy() == QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow


def test_insert_buttons_build_a_notice_without_typing_it(window: gui.MainWindow) -> None:
    """The three buttons cover the parts of a notice a keyboard makes awkward."""
    _focus_copyright(window, window._copyright_dialog._notice_field)  # noqa: SLF001

    _copyright_button(window, "©").click()
    _copyright_button(window, "{year}").click()
    _copyright_button(window, "{artist}").click()

    assert window._copyright_dialog._notice_field.text() == "©{year}{artist}"  # noqa: SLF001
    window._copyright_dialog.close()  # noqa: SLF001


def test_insert_falls_back_to_the_notice_field(window: gui.MainWindow) -> None:
    """With the cursor nowhere, the notice is the field a template belongs in."""
    _copyright_button(window, "{year}").click()

    assert window._copyright_dialog._notice_field.text() == "{year}"  # noqa: SLF001


def test_copyright_preview_grows_with_its_content(window: gui.MainWindow) -> None:
    """
    The preview is a box that fits its lines, not a label the dialog squeezes.

    A label grew past the space the dialog gave it as fields were filled in, and its last tag line
    was cut off mid-text.
    """
    preview = window._copyright_dialog._preview  # noqa: SLF001
    _fill_copyright(window, artist="", notice="", marked=None)
    short = preview.height()

    _fill_copyright(window, rights="© {year} {artist}")

    assert preview.height() > short
    assert preview.toPlainText().splitlines()[-1].startswith("XMP-xmpRights:Marked")


def test_copyright_preview_flags_a_notice_exif_cannot_promise(window: gui.MainWindow) -> None:
    """A copyright sign in the EXIF notice is a bet on the reader, and the preview says so."""
    _fill_copyright(window, notice="Copyright © {year} {artist}")

    assert "EXIF:Copyright" in window._copyright_dialog._warning.text()  # noqa: SLF001
    assert "Exif 3.0" in window._copyright_dialog._warning.text()  # noqa: SLF001


def test_copyright_preview_stays_quiet_for_a_plain_notice(window: gui.MainWindow) -> None:
    """The usual ASCII notice gets no warning, so the one above means something."""
    _fill_copyright(window, notice="Copyright (c) {year} {artist}")

    assert window._copyright_dialog._warning.text() == ""  # noqa: SLF001


def test_write_copyright_toggle_skips_the_block(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking Write Copyright skips the credit without clearing what the dialog holds."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2025)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    _fill_copyright(window)
    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["extra"] == {}
    # The dialog still holds it, ready for the next save.
    assert window._copyright_dialog._notice_field.text() != ""  # noqa: SLF001


def test_write_copyright_toggle_reaches_the_save_summary(window: gui.MainWindow) -> None:
    """The Save button stops claiming a copyright it is no longer writing."""
    _fill_copyright(window)
    assert "copyright" in window._save_options_summary()  # noqa: SLF001

    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001

    assert "copyright" not in window._save_options_summary()  # noqa: SLF001


def test_write_copyright_is_grayed_out_until_there_is_one(window: gui.MainWindow) -> None:
    """A toggle for something that cannot happen yet says so instead of looking like a choice."""
    _fill_copyright(window, artist="", notice="", marked=None)
    assert not window._save_options_menu.write_copyright.isEnabled()  # noqa: SLF001
    assert "Settings > Copyright" in window._save_options_menu.write_copyright.toolTip()  # noqa: SLF001

    _fill_copyright(window)

    assert window._save_options_menu.write_copyright.isEnabled()  # noqa: SLF001
    assert window._save_options_menu.write_copyright.isChecked()  # noqa: SLF001


def test_a_save_waits_while_the_copyright_has_an_error(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo in the notice left the credit out of every photo, and nothing said so."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    captured = _capture_write(monkeypatch)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    status, toggle = window._status, window._save_options_menu.write_copyright  # noqa: SLF001
    _fill_copyright(window, notice="(c) {shot_at} Ana")

    for save in (
        lambda: _save_one(window),
        window.runs.saves.save_selected,
        window.runs._continue_after_run,  # noqa: SLF001 - the save a finished run chains
        lambda: window._on_autosave_toggled(enabled=True),  # noqa: SLF001
    ):
        status.setText("")
        save()
        assert "Settings > Copyright has an error" in status.text()
    assert captured == {}
    assert "has an error" in _unwrapped(toggle.toolTip())

    # Unchecking the toggle is the way out for an error in set_tags, which no dialog edits.
    assert toggle.isEnabled()
    toggle.setChecked(False)
    _save_one(window)
    assert captured["path"] == a
    assert captured["extra"] == {}


def test_a_copyright_alone_needs_its_toggle_on(window: gui.MainWindow) -> None:
    """With every field off and the copyright skipped, a save would write nothing and says so."""
    _fill_copyright(window)
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)
    assert window.save_refusal() == ""

    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001

    assert "Pick at least one field" in window.save_refusal()


def test_a_batch_save_counts_what_was_changed_by_hand(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save Selected is a run of its own, and its review counts the edited title."""
    sent = _capture_beacons(monkeypatch)
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)
    _add_dir(window, {"a": a})
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Eagle",
            description="An eagle.",
            keywords=["Eagle"],
        ),
    )
    window._items[str(a)].title = "Bald Eagle"  # noqa: SLF001 - the user's own correction

    window.runs.saves.save_selected()
    _drain_save(window)

    runs = [event for event in sent if isinstance(event, telemetry.RunInfo)]
    assert [run.job for run in runs] == ["save"]
    assert runs[0].review is not None
    assert (runs[0].review.saved, runs[0].review.edited_title) == (1, 1)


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


def test_save_options_write_to_switch_emits_changed_once(window: gui.MainWindow) -> None:
    """Switching exclusive Write To radio entries announces one change, not two."""
    emissions: list[int] = []
    window._save_options_menu.changed.connect(lambda: emissions.append(1))  # noqa: SLF001
    window._save_options_menu.sidecar_actions["none"].setChecked(True)  # noqa: SLF001
    assert len(emissions) == 1


def test_manual_harmonize_does_not_trigger_autosave(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tools > Harmonize Shoots Now finishes cleanly without triggering Save After Generating."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    window.runs._generated_keys = [str(a)]  # noqa: SLF001
    window._autosave_action.setChecked(True)  # noqa: SLF001
    window.runs._harmonize_chained = False  # noqa: SLF001
    saved: list[object] = []
    monkeypatch.setattr(window.runs.saves, "write", saved.append)

    window.runs._on_harmonize_finished()  # noqa: SLF001

    assert saved == []
    assert window._run_bar.generate_button.isEnabled()  # noqa: SLF001


def test_save_current_preserves_saved_status_and_updates_type_column(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-photo save keeps 'Saved <name>.' visible and refreshes Type (+xmp) and Existing."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def fake_write(image_path: Path, *_a: object, **_k: object) -> bool:
        image_path.with_suffix(".xmp").write_text("xmp", encoding="utf-8")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(COL_TYPE) == "jpg"
    _select(window, leaf)
    window._detail._title.setText("Saved Title")  # noqa: SLF001

    _save_one(window)

    assert window._status.text() == "Saved a.jpg."  # noqa: SLF001
    assert leaf.text(COL_TYPE) == "jpg+xmp"
    assert window._detail._existing_title.text() == "Saved Title"  # noqa: SLF001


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


def test_background_save_done_preserves_user_edits_in_open_detail_pane(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finishing a background save refreshes Existing fields without erasing in-progress edits."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    _select(window, leaf)

    window._detail._title.setText("User Typing New Title")  # noqa: SLF001
    window._detail._description.setPlainText("User Typing Description")  # noqa: SLF001
    window._detail._hint.setText("User Hint")  # noqa: SLF001

    item = window._items[str(img)]  # noqa: SLF001
    job = SaveJob(
        path=img,
        keywords=KeywordSet(subject=["Tag"]),
        title="Saved Title",
        description=None,
    )
    window.runs.saves._apply_write_result(item, job, ok=True)  # noqa: SLF001

    assert window._detail._existing_title.text() == "Saved Title"  # noqa: SLF001
    assert window._detail._title.text() == "User Typing New Title"  # noqa: SLF001
    assert window._detail._description.toPlainText() == "User Typing Description"  # noqa: SLF001
    assert window._detail._hint.text() == "User Hint"  # noqa: SLF001


def test_a_failed_save_shows_its_own_banner_until_a_save_works(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The banner called a failed save a failed generation, and pointed at Retry Failed.

    It also never came up on a failed save, and stayed after the next save worked.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    _select(window, leaf)
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    job = SaveJob(path=img, keywords=KeywordSet(subject=["Tag"]), title="T", description=None)
    banner = window._detail._error_banner  # noqa: SLF001

    window.runs.saves._apply_write_result(item, job, ok=False)  # noqa: SLF001
    assert not banner.isHidden()
    assert "Could not save" in banner.text()
    assert "Retry Failed" not in banner.text()

    window.runs.saves._apply_write_result(item, job, ok=True)  # noqa: SLF001
    assert banner.isHidden()


def test_a_failed_generation_after_a_failed_save_is_retried(window: gui.MainWindow) -> None:
    """A save failure left save_failed set, which kept a later failed generation out of Retry."""
    item = PhotoItem(path=Path("/a.jpg"), status=FAILED, save_failed=True)
    window._items[str(item.path)] = item  # noqa: SLF001

    window.runs._on_file_failed(str(item.path), "model timed out")  # noqa: SLF001

    assert item.save_failed is False


def test_a_new_copyright_template_rereads_the_tags_it_needs(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A template naming a tag the old one did not kept showing the old read's empty value."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.field_sources_read = True
    window.review._field_tags_read = ("XMP:SomethingElse",)  # noqa: SLF001 - as if read for another one

    window._on_copyright_changed()  # noqa: SLF001

    assert item.field_sources_read is False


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


def test_a_refused_language_write_unchecks_a_choice_for_an_unknown_code(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a code the menu does not list, the exclusive group kept the refused choice checked."""
    menu = window._settings_menu  # noqa: SLF001
    monkeypatch.setattr(menu, "_rewrite_config", lambda _rewrite: False)
    menu._language = "xx"  # noqa: SLF001 - a hand-edited config
    [english] = [a for a in menu._language_group.actions() if a.data() == "en"]  # noqa: SLF001
    english.setChecked(True)

    menu.set_language("en")

    assert not [a for a in menu._language_group.actions() if a.isChecked()]  # noqa: SLF001
    assert menu._language_group.isExclusive()  # noqa: SLF001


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


def test_a_half_typed_template_reads_nothing_and_a_saved_photo_is_reread(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each keystroke could start a read; and the open photo, saved, was skipped as not loaded."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    window.review.current = item
    item.loaded = False
    reads: list[Path] = []
    # Off the UI thread now: the read goes through the background job a photo opens with.
    monkeypatch.setattr(window.review, "start_open_reads", reads.append)

    real_fields = type(window._copyright_dialog).fields  # noqa: SLF001
    parses = [False]
    monkeypatch.setattr(
        type(window._copyright_dialog),  # noqa: SLF001
        "fields",
        property(lambda self: real_fields.fget(self) if parses[0] else None),
    )
    window._on_copyright_changed()  # noqa: SLF001
    assert reads == []  # a template that does not parse reads nothing

    parses[0] = True
    window.review._field_tags_read = ()  # noqa: SLF001 - nothing read yet, so the template is new
    window._on_copyright_changed()  # noqa: SLF001
    assert reads == [item]
