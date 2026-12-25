# mypy: ignore-errors
"""Headless tests of the PySide6 window: the photo list, the grid, the detail pane, history."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
lazy from collections.abc import Callable

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _STOP_THUMBS_BUDGET_S,
    _add_dir,
    _add_two_shoots,
    _check_state,
    _criterion,
    _drain_open,
    _drain_preview,
    _drain_viewer,
    _grid_order,
    _gui_modules,
    _jpeg,
    _keyword_file,
    _leaf_order,
    _open_grid,
    _opened_viewers,
    _patch_gui,
    _raise_oserror,
    _scan_reports,
    _search,
    _select,
    _select_submenu,
    _stopping_scan,
    _stub_reads,
    _unwrapped,
    _viewer,
)
from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QAccessible,
    QKeyEvent,
    QNativeGestureEvent,
    QPointingDevice,
    QScreen,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QTextEdit,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from photo_tagger import gui, image_io
from photo_tagger.errors import MetadataReadError
from photo_tagger.gui import (
    folder_grid,
    photo_preview,
    review_controller,
    select_menu,
    viewer,
    workers,
)
from photo_tagger.gui.common import COL_TYPE, IS_DIR_ROLE, PATH_ROLE, VIEW_LIST, VIEW_TREE
from photo_tagger.gui.run_coordinator import RunCoordinator
from photo_tagger.gui.widgets import ClickableLabel
from photo_tagger.gui.window_menus import open_logs
from photo_tagger.gui_state.columns import SORT_STATUS, SORT_TAGGED, SORT_TYPE
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
)
from photo_tagger.gui_state.navigation import Location
from photo_tagger.gui_state.selection import (
    FILTER_FAILED,
    FILTER_SAVED,
    FILTER_SELECTED,
    FILTER_UNTAGGED,
    SELECT_CHECK,
    SELECT_UNCHECK,
)
from photo_tagger.gui_state.viewer import MAX_ZOOM, ZOOM_STEP
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    ImageContext,
)
from photo_tagger.models import KeywordSet


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_add_inputs_builds_a_nested_tree(window: gui.MainWindow, tmp_path: Path) -> None:
    """A folder with a subfolder nests under one top node."""
    (tmp_path / "sub").mkdir()
    files = {"a": _jpeg(tmp_path / "a.jpg"), "b": _jpeg(tmp_path / "sub" / "b.jpg")}
    _add_dir(window, files)

    assert len(window._items) == 2  # noqa: SLF001, PLR2004 - two photos
    assert window._tree.topLevelItemCount() == 1  # noqa: SLF001
    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    assert bool(top.data(0, IS_DIR_ROLE))
    # One file leaf and one "sub" folder under the top.
    kinds = {bool(top.child(i).data(0, IS_DIR_ROLE)) for i in range(top.childCount())}
    assert kinds == {True, False}


def test_unchecking_folder_deselects_descendants(window: gui.MainWindow, tmp_path: Path) -> None:
    """Unchecking the top folder deselects every photo beneath it."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg"), "b": _jpeg(tmp_path / "b.jpg")})
    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    top.setCheckState(0, Qt.CheckState.Unchecked)
    assert all(not item.selected for item in window._items.values())  # noqa: SLF001


def test_unchecking_a_subfolder_repaints_its_ancestors(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A folder toggle has to walk up too: its parents are no longer fully checked."""
    sub = tmp_path / "sub"
    sub.mkdir()
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg"), "b": _jpeg(sub / "b.jpg")})
    top_row = window._tree._folder_rows[str(tmp_path)]  # noqa: SLF001
    assert top_row.checkState(0) == Qt.CheckState.Checked

    window._tree._folder_rows[str(sub)].setCheckState(0, Qt.CheckState.Unchecked)  # noqa: SLF001

    # "a" is still checked and "b" is not, so the top folder is neither on nor off.
    assert top_row.checkState(0) == Qt.CheckState.PartiallyChecked


def test_remove_selected_folder_drops_its_files(window: gui.MainWindow, tmp_path: Path) -> None:
    """Removing a folder node removes all photos under it (not just deselects)."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg"), "b": _jpeg(tmp_path / "b.jpg")})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001
    window.library._remove_selected()  # noqa: SLF001
    assert window._items == {}  # noqa: SLF001
    assert window._tree.topLevelItemCount() == 0  # noqa: SLF001


def test_a_failed_tree_change_does_not_leave_the_window_ignoring_clicks(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error inside a rebuild or a check sync must still drop the syncing flag."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})

    def boom(*_a: object, **_k: object) -> None:
        message = "boom"
        raise RuntimeError(message)

    monkeypatch.setattr(window._tree, "rebuild", boom)  # noqa: SLF001
    with pytest.raises(RuntimeError):
        window.library.rebuild_tree()
    assert window.library.syncing is False

    monkeypatch.setattr(window._tree, "set_checked", boom)  # noqa: SLF001
    with pytest.raises(RuntimeError):
        window.library.mirror_grid_check(str(a))
    assert window.library.syncing is False
    with pytest.raises(RuntimeError):
        window.library.set_items_checked(list(window._items.values()), checked=False)  # noqa: SLF001
    assert window.library.syncing is False


def test_remove_selected_file_drops_one(window: gui.MainWindow, tmp_path: Path) -> None:
    """Removing a single file leaf leaves the rest in place."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a, "b": _jpeg(tmp_path / "b.jpg")})
    leaf = window._tree.leaf_for(a)  # noqa: SLF001
    assert leaf is not None
    window._tree.setCurrentItem(leaf)  # noqa: SLF001
    window.library._remove_selected()  # noqa: SLF001
    assert str(a) not in window._items  # noqa: SLF001
    assert len(window._items) == 1  # noqa: SLF001


def test_the_status_line_starts_over_when_the_last_photo_is_removed(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The empty list still read "1 file, 1 selected"."""
    start = window._status.text()  # noqa: SLF001
    photo = _jpeg(tmp_path / "a.jpg")
    window.library.add_inputs([photo])
    assert window._status.text() != start  # noqa: SLF001

    window.library.remove_items([str(photo)])

    assert window._status.text() == start  # noqa: SLF001


def test_remove_menu_drops_checked_or_unchecked_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The Remove arrow drops photos by checkbox, whatever the tree has highlighted."""
    a, b, c = (_jpeg(tmp_path / f"{name}.jpg") for name in "abc")
    _add_dir(window, {"a": a, "b": b, "c": c})
    window._items[str(b)].selected = False  # noqa: SLF001
    menu = window.library._build_remove_menu()  # noqa: SLF001
    actions = {action.text(): action for action in menu.actions()}

    actions["Remove Unchecked"].trigger()
    assert set(window._items) == {str(a), str(c)}  # noqa: SLF001

    actions["Remove Unchecked"].trigger()
    assert window._status.text() == "No unchecked photos to remove."  # noqa: SLF001

    actions["Remove Checked"].trigger()
    assert window._items == {}  # noqa: SLF001
    assert window._tree.topLevelItemCount() == 0  # noqa: SLF001


def test_row_index_covers_every_folder_and_leaf(window: gui.MainWindow, tmp_path: Path) -> None:
    """Both lookups read an index built during the rebuild, nested folders included."""
    nested = tmp_path / "sub"
    nested.mkdir()
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(nested / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    assert set(window._tree._leaf_rows) == {str(a), str(b)}  # noqa: SLF001
    assert set(window._tree._folder_rows) == {str(tmp_path), str(nested)}  # noqa: SLF001
    window._tree.select_row(str(nested), is_dir=True)  # noqa: SLF001
    assert window._tree.currentItem() is window._tree._folder_rows[str(nested)]  # noqa: SLF001


def test_the_tree_is_emptied_row_by_row_never_with_clear(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A rebuild takes the rows out; QTreeWidget.clear() is off limits.

    clear() frees rows that Python still references without emitting the removal, which leaves any
    QTreeWidgetItemIterator registered with QTreeModel pointing at freed memory.
    """
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    forbidden: list[int] = []
    monkeypatch.setattr(window._tree, "clear", lambda: forbidden.append(1))  # noqa: SLF001

    window.library.rebuild_tree()

    assert not forbidden, "_rebuild_tree fell back to QTreeWidget.clear()"
    assert window._tree.topLevelItemCount() == 1  # noqa: SLF001
    assert set(window._tree._leaf_rows) == {str(a), str(b)}  # noqa: SLF001


def test_emptying_the_tree_drops_the_rows_and_the_index(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Emptying the tree leaves nothing behind in the widget or the lookup."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window._tree.empty()  # noqa: SLF001
    assert window._tree.topLevelItemCount() == 0  # noqa: SLF001
    assert not window._tree._folder_rows  # noqa: SLF001
    assert not window._tree._leaf_rows  # noqa: SLF001


def test_gui_does_not_use_the_tree_item_iterator() -> None:
    """
    QTreeWidgetItemIterator is banned here: PySide never destroys one.

    Python does not own the C++ iterator, so it stays registered with QTreeModel forever with a
    pointer to whatever row it stopped on. The next teardown frees that row, and the removal after
    it dereferences the dangling pointer inside QTreeModel::beginRemoveItems.
    """
    assert not [m.__name__ for m in _gui_modules() if hasattr(m, "QTreeWidgetItemIterator")]


def test_tree_sorts_by_name(window: gui.MainWindow, tmp_path: Path) -> None:
    """Clicking the Photos header orders leaves by name, not creation order."""
    for name in ("c.jpg", "a.jpg", "b.jpg"):  # created out of order
        _jpeg(tmp_path / name)
    window.library.extensions.setText("jpg")
    window.library.add_inputs([tmp_path])

    window._tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)  # noqa: SLF001

    assert _leaf_order(window) == ["a.jpg", "b.jpg", "c.jpg"]


def test_tree_sorts_by_status_using_lifecycle_rank(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Sorting the Status column uses the lifecycle rank, not the alphabetical label."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    window.library.extensions.setText("jpg")
    window.library.add_inputs([tmp_path])
    window._items[str(a)].status = FAILED  # noqa: SLF001
    window._items[str(b)].status = PENDING  # noqa: SLF001
    window._items[str(c)].status = READY  # noqa: SLF001
    for path in (a, b, c):
        window.refresh_status_cell(window._items[str(path)])  # noqa: SLF001

    window._tree.sortByColumn(2, Qt.SortOrder.AscendingOrder)  # noqa: SLF001 - Status column

    # Ascending lifecycle: pending(b) < ready(c) < failed(a). Alphabetical-by-label would differ.
    assert _leaf_order(window) == ["b.jpg", "c.jpg", "a.jpg"]


def test_tree_keeps_folders_above_files(window: gui.MainWindow, tmp_path: Path) -> None:
    """A subfolder stays grouped above sibling files even when its name sorts after them."""
    (tmp_path / "zzz").mkdir()
    _jpeg(tmp_path / "a.jpg")  # top-level file, name sorts before "zzz"
    _jpeg(tmp_path / "zzz" / "deep.jpg")
    window.library.extensions.setText("jpg")
    window.library.add_inputs([tmp_path])

    window._tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)  # noqa: SLF001

    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    first = top.child(0)
    assert bool(first.data(0, IS_DIR_ROLE))
    assert first.text(0) == "zzz"


def test_deselect_tagged_field_aware_keeps_keyword_only_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """'Title and description' skips photos that have both, keeping keyword-only ones selected."""
    a = _jpeg(tmp_path / "a.jpg")  # already has a title and a description
    b = _jpeg(tmp_path / "b.jpg")  # only keywords -> must stay selected for description generation
    _add_dir(window, {"a": a, "b": b})
    _scan_reports(
        window,
        {"a.jpg": {FIELD_TITLE, FIELD_DESCRIPTION}, "b.jpg": {FIELD_KEYWORDS}},
    )

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion(
            {FIELD_TITLE, FIELD_DESCRIPTION},
            match_all=True,
            phrase="a title and a description",
        ),
    )

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    # The rendered tree checkbox, not just the model flag, must reflect the deselection.
    assert _check_state(window, a) == Qt.CheckState.Unchecked
    assert _check_state(window, b) == Qt.CheckState.Checked
    assert "Unchecked 1" in window._status.text()  # noqa: SLF001
    assert "a title and a description" in window._status.text()  # noqa: SLF001


def test_deselect_tagged_any_metadata_uses_or_semantics(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The 'any metadata' criterion deselects a photo that has even one indicator field."""
    a = _jpeg(tmp_path / "a.jpg")  # keywords only
    b = _jpeg(tmp_path / "b.jpg")  # nothing
    _add_dir(window, {"a": a, "b": b})
    _scan_reports(window, {"a.jpg": {FIELD_KEYWORDS}})

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion(
            {FIELD_TITLE, FIELD_DESCRIPTION, FIELD_KEYWORDS},
            match_all=False,
            phrase="any metadata",
        ),
    )

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001


def test_deselect_tagged_reports_when_none_match(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """When no checked photo has the field, the action says so instead of 'Unchecked 0'."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    _scan_reports(window, {})  # scanned, and no photo has any field

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_DESCRIPTION}, match_all=True, phrase="a description"),
    )

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert "No checked photos have a description" in window._status.text()  # noqa: SLF001


def test_deselect_tagged_waits_for_the_metadata_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A pick made before the Tagged column is known is parked until the scan reaches the end.

    Regression test: this used to run its own batched exiftool read straight from the click handler,
    which froze the window for minutes on a few thousand photos on a network share.
    """
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    started: list[int] = []
    monkeypatch.setattr(window._scan, "start", lambda: started.append(1))  # noqa: SLF001

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )

    assert started  # it asked the scan to run instead of reading anything itself
    assert window._items[str(a)].selected is True  # noqa: SLF001 - nothing decided yet
    assert "Reading metadata" in window._status.text()  # noqa: SLF001

    _scan_reports(window, {"a.jpg": {FIELD_TITLE}})
    window._scan._on_finished()  # noqa: SLF001

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert "Unchecked 1" in window._status.text()  # noqa: SLF001
    assert window._scan._pending is None  # noqa: SLF001


def test_stopping_the_scan_abandons_the_waiting_uncheck(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop leaves every checkbox alone and says so, rather than acting on a half-read list."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    monkeypatch.setattr(window._scan, "start", lambda: None)  # noqa: SLF001
    window._scan._job.worker = workers.MetadataScanWorker([])  # noqa: SLF001
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )

    window._scan.cancel()  # noqa: SLF001
    _scan_reports(window, {"a.jpg": {FIELD_TITLE}})  # the batch already in flight still lands
    window._scan._on_finished()  # noqa: SLF001

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert "Stopped reading metadata" in window._status.text()  # noqa: SLF001
    assert window._scan._pending is None  # noqa: SLF001
    assert window._scan.row.isHidden()  # noqa: SLF001


def test_an_uncheck_picked_while_the_scan_stops_waits_for_a_new_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pick made after Stop is a new request: it is not dropped with the stopped scan."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    started = _stopping_scan(window, monkeypatch)
    criterion = _criterion({FIELD_TITLE}, match_all=True, phrase="a title")

    window.library._deselect_tagged(criterion)  # noqa: SLF001
    window._scan._on_finished()  # noqa: SLF001

    assert started == [1]
    assert window._scan._pending is criterion  # noqa: SLF001
    assert "Stopped reading metadata" not in window._status.text()  # noqa: SLF001


def test_removing_the_unscanned_photos_settles_a_waiting_uncheck(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taking the unscanned photos off the list must not leave the pick waiting forever."""
    a = _jpeg(tmp_path / "a.jpg")  # scanned, has a title
    b = _jpeg(tmp_path / "b.jpg")  # the one the scan had not reached
    _add_dir(window, {"a": a, "b": b})
    window._scan._on_done({str(a): {FIELD_TITLE}})  # noqa: SLF001 - only a was read
    monkeypatch.setattr(window._scan, "start", lambda: None)  # noqa: SLF001
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )

    window.library.remove_items([str(b)])

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._scan._pending is None  # noqa: SLF001
    assert "Unchecked 1" in window._status.text()  # noqa: SLF001


def test_deselect_tagged_with_no_photos_nags(window: gui.MainWindow) -> None:
    """With nothing added, the action reports it instead of starting a scan."""
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_select_menu_checks_and_unchecks_all(window: gui.MainWindow, tmp_path: Path) -> None:
    """Uncheck All clears every checkbox (model and rendered tree); Check All restores them."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})

    window.library._set_all_checked(checked=False)  # noqa: SLF001
    assert all(not item.selected for item in window._items.values())  # noqa: SLF001
    assert _check_state(window, a) == Qt.CheckState.Unchecked

    window.library._set_all_checked(checked=True)  # noqa: SLF001
    assert all(item.selected for item in window._items.values())  # noqa: SLF001
    assert _check_state(window, b) == Qt.CheckState.Checked


def test_set_all_checked_with_no_photos_nags(window: gui.MainWindow) -> None:
    """With nothing added, the bulk-select actions report it instead of rebuilding the tree."""
    window.library._set_all_checked(checked=False)  # noqa: SLF001
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_search_narrows_the_tree_to_the_matches(window: gui.MainWindow, tmp_path: Path) -> None:
    """Typing a name leaves the matching photos (under their folders) and hides the rest."""
    first, second = _add_two_shoots(window, tmp_path)
    other = tmp_path / "shoot1" / "sunset.jpg"
    _jpeg(other)
    window.library.add_inputs([other])

    _search(window, "DSC")

    assert set(window._tree._leaf_rows) == {str(first), str(second)}  # noqa: SLF001
    # The folders holding a match survive; nothing else does.
    assert set(window._tree._folder_rows) == {  # noqa: SLF001
        str(tmp_path),
        str(first.parent),
        str(second.parent),
    }
    assert "Showing 2 of 3 photos" in window._status.text()  # noqa: SLF001


def test_search_matches_wildcards_and_clears(window: gui.MainWindow, tmp_path: Path) -> None:
    """A glob filters like the Select menu's patterns do, and emptying the box restores the list."""
    first, second = _add_two_shoots(window, tmp_path)
    edit = tmp_path / "shoot1" / "sunset_edit.jpg"
    _jpeg(edit)
    window.library.add_inputs([edit])

    _search(window, "*_edit.jpg")
    assert set(window._tree._leaf_rows) == {str(edit)}  # noqa: SLF001

    _search(window, "")
    assert set(window._tree._leaf_rows) == {str(first), str(second), str(edit)}  # noqa: SLF001
    assert "Showing" not in window._status.text()  # noqa: SLF001


def _open_folders(window: gui.MainWindow) -> dict[str, bool]:
    """Return whether each folder row of the list is expanded, by its name."""
    rows = window._tree._folder_rows  # noqa: SLF001
    return {Path(folder).name: row.isExpanded() for folder, row in rows.items()}


def test_a_collapsed_folder_stays_collapsed(window: gui.MainWindow, tmp_path: Path) -> None:
    """Check All, a search, and each batch of a folder watch opened every folder again."""
    first, second = _add_two_shoots(window, tmp_path)
    folder = Location(path=first.parent, is_dir=True)
    window._tree.row_for(folder).setExpanded(False)  # noqa: SLF001
    shoots = {tmp_path.name: True, "shoot1": False, "shoot2": True}

    window.library._set_all_checked(checked=True)  # noqa: SLF001
    assert _open_folders(window) == shoots

    _search(window, "DSC")  # its matches would stay out of sight in a collapsed folder
    assert _open_folders(window) == dict.fromkeys(shoots, True)
    _search(window, second.parent.name)  # no name matches, so no folder is drawn
    _search(window, "")
    assert _open_folders(window) == shoots

    window._tree.row_for(folder).setExpanded(True)  # noqa: SLF001
    window.library.add_inputs([_jpeg(first.with_name("new.jpg"))])
    assert _open_folders(window) == dict.fromkeys(shoots, True)


def test_a_collapsed_folder_stays_collapsed_around_the_open_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qt scrolls to the current row, and opens the folders above it to get there."""
    first, _second = _add_two_shoots(window, tmp_path)
    _stub_reads(monkeypatch, keywords=[])
    window.show()
    _select(window, window._tree.leaf_for(first))  # noqa: SLF001
    folder = Location(path=first.parent, is_dir=True)
    window._tree.row_for(folder).setExpanded(False)  # noqa: SLF001

    window.library._set_all_checked(checked=True)  # noqa: SLF001
    QApplication.processEvents()

    assert _open_folders(window)["shoot1"] is False
    assert window._tree.currentItem() is window._tree.leaf_for(first)  # noqa: SLF001


def test_a_folder_added_after_clear_list_starts_open(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Clear List starts over: nothing on screen says why one folder would come back closed."""
    first, _second = _add_two_shoots(window, tmp_path)
    window._tree.row_for(Location(path=first.parent, is_dir=True)).setExpanded(False)  # noqa: SLF001

    window.library.clear()
    window.library.add_inputs([tmp_path])

    assert all(_open_folders(window).values())


def test_a_folder_removed_and_added_again_starts_open(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The list remembered a folder that was gone, and drew it closed when it came back."""
    first, _second = _add_two_shoots(window, tmp_path)
    window._tree.row_for(Location(path=first.parent, is_dir=True)).setExpanded(False)  # noqa: SLF001

    window.library.remove_items([str(first)])
    window.library.add_inputs([first])

    assert all(_open_folders(window).values())


def test_a_collapsed_folder_stays_collapsed_when_a_watch_replaces_its_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The watch takes a replaced photo off the list and adds it again; the user removed nothing."""
    first, _second = _add_two_shoots(window, tmp_path)
    window._tree.row_for(Location(path=first.parent, is_dir=True)).setExpanded(False)  # noqa: SLF001

    assert window.library.drop_replaced([first]) == []
    window.library.add_inputs([first])

    assert _open_folders(window)["shoot1"] is False


def test_search_narrows_the_flat_list_too(window: gui.MainWindow, tmp_path: Path) -> None:
    """The two view modes filter the same way; only the grouping differs."""
    first, second = _add_two_shoots(window, tmp_path)
    other = tmp_path / "shoot1" / "sunset.jpg"
    _jpeg(other)
    window.library.add_inputs([other])
    window.library.view_actions[VIEW_LIST].setChecked(True)

    _search(window, "DSC")

    assert set(window._tree._leaf_rows) == {str(first), str(second)}  # noqa: SLF001
    assert window._tree._folder_rows == {}  # noqa: SLF001


def test_search_hides_photos_without_dropping_them_from_a_run(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The search is a view filter, not a selection.

    A checked photo the box is hiding is still generated, the same way the thumbnail grid's own
    filter never changed what a run picks up. Nothing about the list itself is lost either.
    """
    first, _second = _add_two_shoots(window, tmp_path)
    hidden = tmp_path / "shoot1" / "sunset.jpg"
    _jpeg(hidden)
    window.library.add_inputs([hidden])

    _search(window, "DSC")

    assert str(hidden) not in window._tree._leaf_rows  # noqa: SLF001 - off screen
    assert window._items[str(hidden)].selected is True  # noqa: SLF001 - still checked
    started: list[list[str]] = []
    monkeypatch.setattr(
        RunCoordinator,
        "run_generation",
        lambda _self, items, **_kw: started.append([item.path.name for item in items]),
    )

    window.runs.generate()

    assert sorted(started[0]) == ["DSC_0042.jpg", "DSC_0042.jpg", "sunset.jpg"]
    assert str(first) in window._tree._leaf_rows  # noqa: SLF001


def test_view_button_offers_the_two_layouts_with_tree_active(window: gui.MainWindow) -> None:
    """The quiet view button carries both layouts, exclusive, and starts on the folder tree."""
    labels = [action.text() for action in window.library.view_menu.actions()]
    assert labels == ["View as Tree", "View as List"]
    assert all(action.isCheckable() for action in window.library.view_menu.actions())
    assert window.library.view_actions[VIEW_TREE].isChecked()
    assert window.library.flat_list() is False
    # The button says nothing on its face, so the tooltip has to name the active layout.
    assert "View as Tree" in _unwrapped(window.library.view_button.toolTip())

    window.library.view_actions[VIEW_LIST].setChecked(True)

    # Picking one mode drops the other: the two are one exclusive group.
    assert window.library.view_actions[VIEW_TREE].isChecked() is False
    assert window.library.flat_list() is True
    assert "View as List" in _unwrapped(window.library.view_button.toolTip())


def test_flat_list_toggles_back_to_the_folder_tree(window: gui.MainWindow, tmp_path: Path) -> None:
    """Switching back restores the grouping, and a checkbox changed while flat survives it."""
    first, _second = _add_two_shoots(window, tmp_path)
    window.library.view_actions[VIEW_LIST].setChecked(True)

    leaf = window._tree.leaf_for(first)  # noqa: SLF001
    assert leaf is not None
    leaf.setCheckState(0, Qt.CheckState.Unchecked)
    assert window._items[str(first)].selected is False  # noqa: SLF001

    window.library.view_actions[VIEW_TREE].setChecked(True)

    assert _check_state(window, first) == Qt.CheckState.Unchecked
    # The folder rows are back, and the one holding the unchecked photo says so.
    folder_row = window._tree._folder_rows[str(first.parent)]  # noqa: SLF001
    assert folder_row.checkState(0) == Qt.CheckState.Unchecked


def test_flat_list_keeps_the_open_photo_selected(window: gui.MainWindow, tmp_path: Path) -> None:
    """Flipping the view is not navigation: the photo being reviewed stays open and highlighted."""
    first, _second = _add_two_shoots(window, tmp_path)
    _select(window, window._tree.leaf_for(first))  # noqa: SLF001

    window.library.view_actions[VIEW_LIST].setChecked(True)

    assert window.review.current is not None
    assert window.review.current.path == first
    assert window._tree.currentItem() is window._tree.leaf_for(first)  # noqa: SLF001


def test_flat_list_still_opens_the_enclosing_folder(window: gui.MainWindow, tmp_path: Path) -> None:
    """With no folder rows to click, Go > Enclosing Folder still reaches the thumbnail grid."""
    first, _second = _add_two_shoots(window, tmp_path)
    window.library.view_actions[VIEW_LIST].setChecked(True)
    _select(window, window._tree.leaf_for(first))  # noqa: SLF001

    window.review._go_up()  # noqa: SLF001

    assert window._folder_grid.folder == first.parent  # noqa: SLF001
    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001


def test_flat_list_up_stops_at_the_folder_the_photos_share(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Up climbed past every photo to the drive's root, through grids that showed nothing."""
    first, _second = _add_two_shoots(window, tmp_path)
    window.library.view_actions[VIEW_LIST].setChecked(True)
    _select(window, window._tree.leaf_for(first))  # noqa: SLF001
    window.review._go_up()  # noqa: SLF001 - the shoot's folder
    window.review._go_up()  # noqa: SLF001 - the folder both shoots share
    shared = window._folder_grid.folder  # noqa: SLF001

    window.review._go_up()  # noqa: SLF001

    assert window._folder_grid.folder == shared  # noqa: SLF001 - stayed put
    assert first.is_relative_to(shared)


def test_select_by_file_type_lists_what_is_in_the_list(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """
    Check Only > File Type > dng leaves exactly the RAW files checked.

    The DNG+JPEG folder this exists for: the file-type entries are built when the menu opens, so
    they name the types actually present, with a count each.
    """
    raw = _jpeg(tmp_path / "IMG_0001.dng")  # a real JPEG under a RAW name: only the suffix matters
    photo = _jpeg(tmp_path / "IMG_0001.jpg")
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])

    types = _select_submenu(window, "Check Only").actions()[0].menu()
    types.aboutToShow.emit()
    labels = [action.text() for action in types.actions()]
    assert labels == ["dng (1)", "jpg (1)"]
    next(action for action in types.actions() if action.text() == "dng (1)").trigger()

    assert window._items[str(raw)].selected is True  # noqa: SLF001
    assert window._items[str(photo)].selected is False  # noqa: SLF001
    assert _check_state(window, photo) == Qt.CheckState.Unchecked
    assert "Changed 1 photo (dng)" in window._status.text()  # noqa: SLF001


def test_select_by_status_reuses_the_grid_filters(window: gui.MainWindow, tmp_path: Path) -> None:
    """Uncheck > Status > Failed clears the failures and leaves the rest of the batch checked."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].status = FAILED  # noqa: SLF001

    status = _select_submenu(window, "Uncheck").actions()[1].menu()
    next(action for action in status.actions() if action.text() == "Failed").trigger()

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert "Changed 1 photo (Failed)" in window._status.text()  # noqa: SLF001


def test_select_by_name_pattern_asks_and_remembers_the_pattern(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed pattern unchecks what it matches and comes back prefilled next time."""
    edit = _jpeg(tmp_path / "sunset_edit.jpg")
    keep = _jpeg(tmp_path / "sunset.jpg")
    _add_dir(window, {"edit": edit, "keep": keep})
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("*_edit.jpg", True))

    window.library._select_by_pattern(SELECT_UNCHECK)  # noqa: SLF001

    assert window._items[str(edit)].selected is False  # noqa: SLF001
    assert window._items[str(keep)].selected is True  # noqa: SLF001
    assert window.library._last_name_pattern == "*_edit.jpg"  # noqa: SLF001


def test_select_by_name_pattern_that_matches_nothing_says_so(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A criterion nothing matched reads differently from one that changed nothing."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("IMG", True))

    window.library._select_by_pattern(SELECT_CHECK)  # noqa: SLF001
    assert "No photos match IMG." in window._status.text()  # noqa: SLF001

    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("a.jpg", True))
    window.library._select_by_pattern(SELECT_CHECK)  # noqa: SLF001
    assert "Nothing to change for a.jpg" in window._status.text()  # noqa: SLF001


def test_select_by_pattern_cancelled_changes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dismissing the dialog, or leaving it blank, leaves every checkbox alone."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    for reply in (("a.jpg", False), ("   ", True)):
        monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: reply)  # noqa: B023
        window.library._select_by_pattern(SELECT_UNCHECK)  # noqa: SLF001
        assert window._items[str(a)].selected is True  # noqa: SLF001


def test_select_by_criteria_with_no_photos_nags(window: gui.MainWindow) -> None:
    """Every criterion path reports an empty list rather than acting on nothing."""
    types = _select_submenu(window, "Check").actions()[0].menu()
    types.aboutToShow.emit()
    assert [action.isEnabled() for action in types.actions()] == [False]

    window.library._select_by_pattern(SELECT_CHECK)  # noqa: SLF001
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_apply_skip_file_unchecks_listed_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A skip-list file deselects every photo it names, by bare filename or full path."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    _add_dir(window, {"a": a, "b": b, "c": c})
    skip = tmp_path / "skip.txt"
    skip.write_text(f"a.jpg\n{c}\n", encoding="utf-8")

    window.library._apply_skip_file(skip)  # noqa: SLF001

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert window._items[str(c)].selected is False  # noqa: SLF001
    # The rendered tree must repaint: a and c unchecked, b still checked.
    assert _check_state(window, a) == Qt.CheckState.Unchecked
    assert _check_state(window, b) == Qt.CheckState.Checked
    assert _check_state(window, c) == Qt.CheckState.Unchecked
    assert "Unchecked 2" in window._status.text()  # noqa: SLF001


def test_selecting_a_photo_loads_and_populates(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting a file shows existing metadata and seeds the editable fields."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    window._tree.setCurrentItem(leaf)  # noqa: SLF001 - triggers _on_current_changed

    # The reads run in the background, and nothing can be typed until they land.
    assert not window._detail._title.isEnabled()  # noqa: SLF001
    _drain_open(window)
    assert window._detail._title.isEnabled()  # noqa: SLF001
    assert window._detail._existing_title.text() == "Old Title"  # noqa: SLF001
    assert "Beach" in window._detail._existing_keywords.toPlainText()  # noqa: SLF001
    assert window._detail._title.text() == "Old Title"  # noqa: SLF001
    assert window._detail._keywords.toPlainText() == "Beach"  # noqa: SLF001


def test_hierarchy_preview_updates_from_keywords(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Editing the keywords field refreshes the resulting-hierarchy preview."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._save_options_menu.overwrite_actions[FIELD_KEYWORDS].setChecked(True)  # noqa: SLF001
    window._detail._keywords.setPlainText("Duck<Bird<Animal")  # noqa: SLF001 - triggers textChanged
    assert window._detail._hierarchy.toPlainText() == "Animal\n└─ Bird\n   └─ Duck"  # noqa: SLF001


def test_detail_columns_line_up_row_by_row(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Each row's Existing and New widget share a top edge, which is the point of the two columns.

    The source notes broke this once by being nested in their field's grid cell: the grid then sized
    the row by the read-only box's sizeHint rather than its minimum, stretching the Description row
    and leaving the New box floating in the middle of it.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(
        monkeypatch,
        keywords=["Beach"],
        captions={
            FIELD_TITLE: [CaptionValue("A Title", SOURCE_SIDECAR)],
            FIELD_DESCRIPTION: [
                CaptionValue("A real caption.", SOURCE_SIDECAR),
                CaptionValue("default", SOURCE_IMAGE),
            ],
        },
    )
    _add_dir(window, {"a": img})
    window.resize(1200, 900)
    window.show()
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    QApplication.processEvents()

    rows = (
        (window._detail._existing_title, window._detail._title),  # noqa: SLF001
        (window._detail._existing_description, window._detail._description),  # noqa: SLF001
        (window._detail._existing_keywords, window._detail._keywords),  # noqa: SLF001
    )
    assert [existing.y() for existing, _new in rows] == [new.y() for _existing, new in rows]


def test_detail_pane_hides_the_source_note_for_a_field_no_file_carries(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty note would still cost a line of the pane, so it is hidden instead."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(
        monkeypatch,
        keywords=[],
        captions={FIELD_TITLE: [], FIELD_DESCRIPTION: []},
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    # isHidden, not isVisible: nothing is visible in a window the test never shows, but only an
    # explicit hide sets isHidden.
    assert window._detail._title_source.isHidden()  # noqa: SLF001
    assert window._detail._description_source.isHidden()  # noqa: SLF001


def test_opening_a_photo_seeds_the_new_column_like_the_existing_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo opened without generating starts with its own keywords, chains and all."""
    img = _jpeg(tmp_path / "a.jpg")
    _patch_gui(
        monkeypatch,
        "read_caption_values",
        lambda _p, **_k: {FIELD_TITLE: [], FIELD_DESCRIPTION: []},
    )
    _patch_gui(
        monkeypatch,
        "read_image_context",
        lambda _p, **_kwargs: ImageContext(
            existing_keywords=KeywordSet(
                subject=["Animal", "Bird", "Duck", "Sky"],
                hierarchical=["Animal|Bird|Duck"],
            ),
        ),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    # Both columns render the same way, so they can be read line by line.
    assert window._detail._keywords.toPlainText() == window._detail._existing_keywords.toPlainText()  # noqa: SLF001
    assert window._detail._keywords.toPlainText() == "Duck<Bird<Animal\nSky"  # noqa: SLF001


def test_selecting_shows_metadata_source(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Source field reports where the existing metadata was read from."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _patch_gui(monkeypatch, "read_metadata_sources", lambda _p, **_k: ["XMP sidecar"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    assert window._detail._existing_source.text() == "(from XMP sidecar)"  # noqa: SLF001


def test_removing_the_open_photo_returns_to_the_empty_state(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing the photo being inspected drops back to the placeholder, not a stale form."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - open it -> detail page
    assert window.review._right.currentIndex() == review_controller._PAGE_DETAIL  # noqa: SLF001

    window._tree.setCurrentItem(window._tree.leaf_for(img))  # noqa: SLF001
    window.library._remove_selected()  # noqa: SLF001

    assert window.review.current is None
    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001


@pytest.mark.parametrize(
    ("gone", "then"),
    [("b.jpg", "c.jpg"), ("bc", "d.jpg"), ("e.jpg", "d.jpg")],
    ids=["one", "several", "last"],
)
def test_removing_the_open_photo_opens_the_one_after_it(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gone: str,
    then: str,
) -> None:
    """Delete left no current row, so the next Down arrow started again from the top folder."""
    files = {f"{name}.jpg": _jpeg(tmp_path / f"{name}.jpg") for name in "abcde"}
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, files)
    tree = window._tree  # noqa: SLF001
    picked = [gone] if gone in files else [f"{name}.jpg" for name in gone]
    _select(window, tree.leaf_for(files[picked[0]]))
    for name in picked:
        tree.leaf_for(files[name]).setSelected(True)

    window.library._remove_selected()  # noqa: SLF001
    _drain_open(window)

    assert set(window._items) == {str(files[name]) for name in files if name not in picked}  # noqa: SLF001
    assert window.review.current is window._items[str(files[then])]  # noqa: SLF001
    assert tree.selectedItems() == [tree.leaf_for(files[then])]


@pytest.mark.parametrize(("removed", "then"), [("shoot2", "shoot3"), ("shoot3", "shoot2")])
def test_removing_a_collapsed_folder_opens_the_photo_nearest_to_it(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    removed: str,
    then: str,
) -> None:
    """Qt knows no place for a row that a collapsed folder hides, so the first photo opened."""
    shoots = {photo.parent.name: photo for photo in _add_two_shoots(window, tmp_path)}
    (tmp_path / "shoot3").mkdir()
    shoots["shoot3"] = _jpeg(tmp_path / "shoot3" / "DSC_0042.jpg")
    window.library.add_inputs([shoots["shoot3"]])
    _stub_reads(monkeypatch, keywords=[])
    tree = window._tree  # noqa: SLF001
    _select(window, tree.leaf_for(shoots[removed]))
    folder = shoots[removed].parent
    tree.row_for(Location(path=folder, is_dir=True)).setExpanded(False)

    window.library._remove_rows([(str(folder), True)])  # noqa: SLF001
    _drain_open(window)

    assert window.review.current is window._items[str(shoots[then])]  # noqa: SLF001


def test_a_removal_the_user_did_not_aim_at_a_row_opens_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove Checked, or a Live Photo clip leaving, must not open another photo by itself."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})
    window._items[str(b)].selected = False  # noqa: SLF001
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001

    window.library._remove_by_check(checked=True)  # noqa: SLF001

    assert window.review.current is None


def test_file_failure_surfaces_reason_on_the_open_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed photo records its reason, shows the error banner, and tooltips the tree cell."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - open the photo

    window.runs._on_file_failed(str(img), "model unreachable")  # noqa: SLF001

    item = window._items[str(img)]  # noqa: SLF001
    assert item.status == FAILED
    assert item.error == "model unreachable"
    assert not window._detail._error_banner.isHidden()  # noqa: SLF001
    assert "model unreachable" in window._detail._error_banner.text()  # noqa: SLF001
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.toolTip(2) == "model unreachable"  # Status column


def test_opening_a_healthy_photo_hides_the_error_banner(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The banner only shows for the failed photo; opening a healthy one clears it."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    window.runs._on_file_failed(str(a), "boom")  # noqa: SLF001
    assert not window._detail._error_banner.isHidden()  # noqa: SLF001

    _select(window, window._tree.leaf_for(b))  # noqa: SLF001 - healthy photo
    assert window._detail._error_banner.isHidden()  # noqa: SLF001


def test_open_logs_creates_the_folder_and_reveals_it(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open logs makes sure the folder exists and hands it to the OS file browser."""
    folder = tmp_path / "logs"
    _patch_gui(monkeypatch, "LOG_FOLDER", folder)
    opened: list[str] = []
    _patch_gui(
        monkeypatch,
        "QDesktopServices",
        SimpleNamespace(openUrl=lambda url: opened.append(url.toLocalFile()) or True),
    )
    open_logs(window._count)  # noqa: SLF001
    assert folder.is_dir()
    assert opened == [str(folder)]


def test_reveal_falls_back_to_the_folder_when_the_browser_will_not_start(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file browser that fails to spawn opens the folder instead of crashing the window."""
    photo = _jpeg(tmp_path / "a.jpg")
    opened: list[str] = []
    _patch_gui(
        monkeypatch,
        "QDesktopServices",
        SimpleNamespace(openUrl=lambda url: opened.append(url.toLocalFile()) or True),
    )
    _patch_gui(monkeypatch, "reveal_command", lambda _path, _platform: ["/bin/nope"])
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _raise_oserror,
    )

    window.library._reveal(photo)  # noqa: SLF001

    assert opened == [str(tmp_path)]


def test_selecting_a_folder_shows_the_thumbnail_grid(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting a folder switches the right pane to a grid of its photos."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    grid = window._folder_grid  # noqa: SLF001
    monkeypatch.setattr(grid, "_start_thumbs", lambda _paths: None)  # no background thread
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - the folder node

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001
    assert window._folder_grid._list.count() == 2  # noqa: SLF001, PLR2004 - two photos in the folder


def test_clicking_a_thumbnail_opens_the_detail(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Activating a grid item selects that photo and shows its detail page."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    grid_item = window._folder_grid._list.item(0)  # noqa: SLF001

    window._folder_grid._on_thumb_activated(grid_item)  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_DETAIL  # noqa: SLF001
    assert window.review.current is window._items[str(a)]  # noqa: SLF001


def test_a_thumbnail_the_search_hides_in_the_list_still_opens(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grid shows every photo of the folder; one the search hid from the list did nothing."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _search(window, "a.jpg")
    assert window._tree.leaf_for(b) is None  # noqa: SLF001

    window.review._on_grid_photo_activated(str(b))  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_DETAIL  # noqa: SLF001
    assert window.review.current is window._items[str(b)]  # noqa: SLF001


def test_a_thumbnail_for_a_removed_photo_is_dropped(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A detached job outlives the list it was started for; its late results are not cached."""
    a = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": _jpeg(tmp_path / "b.jpg")})
    window.library.remove_items([str(a)])

    window._folder_grid._on_thumb_ready(str(a), a.read_bytes())  # noqa: SLF001

    assert str(a) not in window._folder_grid._thumbs  # noqa: SLF001


def test_a_full_thumbnail_cache_never_costs_the_open_grid_its_images(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the cap, a photo's next repaint drew the grey placeholder, and nothing decoded it."""
    monkeypatch.setattr(folder_grid, "_MAX_THUMB_CACHE", 2)
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    photos = [_jpeg(tmp_path / "one" / f"{name}.jpg") for name in ("a", "b", "c")]
    other = _jpeg(tmp_path / "two" / "d.jpg")
    grid = window._folder_grid  # noqa: SLF001
    asked: list[list[Path]] = []
    monkeypatch.setattr(grid, "_start_thumbs", asked.append)
    window.library.add_inputs([*photos, other])

    grid.show_folder(tmp_path / "one")
    for path in photos:
        grid._on_thumb_ready(str(path), path.read_bytes())  # noqa: SLF001
    grid.refresh(window._items[str(photos[0])])  # noqa: SLF001

    icon = grid._cells[str(photos[0])].icon()  # noqa: SLF001
    assert icon.pixmap(8, 8).toImage().pixelColor(4, 4).red() > 200  # noqa: PLR2004 - a red photo

    # Another folder brings the cache back under its cap, the oldest thumbnails first.
    grid.show_folder(tmp_path / "two")
    asked.clear()
    grid.show_folder(tmp_path / "one")
    assert asked == [[photos[1]]]  # the first photo was used last, by its refresh


def test_opening_a_photo_decodes_its_preview_in_the_background(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pane says it is loading, then draws the preview once the decode lands."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})

    window.review.show_item(window._items[str(a)])  # noqa: SLF001

    assert window._detail.preview.text() == "Loading preview..."  # noqa: SLF001
    _drain_preview(window)
    assert window._detail.preview.pixmap() is not None  # noqa: SLF001
    assert not window._detail.preview.pixmap().isNull()  # noqa: SLF001
    assert str(a) in window._detail.preview._cache  # noqa: SLF001


def test_the_scan_marks_the_photos_with_a_sidecar(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Looked for as the list was drawn, 3000 sidecars on a slow share froze the window."""
    bare, tagged = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    (tmp_path / "b.xmp").write_text("<x/>", encoding="utf-8")
    _open_grid(window, tmp_path, monkeypatch)
    grid = window._folder_grid  # noqa: SLF001
    grid._sort_combo.setCurrentIndex(grid._sort_combo.findData(SORT_TYPE))  # noqa: SLF001
    grid._sort_dir.setChecked(True)  # noqa: SLF001 - descending
    window._tree.sortByColumn(COL_TYPE, Qt.SortOrder.DescendingOrder)  # noqa: SLF001

    def types() -> list[str]:
        return [window._tree.leaf_for(path).text(COL_TYPE) for path in (bare, tagged)]  # noqa: SLF001

    assert types() == ["jpg", "jpg"]  # nothing looked at the disk yet

    window._scan._on_sidecars({str(bare): False, str(tagged): True})  # noqa: SLF001

    assert types() == ["jpg", "jpg+xmp"]
    assert "sidecar" in grid._cells[str(tagged)].toolTip()  # noqa: SLF001
    assert _leaf_order(window) == ["b.jpg", "a.jpg"]
    assert _grid_order(window) == ["b.jpg", "a.jpg"]


def test_a_grid_sorted_by_tagged_follows_the_metadata_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grid kept the order from before the scan, unlike one sorted by Type."""
    tagged, bare = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _open_grid(window, tmp_path, monkeypatch)
    grid = window._folder_grid  # noqa: SLF001
    grid._sort_combo.setCurrentIndex(grid._sort_combo.findData(SORT_TAGGED))  # noqa: SLF001
    grid._sort_dir.setChecked(True)  # noqa: SLF001 - descending
    assert _grid_order(window) == ["b.jpg", "a.jpg"]

    window._scan._on_done({str(bare): set(), str(tagged): {FIELD_TITLE}})  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg", "b.jpg"]


def test_a_scan_that_looked_before_a_save_keeps_the_sidecar_it_made(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The scan reports late: the photo had no sidecar when it looked, and has one now."""
    photo = _jpeg(tmp_path / "a.jpg")
    window.library.add_inputs([photo])
    window._items[str(photo)].has_sidecar = True  # noqa: SLF001 - what the save noted

    window._scan._on_sidecars({str(photo): False})  # noqa: SLF001

    assert window._items[str(photo)].has_sidecar  # noqa: SLF001


def test_a_late_preview_is_not_drawn_over_the_photo_on_show(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A preview that lands after the user moved on is kept, but not drawn; one removed is not."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})
    monkeypatch.setattr(window._detail.preview, "_start", lambda _path: None)  # noqa: SLF001
    window.review.show_item(window._items[str(b)])  # noqa: SLF001

    window._detail.preview._on_ready(str(a), a.read_bytes())  # noqa: SLF001

    assert window._detail.preview.text() == "Loading preview..."  # noqa: SLF001
    assert str(a) in window._detail.preview._cache  # noqa: SLF001
    window._detail.preview._decoding = str(b)  # noqa: SLF001 - as if b were decoding
    window.library.remove_items([str(b)])
    window._detail.preview._on_ready(str(b), b.read_bytes())  # noqa: SLF001
    assert str(b) not in window._detail.preview._cache  # noqa: SLF001


def test_browsing_fast_decodes_one_preview_at_a_time(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo opened while a decode runs waits for it, and the photos skipped are never decoded."""
    a, b, c = (_jpeg(tmp_path / f"{name}.jpg") for name in "abc")
    decoding = threading.Event()
    release = threading.Event()
    decoded: list[str] = []
    real_prepare = image_io.prepare_image_for_agent

    def slow_decode(path: Path, *_args: object, **kwargs: object) -> object:
        decoded.append(path.name)
        if path == a:
            decoding.set()
            release.wait(10.0)
        return real_prepare(path, **kwargs)

    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b, "c": c})
    _patch_gui(monkeypatch, "prepare_image_for_agent", slow_decode)
    window.review.show_item(window._items[str(a)])  # noqa: SLF001
    assert decoding.wait(5.0), "the worker never reached the decode"
    window.review.show_item(window._items[str(b)])  # noqa: SLF001
    window.review.show_item(window._items[str(c)])  # noqa: SLF001

    release.set()
    _drain_preview(window)
    _drain_preview(window)  # the decode of c, started when a's ended

    assert decoded == ["a.jpg", "c.jpg"]
    assert not window._detail.preview.pixmap().isNull()  # noqa: SLF001


def test_stopping_thumbnails_does_not_block_on_a_slow_decode(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Navigation must not wait out the decode in flight.

    The worker only checks its stop flag between photos, so _stop_thumbs detaches rather than
    blocking the UI thread for however long one photo takes.
    """
    decoding = threading.Event()
    release = threading.Event()

    def slow_decode(*_args: object, **_kwargs: object) -> SimpleNamespace:
        decoding.set()
        release.wait(10.0)
        return SimpleNamespace(data=b"")

    _patch_gui(monkeypatch, "prepare_image_for_agent", slow_decode)
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - opens the grid, starts the job
    assert window._folder_grid._thumbs_job.thread is not None  # noqa: SLF001
    detached = window._folder_grid._thumbs_job.thread  # noqa: SLF001
    # The stop flag is only read between photos, so the freeze needs a decode already running.
    assert decoding.wait(5.0), "the worker never reached the decode"

    started = time.monotonic()
    try:
        window._folder_grid.stop_thumbs()  # noqa: SLF001
        elapsed = time.monotonic() - started
        assert elapsed < _STOP_THUMBS_BUDGET_S, f"_stop_thumbs blocked for {elapsed:.1f}s"
        assert window._folder_grid._thumbs_job.thread is None  # noqa: SLF001
    finally:
        release.set()
        detached.wait(5000)


@pytest.mark.parametrize("left", [[], ["z.jpg"]], ids=["all removed", "one left"])
def test_removing_the_photos_of_the_open_grid_stops_their_thumbnails(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    left: list[str],
) -> None:
    """A folder of RAW files went on decoding until another folder opened."""
    decoding, release = threading.Event(), threading.Event()
    decoded: list[str] = []

    def slow_decode(path: Path, **_kwargs: object) -> SimpleNamespace:
        decoded.append(path.name)
        decoding.set()
        release.wait(10.0)
        return SimpleNamespace(data=b"")

    _patch_gui(monkeypatch, "prepare_image_for_agent", slow_decode)
    names = ["a.jpg", "b.jpg", *left]
    files = {name: _jpeg(tmp_path / name) for name in names}
    _add_dir(window, files)
    grid = window._folder_grid  # noqa: SLF001
    for name in left:  # its thumbnail is there, so nothing is left to decode after the removal
        grid._on_thumb_ready(str(files[name]), files[name].read_bytes())  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - opens the grid, starts the job
    thread = grid._thumbs_job.thread  # noqa: SLF001
    try:
        assert decoding.wait(5.0), "the worker never reached the decode"
        window.library.remove_items([str(files["a.jpg"]), str(files["b.jpg"])])
        assert grid._thumbs_job.thread is None  # noqa: SLF001
    finally:
        release.set()
        thread.wait(5000)

    assert decoded == ["a.jpg"]
    assert _grid_order(window) == left


def test_grid_sorts_by_name_by_default(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A freshly shown grid orders thumbnails by name, not the order they were added."""
    files = {name: _jpeg(tmp_path / f"{name}.jpg") for name in ("c", "a", "b")}
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, files)

    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    assert _grid_order(window) == ["a.jpg", "b.jpg", "c.jpg"]


def test_grid_sort_direction_toggle_reverses_order(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flipping the direction toggle re-sorts the visible grid from A-Z to Z-A in place."""
    files = {name: _jpeg(tmp_path / f"{name}.jpg") for name in ("c", "a", "b")}
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, files)
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    window._folder_grid._sort_dir.setChecked(True)  # noqa: SLF001 - ascending -> descending

    assert _grid_order(window) == ["c.jpg", "b.jpg", "a.jpg"]


def test_grid_sort_by_status_uses_lifecycle_rank(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choosing the Status sort orders thumbnails by lifecycle, mirroring the tree's Status sort."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b, "c": c})
    window._items[str(a)].status = FAILED  # noqa: SLF001
    window._items[str(b)].status = PENDING  # noqa: SLF001
    window._items[str(c)].status = READY  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    combo = window._folder_grid._sort_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(SORT_STATUS))

    # Ascending lifecycle: pending(b) < ready(c) < failed(a), not the alphabetical file order.
    assert _grid_order(window) == ["b.jpg", "c.jpg", "a.jpg"]


def test_grid_sort_survives_navigating_between_folders(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chosen sort persists as the user moves between folders within a session."""
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    _jpeg(tmp_path / "one" / "b.jpg")
    _jpeg(tmp_path / "one" / "a.jpg")
    _jpeg(tmp_path / "two" / "d.jpg")
    _jpeg(tmp_path / "two" / "c.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    window.library.extensions.setText("jpg")
    window.library.add_inputs([tmp_path])
    _select(window, window._tree.topLevelItem(0).child(0))  # noqa: SLF001 - first subfolder
    window._folder_grid._sort_dir.setChecked(True)  # noqa: SLF001 - descending

    _select(window, window._tree.topLevelItem(0).child(1))  # noqa: SLF001 - second subfolder

    assert _grid_order(window) == ["d.jpg", "c.jpg"]


def test_grid_filter_shows_only_matching_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Show filter hides photos not in the chosen state, leaving the rest in the list."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b, "c": c})
    window._items[str(a)].status = SAVED  # noqa: SLF001
    window._items[str(b)].status = SAVED  # noqa: SLF001
    window._items[str(c)].status = FAILED  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_SAVED))

    assert _grid_order(window) == ["a.jpg", "b.jpg"]
    assert len(window._items) == 3  # noqa: SLF001, PLR2004 - filtered from the grid, not removed


def test_grid_filter_follows_a_status_change(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo saved under the Saved filter stayed out of the grid until the filter was reset."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].status = SAVED  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_SAVED))
    assert _grid_order(window) == ["a.jpg"]

    item = window._items[str(b)]  # noqa: SLF001
    item.status = SAVED
    window.refresh_status_cell(item)
    assert window.review._grid_refilter_timer.isActive()  # noqa: SLF001 - once, after the whole run
    window.review._grid_refilter_timer.timeout.emit()  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg", "b.jpg"]


def test_a_grid_of_the_selected_photos_follows_the_checks_made_in_the_list(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grid kept the old set, so the user reviewed the wrong photos before Save Selected."""
    files = _open_grid(window, tmp_path, monkeypatch, ("a.jpg", "b.jpg", "c.jpg"))
    items = window._items  # noqa: SLF001
    tree = window._tree  # noqa: SLF001
    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_SELECTED))

    tree.leaf_for(files["a.jpg"]).setCheckState(0, Qt.CheckState.Unchecked)
    assert _grid_order(window) == ["b.jpg", "c.jpg"]
    window.library.set_items_checked([items[str(files["b.jpg"])]], checked=False)
    assert _grid_order(window) == ["c.jpg"]
    window.library._check_only_items([items[str(files["a.jpg"])]])  # noqa: SLF001
    assert _grid_order(window) == ["a.jpg"]
    window.library._set_all_checked(checked=True)  # noqa: SLF001
    assert _grid_order(window) == ["a.jpg", "b.jpg", "c.jpg"]
    window.library._set_all_checked(checked=False)  # noqa: SLF001
    assert _grid_order(window) == []


def test_a_thumbnail_unchecked_in_the_grid_of_the_selected_photos_stays(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gone at once, it would leave another photo under the cursor for the next click."""
    files = _open_grid(window, tmp_path, monkeypatch)
    grid = window._folder_grid  # noqa: SLF001
    grid._filter_combo.setCurrentIndex(grid._filter_combo.findData(FILTER_SELECTED))  # noqa: SLF001

    grid._cells[str(files["a.jpg"])].setCheckState(Qt.CheckState.Unchecked)  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg", "b.jpg"]


def test_grid_filter_status_message_reports_hidden_count(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a filter active, the status bar shows how many of the folder's photos are visible."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].status = FAILED  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_FAILED))

    text = window._status.text()  # noqa: SLF001
    assert "1" in text
    assert "2" in text


def test_grid_filter_untagged_refreshes_after_metadata_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Untagged filter re-evaluates when the background scan reports, not just at build time."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_UNTAGGED))
    # Nothing is scanned yet (known_fields is None), so no photo is hidden or shown as untagged.
    assert _grid_order(window) == []

    window._scan._on_done({str(a): set(), str(b): {FIELD_TITLE}})  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg"]  # only the scanned-empty photo


def test_grid_combos_are_sized_to_their_widest_label(window: gui.MainWindow) -> None:
    """Both grid combos reserve room for their longest entry so no label is clipped."""
    for combo in (window._folder_grid._filter_combo, window._folder_grid._sort_combo):  # noqa: SLF001
        widest = max(len(combo.itemText(i)) for i in range(combo.count()))
        assert combo.minimumContentsLength() == widest


def test_back_returns_from_a_photo_to_the_grid_it_was_opened_from(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Grid -> thumbnail -> Back lands on the grid again, with the folder row selected."""
    files = _open_grid(window, tmp_path, monkeypatch)

    window._folder_grid._on_thumb_activated(window._folder_grid._cells[str(files["a.jpg"])])  # noqa: SLF001
    assert window.review._right.currentIndex() == review_controller._PAGE_DETAIL  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001
    assert window._folder_grid.folder == tmp_path  # noqa: SLF001
    current = window._tree.currentItem()  # noqa: SLF001
    assert current is not None
    assert current.data(0, PATH_ROLE) == str(tmp_path)


def test_back_and_forward_walk_between_two_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back returns to the photo seen before this one, and Forward comes back to it."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001
    _select(window, window._tree.leaf_for(files["b.jpg"]))  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001
    assert window.review.current is window._items[str(files["a.jpg"])]  # noqa: SLF001

    window.review._go_forward()  # noqa: SLF001
    assert window.review.current is window._items[str(files["b.jpg"])]  # noqa: SLF001


def test_back_keeps_the_edits_typed_before_leaving(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stepping back commits the open photo's fields, like any other navigation."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001
    _select(window, window._tree.leaf_for(files["b.jpg"]))  # noqa: SLF001
    window._detail._hint.setText("the second frame")  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert window._items[str(files["b.jpg"])].hint == "the second frame"  # noqa: SLF001


def test_nav_arrows_are_disabled_until_there_is_somewhere_to_go(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both arrows start gray, Back arms on the second place, Forward only after a Back."""
    assert not window.review._back_button.isEnabled()  # noqa: SLF001
    assert not window.review._forward_button.isEnabled()  # noqa: SLF001

    files = _open_grid(window, tmp_path, monkeypatch)
    assert not window.review._back_button.isEnabled()  # noqa: SLF001 - the grid is the first place

    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001
    assert window.review._back_button.isEnabled()  # noqa: SLF001
    assert not window.review._forward_button.isEnabled()  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001
    assert window.review._forward_button.isEnabled()  # noqa: SLF001


def test_nav_arrows_name_their_target_and_the_crumb_says_where_you_are(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hints name the place they lead to, so the arrows are not two mystery buttons."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001

    assert tmp_path.name in window.review._back_button.toolTip()  # noqa: SLF001
    assert "a.jpg" in window.review._crumb.text()  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert "a.jpg" in window.review._forward_button.toolTip()  # noqa: SLF001
    assert window.review._crumb.text() == tmp_path.name  # noqa: SLF001


def test_back_skips_a_photo_that_left_the_list(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing a photo takes it out of the trail, so Back never opens a dead row."""
    files = _open_grid(window, tmp_path, monkeypatch, names=("a.jpg", "b.jpg", "c.jpg"))
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        _select(window, window._tree.leaf_for(files[name]))  # noqa: SLF001

    window.library.remove_items([str(files["b.jpg"])])
    window.review._go_back()  # noqa: SLF001

    assert window.review.current is window._items[str(files["a.jpg"])]  # noqa: SLF001


def test_removing_the_open_photo_leaves_back_pointing_at_it_no_more(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pane empties, and Back returns to the grid rather than the removed photo."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001

    window.library.remove_items([str(files["a.jpg"])])
    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001


def test_back_on_an_empty_trail_does_nothing(window: gui.MainWindow) -> None:
    """The keyboard shortcut still fires when there is nothing behind; it must be a no-op."""
    window.review._go_back()  # noqa: SLF001
    window.review._go_forward()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001


def test_enclosing_folder_opens_the_grid_of_the_open_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo picked straight from the tree can still jump up to its contact sheet."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001

    window.review._go_up()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001
    assert window._folder_grid.folder == tmp_path  # noqa: SLF001


def test_enclosing_folder_at_the_top_says_so(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The top folder has nothing above it in the list, and the status bar explains that."""
    _open_grid(window, tmp_path, monkeypatch)

    window.review._go_up()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001 - stayed put
    assert window._status.text() != ""  # noqa: SLF001


def test_enclosing_folder_with_nothing_open_is_a_no_op(window: gui.MainWindow) -> None:
    """Nothing is open, so there is no enclosing folder to show."""
    window.review._go_up()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001


def test_go_menu_holds_the_navigation_actions(window: gui.MainWindow) -> None:
    """The three moves are in the menu bar, which is also what arms their shortcuts."""
    actions = [action for action in window._menus.go.actions() if not action.isSeparator()]  # noqa: SLF001
    assert actions == [
        window.review.back_action,
        window.review.forward_action,
        window.review.up_action,
    ]
    assert all(not action.shortcut().isEmpty() for action in actions)


def test_an_unreadable_photo_is_read_once_per_opening(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It stays unloaded, but the window does not read it again and again while it is open."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    reads: list[Path] = []

    def unreadable(path: Path, **_kwargs: object) -> ImageContext:
        reads.append(path)
        msg = "bad file"
        raise MetadataReadError(msg)

    _patch_gui(monkeypatch, "read_image_context", unreadable)
    _add_dir(window, {"a": img})

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert reads == [img]
    assert window._items[str(img)].metadata_unreadable  # noqa: SLF001
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001


@pytest.mark.parametrize("generated", [False, True], ids=["new", "generated"])
def test_an_unreadable_photo_keeps_its_follow_up_reads_open(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    generated: bool,
) -> None:
    """
    Empty answers from a file that could not be read must not count as read for good.

    A photo generated before it was opened passed for one with no title of its own, and a save that
    cleared the title then said it was gone.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def unreadable(_path: Path, **_kwargs: object) -> ImageContext:
        msg = "share gone"
        raise MetadataReadError(msg)

    _patch_gui(monkeypatch, "read_image_context", unreadable)
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    # Generating reads the existing metadata too, strictly, so the photo counts as loaded.
    item.loaded = generated

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert item.metadata_unreadable is not generated
    assert not item.caption_sources_read
    assert not item.field_sources_read
    assert not item.sources_read


def test_a_read_that_crashes_still_ends_the_reading_state(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ExifTool's own errors were caught: any other one left the photo reading for good."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def crash(_path: Path, **_kwargs: object) -> ImageContext:
        msg = "a bug"
        raise RuntimeError(msg)

    _patch_gui(monkeypatch, "read_image_context", crash)
    _add_dir(window, {"a": img})

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert not window._detail.reading  # noqa: SLF001
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001


@pytest.mark.parametrize(
    ("configured", "checked"),
    [("pt-br", "pt_BR"), ("pt_BR.UTF-8", "pt_BR"), ("xx", "auto"), ("auto", "auto")],
)
def test_the_language_menu_checks_the_language_in_effect(
    window: gui.MainWindow,
    tmp_path: Path,
    configured: str,
    checked: str,
) -> None:
    """A code spelled another way, or one no catalog serves, left no entry checked."""
    from photo_tagger.gui.settings_menu import SettingsMenu  # noqa: PLC0415

    menu = SettingsMenu(
        window,
        raw_config={"interface_language": configured},
        defaults=window._defaults,  # noqa: SLF001
        cache_file=tmp_path / "cache.db",
    )

    assert [a.data() for a in menu._language_group.actions() if a.isChecked()] == [checked]  # noqa: SLF001


def test_output_language_custom_value_gets_its_own_checked_entry(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    A language typed via Other...

    joins the menu as a new checked entry above Other.
    """
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))

    window._settings_menu.set_output_language("Swahili")  # noqa: SLF001

    action = window._settings_menu._output_language_actions["Swahili"]  # noqa: SLF001
    assert action.isChecked()
    menu_actions = window._settings_menu._output_language_menu.actions()  # noqa: SLF001
    assert action in menu_actions
    assert menu_actions.index(action) < len(menu_actions) - 1  # above the Other... row
    assert 'output_language = "Swahili"' in target.read_text(encoding="utf-8")


def test_details_disclosure_expands_and_collapses(window: gui.MainWindow) -> None:
    """The keyword-change details start collapsed and follow the disclosure toggle."""
    assert window._detail._details_panel.isHidden()  # noqa: SLF001
    window._detail._details_toggle.setChecked(True)  # noqa: SLF001
    assert not window._detail._details_panel.isHidden()  # noqa: SLF001
    assert window._detail._details_toggle.arrowType() == Qt.ArrowType.DownArrow  # noqa: SLF001
    window._detail._details_toggle.setChecked(False)  # noqa: SLF001
    assert window._detail._details_panel.isHidden()  # noqa: SLF001
    assert window._detail._details_toggle.arrowType() == Qt.ArrowType.RightArrow  # noqa: SLF001


def test_details_toggle_summarizes_keyword_changes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The collapsed disclosure still shows how many keywords a save would add or remove."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    window._detail._keywords.setPlainText("Beach\nEagle")  # noqa: SLF001 - one new keyword
    assert "+1" in window._detail._details_toggle.text()  # noqa: SLF001

    window._detail._keywords.setPlainText("Beach")  # noqa: SLF001 - back to the existing set
    assert "no change" in window._detail._details_toggle.text()  # noqa: SLF001


def test_grid_thumbnails_share_the_context_menu(window: gui.MainWindow) -> None:
    """The folder grid asks for the same custom context menu as the tree."""
    policy = window._folder_grid._list.contextMenuPolicy()  # noqa: SLF001
    assert policy == Qt.ContextMenuPolicy.CustomContextMenu


def test_enter_on_a_thumbnail_opens_it_and_icon_buttons_have_names(
    window: gui.MainWindow,
) -> None:
    """Enter on a focused thumbnail did nothing, and screen readers met nameless icons."""
    from PySide6.QtWidgets import QListWidgetItem  # noqa: PLC0415

    grid = window._folder_grid  # noqa: SLF001
    opened: list[str] = []
    grid.photo_activated.connect(opened.append)
    cell = QListWidgetItem("a.jpg")
    cell.setData(PATH_ROLE, "/a.jpg")
    grid._list.addItem(cell)  # noqa: SLF001
    grid._list.itemActivated.emit(cell)  # noqa: SLF001
    assert opened == ["/a.jpg"]

    # The key itself, not the signal: on macOS Return never becomes itemActivated.
    grid._list.setCurrentItem(cell)  # noqa: SLF001
    grid.show()
    grid._list.setFocus()  # noqa: SLF001
    QTest.keyClick(grid._list, Qt.Key.Key_Return)  # noqa: SLF001
    assert opened[-1] == "/a.jpg"
    assert len(opened) >= 2  # noqa: PLR2004 - the signal above, then the key
    assert grid._sort_dir.accessibleName()  # noqa: SLF001

    assert window.review._back_button.accessibleName() == "Back"  # noqa: SLF001
    assert window.review._forward_button.accessibleName() == "Forward"  # noqa: SLF001
    assert window.library.view_button.accessibleName()


def test_grid_checkbox_unchecks_photo_and_tree(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking a thumbnail deselects the photo and repaints its tree row."""
    a = _jpeg(tmp_path / "a.jpg")
    _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    grid_item = window._folder_grid._cells[str(a)]  # noqa: SLF001
    assert grid_item.checkState() == Qt.CheckState.Checked
    grid_item.setCheckState(Qt.CheckState.Unchecked)  # fires itemChanged

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert _check_state(window, a) == Qt.CheckState.Unchecked
    # The parent folder is now partially checked.
    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    assert top.checkState(0) == Qt.CheckState.PartiallyChecked


def test_tree_uncheck_reflects_in_grid_checkboxes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking the folder in the tree unchecks every visible thumbnail."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    top.setCheckState(0, Qt.CheckState.Unchecked)

    states = {item.checkState() for item in window._folder_grid._cells.values()}  # noqa: SLF001
    assert states == {Qt.CheckState.Unchecked}


def test_grid_checkbox_click_does_not_open_the_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggling a thumbnail checkbox swallows the click; a later plain click still opens."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": img})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    grid_item = window._folder_grid._cells[str(img)]  # noqa: SLF001

    grid_item.setCheckState(Qt.CheckState.Unchecked)  # the toggle half of the click
    window._folder_grid._on_thumb_activated(grid_item)  # noqa: SLF001 - the click half

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001 - stayed in the grid

    window._folder_grid._on_thumb_activated(grid_item)  # noqa: SLF001 - a later plain click
    assert window.review._right.currentIndex() == review_controller._PAGE_DETAIL  # noqa: SLF001


def test_modifier_click_on_thumbnail_keeps_the_grid(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shift/cmd click is building a selection, so it must not navigate away."""
    img = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _patch_gui(monkeypatch, "selection_modifiers_active", lambda: True)
    _add_dir(window, {"a": img})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    window._folder_grid._on_thumb_activated(window._folder_grid._cells[str(img)])  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001


def test_bulk_context_menu_checks_unchecks_and_removes(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Right-clicking inside a multi-selection offers bulk check/uncheck/remove."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    _add_dir(window, {"a": a, "b": b, "c": c})
    for path in (a, b):
        leaf = window._tree.leaf_for(path)  # noqa: SLF001
        assert leaf is not None
        leaf.setSelected(True)

    leaf_a = window._tree.leaf_for(a)  # noqa: SLF001
    menu = window.library._build_tree_context_menu(leaf_a)  # noqa: SLF001
    assert menu is not None
    actions = {action.text(): action for action in menu.actions() if action.text()}
    assert "Uncheck 2 Photos" in actions
    assert "Check 2 Photos" in actions

    actions["Uncheck 2 Photos"].trigger()
    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is False  # noqa: SLF001
    assert window._items[str(c)].selected is True  # noqa: SLF001 - not in the selection
    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    assert top.checkState(0) == Qt.CheckState.PartiallyChecked

    actions["Remove From List"].trigger()
    assert str(a) not in window._items  # noqa: SLF001
    assert str(b) not in window._items  # noqa: SLF001
    assert str(c) in window._items  # noqa: SLF001
    assert window._usage.features["remove"] == 1  # noqa: SLF001


@pytest.mark.parametrize(
    ("entry", "sub_state"),
    [
        ("Uncheck 3 Photos", Qt.CheckState.Unchecked),
        ("Check Only 3 Photos", Qt.CheckState.Checked),
    ],
)
def test_a_bulk_check_derives_each_folder_once(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    sub_state: Qt.CheckState,
) -> None:
    """Derived again for each photo, a folder of 3000 photos froze the window for 3 s."""
    sub = tmp_path / "sub"
    sub.mkdir()
    keep = _jpeg(tmp_path / "keep.jpg")
    picked = [_jpeg(sub / f"{name}.jpg") for name in "abc"]
    window.library.add_inputs([keep, *picked])
    tree = window._tree  # noqa: SLF001
    for path in picked:
        tree.leaf_for(path).setSelected(True)
    menu = window.library._build_tree_context_menu(tree.leaf_for(picked[0]))  # noqa: SLF001
    derived: list[str] = []
    derive = tree._sync_folder_check  # noqa: SLF001

    def count(row: QTreeWidgetItem) -> None:
        derived.append(row.data(0, PATH_ROLE))
        derive(row)

    monkeypatch.setattr(tree, "_sync_folder_check", count)

    next(action for action in menu.actions() if action.text() == entry).trigger()

    assert derived == [str(sub), str(tmp_path)]  # the parent reads what its subfolder became
    rows = [tree.row_for(Location(path=folder, is_dir=True)) for folder in (tmp_path, sub)]
    assert [row.checkState(0) for row in rows] == [Qt.CheckState.PartiallyChecked, sub_state]


def test_the_context_menu_remove_drops_a_folder_and_counts_the_use(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Remove From List on a folder row takes its photos off and counts as a Remove, like Delete."""
    (tmp_path / "shoot").mkdir()
    keep = _jpeg(tmp_path / "keep.jpg")
    gone = _jpeg(tmp_path / "shoot" / "a.jpg")
    also_gone = _jpeg(tmp_path / "shoot" / "b.jpg")
    window.library.add_inputs([keep, gone, also_gone])
    row = window._tree.row_for(Location(path=tmp_path / "shoot", is_dir=True))  # noqa: SLF001
    assert row is not None

    menu = window.library._build_tree_context_menu(row)  # noqa: SLF001
    assert menu is not None
    actions = {action.text(): action for action in menu.actions() if action.text()}
    actions["Remove From List"].trigger()

    assert list(window._items) == [str(keep)]  # noqa: SLF001
    assert window._usage.features["remove"] == 1  # noqa: SLF001


def test_select_menu_inverts_the_checkboxes(window: gui.MainWindow, tmp_path: Path) -> None:
    """Invert Checked flips every checkbox, model and rendered tree alike."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].selected = False  # noqa: SLF001
    texts = [action.text() for action in window.library.select_menu.actions()]
    assert "Invert Checked" in texts

    window.library._invert_checked()  # noqa: SLF001

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert window._items[str(b)].selected is False  # noqa: SLF001
    assert _check_state(window, a) == Qt.CheckState.Checked
    assert _check_state(window, b) == Qt.CheckState.Unchecked


def test_remove_selected_drops_every_selected_row(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Delete acts on the whole selection, not only the current row."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    _add_dir(window, {"a": a, "b": b, "c": c})
    for path in (a, c):
        leaf = window._tree.leaf_for(path)  # noqa: SLF001
        assert leaf is not None
        leaf.setSelected(True)

    window.library._remove_selected()  # noqa: SLF001

    assert sorted(window._items) == [str(b)]  # noqa: SLF001


def _show_active(window: gui.MainWindow) -> None:
    """Put the window on screen as the active one, without which no widget has the focus."""
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)


def _press_remove(window: gui.MainWindow) -> None:
    """Click the Remove button with the mouse, which leaves the focus on the list in use."""
    button = next(b for b in window.library.findChildren(QToolButton) if b.text() == "Remove")
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=QPoint(5, button.height() // 2))


def _press_remove_after_a_search_click(window: gui.MainWindow) -> None:
    """Click in the search field, which takes the focus off the list in use, and then Remove."""
    QTest.mouseClick(window.library.search, Qt.MouseButton.LeftButton)
    _press_remove(window)


def _press_delete(window: gui.MainWindow) -> None:
    """Press Delete in the widget that has the focus."""
    QTest.keyClick(window.focusWidget(), Qt.Key.Key_Delete)


@pytest.mark.parametrize(
    "remove",
    [_press_remove, _press_remove_after_a_search_click, _press_delete],
)
def test_remove_takes_the_thumbnails_selected_in_the_grid(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remove: Callable[[gui.MainWindow], None],
) -> None:
    """The folder's row stays selected behind its grid, so Remove took the whole folder."""
    files = _open_grid(window, tmp_path, monkeypatch, ("a.jpg", "b.jpg", "c.jpg"))
    _show_active(window)
    grid = window._folder_grid  # noqa: SLF001
    grid.view.setFocus()
    for name in ("a.jpg", "b.jpg"):
        grid._cells[str(files[name])].setSelected(True)  # noqa: SLF001

    remove(window)
    assert list(window._items) == [str(files["c.jpg"])]  # noqa: SLF001
    assert _grid_order(window) == ["c.jpg"]
    assert window._usage.features["remove"] == 1  # noqa: SLF001

    remove(window)  # nothing is selected in the grid any more: the folder must not go instead
    assert list(window._items) == [str(files["c.jpg"])]  # noqa: SLF001


@pytest.mark.parametrize(
    "remove",
    [_press_remove, _press_remove_after_a_search_click, _press_delete],
)
def test_remove_takes_the_folder_once_the_tree_has_the_focus_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remove: Callable[[gui.MainWindow], None],
) -> None:
    """A selection left behind in the grid does not win over the row the user went back to."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _show_active(window)
    window._folder_grid._cells[str(files["a.jpg"])].setSelected(True)  # noqa: SLF001
    window._tree.setFocus()  # noqa: SLF001

    remove(window)

    assert window._items == {}  # noqa: SLF001


def test_reopening_the_builder_during_a_build_keeps_its_working_line(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reopened while a build ran, the dialog cleared "Working..." and looked idle."""
    dialog = window._builder_dialog  # noqa: SLF001
    monkeypatch.setattr(dialog, "exec", lambda: None)
    dialog._status.setText("Working...")  # noqa: SLF001
    dialog._job.thread = object()  # noqa: SLF001 - as if a build were running

    dialog.show_for(3)

    assert dialog._status.text() == "Working..."  # noqa: SLF001
    dialog._job.thread = None  # noqa: SLF001


def test_keyword_rules_persist_to_the_config_file(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Save Settings as Defaults carries the rules over to CLI runs too."""
    listing = _keyword_file(tmp_path)
    window._keyword_rules_dialog.load_vocabulary(listing)  # noqa: SLF001
    window._keyword_rules_dialog._strict_box.setChecked(True)  # noqa: SLF001
    window._keyword_rules_dialog._session_gap_box.setValue(45.0)  # noqa: SLF001

    values = window._current_config_values()  # noqa: SLF001

    assert values.vocabulary == listing
    assert values.vocabulary_strict is True
    assert values.session_gap_minutes == 45.0  # noqa: PLR2004 - the value just set


def test_viewer_opens_fitted_to_the_window(qapp: QApplication) -> None:
    """A photo larger than the window starts scaled down so all of it is visible."""
    dialog = _viewer(qapp)
    try:
        assert dialog._fit_to_window  # noqa: SLF001
        assert dialog._zoom < 1.0  # noqa: SLF001 - 400x300 does not fit a 200x200 window
        assert dialog.windowTitle() == "a.jpg"
    finally:
        dialog.close()


def test_enter_closes_the_viewer_it_opened(qapp: QApplication) -> None:
    """Enter pressed the first button, Zoom out."""
    dialog = _viewer(qapp)
    try:
        zoom = dialog._zoom  # noqa: SLF001

        # Where a key press lands: a button with the focus takes Enter before the default one.
        QTest.keyClick(dialog.focusWidget() or dialog, Qt.Key.Key_Return)

        assert dialog._zoom == zoom  # noqa: SLF001
        assert not dialog.isVisible()
    finally:
        dialog.close()


def test_viewer_zoom_leaves_fit_mode_and_scales_the_canvas(qapp: QApplication) -> None:
    """Zooming in enlarges the drawn pixmap and stops the window resize from refitting."""
    dialog = _viewer(qapp)
    try:
        dialog._set_zoom(1.0)  # noqa: SLF001
        assert not dialog._fit_to_window  # noqa: SLF001
        assert dialog._canvas.pixmap().width() == 400  # noqa: SLF001, PLR2004 - 1:1 with the source
        assert dialog._zoom_label.text() == "100%"  # noqa: SLF001

        dialog._zoom_by(1)  # noqa: SLF001
        assert dialog._canvas.pixmap().width() > 400  # noqa: SLF001, PLR2004 - a notch larger
    finally:
        dialog.close()


def test_viewer_double_click_toggles_between_fit_and_actual_size(qapp: QApplication) -> None:
    """The double-click shortcut swings to 1:1 and back to fit."""
    dialog = _viewer(qapp)
    try:
        dialog._toggle_fit()  # noqa: SLF001
        assert dialog._zoom == 1.0  # noqa: SLF001
        dialog._toggle_fit()  # noqa: SLF001
        assert dialog._fit_to_window  # noqa: SLF001
        assert dialog._zoom < 1.0  # noqa: SLF001
    finally:
        dialog.close()


def test_viewer_zoom_stops_at_the_ceiling(qapp: QApplication) -> None:
    """Holding zoom in cannot grow the pixmap without bound."""
    dialog = _viewer(qapp)
    try:
        for _ in range(30):
            dialog._zoom_by(1)  # noqa: SLF001
        assert dialog._zoom == MAX_ZOOM  # noqa: SLF001
    finally:
        dialog.close()


def _wheel(dialog: viewer.ImageViewerDialog, dx: int, dy: int) -> None:
    """Scroll by *dx* and *dy* over the photo with Ctrl held; 120 is one notch of a mouse wheel."""
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(),
        QPoint(dx, dy),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,  # noqa: FBT003 - Qt's own "inverted" flag
    )
    QApplication.sendEvent(dialog._scroll.viewport(), event)  # noqa: SLF001


def _pinch(dialog: viewer.ImageViewerDialog, value: float) -> QNativeGestureEvent:
    """Send one step of a trackpad pinch over the photo: *value* is the change of its scale."""
    event = QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture,
        QPointingDevice.primaryPointingDevice(),
        2,
        QPointF(5, 5),
        QPointF(5, 5),
        QPointF(5, 5),
        value,
        QPointF(),
    )
    QApplication.sendEvent(dialog._scroll.viewport(), event)  # noqa: SLF001
    return event


def test_viewer_zooms_by_how_far_the_scroll_went(qapp: QApplication) -> None:
    """Each event of a trackpad was a whole notch, and one that moved nothing zoomed out."""
    dialog = _viewer(qapp)
    try:
        fitted = dialog._zoom  # noqa: SLF001
        _wheel(dialog, 0, 0)  # the empty first and last event of a gesture
        _wheel(dialog, 40, 0)  # sideways
        QApplication.processEvents()
        assert dialog._zoom == fitted  # noqa: SLF001
        assert dialog._fit_to_window  # noqa: SLF001

        dialog._set_zoom(1.0)  # noqa: SLF001
        for _ in range(60):
            _wheel(dialog, 0, 2)
        QApplication.processEvents()
        assert dialog._zoom == pytest.approx(ZOOM_STEP)  # noqa: SLF001 - 120 units, one notch

        _wheel(dialog, 0, -120)
        QApplication.processEvents()
        assert dialog._zoom == pytest.approx(1.0)  # noqa: SLF001
    finally:
        dialog.close()


def test_viewer_follows_a_trackpad_pinch(qapp: QApplication) -> None:
    """The guide promises the pinch, and it did nothing."""
    dialog = _viewer(qapp)
    try:
        dialog._set_zoom(1.0)  # noqa: SLF001
        assert _pinch(dialog, 0.5).isAccepted()
        _pinch(dialog, 0.2)
        QApplication.processEvents()
        assert dialog._zoom == pytest.approx(1.5 * 1.2)  # noqa: SLF001
        assert dialog._canvas.pixmap().width() == 720  # noqa: SLF001, PLR2004 - 400 x 1.8
    finally:
        dialog.close()


def test_viewer_draws_a_burst_of_zoom_events_once(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scaling a large photo again for each small event made the zoom lag behind the fingers."""
    dialog = _viewer(qapp)
    try:
        dialog._set_zoom(1.0)  # noqa: SLF001
        drawn: list[float] = []
        monkeypatch.setattr(dialog, "_apply_zoom", drawn.append)
        for _ in range(20):
            _pinch(dialog, 0.01)
        QApplication.processEvents()
        assert drawn == [pytest.approx(1.01**20)]
    finally:
        dialog.close()


def test_viewer_button_wins_over_a_zoom_not_drawn_yet(qapp: QApplication) -> None:
    """The last thing the user did decides what is shown."""
    dialog = _viewer(qapp)
    try:
        _pinch(dialog, 0.5)
        dialog._fit()  # noqa: SLF001
        fitted = dialog._zoom  # noqa: SLF001
        QApplication.processEvents()
        assert dialog._zoom == fitted  # noqa: SLF001
        assert dialog._fit_to_window  # noqa: SLF001
    finally:
        dialog.close()


def _on_screen(monkeypatch: pytest.MonkeyPatch, ratio: float, *widgets: QWidget) -> None:
    """Put the app on a screen of *ratio* pixels per point, and tell *widgets* that it changed."""
    monkeypatch.setattr(QWidget, "devicePixelRatioF", lambda _self: ratio)
    monkeypatch.setattr(QScreen, "devicePixelRatio", lambda _self: ratio)
    for widget in widgets:
        QApplication.sendEvent(widget, QEvent(QEvent.Type.DevicePixelRatioChange))


# Qt takes the ratio of the screen once, at the start, so a Retina screen needs its own process.
_ON_RETINA = """
from pathlib import Path
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication
from photo_tagger import gui
from photo_tagger.gui.style import stylesheet
from photo_tagger.gui.viewer import ImageViewerDialog

app = QApplication([])
app.setStyleSheet(stylesheet())
photo = QPixmap(1200, 900)
photo.fill(QColor("red"))
dialog = ImageViewerDialog(None, Path("a.jpg"), photo)
dialog.resize(300, 300)
dialog.show()
app.processEvents()
viewport = dialog._scroll.maximumViewportSize()
print(dialog._canvas.pixmap().height() / viewport.height())
dialog._set_zoom(1.0)
print(dialog._canvas.pixmap().width(), dialog._canvas.width())

pane = gui.MainWindow()._detail
pane.preview._path = Path("a.jpg")
pane.preview._keep("a.jpg", photo)
pane.preview.resize(400, 300)
pane.preview._redraw()
drawn = pane.preview.pixmap()
print(drawn.height(), drawn.deviceIndependentSize().height(), pane.preview.contentsRect().height())
"""


def test_pictures_use_every_pixel_of_a_retina_screen() -> None:
    """They were drawn in points, then stretched: 100% showed an image pixel as four of them."""
    done = subprocess.run(  # noqa: S603 - this Python on the script above
        [sys.executable, "-c", _ON_RETINA],
        env={**os.environ, "QT_SCALE_FACTOR": "2"},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    fitted, actual, preview = (tuple(map(float, x.split())) for x in done.stdout.splitlines())
    assert fitted == (2,)  # two pixels for each point of the viewer
    assert actual == (1200, 600)  # one pixel for each of the photo's, so half as many points
    assert preview == (592, 296, 296)  # as high as the box inside its border, at two pixels each


def test_viewer_keeps_its_zoom_on_a_move_to_another_screen(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The photo is drawn again for the new screen, at the zoom the user picked."""
    dialog = _viewer(qapp)
    try:
        dialog._set_zoom(2.0)  # noqa: SLF001
        _on_screen(monkeypatch, 2.0, dialog)
        assert dialog._zoom_label.text() == "200%"  # noqa: SLF001
        assert dialog._canvas.width() == 400  # noqa: SLF001, PLR2004 - 800 pixels are 400 points
    finally:
        dialog.close()


def test_the_preview_is_drawn_again_on_another_screen(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The picture scaled for the first screen is too small, or too large, for the next one."""
    preview = window._detail.preview  # noqa: SLF001
    drawn: list[bool] = []
    preview.resized.connect(lambda: drawn.append(True))

    _on_screen(monkeypatch, 2.0, preview)

    assert drawn == [True]


def test_the_grid_decodes_its_thumbnails_at_the_resolution_of_the_screen(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thumbnail of 200 pixels was stretched over the 320 that its cell has on Retina."""
    from PIL import Image  # noqa: PLC0415

    photo = tmp_path / "a.jpg"
    Image.new("RGB", (800, 600), color="red").save(photo)
    _on_screen(monkeypatch, 2.0)
    window.library.add_inputs([photo])
    grid = window._folder_grid  # noqa: SLF001

    grid.show_folder(tmp_path)
    deadline = time.monotonic() + 10
    while not grid._thumbs:  # noqa: SLF001
        assert time.monotonic() < deadline, "the thumbnail never came"
        QApplication.processEvents()

    assert grid._thumbs[str(photo)].width() == grid.view.iconSize().width() * 2  # noqa: SLF001


def test_the_grid_opens_a_folder_while_every_display_is_off(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watch goes on adding photos to the grid overnight, and Qt then lists no screen."""
    photo = _jpeg(tmp_path / "a.jpg")
    window.library.add_inputs([photo])
    monkeypatch.setattr(QApplication, "screens", list)

    window._folder_grid.show_folder(tmp_path)  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg"]


def test_preview_click_opens_the_viewer(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decode of a big RAW takes seconds, and the window stayed frozen for them."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    preview = window._detail.preview  # noqa: SLF001
    opened = _opened_viewers(monkeypatch)

    preview.clicked.emit()

    assert opened == []  # still decoding, and the window goes on
    assert preview.cursor().shape() == Qt.CursorShape.BusyCursor
    _drain_viewer(window)
    assert [title for title, _width in opened] == ["a.jpg"]
    assert preview.cursor().shape() == Qt.CursorShape.PointingHandCursor


def test_the_viewer_does_not_open_over_a_dialog_opened_meanwhile(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    It covered the dialog the user was busy with.

    The picture is ready for the next click.
    """
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    preview = window._detail.preview  # noqa: SLF001
    opened = _opened_viewers(monkeypatch)
    preview.clicked.emit()
    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.show()

    _drain_viewer(window)
    assert opened == []

    dialog.close()
    preview.clicked.emit()
    assert [title for title, _width in opened] == ["a.jpg"]


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space])
def test_the_preview_opens_from_the_keyboard(window: gui.MainWindow, key: Qt.Key) -> None:
    """Only a mouse click opened the viewer."""
    preview = window._detail.preview  # noqa: SLF001
    asked: list[bool] = []
    preview.clicked.disconnect()
    preview.clicked.connect(lambda: asked.append(True))

    assert preview.focusPolicy() & Qt.FocusPolicy.TabFocus
    QTest.keyClick(preview, key)
    QTest.keyClick(preview, Qt.Key.Key_A)

    assert asked == [True]


def test_a_key_held_on_a_clickable_label_is_one_click(qapp: QApplication) -> None:
    """While a big RAW decoded, each repeat of the key counted as one more use of the viewer."""
    label = ClickableLabel("photo")
    clicks: list[bool] = []
    label.clicked.connect(lambda: clicks.append(True))

    for repeated in (False, True, True):
        press = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Return,
            Qt.KeyboardModifier.NoModifier,
            "",
            repeated,
        )
        qapp.sendEvent(label, press)

    assert clicks == [True]


def test_a_click_on_the_preview_leaves_the_focus_in_the_list(window: gui.MainWindow) -> None:
    """The arrow keys go on through the list after the viewer is closed."""
    _show_active(window)
    window._tree.setFocus()  # noqa: SLF001
    preview = window._detail.preview  # noqa: SLF001
    preview.clicked.disconnect()

    QTest.mouseClick(preview, Qt.MouseButton.LeftButton)

    assert window._tree.hasFocus()  # noqa: SLF001


def test_each_field_of_the_window_has_a_name_for_a_screen_reader(window: gui.MainWindow) -> None:
    """Existing and New read alike, as edit fields with no name."""
    fields = [
        *window.findChildren(QLineEdit),
        *window.findChildren(QPlainTextEdit),
        *window.findChildren(QTextEdit),
        *window.findChildren(QTreeWidget),
        *window.findChildren(QListWidget),
    ]
    names = [
        QAccessible.queryAccessibleInterface(field).text(QAccessible.Text.Name)
        for field in fields
        # A dialog of its own, and the text field of an editable box: the box takes its focus.
        if field.window() is window and not isinstance(field.parent(), QComboBox)
    ]
    assert all(names)
    assert len(set(names)) == len(names)
    assert {"Existing title", "New title"} <= set(names)

    # Qt gives a box its value as its name on macOS and Linux, and its label beside it.
    labelled = {label.buddy() for label in window.findChildren(QLabel)}
    boxes = [box for box in window.findChildren(QComboBox) if box.window() is window]
    assert boxes
    assert labelled.issuperset(boxes)


def test_preview_click_without_an_open_photo_does_nothing(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The placeholder preview is clickable but has nothing to open."""
    opened: list[str] = []
    monkeypatch.setattr(viewer.ImageViewerDialog, "exec", lambda _self: opened.append("opened"))
    window._detail.preview.clicked.emit()  # noqa: SLF001
    assert opened == []


def test_viewer_falls_back_to_the_preview_when_the_full_decode_fails(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo that will not decode at viewer size still opens, on the small preview."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})
    real = workers.preview_jpeg

    def fail_big(path: Path, *, max_size: int, sheet_frames: int | None = None) -> bytes:
        if max_size == photo_preview._VIEWER_MAX:  # noqa: SLF001
            msg = "no decoder"
            raise OSError(msg)
        return real(path, max_size=max_size, sheet_frames=sheet_frames)

    monkeypatch.setattr(workers, "preview_jpeg", fail_big)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    _drain_preview(window)
    opened = _opened_viewers(monkeypatch)

    window._detail.preview.clicked.emit()  # noqa: SLF001
    _drain_viewer(window)

    assert opened == [("a.jpg", 8)]
    assert window._detail.preview._viewer_cache is None  # noqa: SLF001 - not kept as the full size


def test_a_photo_with_undecodable_bytes_has_no_preview_and_no_viewer(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A null pixmap in a cache would stand for the photo's picture for good."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})
    monkeypatch.setattr(workers, "preview_jpeg", lambda *_args, **_kwargs: b"not a jpeg")
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    _drain_preview(window)
    opened = _opened_viewers(monkeypatch)

    window._detail.preview.clicked.emit()  # noqa: SLF001
    _drain_viewer(window)

    assert opened == []
    assert window._detail.preview.text() == "(no preview available)"  # noqa: SLF001
    assert window._status.text() == "That photo cannot be opened for viewing."  # noqa: SLF001
    assert window._detail.preview._cache == {}  # noqa: SLF001
    assert window._detail.preview._viewer_cache is None  # noqa: SLF001


def test_a_photo_removed_and_added_back_during_its_decode_is_decoded_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dropped decode draws nothing, so the pane must queue a new one, not say no preview."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})
    preview = window._detail.preview  # noqa: SLF001
    started: list[Path] = []
    monkeypatch.setattr(type(preview._job), "running", property(lambda _self: True))  # noqa: SLF001
    monkeypatch.setattr(preview, "_release_job", lambda **_k: None)
    monkeypatch.setattr(preview, "_start", started.append)
    preview._decoding = str(a)  # noqa: SLF001
    preview.forget(str(a))  # the photo is removed while its decode runs

    preview.show_photo(a)  # ...and shown again

    assert preview._next == a  # noqa: SLF001
    preview._on_finished()  # noqa: SLF001
    assert started == [a]
    assert "no preview" not in preview.text()


def test_the_detail_pane_says_when_the_text_mixes_writing_systems(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The note sits over the editable fields and clears for a photo with nothing wrong."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([flagged, clean])
    items = window._items  # noqa: SLF001
    items[str(flagged)].foreign_terms = ["陶笛"]

    window.review.show_item(items[str(flagged)])
    assert "陶笛" in window._detail._review_note.text()  # noqa: SLF001

    window.review.show_item(items[str(clean)])
    assert window._detail._review_note.text() == ""  # noqa: SLF001


@pytest.mark.parametrize(
    ("label", "dialog"),
    [
        ("Keyword Rules...", "_keyword_rules_dialog"),
        ("Copyright...", "_copyright_dialog"),
        ("Pacing...", "_pacing_dialog"),
    ],
)
def test_settings_menu_entries_open_their_dialogs(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    dialog: str,
) -> None:
    """Each Settings entry reaches the window's own dialog, the one that holds the setting."""
    opened: list[str] = []
    monkeypatch.setattr(getattr(window, dialog), "exec", lambda: opened.append(dialog))
    actions = window._settings_menu.actions()  # noqa: SLF001

    next(action for action in actions if action.text() == label).trigger()

    assert opened == [dialog]


def test_uncheck_already_tagged_settles_when_only_unreadable_photos_are_left(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo no scan can read must not keep the pick waiting: it settles on what is known."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window._items[str(img)].known_fields = None  # noqa: SLF001
    window._scan._tried = {str(img)}  # noqa: SLF001

    window.library._deselect_tagged(select_menu._TAGGED_PRESETS[0][1])  # noqa: SLF001

    assert window._scan._pending is None  # noqa: SLF001
    assert "Reading metadata" not in window._status.text()  # noqa: SLF001


def test_check_only_untagged_waits_for_the_scan(window: gui.MainWindow, tmp_path: Path) -> None:
    """A photo the scan had not read matched neither way, and Check Only unchecked it."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].known_fields = set()  # noqa: SLF001 - scanned, untagged
    window._items[str(b)].known_fields = None  # noqa: SLF001 - not scanned yet

    window.library._select_scanned(lambda _item: False, verb="only", phrase="Untagged")  # noqa: SLF001

    assert window._items[str(b)].selected  # noqa: SLF001 - left as it was
    assert "has not read 1 photo" in window._status.text()  # noqa: SLF001


def test_a_photo_still_opens_when_exiftool_cannot_start(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing ExifTool escaped the click as a traceback and left the pane on the last photo."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})

    def missing(_et: object) -> object:
        msg = "exiftool not found"
        raise FileNotFoundError(msg)

    _patch_gui(monkeypatch, "managed_helper", missing)
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    item = window._items[str(img)]  # noqa: SLF001
    assert item.metadata_unreadable
    assert "exiftool not found" in item.error
    assert window._detail._item is item  # noqa: SLF001


def test_a_photo_the_scan_could_not_read_does_not_block_the_selection(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """One unreadable photo kept Untagged waiting forever for a scan that had already ended."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].known_fields = set()  # noqa: SLF001
    window._items[str(b)].known_fields = None  # noqa: SLF001
    window._scan._tried.add(str(b))  # noqa: SLF001 - tried, and could not be read

    window.library._select_scanned(lambda item: item.path == a, verb="only", phrase="Untagged")  # noqa: SLF001

    assert "has not read" not in window._status.text()  # noqa: SLF001
    assert window._items[str(a)].selected  # noqa: SLF001


def test_a_grid_photo_the_search_hides_takes_the_highlight_off_its_folder(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Left on the folder row, the highlight made Remove take the whole folder away."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _search(window, "a.jpg")
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - the folder, to its grid

    window.review._on_grid_photo_activated(str(b))  # noqa: SLF001

    assert window._tree.currentItem() is None  # noqa: SLF001
    assert window.review.current is window._items[str(b)]  # noqa: SLF001


def test_a_photo_added_to_the_folder_on_show_joins_its_grid(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder watch filled the tree, but the open grid of that folder stayed as it was."""
    files = _open_grid(window, tmp_path, monkeypatch, ("a.jpg", "b.jpg", "d.jpg"))
    grid = window._folder_grid  # noqa: SLF001
    for path in files.values():
        grid._on_thumb_ready(str(path), path.read_bytes())  # noqa: SLF001
    picked = [str(files["a.jpg"]), str(files["b.jpg"])]
    for key in picked:
        grid._cells[key].setSelected(True)  # noqa: SLF001
    asked: list[list[Path]] = []
    monkeypatch.setattr(grid, "_start_thumbs", asked.append)

    window.library.add_inputs([new := _jpeg(tmp_path / "c.jpg")])

    assert _grid_order(window) == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert asked == [[new]]  # the others keep the thumbnails they have
    assert sorted(grid.selected_keys()) == picked  # a selection under way is not lost


def test_the_current_thumbnail_is_not_selected_by_a_photo_that_joins(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selected by the redraw, it would be the one the next Delete removes."""
    files = _open_grid(window, tmp_path, monkeypatch)
    grid = window._folder_grid  # noqa: SLF001
    key = str(files["b.jpg"])
    grid.view.setCurrentItem(grid._cells[key], QItemSelectionModel.SelectionFlag.NoUpdate)  # noqa: SLF001

    window.library.add_inputs([_jpeg(tmp_path / "c.jpg")])

    assert grid.view.currentItem() is grid._cells[key]  # noqa: SLF001
    assert grid.selected_keys() == []


def test_a_grid_refilter_keeps_the_status_line(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grid posted its count 200 ms after a save, over the line that said what was saved."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_SAVED))
    window._status.setText("Saved 1 photo.")  # noqa: SLF001

    item = window._items[str(a)]  # noqa: SLF001
    item.status = SAVED
    window.refresh_status_cell(item)
    window.review._grid_refilter_timer.timeout.emit()  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg"]
    assert window._status.text() == "Saved 1 photo."  # noqa: SLF001


def test_a_thumbnail_the_search_hides_still_has_its_context_menu(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A left click on it opened the photo, but a right click showed no menu at all."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    monkeypatch.setattr(window._tree, "leaf_for", lambda _path: None)  # noqa: SLF001 - hidden
    asked: list[str] = []

    def single_menu(path: str, *, is_dir: bool) -> SimpleNamespace:
        asked.append(path)
        assert not is_dir
        return SimpleNamespace(exec=lambda _where: None, deleteLater=lambda: None)

    monkeypatch.setattr(window.library, "_single_context_menu", single_menu)

    window.library.show_grid_context_menu(QPoint(0, 0), str(img), [str(img)])

    assert asked == [str(img)]


def test_the_preview_is_scaled_again_when_its_box_is_resized(window: gui.MainWindow) -> None:
    """Scaled once when drawn, it kept its first size, and a wide one held the splitter open."""
    from PySide6.QtGui import QPixmap  # noqa: PLC0415

    detail = window._detail  # noqa: SLF001
    source = QPixmap(1200, 800)
    photo = Path("/a.jpg")
    detail.preview._path = photo  # noqa: SLF001
    detail.preview._keep(str(photo), source)  # noqa: SLF001
    # Hidden, the label gets no resize event of its own: the test sends the signal it emits.
    detail.preview.resize(300, 300)
    detail.preview.resized.emit()
    first = detail.preview.pixmap().width()

    detail.preview.resize(600, 600)
    detail.preview.resized.emit()

    assert detail.preview.pixmap().width() > first > 0


def test_the_fields_sit_below_the_preview_not_over_it(window: gui.MainWindow) -> None:
    """With height to spare, the layout gave the preview 0 px and drew the fields over it."""
    from PySide6.QtGui import QPixmap  # noqa: PLC0415

    detail = window._detail  # noqa: SLF001
    detail.preview.setPixmap(QPixmap(1200, 800))
    window.resize(1300, 1000)
    window.show()
    QApplication.processEvents()

    preview = detail.preview
    title_top = detail._title.mapTo(detail.widget(), QPoint(0, 0)).y()  # noqa: SLF001
    assert preview.height() >= preview.minimumHeight()
    assert title_top > preview.geometry().bottom()
