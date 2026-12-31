# mypy: ignore-errors
"""Headless window tests: the photo list, its layouts, its search, and removing photos."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
lazy from collections.abc import Callable

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _add_two_shoots,
    _check_state,
    _drain_open,
    _grid_order,
    _gui_modules,
    _jpeg,
    _leaf_order,
    _open_grid,
    _patch_gui,
    _raise_oserror,
    _search,
    _select,
    _show_active,
    _stub_reads,
    _unwrapped,
)
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QToolButton,
    QTreeWidgetItem,
)

from photo_tagger import gui
from photo_tagger.gui import review_controller
from photo_tagger.gui.common import IS_DIR_ROLE, PATH_ROLE, VIEW_LIST, VIEW_TREE
from photo_tagger.gui.run_coordinator import RunCoordinator
from photo_tagger.gui_state.items import FAILED, PENDING, READY
from photo_tagger.gui_state.navigation import Location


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
    items = list(window._items.values())  # noqa: SLF001
    with pytest.raises(RuntimeError):
        window.library.set_items_checked(items, checked=False)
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


def test_reveal_falls_back_to_the_folder_when_the_browser_will_not_start(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file browser that fails to spawn opens the folder instead of crashing the window."""
    photo = _jpeg(tmp_path / "a.jpg")
    opened: list[Path] = []
    _patch_gui(
        monkeypatch,
        "QDesktopServices",
        SimpleNamespace(openUrl=lambda url: opened.append(Path(url.toLocalFile())) or True),
    )
    _patch_gui(monkeypatch, "reveal_command", lambda _path, _platform: ["/bin/nope"])
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _raise_oserror,
    )

    window.library._reveal(photo)  # noqa: SLF001

    assert opened == [tmp_path]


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
