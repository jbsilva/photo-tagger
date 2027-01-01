# mypy: ignore-errors
"""Headless window tests: the thumbnail grid of a folder."""

import os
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
    _check_state,
    _grid_order,
    _jpeg,
    _open_grid,
    _patch_gui,
    _search,
    _select,
    _stub_reads,
)
from PySide6.QtCore import QItemSelectionModel, QPoint, Qt
from PySide6.QtTest import QTest

from photo_tagger import gui
from photo_tagger.gui import (
    folder_grid,
    review_controller,
    threads,
    workers,
)
from photo_tagger.gui.common import PATH_ROLE
from photo_tagger.gui_state.columns import SORT_STATUS, SORT_TAGGED
from photo_tagger.gui_state.items import FAILED, PENDING, READY, SAVED
from photo_tagger.gui_state.selection import (
    FILTER_FAILED,
    FILTER_MIXED_SCRIPT,
    FILTER_SAVED,
    FILTER_SELECTED,
    FILTER_UNTAGGED,
)
from photo_tagger.metadata import (
    FIELD_TITLE,
)


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_on_thumb_ready_sets_icon_and_caches(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished thumbnail updates the grid item and is cached."""
    a = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001
    window._folder_grid._on_thumb_ready(str(a), a.read_bytes())  # noqa: SLF001
    assert str(a) in window._folder_grid._thumbs  # noqa: SLF001


def test_the_grid_can_show_only_the_mixed_script_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folder grid offers the same filter, so a visual pass over a shoot works too."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": flagged, "b": clean})
    window._items[str(flagged)].foreign_terms = ["陶笛"]  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_MIXED_SCRIPT))

    assert _grid_order(window) == ["a.jpg"]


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
    grid._list.setFixedSize(600, 400)  # noqa: SLF001 - 10 px high in a window never shown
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


def _big_grid(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    count: int = 300,
) -> tuple[folder_grid.FolderGrid, list[list[Path]]]:
    """Open the grid of *count* photos in a small window; return it and the decodes asked for."""
    grid = window._folder_grid  # noqa: SLF001
    asked: list[list[Path]] = []
    monkeypatch.setattr(grid, "_start_thumbs", asked.append)
    _add_dir(window, {str(n): _jpeg(tmp_path / f"{n:04}.jpg") for n in range(count)})
    grid._list.setFixedSize(600, 400)  # noqa: SLF001
    window.review._right.setCurrentIndex(review_controller._PAGE_GRID)  # noqa: SLF001
    window.show()
    grid.show_folder(tmp_path)
    return grid, asked


def test_only_the_thumbnails_near_the_view_are_decoded_and_held(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder that stood for a whole library held a thumbnail of each photo: many gigabytes."""
    grid, asked = _big_grid(window, tmp_path, monkeypatch)

    first = [path.name for path in asked[-1]]
    assert first[0] == "0000.jpg"
    assert 0 < len(first) < 60  # noqa: PLR2004 - two pages of a small window, not 300 photos

    bar = grid._list.verticalScrollBar()  # noqa: SLF001
    bar.setValue(bar.maximum())
    assert grid._settle_timer.isActive()  # noqa: SLF001 - once the scroll has come to rest
    grid._settle_timer.timeout.emit()  # noqa: SLF001

    last = [path.name for path in asked[-1]]
    assert "0299.jpg" in last
    assert not set(first) & set(last)
    assert set(grid._near) == {str(tmp_path / name) for name in last}  # noqa: SLF001


def test_a_cell_out_of_view_lets_go_of_its_image(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each cell kept its own badged copy, whatever the cache dropped."""
    grid, asked = _big_grid(window, tmp_path, monkeypatch)
    path = asked[-1][0]
    grid._on_thumb_ready(str(path), path.read_bytes())  # noqa: SLF001
    cell = grid._cells[str(path)]  # noqa: SLF001
    blank = grid._blank.cacheKey()  # noqa: SLF001
    assert cell.icon().cacheKey() != blank

    bar = grid._list.verticalScrollBar()  # noqa: SLF001
    bar.setValue(bar.maximum())
    grid._follow_view()  # noqa: SLF001
    assert cell.icon().cacheKey() == blank
    grid.refresh(window._items[str(path)])  # noqa: SLF001 - a run that reaches it paints nothing
    assert cell.icon().cacheKey() == blank

    bar.setValue(0)
    grid._follow_view()  # noqa: SLF001
    assert cell.icon().cacheKey() != blank
    assert path not in asked[-1]  # still in the cache


def test_a_scroll_while_thumbnails_decode_moves_on_to_the_new_view(
    window: gui.MainWindow,
    wait_until: Callable[[Callable[[], bool]], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job in flight ends after its photo, and the next one starts with what is in view now."""
    decoding, release = threading.Event(), threading.Event()
    decoded: list[str] = []
    image = _jpeg(tmp_path / "seed.jpg").read_bytes()
    (tmp_path / "many").mkdir()

    def slow_decode(path: Path, **_kwargs: object) -> SimpleNamespace:
        decoded.append(path.name)
        decoding.set()
        release.wait(10.0)
        return SimpleNamespace(data=image)

    _patch_gui(monkeypatch, "prepare_image_for_agent", slow_decode)
    start = window._folder_grid._start_thumbs  # noqa: SLF001
    grid, _asked = _big_grid(window, tmp_path / "many", monkeypatch, count=100)
    monkeypatch.setattr(grid, "_start_thumbs", start)
    grid._follow_view()  # noqa: SLF001
    assert decoding.wait(5.0)

    bar = grid._list.verticalScrollBar()  # noqa: SLF001
    bar.setValue(bar.maximum())
    grid._follow_view()  # noqa: SLF001
    release.set()
    wait_until(lambda: all(key in grid._thumbs for key in grid._near))  # noqa: SLF001

    assert decoded[0] == "0000.jpg"
    assert "0001.jpg" not in decoded
    assert "0099.jpg" in decoded


@pytest.mark.parametrize("broken", ["error", "no image"])
def test_a_photo_that_cannot_be_decoded_is_asked_for_once(
    window: gui.MainWindow,
    wait_until: Callable[[Callable[[], bool]], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broken: str,
) -> None:
    """The grid asks again for what it misses, so a damaged photo would decode for ever."""
    decoded: list[str] = []

    def decode(path: Path, **_kwargs: object) -> SimpleNamespace:
        decoded.append(path.name)
        if broken == "error":
            message = "damaged"
            raise ValueError(message)
        return SimpleNamespace(data=b"")

    _patch_gui(monkeypatch, "prepare_image_for_agent", decode)
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    grid = window._folder_grid  # noqa: SLF001
    grid.show_folder(tmp_path)
    wait_until(lambda: not grid._thumbs_job.running)  # noqa: SLF001
    grid._follow_view()  # noqa: SLF001

    assert not grid._thumbs_job.running  # noqa: SLF001
    assert decoded == ["a.jpg"]

    grid.show_folder(tmp_path)  # a new visit tries again
    wait_until(lambda: not grid._thumbs_job.running)  # noqa: SLF001
    assert decoded == ["a.jpg", "a.jpg"]


@pytest.mark.parametrize("height", [60, 180])
def test_a_low_window_still_shows_the_thumbnails_it_cuts(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    height: int,
) -> None:
    """Every cell ends below a window lower than a row, and each one in view stayed grey."""
    grid, _asked = _big_grid(window, tmp_path, monkeypatch, count=40)
    view = grid._list  # noqa: SLF001
    view.setFixedSize(600, height)
    for position in (0, 30, 150):
        view.verticalScrollBar().setValue(position)
        grid._follow_view()  # noqa: SLF001
        area = view.viewport().rect()
        in_view = {
            key
            for key, cell in grid._cells.items()  # noqa: SLF001
            if view.visualItemRect(cell).intersects(area)
        }
        assert in_view
        assert in_view <= grid._near.keys()  # noqa: SLF001


def test_a_resize_behind_the_detail_page_decodes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stack resizes its hidden pages too, and the stopped thumbnails would start again."""
    grid, asked = _big_grid(window, tmp_path, monkeypatch, count=40)
    window.review._right.setCurrentIndex(review_controller._PAGE_DETAIL)  # noqa: SLF001
    asked.clear()

    grid._list.setFixedSize(600, 700)  # noqa: SLF001
    grid._settle_timer.timeout.emit()  # noqa: SLF001
    assert asked == []

    window.review._right.setCurrentIndex(review_controller._PAGE_GRID)  # noqa: SLF001
    assert grid._settle_timer.isActive()  # noqa: SLF001
    grid._settle_timer.timeout.emit()  # noqa: SLF001
    assert asked


def test_the_end_of_a_detached_job_leaves_the_current_one_alone(
    window: gui.MainWindow,
    wait_until: Callable[[Callable[[], bool]], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The late signal of an earlier folder's job must not stop the job of the folder on show."""
    gates = {name: threading.Event() for name in ("old.jpg", "new.jpg")}
    decoding = {name: threading.Event() for name in gates}
    image = _jpeg(tmp_path / "seed.jpg").read_bytes()

    def decode(path: Path, **_kwargs: object) -> SimpleNamespace:
        decoding[path.name].set()
        gates[path.name].wait(10.0)
        return SimpleNamespace(data=image)

    _patch_gui(monkeypatch, "prepare_image_for_agent", decode)
    photos = {}
    for name in gates:
        folder = tmp_path / name.removesuffix(".jpg")
        folder.mkdir()
        photos[name] = _jpeg(folder / name)
    window.library.add_inputs([*photos.values()])
    grid = window._folder_grid  # noqa: SLF001
    try:
        grid.show_folder(photos["old.jpg"].parent)
        assert decoding["old.jpg"].wait(5.0)
        grid.show_folder(photos["new.jpg"].parent)  # the old job is detached, still decoding
        assert decoding["new.jpg"].wait(5.0)
        current = grid._thumbs_job.worker  # noqa: SLF001

        gates["old.jpg"].set()
        wait_until(lambda: str(photos["old.jpg"]) in grid._thumbs)  # noqa: SLF001 - still kept
        wait_until(lambda: not threads._DETACHED_THREADS)  # noqa: SLF001

        assert grid._thumbs_job.worker is current  # noqa: SLF001
    finally:
        for gate in gates.values():
            gate.set()
    wait_until(lambda: not grid._thumbs_job.running)  # noqa: SLF001
    assert str(photos["new.jpg"]) in grid._thumbs  # noqa: SLF001


def test_a_view_that_needs_nothing_new_leaves_the_job_alone(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each folder opened restarted its job 80 ms later, when the page had its final size."""
    grid, asked = _big_grid(window, tmp_path, monkeypatch, count=40)
    job = workers.ThumbnailWorker(asked[-1], max_size=160)
    grid._thumbs_job.worker = job  # noqa: SLF001
    grid._asked = frozenset(asked[-1])  # noqa: SLF001

    grid._follow_view()  # noqa: SLF001
    assert not job._stop  # noqa: SLF001

    bar = grid._list.verticalScrollBar()  # noqa: SLF001
    bar.setValue(bar.maximum())
    grid._follow_view()  # noqa: SLF001
    assert job._stop  # noqa: SLF001
