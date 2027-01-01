# mypy: ignore-errors
"""Headless tests of the PySide6 window: the window as a whole: adding, removing, and closing."""

import os
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _DRAIN_BUDGET_SECONDS,
    _add_dir,
    _add_two_shoots,
    _begin_batch,
    _copyright_button,
    _criterion,
    _detached_busy_thread,
    _FakeScanThread,
    _focus_copyright,
    _GatedWorker,
    _jpeg,
    _keyword_file,
    _Listener,
    _open_grid,
    _patch_gui,
    _ProbeThread,
    _pump_until,
    _ready_pair_for_autosave,
    _scan_reports,
    _select,
    _set_aside_leftover_threads,
    _stopping_scan,
    _stub_generation,
    _stub_reads,
    _top_rows,
    _use_services,
)
from PySide6.QtCore import QMimeData, QObject, QPointF, Qt, QUrl, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QMessageBox,
    QWidget,
)

from photo_tagger import gui
from photo_tagger.config import DEFAULT_VIDEO_EXTENSIONS, DEFAULT_VIDEOS
from photo_tagger.gui import (
    app as gui_app,
    main_window,
    review_controller,
    threads,
    viewer,
    widgets,
    workers,
)
from photo_tagger.gui.common import IS_DIR_ROLE, VIEW_LIST, config_target
from photo_tagger.gui.scan_controller import ScanController
from photo_tagger.gui_state.files import DEFAULT_GUI_EXTENSIONS
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    WORKING,
    Proposal,
)
from photo_tagger.gui_state.navigation import Location
from photo_tagger.gui_state.opening import OpenReads
from photo_tagger.gui_state.text import TOOLTIP_WIDTH
from photo_tagger.metadata import (
    FIELD_KEYWORDS,
    FIELD_TITLE,
    ImageContext,
)
from photo_tagger.models import KeywordSet


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_clear_empties_everything(window: gui.MainWindow, tmp_path: Path) -> None:
    """Clear drops all items and the tree."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window.library.clear()
    assert window._items == {}  # noqa: SLF001
    assert window._tree.topLevelItemCount() == 0  # noqa: SLF001


def test_a_rebuild_replaces_every_indexed_row(window: gui.MainWindow, tmp_path: Path) -> None:
    """
    A rebuild swaps in fresh rows and detaches the old ones cleanly.

    Anything still holding a row from the previous tree (a context menu, a caller's local) keeps a
    live, detached object. Under QTreeWidget.clear() that row would instead be freed in C++ while
    Python still pointed at it.
    """
    from shiboken6 import isValid  # noqa: PLC0415 - only importable with the [gui] extra

    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    stale_folder = window._tree._folder_rows[str(tmp_path)]  # noqa: SLF001
    stale_leaf = window._tree._leaf_rows[str(b)]  # noqa: SLF001

    window.library.remove_items([str(a)])

    assert set(window._tree._leaf_rows) == {str(b)}  # noqa: SLF001
    assert window._tree._leaf_rows[str(b)] is not stale_leaf  # noqa: SLF001
    assert window._tree._folder_rows[str(tmp_path)] is not stale_folder  # noqa: SLF001
    assert isValid(stale_folder), "the old row was freed while Python still held it"
    assert stale_folder.treeWidget() is None
    assert stale_leaf.treeWidget() is None


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (main_window, "QCloseEvent"),
        (main_window, "QDragEnterEvent"),
        (main_window, "QDropEvent"),
        (viewer, "QKeyEvent"),
        (viewer, "QNativeGestureEvent"),
        (widgets, "QMouseEvent"),
    ],
)
def test_event_types_are_built_at_import_not_during_delivery(module: ModuleType, name: str) -> None:
    """
    The event classes the window annotates must exist before Qt delivers one.

    PySide6 builds its wrapper types on first use. Left to TYPE_CHECKING these were built from
    inside the C++ callback that delivers the event, and shiboken's introduceWrapperType does not
    check whether the creation succeeded, so quitting an untouched window could crash there.
    """
    import PySide6.QtGui  # noqa: PLC0415 - only importable with the [gui] extra

    assert getattr(module, name, None) is not None, (
        f"{module.__name__} must import {name} at runtime"
    )
    assert name in vars(PySide6.QtGui), f"{name} is still built lazily"


def _drop_on(field: QWidget, url: QUrl | None = None, *, text: str = "") -> None:
    """Drag *url* and *text* onto *field* and let go, through Qt's own search for who takes it."""
    data = QMimeData()
    if url is not None:
        data.setUrls([url])
    if text:
        data.setText(text)
    target = field.viewport() if isinstance(field, QAbstractScrollArea) else field
    held = (Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    for event in (QDragEnterEvent, QDropEvent):
        QApplication.sendEvent(
            target,
            event(QPointF(5, 5), Qt.DropAction.CopyAction, data, *held),
        )


def _text_fields(window: gui.MainWindow) -> dict[str, QWidget]:
    """Return every box of the window a text can be typed in, by what it holds."""
    detail = window._detail  # noqa: SLF001
    return {
        "title": detail._title,  # noqa: SLF001
        "description": detail._description,  # noqa: SLF001
        "keywords": detail._keywords,  # noqa: SLF001
        "hint": detail._hint,  # noqa: SLF001
        "search": window.library.search,
        "model": window._connection_bar._model.lineEdit(),  # noqa: SLF001
    }


def _field_text(field: QWidget) -> str:
    """Return what a text field holds, one line or many."""
    return field.toPlainText() if isinstance(field, QAbstractScrollArea) else field.text()


@pytest.mark.parametrize("name", ["title", "description", "keywords", "hint", "search", "model"])
@pytest.mark.parametrize("carries_text", [False, True])
def test_a_photo_dropped_on_a_text_field_joins_the_list(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    carries_text: bool,  # noqa: FBT001 - a parametrized case
) -> None:
    """The field typed the photo's file:// address, and the next save wrote it as a keyword."""
    shoot, more = tmp_path / "shoot", tmp_path / "more"
    shoot.mkdir()
    more.mkdir()
    a, new = _jpeg(shoot / "a.jpg"), _jpeg(more / "b.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": a})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    field = _text_fields(window)[name]
    before = _field_text(field)

    # A file manager may add the address as plain text, which a one-line field takes too.
    _drop_on(field, QUrl.fromLocalFile(str(new)), text=str(new) if carries_text else "")

    assert set(window._items) == {str(a), str(new)}  # noqa: SLF001
    assert _field_text(field) == before


@pytest.mark.parametrize("url", [None, QUrl("https://example.com/osprey")])
def test_text_and_links_can_still_be_dragged_into_a_field(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    url: QUrl | None,
) -> None:
    """Only files go to the list: a word dragged over from the Existing column is an edit."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001

    for name in ("title", "keywords"):
        field = _text_fields(window)[name]
        _drop_on(field, url, text="Osprey")
        assert "Osprey" in _field_text(field)


def test_a_second_pick_replaces_the_one_waiting_on_the_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing your mind mid-scan applies the last pick, not both."""
    a = _jpeg(tmp_path / "a.jpg")  # keywords only
    _add_dir(window, {"a": a})
    monkeypatch.setattr(window._scan, "start", lambda: None)  # noqa: SLF001

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_KEYWORDS}, match_all=True, phrase="keywords"),
    )
    _scan_reports(window, {"a.jpg": {FIELD_KEYWORDS}})
    window._scan._on_finished()  # noqa: SLF001

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert "keywords" in window._status.text()  # noqa: SLF001


def test_a_photo_added_while_the_scan_stops_is_scanned(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop ends the scan it was pressed on, not the reading of photos added after it."""
    started = _stopping_scan(window, monkeypatch)

    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window._scan._on_finished()  # noqa: SLF001

    assert started == [1]


def test_a_stopped_scan_with_nothing_asked_after_it_stays_stopped(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a new request, Stop means stop: no scan starts again by itself."""
    started = _stopping_scan(window, monkeypatch)

    window._scan._on_finished()  # noqa: SLF001

    assert started == []


def test_the_scan_row_only_shows_while_a_scan_runs(window: gui.MainWindow) -> None:
    """The delayed reveal must not pop a progress bar up after the scan it reports has ended."""
    window._scan.show_row()  # noqa: SLF001 - the timer firing with no scan left
    assert window._scan.row.isHidden()  # noqa: SLF001

    window._scan._job.thread = _FakeScanThread(finishes_in_time=True)  # noqa: SLF001
    window._scan.show_row()  # noqa: SLF001
    assert not window._scan.row.isHidden()  # noqa: SLF001

    window._scan.hide_row()  # noqa: SLF001
    window._scan._job.thread = None  # noqa: SLF001
    assert window._scan.row.isHidden()  # noqa: SLF001


def test_flat_list_puts_every_photo_at_one_level(window: gui.MainWindow, tmp_path: Path) -> None:
    """
    Flat drops the folder rows so a column sort runs across the whole list.

    The labels keep the folder each photo came from, or the two DSC_0042.jpg would be
    indistinguishable once the grouping is gone.
    """
    _add_two_shoots(window, tmp_path)

    window.library.view_actions[VIEW_LIST].setChecked(True)

    rows = _top_rows(window)
    assert all(row.data(0, IS_DIR_ROLE) is None for row in rows)
    assert window._tree._folder_rows == {}  # noqa: SLF001
    assert sorted(row.text(0) for row in rows) == [
        str(Path("shoot1") / "DSC_0042.jpg"),
        str(Path("shoot2") / "DSC_0042.jpg"),
    ]


def test_history_survives_the_switch_to_the_flat_list(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A grid visited before the switch is still on the trail once its folder row is gone."""
    first, _second = _add_two_shoots(window, tmp_path)
    _select(window, window._tree._folder_rows[str(first.parent)])  # noqa: SLF001 - opens the grid
    _select(window, window._tree.leaf_for(first))  # noqa: SLF001

    window.library.view_actions[VIEW_LIST].setChecked(True)
    window.review._go_back()  # noqa: SLF001

    assert window._folder_grid.folder == first.parent  # noqa: SLF001
    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001
    # Nothing in the flat list stands for a folder, so no row is left highlighted.
    assert window._tree.currentItem() is None  # noqa: SLF001


def test_apply_skip_file_reports_empty_list(window: gui.MainWindow, tmp_path: Path) -> None:
    """A comment-only (no usable entries) file says so rather than 'Unchecked 0'."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    skip = tmp_path / "empty.txt"
    skip.write_text("# only a comment\n\n", encoding="utf-8")

    window.library._apply_skip_file(skip)  # noqa: SLF001

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert "no usable entries" in window._status.text()  # noqa: SLF001


def test_apply_skip_file_reports_no_matches(window: gui.MainWindow, tmp_path: Path) -> None:
    """A non-empty list that matches nothing reports it, leaving every photo checked."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    skip = tmp_path / "skip.txt"
    skip.write_text("nonexistent.jpg\n", encoding="utf-8")

    window.library._apply_skip_file(skip)  # noqa: SLF001

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert "matched" in window._status.text().lower()  # noqa: SLF001


def test_apply_skip_file_warns_on_unreadable_file(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable skip list pops a warning and changes no selection."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    warned: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args, **_k: warned.append(str(args[-1]))),
    )

    unreadable = tmp_path / "a-folder.txt"
    unreadable.mkdir()
    window.library._apply_skip_file(unreadable)  # noqa: SLF001

    assert warned  # a warning dialog was shown
    assert window._items[str(a)].selected is True  # noqa: SLF001


def test_empty_state_is_shown_at_startup(window: gui.MainWindow) -> None:
    """A fresh window shows the placeholder page, not an empty detail form."""
    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001
    assert "Add photos" in window.review._empty_message.text()  # noqa: SLF001


def test_empty_state_nudges_to_pick_a_photo_once_loaded(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """With photos loaded but none open, the placeholder asks the user to pick one."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window.review.on_current_changed(None, None)

    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001
    assert "Select a photo" in window.review._empty_message.text()  # noqa: SLF001


def test_clear_returns_to_the_empty_state(window: gui.MainWindow, tmp_path: Path) -> None:
    """Clearing the list returns the right pane to the getting-started placeholder."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window.library.clear()

    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001
    assert "Add photos" in window.review._empty_message.text()  # noqa: SLF001


def test_clearing_the_list_empties_the_trail(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clear List leaves nowhere to go back to, so both arrows go gray again."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001

    window.library.clear()

    assert not window.review._back_button.isEnabled()  # noqa: SLF001
    assert not window.review._forward_button.isEnabled()  # noqa: SLF001
    assert window.review._crumb.text() == ""  # noqa: SLF001


def test_finish_after_cancel_resets_working_photos_to_pending(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A cancelled run frees the un-started (still-WORKING) photos and reports the tally."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].status = WORKING  # noqa: SLF001 - never reached before cancel
    window._items[str(b)].status = READY  # noqa: SLF001 - already generated, must survive
    window.runs._cancelling = True  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001

    assert window._items[str(a)].status == PENDING  # noqa: SLF001
    assert window._items[str(b)].status == READY  # noqa: SLF001
    assert "Cancelled" in window._status.text()  # noqa: SLF001
    assert "1 photo not generated" in window._status.text()  # noqa: SLF001


def test_a_read_from_before_the_file_changed_does_not_land(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save or an undo while the read ran makes it stale: the photo is read again."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    monkeypatch.setattr(window.review, "start_open_reads", lambda _item: None)
    window.review._open_location(Location(path=img, is_dir=False))  # noqa: SLF001
    stale = OpenReads(context=ImageContext(), captions={})

    window.review._on_open_reads_done(str(img), item.reads_epoch - 1, stale)  # noqa: SLF001

    assert not item.loaded
    assert not window._detail._title.isEnabled()  # noqa: SLF001 - still waiting for its read


def test_progress_bar_tracks_the_run(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The progress bar appears for a run, ticks once per finished photo, and hides after."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    assert window._run_bar._progress.isHidden()  # noqa: SLF001 - idle: no bar

    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001
    assert not window._run_bar._progress.isHidden()  # noqa: SLF001
    assert window._run_bar._progress.maximum() == 1  # noqa: SLF001
    assert window._run_bar._progress.value() == 0  # noqa: SLF001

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
    assert window._run_bar._progress.value() == 1  # noqa: SLF001

    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started
    assert window._run_bar._progress.isHidden()  # noqa: SLF001


def test_timing_readout_shows_elapsed_then_an_estimate(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The clock beside the bar runs during a generation and disappears when it is over."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    assert window._run_bar._timing.isHidden()  # noqa: SLF001 - idle: no clock

    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001
    assert not window._run_bar._timing.isHidden()  # noqa: SLF001
    # Backdate the start so the readout has something to show without a real wait.
    window._run_bar._started = time.monotonic() - 30  # noqa: SLF001
    window._run_bar._update_timing()  # noqa: SLF001
    assert window._run_bar._timing.text() == "0:30 elapsed"  # noqa: SLF001 - nothing finished yet

    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started
    assert window._run_bar._timing.isHidden()  # noqa: SLF001
    assert window._run_bar._started is None  # noqa: SLF001


def test_timing_readout_estimates_the_remaining_time_mid_run(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Once photos have finished, the readout extrapolates how long the rest will take."""
    window._run_bar.start_clock(4)  # noqa: SLF001
    window._run_bar._started = time.monotonic() - 60  # noqa: SLF001
    window._run_bar._progress.setValue(1)  # noqa: SLF001
    window._run_bar._update_timing()  # noqa: SLF001
    assert window._run_bar._timing.text() == "1:00 elapsed · 3:00 left"  # noqa: SLF001
    window._run_bar.stop_clock()  # noqa: SLF001


def test_advance_progress_ignores_ticks_when_idle(window: gui.MainWindow) -> None:
    """A late signal from a torn-down run must not move a bar that belongs to nothing."""
    before = window._run_bar._progress.value()  # noqa: SLF001
    window._run_bar.advance()  # noqa: SLF001
    assert window._run_bar._progress.value() == before  # noqa: SLF001


def test_scan_options_hold_extensions_and_recursion(window: gui.MainWindow) -> None:
    """The Add menu's scan options carry the folder-scan settings with the GUI defaults."""
    assert window.library.extensions.text() == DEFAULT_GUI_EXTENSIONS
    assert window.library.recursive.isChecked()


def test_long_tooltips_are_wrapped_into_lines(window: gui.MainWindow) -> None:
    """Tooltips are hard-wrapped, since Qt draws a long plain-text one as a single wide line."""
    tip = window._save_options_menu.backup.toolTip()  # noqa: SLF001
    assert "\n" in tip
    assert max(len(line) for line in tip.splitlines()) <= TOOLTIP_WIDTH


def test_scan_results_fill_the_tagged_column(window: gui.MainWindow, tmp_path: Path) -> None:
    """A finished metadata scan paints the Tagged column and records the fields."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(3) == ""  # unknown until the scan reports

    window._scan._on_done({str(img): {FIELD_TITLE, FIELD_KEYWORDS}})  # noqa: SLF001

    assert leaf.text(3) == "TK"
    assert window._items[str(img)].known_fields == {FIELD_TITLE, FIELD_KEYWORDS}  # noqa: SLF001


def test_remove_items_tells_a_running_scan_to_skip_them(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Removing photos hands them to the scan in flight, so it stops reading them."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    worker = workers.MetadataScanWorker([a, b])
    window._scan._job.worker = worker  # noqa: SLF001

    window.library.remove_items([str(a)])

    assert list(worker._live_paths()) == [b]  # noqa: SLF001


def test_a_detached_thread_is_freed_only_once_it_has_stopped(qapp: QApplication) -> None:
    """
    A detached thread must not be freed while it is still winding down.

    A thread emits finished before it destroys the worker that deleteLater left on it, and that
    teardown calls back into the thread's Python wrapper. Freeing the thread straight from finished
    let the main thread free that wrapper at the same time: Remove Unchecked crashed the app when a
    thumbnail decode it had detached came to an end.
    """
    busy = threading.Event()
    thread = _ProbeThread()
    thread.started.connect(lambda: busy.wait(5.0), Qt.ConnectionType.DirectConnection)
    thread.start()

    threads.release_thread(
        thread,
        timeout_ms=1,
        detached_event="test_thread_detached",
        level="DEBUG",
    )
    # Hold the thread between finished and its exit, as a slow worker teardown would.
    thread.finished.connect(lambda: time.sleep(0.2), Qt.ConnectionType.DirectConnection)
    busy.set()

    deadline = time.monotonic() + 5.0
    while not thread.stopped_when_freed:
        assert time.monotonic() < deadline, "the detached thread was never freed"
        QApplication.processEvents()
    assert thread.stopped_when_freed == [True]


def test_the_exit_drain_gives_up_on_a_thread_that_does_not_stop(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The exit drain waits within its deadline, never for good.

    A Harmonize or a scan stuck in an ExifTool call kept the process alive after the window closed,
    since the drain waited for it with no limit.
    """
    monkeypatch.setattr(threads, "_DETACHED_THREADS", set())
    release = threading.Event()
    _detached_busy_thread(release)
    started = time.monotonic()

    assert threads.drain_detached_threads(timeout_ms=50) == 1
    assert time.monotonic() - started < _DRAIN_BUDGET_SECONDS

    release.set()
    assert threads.drain_detached_threads(timeout_ms=5000) == 0


def test_a_leaked_thread_fails_its_own_test_only(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exit drain of a later launch() waited for it too, and that test then failed as well."""
    monkeypatch.setattr(threads, "_DETACHED_THREADS", set())
    leaked = _FakeScanThread(finishes_in_time=False)
    threads.release_thread(leaked, timeout_ms=0, detached_event="test_thread_detached")

    assert _set_aside_leftover_threads(timeout_ms=0) == 1

    assert threads.drain_detached_threads(timeout_ms=0) == 0
    leaked.finish()
    assert leaked.deleted


def test_the_exit_drain_frees_every_thread_that_stops_in_time(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threads that stop within the deadline are all freed, so the process can exit normally."""
    monkeypatch.setattr(threads, "_DETACHED_THREADS", set())
    release = threading.Event()
    _detached_busy_thread(release)
    _detached_busy_thread(release)
    release.set()

    assert threads.drain_detached_threads() == 0


def test_the_app_ends_the_process_when_threads_outlive_the_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Threads still running after the drain end the process with os._exit, not a normal return.

    A normal return lets interpreter shutdown destroy the running QThread, and Qt aborts for that.
    """
    exits: list[int] = []
    monkeypatch.setattr(gui_app, "drain_detached_threads", lambda: 2)
    monkeypatch.setattr(gui_app.logger, "remove", lambda: None)
    monkeypatch.setattr(gui_app.os, "_exit", exits.append)

    gui_app._drain_threads_or_exit(3)  # noqa: SLF001

    assert exits == [3]


def test_the_app_returns_normally_once_every_thread_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing left running, the process exits the normal way."""
    exits: list[int] = []
    monkeypatch.setattr(gui_app, "drain_detached_threads", lambda: 0)
    monkeypatch.setattr(gui_app.os, "_exit", exits.append)

    gui_app._drain_threads_or_exit(0)  # noqa: SLF001

    assert exits == []


def _launch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run the launch sequence with an event loop that ends at once; return the warnings shown."""
    warned: list[str] = []
    styles: list[str] = []

    def end_loop(*_args: object) -> int:
        for widget in QApplication.topLevelWidgets():
            if widget.isVisible():
                widget.close()
        return 0

    monkeypatch.setenv("PATH", os.environ["PATH"])  # launch extends it; put back after the test
    monkeypatch.setenv("PHOTO_TAGGER_LANG", "en")
    monkeypatch.setattr(gui_app, "login_shell_path", lambda: "")
    monkeypatch.setattr(gui_app, "setup_logging", lambda **_k: None)
    monkeypatch.setattr(gui_app.telemetry, "set_locale_hint", lambda _name: None)
    monkeypatch.setattr(gui.MainWindow, "maybe_show_telemetry_notice", lambda _self: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(str(args[-1])))
    monkeypatch.setattr(QApplication, "exec", end_loop)
    # Qt would restyle every window that earlier tests left behind: minutes late in a full run.
    monkeypatch.setattr(QApplication, "setStyleSheet", lambda _app, sheet: styles.append(sheet))
    assert gui.launch([]) == 0
    assert styles == [gui_app.stylesheet()]
    return warned


def test_a_launch_with_a_leftover_thread_fails_its_test_and_not_the_run(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The app's own exit would end pytest partway with status 0, and CI read that as a pass."""
    monkeypatch.setattr(gui_app, "drain_detached_threads", lambda: 1)
    monkeypatch.setattr(gui_app.logger, "remove", lambda: None)

    with pytest.raises(pytest.fail.Exception, match="end the whole pytest run"):
        _launch(monkeypatch)


def test_the_app_says_when_the_config_file_cannot_be_used(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Started from Finder, the window ran on the built-in settings and only the log said so."""
    config = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    config.write_text('[output\nsidecar_mode = "none"\n', encoding="utf-8")
    [broken] = _launch(monkeypatch)
    assert "config.toml is not valid TOML" in broken

    config.unlink()
    [missing] = _launch(monkeypatch)
    assert "config.toml, which is not a file" in missing

    config.write_text('[output]\nsidecar_mode = "none"\n', encoding="utf-8")
    assert _launch(monkeypatch) == []


def test_the_app_says_which_settings_of_the_config_file_it_cannot_use(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo here changes what a save writes, and where; only the log named it."""
    config = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    config.write_text(
        '[output]\nsidecar_mode = "none"\nsidecar_overrides = ["dng=embed", "tif=both"]\n'
        '[copyright]\ncopyright_notice = "(c) {shot_at} Ana"\n',
        encoding="utf-8",
    )

    [problems] = _launch(monkeypatch)

    assert "dng=embed" in problems
    assert "tif=both" not in problems
    assert "{shot_at}" in problems

    # Without Write Copyright no save needs the notice, so its error stops nothing.
    config.write_text(
        '[output]\nwrite_copyright = false\n[copyright]\ncopyright_notice = "(c) {shot_at} Ana"\n',
        encoding="utf-8",
    )
    assert _launch(monkeypatch) == []


def test_settings_are_saved_into_the_file_the_environment_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """With the named file missing, a save went into the user's own config file instead."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(tmp_path / "named.toml"))
    assert config_target() == tmp_path / "named.toml"

    monkeypatch.delenv("PHOTO_TAGGER_CONFIG")
    assert config_target() == tmp_path / "xdg" / "photo-tagger" / "config.toml"


def test_a_runner_runs_its_job_and_join_empties_the_slot(qapp: QApplication) -> None:
    """The worker's signals reach the owner, and join waits for the thread and frees the slot."""
    owner = _Listener()
    runner = threads.WorkerRunner[_GatedWorker](owner)
    gate = threading.Event()
    worker = _GatedWorker(gate)
    worker.said.connect(owner.hear)
    runner.start(worker)
    assert runner.running
    gate.set()
    _pump_until(lambda: owner.heard == ["hello"])

    runner.join()

    assert not runner.running
    assert runner.worker is None


def test_a_released_job_cannot_reach_its_owner_any_more(qapp: QApplication) -> None:
    """
    A job let go of mid-run is cut loose, so its late result never reaches the owner.

    A detached scan or build that ended later used to report into whatever ran by then.
    """
    owner = _Listener()
    runner = threads.WorkerRunner[_GatedWorker](owner)
    gate = threading.Event()
    worker = _GatedWorker(gate)
    worker.said.connect(owner.hear)
    runner.start(worker, quit_when_done=True)

    runner.release(timeout_ms=1, detached_event="test_runner_detached", level="DEBUG")
    assert not runner.running
    gate.set()
    threads.drain_detached_threads(timeout_ms=5000)
    QApplication.processEvents()

    assert owner.heard == []


def test_a_runner_that_keeps_its_signals_still_delivers_late_results(qapp: QApplication) -> None:
    """A thumbnail job keeps its connections: a late thumbnail is still the right one."""
    owner = _Listener()
    runner = threads.WorkerRunner[_GatedWorker](owner, cut_loose=False)
    gate = threading.Event()
    worker = _GatedWorker(gate)
    worker.said.connect(owner.hear)
    runner.start(worker, quit_when_done=True)

    runner.release(timeout_ms=1, detached_event="test_runner_detached", level="DEBUG")
    gate.set()
    _pump_until(lambda: owner.heard == ["hello"])


def test_waiting_on_a_runner_never_needs_the_ui_event_loop(qapp: QApplication) -> None:
    """
    Wait() returns once the job ends, with the UI thread blocked in it the whole time.

    The undo dialog's shutdown waited for a thread whose quit was queued to the very event loop the
    wait blocked, and closing the window hung for good. The stop handler still runs after.
    """
    owner = _Listener()
    runner = threads.WorkerRunner[_GatedWorker](owner)
    gate = threading.Event()
    runner.start(_GatedWorker(gate), quit_when_done=True, on_stopped=owner.on_stopped)
    gate.set()

    runner.wait()  # no processEvents: the quit must not depend on the UI thread

    assert runner.thread is not None
    assert runner.thread.isFinished()
    _pump_until(lambda: owner.stopped == 1)
    runner.join()


def test_stop_scan_stops_its_pending_progress_row(window: gui.MainWindow) -> None:
    """The row's timer fired after close, into a window that was going away."""
    window._scan._show_timer.start()  # noqa: SLF001

    window._scan.stop()  # noqa: SLF001

    assert not window._scan._show_timer.isActive()  # noqa: SLF001


def test_stop_scan_deletes_immediately_when_it_finishes_in_time(
    window: gui.MainWindow,
) -> None:
    """The common case (the scan finishes within the grace period) cleans up right away."""
    fake_thread = _FakeScanThread(finishes_in_time=True)
    window._scan._job.thread = fake_thread  # noqa: SLF001
    window._scan._job.worker = workers.MetadataScanWorker([])  # noqa: SLF001

    window._scan.stop()  # noqa: SLF001

    assert window._scan._job.thread is None  # noqa: SLF001
    assert window._scan._job.worker is None  # noqa: SLF001
    assert fake_thread.quit_called
    assert fake_thread.deleted
    assert not fake_thread.finished_slots


def test_stop_scan_detaches_instead_of_blocking_when_still_running(
    window: gui.MainWindow,
) -> None:
    """
    ScanController.stop must not block the caller forever on a scan that will not finish soon.

    Regression test: a single batched exiftool call cannot be cancelled mid-flight, so a large
    folder (or a hung exiftool) used to freeze closeEvent/_clear until the whole scan finished.
    """
    fake_thread = _FakeScanThread(finishes_in_time=False)
    window._scan._job.thread = fake_thread  # noqa: SLF001
    window._scan._job.worker = workers.MetadataScanWorker([])  # noqa: SLF001

    window._scan.stop()  # noqa: SLF001 - must return promptly, not block for _SCAN_STOP_TIMEOUT_MS

    assert window._scan._job.thread is None  # noqa: SLF001 - detached, not waited on further
    assert window._scan._job.worker is None  # noqa: SLF001
    assert fake_thread.quit_called
    assert not fake_thread.deleted  # never force-deleted while still running

    fake_thread.finish()

    assert fake_thread.deleted  # the cleanup waited until it actually finished


def test_a_detached_scan_finishing_leaves_a_newer_scan_alone(
    window: gui.MainWindow,
) -> None:
    """
    A scan the timeout detached must not take the next scan down with it.

    It keeps running after stop() lets go, and _on_finished tears down whatever scan is current when
    it fires, so a late finish used to quit and discard an unrelated live one.
    """
    stale = workers.MetadataScanWorker([])
    stale.done.connect(window._scan._on_done)  # noqa: SLF001
    stale.finished.connect(window._scan._on_finished)  # noqa: SLF001
    stale_thread = _FakeScanThread(finishes_in_time=False)
    window._scan._job.thread = stale_thread  # noqa: SLF001
    window._scan._job.worker = stale  # noqa: SLF001
    window._scan.stop()  # noqa: SLF001 - detaches; `stale` runs on

    live_thread = _FakeScanThread(finishes_in_time=True)
    window._scan._job.thread = live_thread  # noqa: SLF001
    window._scan._job.worker = workers.MetadataScanWorker([])  # noqa: SLF001

    stale.finished.emit()
    stale_thread.finish()

    assert window._scan._job.thread is live_thread  # noqa: SLF001
    assert not live_thread.quit_called


def test_failed_status_is_painted_red(window: gui.MainWindow, tmp_path: Path) -> None:
    """A failed photo's Status cell turns red so it stands out in a long list."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window.runs._on_file_failed(str(img), "boom")  # noqa: SLF001
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    brush = leaf.data(2, Qt.ItemDataRole.ForegroundRole)
    assert brush is not None
    assert brush.color().name() == "#f85149"


def test_description_boxes_grow_only_with_content(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short description keeps its box short; a long one grows it up to the cap."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    short = window._detail._description.minimumHeight()  # noqa: SLF001 - setFixedHeight sets min=max
    window._detail._description.setPlainText("line\n" * 40)  # noqa: SLF001

    grown = window._detail._description.minimumHeight()  # noqa: SLF001
    assert grown > short
    assert grown <= 140  # noqa: PLR2004 - the documented cap


def test_a_late_signal_from_a_released_build_reaches_nothing(window: gui.MainWindow) -> None:
    """The progress line went straight to the label, so the teardown's disconnect missed it."""

    class _Build(QObject):
        progress = Signal(str)

    dialog = window._builder_dialog  # noqa: SLF001
    worker = _Build()
    worker.progress.connect(dialog._on_progress)  # noqa: SLF001
    dialog._job.worker = worker  # noqa: SLF001
    dialog._status.setText("Done.")  # noqa: SLF001

    dialog._teardown()  # noqa: SLF001
    worker.progress.emit("Counting...")

    assert dialog._status.text() == "Done."  # noqa: SLF001


def test_a_batch_that_still_has_failures_says_so(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save's tally counts what it wrote, so the photos it never got need their own line."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].status = FAILED  # noqa: SLF001
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)

    window.runs._continue_after_run()  # noqa: SLF001
    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert "1 photo failed" in window._status.text()  # noqa: SLF001


def test_starting_a_build_needs_a_source(window: gui.MainWindow) -> None:
    """With neither the photo list nor an export there is nothing to count."""
    window._builder_dialog._from_photos.setChecked(False)  # noqa: SLF001
    window._builder_dialog._export.setText("")  # noqa: SLF001

    window._builder_dialog._start()  # noqa: SLF001

    assert window._builder_dialog._job.thread is None  # noqa: SLF001
    assert "Pick a source" in window._builder_dialog._status.text()  # noqa: SLF001


def test_a_finished_build_offers_to_use_the_file(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Building a vocabulary and then having to go and choose it would be two steps too many."""
    listing = _keyword_file(tmp_path)
    window._builder_dialog._built = listing  # noqa: SLF001

    # The window fixture answers every question dialog with Yes.
    window._builder_dialog._on_done("Wrote 2 keyword(s) to keywords.txt, dropped 0.", 2)  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary_path == listing  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary.match("ospreys") == "Osprey"  # noqa: SLF001


def test_a_hand_fix_of_the_flagged_words_clears_the_flag(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Fixing the words by hand takes the note away, and the photo out of the mixed-script pass."""
    img = _jpeg(tmp_path / "a.jpg")
    window.library.add_inputs([img])
    item = window._items[str(img)]  # noqa: SLF001
    item.title = "Decorated陶笛"
    item.foreign_terms = ["陶笛"]
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    assert window.review.current is item

    window._detail._title.setText("Decorated Ocarina")  # noqa: SLF001
    window.commit_current()

    assert item.foreign_terms == []
    assert window._detail._review_note.text() == ""  # noqa: SLF001


def test_insert_goes_to_the_field_holding_the_cursor(window: gui.MainWindow) -> None:
    """A copyright sign belongs in XMP as often as in the notice, so the cursor decides."""
    _focus_copyright(window, window._copyright_dialog._rights_field)  # noqa: SLF001

    _copyright_button(window, "©").click()

    assert window._copyright_dialog._rights_field.text() == "©"  # noqa: SLF001
    assert window._copyright_dialog._notice_field.text() == ""  # noqa: SLF001
    window._copyright_dialog.close()  # noqa: SLF001


def test_insert_leaves_the_typing_where_it_was(window: gui.MainWindow) -> None:
    """The button takes no focus, so the next keystroke still lands in the field."""
    _focus_copyright(window, window._copyright_dialog._rights_field)  # noqa: SLF001

    _copyright_button(window, "©").click()

    assert QApplication.focusWidget() is window._copyright_dialog._rights_field  # noqa: SLF001
    window._copyright_dialog.close()  # noqa: SLF001


def test_features_are_counted_where_they_are_used(window: gui.MainWindow, tmp_path: Path) -> None:
    """Using a feature counts it, and counts as time in use."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window.library._set_all_checked(checked=False)  # noqa: SLF001
    window.library._invert_checked()  # noqa: SLF001
    assert window._usage.features["select"] == 2  # noqa: SLF001, PLR2004 - two uses
    assert window._usage.clock.split(time.monotonic() + 1).engaged > 0  # noqa: SLF001


def test_a_photo_the_scan_could_not_read_is_not_scanned_again_and_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable photo stays unknown, but it does not restart the scan in an endless loop."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window._scan.stop()  # noqa: SLF001
    window._items[str(img)].known_fields = None  # noqa: SLF001
    window._scan._tried = {str(img)}  # noqa: SLF001 - an earlier scan tried it and read nothing
    _patch_gui(monkeypatch, "MetadataScanWorker", lambda _paths: pytest.fail("scanned again"))

    # The real method: the fixture stubs it out for every other test.
    ScanController.start(window._scan)  # noqa: SLF001

    assert window._scan._job.thread is None  # noqa: SLF001


def test_clear_forgets_which_photos_the_scan_tried(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Photos added again after Clear are read again, not skipped as already tried."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window._scan._tried = {str(img)}  # noqa: SLF001

    window.library.clear()

    assert window._scan._tried == set()  # noqa: SLF001


def test_a_stopped_scan_marks_nothing_as_tried(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop means the photos it had not reached were never tried, so a later scan reads them."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window._items[str(img)].known_fields = None  # noqa: SLF001
    window._scan._batch = {str(img)}  # noqa: SLF001
    window._scan._cancelled = True  # noqa: SLF001

    window._scan._on_finished()  # noqa: SLF001

    assert str(img) not in window._scan._tried  # noqa: SLF001


def test_a_finished_scan_marks_what_it_could_not_read(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that ran to its end and still read nothing for a photo leaves it out of the next."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window._items[str(img)].known_fields = None  # noqa: SLF001
    window._scan._batch = {str(img)}  # noqa: SLF001

    window._scan._on_finished()  # noqa: SLF001

    assert str(img) in window._scan._tried  # noqa: SLF001


def test_a_photo_added_again_while_the_scan_ran_is_read_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scan in flight skips a removed photo, so the finish must not count it as tried."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    key = str(img)
    window._scan._batch = {key}  # noqa: SLF001 - the scan in flight had it

    window.library._forget_items([key])  # noqa: SLF001 - removed mid-scan...
    _add_dir(window, {"a": img})  # ...and added back before the scan ended
    window._items[key].known_fields = None  # noqa: SLF001
    window._scan._on_finished()  # noqa: SLF001

    assert key not in window._scan._tried  # noqa: SLF001


def test_plain_text_labels_and_safe_tooltip(window: gui.MainWindow) -> None:
    """Untrusted labels stay plain text and HTML-like tooltips are escaped."""
    from photo_tagger.gui.widgets import safe_tooltip  # noqa: PLC0415

    assert window._detail._error_banner.textFormat() == Qt.TextFormat.PlainText  # noqa: SLF001
    assert window._status.textFormat() == Qt.TextFormat.PlainText  # noqa: SLF001
    assert safe_tooltip("plain text") == "plain text"
    escaped = safe_tooltip("<img src=x><b>boom</b>")
    assert "&lt;img src=x&gt;&lt;b&gt;boom&lt;/b&gt;" in escaped


def test_a_warning_shows_a_server_s_html_as_text(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An nginx error page in an error rendered as HTML in the message box."""
    from photo_tagger.gui import common  # noqa: PLC0415

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, text: shown.append(text))

    common.show_warning(None, "Could not list models", '<h1>502</h1>\n<img src="x">')

    assert shown == ['<p>&lt;h1&gt;502&lt;/h1&gt;<br>&lt;img src="x"&gt;</p>']


def test_a_photo_is_read_for_every_template_tag_the_session_has_used(
    window: gui.MainWindow,
) -> None:
    """
    A tag typed, dropped, and typed again still finds its source on a photo opened in between.

    Read for the current template only, that photo went without the tag, and the tag, already
    counted as read, was not read for it again: its copyright preview lacked the city.
    """
    window.review._field_tags_read = ("XMP-photoshop:City",)  # noqa: SLF001 - an earlier template's

    assert "XMP-photoshop:City" in window.review._template_tags()  # noqa: SLF001


def test_a_quoted_boolean_in_the_config_counts_as_for_a_run(qapp: QApplication) -> None:
    """A quoted "false" switched its option on, and then left the default."""
    raw = {"recursive": "false", "video": {"videos": "no"}, "gui": {"save_after_generating": "yes"}}
    window = gui.MainWindow(raw_config=raw)
    try:
        assert not window.library.recursive.isChecked()
        assert window.library.videos_to_save() is False
        assert window.autosave_action.isChecked()
    finally:
        window.close()


@pytest.mark.parametrize(
    "raw",
    [
        {"extensions": ["jpg", "cr3"]},
        {"recursive": "maybe"},
        {"video": {"videos": "maybe"}},
        {"video": {"video_ext": ["mp4"]}},
        {"video": {"video_live_photos": "maybe"}},
        {"video": True},
        {"gui": {"save_after_generating": "maybe"}},
        {"gui": True},
    ],
    ids=str,
)
def test_a_config_value_of_the_wrong_type_leaves_the_default(
    qapp: QApplication,
    raw: dict[str, object],
) -> None:
    """A list kept the window from opening."""
    window = gui.MainWindow(raw_config=raw)
    try:
        library = window.library
        assert library.extensions.text() == DEFAULT_GUI_EXTENSIONS
        assert library.recursive.isChecked()
        assert library.videos_to_save() is DEFAULT_VIDEOS
        assert library.live_photos is False
        assert set(DEFAULT_VIDEO_EXTENSIONS.split(",")) <= set(library.scan_extensions().split(","))
        assert not window.autosave_action.isChecked()
    finally:
        window.close()
