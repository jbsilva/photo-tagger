# mypy: ignore-errors
"""Headless window tests: the background read of what the photos carry, and what waits for it."""

import os
from collections.abc import Iterator
from itertools import batched
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _criterion,
    _grid_order,
    _jpeg,
    _leaf_order,
    _open_grid,
    _patch_gui,
    _scan_reports,
    _stopping_scan,
    _stub_reads,
)
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
)

from photo_tagger import gui, metadata
from photo_tagger.gui import (
    select_menu,
    workers,
)
from photo_tagger.gui.common import COL_TYPE
from photo_tagger.gui_state.columns import SORT_TYPE
from photo_tagger.metadata import (
    FIELD_TITLE,
)


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_an_uncheck_stopped_stays_dropped_when_a_photo_restarts_the_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo added after Stop restarts the scan, but not the uncheck Stop was pressed on."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    started: list[int] = []
    monkeypatch.setattr(window._scan, "start", lambda: started.append(1))  # noqa: SLF001
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )
    started.clear()
    started = _stopping_scan(window, monkeypatch)

    other = tmp_path / "more"
    other.mkdir()
    _add_dir(window, {"b": _jpeg(other / "b.jpg")})
    window._scan._on_finished()  # noqa: SLF001

    assert started == [1]
    assert window._scan._pending is None  # noqa: SLF001
    assert "Stopped reading metadata" in window._status.text()  # noqa: SLF001


def test_metadata_scan_worker_emits_each_batch_with_progress(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The worker reports a batch at a time, keyed by path string, and ticks progress for each.

    Emitting per batch is what fills the Tagged column as the read runs, instead of leaving the list
    blank until a whole library has been read.
    """
    paths = [Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")]
    _patch_gui(
        monkeypatch,
        "iter_field_presence",
        # The middle batch stands in for one exiftool could not read at all.
        lambda scanned, **_: (
            metadata.PresenceBatch(1, {} if path.name == "b.jpg" else {path: {FIELD_TITLE}})
            for path in scanned
        ),
    )
    results: list[dict] = []
    ticks: list[tuple[int, int]] = []
    worker = workers.MetadataScanWorker(paths)
    worker.done.connect(results.append)
    worker.progress.connect(lambda done, total: ticks.append((done, total)))

    worker.run()

    assert results == [{str(paths[0]): {FIELD_TITLE}}, {str(paths[2]): {FIELD_TITLE}}]
    assert ticks == [(0, 3), (1, 3), (2, 3), (3, 3)]  # the unread batch still advances the bar


def test_metadata_scan_worker_looks_for_the_sidecar_of_each_photo(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo that ExifTool cannot read may have a sidecar all the same."""
    paths = [_jpeg(tmp_path / f"{name}.jpg") for name in "abc"]
    (tmp_path / "b.xmp").write_text("<x/>", encoding="utf-8")
    _patch_gui(
        monkeypatch,
        "iter_field_presence",
        lambda scanned, **_: (
            metadata.PresenceBatch(len(batch), {}) for batch in batched(scanned, 2, strict=False)
        ),
    )
    found: list[dict[str, bool]] = []
    worker = workers.MetadataScanWorker(paths)
    worker.sidecars.connect(found.append)

    worker.run()

    a, b, c = map(str, paths)
    assert found == [{a: False, b: True}, {c: False}]


def test_the_scan_finds_the_sidecars_without_exiftool(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing ExifTool ended the scan at its first batch, and no photo got its mark."""
    paths = [
        _jpeg(tmp_path / f"{number}.jpg") for number in range(metadata.PRESENCE_BATCH_SIZE + 1)
    ]
    paths[0].with_suffix(".xmp").write_text("<x/>", encoding="utf-8")
    paths[-1].with_suffix(".xmp").write_text("<x/>", encoding="utf-8")

    def missing() -> str:
        message = "exiftool"
        raise FileNotFoundError(message)

    monkeypatch.setattr(metadata.exiftool_io, "find_exiftool", missing)
    found: dict[str, bool] = {}
    worker = workers.MetadataScanWorker(paths)
    worker.sidecars.connect(found.update)

    worker.run()

    assert found.keys() == set(map(str, paths))
    assert [path for path, present in found.items() if present] == [str(paths[0]), str(paths[-1])]


def test_metadata_scan_worker_stops_after_the_batch_in_flight(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping ends the read at the next batch boundary, leaving the rest of the list unread."""
    worker = workers.MetadataScanWorker([Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")])

    def batches(scanned: list[Path], **_: object) -> Iterator[metadata.PresenceBatch]:
        for path in scanned:
            worker.stop()  # the UI thread pressing Stop while the read is under way
            yield metadata.PresenceBatch(1, {path: set()})

    _patch_gui(monkeypatch, "iter_field_presence", batches)
    results: list[dict] = []
    worker.done.connect(results.append)

    worker.run()

    assert results == [{str(Path("/a.jpg")): set()}]


def test_metadata_scan_worker_skips_photos_dropped_while_it_reads(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A folder removed mid-scan stops being read, and leaves the progress total behind it.

    Regression test: the scan used to work from the list it was handed, so removing a folder of
    19000 photos out of 19500 still read all 19500 of them, and the bar still counted to 19500.
    """
    keep = [Path("/keep/0.jpg"), Path("/keep/1.jpg")]
    gone = [Path(f"/gone/{index}.jpg") for index in range(3)]
    worker = workers.MetadataScanWorker([keep[0], *gone, keep[1]])

    def batches(scanned: Iterator[Path], **_: object) -> Iterator[metadata.PresenceBatch]:
        for path in scanned:
            if path == keep[0]:
                worker.drop(gone)  # the UI thread removing that folder from the list
            yield metadata.PresenceBatch(1, {path: set()})

    _patch_gui(monkeypatch, "iter_field_presence", batches)
    read: list[str] = []
    ticks: list[tuple[int, int]] = []
    worker.done.connect(read.extend)
    worker.progress.connect(lambda done, total: ticks.append((done, total)))

    worker.run()

    assert read == list(map(str, keep))
    assert ticks == [(0, 5), (1, 2), (2, 2)]  # the removed folder leaves the total at once


def test_on_scan_finished_does_not_restart_a_scan_once_closing(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that finishes after closeEvent already ran must not kick off a new one."""
    started: list[object] = []
    monkeypatch.setattr(window._scan, "start", lambda: started.append(1))  # noqa: SLF001
    window._closing = True  # noqa: SLF001

    window._scan._on_finished()  # noqa: SLF001

    assert not started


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


def test_a_photo_saved_while_the_scan_read_it_is_read_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scan reported what it read before the save: the photo stayed in the Untagged filter."""
    photo = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": photo})
    item, scan = window._items[str(photo)], window._scan  # noqa: SLF001
    scan.stop()
    item.known_fields = None
    scan._batch = {str(photo)}  # noqa: SLF001
    monkeypatch.setattr(type(scan._job), "running", property(lambda _self: True))  # noqa: SLF001

    window.runs.saves.written.emit(item)
    _scan_reports(window, {"a.jpg": set()})

    assert item.known_fields is None
    assert str(photo) not in scan._batch  # noqa: SLF001 - so the next scan takes it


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
