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

from gui_helpers import _add_dir, _criterion, _jpeg, _patch_gui, _stopping_scan
from PySide6.QtWidgets import QApplication

from photo_tagger import gui, metadata
from photo_tagger.gui import workers
from photo_tagger.metadata import FIELD_TITLE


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
        lambda scanned: (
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

    assert results == [{"/a.jpg": {FIELD_TITLE}}, {"/c.jpg": {FIELD_TITLE}}]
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
        lambda scanned: (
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

    def batches(scanned: list[Path]) -> Iterator[metadata.PresenceBatch]:
        for path in scanned:
            worker.stop()  # the UI thread pressing Stop while the read is under way
            yield metadata.PresenceBatch(1, {path: set()})

    _patch_gui(monkeypatch, "iter_field_presence", batches)
    results: list[dict] = []
    worker.done.connect(results.append)

    worker.run()

    assert results == [{"/a.jpg": set()}]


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

    def batches(scanned: Iterator[Path]) -> Iterator[metadata.PresenceBatch]:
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

    assert read == ["/keep/0.jpg", "/keep/1.jpg"]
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
