# mypy: ignore-errors
"""Helpers shared by the GUI tests in tests/gui: photos, stubs, and ways to drive the window."""

import importlib
import os
import pkgutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fakes import fake_agent, fake_agent_factory
from pydantic_ai import BinaryContent
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QMenu,
    QPushButton,
    QTreeWidgetItem,
)

from photo_tagger import gui, metadata, telemetry
from photo_tagger.gui import (
    threads,
    viewer,
    workers,
)
from photo_tagger.gui.scan_controller import ScanController
from photo_tagger.gui.services import GuiServices
from photo_tagger.gui_state import previews as gui_previews
from photo_tagger.gui_state.items import (
    READY,
    ProposalSnapshot,
)
from photo_tagger.gui_state.selection import (
    TaggedCriterion,
)
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_TITLE,
    SOURCE_SIDECAR,
    CaptionValue,
    FieldSources,
    ImageContext,
)
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.pipeline import (
    analysis as pipeline_analysis,
    analyzer as pipeline_analyzer,
    answers as pipeline_answers,
    batch as pipeline_batch,
    passes as pipeline_passes,
    photo as pipeline_photo,
    pixels as pipeline_pixels,
    sessions as pipeline_sessions,
)
from photo_tagger.vocabulary import (
    build as vocabulary_build,
)
from photo_tagger.vocabulary.trim import (
    KeywordCensus,
)


# Leaked threads that still run. Freeing the Python object of one would abort the process.
_LEFTOVER_THREADS: list[object] = []


def _set_aside_leftover_threads(timeout_ms: int) -> int:
    """
    Wait for the detached threads, and return how many still run after *timeout_ms*.

    Those leave the set that the app's exit drain waits for. Left there, one leak would also fail
    each later test that runs launch().
    """
    threads.drain_detached_threads(timeout_ms)
    leftover = threads._DETACHED_THREADS.copy()  # noqa: SLF001
    _LEFTOVER_THREADS.extend(leftover)
    threads._DETACHED_THREADS.clear()  # noqa: SLF001
    return len(leftover)


def _gui_modules() -> list[ModuleType]:
    """Return every module of the gui package, so a check or a patch can cover them all."""
    return [
        importlib.import_module(f"{gui.__name__}.{info.name}")
        for info in pkgutil.iter_modules(gui.__path__)
    ]


def _patch_gui(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    """
    Replace *name* in every GUI module (and shared core pipeline/vocabulary modules) importing it.

    A module binds what it imports under its own name, so a patch only takes where it lands in the
    module that makes the call. Patching every one keeps a test from depending on which module that
    is, and failing when none has the name catches a patch that would otherwise quietly do nothing.
    """
    targets = [
        *_gui_modules(),
        # The window's previews go through it: a photo's to the image loader, a video's to PyAV.
        gui_previews,
        pipeline_analysis,
        pipeline_analyzer,
        pipeline_answers,
        pipeline_batch,
        pipeline_passes,
        pipeline_photo,
        pipeline_pixels,
        pipeline_sessions,
        vocabulary_build,
    ]
    patched = [module for module in targets if hasattr(module, name)]
    assert patched, f"no GUI module uses {name}"
    for module in patched:
        monkeypatch.setattr(module, name, value)


def _jpeg(path: Path) -> Path:
    """Write a tiny real JPEG so previews and exiftool have something to act on."""
    # Imported lazily so this module only needs Pillow when the GUI tests actually run.
    from PIL import Image  # noqa: PLC0415

    buf = BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buf, format="JPEG")
    path.write_bytes(buf.getvalue())
    return path


def _stub_reads(
    monkeypatch: pytest.MonkeyPatch,
    *,
    keywords: list[str],
    captions: dict[str, list[CaptionValue]] | None = None,
) -> None:
    """
    Patch the exiftool-backed reads so tests need no exiftool binary.

    *captions* overrides the per-field breakdown the detail pane reads, for a test that cares which
    file a value came from or what it shadows; by default both fields come from the sidecar alone.
    """
    found = captions or {
        FIELD_TITLE: [CaptionValue("Old Title", SOURCE_SIDECAR)],
        FIELD_DESCRIPTION: [CaptionValue("Old caption.", SOURCE_SIDECAR)],
    }
    _patch_gui(monkeypatch, "read_caption_values", lambda _p, **_k: found)
    _patch_gui(
        monkeypatch,
        "read_image_context",
        lambda _p, **_kwargs: ImageContext(
            existing_keywords=KeywordSet(subject=keywords),
            existing_title="Old Title",
            existing_description="Old caption.",
        ),
    )


def _stub_save_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the batch save's shared ExifTool out of the tests; the writes themselves are stubbed."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))


def _drain_save(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Pump the event loop until the background save finishes (or fail on the deadline)."""
    deadline = time.monotonic() + timeout
    while window.runs.saves._batch_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the background save never finished"
        QApplication.processEvents()


def _run_undo(window: gui.MainWindow, *, dry_run: bool, timeout: float = 10.0) -> None:
    """Start an undo in the dialog and pump the event loop until its worker is done."""
    dialog = window._undo_dialog  # noqa: SLF001
    dialog._run(dry_run=dry_run)  # noqa: SLF001
    deadline = time.monotonic() + timeout
    while dialog.busy():
        assert time.monotonic() < deadline, "the undo never finished"
        QApplication.processEvents()


def _add_dir(window: gui.MainWindow, files: dict[str, Path]) -> None:
    """Set jpg extensions and add the directory the files live in."""
    folder = next(iter(files.values())).parent
    window.library.extensions.setText("jpg")
    window.library.add_inputs([folder])


def _select(window: gui.MainWindow, item: QTreeWidgetItem | None) -> None:
    """Select a tree item, asserting it was actually found first, and wait for its reads."""
    assert item is not None
    window._tree.setCurrentItem(item)  # noqa: SLF001
    _drain_open(window)


def _drain_open(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Pump the event loop until the reads of the photo just opened have landed."""
    deadline = time.monotonic() + timeout
    while window.review._open_reads_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the open reads never finished"
        QApplication.processEvents()


def _check_state(window: gui.MainWindow, path: Path) -> Qt.CheckState:
    """Return the rendered checkbox state of *path*'s tree leaf (asserting it exists)."""
    leaf = window._tree.leaf_for(path)  # noqa: SLF001
    assert leaf is not None
    return leaf.checkState(0)


def _leaf_order(window: gui.MainWindow) -> list[str]:
    """Return the file-leaf names under the single top folder, in display order."""
    top = window._tree.topLevelItem(0)  # noqa: SLF001
    assert top is not None
    return [top.child(i).text(0) for i in range(top.childCount())]


def _scan_reports(window: gui.MainWindow, by_name: dict[str, set[str]]) -> None:
    """Report a finished metadata scan over the whole list, fields keyed by filename."""
    window._scan._on_done(  # noqa: SLF001
        {key: set(by_name.get(Path(key).name, set())) for key in window._items},  # noqa: SLF001
    )


def _criterion(required: set[str], *, match_all: bool, phrase: str) -> TaggedCriterion:
    """Build one "already tagged" rule, the way a Select-menu preset holds it."""
    return TaggedCriterion(frozenset(required), match_all=match_all, phrase=phrase)


def _stopping_scan(window: gui.MainWindow, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """
    Put *window* in a scan that Stop is winding down, and record the scans started after it.

    While a scan thread exists, the real ScanController.start runs, which only notes the request.
    Once it is gone, a start is recorded and stands in for a new scan thread.
    """
    started: list[int] = []

    def start() -> None:
        if window._scan._job.thread is not None:  # noqa: SLF001
            ScanController.start(window._scan)  # noqa: SLF001
            return
        started.append(1)
        window._scan._job.thread = _FakeScanThread(finishes_in_time=True)  # noqa: SLF001

    monkeypatch.setattr(window._scan, "start", start)  # noqa: SLF001
    window._scan._job.thread = _FakeScanThread(finishes_in_time=True)  # noqa: SLF001
    window._scan._job.worker = workers.MetadataScanWorker([])  # noqa: SLF001
    window._scan.cancel()  # noqa: SLF001
    return started


def _add_two_shoots(window: gui.MainWindow, tmp_path: Path) -> tuple[Path, Path]:
    """Add two subfolders that each hold a photo of the same name, recursively."""
    first = tmp_path / "shoot1" / "DSC_0042.jpg"
    second = tmp_path / "shoot2" / "DSC_0042.jpg"
    for path in (first, second):
        path.parent.mkdir(parents=True, exist_ok=True)
        _jpeg(path)
    window.library.extensions.setText("jpg")
    window.library.recursive.setChecked(True)
    window.library.add_inputs([tmp_path])
    return first, second


def _top_rows(window: gui.MainWindow) -> list[QTreeWidgetItem]:
    """Return the tree's top-level rows."""
    tree = window._tree  # noqa: SLF001
    return [tree.topLevelItem(index) for index in range(tree.topLevelItemCount())]


def _search(window: gui.MainWindow, text: str) -> None:
    """Type into the search box and let its debounce fire at once."""
    window.library.search.setText(text)
    window.library._apply_search()  # noqa: SLF001


def _select_submenu(window: gui.MainWindow, label: str) -> QMenu:
    """Return the Select menu's submenu titled *label* (asserting it is there)."""
    found = [
        action.menu()
        for action in window.library.select_menu.actions()
        if action.menu() is not None and action.menu().title() == label
    ]
    assert found, f"no {label} submenu"
    return found[0]


def _patch_save_dialog(monkeypatch: pytest.MonkeyPatch, path: Path | str) -> None:
    """Replace the save-file dialog so it returns *path* without opening a real dialog."""
    _patch_gui(
        monkeypatch,
        "QFileDialog",
        SimpleNamespace(getSaveFileName=lambda *_a, **_k: (str(path), "CSV files (*.csv)")),
    )


def _two_ready_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    """Add two checked photos that both carry a proposal, ready for a batch save."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    _add_dir(window, {"a": a, "b": b})
    for path in (a, b):
        item = window._items[str(path)]  # noqa: SLF001
        item.proposal = ProposalSnapshot(title="T")
        item.title = "T"
        _propose_keywords(window, path, ["Eagle"])
        # Scanned and found bare, so the Tagged column may trust what a save writes.
        item.known_fields = set()
    return a, b


def _propose_keywords(window: gui.MainWindow, path: Path, keywords: list[str]) -> None:
    """Give a photo *keywords* as the model's own: set apart from them, they count as typed."""
    item = window._items[str(path)]  # noqa: SLF001
    item.proposal = replace(item.proposal or ProposalSnapshot(), keywords=tuple(keywords))
    item.keywords = list(keywords)


def _capture_write(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Patch write_metadata to record its positional keywords and keyword arguments."""
    captured: dict[str, object] = {}

    def fake_write(path: Path, keywords: object, **kwargs: object) -> bool:
        captured["path"] = path
        captured["keywords"] = keywords
        captured.update(kwargs)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    return captured


def _raise_oserror(*_args: object, **_kwargs: object) -> None:
    """Stand in for a Popen that cannot start the program it was given."""
    message = "Exec format error"
    raise OSError(message)


def _drain_preview(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Pump the event loop until the detail pane's preview job is over."""
    deadline = time.monotonic() + timeout
    while window._detail.preview._job.worker is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the preview never finished"
        QApplication.processEvents()


def _drain_viewer(window: gui.MainWindow, timeout: float = 30.0) -> None:
    """Pump the event loop until the viewer's picture is there (or fail on the deadline)."""
    detail = window._detail  # noqa: SLF001
    deadline = time.monotonic() + timeout
    while detail.preview._viewer_job.running or detail.preview._viewer_wanted is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the viewer's picture never came"
        QApplication.processEvents()


def _opened_viewers(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Record the title and the picture's width of each viewer, which then closes at once."""
    opened: list[tuple[str, int]] = []
    monkeypatch.setattr(
        viewer.ImageViewerDialog,
        "exec",
        lambda self: opened.append((self.windowTitle(), self._source.width())),
    )
    return opened


# Generous next to the 250 ms _stop_thumbs allows, but far under the 10 s decode the test holds
# open: the assertion is "it detached", not a timing measurement.
_STOP_THUMBS_BUDGET_S = 2.0


def _grid_order(window: gui.MainWindow) -> list[str]:
    """Return the thumbnail filenames in the grid, in display order."""
    view = window._folder_grid.view  # noqa: SLF001
    return [view.item(i).text() for i in range(view.count())]


def _open_grid(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: tuple[str, ...] = ("a.jpg", "b.jpg"),
) -> dict[str, Path]:
    """Add a folder of photos and open its thumbnail grid, with no background jobs."""
    files = {name: _jpeg(tmp_path / name) for name in names}
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, files)
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - the folder node
    return files


def _services(**fakes: object) -> GuiServices:
    """Return the real services, with *fakes* in place of the named ones."""
    return replace(GuiServices.real(), **fakes)


def _use_services(window: gui.MainWindow, services: GuiServices) -> None:
    """Hand the window's jobs *services* in place of the real model, ExifTool, and alerts."""
    window._services = services  # noqa: SLF001 - what MainWindow(services=...) sets


def _stub_generation(monkeypatch: pytest.MonkeyPatch) -> GuiServices:
    """
    Stand the model and the photo's reads in, and return the services a run must be given.

    The model is a real pydantic-ai agent over a FunctionModel that answers T, D, and Eagle.
    """

    @contextmanager
    def _fake_helper(et: object = None) -> Iterator[object]:
        # None, not a stand-in: the window hands it to the real metadata reads, which then start
        # their own ExifTool, while the stubbed reads below never look at it.
        yield et

    _patch_gui(monkeypatch, "managed_helper", _fake_helper)
    _patch_gui(
        monkeypatch,
        "read_image_context",
        lambda _p, **_kwargs: ImageContext(
            existing_keywords=KeywordSet(subject=["Beach"]),
            existing_title="Old",
            existing_description="Old caption.",
        ),
    )
    _patch_gui(
        monkeypatch,
        "prepare_image_for_agent",
        lambda *_a, **_k: BinaryContent(data=b"x", media_type="image/jpeg"),
    )
    return _services(create_agent=fake_agent_factory(), open_exiftool=lambda: nullcontext(None))


def _gated_agent(gate: threading.Event) -> Callable[..., object]:
    """Return an agent factory that waits for *gate*, so a test can act while a run goes on."""

    def build(*_args: object, **_kwargs: object) -> object:
        gate.wait(10.0)
        return fake_agent()

    return build


def _unwrapped(tip: str) -> str:
    """Join a wrapped tooltip back into one line, so tests can assert on its wording."""
    return " ".join(tip.split())


class _ProbeThread(QThread):
    """A QThread that notes, each time it is freed, whether it had fully stopped by then."""

    def __init__(self) -> None:
        super().__init__()
        self.stopped_when_freed: list[bool] = []

    def deleteLater(self) -> None:  # noqa: N802 - Qt override.
        self.stopped_when_freed.append(self.wait(0))
        super().deleteLater()


# Far above the 50 ms deadline, so only a drain that ignores its deadline fails the check.
_DRAIN_BUDGET_SECONDS = 5.0


def _detached_busy_thread(release: threading.Event) -> QThread:
    """Start a thread that runs until *release* is set, and detach it the way a timeout does."""
    thread = QThread()
    thread.started.connect(lambda: release.wait(10.0), Qt.ConnectionType.DirectConnection)
    thread.start()
    threads.release_thread(thread, timeout_ms=1, detached_event="test_detached", level="DEBUG")
    return thread


class _GatedWorker(QObject):
    """A job that says one word once *gate* opens, then ends: enough to drive a WorkerRunner."""

    said = Signal(str)
    finished = Signal()

    def __init__(self, gate: threading.Event) -> None:
        super().__init__()
        self._gate = gate

    def run(self) -> None:
        self._gate.wait(5.0)
        self.said.emit("hello")
        self.finished.emit()


class _Listener(QObject):
    """Owns a runner and records what reaches it, on the UI thread."""

    def __init__(self) -> None:
        super().__init__()
        self.heard: list[str] = []
        self.stopped = 0

    def hear(self, word: str) -> None:
        self.heard.append(word)

    def on_stopped(self) -> None:
        self.stopped += 1


def _pump_until(condition: Callable[[], bool]) -> None:
    """Run the event loop until *condition* holds, failing after a few seconds."""
    deadline = time.monotonic() + 5.0
    while not condition():
        assert time.monotonic() < deadline, "the condition never came true"
        QApplication.processEvents()


class _FakeScanThread(QObject):
    """
    Stands in for a QThread without starting one, so tests stay fast and deterministic.

    Exposes only what ScanController.stop touches: quit(), wait(ms), isFinished(), deleteLater(),
    and a finished signal with connect(). It is a QObject because release_thread calls setParent.
    """

    def __init__(self, *, finishes_in_time: bool) -> None:
        super().__init__()
        self._finishes_in_time = finishes_in_time
        self.quit_called = False
        self.deleted = False
        self.finished_slots: list[Callable[[], None]] = []
        self.finished = SimpleNamespace(connect=self.finished_slots.append)

    def quit(self) -> None:
        self.quit_called = True

    def wait(self, _timeout_ms: int | None = None) -> bool:
        return self._finishes_in_time

    def finish(self) -> None:
        """
        Stop at last, as a detached thread does later.

        A test that detaches one must call it.
        """
        self._finishes_in_time = True
        for slot in self.finished_slots:
            slot()

    def isFinished(self) -> bool:  # noqa: N802 - Qt naming convention
        return False  # a fake that finishes in time is freed before anyone asks

    def deleteLater(self) -> None:  # noqa: N802 - Qt naming convention
        self.deleted = True


def _keyword_file(tmp_path: Path, text: str = "Animal|Bird|Osprey\nSunset\n") -> Path:
    """Write a small vocabulary file, the shape a Lightroom export or a build produces."""
    path = tmp_path / "keywords.txt"
    path.write_text(text, encoding="utf-8")
    return path


def _save_one(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Press Save This Photo, and pump the event loop until its background write is over."""
    window.runs.saves.save_current()
    deadline = time.monotonic() + timeout
    while window.runs.saves._single_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the save never finished"
        QApplication.processEvents()


def _drain_harmonize(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Pump the event loop until the background harmonization finishes."""
    deadline = time.monotonic() + timeout
    while window.runs._harmonize_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the harmonization never finished"
        QApplication.processEvents()


def _save_two_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    """Save two photos for real enough that a sidecar lands on disk and is recorded."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)

    def fake_write(path: Path, *_a: object, **_k: object) -> bool:
        path.with_suffix(".xmp").write_text("<xmp/>", encoding="utf-8")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    window.runs.saves.save_selected()
    _drain_save(window)
    return a, b


def _begin_batch(window: gui.MainWindow, keys: list[str], *, by_watch: bool = False) -> None:
    """
    Start a generation batch the way _run_generation does, over the photos named by *keys*.

    The save the batch owes is decided here, from Save After Generating as it is now (or the watch,
    with *by_watch*), so a test sets that toggle first.
    """
    window.runs._chain.begin(  # noqa: SLF001
        [],
        use_cache=True,
        autosave=by_watch or window._autosave_action.isChecked(),  # noqa: SLF001
        autosave_by_watch=by_watch,
    )
    window.runs._generated_keys = keys  # noqa: SLF001


def _ready_pair_for_autosave(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    """Two generated photos waiting to be written, with the toggle on and only *a* in the run."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    for path in (a, b):
        window._items[str(path)].status = READY  # noqa: SLF001
    window._autosave_action.setChecked(True)  # noqa: SLF001
    _begin_batch(window, [str(a)])  # b was generated by an earlier run
    return a, b


def _settled(path: Path) -> Path:
    """Write a photo whose mtime is old enough for the watcher to call it finished."""
    _jpeg(path)
    stamp = time.time() - 60
    os.utime(path, (stamp, stamp))
    return path


def _census() -> KeywordCensus:
    """Build a small keyword count, like reading a library's photos would produce."""
    census = KeywordCensus()
    census.add(["Animal", "Bird"], weight=5)
    census.add(["Sunset"], weight=4)
    census.add(["Fluke"], weight=1)
    return census


def _viewer(qapp: QApplication, size: tuple[int, int] = (400, 300)) -> viewer.ImageViewerDialog:
    """Build a viewer over a solid-color pixmap of *size*, laid out but never shown modally."""
    from PySide6.QtGui import QColor, QPixmap  # noqa: PLC0415

    pixmap = QPixmap(*size)
    pixmap.fill(QColor("red"))
    dialog = viewer.ImageViewerDialog(None, Path("/photos/a.jpg"), pixmap)
    dialog.resize(200, 200)
    dialog.show()
    QApplication.processEvents()
    return dialog


_GUI_MIXED = InferenceResult(
    title="Decorated陶笛",
    description="A陶笛 on a white surface.",
    keywords=["陶笛<Wind Instrument"],
)


_GUI_REPAIRED = InferenceResult(
    title="Decorated Ocarina",
    description="An ocarina on a white surface.",
    keywords=["Ocarina<Wind Instrument"],
)


class _SharedPacer:
    """A pacer a watch hands its batches: it remembers its listener, its pauses, and its rests."""

    def __init__(self) -> None:
        self.rested_seconds = 30.0
        self.rests_taken = 1
        self.listener: object = None
        self.listeners: list[object] = []
        self.paused = 0

    def listen(self, on_rest: object) -> None:
        self.listener = on_rest
        self.listeners.append(on_rest)

    def wait_before_next(self) -> bool:
        self.rested_seconds += 5.0
        self.rests_taken += 1
        return True

    def pause(self) -> None:
        self.paused += 1


def _taken(year: int, **more: str) -> FieldSources:
    """
    Return what a photo taken in *year* carries, plus *more* tags, in the photo and its sidecar.

    Both files, so the values count whichever of them the Write To mode saves to.
    """
    values = {"EXIF:DateTimeOriginal": f"{year}:05:04 10:00:00"}
    values |= {tag.replace("_", ":", 1): value for tag, value in more.items()}
    return FieldSources(image=values, sidecar=values)


def _fill_copyright(
    window: gui.MainWindow,
    *,
    artist: str = "Ada Lovelace",
    notice: str = "Copyright (c) {year} {artist}",
    rights: str = "",
    marked: bool | None = True,
) -> None:
    """Type into the Copyright dialog's fields the way a user would."""
    dialog = window._copyright_dialog  # noqa: SLF001
    dialog._artist_field.setText(artist)  # noqa: SLF001
    dialog._notice_field.setText(notice)  # noqa: SLF001
    dialog._rights_field.setText(rights)  # noqa: SLF001
    dialog._marked_box.setCurrentIndex(dialog._marked_box.findData(marked))  # noqa: SLF001


def _copyright_button(window: gui.MainWindow, text: str) -> QPushButton:
    """Find one of the Copyright dialog's Insert buttons by the text it types."""
    buttons = window._copyright_dialog.findChildren(QPushButton)  # noqa: SLF001
    return next(button for button in buttons if button.text() == text)


def _focus_copyright(window: gui.MainWindow, field: QLineEdit) -> None:
    """Put the keyboard cursor in one of the dialog's template fields."""
    dialog = window._copyright_dialog  # noqa: SLF001
    dialog.show()
    dialog.activateWindow()
    QApplication.processEvents()
    field.setFocus()
    QApplication.processEvents()


_PACED_PHOTOS = 3


def _capture_beacons(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record every event the window hands to telemetry.emit."""
    sent: list[object] = []
    monkeypatch.setattr(telemetry, "emit", lambda event, **_k: sent.append(event))
    return sent


def _drain_generation(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Pump the event loop until the background generation finishes (or fail on the deadline)."""
    deadline = time.monotonic() + timeout
    while window.runs._generate_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the background generation never finished"
        QApplication.processEvents()


def _window_with_missing_prompt(tmp_path: Path) -> gui.MainWindow:
    """Build a window whose [artifacts] prompt_file cannot be read."""
    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    raw = {"artifacts": {"prompt_file": str(tmp_path / "missing_prompt.txt")}}
    return gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))


def _show_active(window: gui.MainWindow) -> None:
    """Put the window on screen as the active one, without which no widget has the focus."""
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
