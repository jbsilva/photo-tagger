# mypy: ignore-errors
"""Headless tests of the PySide6 window with videos: listing, generating, and saving one."""

import hashlib
import os
import shutil
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
pytest.importorskip("av")

# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fakes import fake_agent_factory
from gui_helpers import (
    _drain_generation,
    _drain_viewer,
    _jpeg,
    _save_one,
    _select,
    _services,
    _use_services,
)
from PySide6.QtWidgets import QApplication, QFileDialog

from photo_tagger import gui
from photo_tagger.gui import library_panel, photo_preview, viewer, workers
from photo_tagger.gui_state.items import READY, SAVED
from photo_tagger.gui_state.runs import WatchSettings


pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool binary not on PATH"),
]

_CLIP = Path(__file__).resolve().parent.parent / "data" / "video" / "landscape.mp4"
_FRAMES = 4  # [video] video_frames, below the default so the pane is seen to take it


@pytest.fixture
def card(tmp_path: Path) -> Path:
    """Return a folder with a photo and a video."""
    folder = tmp_path / "card"
    folder.mkdir()
    _jpeg(folder / "IMG.jpg")
    shutil.copy(_CLIP, folder / "CLIP.mp4")
    return folder


def _names(window: gui.MainWindow) -> list[str]:
    return sorted(Path(path).name for path in window._items)  # noqa: SLF001


def test_a_folder_lists_its_videos_only_with_the_box_checked(
    window: gui.MainWindow,
    card: Path,
) -> None:
    """Include videos adds the video types to the File types the scan takes."""
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(False)
    window.library.add_inputs([card])
    assert _names(window) == ["IMG.jpg"]

    window.library.videos.setChecked(True)
    window.library.add_inputs([card])

    assert _names(window) == ["CLIP.mp4", "IMG.jpg"]


def test_the_file_picker_offers_videos_with_the_box_checked(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Add Photos filters by what a scan takes, so a video is not greyed out in the picker."""
    seen: list[str] = []

    def pick(_parent: object, _title: str, _folder: str, filters: str) -> tuple[list[str], str]:
        seen.append(filters)
        return [], ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", pick)
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)

    window.library.choose_files()

    assert "*.mp4" in seen[0].split(";;")[0]


def test_a_video_is_generated_with_a_video_agent_and_saved_to_a_sidecar(
    window: gui.MainWindow,
    card: Path,
) -> None:
    """The model is asked about the sheet; the save writes CLIP.mp4.xmp and leaves the video."""
    clip = card / "CLIP.mp4"
    before = hashlib.sha256(clip.read_bytes()).hexdigest()
    media: list[str] = []
    build = fake_agent_factory(keywords=("Eagle",))

    def create_agent(*args: object, **kwargs: object) -> object:
        media.append(str(kwargs.get("media", "photo")))
        return build(*args, **kwargs)

    _use_services(
        window,
        _services(create_agent=create_agent, open_exiftool=lambda: nullcontext(None)),
    )
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([card])
    _drain_live_check(window)
    item = window._items[str(clip.resolve())]  # noqa: SLF001

    window.runs.run_generation([item])
    _drain_generation(window, timeout=30.0)

    assert item.status == READY
    assert "video" in media
    _select(window, window._tree.leaf_for(item.path))  # noqa: SLF001
    _save_one(window, timeout=30.0)

    assert item.status == SAVED
    assert (card / "CLIP.mp4.xmp").exists()
    assert hashlib.sha256(clip.read_bytes()).hexdigest() == before


def test_the_box_is_checked_by_default(window: gui.MainWindow) -> None:
    """A folder of photos and clips lists both, as the CLI's scan takes both."""
    assert window.library.videos.isEnabled()
    assert window.library.videos.isChecked()


def test_the_box_is_greyed_out_without_pyav(qapp: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without PyAV (the macOS app) a video can be neither shown nor tagged: say why."""
    monkeypatch.setattr(library_panel, "videos_available", lambda: False)
    window = gui.MainWindow(raw_config={"video": {"videos": True}})
    try:
        box = window.library.videos
        assert (box.isEnabled(), box.isChecked()) == (False, False)
        assert "video extra" in box.toolTip()
        # Save Defaults keeps the CLI's setting rather than the greyed-out box; telemetry reports
        # what the window does.
        assert window._values_to_save().videos is True  # noqa: SLF001
        assert window._telemetry.telemetry_settings().videos is False  # noqa: SLF001
    finally:
        window.close()


_LIVE = Path(__file__).resolve().parent.parent / "data" / "video" / "live_photo"


@pytest.fixture
def live_card(tmp_path: Path) -> Path:
    """Return a copy of a Live Photo: a still and its motion clip."""
    return Path(shutil.copytree(_LIVE, tmp_path / "live"))


def _drain_live_check(window: gui.MainWindow, timeout: float = 10.0) -> None:
    """Pump the event loop until the Live Photo check is over (or fail on the deadline)."""
    deadline = time.monotonic() + timeout
    while window.library._live_check.running or window.library._live_queue:  # noqa: SLF001
        assert time.monotonic() < deadline, "the Live Photo check never finished"
        QApplication.processEvents()


def test_a_folder_scan_leaves_out_the_clip_of_a_live_photo(
    window: gui.MainWindow,
    live_card: Path,
) -> None:
    """As the CLI's folder scan does: the still already shows the moment."""
    statuses: list[str] = []
    window.library.status.connect(statuses.append)
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)

    window.library.add_inputs([live_card])
    _drain_live_check(window)

    assert _names(window) == ["IMG_0001.JPG"]
    assert any("Live Photo clip" in line for line in statuses)


def test_a_clip_named_by_hand_stays(window: gui.MainWindow, live_card: Path) -> None:
    """A clip dropped or picked by itself was asked for, as one named with --input is."""
    window.library.add_inputs([live_card / "IMG_0001.MOV"], picked=True)
    _drain_live_check(window)

    assert _names(window) == ["IMG_0001.MOV"]


def test_clear_drops_a_live_photo_check_in_flight(window: gui.MainWindow, live_card: Path) -> None:
    """A late result must not remove a clip the user adds by hand after the clear."""
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([live_card])

    window.library.clear()

    assert not window.library._live_check.running  # noqa: SLF001
    assert not window.library._live_queue  # noqa: SLF001


def test_generate_waits_for_the_live_photo_check_then_runs_without_the_clip(
    window: gui.MainWindow,
    live_card: Path,
) -> None:
    """The check may yet take the clip out: the run starts when it is over, on what is left."""
    _use_services(
        window,
        _services(create_agent=fake_agent_factory(), open_exiftool=lambda: nullcontext(None)),
    )
    statuses: list[str] = []
    window.runs.status.connect(statuses.append)
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([live_card])
    still = window._items[str((live_card / "IMG_0001.JPG").resolve())]  # noqa: SLF001
    clip = window._items[str((live_card / "IMG_0001.MOV").resolve())]  # noqa: SLF001

    window.runs.run_generation([still, clip])
    assert not window.runs.busy()
    assert any("Live Photo check" in line for line in statuses)

    _drain_live_check(window)
    _drain_generation(window, timeout=30.0)

    assert still.status == READY
    assert _names(window) == ["IMG_0001.JPG"]


def _hold_live_check(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> threading.Event:
    """Add the card with the model stubbed; its Live Photo check waits for the returned event."""
    gate = threading.Event()
    real = workers.find_live_photo_videos
    monkeypatch.setattr(
        workers,
        "find_live_photo_videos",
        lambda paths: real(paths) if gate.wait(10.0) else [],
    )
    _use_services(
        window,
        _services(create_agent=fake_agent_factory(), open_exiftool=lambda: nullcontext(None)),
    )
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([live_card])
    return gate


@pytest.mark.parametrize("click_again", [False, True], ids=["one-click", "two-clicks"])
def test_text_typed_while_a_generate_waits_for_the_check_stays(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    click_again: bool,
) -> None:
    """The click came before the text; a second one, to add a photo, does not give the text up."""
    gate = _hold_live_check(window, live_card, monkeypatch)
    still, clip = (
        window._items[str((live_card / name).resolve())]  # noqa: SLF001
        for name in ("IMG_0001.JPG", "IMG_0001.MOV")
    )
    _select(window, window._tree.leaf_for(still.path))  # noqa: SLF001

    window.runs.run_generation([still, clip])
    window._detail._title.setText("Typed after the click")  # noqa: SLF001
    if click_again:
        window.runs.run_generation([still, clip])
    gate.set()
    _drain_live_check(window)
    _drain_generation(window, timeout=30.0)

    assert (still.title, still.description) == ("Typed after the click", "D")


def test_a_second_generate_during_the_check_joins_the_first(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It took the first one's place, and the photos of the first stayed pending for good."""
    gate = _hold_live_check(window, live_card, monkeypatch)
    still, clip = (
        window._items[str((live_card / name).resolve())]  # noqa: SLF001
        for name in ("IMG_0001.JPG", "IMG_0001.MOV")
    )

    window.runs.run_generation([still, clip])
    window.runs.run_generation([clip])
    gate.set()
    _drain_live_check(window)
    _drain_generation(window, timeout=30.0)

    assert still.status == READY


def test_clear_drops_a_generate_that_waits_for_the_check(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The clear started the run it should drop: a model call for each photo just removed."""
    gate = _hold_live_check(window, live_card, monkeypatch)
    window.runs.run_generation(list(window._items.values()))  # noqa: SLF001
    gate.set()

    window.library.clear()
    started = window.runs.busy()
    _drain_generation(window, timeout=30.0)

    assert not started
    assert _names(window) == []


def test_a_check_that_crashes_still_lets_a_waiting_generate_run(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error the read does not expect must not hold the clips, or Generate, for the session."""
    monkeypatch.setattr(workers, "find_live_photo_videos", _raise_runtime_error)
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([live_card])

    _drain_live_check(window)

    assert window.library.in_live_photo_check() == frozenset()
    assert _names(window) == ["IMG_0001.JPG", "IMG_0001.MOV"]


def _raise_runtime_error(_paths: object) -> object:
    msg = "unexpected"
    raise RuntimeError(msg)


def test_a_clip_removed_and_added_back_by_hand_during_the_check_stays(
    window: gui.MainWindow,
    live_card: Path,
) -> None:
    """Added by hand, it was asked for: the late answer of the first check must not remove it."""
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([live_card])
    clip = live_card / "IMG_0001.MOV"
    window.library.remove_items([str(clip.resolve())])
    window.library.add_inputs([clip], picked=True)

    _drain_live_check(window)

    assert _names(window) == ["IMG_0001.JPG", "IMG_0001.MOV"]


def test_clips_found_during_a_run_leave_the_list_when_it_ends(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A removal under a run would skew its tally, so the clip waits for the run to end."""
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([live_card])
    monkeypatch.setattr(window.runs, "busy", lambda: True)
    _drain_live_check(window)
    assert _names(window) == ["IMG_0001.JPG", "IMG_0001.MOV"]

    monkeypatch.setattr(window.runs, "busy", lambda: False)
    window.runs.after_run()

    assert _names(window) == ["IMG_0001.JPG"]


def test_what_waited_for_an_undo_goes_ahead_when_the_undo_ends(
    window: gui.MainWindow,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check ended under the undo: its clip and the Generate stayed until some later run."""
    gate = _hold_live_check(window, live_card, monkeypatch)
    still, clip = (
        window._items[str((live_card / name).resolve())]  # noqa: SLF001
        for name in ("IMG_0001.JPG", "IMG_0001.MOV")
    )
    window.runs.run_generation([still, clip])
    undo = window._undo_dialog  # noqa: SLF001
    monkeypatch.setattr(undo, "writing", lambda: True)
    gate.set()
    _drain_live_check(window)
    assert _names(window) == ["IMG_0001.JPG", "IMG_0001.MOV"]

    monkeypatch.setattr(undo, "writing", lambda: False)
    undo.idle.emit()
    _drain_generation(window, timeout=30.0)

    assert _names(window) == ["IMG_0001.JPG"]
    assert still.status == READY


def test_the_config_can_keep_the_clips(qapp: object, live_card: Path) -> None:
    """[video] video_live_photos = true takes the clips, in the window as on the CLI."""
    window = gui.MainWindow(raw_config={"video": {"videos": True, "video_live_photos": True}})
    try:
        window.library.extensions.setText("jpg")
        window.library.add_inputs([live_card])

        assert not window.library._live_check.running  # noqa: SLF001
        assert _names(window) == ["IMG_0001.JPG", "IMG_0001.MOV"]
    finally:
        window.close()


@pytest.mark.parametrize(("live_photos", "expected"), [(False, 1), (True, 2)])
def test_the_watch_leaves_out_the_clips_unless_asked(
    qapp: object,
    live_card: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    live_photos: bool,
    expected: int,
) -> None:
    """A watched card fills with Live Photos; each clip would cost a model call for nothing."""
    files = sorted(live_card.iterdir())
    monkeypatch.setattr(workers, "watch_batches", lambda *_args, **_kwargs: iter([files]))
    worker = workers.WatchWorker(
        WatchSettings(folders=(live_card,), extensions="jpg,mov", live_photos=live_photos),
    )
    batches: list[list[Path]] = []
    worker.batch.connect(batches.append)

    worker.run()

    assert [len(batch) for batch in batches] == [expected]


def _spy_sheets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int | None]]:
    """Record the size and the frame count of each decode the workers make."""
    seen: list[tuple[int, int | None]] = []
    real = workers.preview_jpeg

    def spy(path: Path, *, max_size: int, sheet_frames: int | None = None) -> bytes:
        seen.append((max_size, sheet_frames))
        return real(path, max_size=max_size, sheet_frames=sheet_frames)

    monkeypatch.setattr(workers, "preview_jpeg", spy)
    return seen


def test_the_viewer_builds_a_video_sheet_off_the_window_thread(
    qapp: object,
    card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 4K sheet takes seconds: the viewer opens when it is built, with the run's frame count."""
    seen = _spy_sheets(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(
        viewer.ImageViewerDialog,
        "exec",
        lambda self: opened.append(self.windowTitle()),
    )
    window = gui.MainWindow(raw_config={"video": {"video_frames": _FRAMES}})
    try:
        window.library.add_inputs([card / "CLIP.mp4"], picked=True)
        _select(window, window._tree.leaf_for((card / "CLIP.mp4").resolve()))  # noqa: SLF001

        window._detail.preview.clicked.emit()  # noqa: SLF001
        assert opened == []
        assert "contact sheet" in window.status_text()
        _drain_viewer(window)

        assert opened == ["CLIP.mp4"]
        assert "contact sheet" not in window.status_text()  # it is built
        assert (photo_preview._VIEWER_MAX, _FRAMES) in seen  # noqa: SLF001
        assert all(frames == _FRAMES for _size, frames in seen)
    finally:
        window.close()


def test_the_viewer_stays_shut_for_a_video_left_while_its_sheet_was_built(
    window: gui.MainWindow,
    card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opening another photo meanwhile means the user moved on: no viewer pops up over it."""
    opened: list[str] = []
    monkeypatch.setattr(
        viewer.ImageViewerDialog,
        "exec",
        lambda self: opened.append(self.windowTitle()),
    )
    window.library.extensions.setText("jpg")
    window.library.videos.setChecked(True)
    window.library.add_inputs([card])
    _select(window, window._tree.leaf_for((card / "CLIP.mp4").resolve()))  # noqa: SLF001
    window._detail.preview.clicked.emit()  # noqa: SLF001

    _select(window, window._tree.leaf_for((card / "IMG.jpg").resolve()))  # noqa: SLF001
    # Back on the clip to edit it, without a click on the preview: still no viewer.
    _select(window, window._tree.leaf_for((card / "CLIP.mp4").resolve()))  # noqa: SLF001
    _drain_viewer(window)

    assert opened == []


def test_a_message_that_came_while_a_sheet_was_built_stays(
    window: gui.MainWindow,
    card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the line about the sheet goes when the sheet is done."""
    monkeypatch.setattr(viewer.ImageViewerDialog, "exec", lambda _self: None)
    window.library.add_inputs([card / "CLIP.mp4"], picked=True)
    _select(window, window._tree.leaf_for((card / "CLIP.mp4").resolve()))  # noqa: SLF001
    window._detail.preview.clicked.emit()  # noqa: SLF001
    window._detail.status.emit("Saved 1 photo.")  # noqa: SLF001

    _drain_viewer(window)

    assert window.status_text() == "Saved 1 photo."


def test_a_sheet_built_for_a_removed_video_is_not_kept(
    window: gui.MainWindow,
    card: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file may change before it is added back: its late sheet must not be shown then."""
    monkeypatch.setattr(viewer.ImageViewerDialog, "exec", lambda _self: None)
    window.library.add_inputs([card / "CLIP.mp4"], picked=True)
    key = str((card / "CLIP.mp4").resolve())
    _select(window, window._tree.leaf_for(Path(key)))  # noqa: SLF001
    window._detail.preview.clicked.emit()  # noqa: SLF001

    window.library.remove_items([key])
    _drain_viewer(window)

    assert window._detail.preview._viewer_cache is None  # noqa: SLF001
