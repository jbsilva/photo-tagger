# mypy: ignore-errors
"""Headless window tests: the preview and the full-screen viewer."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _drain_preview,
    _drain_viewer,
    _grid_order,
    _jpeg,
    _opened_viewers,
    _patch_gui,
    _select,
    _show_active,
    _stub_reads,
    _viewer,
)
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QKeyEvent,
    QNativeGestureEvent,
    QPointingDevice,
    QScreen,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QWidget,
)

from photo_tagger import gui, image_io
from photo_tagger.gui import (
    photo_preview,
    viewer,
    workers,
)
from photo_tagger.gui.widgets import ClickableLabel
from photo_tagger.gui_state.viewer import MAX_ZOOM, ZOOM_STEP


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_viewer_cache_holds_one_photo_at_a_time(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The viewer's decode is kept for the last photo only, so long sessions do not grow."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})

    opened = _opened_viewers(monkeypatch)
    for path in (a, b, b):
        _select(window, window._tree.leaf_for(path))  # noqa: SLF001
        window._detail.preview.clicked.emit()  # noqa: SLF001
        _drain_viewer(window)
        assert window._detail.preview._viewer_cache[0] == str(path)  # noqa: SLF001
    assert [title for title, _width in opened] == ["a.jpg", "b.jpg", "b.jpg"]

    # Removing the cached photo drops its pixmap with it.
    window.library.remove_items([str(b)])
    assert window._detail.preview._viewer_cache is None  # noqa: SLF001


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
