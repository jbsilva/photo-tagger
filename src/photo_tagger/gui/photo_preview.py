# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The preview of the photo on show, and the full-size viewer that it opens."""

from collections import OrderedDict
lazy from collections.abc import Callable
lazy from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QSizePolicy

from photo_tagger.config import is_video
from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.viewer import ImageViewerDialog
from photo_tagger.gui.widgets import ClickableLabel, scale_for_screen
from photo_tagger.gui.workers import ThumbnailWorker
from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _, gettext_noop


# The on-screen preview in the detail pane. Not what the model sees: that is
# [inference] jpeg_dimensions, read into MainWindow._model_image_size.
_PREVIEW_MAX = 640
# Cap cached detail previews so browsing thousands of photos cannot grow RAM without bound.
_MAX_PREVIEW_CACHE = 200
# What the full-size viewer decodes to. Large enough that zooming in shows real detail (more than
# a 5K display can put up at once), small enough to decode a RAW file in about a second.
_VIEWER_MAX = 3200
# How long a photo change waits for the preview decode in flight before it lets it go: the decode
# of one big RAW takes seconds, and the result is no longer wanted.
_STOP_TIMEOUT_MS = 250
_BUILDING_SHEET = gettext_noop("Building the contact sheet to view...")


class PhotoPreview(ClickableLabel):
    """
    Show the preview of one photo, and open the photo in the viewer on a click or Enter.

    Both pictures decode on threads of their own, because a big RAW takes seconds, and the last ones
    are kept. The box shows the photo handed to :meth:`show_photo` until :meth:`close_photo`. It
    reports each feature used with :attr:`used`, a status line with :attr:`status`, and with
    :attr:`status_over` one that is no longer true.
    """

    used = Signal(str)
    status = Signal(str)
    status_over = Signal(str)

    def __init__(self, *, video_frames: Callable[[], int]) -> None:
        """
        Build an empty preview.

        *video_frames* is the most frames a video's sheet holds, so the preview shows the sheet the
        model gets.
        """
        super().__init__(_("Select a photo to preview it."))
        self._video_frames = video_frames
        # The photo on show, or None when there is none or it left the list.
        self._path: Path | None = None
        # Bounded LRU cache keyed by path: keeps recent previews instant without unbounded RAM.
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()
        # One entry only: at _VIEWER_MAX a pixmap is tens of megabytes, and the last one is enough
        # to reopen the photo just looked at instantly without growing over a long session.
        self._viewer_cache: tuple[str, QPixmap] | None = None
        # One preview decodes at a time. A result is drawn only for the photo on show.
        self._job = WorkerRunner[ThumbnailWorker](self)
        # The photo the job in flight decodes, and the one asked for while it ran (decoded next).
        self._decoding: str | None = None
        self._next: Path | None = None
        # Set when the photo in flight left the list: its late result must not be cached.
        self._dropped = False
        # The viewer opens when its picture is there, if that photo is still on show.
        self._viewer_job = WorkerRunner[ThumbnailWorker](self)
        self._viewer_wanted: str | None = None
        self._viewer_building: str | None = None

        self.setObjectName("preview")
        self.setAccessibleName(_("Photo preview"))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(240)
        # The picture is scaled to the box on every resize, so the label's hints ignore it, and
        # the box shares the pane's spare height with the keyword boxes.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.resized.connect(self._redraw)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            tooltip(
                "Click the photo, or press Enter on it, to open it full size, where it can be "
                "zoomed and panned.",
            ),
        )
        self.clicked.connect(self._open_viewer)

    # --- the preview -----------------------------------------------------------------------------

    def show_photo(self, path: Path) -> None:
        """
        Draw the preview of *path*, scaled to the space the pane gives it.

        A preview decoded before is drawn at once. Any other is decoded in the background, and drawn
        when it arrives, if *path* is still the photo on show.
        """
        key = str(path)
        if key != self._viewer_wanted:
            # Back on that photo later, the viewer must not pop up.
            self._want_viewer(None)
        self._path = path
        pixmap = self._cache.get(key)
        if pixmap is not None:
            self._cache.move_to_end(key)
            self._draw(pixmap)
            return
        self.setText(_("Loading preview..."))
        if not self._job.running:
            self._start(path)
        elif self._decoding != key or self._dropped:
            # One decode at a time: browsing fast through RAW files must not start one per click.
            # A decode of this very photo that was dropped (removed, then added back) will not
            # draw anything, so it is asked for again once that one ends.
            self._next = path

    def close_photo(self) -> None:
        """Stop showing a photo: one still decoding is cached when it lands, but not drawn."""
        self._want_viewer(None)
        self._path = None

    def forget(self, key: str) -> None:
        """Drop every decoded image of a photo that left the list."""
        self._cache.pop(key, None)
        if key == self._decoding:
            self._dropped = True
        if self._shows(key):
            self._path = None
        if self._viewer_cache is not None and self._viewer_cache[0] == key:
            self._viewer_cache = None
        if key == self._viewer_wanted:
            self._want_viewer(None)
        if key == self._viewer_building:
            # The late picture is of a file that may change before it is added back: drop it.
            self._viewer_building = None

    def forget_all(self) -> None:
        """Drop every decoded image, for a list that was cleared."""
        self._cache.clear()
        self._viewer_cache = None
        self._want_viewer(None)
        self._viewer_building = None
        self._path = None
        self._next = None
        self._dropped = self._decoding is not None

    def stop(self) -> None:
        """Wait for the preview decode in flight, for a window that is closing."""
        self._next = None
        self._release_job(blocking=True)
        self._want_viewer(None)
        self._release_viewer_job()

    def _shows(self, key: str | None) -> bool:
        """Say whether the photo behind *key* is the one on show."""
        return self._path is not None and str(self._path) == key

    def _start(self, path: Path) -> None:
        """Decode the preview of *path* on a background thread."""
        self._next = None
        self._dropped = False
        self._decoding = str(path)
        worker = ThumbnailWorker([path], max_size=_PREVIEW_MAX, sheet_frames=self._video_frames())
        worker.ready.connect(self._on_ready)
        worker.finished.connect(self._on_finished)
        self._job.start(worker, quit_when_done=True)

    def _on_ready(self, path: str, data: bytes) -> None:
        """Cache a decoded preview, and draw it if its photo is still on show."""
        pixmap = QPixmap()
        pixmap.loadFromData(data)
        if pixmap.isNull() or self._dropped:
            return
        self._keep(path, pixmap)
        if self._shows(path):
            self._draw(pixmap)

    def _on_finished(self) -> None:
        """Free the finished job, and decode the photo asked for while it ran."""
        decoded = self._decoding
        self._release_job()
        wanted, self._next = self._next, None
        asked_again = wanted is not None and str(wanted) == decoded
        if self._shows(decoded) and decoded not in self._cache and not asked_again:
            self._draw(None)  # the decode failed, and the log says why
        if wanted is not None and self._shows(str(wanted)):
            if str(wanted) in self._cache:
                self._draw(self._cache[str(wanted)])
            else:
                self._start(wanted)

    def _release_job(self, *, blocking: bool = False) -> None:
        """Let go of the preview job: wait for it when *blocking*, else only briefly."""
        if self._job.worker is not None:
            self._job.worker.stop()
        if blocking:
            self._job.join()
        else:
            self._job.release(
                timeout_ms=_STOP_TIMEOUT_MS,
                detached_event="gui_preview_stop_detached",
                level="DEBUG",
            )
        self._decoding = None

    def _keep(self, key: str, pixmap: QPixmap) -> None:
        """Keep *pixmap* as the preview of *key*, dropping the oldest beyond the cache's cap."""
        self._cache[key] = pixmap
        self._cache.move_to_end(key)
        while len(self._cache) > _MAX_PREVIEW_CACHE:
            self._cache.popitem(last=False)

    def _redraw(self) -> None:
        """Scale the preview on show to the box's new size, from the full cached picture."""
        if self._path is not None and (pixmap := self._cache.get(str(self._path))):
            self._draw(pixmap)

    def _draw(self, pixmap: QPixmap | None) -> None:
        """Put *pixmap* in the box, scaled to fit, or say that there is no preview."""
        if pixmap is None or pixmap.isNull():
            self.setText(_("(no preview available)"))
            return
        ratio = self.devicePixelRatioF()
        self.setPixmap(scale_for_screen(pixmap, self.contentsRect().size() * ratio, ratio))

    # --- the viewer ------------------------------------------------------------------------------

    def _open_viewer(self) -> None:
        """Open the photo on show in a window of its own, big enough to zoom into."""
        self.used.emit("viewer")
        if self._path is None:
            return
        if self._viewer_cache is not None and self._shows(self._viewer_cache[0]):
            self._show_viewer(self._path, self._viewer_cache[1])
        else:
            self._build_viewer(self._path)

    def _show_viewer(self, path: Path, pixmap: QPixmap | None) -> None:
        """Open *pixmap* of *path* in the viewer window, or say that it cannot be viewed."""
        if pixmap is None or pixmap.isNull():
            self.status.emit(_("That photo cannot be opened for viewing."))
            return
        window = self.window()
        viewer = ImageViewerDialog(window, path, pixmap)
        try:
            viewer.resize(window.size())
            viewer.exec()
        finally:
            viewer.deleteLater()

    def _want_viewer(self, key: str | None) -> None:
        """Note the photo that the viewer is to open on, with a busy cursor over the preview."""
        self._viewer_wanted = key
        if key is None:
            self.status_over.emit(_(_BUILDING_SHEET))
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if key is None else Qt.CursorShape.BusyCursor,
        )

    def _build_viewer(self, path: Path) -> None:
        """Decode *path* at viewer size on a thread; the viewer opens when it is done."""
        self._want_viewer(str(path))
        if is_video(path):
            self.status.emit(_(_BUILDING_SHEET))
        if self._viewer_job.running:
            return
        self._viewer_building = str(path)
        worker = ThumbnailWorker([path], max_size=_VIEWER_MAX, sheet_frames=self._video_frames())
        worker.ready.connect(self._on_viewer_ready)
        worker.finished.connect(self._on_viewer_finished)
        self._viewer_job.start(worker, quit_when_done=True)

    def _on_viewer_ready(self, path: str, data: bytes) -> None:
        """Keep the picture decoded for the viewer, unless its photo left the list meanwhile."""
        if path != self._viewer_building:
            return
        pixmap = QPixmap()
        pixmap.loadFromData(data)
        if not pixmap.isNull():
            self._viewer_cache = (path, pixmap)

    def _on_viewer_finished(self) -> None:
        """Open the viewer on the photo still on show, or decode the one asked for meanwhile."""
        self._release_viewer_job()
        built, self._viewer_building = self._viewer_building, None
        wanted = self._viewer_wanted
        self._want_viewer(None)
        if self._path is None or not self._shows(wanted):
            return
        if QApplication.activeModalWidget() is not None:
            # The user opened a dialog meanwhile, and the viewer would cover it. A picture that is
            # ready is kept, so another click opens it at once.
            return
        if self._viewer_cache is not None and self._viewer_cache[0] == wanted:
            self._show_viewer(self._path, self._viewer_cache[1])
        elif built != wanted:
            self._build_viewer(self._path)
        else:
            # The decode failed, and the log says why: the preview on screen is good enough to look
            # at. Only a decoded one, though: decoding it here would freeze the window.
            self._show_viewer(self._path, self._cache.get(str(self._path)))

    def _release_viewer_job(self) -> None:
        """Let go of the viewer's decode: it only reads, so a late result can be dropped."""
        if self._viewer_job.worker is not None:
            self._viewer_job.worker.stop()
        self._viewer_job.release(
            timeout_ms=_STOP_TIMEOUT_MS,
            detached_event="gui_viewer_stop_detached",
            level="DEBUG",
        )
