# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The folder watch behind Tools > Watch Folder: its worker, its queue, its pacer, its memory."""

import math
from dataclasses import replace
lazy from collections.abc import Callable
lazy from pathlib import Path

from loguru import logger
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QAction
lazy from PySide6.QtWidgets import QWidget

from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.watch_dialog import WatchDialog
from photo_tagger.gui.workers import WatchWorker
from photo_tagger.gui_state.items import PENDING, PhotoItem
from photo_tagger.gui_state.runs import (
    RERUN_FAILED,
    WatchMemory,
    WatchSettings,
    failed_saves,
    photos_for_pass,
    watch_kept_text,
    watch_status_text,
)
from photo_tagger.gui_state.text import tooltip
from photo_tagger.gui_state.usage import TRIGGER_WATCH
from photo_tagger.i18n import _
from photo_tagger.pacing import Pacer, PacingPlan, build_pacer
from photo_tagger.watch import PhotoRetries
lazy from photo_tagger.cache import InferenceCache
lazy from photo_tagger.pipeline.pairs import EarlierPhotos


# The grace period for the folder watcher, which reacts to a stop within a fraction of a second
# unless it is inside a slow poll (a huge folder, or a network share).
_WATCH_STOP_TIMEOUT_MS = 3000


class WatchController(QObject):
    """
    Poll a folder on a background thread and hand each new photo to the window.

    The window owns the photos and the runs, so the watch asks it for what it needs through the
    callables its constructor takes, and asks it to generate with :attr:`generate_requested`. It
    reports a status line with :attr:`status` and the feature used with :attr:`used`. Photos that
    land while a run is in flight wait in a queue, which the window drains with :meth:`take_queued`
    once that run is over. A photo that failed joins them again after a while, as in the CLI's
    watch, or comes back with :attr:`save_requested` when only its save failed. The window says when
    a batch is over with :meth:`batch_ended`, and when one could not start with :meth:`retry_later`.
    """

    status = Signal(str)
    used = Signal(str)
    generate_requested = Signal(object)  # list[PhotoItem]: the queued photos still to generate
    save_requested = Signal(object)  # list[PhotoItem]: generated, but their last save failed

    def __init__(  # noqa: PLR0913 - each callable is one thing the watch asks the window for.
        self,
        parent: QWidget,
        *,
        recursive: bool,
        extensions: Callable[[], str],
        add_photos: Callable[[list[Path], str], list[Path]],
        drop_replaced: Callable[[list[Path]], list[Path]],
        photo: Callable[[str], PhotoItem | None],
        busy: Callable[[], bool],
        closing: Callable[[], bool],
        pacing_plan: Callable[[], PacingPlan],
        live_photos: Callable[[], bool],
    ) -> None:
        """
        Build the watch and its dialog; nothing polls until :meth:`start`.

        *recursive* seeds the dialog's subfolder toggle. *extensions* reads the folder-scan file
        types, *add_photos* adds paths of the given types to the list and returns the new ones,
        *drop_replaced* drops the rows of photos whose files were replaced and returns the ones it
        had to keep, *photo* looks one up by key, *busy* says whether a run holds the window,
        *closing* whether the window is going away, *pacing_plan* reads the plan a watch batch rests
        by, and *live_photos* says whether the clips of Live Photos are taken too.
        """
        super().__init__(parent)
        self._extensions = extensions
        self._add_photos = add_photos
        self._drop_replaced = drop_replaced
        self._photo = photo
        self._busy = busy
        self._closing = closing
        self._pacing_plan = pacing_plan
        self._live_photos = live_photos
        self._dialog = WatchDialog(parent, recursive=recursive)
        self._job = WorkerRunner[WatchWorker](self)
        # What the running watch was started with, and what it has picked up. None while idle.
        self._settings: WatchSettings | None = None
        # One pacer for every batch of the watch (see pacer_for), built at its first batch.
        self._pacer: Pacer | None = None
        # The answers one batch leaves to the next (see pairing_for).
        self._memory = WatchMemory()
        # The batch being generated, and when each photo that failed in one gets its next try.
        self._batch: list[Path] = []
        self._retries = PhotoRetries()
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self.take_queued)
        self._added = 0
        # Photos the watch added while a run was already in flight, generated when it frees up.
        self._pending: list[str] = []
        # Every path the running watch reported. It reports one again only for another photo that
        # took the name of one moved away.
        self._reported: set[Path] = set()
        # Paths reported again while a run was in flight, which may hold the row of the old photo.
        self._replaced: set[Path] = set()
        self.action = QAction(_("Watch Folder..."), self)
        self.action.setToolTip(
            tooltip(
                "Tag photos as they arrive: point it at the folder your card reader or sync client "
                "fills, and each new photo joins the list and is generated for review.",
            ),
        )
        self.action.triggered.connect(self.toggle)

    @property
    def settings(self) -> WatchSettings | None:
        """What the running watch was started with, or None while no watch runs."""
        return self._settings

    @property
    def saves(self) -> bool:
        """Whether a watch runs that writes what it generates without a review."""
        return self._settings is not None and self._settings.save

    def toggle(self) -> None:
        """Stop the running watch, or open the dialog to start one."""
        if self._settings is not None:
            self.stop()
            return
        settings = self._dialog.ask(extensions=self._extensions())
        if settings is not None:
            self.start(settings)

    def start(self, settings: WatchSettings) -> None:
        """Poll *settings*' folders on a background thread until the watch is stopped."""
        if self._job.running:
            return
        self.used.emit("watch_start")
        settings = replace(settings, live_photos=self._live_photos())
        self._settings = settings
        self._added = 0
        self._pending = []
        self._reported = set()
        self._replaced = set()
        self._memory = WatchMemory()
        self._batch = []
        self._retries = PhotoRetries()
        worker = WatchWorker(settings)
        worker.batch.connect(self._on_batch)
        worker.finished.connect(self._on_finished)
        self._job.start(worker)
        self.action.setText(_("Stop Watching"))
        self.status.emit(watch_status_text(settings, added=0))  # NOSONAR S5655 - same type
        logger.info(
            "gui_watch_started",
            folders=[str(folder) for folder in settings.folders],
            interval=settings.interval,
            generate=settings.generate,
            save=settings.save,
        )

    def pacer_for(self, trigger: str) -> Pacer | None:
        """
        Return the watch's pacer for a batch it started, None for any other run.

        A watch shares one across its batches, as the CLI does, so a work window spans them and a
        stream of short batches still rests. A new plan, or a cancelled run (Stop cancels the pacer
        too), starts it afresh.
        """
        if trigger != TRIGGER_WATCH or self._settings is None:
            return None
        plan = self._pacing_plan()
        pacer = self._pacer
        if pacer is None or pacer.cancelled or pacer.plan != plan:
            self._pacer = build_pacer(plan)
        return self._pacer

    def pairing_for(
        self,
        trigger: str,
        paths: list[Path],
        *,
        namespace: str,
        in_memory: bool,
    ) -> tuple[EarlierPhotos | None, InferenceCache | None]:
        """
        Return what the watch's earlier batches got answers for and its cache, for its next batch.

        As in the CLI, a RAW that settles a poll after its JPEG pairs with it and replays its
        answer. *in_memory* is False for a batch with a cache file or that skips the cache. Any
        other run gets nothing.
        """
        if trigger != TRIGGER_WATCH or self._settings is None:
            return None, None
        self._batch = paths
        return self._memory.lend(namespace=namespace, in_memory=in_memory)

    def batch_ended(self, *, cancelled: bool) -> None:
        """
        Look at what failed in the batch that just ended, if the watch had one.

        A photo that may still succeed gets another try after a while. Not one of a *cancelled*
        batch: the user stopped it.
        """
        batch, self._batch = self._batch, []
        if not batch or self._settings is None:
            return
        failed = [item.path for item in self._failed(batch)]
        if not cancelled:
            failed += [item.path for item in self._unsaved(batch)]
            given_up = self._retries.failed(failed)
            if len(failed) > len(given_up):
                logger.info("gui_watch_will_retry_photos", photos=len(failed) - len(given_up))
            if given_up:
                names = [str(path) for path in given_up]
                logger.warning("gui_watch_gave_up_on_photos", files=names)
        self._retries.forget_done()

    def retry_later(self, trigger: str, items: list[PhotoItem]) -> None:
        """
        Offer *items*, of a watch batch that could not start, again after a while.

        The prompt or vocabulary file may be on a share that is down for a moment. As in the CLI,
        this counts as no try.
        """
        if trigger != TRIGGER_WATCH or self._settings is None:
            return
        self._batch = []
        logger.info("gui_watch_will_retry_photos", photos=len(items))
        self._retries.later(item.path for item in items)
        self._start_retry_timer()

    def _start_retry_timer(self) -> None:
        """Wake up when the next photo is due, if one waits."""
        if (seconds := self._retries.seconds_to_next()) is not None:
            self._retry_timer.start(math.ceil(seconds * 1000))

    def _failed(self, paths: list[Path]) -> list[PhotoItem]:
        """Return the photos of *paths* still in the list that failed and may yet succeed."""
        items = [item for path in paths if (item := self._photo(str(path))) is not None]
        return photos_for_pass(RERUN_FAILED, items)

    def _unsaved(self, paths: list[Path]) -> list[PhotoItem]:
        """
        Return the photos of *paths* whose save failed and may yet succeed, for a watch that saves.

        A share that was down only for the write must not cost them: nobody is there to press Save.
        """
        if not self.saves:
            return []
        items = [item for path in paths if (item := self._photo(str(path))) is not None]
        return failed_saves(items)

    def _on_batch(self, paths: list[Path]) -> None:
        """Add the photos a poll found and queue them for generation when asked to."""
        settings = self._settings
        if settings is None or self._closing():
            # A batch delivered while the window is going away has nothing left to be added to.
            return
        replaced = self._reported.intersection(paths)
        self._reported.update(paths)
        if replaced and self._busy():
            self._replaced |= replaced
            paths = [path for path in paths if path not in replaced]
            if not paths:
                return
            replaced = set()
        self._retries.forget(replaced)
        kept = self._drop_replaced(sorted(replaced)) if replaced else []
        fresh = self._add_photos(list(paths), settings.extensions)
        if fresh:
            self._added += len(fresh)
            self.status.emit(watch_status_text(settings, added=self._added))
        if kept:
            # After the line above, so this one stays up.
            logger.warning("gui_watch_photo_not_replaced", files=[str(path) for path in kept])
            self.status.emit(watch_kept_text(kept))
        if not fresh or not settings.generate:
            return
        self._pending += [str(path) for path in fresh]
        if not self._busy():
            self._generate_queued()

    def _generate_queued(self) -> None:
        """Ask for the photos the watch queued to be generated, skipping any already dealt with."""
        if self._busy():
            # Draining the queue now would lose it: the window refuses to start a run mid-run.
            return
        due = self._retries.take_due()
        if unsaved := self._unsaved(due):
            # One run at a time. The save goes first, and the rest right after it, or now if the
            # save options refuse the save.
            saving = self._batch = [item.path for item in unsaved]
            due = [path for path in due if path not in saving]
            self.save_requested.emit(unsaved)
            if self._busy():
                self._retries.later(due, seconds=0)
                return
        queued, self._pending = self._pending, []
        # Asked again now: the user may have removed or generated a photo while it waited. One that
        # is due may never have had its first try (see retry_later).
        targets = [
            item
            for key in dict.fromkeys([*queued, *map(str, due)])
            if (item := self._photo(key)) is not None and item.status == PENDING
        ]
        targets += self._failed(due)
        if targets:
            self.generate_requested.emit(targets)

    def take_queued(self) -> None:
        """Take whatever the watch picked up while the last run was busy."""
        if self._settings is None or self._busy():
            return
        replaced, self._replaced = self._replaced, set()
        if replaced:
            self._on_batch(sorted(replaced))
        self._generate_queued()
        self._start_retry_timer()

    def _on_finished(self) -> None:
        """Clean up after a watch that ended on its own (an error, or a stop already asked for)."""
        if self._closing():
            return
        self.stop()

    def stop(self) -> None:
        """End the watch and put the menu action back to offering a new one."""
        if self._settings is None and not self._job.running:
            # Already stopped: the worker's own finished signal arrives just after a Stop click,
            # and re-running this would overwrite whatever the status bar says by then.
            return
        self.used.emit("watch_stop")
        self.stop_worker()
        self.teardown()
        self._settings = None
        self._pacer = None
        self._memory.close()
        self._pending = []
        if not self._closing():
            self.action.setText(_("Watch Folder..."))
            self.status.emit(_("Stopped watching."))

    def stop_worker(self) -> None:
        """Ask the worker to end at its next poll without waiting for it (the window closes)."""
        if self._job.worker is not None:
            self._job.worker.stop()

    def teardown(self) -> None:
        """
        Stop waiting on the watch thread (detaching it after a timeout) and release its worker.

        The worker is cut loose first, as the scan's and harmonization's are: a detached one can
        still deliver a batch, and its finished signal would then stop whatever watch runs by then.
        """
        # A poll of a huge folder, or of a network share that is not answering, can outlast the
        # timeout. The worker only lists directories, so leaving it to finish costs nothing, and
        # detaching spares the caller (a Stop click, or closeEvent) the wait.
        self._job.release(
            timeout_ms=_WATCH_STOP_TIMEOUT_MS,
            detached_event="gui_watch_stop_timed_out",
        )
        # The window closing never runs stop(), which is the other place the cache is closed.
        self._memory.close()
        self._retry_timer.stop()
