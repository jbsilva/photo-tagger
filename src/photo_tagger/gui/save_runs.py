# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The saves of the window: Save This Photo, the batch Save, and the writes a run or a watch chains.

:class:`SaveRuns` holds everything that belongs to a write alone. The
:class:`~photo_tagger.gui.run_coordinator.RunCoordinator` owns it, starts the save a finished
generation chains, and decides what follows a save.
"""

import time
from datetime import UTC, datetime
from typing import Protocol
lazy from collections.abc import Callable
lazy from pathlib import Path

from loguru import logger
from PySide6.QtCore import QObject, Signal

from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.workers import SaveWorker
from photo_tagger.gui_state.items import PhotoItem, mark_working
from photo_tagger.gui_state.runs import save_tally, video_sidecar_note
from photo_tagger.gui_state.saving import (
    SaveJob,
    SaveOptions,
    apply_write_result,
    build_save_job,
    clear_left_in_photo,
    note_shared_sidecar,
    photos_to_save,
    reports_status,
    save_options_for,
    save_targets,
)
from photo_tagger.gui_state.usage import JOB_SAVE, TRIGGER_BATCH, TRIGGER_WATCH, GuiUsage
from photo_tagger.i18n import _, ngettext
from photo_tagger.metadata.undo import UndoJournal, open_journal
from photo_tagger.metadata.write_plan import raws_by_jpeg
lazy from photo_tagger.gui.detail_pane import DetailPane
lazy from photo_tagger.gui.photo_tree import PhotoTree
lazy from photo_tagger.gui.run_bar import RunBar
lazy from photo_tagger.gui.services import GuiServices
lazy from photo_tagger.gui.settings_menu import SettingsMenu
lazy from photo_tagger.gui.watch_controller import WatchController
lazy from photo_tagger.metadata.write_plan import WriteTarget


class SaveHost(Protocol):
    """
    What the saves read off the window.

    :class:`RunHost` adds what the other runs read.
    """

    @property
    def items(self) -> dict[str, PhotoItem]:
        """The photos, by path."""
        ...

    @property
    def current(self) -> PhotoItem | None:
        """The photo the right pane has open, if any."""
        ...

    @property
    def usage(self) -> GuiUsage:
        """What the window counts for its telemetry."""
        ...

    @property
    def run_bar(self) -> RunBar:
        """The bar under the panes: status line, progress, and batch buttons."""
        ...

    @property
    def detail(self) -> DetailPane:
        """The pane that reviews one photo."""
        ...

    @property
    def tree(self) -> PhotoTree:
        """The photo list."""
        ...

    @property
    def settings_menu(self) -> SettingsMenu:
        """The Settings menu and its toggles."""
        ...

    @property
    def watch(self) -> WatchController:
        """The folder watch, which feeds runs batches."""
        ...

    @property
    def closing(self) -> bool:
        """Whether the window is closing."""
        ...

    @property
    def services(self) -> GuiServices:
        """The model, ExifTool, and the alerts the runs reach."""
        ...

    def commit_current(self) -> None:
        """Fold the open photo's visible edits into its state."""
        ...

    def refresh_status_cell(self, item: PhotoItem) -> None:
        """Repaint *item*'s status in the list."""
        ...

    def update_status(self) -> None:
        """Write the photo count summary to the status line."""
        ...

    def save_options(self) -> SaveOptions:
        """Return how a save writes, from the Save Options menu."""
        ...

    def save_refusal(self) -> str:
        """Return why no save can go ahead with the save options, or an empty string."""
        ...

    def start_run(
        self,
        job: str,
        trigger: str,
        items: list[PhotoItem],
        *,
        use_cache: bool = True,
    ) -> None:
        """Open the run the window reports when it ends."""
        ...


class SaveRuns(QObject):
    """
    Write photos on a thread of their own: one alone, or a batch.

    *busy* says whether any run holds the window, *set_running* switches the window between idle and
    busy, and *reset_working* frees the photos a cancelled batch never reached. The end of a save is
    a signal, sent once the window is idle again and the status line holds the result.
    """

    status = Signal(str)
    used = Signal(str)
    single_ended = Signal()
    # Whether Cancel stopped the batch.
    batch_ended = Signal(bool)

    def __init__(
        self,
        parent: QObject,
        host: SaveHost,
        *,
        busy: Callable[[], bool],
        set_running: Callable[..., None],
        reset_working: Callable[[], int],
    ) -> None:
        """Seed the handles of the two jobs, and the state of the batch in flight."""
        super().__init__(parent)
        self._host = host
        self._busy = busy
        self._set_running = set_running
        self._reset_working = reset_working
        self._batch_job = WorkerRunner[SaveWorker](self)
        # Save This Photo: one photo, written on a thread of its own so the click returns at once.
        self._single_job = WorkerRunner[SaveWorker](self)
        self._cancelling = False
        # The batch being written, keyed by path: the done handler needs each job's fields to
        # update the Tagged column without re-reading the file.
        self._save_jobs: dict[str, SaveJob] = {}
        self._saved_ok = 0
        # What a chained save adds to its closing line: the vocabulary and review counts the
        # generation reported, which nobody read if the run was left alone.
        self.note = ""
        # The line a batch save adds when a video in it got a sidecar the mode did not ask for.
        self._video_note = ""
        # The undo journal the batch in flight is recording into. None while idle, or when
        # recording is switched off in Settings.
        self._save_journal: UndoJournal | None = None
        # The one journal every photo-by-photo save of this session shares, opened on the first.
        self._session_journal: UndoJournal | None = None

    @property
    def running(self) -> bool:
        """Whether a save is in flight, of one photo or of a batch."""
        return self._batch_job.running or self._single_job.running

    def _open_undo_journal(self) -> UndoJournal | None:
        """
        Open a journal for the batch about to be written, or None when recording is switched off.

        One journal per batch, the way the CLI writes one per run: undoing then puts back exactly
        the batch you regret rather than everything this window has ever written. The file is only
        created once something is actually recorded.
        """
        return open_journal(
            datetime.now(tz=UTC),
            enabled=self._host.settings_menu.records_undo,
        )

    def _single_save_journal(self, targets: list[WriteTarget]) -> UndoJournal | None:
        """
        Return the journal that photo-by-photo saves share, opening it on the first one.

        A save to one of *targets* that changed since this journal wrote it opens a new one: undo
        takes a journal back in one step, and an edit from another program made between two saves
        would go with them.

        A batch save is a run and gets a journal of its own, but clicking Save on one photo at a
        time is not fifty runs: journals are pruned to the fifty most recent, so a session spent
        reviewing photo by photo would push every command-line run out of the undo list. All of a
        session's single saves therefore land in one journal, which is also what "undo what I did
        just now" means when that is how you were working.
        """
        if not self._host.settings_menu.records_undo:
            return None
        journal = self._session_journal
        if journal is None or journal.changed_since(target.path for target in targets):
            self._session_journal = self._open_undo_journal()
        return self._session_journal

    def _apply_write_result(self, item: PhotoItem, job: SaveJob, *, ok: bool) -> None:
        """Fold one finished write into its item: the status word, Type, Tagged, and open pane."""
        apply_write_result(item, job, ok=ok)
        self._host.refresh_status_cell(item)
        for partner in note_shared_sidecar(self._host.items, job, ok=ok):
            self._host.refresh_status_cell(partner)
        if self._host.current is not item:
            return
        if ok:
            # Refresh only the Existing column and derived views so background saves never wipe
            # edits the user is actively typing into the New column.
            self._host.detail.refresh_after_save(item)
        else:
            self._host.detail.update_error(item)

    def save_current(self) -> None:
        """Write the open photo on a thread of its own: Save This Photo."""
        self.used.emit("save_one")
        if self._host.current is None or self._busy():
            return
        if refusal := self._host.save_refusal():
            self.status.emit(refusal)
            return
        if self._host.current.metadata_unreadable:
            self.status.emit(
                _(
                    "Could not read the metadata of {name}, so it was not saved: a save would "
                    "replace the keywords it already has. See Help > Open Logs.",
                ).format(name=self._host.current.path.name),
            )
            return
        self._host.commit_current()
        item = self._host.current
        options = self._host.save_options()
        # Narrowed as a batch save is: what nobody edited holds only what the file already has.
        job = build_save_job(item, save_options_for(item, options))
        if not (reports_status(item, job) or options.writes_copyright):
            self.status.emit(
                _(
                    "Nothing to save for {name}: generate it, or edit a field that the save "
                    "options write.",
                ).format(name=item.path.name),
            )
            return
        # One photo is one job for the batch's worker: the write is ExifTool work, seconds on a
        # network share, and the window froze for it when it ran in the click handler.
        worker = SaveWorker(
            [job],
            options=options,
            journal=self._single_save_journal(save_targets(options, item.path)),
            services=self._host.services,
            seed_raws=self._seed_raws(),
        )
        worker.file_done.connect(self._on_single_save_done)
        worker.finished.connect(self._on_single_save_finished)
        self._set_running(running=True)
        # Nothing to cancel: the write of one photo cannot stop once it started.
        self._host.run_bar.cancel_button.setEnabled(False)
        self.status.emit(_("Saving {name}...").format(name=item.path.name))
        self._single_job.start(worker)

    def _on_single_save_done(self, path: str, ok: bool, job: SaveJob, kept: bool) -> None:  # noqa: FBT001 - Qt signal slot arguments.
        """Fold the write of Save This Photo into its photo, and report it in the status line."""
        item = self._host.items.get(path)
        if item is None:
            return
        # Counted as a batch save counts: a stamp alone is no review, and a photo that kept its
        # notice wrote nothing. Both were counted as full saves.
        self._host.usage.saved_single(
            item,
            ok=ok,
            now=time.monotonic(),
            stamp_only=not reports_status(item, job),
            kept=kept,
        )
        # Asked before the write is folded in: it compares the clear with where the fields were.
        left_in_photo = ok and clear_left_in_photo(item, job)
        self._apply_write_result(item, job, ok=ok)
        self._host.tree.resort()
        self._host.update_status()
        # Set after _update_status() so the per-photo result stays visible in the status bar.
        name = item.path.name
        if left_in_photo:
            self.status.emit(
                _(
                    "Saved {name}, but the image file still holds what you cleared, and a sidecar "
                    "cannot hide it. To remove it, save with Save Options > Write To > into the "
                    "image file.",
                ).format(name=name),
            )
        elif ok:
            note = video_sidecar_note([item.path], self._host.save_options().sidecar_mode)
            self.status.emit(
                " ".join(part for part in (_("Saved {name}.").format(name=name), note) if part),
            )
        else:
            self.status.emit(_("Failed to save {name}.").format(name=name))

    def _on_single_save_finished(self) -> None:
        """Free the finished save of one photo and give the window back."""
        if self._host.closing:
            return  # closeEvent waits for the thread itself
        self._single_job.join()
        self._set_running(running=False)
        self.single_ended.emit()

    def save_selected(self) -> None:
        """Write every checked photo that has something to save: the batch Save."""
        self.used.emit("save")
        if refusal := self._host.save_refusal():
            self.status.emit(refusal)
            return
        self._host.commit_current()
        options = self._host.save_options()
        targets = photos_to_save(self._host.items.values(), options)
        if not targets:
            self.status.emit(
                _(
                    "No checked photos have a proposal to save. To stamp only a copyright, fill in "
                    "Settings > Copyright.",
                ),
            )
            return
        self.write(targets)

    def save_for_watch(self, items: list[PhotoItem]) -> None:
        """Write *items* again, whose save failed in a batch of a watch that saves."""
        self._host.commit_current()
        if refusal := self._host.save_refusal():
            self.status.emit(refusal)
            self._host.watch.retry_later(TRIGGER_WATCH, items)
            return
        self.write(items, trigger=TRIGGER_WATCH)

    def write(self, items: list[PhotoItem], *, trigger: str = TRIGGER_BATCH) -> None:
        """
        Write *items* on a background thread, reporting each file as it lands.

        Writing hundreds of photos inline blocked the event loop for minutes: the window stopped
        repainting and the OS showed its busy cursor, which is indistinguishable from a hang. The
        work now runs off the UI thread behind the same progress bar and clock a generation run
        uses.
        """
        if self._busy():
            return
        if self._host.usage.run is None:
            self._host.start_run(JOB_SAVE, trigger, items)
        else:
            # The save a finished generation chains: part of that run.
            self._host.usage.run.save_begun(time.monotonic())
        options = self._host.save_options()
        jobs = [build_save_job(item, save_options_for(item, options)) for item in items]
        self._save_jobs = {str(job.path): job for job in jobs}
        self._video_note = video_sidecar_note((job.path for job in jobs), options.sidecar_mode)
        self._saved_ok = 0
        for item in items:
            # A stamp on a photo that was never generated keeps its status (see reports_status),
            # so a cancelled save cannot turn a FAILED photo into a PENDING one either.
            if reports_status(item, self._save_jobs[str(item.path)]):
                mark_working(item)
                self._host.refresh_status_cell(item)
        self._cancelling = False
        self._set_running(running=True, total=len(jobs))
        self.status.emit(
            ngettext("Saving {n} photo...", "Saving {n} photos...", len(jobs)).format(n=len(jobs)),
        )

        self._save_journal = self._open_undo_journal()
        worker = SaveWorker(
            jobs,
            options=options,
            journal=self._save_journal,
            services=self._host.services,
            seed_raws=self._seed_raws(),
        )
        worker.file_done.connect(self._on_save_done)
        worker.finished.connect(self._on_save_finished)
        self._batch_job.start(worker)

    def _seed_raws(self) -> dict[Path, Path]:
        """Map each JPEG in the window to its RAW, so a sidecar the JPEG makes starts from it."""
        return raws_by_jpeg(item.path for item in self._host.items.values())

    def _on_save_done(
        self,
        path: str,
        ok: bool,  # noqa: FBT001 - Qt signal argument
        resolved_job: SaveJob | None = None,
        kept: bool = False,  # noqa: FBT001, FBT002 - Qt signal argument
    ) -> None:
        """Fold one finished write into its item and tick the progress bar."""
        item = self._host.items.get(path)
        job = resolved_job if resolved_job is not None else self._save_jobs.get(path)
        if item is None or job is None:
            return
        stamp_only = not reports_status(item, job)
        self._host.usage.saved(item, ok=ok, now=time.monotonic(), stamp_only=stamp_only, kept=kept)
        self._apply_write_result(item, job, ok=ok)
        self._saved_ok += int(ok)
        self._host.run_bar.advance()
        self._host.update_status()

    def _on_save_finished(self) -> None:
        """Report the batch tally and put the window back into its idle state."""
        if self._host.closing:
            # closeEvent already tore the thread down; this queued signal must not touch widgets
            # on a window that is going away.
            return
        total = len(self._save_jobs)
        if self._host.usage.run is not None:
            self._host.usage.run.save_ended(time.monotonic())
        # A cancelled save leaves the un-written photos marked WORKING; free them so they look
        # ready-again rather than stuck.
        self._reset_working()
        self._save_jobs = {}
        self._host.tree.resort()
        self._batch_job.join()
        self._set_running(running=False)
        if self._save_journal is not None and self._save_journal.entries:
            logger.info(
                "gui_undo_journal_written",
                file=str(self._save_journal.path),
                entries=self._save_journal.entries,
            )
        self._save_journal = None
        # Whatever the generation that chained this save had to report, consumed either way so a
        # later manual save never repeats it.
        note, self.note = self.note, ""
        note = " ".join(part for part in (note, self._video_note) if part)
        self._video_note = ""
        cancelled = self._cancelling
        # Last, so the tally is not overwritten by the per-file status refresh above.
        self.status.emit(save_tally(self._saved_ok, total, cancelled=cancelled, note=note))
        self._cancelling = False
        self.batch_ended.emit(cancelled)

    def cancel(self) -> bool:
        """Ask the batch in flight to stop after its photo; report whether there was one."""
        if self._batch_job.worker is None:
            return False
        self._cancelling = True
        self.stop()
        return True

    def stop(self) -> None:
        """Ask the batch in flight to stop after its photo: all a closing window needs."""
        if self._batch_job.worker is not None:
            self._batch_job.worker.stop()

    def shutdown(self) -> None:
        """
        Wait for the photo being written, and free the threads and their workers.

        No time limit, closing included: the window asked the batch to stop first, so the wait is
        for one photo, and cutting that write loose would leave it half done.
        """
        self._batch_job.join()
        self._single_job.join()

    def forget_session_journal(self) -> None:
        """Start a fresh journal for single saves: an undo reverted the one they shared."""
        self._session_journal = None
