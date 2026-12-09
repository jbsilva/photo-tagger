# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The Tools > Undo Writes dialog: put back what a recorded run wrote."""

from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from photo_tagger.gui.common import CLOSE_LABEL, PATH_ROLE, show_warning
from photo_tagger.gui.widgets import blurb, button_row, readonly_box
from photo_tagger.gui.workers import UndoWorker
from photo_tagger.gui_state import (
    journal_label,
    reverted_images,
    tooltip,
    undo_details_text,
    undo_summary,
)
from photo_tagger.i18n import _, ngettext
from photo_tagger.metadata.undo import (
    UndoError,
    count_targets,
    list_journals,
    read_journal,
    settle_journal,
)


if TYPE_CHECKING:
    # Annotation-only on Python 3.14 (lazy), so no runtime import is needed.
    from collections.abc import Callable

    from photo_tagger.metadata.undo import UndoResult, WriteRecord


class UndoDialog(QDialog):
    """
    List every recorded run and put back what the chosen one wrote.

    Runs from this window and from the command line share one journal folder, so both show up.
    Undoing deletes the sidecars a run created and restores the files it overwrote from their
    ExifTool backup. The dialog reports a status line with :attr:`status`, the feature used with
    :attr:`used`, and the photos it put back with :attr:`undone`.
    """

    status = Signal(str)
    used = Signal(str)
    undone = Signal(object)  # list[str]: the photos whose writes were put back
    idle = Signal()  # an undo or a preview ended: what it held back may go ahead

    def __init__(self, parent: QWidget, *, busy: Callable[[], bool]) -> None:
        """Build the dialog; *busy* says whether a run is writing, which an undo must wait out."""
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: UndoWorker | None = None
        self._pending: tuple[Path, list[WriteRecord], bool] | None = None
        self._results: list[UndoResult] | None = None
        self._busy = busy
        self.setWindowTitle(_("Undo writes"))
        self.setMinimumWidth(660)
        box = QVBoxLayout(self)
        intro = blurb(
            _(
                "Every recorded run, newest first, from this window and from the command line. "
                "Undoing deletes the sidecars a run created and restores the files it overwrote "
                "from their ExifTool backup.",
            ),
        )
        box.addWidget(intro)

        self._journals = QListWidget()
        self._journals.setMinimumHeight(150)
        box.addWidget(self._journals, stretch=1)

        self._force = QCheckBox(_("Also revert files changed since the run"))
        self._force.setToolTip(
            tooltip(
                "Off by default: a file that changed since the run was edited afterwards, and "
                "that edit is not this run's to undo.",
            ),
        )
        box.addWidget(self._force)

        self._details = readonly_box(120)
        self._details.setPlaceholderText(_("What happened to each file appears here."))
        box.addWidget(self._details)

        preview = self._preview_button = QPushButton(_("Preview"))
        preview.setToolTip(
            tooltip("Report what undoing would put back, without touching anything."),
        )
        preview.clicked.connect(lambda: self._run(dry_run=True))
        self._undo_button = QPushButton(_("Undo"))
        self._undo_button.setObjectName("primary")
        self._undo_button.clicked.connect(lambda: self._run(dry_run=False))
        close = self._close_button = QPushButton(_(CLOSE_LABEL))
        close.clicked.connect(self.accept)
        box.addLayout(button_row(close, self._undo_button, leading=(preview,)))

    def show_runs(self) -> None:
        """Open the dialog on a freshly-read list of recorded runs."""
        self.refresh()
        self.exec()

    def refresh(self, *, keep_details: bool = False) -> None:
        """
        List the recorded runs, newest first, with how many files each one wrote.

        *keep_details* leaves the text pane alone, so the report of an undo just made stays.
        """
        self._journals.clear()
        for path in list_journals():
            try:
                entries = count_targets(read_journal(path))
            except UndoError as exc:  # pragma: no cover - one unreadable journal, not the list
                logger.warning("gui_journal_unreadable", file=str(path), error=str(exc))
                continue
            entry = QListWidgetItem(journal_label(path, entries))
            entry.setData(PATH_ROLE, str(path))
            self._journals.addItem(entry)
        listed = self._journals.count()
        if listed:
            self._journals.setCurrentRow(0)
        elif not keep_details:
            self._details.setPlainText(_("No recorded runs to undo."))
        self._undo_button.setEnabled(bool(listed) and not self.busy())

    def _run(self, *, dry_run: bool) -> None:
        """Put back (or preview putting back) everything the selected run wrote."""
        if self.busy():
            # One undo at a time: a second would share this dialog's state with the first.
            return
        self.used.emit("undo_preview" if dry_run else "undo")
        chosen = self._chosen_run(dry_run=dry_run)
        if chosen is None:
            return
        path, records = chosen
        if not dry_run and not self._confirm(count_targets(records)):
            return
        if not dry_run and self._busy():
            # A run may have started while the question was open.
            self._details.setPlainText(_("Wait for the run in progress to finish first."))
            return
        self._start(path, records, dry_run=dry_run)

    def _chosen_run(self, *, dry_run: bool) -> tuple[Path, list[WriteRecord]] | None:
        """Return the selected run's journal and records, or None after saying why not."""
        if not dry_run and self._busy():
            # A save in flight is writing the very files an undo would be reverting.
            self._details.setPlainText(_("Wait for the run in progress to finish first."))
            return None
        if (entry := _current(self._journals)) is None:
            self._details.setPlainText(_("Pick a run first."))
            return None
        path = Path(entry.data(PATH_ROLE))
        try:
            records = read_journal(path)
        except UndoError as exc:
            show_warning(self, _("Could not read that run"), str(exc))
            return None
        if not records:
            self._details.setPlainText(_("That run recorded no writes."))
            return None
        return path, records

    def _start(self, path: Path, records: list[WriteRecord], *, dry_run: bool) -> None:
        """Run the undo on a worker thread; its results come back to this dialog."""
        # Off the UI thread: copying every backup of a large run back held the window frozen.
        worker = UndoWorker(records, force=self._force.isChecked(), dry_run=dry_run)
        # Bound methods of this dialog, so Qt delivers them on the UI thread; a lambda would run
        # where the signal is sent, on the worker's. Everything is connected before the thread
        # starts: a fast undo could otherwise finish before its signals had anyone to reach.
        self._pending = (path, records, dry_run)
        worker.done.connect(self._on_worker_done)
        worker.failed.connect(self._on_worker_failed)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # Direct: the thread object lives on the UI thread, so a queued quit waited for the UI's
        # event loop, which shutdown() blocks in wait(). Quitting a thread is safe from any thread.
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_thread_finished)
        self._worker, self._thread = worker, thread
        self._set_working(working=True)
        self._details.setPlainText(_("Working..."))
        thread.start()

    def _set_working(self, *, working: bool) -> None:
        """Hold the buttons and the list while an undo runs, so a second cannot start beside it."""
        for widget in (
            self._undo_button,
            self._preview_button,
            self._journals,
            self._force,
            self._close_button,
        ):
            widget.setEnabled(not working)

    def _on_thread_finished(self) -> None:
        """Free the finished thread and its worker, then report what the undo did."""
        if self._thread is not None:
            self._thread.wait()  # finished is emitted from the thread's last moments
            self._thread.deleteLater()
        if self._worker is not None:
            self._worker.deleteLater()
        self._thread = self._worker = None
        self._set_working(working=False)
        self._undo_button.setEnabled(self._journals.count() > 0)
        # Reported only now, when the dialog is no longer busy: the window, told of the undo while
        # it still was, turned the photo's buttons off and had nothing to turn them on again.
        pending, results = self._pending, self._results
        self._pending = self._results = None
        if pending is not None and results is not None:
            path, records, dry_run = pending
            self._on_undone(path, records, results, dry_run=dry_run)
        self.idle.emit()

    def _on_worker_failed(self, error: str) -> None:
        """Say the undo stopped, and why; what it had already put back stays put back."""
        self._pending = None
        self._details.setPlainText(
            _("The undo stopped: {error}\nHelp > Open Logs has the details.").format(error=error),
        )
        self.status.emit(_("The undo stopped. See Help > Open Logs."))

    def reject(self) -> None:
        """Keep the dialog open while an undo runs: Esc and the close box wait for it too."""
        if not self.busy():
            super().reject()

    def shutdown(self) -> None:
        """Wait for an undo in flight, for the window that is closing: it is writing photos."""
        if self._thread is not None:
            # Its loop ends once the undo returns. Without the quit, a thread whose undo was over
            # still waited for one, which only the event loop this wait blocks could deliver.
            self._thread.quit()
            self._thread.wait()

    def busy(self) -> bool:
        """Whether an undo or a preview is running, which the window waits for before it closes."""
        return self._thread is not None

    def writing(self) -> bool:
        """Whether a running undo writes files: a preview only reads, so a run need not wait."""
        return self._thread is not None and self._pending is not None and not self._pending[2]

    def _on_worker_done(self, results: list[UndoResult]) -> None:
        """Keep the worker's results until its thread has ended (see _on_thread_finished)."""
        self._results = results

    def _on_undone(
        self,
        path: Path,
        records: list[WriteRecord],
        results: list[UndoResult],
        *,
        dry_run: bool,
    ) -> None:
        """Show what the undo did, and settle the journal it came from."""
        self._details.setPlainText(undo_details_text(results, dry_run=dry_run))
        summary = undo_summary(results)
        self.status.emit(_("Preview: {summary}").format(summary=summary) if dry_run else summary)
        if not dry_run:
            settle_journal(path, records, results)
            self.undone.emit(reverted_images(records, results))
            # The list changed, but the report of what was just put back stays on screen.
            self.refresh(keep_details=True)

    def _confirm(self, count: int) -> bool:
        """Ask before reverting: this rewrites files, and the run may not be the one in mind."""
        reply = QMessageBox.question(
            self,
            _("Undo this run?"),
            ngettext(
                "Put back {n} file? Sidecars the run created are deleted, and files it "
                "overwrote are restored from their backup.",
                "Put back {n} files? Sidecars the run created are deleted, and files it "
                "overwrote are restored from their backup.",
                count,
            ).format(n=count),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes


def _current(journals: QListWidget) -> QListWidgetItem | None:
    """Return the run picked in *journals*, or None: Qt's stubs leave out that it can be none."""
    item: QListWidgetItem | None = journals.currentItem()
    return item
