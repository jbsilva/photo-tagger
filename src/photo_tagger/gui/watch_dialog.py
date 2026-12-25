# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The Tools > Watch Folder dialog: which folder to poll, how, and what to do with new photos."""

lazy from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from photo_tagger.config import DEFAULT_INTERVAL_SECONDS, DEFAULT_SETTLE_SECONDS, expand_tilde
from photo_tagger.gui.common import show_warning
from photo_tagger.gui.widgets import blurb, button_row, path_row
from photo_tagger.gui_state.runs import WatchSettings
from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _


class WatchDialog(QDialog):
    """
    Ask for the folder to watch and how to treat what lands in it.

    Only the question lives here: the watch itself runs in the WatchController, which hands each new
    photo to the window's list and its generate-then-save chain. The dialog is kept for the window's
    lifetime, so the folder typed last time is still there the next time it opens.
    """

    def __init__(self, parent: QWidget, *, recursive: bool) -> None:
        """Build the dialog; *recursive* seeds its subfolder toggle from the folder-scan option."""
        super().__init__(parent)
        self._extensions = ""
        self.setWindowTitle(_("Watch a folder"))
        self.setMinimumWidth(600)
        box = QVBoxLayout(self)
        intro = blurb(
            _(
                "Point this at the folder your card reader, tethered capture, or sync client "
                "fills. Photos already there are picked up first, then each new one as it lands.",
            ),
        )
        box.addWidget(intro)
        box.addLayout(self._build_form(recursive=recursive))

        self._generate = QCheckBox(_("Generate each new photo"))
        self._generate.setChecked(True)
        box.addWidget(self._generate)
        self._save = QCheckBox(_("Save it too, without reviewing"))
        self._save.setToolTip(
            tooltip(
                "Off by default: the window is built around reviewing before writing. Turn it on "
                "for an unattended import, where it behaves like the CLI's watch command.",
            ),
        )
        box.addWidget(self._save)
        # Saving without generating has nothing to save: keep the box off and out of reach then.
        self._generate.toggled.connect(self._on_generate_toggled)

        start = QPushButton(_("Start Watching"))
        start.setObjectName("primary")
        start.clicked.connect(self._on_start)
        cancel = QPushButton(_("Cancel"))
        cancel.clicked.connect(self.reject)
        box.addLayout(button_row(cancel, start))

    def _on_generate_toggled(self, checked: bool) -> None:  # noqa: FBT001 - Qt's signal signature.
        """Turn Save off and grey it out while Generate is off."""
        if not checked:
            self._save.setChecked(False)
        self._save.setEnabled(checked)

    def _build_form(self, *, recursive: bool) -> QFormLayout:
        """Build the form: which folder to poll, how often, and how long to wait."""
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._folder = QLineEdit()
        self._folder.setPlaceholderText(_("(pick a folder)"))
        form.addRow(_("Folder"), path_row(self._folder, self._choose_folder))

        self._recursive = QCheckBox(_("Include subfolders"))
        self._recursive.setChecked(recursive)
        form.addRow("", self._recursive)

        self._interval = QDoubleSpinBox()
        self._interval.setRange(1.0, 3600.0)
        self._interval.setDecimals(0)
        self._interval.setValue(DEFAULT_INTERVAL_SECONDS)
        self._interval.setSuffix(_(" seconds"))
        self._interval.setToolTip(
            tooltip(
                "How often the folder is listed. Polling behaves the same on every platform and "
                "over network shares.",
            ),
        )
        form.addRow(_("Check every"), self._interval)

        self._settle = QDoubleSpinBox()
        self._settle.setRange(0.0, 600.0)
        self._settle.setDecimals(0)
        self._settle.setValue(DEFAULT_SETTLE_SECONDS)
        self._settle.setSuffix(_(" seconds"))
        self._settle.setToolTip(
            tooltip(
                "How long a file must sit unchanged before it is picked up, so a photo still "
                "being copied is left alone until the copy finishes.",
            ),
        )
        form.addRow(_("Settle for"), self._settle)
        return form

    def _choose_folder(self) -> None:
        """Pick the folder to watch."""
        folder = QFileDialog.getExistingDirectory(
            self,
            _("Choose a folder to watch"),
            self._folder.text(),
        )
        if folder:
            self._folder.setText(folder)

    def ask(self, *, extensions: str) -> WatchSettings | None:
        """
        Open the dialog and return the watch to start, or None when it was cancelled.

        *extensions* are the folder-scan file types in force now; the watch picks up the same ones.
        """
        self._extensions = extensions
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        return self.settings()

    def _typed_folder(self) -> Path:
        """Return the folder in the field as a full path, so a question or a log names it all."""
        return expand_tilde(self._folder.text().strip()).absolute()

    def settings(self) -> WatchSettings:
        """Return the watch the dialog describes."""
        return WatchSettings(
            folders=(self._typed_folder(),),
            extensions=self._extensions,
            recursive=self._recursive.isChecked(),
            interval=self._interval.value(),
            settle=self._settle.value(),
            generate=self._generate.isChecked(),
            save=self._save.isChecked(),
        )

    def _on_start(self) -> None:
        """Close on Start, unless there is no folder to watch, or it is missing by mistake."""
        if not self._folder.text().strip():
            show_warning(self, _("Pick a folder"), _("Choose the folder to watch first."))
            return
        folder = self._typed_folder()
        if folder.is_dir() or self._confirm_missing(folder):
            self.accept()

    def _confirm_missing(self, folder: Path) -> bool:
        """
        Ask whether to wait for *folder*, which is not a folder now.

        It may be a typo, which would watch nothing without a word, or a card or a share that comes
        later. A file in its place is refused: no photo can arrive in it.
        """
        if folder.exists():
            show_warning(
                self,
                _("Pick a folder"),
                _("{folder} is a file, not a folder.").format(folder=folder),
            )
            return False
        reply = QMessageBox.question(
            self,
            _("Watch a folder that is not there?"),
            _("{folder} is not there now. Watch it anyway and start when it appears?").format(
                folder=folder,
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes
