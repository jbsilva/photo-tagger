# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
Settings > Save Defaults and Edit Config File: the window's choices, written to the config file.

An existing file is merged, not replaced: only the keys the window manages change, and comments,
ordering, and every other setting survive (but not the API key of another provider). A missing file
is made from a template.
"""

lazy from collections.abc import Callable
lazy from pathlib import Path

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QWidget

from photo_tagger.atomic import write_text_atomic
from photo_tagger.gui.common import (
    CONFIG_SAVE_ERROR_TITLE,
    CONFIG_WRITE_ERRORS,
    config_target,
    show_warning,
)
from photo_tagger.gui_state.connection import url_carries_credentials
from photo_tagger.gui_state.settings_file import (
    GuiConfigValues,
    config_toml_text,
    drops_api_key,
    merged_config_text,
)
from photo_tagger.i18n import _


class ConfigSaver(QObject):
    """
    Write the window's choices to the config file, or open that file in the user's editor.

    *values* collects the choices to persist (never the API key). *templates_usable* says whether
    the copyright templates parse: the CLI checks them when it starts, so a broken one saved here
    would stop every later run, a scheduled watch included.
    """

    status = Signal(str)
    used = Signal(str)

    def __init__(
        self,
        window: QWidget,
        *,
        values: Callable[[], GuiConfigValues],
        templates_usable: Callable[[], bool],
    ) -> None:
        """Save what *values* returns, refusing while *templates_usable* says no."""
        super().__init__(window)
        self._window = window
        self._values = values
        self._templates_usable = templates_usable

    def save(self) -> None:
        """Persist the window's current choices into the config file."""
        self.used.emit("save_defaults")
        if not self._templates_usable():
            show_warning(
                self._window,
                _(CONFIG_SAVE_ERROR_TITLE),
                _(
                    "Settings > Copyright holds a template with an error, so nothing was saved. "
                    "Fix it there first.",
                ),
            )
            return
        target = config_target()
        values = self._values()
        if url_carries_credentials(values.api_base_url) and not self._confirm_secret_in(target):
            self.status.emit(_("Nothing was saved."))
            return
        try:
            if target.exists():
                existing = target.read_text(encoding="utf-8-sig")
                text = merged_config_text(
                    existing,
                    values,
                    config_folder=target.parent.absolute(),
                )
                note = _("Updated {target} (other settings and comments preserved).")
                if drops_api_key(existing, values):
                    # It may be the user's only copy, so its removal is never silent.
                    removed = _("The API key in it was for another provider, so it was removed.")
                    note = f"{note} {removed}"
            else:
                text = config_toml_text(values)
                note = _("Saved defaults to {target}.")
            write_text_atomic(target, text, follow_symlink=True)
        except CONFIG_WRITE_ERRORS as exc:
            # Not TOML we can rewrite in place, or not UTF-8 at all. Reporting it
            # is the whole point of the dialog; letting it out of a Qt slot crashed the window.
            show_warning(self._window, _(CONFIG_SAVE_ERROR_TITLE), str(exc))
            return
        self.status.emit(note.format(target=target))

    def edit(self) -> None:
        """Open the config file in the user's editor, creating it first if it does not exist."""
        self.used.emit("edit_config")
        target = config_target()
        if not target.exists():
            self.save()
        if target.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _confirm_secret_in(self, target: Path) -> bool:
        """Ask before a base URL that holds a secret goes into the config file as plain text."""
        reply = QMessageBox.question(
            self._window,
            _("Save a password in the configuration file?"),
            _(
                "The base URL holds a user name, a password, or a key. Saved, it is plain text in "
                "{target}, and anyone who can read that file can read it. Save anyway?",
            ).format(target=target),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes
