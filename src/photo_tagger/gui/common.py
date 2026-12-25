# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
Constants the GUI modules share, and where their settings are saved.

The app's own folder, the item-data roles and tree columns the list and the grid agree on, the
labels more than one dialog uses, and the config file a setting is written into.
"""

import html
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QWidget

from photo_tagger.config import expand_tilde
from photo_tagger.config_file import user_config_path
from photo_tagger.errors import ConfigFileError
from photo_tagger.i18n import gettext_noop


# The folder for everything the window writes for itself: the logs, the result cache, and the
# vocabulary file the builder offers to create.
APP_DIR = Path.home() / ".photo-tagger"
# A stable, cwd-independent place for the GUI's logs. The CLI defaults to ./logs, but a windowed
# app has no meaningful working directory (it may be launched from Finder with cwd "/"), so the
# logs live under the user's home where the "Open logs" button can always find them.
LOG_FOLDER = APP_DIR / "logs"
# The GUI cache lives next to the GUI logs unless the config names a cache_file. Sharing the
# CLI's default would be wrong: the CLI has no default cache, it only caches when asked.
DEFAULT_CACHE_FILE = APP_DIR / "cache.sqlite"
# Where the vocabulary builder offers to write, next to the logs and the cache. It is only the
# pre-filled suggestion; the dialog's Choose button puts the file wherever the user keeps theirs.
DEFAULT_VOCABULARY_FILE = APP_DIR / "vocabulary.txt"

DOCS_URL = "https://docs.tagger.photo/"
TELEMETRY_DOCS_URL = f"{DOCS_URL}telemetry/"

PATH_ROLE = Qt.ItemDataRole.UserRole
IS_DIR_ROLE = Qt.ItemDataRole.UserRole + 1
STATUS_RANK_ROLE = Qt.ItemDataRole.UserRole + 2  # lifecycle rank for sorting the Status column
SAVE_MARK_ROLE = Qt.ItemDataRole.UserRole + 3  # the SaveMark a row shows, to skip a no-op repaint
DIR_MARK = "dir"  # truthy sentinel stored on folder tree items; files leave the role unset

# Tree columns, in display order.
COL_NAME = 0
COL_TYPE = 1
COL_STATUS = 2
COL_TAGGED = 3

# View modes for the left photo pane (shared by MainWindow and telemetry reporting).
VIEW_TREE = "tree"
VIEW_LIST = "list"

# Placeholder shown when a photo has no existing title/description/keywords. Module-level strings
# use gettext_noop (extraction marker); their use sites translate with _() at display time.
NONE_LABEL = gettext_noop("(none)")

# Title of the warning box shown when persisting a setting to the config file fails.
CONFIG_SAVE_ERROR_TITLE = gettext_noop("Could not save the config file")

# What a rewrite of the config file can raise that the window reports instead of crashing on: the
# disk, a file that is not TOML we can edit, and one that is not UTF-8 (a Latin-1 comment).
CONFIG_WRITE_ERRORS = (OSError, UnicodeDecodeError, ConfigFileError)

# Shown when a save is asked for while the save options would write nothing at all.
PICK_A_FIELD = gettext_noop("Pick at least one field to write (Title, Description, or Keywords).")

# Shown when a save is asked for while the copyright cannot be read: the photos would be written
# without the credit the user set. Unchecking is the way out for a set_tags no dialog can edit.
FIX_THE_COPYRIGHT = gettext_noop(
    "No photo is saved while Settings > Copyright has an error. Fix it there, or uncheck Save "
    "Options > Write Copyright.",
)

# Button labels every dialog uses. Named once so the catalogs hold one entry each and the dialogs
# cannot drift apart; the use sites translate them with _() like the other module-level strings.
CHOOSE_LABEL = gettext_noop("Choose...")
CLOSE_LABEL = gettext_noop("Close")

# The note under the settings a dialog keeps for the session only.
SESSION_NOTE = gettext_noop(
    "Kept for this session. Settings > Save Settings as Defaults writes them to the config file, "
    "which CLI runs read too.",
)


def config_target() -> Path:
    """
    Return the config file a setting is saved into: the one the environment names, or the user's.

    A named file that is missing is created there: the user's own file is not the one they chose.
    """
    named = os.getenv("PHOTO_TAGGER_CONFIG")
    return expand_tilde(named) if named else user_config_path()


def show_warning(parent: QWidget | None, title: str, text: str) -> None:
    """
    Show a warning whose text appears as written, never as HTML.

    A message box guesses rich text from what it is given, and an error body from a proxy or a
    model server is often an HTML page: rendered, it could show anything, links and images included.
    The text is escaped into a paragraph of its own, so the box shows its characters, line breaks
    kept.
    """
    escaped = html.escape(text, quote=False).replace("\n", "<br>")
    QMessageBox.warning(parent, title, f"<p>{escaped}</p>")
