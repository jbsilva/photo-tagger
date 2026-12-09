# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The window's menu bar: File, Go, Tools, Settings, and Help.

The entries only start what other parts do, so the menus are built once from the parts they call.
:func:`build_window_menus` hands back the menus and the two actions a run turns off.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import QMessageBox

from photo_tagger import __version__
from photo_tagger.gui.common import DOCS_URL, LOG_FOLDER
from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _


if TYPE_CHECKING:
    from collections.abc import Callable

    from PySide6.QtWidgets import QMainWindow, QMenu, QMenuBar

    from photo_tagger.gui.connection import ConnectionBar
    from photo_tagger.gui.library_panel import LibraryPanel
    from photo_tagger.gui.review_controller import ReviewController
    from photo_tagger.gui.run_coordinator import RunCoordinator
    from photo_tagger.gui.settings_menu import SettingsMenu
    from photo_tagger.gui.watch_controller import WatchController


@dataclass(frozen=True, slots=True)
class MenuParts:
    """The parts of the window the menu entries call."""

    library: LibraryPanel
    review: ReviewController
    runs: RunCoordinator
    watch: WatchController
    settings_menu: SettingsMenu
    connection_bar: ConnectionBar
    show_vocabulary_builder: Callable[[], None]
    show_undo_dialog: Callable[[], None]
    # Counts one use of a feature, for the session beacon.
    count: Callable[[str], None]


@dataclass(frozen=True, slots=True)
class WindowMenus:
    """
    The menus of the bar, and the two actions a run turns off.

    The menus are kept: QAction.menu() hands out a transient wrapper that shiboken may delete, so
    tests (and future code) need a stable reference to the menu itself.
    """

    file: QMenu
    go: QMenu
    tools: QMenu
    help: QMenu
    # Held back during a run, with the Test button: a second model request beside the run's
    # competes for a local server, and its modal answer covers the window mid-run.
    test_action: QAction
    # Harmonizing rewrites the proposals a run is still producing, so it waits its turn.
    harmonize_action: QAction


def build_window_menus(window: QMainWindow, parts: MenuParts) -> WindowMenus:
    """Build the menu bar: File actions, the Go trail, the Tools jobs, Settings, and Help."""
    menubar = window.menuBar()
    file_menu = _build_file_menu(window, menubar, parts.library)
    go_menu = _build_go_menu(menubar, parts.review)
    tools_menu, harmonize = _build_tools_menu(menubar, parts)
    menubar.addMenu(parts.settings_menu)
    help_menu, test_action = _build_help_menu(window, menubar, parts)
    return WindowMenus(
        file=file_menu,
        go=go_menu,
        tools=tools_menu,
        help=help_menu,
        test_action=test_action,
        harmonize_action=harmonize,
    )


def _build_file_menu(window: QMainWindow, menubar: QMenuBar, library: LibraryPanel) -> QMenu:
    """Build the File menu: adding photos, the CSV report, clearing the list, and Quit."""
    menu = menubar.addMenu(_("File"))
    menu.addAction(_("Add Photos..."), library.choose_files)
    menu.addAction(_("Add Folder..."), library.choose_folder)
    menu.addSeparator()
    export_action = menu.addAction(_("Export CSV Report..."), library.export_csv)
    export_action.setToolTip(
        tooltip(
            "Save a CSV report of every photo: generated and existing metadata, EXIF, and "
            "token usage.",
        ),
    )
    menu.addSeparator()
    menu.addAction(_("Clear List"), library.clear)
    menu.addSeparator()
    quit_action = menu.addAction(_("Quit"), window.close)
    quit_action.setShortcut(QKeySequence.StandardKey.Quit)
    quit_action.setMenuRole(QAction.MenuRole.QuitRole)
    return menu


def _build_go_menu(menubar: QMenuBar, review: ReviewController) -> QMenu:
    """
    Build the Go menu: the Back/Forward trail plus the jump up to the enclosing folder.

    The actions themselves belong to the review pane and are already on its nav row; adding them to
    a menu is what arms their keyboard shortcuts.
    """
    menu = menubar.addMenu(_("Go"))
    menu.setToolTipsVisible(True)
    menu.addAction(review.back_action)
    menu.addAction(review.forward_action)
    menu.addSeparator()
    review.up_action.setToolTip(
        tooltip("Show the thumbnail grid of the folder holding the open photo."),
    )
    menu.addAction(review.up_action)
    return menu


def _build_tools_menu(menubar: QMenuBar, parts: MenuParts) -> tuple[QMenu, QAction]:
    """Build the Tools menu: the jobs that act on a whole library rather than one photo."""
    menu = menubar.addMenu(_("Tools"))
    menu.setToolTipsVisible(True)
    build = menu.addAction(_("Build Vocabulary..."), parts.show_vocabulary_builder)
    build.setToolTip(
        tooltip(
            "Write a keyword file out of the keywords your photos already carry, which is what "
            "the strict vocabulary needs to enforce.",
        ),
    )
    harmonize = menu.addAction(_("Harmonize Shoots Now"), parts.runs.harmonize_now)
    harmonize.setToolTip(
        tooltip(
            "Make the keywords of each shoot agree with each other: the spelling and the "
            "hierarchy most of the shoot used win for all of it. Runs automatically after "
            "every generation once a session gap is set (Settings > Keyword Rules).",
        ),
    )
    menu.addSeparator()
    menu.addAction(parts.watch.action)
    menu.addSeparator()
    undo = menu.addAction(_("Undo Writes..."), parts.show_undo_dialog)
    undo.setToolTip(
        tooltip(
            "Put back what a recorded run wrote: sidecars it created are deleted, files it "
            "overwrote are restored from the ExifTool backup. Covers CLI runs too.",
        ),
    )
    return menu, harmonize


def _build_help_menu(
    window: QMainWindow,
    menubar: QMenuBar,
    parts: MenuParts,
) -> tuple[QMenu, QAction]:
    """Build the Help menu: the docs, Test Connection, the logs, and About."""
    count = parts.count
    menu = menubar.addMenu(_("Help"))
    menu.addAction(_("Documentation"), lambda: open_docs(count))
    menu.addSeparator()
    test_action = menu.addAction(_("Test Connection"), parts.connection_bar.test_connection)
    menu.addAction(_("Open Logs"), lambda: open_logs(count))
    menu.addSeparator()
    about_action = menu.addAction(_("About Photo Tagger"), lambda: show_about(window, count))
    about_action.setMenuRole(QAction.MenuRole.AboutRole)
    return menu, test_action


def open_docs(count: Callable[[str], None]) -> None:
    """Open the online documentation, counting the visit."""
    count("docs")
    QDesktopServices.openUrl(QUrl(DOCS_URL))


def show_about(window: QMainWindow, count: Callable[[str], None]) -> None:
    """Show a small About dialog with the version and project link."""
    count("about")
    QMessageBox.about(
        window,
        _("About Photo Tagger"),
        f"<b>Photo Tagger {__version__}</b><br><br>"
        + _("Describe photos and add keywords with a vision-language model.")
        + "<br><br>"
        '<a href="https://github.com/jbsilva/photo-tagger">github.com/jbsilva/photo-tagger</a>',
    )


def open_logs(count: Callable[[str], None]) -> None:
    """Reveal the log folder in the OS file browser so the user can read the run logs."""
    count("open_logs")
    LOG_FOLDER.mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_FOLDER)))
