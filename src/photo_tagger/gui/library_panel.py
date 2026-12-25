# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The photo list panel: adding and removing photos, the search, the view, and bulk selection.

The :class:`LibraryPanel` is the left side of the window. It owns the tree and the metadata scan,
and carries out what its buttons and menus ask, right-click menus included. It reads the window
through :class:`LibraryHost`, and reports through its ``status`` and ``used`` signals.
"""

import subprocess  # nosec B404  # only used to reveal a photo in the OS file browser
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol
lazy from collections.abc import Callable, Generator, Iterable

from loguru import logger
from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QToolButton,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from photo_tagger.config_file import fitting_value
from photo_tagger.csv_report import write_report
from photo_tagger.discovery import load_skip_list, skip_list_matches
from photo_tagger.errors import DiscoveryError
from photo_tagger.gui.common import IS_DIR_ROLE, PATH_ROLE, VIEW_LIST, VIEW_TREE, show_warning
from photo_tagger.gui.context_menus import build_bulk_context_menu, build_single_context_menu
from photo_tagger.gui.photo_tree import PhotoTree
from photo_tagger.gui.scan_controller import ScanController
from photo_tagger.gui.select_menu import SelectMenu
from photo_tagger.gui.style import svg_icon
from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.widgets import hint_label, leave_files_to_window
from photo_tagger.gui.workers import LivePhotoWorker
from photo_tagger.gui_state.columns import SORT_TAGGED, SORT_TYPE
from photo_tagger.gui_state.files import (
    DEFAULT_GUI_EXTENSIONS,
    expand_inputs,
    file_dialog_name_filters,
    live_photo_candidates,
    new_paths,
    reveal_command,
    with_videos,
)
from photo_tagger.gui_state.items import (
    PENDING,
    READY,
    PhotoItem,
    hold_edits_after_undo,
    mark_for_reread,
    unsaved_count,
)
from photo_tagger.gui_state.saving import SaveOptions, photo_item_to_report_row
from photo_tagger.gui_state.selection import (
    SCAN_FILTERS,
    SelectionChange,
    TaggedCriterion,
    apply_selection,
    deselect_paths,
    keys_by_check,
    keys_for_rows,
    matches_name_pattern,
)
from photo_tagger.gui_state.text import tooltip, wrap_tooltip
from photo_tagger.gui_state.undo_view import photos_beside
from photo_tagger.i18n import _, gettext_noop, ngettext
from photo_tagger.video.support import install_hint, videos_available
lazy from photo_tagger.gui.detail_pane import DetailPane
lazy from photo_tagger.gui.folder_grid import FolderGrid
lazy from photo_tagger.gui.run_bar import RunBar
lazy from photo_tagger.gui.run_coordinator import RunCoordinator
lazy from photo_tagger.gui_state.usage import GuiUsage
lazy from photo_tagger.settings import Defaults


# Edge of the small drawn icons in the row above the photo list, in pixels.
_TOOLBAR_ICON = 14

# How long the search box waits after a keystroke before it re-filters the list. Long enough that
# typing a word rebuilds the tree once rather than once per letter, short enough to feel live.
_SEARCH_DEBOUNCE_MS = 150
# How long closing the window waits for a Live Photo check: one batched ExifTool read of videos.
_LIVE_CHECK_STOP_TIMEOUT_MS = 2000

# How the photo list is laid out, picked from the small view button above it. Each entry is
# (mode, menu label, tooltip). The wording follows what file browsers call these, rather than
# inventing our own.
_VIEW_MODES: tuple[tuple[str, str, str], ...] = (
    (
        VIEW_TREE,
        gettext_noop("View as Tree"),
        gettext_noop("Group each photo under the folder it came from."),
    ),
    (
        VIEW_LIST,
        gettext_noop("View as List"),
        gettext_noop(
            "List every photo at one level, so clicking Status or Type sorts the whole list "
            "rather than each folder on its own. Folder rows (and their checkboxes) are gone "
            "while it is on; a photo's folder still opens from Go > Enclosing Folder.",
        ),
    ),
)


class LibraryHost(Protocol):
    """What the photo list reads off the window, and what it asks the window to do."""

    @property
    def items(self) -> dict[str, PhotoItem]:
        """The photos, by path."""
        ...

    @property
    def current(self) -> PhotoItem | None:
        """The photo the right pane has open, if any."""
        ...

    @property
    def runs(self) -> RunCoordinator:
        """The runs, which say when the window is busy."""
        ...

    @property
    def folder_grid(self) -> FolderGrid:
        """The thumbnail grid of a folder."""
        ...

    @property
    def detail(self) -> DetailPane:
        """The pane that reviews one photo."""
        ...

    @property
    def usage(self) -> GuiUsage:
        """What the window counts for its telemetry."""
        ...

    @property
    def raw_config(self) -> dict[str, Any]:
        """The config file as read."""
        ...

    @property
    def defaults(self) -> Defaults:
        """The settings the config file resolves to, their types checked."""
        ...

    @property
    def run_bar(self) -> RunBar:
        """The bar under the panes, with Retry Failed."""
        ...

    @property
    def closing(self) -> bool:
        """Whether the window is closing."""
        ...

    def commit_current(self) -> None:
        """Fold the open photo's visible edits into its state."""
        ...

    def save_options(self) -> SaveOptions:
        """Return how a save writes, which the CSV report follows."""
        ...

    def refresh_status_cell(self, item: PhotoItem) -> None:
        """Repaint *item*'s status in the list and the grid."""
        ...

    def update_status(self) -> None:
        """Write the photo count summary to the status line."""
        ...

    def show_empty(self) -> None:
        """Show the idle page in the right pane."""
        ...

    def refilter_grid_now(self) -> None:
        """Apply the grid's filter at once, instead of after the usual pause."""
        ...

    def after_tree_rebuilt(self) -> None:
        """Mend what a rebuild of the list touched: the grid, the history, the open row."""
        ...


class LibraryPanel(QWidget):
    """
    The left side of the window: the photo list and everything that adds to it or picks from it.

    ``syncing`` is set while the panel changes the tree itself, so the window can tell that from a
    user's click.
    """

    status = Signal(str)
    used = Signal(str)
    # The Live Photo check is over, with nothing left to check: a Generate that waited can start.
    live_check_idle = Signal()

    def __init__(self, window: QWidget, host: LibraryHost) -> None:
        """Build the panel's widgets; the scan starts when photos are added."""
        super().__init__(window)
        self._host = host
        self.syncing = False
        # The Select menu's last name pattern, so refining one is a small edit, not a retype.
        self._last_name_pattern = ""
        # The check for Live Photo clips among the videos a folder scan added, and the videos that
        # arrived while it ran, checked next.
        self._live_check = WorkerRunner[LivePhotoWorker](self)
        self._live_queue: list[Path] = []
        self._live_batch: list[Path] = []
        # Clips the check named while a run held the window: they leave the list when it ends.
        self._live_held: list[str] = []
        self._last_list: QObject | None = None  # the tree or the grid, for Remove
        self._build()

    def _build(self) -> None:
        """Lay the panel out: the add, select, and remove row, the search, the list, the scan."""
        box = QVBoxLayout(self)
        box.addLayout(self._build_tree_controls())
        box.addLayout(self._build_search_row())

        self.tree = PhotoTree(self, self._host.items)
        self.tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.bind_remove_keys(self.tree)
        box.addWidget(self.tree, stretch=1)
        self.scan: ScanController = ScanController(
            self,
            photos=self._host.items.items,
            photo=self._host.items.get,
            closing=lambda: self._host.closing,
        )
        self.scan.sidecars_found.connect(self._on_sidecars_found)
        self.scan.fields_read.connect(self._on_fields_read)
        self.scan.uncheck_requested.connect(self._apply_tagged_criterion)
        box.addWidget(self.scan.row)

        hint = hint_label(
            _("Drag photos or folders here. Select one and press Delete to remove it."),
        )
        box.addWidget(hint)

    def bind_remove_keys(self, view: QWidget) -> None:
        """
        Have Delete and Backspace remove what is selected in *view*, the tree or the grid.

        Its focus is followed too, so the Remove button knows which of the two was used last.
        """
        view.installEventFilter(self)
        for key in (QKeySequence.StandardKey.Delete, QKeySequence(Qt.Key.Key_Backspace)):
            shortcut = QShortcut(key, view)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._remove_selected)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override.
        """Note which list took the focus last, the tree or the grid; let every event through."""
        if event.type() == QEvent.Type.FocusIn:
            self._last_list = watched
        return super().eventFilter(watched, event)

    def _build_tree_controls(self) -> QHBoxLayout:
        """Build the row above the search: Add Photos, Select, and Remove."""
        controls = QHBoxLayout()

        # One split button: a click adds files; the arrow offers the folder dialog and the scan
        # options. Native file dialogs cannot select files and folders at once, so the split is
        # the closest single-control equivalent (drag-and-drop takes both anyway).
        add = QToolButton()
        add.setObjectName("add")
        add.setText(_("Add Photos..."))
        add.setToolTip(
            tooltip(
                "Add photos (click), or open the arrow for adding a whole folder and for the "
                "folder-scan options. Dragging files or folders onto the window also works.",
            ),
        )
        add.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        add.clicked.connect(self.choose_files)
        add.setMenu(self._build_add_menu())
        controls.addWidget(add)
        controls.addStretch(1)

        select = QPushButton(_("Select"))
        select.setObjectName("menubutton")
        select.setToolTip(tooltip("Check or uncheck photos in bulk."))
        select.setMenu(self._build_select_menu())
        controls.addWidget(select)

        # A split button like Add: a click removes the highlighted rows, and the arrow removes by
        # checkbox, since the rows a user highlights and the photos they checked are not the same.
        remove = QToolButton()
        remove.setObjectName("split")
        remove.setText(_("Remove"))
        remove.setToolTip(
            tooltip(
                "Remove the selected folder, photos, or thumbnails from the list (or press "
                "Delete). Open the arrow to remove every checked or every unchecked photo instead.",
            ),
        )
        remove.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        remove.clicked.connect(self._remove_selected)
        remove.setMenu(self._build_remove_menu())
        controls.addWidget(remove)
        return controls

    def _build_add_menu(self) -> QMenu:
        """Build the Add button's arrow menu: the folder dialog plus the folder-scan settings."""
        menu = QMenu(self)
        menu.addAction(_("Add Folder..."), self.choose_folder)
        menu.addSeparator()
        panel = QWidget()
        form = QFormLayout(panel)
        # Not from the defaults: without the key those are the CLI's, which scan fewer types and no
        # subfolders.
        raw = self._host.raw_config
        extensions = raw.get("extensions", DEFAULT_GUI_EXTENSIONS)
        self.extensions = QLineEdit(
            fitting_value("extensions", str, extensions, DEFAULT_GUI_EXTENSIONS),
        )
        self.extensions.setMinimumWidth(280)
        self.extensions.setToolTip(
            tooltip(
                "Extensions to scan for in folders (comma-separated).\n"
                "Case-insensitive: jpg matches .JPG. Note jpeg is separate from jpg.",
            ),
        )
        form.addRow(_("File types"), self.extensions)
        self.recursive = QCheckBox(_("Include subfolders"))
        recursive = fitting_value("recursive", bool, raw.get("recursive", True), default=True)
        self.recursive.setChecked(recursive)
        self.recursive.setToolTip(tooltip("Descend into subfolders when adding a folder."))
        form.addRow("", self.recursive)
        video = self._host.defaults.video
        self.live_photos = video.video_live_photos
        self.videos = QCheckBox(_("Include videos"))
        self.videos.setChecked(video.videos)
        self.videos.setToolTip(
            tooltip(
                "Also add the videos in a folder ({types}). A video is described from one sheet of "
                "its frames, and its tags go to an XMP sidecar: the video file is never written.",
                types=video.video_ext,
            ),
        )
        if not videos_available():
            # Without PyAV a video can be neither previewed nor tagged (the macOS app has none).
            self.videos.setChecked(False)
            self.videos.setEnabled(False)
            self.videos.setToolTip(wrap_tooltip(install_hint()))
        form.addRow("", self.videos)
        host = QWidgetAction(menu)
        host.setDefaultWidget(panel)
        menu.addAction(host)
        return menu

    def videos_to_save(self) -> bool:
        """
        Return the Include videos value for Save Defaults: the config's own when greyed out.

        A box greyed out for want of PyAV must not save over the CLI's setting in the config file.
        """
        if self.videos.isEnabled():
            return self.videos.isChecked()
        return self._host.defaults.video.videos

    def scan_extensions(self) -> str:
        """Return the types a folder scan takes: the File types box, and the videos when on."""
        return with_videos(
            self.extensions.text().strip(),
            self._host.defaults.video.video_ext,
            videos=self.videos.isChecked(),
        )

    def _build_remove_menu(self) -> QMenu:
        """Build the Remove button's arrow menu: drop photos by their checkbox, not by selection."""
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        checked = menu.addAction(_("Remove Checked"), lambda: self._remove_by_check(checked=True))
        checked.setToolTip(tooltip("Take every checked photo off the list. Files are untouched."))
        unchecked = menu.addAction(
            _("Remove Unchecked"),
            lambda: self._remove_by_check(checked=False),
        )
        unchecked.setToolTip(
            tooltip(
                "Keep only the checked photos: take the rest off the list. Files are untouched.",
            ),
        )
        return menu

    def _build_search_row(self) -> QHBoxLayout:
        """Build the slim row right above the list: the search box, and the view-mode button."""
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText(_("Search photos"))
        self.search.setAccessibleName(_("Search photos"))
        self.search.setClearButtonEnabled(True)
        leave_files_to_window(self.search)
        self.search.addAction(
            svg_icon("search.svg"),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.search.setToolTip(
            tooltip(
                "Show only the photos whose name matches. Plain text matches anywhere in the "
                "name, and *, ? and [] are wildcards, so *_edit.jpg works. This changes what "
                "the list shows, not what a run processes: a hidden photo that is checked is "
                "still generated and saved.",
            ),
        )
        # Re-filtering rebuilds every row, so a long list is rebuilt once per word typed rather
        # than once per letter.
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(_SEARCH_DEBOUNCE_MS)
        self.search_timer.timeout.connect(self._apply_search)
        self.search.textChanged.connect(lambda _text: self.search_timer.start())
        row.addWidget(self.search, stretch=1)
        row.addWidget(self._build_view_button())
        return row

    def _apply_search(self) -> None:
        """Redraw the list through the current search text."""
        if self.search.text().strip():
            self.used.emit("search")
        self.rebuild_tree()
        self._host.update_status()

    def _visible_paths(self) -> list[Path]:
        """
        Return the photos the list draws: all of them, or those the search box matches.

        Only the view narrows. What a run processes is still every checked photo, the same way the
        thumbnail grid's own filter never changed what Generate Selected picks up.
        """
        query = self.search.text().strip()
        if not query:
            return self.item_paths()
        items = self._host.items.values()
        return [item.path for item in items if matches_name_pattern(item, query)]

    def _build_view_button(self) -> QToolButton:
        """
        Build the small view-mode button that sits above the photo list.

        Deliberately quiet: an icon that opens a menu, the way a file browser offers its list and
        tree views, rather than a labelled button competing with Select and Remove for a choice most
        people make once.
        """
        button = self.view_button = QToolButton()
        button.setObjectName("viewmode")
        # An icon alone gives a screen reader nothing to say.
        button.setAccessibleName(_("Photo list layout"))
        button.setIcon(svg_icon("list-view.svg"))
        button.setIconSize(QSize(_TOOLBAR_ICON, _TOOLBAR_ICON))
        # Flat: without this some styles paint a raised button frame around the icon, which is
        # exactly the weight this control is meant not to have.
        button.setAutoRaise(True)
        # The menu is popped by hand rather than attached with setMenu: an attached one makes Qt
        # paint its arrow over the icon, and the arrow is not reliably styled away.
        button.clicked.connect(self._show_view_menu)
        menu = self.view_menu = QMenu(self)
        menu.setToolTipsVisible(True)
        group = self._view_group = QActionGroup(self)
        self.view_actions = {}
        for mode, label, hint in _VIEW_MODES:
            action = QAction(_(label), self)
            action.setCheckable(True)
            action.setChecked(mode == VIEW_TREE)
            action.setToolTip(tooltip(hint))
            group.addAction(action)
            menu.addAction(action)
            self.view_actions[mode] = action
        self._refresh_view_button()
        # One connection covers both directions: the group unchecks the other mode for us.
        self.view_actions[VIEW_LIST].toggled.connect(self._on_view_mode_changed)
        return button

    def _show_view_menu(self) -> None:
        """Drop the view menu under the button, the way an attached menu would."""
        self.view_menu.popup(self.view_button.mapToGlobal(self.view_button.rect().bottomLeft()))

    def flat_list(self) -> bool:
        """Whether the photo list is flat, rather than grouped under folder rows."""
        return self.view_actions[VIEW_LIST].isChecked()

    def _on_view_mode_changed(self, _flat: bool) -> None:  # noqa: FBT001 - Qt toggled(bool) slot.
        """Rebuild the list the other way round; the rebuild restores what was open."""
        self.used.emit("view_mode")
        self._refresh_view_button()
        self.rebuild_tree()

    def _refresh_view_button(self) -> None:
        """Name the active mode in the button's tooltip, since the button itself never says."""
        active = next(
            label for mode, label, _hint in _VIEW_MODES if self.view_actions[mode].isChecked()
        )
        self.view_button.setToolTip(
            tooltip("How the photo list is laid out. Now: {mode}.", mode=_(active)),
        )

    def _build_select_menu(self) -> SelectMenu:
        """Build the Select button's menu and carry out what its entries ask for."""
        menu = self.select_menu = SelectMenu(self, photos=self._host.items.values)
        menu.check_all_requested.connect(lambda: self._set_all_checked(checked=True))
        menu.uncheck_all_requested.connect(lambda: self._set_all_checked(checked=False))
        menu.invert_requested.connect(self._invert_checked)
        menu.matching_requested.connect(
            lambda matches, verb, phrase: self._select_matching(matches, verb=verb, phrase=phrase),
        )
        menu.scanned_matching_requested.connect(
            lambda matches, verb, phrase: self._select_scanned(matches, verb=verb, phrase=phrase),
        )
        menu.pattern_requested.connect(self._select_by_pattern)
        menu.tagged_requested.connect(self._deselect_tagged)
        menu.skip_list_requested.connect(self._deselect_from_file)
        return menu

    def _warn_if_no_photos(self) -> bool:
        """
        Say the list is empty, and report whether the caller should give up.

        Every bulk selection action starts with this. With nothing loaded there is nothing to
        select, and returning silently would look like a dead menu item.
        """
        if self._host.items:
            return False
        self.status.emit(_("Add photos before selecting."))
        return True

    def _select_by_pattern(self, verb: str) -> None:
        """Ask for a name pattern and apply *verb* to the photos it matches."""
        self.used.emit("select")
        if self._warn_if_no_photos():
            return
        pattern, accepted = QInputDialog.getText(
            self,
            _("Name Pattern"),
            _("Match filenames containing this text, or a glob such as *_edit.jpg:"),
            text=self._last_name_pattern,
        )
        pattern = pattern.strip()
        if not accepted or not pattern:
            return
        self._last_name_pattern = pattern
        self._select_matching(
            lambda item: matches_name_pattern(item, pattern),
            verb=verb,
            phrase=pattern,
        )

    def _select_matching(
        self,
        matches: Callable[[PhotoItem], bool],
        *,
        verb: str,
        phrase: str,
        undecided: Callable[[PhotoItem], bool] | None = None,
    ) -> None:
        """Apply one bulk selection action and report what it did; *phrase* names the criterion."""
        self.used.emit("select")
        if self._warn_if_no_photos():
            return
        result = apply_selection(self._host.items.values(), matches, verb, undecided=undecided)
        if result.changed:
            self.rebuild_tree()
        self._host.update_status()
        self.status.emit(self._selection_message(result, phrase))

    def _select_scanned(
        self,
        matches: Callable[[PhotoItem], bool],
        *,
        verb: str,
        phrase: str,
    ) -> None:
        """
        Apply a selection that reads what the files hold, once the scan has read every photo.

        A photo the scan has not reached matches no such criterion, so Check Only unchecked it as if
        it were known not to match. Until the scan ends, nothing changes and the status says how
        many photos are still unread.
        """
        if unread := self.scan.readable_unread():
            self.used.emit("select")
            # A scan the user stopped never ends by itself, so it starts again here.
            self.scan.start()
            self.scan.show_row()
            self.status.emit(
                ngettext(
                    "The scan has not read {n} photo yet; try {phrase} again when it is done.",
                    "The scan has not read {n} photos yet; try {phrase} again when it is done.",
                    unread,
                ).format(n=unread, phrase=phrase),
            )
            return
        # A photo the scan could not read is neither tagged nor untagged: Check Only unchecked it,
        # hiding a broken file from the batch meant to look at it.
        self._select_matching(
            matches,
            verb=verb,
            phrase=phrase,
            undecided=lambda item: item.known_fields is None,
        )

    def _selection_message(self, result: SelectionChange, phrase: str) -> str:
        """Word the status line for a bulk selection: nothing matched, nothing moved, or a tally."""
        if not result.matched:
            return _("No photos match {phrase}.").format(phrase=phrase)
        if not result.changed:
            return _("Nothing to change for {phrase}; {selected} still checked.").format(
                phrase=phrase,
                selected=self._selected_count(),
            )
        return ngettext(
            "Changed {n} photo ({phrase}); {selected} now checked.",
            "Changed {n} photos ({phrase}); {selected} now checked.",
            result.changed,
        ).format(n=result.changed, phrase=phrase, selected=self._selected_count())

    def _set_all_checked(self, *, checked: bool) -> None:
        """Check or uncheck every photo at once."""
        self.used.emit("select")
        if self._warn_if_no_photos():
            return
        for item in self._host.items.values():
            item.selected = checked
        self.rebuild_tree()
        self._host.update_status()

    def _invert_checked(self) -> None:
        """Flip every photo's checkbox: checked becomes unchecked and vice versa."""
        self.used.emit("select")
        if self._warn_if_no_photos():
            return
        for item in self._host.items.values():
            item.selected = not item.selected
        self.rebuild_tree()
        self._host.update_status()

    def _check_only_items(self, items: list[PhotoItem]) -> None:
        """Check exactly *items*: everything else in the list is unchecked."""
        keys = {str(item.path) for item in items}
        for key, item in self._host.items.items():
            item.selected = key in keys
        self._show_checks(self._host.items.values())

    @contextmanager
    def sync_guard(self) -> Generator[None]:
        """
        Hold ``syncing`` while the panel changes the tree itself, and drop it even on an error.

        Left set by an exception, the window would ignore every click on the tree from then on.
        """
        self.syncing = True
        try:
            yield
        finally:
            self.syncing = False

    def set_items_checked(self, items: list[PhotoItem], *, checked: bool) -> None:
        """Check or uncheck *items* in place, keeping tree, folders, and grid in step."""
        for item in items:
            item.selected = checked
        self._show_checks(items)

    def _show_checks(self, items: Iterable[PhotoItem]) -> None:
        """Paint the checkboxes of *items* in the tree, then the folders and the grid once."""
        with self.sync_guard():
            for item in items:
                self.tree.set_checked(item.path, checked=item.selected)
            self.tree.sync_folders()
            self._host.folder_grid.sync_checks()
        self._host.refilter_grid_now()  # it may show only the selected photos
        self._host.update_status()

    def rebuild_tree(self) -> None:
        """
        Redraw the list from the photos and the search, keeping the open row highlighted.

        The rebuild is no navigation: while it runs, ``syncing`` is set, and the window ignores the
        tree's change of current row. The window then mends what the rebuild touched.
        """
        with self.sync_guard():
            # Build with sorting off so items do not shuffle on every insert; re-enabling at the
            # end re-applies whatever column/direction the header is currently set to.
            self.tree.rebuild(
                self._visible_paths(),
                flat=self.flat_list(),
                searching=bool(self.search.text().strip()),
            )
            self._host.after_tree_rebuilt()

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self.syncing or column != 0:
            return
        with self.sync_guard():
            self.tree.apply_check(item)
            self._host.folder_grid.sync_checks()
        self._host.refilter_grid_now()  # it may show only the selected photos
        self._host.update_status()

    def _selected_count(self) -> int:
        """How many photos are currently checked (used in the uncheck feedback)."""
        return sum(1 for item in self._host.items.values() if item.selected)

    def _on_tree_context_menu(self, pos: QPoint) -> None:
        """Show the per-row context menu for the tree item under the cursor."""
        tree_item = self.tree.itemAt(pos)
        menu = self._build_tree_context_menu(tree_item)
        if menu is not None:
            try:
                menu.exec(self.tree.viewport().mapToGlobal(pos))
            finally:
                menu.deleteLater()

    def _build_tree_context_menu(self, tree_item: QTreeWidgetItem | None) -> QMenu | None:
        """Build the context menu for *tree_item* (a file leaf or a folder), or None."""
        if tree_item is None:
            return None
        path = tree_item.data(0, PATH_ROLE)
        if path is None:
            return None
        is_dir = bool(tree_item.data(0, IS_DIR_ROLE))
        # A right-click on one of several selected photos acts on the whole selection.
        selected = self._selected_photo_items()
        clicked_in_selection = any(str(item.path) == path for item in selected)
        if not is_dir and len(selected) > 1 and clicked_in_selection:
            return self._build_bulk_context_menu(selected)
        return self._single_context_menu(path, is_dir=is_dir)

    def _single_context_menu(self, path: str, *, is_dir: bool) -> QMenu:
        """Build the right-click menu for one photo or one folder, by its path."""
        return build_single_context_menu(
            self.tree,
            path=path,
            is_dir=is_dir,
            item=self._host.items.get(path),
            busy=self._host.runs.busy(),
            on_generate=lambda targets, use_cache, trigger: self._host.runs.run_generation(
                targets,
                use_cache=use_cache,
                trigger=trigger,
            ),
            on_reveal=self._reveal,
            on_remove=lambda p, d: self._remove_rows([(p, d)]),
        )

    def _selected_photo_items(self) -> list[PhotoItem]:
        """Return the photos behind the tree's currently selected file rows."""
        out: list[PhotoItem] = []
        for tree_item in self.tree.selectedItems():
            if bool(tree_item.data(0, IS_DIR_ROLE)):
                continue
            item = self._host.items.get(tree_item.data(0, PATH_ROLE))
            if item is not None:
                out.append(item)
        return out

    def _build_bulk_context_menu(self, items: list[PhotoItem]) -> QMenu:
        """Build the context menu shown when several photos are selected at once."""
        return build_bulk_context_menu(
            self,
            items=items,
            busy=self._host.runs.busy(),
            on_set_checked=lambda targets, checked: self.set_items_checked(
                targets,
                checked=checked,
            ),
            on_check_only=self._check_only_items,
            on_generate=lambda targets, use_cache: self._host.runs.run_generation(
                targets,
                use_cache=use_cache,
            ),
            on_remove=lambda keys: self._remove_rows((key, False) for key in keys),
        )

    def show_grid_context_menu(self, where: QPoint, key: str, selected: list[str]) -> None:
        """Offer a thumbnail the same right-click actions as its row in the tree."""
        if len(selected) > 1 and key in selected:
            items = [self._host.items[chosen] for chosen in selected if chosen in self._host.items]
            menu: QMenu | None = self._build_bulk_context_menu(items)
        elif (leaf := self.tree.leaf_for(Path(key))) is not None:
            menu = self._build_tree_context_menu(leaf)
        else:
            # The search hides its row in the tree, as a left click on it already allows for.
            menu = self._single_context_menu(key, is_dir=False) if key in self._host.items else None
        if menu is not None:
            try:
                menu.exec(where)
            finally:
                menu.deleteLater()

    def _reveal(self, path: Path) -> None:
        """Show *path* selected in the OS file browser, or open its folder where unsupported."""
        self.used.emit("reveal")
        argv = reveal_command(path, sys.platform)
        if argv is not None:
            try:
                subprocess.Popen(argv)  # noqa: S603  # nosec B603  # resolved argv, path from our list
            except OSError as exc:
                # The browser is there (reveal_command resolved it) but would not start. Fall
                # through to the folder rather than letting it out of a slot and taking the
                # window down over a context-menu action.
                logger.warning("reveal_failed", file=path.name, error=str(exc))
            else:
                return
        folder = path if path.is_dir() else path.parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def choose_files(self) -> None:
        """Pick photos in the file dialog and add them: the Add Photos click."""
        self.used.emit("add_photos")
        filters = file_dialog_name_filters(self.scan_extensions())
        files, _filter = QFileDialog.getOpenFileNames(self, _("Add Photos"), "", ";;".join(filters))
        if files:
            self.add_inputs([Path(f) for f in files], picked=True)

    def choose_folder(self) -> None:
        """Pick a folder and add the photos in it."""
        self.used.emit("add_folder")
        folder = QFileDialog.getExistingDirectory(self, _("Add a folder of photos"))
        if folder:
            self.add_inputs([Path(folder)])

    def add_inputs(
        self,
        paths: list[Path],
        extensions: str | None = None,
        *,
        picked: bool = False,
    ) -> list[Path]:
        """
        Add the photos under *paths* to the list, returning the ones that were not there yet.

        *extensions* overrides the File types field: a watch filters by the types it started with,
        so editing the field while it runs cannot drop what it finds. *picked* files came from the
        file dialog, whose choice of type is the user's own, so the field does not filter them.
        """
        found = expand_inputs(
            paths,
            self.scan_extensions() if extensions is None else extensions,
            recursive=self.recursive.isChecked(),
            filter_files=not picked,
        )
        fresh = new_paths([Path(p) for p in self._host.items], found)
        if not fresh:
            self._host.update_status()
            if paths and not found:
                # Silence here looked like a broken button: say why nothing was added.
                self.status.emit(
                    _("Nothing to add: no file there has a type from the File types field."),
                )
            return []
        for path in fresh:
            self._host.items[str(path)] = PhotoItem(path=path)
        self._host.usage.photos_added += len(fresh)
        self.rebuild_tree()
        self._host.update_status()
        self.scan.start()
        if not self.live_photos:
            self._check_live_photos(live_photo_candidates(fresh, [p for p in paths if p.is_file()]))
        return fresh

    def _check_live_photos(self, videos: list[Path]) -> None:
        """Look for Live Photo clips among *videos* off the UI thread; one check at a time."""
        self._live_queue += videos
        if self._live_check.running or not self._live_queue:
            return
        batch, self._live_queue = self._live_queue, []
        self._live_batch = batch
        worker = LivePhotoWorker(batch)
        worker.found.connect(self._on_live_photos_found)
        worker.finished.connect(self._on_live_check_finished)
        self._live_check.start(worker, quit_when_done=True)

    def _on_live_photos_found(self, clips: list[Path]) -> None:
        """Take the clips back out of the list, as a CLI folder scan leaves them out."""
        # A clip removed during the check left the batch: if the user added it back by hand, it
        # was asked for, so the late answer must not remove it.
        checked = {str(path) for path in self._live_batch}
        keys = [
            str(clip) for clip in clips if str(clip) in checked and str(clip) in self._host.items
        ]
        if not keys:
            return
        if self._host.runs.busy():
            # No run holds them (a Generate that names one waits for the check), but a removal
            # under a run would skew its tally: they go when it ends.
            self._live_held += keys
            return
        self._remove_live_clips(keys)

    def take_held_clips(self) -> None:
        """Remove the Live Photo clips the check named while a run held the window."""
        keys = [key for key in self._live_held if key in self._host.items]
        self._live_held = []
        if keys and not self._host.runs.busy():
            self._remove_live_clips(keys)

    def _remove_live_clips(self, keys: list[str]) -> None:
        """Remove *keys*, and say so for the ones that went (an unsaved edit can keep one)."""
        self.remove_items(keys)
        if not (gone := sum(key not in self._host.items for key in keys)):
            return
        self.status.emit(
            ngettext(
                "Left out {n} Live Photo clip: its photo already shows the moment.",
                "Left out {n} Live Photo clips: their photos already show the moment.",
                gone,
            ).format(n=gone),
        )

    def _on_live_check_finished(self) -> None:
        """Free the check, then run the next one if more videos arrived meanwhile."""
        self._live_batch = []
        self._live_check.release(
            timeout_ms=_LIVE_CHECK_STOP_TIMEOUT_MS,
            detached_event="gui_live_photo_check_stop_timed_out",
        )
        if self._host.closing:
            return
        self._check_live_photos([])
        if not self._live_check.running:
            self.live_check_idle.emit()

    def stop_live_check(self) -> None:
        """Let go of the check at close or a cleared list: it only reads, so drop a late result."""
        self._live_queue = []
        self._live_batch = []
        self._live_held = []
        self._live_check.release(
            timeout_ms=_LIVE_CHECK_STOP_TIMEOUT_MS,
            detached_event="gui_live_photo_check_stop_timed_out",
        )
        if not self._host.closing:
            # A Generate that waited on a cleared list finds no photo left in it: let it go.
            self.live_check_idle.emit()

    def in_live_photo_check(self) -> frozenset[str]:
        """Return the keys of the clips the Live Photo check may still take out of the list."""
        return frozenset(str(path) for path in (*self._live_batch, *self._live_queue))

    def item_paths(self) -> list[Path]:
        """Return the path of every photo currently in the list."""
        return [item.path for item in self._host.items.values()]

    def _remove_selected(self) -> None:
        """
        Remove what is selected in the list used last: thumbnails, or rows of the tree.

        An open grid leaves its folder's row selected in the tree, so once the grid was used the
        rows never count, not even when no thumbnail is selected: a second Delete would otherwise
        take the rest of the folder. The list used last, not the one with the focus: a click in the
        search field, or Tab to the Remove button, takes the focus off both.
        """
        grid = self._host.folder_grid
        if self._last_list is grid.view and grid.view.isVisible():
            self._remove_rows((key, False) for key in grid.selected_keys())
            return
        self._remove_rows(
            (path, bool(tree_item.data(0, IS_DIR_ROLE)))
            for tree_item in self.tree.selectedItems()
            if (path := tree_item.data(0, PATH_ROLE)) is not None
        )

    def _remove_rows(self, rows: Iterable[tuple[str, bool]]) -> None:
        """
        Remove each ``(path, is_dir)`` row: a photo, or a folder with every photo under it.

        When the open photo goes, the nearest one that stays opens in its place. Without a current
        row, the next arrow key would start again from the top of the list.
        """
        self.used.emit("remove")
        keys = keys_for_rows(rows, self._host.items)
        current = self._host.current
        # A path, not a row: the removal draws every row again.
        nearest = self.tree.nearest_photo(current.path, gone=set(keys)) if current else None
        self.remove_items(keys)
        # The user may have kept the photos when asked about unsaved work.
        if nearest is None or self._host.current is not None:
            return
        if (leaf := self.tree.leaf_for(nearest)) is not None:
            self.tree.setCurrentItem(leaf)

    def _remove_by_check(self, *, checked: bool) -> None:
        """Remove every photo whose checkbox matches *checked*, hidden by the search or not."""
        self.used.emit("remove")
        keys = keys_by_check(self._host.items.values(), checked=checked)
        if not keys:
            self.status.emit(
                _("No checked photos to remove.")
                if checked
                else _("No unchecked photos to remove."),
            )
            return
        self.remove_items(keys)

    def remove_items(self, keys: list[str]) -> None:
        """Drop the photos behind *keys* from the list, and from the tree and grid with it."""
        # As for Clear: a save writes from its own job list, so the removed photos would still
        # be written, and its progress and tally would count photos the list no longer has.
        busy_message = _("Cancel the run in flight before removing photos.")
        if self._busy_refused(busy_message):
            return
        if not keys:
            return
        items = self._host.items
        if not self._confirm_discard(lambda: [items[key] for key in keys if key in items]):
            return
        # The question is modal: a watch batch or the pass timer may have started a run meanwhile.
        if self._busy_refused(busy_message):
            return
        self._drop_rows(keys)
        self.tree.forget_removed_folders()

    def drop_replaced(self, paths: list[Path]) -> list[Path]:
        """
        Drop the rows of *paths*, whose files are now other photos; return the ones that stay.

        For the watch, which then adds the new photos. Nobody may be there to answer a question, so
        a row with work that is not saved stays as it is. Call it only while no run is in flight.
        """
        self._host.commit_current()
        items = [item for path in paths if (item := self._host.items.get(str(path))) is not None]
        if keys := [str(item.path) for item in items if not item.needs_close_prompt]:
            self._drop_rows(keys)
        return [item.path for item in items if item.needs_close_prompt]

    def _drop_rows(self, keys: list[str]) -> None:
        """Take the photos behind *keys* out of the list, the scan, and the view."""
        # Before anything slower: a scan in flight is reading the list as it stood when it
        # started, and the point of removing a folder is to stop paying for it.
        self.scan.drop(keys)
        self._forget_items(keys)
        self.rebuild_tree()
        self._host.update_status()
        if not self._host.items:
            self._say_list_is_empty()
        # After the summary above, so the line of an uncheck it settles is the one that stays up.
        self.scan.settle_after_removal()

    def _say_list_is_empty(self) -> None:
        """
        Put the line the window opens with back in the status bar.

        Not a part of update_status, which also runs for a search in an empty list: it would wipe
        the message that is up, such as the result of Test Connection.
        """
        self.status.emit(_("Drag photos or folders here to begin."))

    def _busy_refused(self, message: str) -> bool:
        """Say *message* and return True while a run is in flight."""
        if not self._host.runs.busy():
            return False
        self.status.emit(message)
        return True

    def _confirm_discard(self, items: Callable[[], Iterable[PhotoItem]]) -> bool:
        """
        Ask before dropping photos that hold unsaved proposals or edits; True to go ahead.

        Closing the window asked, but Remove and Clear List dropped that work without a word, a
        search-hidden photo inside a removed folder included. A short watch batch can start and end
        while the question is open, and give a replaced file a new item, so *items* is asked and
        counted again after each answer: a yes covers only as many as the question named.
        """
        self._host.commit_current()
        confirmed = 0
        while (unsaved := unsaved_count(items())) > confirmed:
            reply = QMessageBox.question(
                self,
                _("Unsaved changes"),
                ngettext(
                    "{n} photo has a proposal or edits that have not been saved. Remove it anyway?",
                    "{n} photos have proposals or edits that have not been saved. Remove them "
                    "anyway?",
                    unsaved,
                ).format(n=unsaved),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False
            confirmed = unsaved
        return True

    def _forget_items(self, keys: list[str]) -> None:
        """Drop each key from the list, from every cache holding its pixels, and from the view."""
        gone = set(keys)
        self._live_queue = [path for path in self._live_queue if str(path) not in gone]
        self._live_batch = [path for path in self._live_batch if str(path) not in gone]
        self._live_held = [key for key in self._live_held if key not in gone]
        for key in keys:
            self._host.items.pop(key, None)
            self.scan.forget(key)
            self._host.detail.preview.forget(key)
            self._host.folder_grid.forget(key)
            if self._host.current is not None and str(self._host.current.path) == key:
                self._host.show_empty()

    def clear(self) -> None:
        """Empty the list, unless a run is still working through it."""
        self.used.emit("clear_list")
        # A save writes from its own job list, so clearing under it would keep writing photos
        # the window no longer knows about and then report every one of them as unsaved.
        busy_message = _("Cancel the run in flight before clearing the list.")
        if self._busy_refused(busy_message):
            return
        if not self._confirm_discard(self._host.items.values):
            return
        # The question is modal: a run may have started while it was open.
        if self._busy_refused(busy_message):
            return
        self._host.folder_grid.clear()
        self.scan.reset()
        # Before the check stops, which lets a Generate that waited for it run on what is listed.
        self._host.items.clear()
        self.tree.forget_removed_folders()
        # A late result would remove a clip the user adds by hand after the clear.
        self.stop_live_check()
        self._host.detail.preview.forget_all()
        # Closed before the rebuild, which would otherwise look for the open photo's row.
        self._host.show_empty()
        self.rebuild_tree()
        self._host.show_empty()
        self._say_list_is_empty()
        self._host.run_bar.retry_button.setEnabled(False)

    def _deselect(self, paths: set[Path]) -> int:
        """Uncheck the matched photos and refresh the tree; return how many changed."""
        changed = deselect_paths(self._host.items, paths)
        if changed:
            self.rebuild_tree()
        return changed

    def _deselect_tagged(self, criterion: TaggedCriterion) -> None:
        """
        Uncheck photos that already carry the fields *criterion* asks for.

        The fields come from the same background scan that fills the Tagged column, so the action
        agrees with what the list shows. When the scan has not covered every photo yet the criterion
        is parked and applied the moment it does: reading a few thousand photos off a network share
        takes minutes, and doing it in the click handler froze the whole window.
        """
        self.used.emit("uncheck_tagged")
        if not self._host.items:
            self.status.emit(_("Add photos before unchecking."))
            return
        if all(item.known_fields is not None for item in self._host.items.values()):
            self._apply_tagged_criterion(criterion)
            return
        self.scan.wait_for(criterion)

    def _apply_tagged_criterion(self, criterion: TaggedCriterion) -> None:
        """Uncheck every scanned photo matching *criterion* and report what that changed."""
        presence = {
            item.path: item.known_fields
            for item in self._host.items.values()
            if item.known_fields is not None
        }
        changed = self._deselect(criterion.matches(presence))
        phrase = _(criterion.phrase)
        if changed:
            self.status.emit(
                ngettext(
                    "Unchecked {n} photo with {phrase}; {selected} still checked.",
                    "Unchecked {n} photos with {phrase}; {selected} still checked.",
                    changed,
                ).format(n=changed, phrase=phrase, selected=self._selected_count()),
            )
        else:
            self.status.emit(_("No checked photos have {phrase}.").format(phrase=phrase))

    def _deselect_from_file(self) -> None:
        """Pick a skip-list file and uncheck the photos it names."""
        self.used.emit("skip_file")
        if not self._host.items:
            self.status.emit(_("Add photos before unchecking."))
            return
        chosen, _filter = QFileDialog.getOpenFileName(self, _("Choose a skip-list file"))
        if chosen:
            self._apply_skip_file(Path(chosen))

    def _apply_skip_file(self, skip_file: Path) -> None:
        """Uncheck every photo whose name or path is listed in *skip_file*."""
        try:
            entries = load_skip_list(skip_file)
        except DiscoveryError as exc:
            show_warning(self, _("Could not read the skip list"), str(exc))
            return
        if not entries:
            # The file read fine but had nothing usable (empty, blank lines, or only comments).
            # Say so, rather than the ambiguous "Unchecked 0" a real no-match would also show.
            self.status.emit(
                _("That skip list had no usable entries (empty or only comments)."),
            )
            return
        matched = skip_list_matches([item.path for item in self._host.items.values()], entries)
        changed = self._deselect(matched)
        if changed:
            self.status.emit(
                ngettext(
                    "Unchecked {n} photo from the skip list; {selected} still checked.",
                    "Unchecked {n} photos from the skip list; {selected} still checked.",
                    changed,
                ).format(n=changed, selected=self._selected_count()),
            )
        else:
            self.status.emit(_("No photos in the list matched the skip list."))

    def export_csv(self) -> None:
        """Write a CSV report of every photo in the list to a chosen path."""
        self.used.emit("export_csv")
        if not self._host.items:
            self.status.emit(_("Add photos before exporting a CSV."))
            return
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            _("Export CSV report"),
            "photo-tagger-report.csv",
            _("CSV files (*.csv)"),
        )
        if not chosen:
            return
        target = Path(chosen)
        if target.suffix.lower() != ".csv":
            # Added, not swapped in: "photos.2024-05" is a whole name, not one with a suffix.
            target = target.with_name(f"{target.name}.csv")
            # The save dialog asked about the name as typed, not about this one.
            if target.is_file() and not self._confirm_replace(target):
                return
        # Fold any unsaved edits in the open photo into its row before exporting.
        self._host.commit_current()
        options = self._host.save_options()
        rows = [photo_item_to_report_row(item, options) for item in self._host.items.values()]
        try:
            write_report(target, rows)
        except OSError as exc:
            show_warning(self, _("Could not write the CSV"), str(exc))
            return
        self.status.emit(
            ngettext(
                "Exported {n} photo to {name}.",
                "Exported {n} photos to {name}.",
                len(rows),
            ).format(n=len(rows), name=target.name),
        )

    def _confirm_replace(self, file: Path) -> bool:
        """Ask before an export replaces *file*."""
        reply = QMessageBox.question(
            self,
            _("Replace the file?"),
            _("{name} is already there. Replace it?").format(name=file.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _on_sidecars_found(self, found: dict[str, bool]) -> None:
        """Mark the photos that have an XMP sidecar in the Type column and the grid."""
        # Only the ones with a sidecar: a save may have made one after the scan looked.
        for key in (key for key, present in found.items() if present):
            item = self._host.items.get(key)
            if item is not None:
                item.has_sidecar = True
                self._host.refresh_status_cell(item)
        if self._host.folder_grid.sort == SORT_TYPE:
            self._host.refilter_grid_now()

    def _on_fields_read(self, presence: dict[str, set[str]]) -> None:
        """Record the scanned field sets and repaint the Tagged column."""
        for key, fields in presence.items():
            item = self._host.items.get(key)
            if item is not None:
                # Merge rather than replace: a save may have added fields while the scan ran.
                item.known_fields = set(fields) | (item.known_fields or set())
                self._host.refresh_status_cell(item)
        # The Untagged and No copyright filters depend on this scan, so a grid showing one must
        # re-evaluate once the results land, and so must one sorted by Tagged; the rest read state
        # the scan does not change.
        grid = self._host.folder_grid
        if grid.filter in SCAN_FILTERS or grid.sort == SORT_TAGGED:
            self._host.refilter_grid_now()

    def mirror_grid_check(self, key: str) -> None:
        """
        Mirror a thumbnail checkbox the user changed onto the photo's tree row.

        A grid of the selected photos keeps the thumbnail: gone at once, it would leave another one
        under the cursor.
        """
        item = self._host.items.get(key)
        if item is None:
            return
        with self.sync_guard():
            self.tree.set_checked(Path(key), checked=item.selected)
            self.tree.sync_folders()
        self._host.update_status()

    def reread_undone(self, images: list[str]) -> list[str]:
        """
        Put the photos an undo reverted back to their state before the save, and read them again.

        Return the photos of the list that are read again. What is on the file changed under the
        window, so everything read from it is stale: the proposal is still worth keeping, the file's
        own metadata is not. The other photo of a pair is read again too, since the sidecar may have
        been its own as well, but nothing it was saved with is undone.
        """
        read_again: list[str] = []
        for key in images:
            item = self._host.items.get(key)
            if item is None:
                continue
            item.status = READY if item.has_proposal else PENDING
            if item.working_seeded and not item.has_proposal:
                # A hand edit this undo took off the file may be only in the window now: held as
                # an edit, and the next read keeps only the fields the file does not hold.
                hold_edits_after_undo(item)
            item.save_failed = False
            if not item.metadata_unreadable:
                # That mark and its reason stay: undo reads nothing, so only a read can say that
                # the file is fine now. Until then, no save writes over what it may hold.
                item.error = ""
            read_again.append(key)
        read_again.extend(photos_beside(self._host.items, images))
        for key in read_again:
            item = self._host.items[key]
            item.known_fields = None
            item.has_sidecar = False
            self.scan.reread(key)  # the file changed, so read it again
            mark_for_reread(item)
            self._host.refresh_status_cell(item)
        if read_again:
            self.scan.start()
        return read_again
