# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The right-hand pane: the photo or folder open, the detail pane and the grid, and the way back.

The :class:`ReviewController` owns what is open (``current``), the reads opening a photo needs, the
folder grid, the detail pane, and the Back, Forward, and Enclosing Folder steps through the history.
It reads the window through :class:`ReviewHost`, and reports through ``status`` and ``used``.
"""

import sys
from pathlib import Path
from typing import Protocol
lazy from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QToolButton,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from photo_tagger.gui.common import IS_DIR_ROLE, PATH_ROLE
from photo_tagger.gui.detail_pane import DetailPane
from photo_tagger.gui.folder_grid import FolderGrid
from photo_tagger.gui.style import app_icon
from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.widgets import blurb, safe_tooltip
from photo_tagger.gui.workers import OpenReadWorker
from photo_tagger.gui_state.copyright import field_tags_to_read
from photo_tagger.gui_state.items import PhotoItem, forget_field_sources, recheck_foreign_terms
from photo_tagger.gui_state.navigation import (
    Location,
    NavigationHistory,
    location_crumb,
    navigation_shortcuts,
    paths_under,
    photo_root,
)
from photo_tagger.gui_state.opening import OpenReads, apply_open_reads, open_needs
from photo_tagger.gui_state.selection import FILTER_ALL
from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _, gettext_noop
lazy from photo_tagger.fields import ExtraFields
lazy from photo_tagger.gui.library_panel import LibraryPanel
lazy from photo_tagger.gui.run_coordinator import RunCoordinator
lazy from photo_tagger.gui.save_options import SaveOptionsMenu
lazy from photo_tagger.gui.services import GuiServices
lazy from photo_tagger.gui_state.saving import SaveOptions
lazy from photo_tagger.settings import Defaults


_PAGE_EMPTY = 0  # right-pane stack index for the idle "add or pick a photo" placeholder
_PAGE_DETAIL = 1  # right-pane stack index for one photo's detail
_PAGE_GRID = 2  # right-pane stack index for a folder's thumbnail grid

# Right-pane placeholder copy. It adapts to the list: a getting-started nudge while empty, and a
# "pick a photo" nudge once photos are loaded but none is open. This is what fills the right pane
# when there is nothing to inspect, instead of an empty (and confusing) detail form.
_EMPTY_START = gettext_noop(
    "Add photos to get started.\n\n"
    "Drag photos or folders onto the window, or use the Add Photos button.",
)
_EMPTY_PICK = gettext_noop(
    "Select a photo to review it.\n\n"
    "Generate proposes a title, description, and keywords you can edit before saving.",
)

# A run changes the status of many photos in a row: the grid's filter is applied once after them.
_GRID_REFILTER_DELAY_MS = 200
# How long a closing window waits for the read of the photo just opened before it lets it go.
_OPEN_READ_STOP_TIMEOUT_MS = 250


class ReviewHost(Protocol):
    """What the right-hand pane reads off the window."""

    @property
    def items(self) -> dict[str, PhotoItem]:
        """The photos, by path."""
        ...

    @property
    def runs(self) -> RunCoordinator:
        """The runs, which the detail pane's buttons start."""
        ...

    @property
    def library(self) -> LibraryPanel:
        """The photo list, whose rows follow what is open."""
        ...

    @property
    def save_options_menu(self) -> SaveOptionsMenu:
        """The Save Options menu the detail pane's Save button carries."""
        ...

    @property
    def autosave_action(self) -> QAction:
        """Save After Generating, in the Generate button's menu."""
        ...

    @property
    def closing(self) -> bool:
        """Whether the window is closing."""
        ...

    @property
    def services(self) -> GuiServices:
        """ExifTool, which the reads of an opened photo reach."""
        ...

    @property
    def defaults(self) -> Defaults:
        """The settings the window started with: the preview's sheet takes their video_frames."""
        ...

    def save_options(self) -> SaveOptions:
        """Return how a save writes, from the Save Options menu."""
        ...

    def copyright_fields(self) -> ExtraFields | None:
        """Return the copyright fields in force, or None while a template is half typed."""
        ...

    def update_status(self) -> None:
        """Write the photo count summary to the status line."""
        ...


class ReviewController(QWidget):
    """
    The right side of the window: what is open, and the trail of where it has been.

    The Back and Forward actions are built first: the nav row above the pane attaches them, and the
    Go menu adds them again so they get their keyboard shortcuts and a discoverable home.
    """

    status = Signal(str)
    used = Signal(str)

    def __init__(self, window: QWidget, host: ReviewHost) -> None:
        """Seed what is open and the history, then build the pages."""
        super().__init__(window)
        self._host = host
        self.current: PhotoItem | None = None
        self._history = NavigationHistory()
        back_key, forward_key, up_key = navigation_shortcuts(sys.platform)
        self.back_action = self._nav_action(_("Back"), back_key, self._go_back)
        self.forward_action = self._nav_action(_("Forward"), forward_key, self._go_forward)
        # The file manager's move up a level, and the fallback when nothing was visited yet: a
        # photo opened straight from the tree has no grid to go Back to.
        self.up_action = self._nav_action(_("Enclosing Folder"), up_key, self._go_up)
        # The reads opening a photo needs, one photo at a time, off the UI thread.
        self._open_reads_job = WorkerRunner[OpenReadWorker](self)
        self._open_job: tuple[str, int] | None = None
        # Every tag the copyright templates of this session read: the sources hold them all.
        self._field_tags_read: tuple[str, ...] | None = None
        self._build()

    def read_template_tags(self, fields: ExtraFields | None) -> None:
        """
        Read the tags a new copyright template names, once, and redraw the planned copyright.

        A new template can read tags the last one did not ({city}, say): what each photo's sources
        hold was read for the old one, so it is read again, the open photo at once. A template half
        typed (*fields* is None) reads nothing new, and a template that only drops tags needs no
        read: what was read still covers it.
        """
        tags = set(field_tags_to_read(fields)) if fields is not None else set()
        known = set(self._field_tags_read or ())
        if fields is not None and not tags <= known:
            self._field_tags_read = tuple(sorted(tags | known))
            for item in self._host.items.values():
                forget_field_sources(item)
            current = self.current
            # Not "loaded": a save marks the open photo for a reread, and it is still on screen.
            # Off the UI thread: an ExifTool call here froze the dialog on every new {tag}, for
            # seconds on a network share. The preview is drawn again once the read lands.
            if (
                current is not None
                and not current.metadata_unreadable
                and not self._open_reads_job.running
            ):
                self.start_open_reads(current)
        self.detail.refresh_save_plan()

    def _nav_action(self, label: str, shortcut: str, handler: Callable[[], None]) -> QAction:
        """Build one navigation action, shown in the Go menu and driven by its shortcut."""
        action = QAction(label, self)
        action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(handler)
        return action

    def _build(self) -> None:
        """Lay out the nav row over a stack: the idle page, a photo's detail, a folder grid."""
        self._right = QStackedWidget()
        self._right.addWidget(self._build_empty_state())  # _PAGE_EMPTY
        self._right.addWidget(self._build_detail_pane())  # _PAGE_DETAIL
        self._right.addWidget(self._build_folder_grid())  # _PAGE_GRID
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addLayout(self._build_nav_row())
        box.addWidget(self._right, stretch=1)

    def _build_nav_row(self) -> QHBoxLayout:
        """
        Build the row above the pane: Back, Forward, and the name of what is open.

        The arrows are the answer to "how do I get back to the grid I came from": every page of the
        stack shares them, so they are in the same spot whether a photo or a folder is open. The
        label to their right says where that is, since the tree row may be scrolled out of sight.
        """
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self._back_button = self._nav_button("←", self._go_back, _("Back"))
        self._forward_button = self._nav_button("→", self._go_forward, _("Forward"))
        row.addWidget(self._back_button)
        row.addWidget(self._forward_button)
        row.addSpacing(8)
        self._crumb = QLabel("")
        self._crumb.setTextFormat(Qt.TextFormat.PlainText)
        self._crumb.setObjectName("crumb")
        row.addWidget(self._crumb, stretch=1)
        return row

    def _nav_button(self, glyph: str, handler: Callable[[], None], name: str) -> QToolButton:
        """Build one arrow button; its tooltip and enabled state come from ``_refresh_nav``."""
        button = QToolButton()
        button.setObjectName("navbtn")
        button.setText(glyph)
        # A screen reader reads the glyph as "left arrow", which names no action.
        button.setAccessibleName(name)
        button.clicked.connect(handler)
        return button

    def _build_empty_state(self) -> QWidget:
        """Build the idle placeholder shown when no photo is open, so the pane is never empty."""
        page = QWidget()
        box = QVBoxLayout(page)
        box.addStretch(1)
        icon = QLabel()
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = app_icon().pixmap(96, 96)
        if not pixmap.isNull():
            icon.setPixmap(pixmap)
        box.addWidget(icon)
        self._empty_message = blurb(_(_EMPTY_START), object_name="empty")
        self._empty_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self._empty_message)
        box.addStretch(1)
        return page

    def _build_folder_grid(self) -> FolderGrid:
        """Build the folder grid page and wire it to the list, the menus, and the review pane."""
        grid = self.folder_grid = FolderGrid(self, self._host.items)
        grid.check_toggled.connect(self._host.library.mirror_grid_check)
        grid.photo_activated.connect(self._on_grid_photo_activated)
        grid.context_menu_requested.connect(self._host.library.show_grid_context_menu)
        self._host.library.bind_remove_keys(grid.view)
        grid.view_changed.connect(self._resort_grid)
        grid.used.connect(self.used)
        self._grid_refilter_timer = QTimer(self)
        self._grid_refilter_timer.setSingleShot(True)
        self._grid_refilter_timer.setInterval(_GRID_REFILTER_DELAY_MS)
        self._grid_refilter_timer.timeout.connect(self._refilter_grid)
        return grid

    def _build_detail_pane(self) -> DetailPane:
        """Build the pane that reviews one photo, sharing the window's save options and toggle."""
        pane = self.detail = DetailPane(
            self,
            save_options_menu=self._host.save_options_menu,
            autosave_action=self._host.autosave_action,
            save_options=self._host.save_options,
            video_frames=lambda: self._host.defaults.video.video_frames,
            # Looked up on each call, so a test that patches busy on the runs reaches here too.
            busy=lambda: self._host.runs.busy(),  # noqa: PLW0108 - a bound method would pin it.
        )
        pane.generate_requested.connect(
            lambda use_cache, trigger: self._host.runs.generate_current(
                use_cache=use_cache,
                trigger=trigger,
            ),
        )
        pane.save_requested.connect(self._host.runs.saves.save_current)
        pane.used.connect(self.used)
        return pane

    def on_current_changed(self, current: QTreeWidgetItem | None, _previous: object) -> None:
        """Open the row the user picked in the list: a photo's detail, or a folder's grid."""
        if self._host.library.syncing:
            # A programmatic rebuild (tree.clear() emits currentItemChanged(None)) is not the
            # user navigating; reacting would blank the pane they are working in.
            return
        path = current.data(0, PATH_ROLE) if current is not None else None
        if current is None or path is None:
            self.commit_current()
            self.folder_grid.stop_thumbs()
            self.show_empty()
            return
        self._open_location(Location(path=Path(path), is_dir=bool(current.data(0, IS_DIR_ROLE))))

    def _open_location(self, location: Location) -> None:
        """
        Show *location* in the right-hand pane and add it to the history trail.

        Both kinds of navigation land here: picking a row in the tree, and stepping through the
        trail with Back or Forward. A step has already moved the trail's cursor, so recording it
        again is a no-op and the two paths cannot fight over the history.
        """
        # Keep the open photo's in-progress edits (title, description, keywords, hint) when the
        # user browses away; they are restored when it is opened again. Without this, hinting
        # several photos before one Generate Selected would be impossible: every navigation
        # would drop the hint just typed.
        self.commit_current()
        self._history.visit(location)
        if location.is_dir:
            # A folder: show its thumbnail grid instead of a single photo's detail.
            self.current = None
            self.detail.close_photo()
            self._show_grid(location.path)
        else:
            self.folder_grid.stop_thumbs()
            self._right.setCurrentIndex(_PAGE_DETAIL)
            self.current = self._host.items[str(location.path)]
            self.show_item(self.current)
        self._refresh_nav()

    def _show_grid(self, folder: Path) -> None:
        """Show *folder*'s thumbnail grid in the right-hand pane."""
        self.folder_grid.show_folder(folder)
        self._right.setCurrentIndex(_PAGE_GRID)

    def _refilter_grid(self) -> None:
        """Apply the grid's filter again, quietly, after photos changed state (see refilter)."""
        if self._right.currentIndex() == _PAGE_GRID:
            self.folder_grid.refilter()

    def _resort_grid(self) -> None:
        """Rebuild the grid with the current filter and order; cached thumbnails are reused."""
        folder = self.folder_grid.folder
        if folder is not None and self._right.currentIndex() == _PAGE_GRID:
            self._show_grid(folder)

    def _on_grid_photo_activated(self, key: str) -> None:
        """Open the photo whose thumbnail was clicked, the way picking its tree row would."""
        leaf = self._host.library.tree.leaf_for(Path(key))
        if leaf is not None:
            self._host.library.tree.setCurrentItem(leaf)  # routes to the detail page
        elif key in self._host.items:
            # The search hides its row, but the grid shows every photo of the folder: open it
            # anyway, or the click did nothing. Through _show_location, which takes the tree's
            # highlight off the folder: left there, Remove took the whole folder away.
            self.show_location(Location(path=Path(key), is_dir=False))

    def show_item(self, item: PhotoItem) -> None:
        """
        Show *item* in the detail pane, reading what it carries first if that is not done yet.

        The reads run in the background: ExifTool takes a second or more per photo on a network
        share or under Windows, and the click handler froze the window for it. Until they land, the
        pane shows the photo with its fields off, so nothing typed can race the values they seed.
        """
        self.detail.preview.show_photo(item.path)
        if not open_needs(item).any:
            self.detail.show_photo(item)
            return
        self.detail.show_reading(item)
        if not self._open_reads_job.running:
            self.start_open_reads(item)
        # Else the read in flight hands over to the photo on show when it ends.

    def start_open_reads(self, item: PhotoItem) -> None:
        """Read what *item* still needs on a background thread, one photo at a time."""
        worker = OpenReadWorker(
            item.path,
            open_needs(item),
            field_tags=self._template_tags(),
            epoch=item.reads_epoch,
            services=self._host.services,
        )
        # What the job reads, so its end can tell whether the photo on show still needs a read.
        self._open_job = (str(item.path), item.reads_epoch)
        worker.done.connect(self._on_open_reads_done)
        worker.finished.connect(self._on_open_reads_finished)
        self._open_reads_job.start(worker, quit_when_done=True)

    def _on_open_reads_done(self, key: str, epoch: int, reads: OpenReads) -> None:
        """Fold what the read found into its photo, and show it if it is still the one open."""
        item = self._host.items.get(key)
        if item is None or item.reads_epoch != epoch:
            return  # removed since, or its file changed after the read began: read it again
        apply_open_reads(item, reads)
        if self.current is not item:
            return
        if self.detail.reading:
            self.detail.show_photo(item)
        else:
            # Only the template tags were read, for a new {tag}: the pane stayed live meanwhile,
            # and refilling it would drop what was typed there.
            self.detail.refresh_save_plan()

    def _template_tags(self) -> tuple[str, ...]:
        """
        Name the tags to read for the copyright templates: every one this session has used.

        Only the current template's tags left a photo opened meanwhile without one an earlier
        template read. Typed again, that tag counted as read already, so the photo's preview went
        without it.
        """
        current = field_tags_to_read(self._host.copyright_fields())
        return tuple(sorted({*current, *(self._field_tags_read or ())}))

    def _on_open_reads_finished(self) -> None:
        """Free the finished read, and start the one the photo now on show still needs."""
        if self._host.closing:
            return  # closeEvent lets the thread go itself
        job, self._open_job = self._open_job, None
        self.release_open_reads()
        current = self.current
        # Not the photo just read, unless its file changed since: one whose metadata cannot be
        # read stays unloaded, and is read again when it is next opened, not in a loop.
        if (
            current is not None
            and open_needs(current).any
            and job != (str(current.path), current.reads_epoch)
        ):
            self.start_open_reads(current)

    def release_open_reads(self) -> None:
        """Let go of the read job, waiting only briefly: an ExifTool call cannot be stopped."""
        self._open_reads_job.release(
            timeout_ms=_OPEN_READ_STOP_TIMEOUT_MS,
            detached_event="gui_open_read_stop_detached",
            level="DEBUG",
        )

    def after_tree_rebuilt(self) -> None:
        """Mend what a rebuild of the list touched: the grid, the history, and the open row."""
        self.folder_grid.sync_checks()
        # Photos that just left the list have to leave the history with them, or Back would try to
        # open a row that no longer exists. Folders go too when their last photo did.
        self._history.prune(self._location_exists)
        self._refresh_nav()
        self._follow_list_in_grid()
        # Emptying the tree dropped the selection (_on_current_changed ignores it while the panel
        # syncs, so the right-hand pane kept whatever was open). Restore the highlight so bulk
        # actions (dragging photos in, Check All, Uncheck Already Tagged) do not kick the user out
        # of the photo or folder they are reviewing.
        if self.current is not None:
            self._host.library.tree.select_row(str(self.current.path), is_dir=False)
        elif self.folder_grid.folder is not None and self._right.currentIndex() == _PAGE_GRID:
            self._host.library.tree.select_row(str(self.folder_grid.folder), is_dir=True)

    def refilter_grid_now(self) -> None:
        """Apply the grid's filter at once; a refilter already waiting is answered by this one."""
        self._grid_refilter_timer.stop()
        self._refilter_grid()

    def show_empty(self) -> None:
        """Show the idle placeholder page instead of an empty detail form, and clear selection."""
        self.current = None
        self.detail.close_photo()
        self._empty_message.setText(_(_EMPTY_PICK) if self._host.items else _(_EMPTY_START))
        self._right.setCurrentIndex(_PAGE_EMPTY)
        # Nothing is open, so Back should return to the last place rather than step past it.
        self._history.leave()
        self._refresh_nav()

    def commit_current(self) -> None:
        """Copy the visible editable fields back onto the photo on show."""
        self.detail.commit()
        item = self.current
        if item is not None and recheck_foreign_terms(item):
            # A hand fix of the flagged words clears the flag, and with it the photo's place in the
            # mixed-script filter and in the pass that would generate it again.
            self.detail.refresh_review_note()
            self.refresh_status_cell(item)

    def _go_back(self) -> None:
        """Return to the place shown before this one."""
        self.used.emit("go_back")
        self._walk_history(self._history.back)

    def _go_forward(self) -> None:
        """Undo a Back: return to the place it stepped away from."""
        self.used.emit("go_forward")
        self._walk_history(self._history.forward)

    def _walk_history(self, step: Callable[[], Location | None]) -> None:
        """
        Show the next place *step* offers, skipping any that has since left the list.

        Places leave the history as their photos leave the list (see ``_rebuild_tree``), so the skip
        is only a safety net.
        """
        while (location := step()) is not None:
            if self._location_exists(location):
                self.show_location(location)
                return
        self._refresh_nav()

    def _go_up(self) -> None:
        """Show the grid of the folder holding what is open, the way Finder goes up a level."""
        self.used.emit("go_up")
        location = self._history.current
        folder = self._enclosing_folder(location) if location is not None else None
        if folder is None:
            self.status.emit(_("Nothing above this in the list."))
            return
        self.show_location(Location(path=folder, is_dir=True))

    def show_location(self, location: Location) -> None:
        """
        Open *location*, highlighting its tree row when it has one.

        The highlight is set without re-entering ``_on_current_changed``, since the pane is opened
        right below. A folder often has no row to highlight: the flat list has none at all, and the
        nested one can collapse a single-child chain away, so the selection is cleared instead.
        """
        self._host.library.syncing = True
        try:
            # None clears the highlight, which Qt allows and its stubs leave out.
            self._host.library.tree.setCurrentItem(self._host.library.tree.row_for(location))  # type: ignore[arg-type, ty:invalid-argument-type]
        finally:
            self._host.library.syncing = False
        self._open_location(location)

    def _location_exists(self, location: Location) -> bool:
        """
        Whether *location* is still something the window can open.

        Asked of the photos, not of the tree rows: a folder is a real place whenever the list holds
        anything under it, whether or not this view happens to draw a row for it.
        """
        if location.is_dir:
            return bool(paths_under(self._host.library.item_paths(), location.path))
        return str(location.path) in self._host.items

    def _enclosing_folder(self, location: Location) -> Path | None:
        """
        Return the folder whose grid sits above *location*, or None at the top of the list.

        In the nested tree that is the nearest ancestor with a row of its own, since single-child
        folder chains are collapsed away. The flat list draws no folder rows, so there the path
        itself answers: a photo's own folder always holds it.
        """
        folder = location.path.parent
        if folder == location.path:  # already at the filesystem root
            return None
        if self._host.library.flat_list():
            # The photos on this one's drive: two drives share no folder at all, which left Up
            # nowhere to go from any photo.
            anchor = location.path.anchor
            paths = self._host.library.item_paths()
            root = photo_root(path for path in paths if path.anchor == anchor)
            return folder if root is not None and folder.is_relative_to(root) else None
        while True:
            if self._host.library.tree.has_folder_row(folder):
                return folder
            if folder.parent == folder:
                return None
            folder = folder.parent

    def _refresh_nav(self) -> None:
        """Enable Back and Forward, name where each one leads, and say what is open now."""
        behind = self._history.peek_back()
        ahead = self._history.peek_forward()
        self._apply_nav_state(
            self._back_button,
            self.back_action,
            target=behind,
            hint=(
                tooltip("Back to {place}.", place=location_crumb(behind))
                if behind is not None
                else tooltip("Nothing to go back to yet.")
            ),
        )
        self._apply_nav_state(
            self._forward_button,
            self.forward_action,
            target=ahead,
            hint=(
                tooltip("Forward to {place}.", place=location_crumb(ahead))
                if ahead is not None
                else tooltip("Nothing to go forward to. Go back first.")
            ),
        )
        here = self._history.current
        self._crumb.setText(location_crumb(here) if here is not None else "")

    @staticmethod
    def _apply_nav_state(
        button: QToolButton,
        action: QAction,
        *,
        target: Location | None,
        hint: str,
    ) -> None:
        """Point one arrow (button and menu entry alike) at *target*, or gray it out."""
        for control in (button, action):
            control.setEnabled(target is not None)
            # A folder named like a tag ("<2024>") would otherwise render as rich text.
            control.setToolTip(safe_tooltip(hint))

    def refresh_status_cell(self, item: PhotoItem) -> None:
        """Repaint *item*'s state wherever it shows: its tree row, and its grid thumbnail."""
        self._host.library.tree.refresh(item)
        # Keep the folder grid's badge overlay in step with the tree.
        self.folder_grid.refresh(item)
        if self.folder_grid.filter != FILTER_ALL:
            # A photo that became Saved or Failed must leave or join a grid filtered by status.
            self._grid_refilter_timer.start()

    def _follow_list_in_grid(self) -> None:
        """
        Show in a visible grid what joined or left its folder, or close it once the folder is empty.

        Left alone, the grid missed the photos a folder watch added, and kept the removed ones: dead
        thumbnails whose clicks and checkboxes map to nothing.
        """
        folder = self.folder_grid.folder
        if folder is None or self._right.currentIndex() != _PAGE_GRID:
            return
        if paths_under(self._host.library.item_paths(), folder):
            self.folder_grid.refilter()
        else:
            self.folder_grid.close_folder()
            self.show_empty()

    def stop(self) -> None:
        """Stop everything the pane runs, as the window closes: timer, thumbnails, preview, read."""
        self._grid_refilter_timer.stop()
        self.folder_grid.stop_thumbs(blocking=True)
        self.detail.preview.stop()
        self.release_open_reads()
