# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The photo list: checkable rows, nested under folder rows or flat, found through an index."""

from pathlib import Path
lazy from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QIcon
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem, QWidget

from photo_tagger.gui.common import (
    COL_NAME,
    COL_STATUS,
    COL_TAGGED,
    COL_TYPE,
    DIR_MARK,
    IS_DIR_ROLE,
    PATH_ROLE,
    SAVE_MARK_ROLE,
    STATUS_RANK_ROLE,
)
from photo_tagger.gui.style import save_mark_icon
from photo_tagger.gui.widgets import SortableTreeItem, check_state, safe_tooltip
from photo_tagger.gui_state.columns import (
    status_label,
    status_sort_rank,
    tagged_legend,
    tagged_summary,
    tagged_tooltip,
)
from photo_tagger.gui_state.destination import SaveMark, mark_tooltip
from photo_tagger.gui_state.files import file_type_label
from photo_tagger.gui_state.items import FAILED, SAVED, PhotoItem
from photo_tagger.gui_state.navigation import FolderNode, Location, build_tree, flat_labels
from photo_tagger.gui_state.review import foreign_terms_note
from photo_tagger.gui_state.text import tooltip, wrap_tooltip
from photo_tagger.i18n import _


# Status colors: failures pop red, saved photos settle green; other states use the palette.
_STATUS_COLOR: frozendict[str, QColor] = frozendict(
    {FAILED: QColor("#f85149"), SAVED: QColor("#3fb950")},
)


class PhotoTree(QTreeWidget):
    """
    List the photos as checkable rows, grouped under folder rows or flat, one sortable table.

    Every row is found through an index, never by walking the tree. The only widget-side walker,
    QTreeWidgetItemIterator, is never destroyed by PySide, so each walk leaves an iterator
    registered with QTreeModel pointing at whatever row it stopped on. The next teardown frees that
    row and the removal after it dereferences the dangling pointer. An index also turns the per-
    photo status refresh from a full walk into a dict hit.

    The tree shares the window's photo dict: it reads each photo from it, and a checkbox writes the
    photo's ``selected`` flag. The window guards against its own programmatic changes, which fire
    the same signals a click does.
    """

    def __init__(self, parent: QWidget, items: dict[str, PhotoItem]) -> None:
        """Build the columns over *items*, the window's own photo dict."""
        super().__init__(parent)
        self._items = items
        # rebuild() owns both dicts and drops them before it empties the tree, so no row is
        # reachable from Python while Qt is tearing it down.
        self._folder_rows: dict[str, QTreeWidgetItem] = {}
        self._leaf_rows: dict[str, QTreeWidgetItem] = {}
        # The folders the user collapsed, by path: a rebuild makes every row anew, and a search
        # leaves some out.
        self._collapsed: set[str] = set()
        self._searching = False
        self.itemCollapsed.connect(self._note_collapsed)
        self.itemExpanded.connect(self._note_expanded)
        # Grades a save of each photo for the icon in its Type cell (see show_save_marks).
        self._mark_for: Callable[[Path], SaveMark] | None = None
        # The icon and the hover of each mark, built once for every row that shows it. Kept here
        # and not in a module global, so they go with the tree and never outlive the QApplication.
        self._mark_cells: dict[SaveMark, tuple[QIcon, str]] = {}
        self.setAccessibleName(_("Photos"))
        self.setHeaderLabels([_("Photos"), _("Type"), _("Status"), _("Tagged")])
        # Extended: shift+click selects a range, Cmd/Ctrl+click adds single rows, and
        # shift+arrows grow the selection from the keyboard.
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        header = self.header()
        header.setStretchLastSection(False)
        for column, width in (
            (COL_NAME, 250),
            # Room for the save mark's icon beside "jpg+xmp".
            (COL_TYPE, 84),
            (COL_STATUS, 80),
            (COL_TAGGED, 56),
        ):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            self.setColumnWidth(column, width)
        # Click a header to sort by any column; folders stay grouped above files.
        self.setSortingEnabled(True)
        self.sortByColumn(COL_NAME, Qt.SortOrder.AscendingOrder)
        header.setToolTip(
            tooltip(
                "Click a column header to sort. Type: file extension, +xmp when a sidecar "
                "exists, and an icon when a save writes into the file (red: with no backup)."
                "\nTagged: metadata already on the file ({legend}).",
                legend=tagged_legend(),
            ),
        )
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def show_save_marks(self, mark_for: Callable[[Path], SaveMark]) -> None:
        """
        Mark each photo's Type cell with what a save does to it, graded by *mark_for*.

        Called each time the save options change. The rows a later rebuild draws get their mark from
        the same *mark_for*.
        """
        self._mark_for = mark_for
        # Every cell changed fires itemChanged; none of them is a checkbox, so none is announced.
        blocked = self.blockSignals(True)  # noqa: FBT003 - Qt's own boolean switch.
        try:
            for path, leaf in self._leaf_rows.items():
                self._paint_save_mark(leaf, Path(path))
        finally:
            self.blockSignals(blocked)

    def _paint_save_mark(self, leaf: QTreeWidgetItem, path: Path) -> None:
        """Put the icon of the photo's save mark in its Type cell; a sidecar save gets none."""
        if self._mark_for is None:
            return
        mark = self._mark_for(path)
        if leaf.data(COL_TYPE, SAVE_MARK_ROLE) == mark:
            return
        icon, hover = self._mark_cell(mark)
        leaf.setData(COL_TYPE, SAVE_MARK_ROLE, mark.value)
        leaf.setIcon(COL_TYPE, icon)
        leaf.setToolTip(COL_TYPE, hover)

    def _mark_cell(self, mark: SaveMark) -> tuple[QIcon, str]:
        """Return the icon and the hover of *mark*, made on first use and shared by every row."""
        if mark not in self._mark_cells:
            # Only the writes into a file carry an icon, so they stand out in a long mixed list.
            icon = QIcon() if mark is SaveMark.SIDECAR else save_mark_icon(mark)
            self._mark_cells[mark] = (icon, wrap_tooltip(mark_tooltip(mark)))
        return self._mark_cells[mark]

    def leaf_for(self, path: Path) -> QTreeWidgetItem | None:
        """Return the row of the photo at *path*, or None when the list does not draw it."""
        return self._leaf_rows.get(str(path))

    def row_for(self, location: Location) -> QTreeWidgetItem | None:
        """Return the row *location* stands for, or None when it has none."""
        rows = self._folder_rows if location.is_dir else self._leaf_rows
        return rows.get(str(location.path))

    def has_folder_row(self, folder: Path) -> bool:
        """Report whether *folder* has a row of its own (the nested list collapses some away)."""
        return str(folder) in self._folder_rows

    def nearest_photo(self, path: Path, *, gone: set[str]) -> Path | None:
        """Return the first photo below *path*'s row that is not in *gone*, else the first above."""
        start = self.leaf_for(path)
        above = None if start is None else start.parent()
        while above is not None:
            if not above.isExpanded():
                start = above  # Qt does not know the place of a row that a closed folder hides
            above = above.parent()
        for step in (self.itemBelow, self.itemAbove):
            row = start
            while row is not None and (row := step(row)) is not None:
                key = row.data(0, PATH_ROLE)
                if not row.data(0, IS_DIR_ROLE) and key not in gone:
                    return Path(key)
        return None

    def shown_count(self) -> int:
        """Return how many photos the last rebuild drew."""
        return len(self._leaf_rows)

    def empty(self) -> None:
        """
        Drop the row index, then take the rows out one at a time.

        Deliberately not ``QTreeWidget.clear()``. PySide's clear() hands each top-level row back to
        Python and deletes only the ones nothing references; C++ frees the rest after detaching them
        from the model, so it never emits the removals. Any QTreeWidgetItemIterator still registered
        with QTreeModel is left pointing at freed memory, and the next removal reads it. A context
        menu holding the row the user right-clicked is enough to arm that.

        takeTopLevelItem always goes through QTreeModel::beginRemoveItems, which tells every
        registered iterator what is going away. The index goes first so no row is reachable from
        Python while Qt is tearing it down.
        """
        self._folder_rows.clear()
        self._leaf_rows.clear()
        while self.topLevelItemCount():
            self.takeTopLevelItem(0)

    def _note_collapsed(self, row: QTreeWidgetItem) -> None:
        """Remember a folder the user collapsed, unless a search shows them all open."""
        if not self._searching:
            self._collapsed.add(row.data(0, PATH_ROLE))

    def _note_expanded(self, row: QTreeWidgetItem) -> None:
        """Forget a folder the user opened again; the ones a search opens stay remembered."""
        if not self._searching:
            self._collapsed.discard(row.data(0, PATH_ROLE))

    def forget_removed_folders(self) -> None:
        """
        Let a folder whose photos all left the list start open when it is added again.

        Only for photos the user takes off: a watch also drops a replaced photo to add it anew, and
        its folder stays as the user left it.
        """
        holding = {item.path.parent for item in self._items.values()}
        self._collapsed &= {str(up) for folder in holding for up in (folder, *folder.parents)}

    def rebuild(self, paths: list[Path], *, flat: bool, searching: bool = False) -> None:
        """
        Draw *paths* afresh, nested under their folders or, with *flat*, at one level.

        A folder the user collapsed stays so, except while *searching*: a match inside it would be
        out of sight.

        Built with sorting off so rows do not shuffle on every insert; turning it back on at the end
        re-applies whatever column and direction the header is set to. The caller holds its guard,
        since emptying the tree emits a change of current row like a click does.
        """
        self.setSortingEnabled(False)
        self.empty()
        self._searching = searching
        if flat:
            self._add_flat_rows(paths)
        else:
            for node in build_tree(paths):
                self._add_folder_node(self, node)
        self.setSortingEnabled(True)

    def _add_flat_rows(self, paths: list[Path]) -> None:
        """Add every photo as a top-level row, so a column sort runs across the whole list."""
        labels = flat_labels(paths)
        for path in paths:
            leaf = self._add_leaf(self, path, labels[path])
            # The label is relative to the folder the photos share, so the full path is worth
            # a tooltip here in a way it is not under a folder row that already names it.
            leaf.setToolTip(COL_NAME, safe_tooltip(str(path)))

    def _add_folder_node(self, parent: QTreeWidget | QTreeWidgetItem, node: FolderNode) -> None:
        """Add one folder's row under *parent*, its subfolders and photos beneath it."""
        folder_item = SortableTreeItem(parent, [node.label, ""])
        folder_item.setData(0, PATH_ROLE, str(node.path))
        folder_item.setData(0, IS_DIR_ROLE, DIR_MARK)
        folder_item.setFlags(folder_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        folder_item.setExpanded(self._searching or str(node.path) not in self._collapsed)
        self._folder_rows[str(node.path)] = folder_item
        for sub in node.folders:
            self._add_folder_node(folder_item, sub)
        for path in node.files:
            self._add_leaf(folder_item, path, path.name)
        self._sync_folder_check(folder_item)

    def _add_leaf(
        self,
        parent: QTreeWidget | QTreeWidgetItem,
        path: Path,
        label: str,
    ) -> SortableTreeItem:
        """Add one photo's row under *parent*, showing it as *label*."""
        item = self._items[str(path)]
        leaf = SortableTreeItem(parent, [label, file_type_label(item), "", ""])
        leaf.setData(0, PATH_ROLE, str(path))
        # Files leave IS_DIR_ROLE unset (None), which reads as "not a folder".
        leaf.setFlags(leaf.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        leaf.setCheckState(0, check_state(item.selected))
        self._leaf_rows[str(path)] = leaf
        _render_status_cells(leaf, item)
        self._paint_save_mark(leaf, path)
        return leaf

    def select_row(self, path: str, *, is_dir: bool) -> None:
        """Highlight the row for *path*, when there is one (the caller holds its guard)."""
        rows = self._folder_rows if is_dir else self._leaf_rows
        entry = rows.get(path)
        if entry is None:
            return
        # Qt scrolls to the current row, and to get there opens every collapsed folder above it.
        above = entry.parent()
        while above is not None and above.isExpanded():
            above = above.parent()
        self.setAutoScroll(above is None)
        self.setCurrentItem(entry)
        self.setAutoScroll(True)

    def apply_check(self, row: QTreeWidgetItem) -> None:
        """
        Follow a checkbox the user changed on *row* into the photos and the folder checkboxes.

        A folder's checkbox checks or unchecks everything under it; a photo's sets that photo.
        Either way, every folder above the row may have gone mixed.
        """
        if bool(row.data(0, IS_DIR_ROLE)):
            self._set_descendants_checked(row, row.checkState(0))
        else:
            path = row.data(0, PATH_ROLE)
            if path is not None:
                self._items[path].selected = row.checkState(0) == Qt.CheckState.Checked
        self.sync_folders()

    def set_checked(self, path: Path, *, checked: bool) -> None:
        """Set the checkbox of the photo at *path*, when the list draws it."""
        leaf = self.leaf_for(path)
        if leaf is not None:
            leaf.setCheckState(0, check_state(checked))

    def _set_descendants_checked(self, folder_item: QTreeWidgetItem, state: Qt.CheckState) -> None:
        """Give every row under *folder_item* its *state*, and every photo there the same."""
        for child in _children(folder_item):
            child.setCheckState(0, state)
            if bool(child.data(0, IS_DIR_ROLE)):
                self._set_descendants_checked(child, state)
            else:
                path = child.data(0, PATH_ROLE)
                if path is not None:
                    self._items[path].selected = state == Qt.CheckState.Checked

    def sync_folders(self) -> None:
        """
        Re-derive every folder's checkbox, after all the photos of a change have theirs.

        Once for each folder: again for each photo, it read every photo of the folder every time.
        The caller holds its guard.
        """
        # A folder reads its subfolders' boxes, and rebuild() indexes each folder before them.
        for folder_item in reversed(self._folder_rows.values()):
            self._sync_folder_check(folder_item)

    def _sync_folder_check(self, folder_item: QTreeWidgetItem) -> None:
        """Check a folder when all of it is checked, clear it when none is, mix it otherwise."""
        states = {child.checkState(0) for child in _children(folder_item)}
        if states == {Qt.CheckState.Checked}:
            folder_item.setCheckState(0, Qt.CheckState.Checked)
        elif states == {Qt.CheckState.Unchecked}:
            folder_item.setCheckState(0, Qt.CheckState.Unchecked)
        else:
            folder_item.setCheckState(0, Qt.CheckState.PartiallyChecked)

    def refresh(self, item: PhotoItem) -> None:
        """Repaint *item*'s Type, Status, and Tagged cells, when the list draws it."""
        leaf = self.leaf_for(item.path)
        if leaf is not None:
            leaf.setText(COL_TYPE, file_type_label(item))
            _render_status_cells(leaf, item)

    def resort(self) -> None:
        """Re-apply the active sort so changed statuses settle when sorting by the Status column."""
        header = self.header()
        self.sortItems(header.sortIndicatorSection(), header.sortIndicatorOrder())


def _render_status_cells(leaf: QTreeWidgetItem, item: PhotoItem) -> None:
    """Paint the Status and Tagged columns for *item*'s row."""
    leaf.setText(COL_STATUS, status_label(item))
    leaf.setData(COL_STATUS, STATUS_RANK_ROLE, status_sort_rank(item.status))
    color = _STATUS_COLOR.get(item.status)
    leaf.setData(
        COL_STATUS,
        Qt.ItemDataRole.ForegroundRole,
        QBrush(color) if color is not None else None,
    )
    # Surface on hover what the cell only had room to mark: the failure reason, or the words
    # that made the text mixed. Model errors can be a paragraph long, hence the wrap.
    hover = item.error if item.status == FAILED else foreign_terms_note(item.foreign_terms)
    leaf.setToolTip(COL_STATUS, safe_tooltip(wrap_tooltip(hover)) if hover else "")
    if item.known_fields is not None:
        leaf.setText(COL_TAGGED, tagged_summary(item.known_fields))
        leaf.setToolTip(COL_TAGGED, wrap_tooltip(tagged_tooltip(item.known_fields)))
    else:
        # Unknown again (an undo changed the file, and the scan reads it anew): the old marks
        # would claim what the file no longer holds.
        leaf.setText(COL_TAGGED, "")
        leaf.setToolTip(COL_TAGGED, "")


def _children(row: QTreeWidgetItem) -> list[QTreeWidgetItem]:
    """Return the rows directly under *row*, in order."""
    return [child for index in range(row.childCount()) if (child := row.child(index)) is not None]
