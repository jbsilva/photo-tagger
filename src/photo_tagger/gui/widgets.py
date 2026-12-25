# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""Small widgets and widget helpers the main window and its dialogs share."""

import html
from contextlib import contextmanager
lazy from collections.abc import Callable, Generator, Sequence

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal

# QKeyEvent and QMouseEvent only annotate ClickableLabel's Qt overrides, but they are imported at
# runtime on purpose, for the reason given above MainWindow.closeEvent: Qt itself calls those.
from PySide6.QtGui import QDragEnterEvent, QKeyEvent, QMouseEvent, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTreeWidgetItem,
    QWidget,
)

from photo_tagger.gui.common import (
    CHOOSE_LABEL,
    CLOSE_LABEL,
    COL_NAME,
    COL_STATUS,
    COL_TAGGED,
    COL_TYPE,
    IS_DIR_ROLE,
    STATUS_RANK_ROLE,
)
from photo_tagger.i18n import _


@contextmanager
def busy_cursor() -> Generator[None]:
    """Show the wait cursor while a short job blocks the UI thread, and always restore it."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def scale_for_screen(pixmap: QPixmap, size: QSize, ratio: float) -> QPixmap:
    """
    Scale *pixmap* to fit *size*, in screen pixels, for a screen of *ratio* pixels per point.

    Qt measures widgets in points. A pixmap that does not name its ratio counts as one pixel per
    point, and Qt then stretches it over the two or more that a Retina screen has.
    """
    scaled = pixmap.scaled(
        size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(ratio)
    return scaled


def readonly_box(min_height: int) -> QPlainTextEdit:
    """Return a read-only, scrollable text box for displaying existing metadata."""
    box = QPlainTextEdit()
    box.setReadOnly(True)
    box.setMinimumHeight(min_height)
    return box


def blurb(text: str = "", *, object_name: str = "") -> QLabel:
    """
    Return a plain-text label that wraps, the kind a dialog opens with to explain itself.

    *object_name* picks a style from the sheet (``hint``, ``warning``, ``error``); empty keeps the
    plain body text. PlainText prevents Qt from parsing untrusted error strings or filenames as rich
    text.
    """
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if object_name:
        label.setObjectName(object_name)
    label.setWordWrap(True)
    return label


def restyle(widget: QWidget, object_name: str) -> None:
    """
    Give *widget* the style sheet's look for *object_name*, now and not on its next polish.

    Qt applies the sheet's ``#name`` rules when it polishes a widget, so a name changed later shows
    only after the widget is polished again.
    """
    if widget.objectName() == object_name:
        return
    widget.setObjectName(object_name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def safe_tooltip(text: str) -> str:
    """Prevent Qt from parsing untrusted tooltip text as rich-text HTML."""
    if not text:
        return ""
    if "<" in text and ">" in text:
        return f"<p style='white-space:pre'>{html.escape(text)}</p>"
    return text


def field_label(text: str, field: QWidget) -> QLabel:
    """Return the label of *field*, tied to it: a screen reader then reads it with the field."""
    label = QLabel(text)
    label.setBuddy(field)
    return label


def hint_label(text: str) -> QLabel:
    """Return a dimmed note that wraps, the kind a dialog puts under its settings."""
    return blurb(text, object_name="hint")


def path_row(field: QLineEdit, choose: Callable[[], None], *extra: QWidget) -> QHBoxLayout:
    """
    Return a path field with the button that picks it, and any *extra* buttons after that.

    The picker stays with the caller: one opens a folder, another a file, a third names a file to
    write, and each fills the field in its own way.
    """
    button = QPushButton(_(CHOOSE_LABEL))
    button.clicked.connect(choose)
    row = QHBoxLayout()
    row.addWidget(field, stretch=1)
    row.addWidget(button)
    for widget in extra:
        row.addWidget(widget)
    return row


def button_row(*buttons: QWidget, leading: Sequence[QWidget] = ()) -> QHBoxLayout:
    """
    Return the row a dialog ends with: *buttons* on the right, in order, and *leading* on the left.

    The left side holds the buttons that act on the dialog's content (Preview, Test Connection), so
    they sit apart from the ones that close it.
    """
    row = QHBoxLayout()
    for widget in leading:
        row.addWidget(widget)
    row.addStretch(1)
    for widget in buttons:
        row.addWidget(widget)
    return row


def close_row(dialog: QDialog, *leading: QWidget) -> QHBoxLayout:
    """Return the row a settings dialog ends with: one default Close button, on the right."""
    close = QPushButton(_(CLOSE_LABEL))
    close.setDefault(True)
    close.clicked.connect(dialog.accept)
    return button_row(close, leading=leading)


def fit_text_height(box: QPlainTextEdit, *, min_h: int = 44, max_h: int = 140) -> None:
    """
    Size *box* to its content, within bounds.

    Short text keeps the box short so the pane's space goes to fields that need it; long text grows
    the box up to *max_h* and scrolls past that. QPlainTextEdit reports its document height in line
    counts, hence the line-spacing multiplication.
    """
    lines = max(1, int(box.document().size().height()))
    height = lines * box.fontMetrics().lineSpacing() + 14
    box.setFixedHeight(max(min_h, min(max_h, height)))


def fit_combo(combo: QComboBox) -> None:
    """
    Size a combo box to its widest entry so the drop-down arrow never clips the label.

    The grid toolbar's labels vary in length (and more so once translated), and the default policy
    sizes to the current item only, which clipped the wider entries behind the arrow. Sizing to the
    widest entry keeps every option readable in any language.
    """
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    combo.setMinimumContentsLength(max(len(combo.itemText(i)) for i in range(combo.count())))


def _status_sort_key(item: QTreeWidgetItem) -> tuple[int, str]:
    """Sort key for the Status column: lifecycle rank first, then name as a stable tiebreak."""
    rank = item.data(COL_STATUS, STATUS_RANK_ROLE)
    return (int(rank) if rank is not None else 0, item.text(COL_NAME).casefold())


class SortableTreeItem(QTreeWidgetItem):  # NOSONAR S8500 - Qt sorts items via __lt__ only
    """
    A tree row that sorts sensibly when the user clicks a column header.

    Folders stay grouped above files whichever way the sort runs; the Photos column sorts by name
    (case-insensitive) and the Status column by lifecycle rank rather than the raw label.

    Only ``__lt__`` is overridden: Qt drives item sorting entirely through it, and the comparison is
    context-dependent (it follows the active sort column and direction), so a real total ordering or
    ``functools.total_ordering`` would be wrong here. Hence the S8500 suppression on the class.
    """

    def __lt__(self, other: QTreeWidgetItem) -> bool:
        """Order this row before *other* under the sort column and direction now in effect."""
        tree = self.treeWidget()
        column = tree.sortColumn() if tree is not None else 0
        self_dir = bool(self.data(0, IS_DIR_ROLE))
        if self_dir != bool(other.data(0, IS_DIR_ROLE)):
            # Keep folders above files in both directions: Qt reverses the result for a
            # descending sort, so invert there to cancel that out.
            ascending = (
                tree is None or tree.header().sortIndicatorOrder() == Qt.SortOrder.AscendingOrder
            )
            return self_dir if ascending else not self_dir
        if column == COL_STATUS:
            return _status_sort_key(self) < _status_sort_key(other)
        if column in (COL_TYPE, COL_TAGGED):
            return self.text(column).casefold() < other.text(column).casefold()
        return self.text(COL_NAME).casefold() < other.text(COL_NAME).casefold()


class ClickableLabel(QLabel):
    """
    A label that reports left clicks and a new size, for the detail pane's preview.

    Enter and Space on it count as a click. Only Tab moves the focus to it: a click leaves the focus
    in the photo list, so the arrow keys go on from there.
    """

    clicked = Signal()
    resized = Signal()

    def __init__(self, text: str) -> None:
        """Build the label with *text*, in reach of the Tab key as a button is."""
        super().__init__(text)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override.
        """
        Ask for the minimum height and no width, whatever the picture.

        The picture is scaled to the box, so it must not size the box too. An Ignored policy did
        that, but a layout with height to spare then left the box at 0 px and drew the fields over
        the picture, which the minimum height stretched back under them.
        """
        return QSize(0, self.minimumHeight())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override.
        """Match :meth:`sizeHint`, so a wide picture never keeps the splitter from narrowing."""
        return self.sizeHint()

    def event(self, event: QEvent) -> bool:
        """Report a move to a screen of another resolution as a new size: it is one, in pixels."""
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self.resized.emit()
        return super().event(event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt override.
        """Report the new size, so the picture can be scaled to it again."""
        super().resizeEvent(event)
        self.resized.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override.
        """Treat a left click as a request to open whatever the label is showing."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt override.
        """Treat Enter and Space as a click, and a key held down as one."""
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space}:
            if not event.isAutoRepeat():
                self.clicked.emit()
        else:
            super().keyPressEvent(event)


class InputWatcher(QObject):
    """Event filter that reports key presses, clicks, and scrolling; it never consumes them."""

    _INPUT = frozenset({QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress, QEvent.Type.Wheel})

    def __init__(self, touch: Callable[[], None], parent: QObject) -> None:
        """Call *touch* on every input event the watched widgets receive."""
        super().__init__(parent)
        self._touch = touch

    def eventFilter(self, _watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override.
        """Note the input and let the event through untouched."""
        if event.type() in self._INPUT:
            self._touch()
        return False


class _FileDropFilter(QObject):
    """Event filter that has a text field turn down a drag that carries files."""

    def eventFilter(self, _watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override.
        """Refuse dragged files, so Qt offers them to the widgets around the field instead."""
        if isinstance(event, QDragEnterEvent) and any(
            url.isLocalFile() for url in event.mimeData().urls()
        ):
            event.ignore()
            return True
        return False


def leave_files_to_window(field: QLineEdit | QPlainTextEdit) -> None:
    """
    Have *field* let files dropped on it through to the window, which adds them to the list.

    A drag of files also counts as text, so the field typed their file:// addresses, and a save
    wrote them as keywords. Text and links dragged from elsewhere are still for the field.
    """
    target = field.viewport() if isinstance(field, QAbstractScrollArea) else field
    target.installEventFilter(_FileDropFilter(field))


def check_state(selected: bool) -> Qt.CheckState:  # noqa: FBT001 - tiny private bool mapper.
    """Map a selected flag to a Qt check state."""
    return Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked


def selection_modifiers_active() -> bool:
    """Report whether a multi-select modifier (Shift or Ctrl/Cmd) is held right now."""
    modifiers = QApplication.keyboardModifiers()
    return bool(
        modifiers & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier),
    )
