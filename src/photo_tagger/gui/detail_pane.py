# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The detail pane: one photo's preview, its metadata beside the proposal, and its buttons."""

from collections import OrderedDict
lazy from collections.abc import Callable
lazy from pathlib import Path

from loguru import logger
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from photo_tagger.config import is_video
from photo_tagger.gui.common import NONE_LABEL
from photo_tagger.gui.style import save_mark_icon
from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.viewer import ImageViewerDialog
from photo_tagger.gui.widgets import (
    ClickableLabel,
    blurb,
    busy_cursor,
    field_label,
    fit_text_height,
    hint_label,
    leave_files_to_window,
    readonly_box,
    restyle,
    safe_tooltip,
    scale_for_screen,
)
from photo_tagger.gui.workers import ThumbnailWorker
from photo_tagger.gui_state.copyright import keeps_copyright, planned_copyright
from photo_tagger.gui_state.destination import (
    Destination,
    SaveMark,
    mark_tooltip,
    photo_destination,
)
from photo_tagger.gui_state.items import FAILED, PhotoItem, commit_edits, normalized_text
from photo_tagger.gui_state.keyword_view import (
    ADDED,
    REMOVED,
    format_existing_keywords,
    hierarchy_tree_text,
    keyword_diff,
    keyword_diff_html,
    keywords_to_text,
    parse_keyword_lines,
)
from photo_tagger.gui_state.previews import preview_jpeg
from photo_tagger.gui_state.review import caption_source_note, foreign_terms_note, source_label
from photo_tagger.gui_state.saving import SaveOptions, planned_keywords, save_targets
from photo_tagger.gui_state.text import tooltip
from photo_tagger.gui_state.usage import TRIGGER_HINT, TRIGGER_SINGLE
from photo_tagger.i18n import _
from photo_tagger.metadata import FIELD_DESCRIPTION, FIELD_KEYWORDS, FIELD_TITLE


# The on-screen preview in the detail pane. Not what the model sees: that is
# [inference] jpeg_dimensions, read into MainWindow._model_image_size.
_PREVIEW_MAX = 640
# Cap cached detail previews so browsing thousands of photos cannot grow RAM without bound.
_MAX_PREVIEW_CACHE = 200
# What the full-size viewer decodes to. Large enough that zooming in shows real detail (more than
# a 5K display can put up at once), small enough that a RAW file still opens in about a second.
_VIEWER_MAX = 3200
# How long a photo change waits for the preview decode in flight before it lets it go: the decode
# of one big RAW takes seconds, and the result is no longer wanted.
_PREVIEW_STOP_TIMEOUT_MS = 250


class DetailPane(QScrollArea):
    """
    Review one photo: its preview, what it carries now beside what a save would write, and why.

    The Existing column is read-only and the New column is editable, row by row, so the two compare
    at a glance. Under them, the keyword changes and the hierarchy a save would write, and the
    photo's own Generate and Save buttons. The pane shows the photo the window hands it with
    :meth:`show_photo` until :meth:`close_photo`, and copies edits back with :meth:`commit`.

    The buttons ask the window for the work with :attr:`generate_requested` and
    :attr:`save_requested`. The pane also reports each feature used with :attr:`used` and a status
    line with :attr:`status`.
    """

    generate_requested = Signal(bool, str)  # use the cache, what triggered it
    save_requested = Signal()
    used = Signal(str)
    status = Signal(str)

    def __init__(  # noqa: PLR0913 - a callable per need keeps the window out.
        self,
        parent: QWidget,
        *,
        save_options_menu: QMenu,
        autosave_action: QAction,
        save_options: Callable[[], SaveOptions],
        busy: Callable[[], bool],
        video_frames: Callable[[], int],
    ) -> None:
        """
        Build the pane.

        *save_options_menu* and *autosave_action* are the window's own, shared with its other Save
        and Generate buttons. *save_options* snapshots what a save would write, which the keyword
        preview and the Copyright row both describe. *busy* says whether a run holds the window, so
        opening a photo then leaves its buttons off. *video_frames* is the most frames a video's
        sheet holds, so the preview shows the sheet the model gets.
        """
        super().__init__(parent)
        self._save_options = save_options
        self._busy = busy
        self._video_frames = video_frames
        self._item: PhotoItem | None = None
        # The photo on show is waiting for its metadata read (show_reading), so it stays off.
        self._reading = False
        # Bounded LRU cache keyed by path: keeps recent previews instant without unbounded RAM.
        self._preview_cache: OrderedDict[str, QPixmap] = OrderedDict()
        # One entry only: at _VIEWER_MAX a pixmap is tens of megabytes, and the last one is enough
        # to reopen the photo just looked at instantly without growing over a long session.
        self._viewer_cache: tuple[str, QPixmap] | None = None
        # The preview decodes on a thread of its own, one photo at a time: a big RAW takes seconds,
        # and the window stayed frozen for them. The pane draws a result only for the photo on show.
        self._preview_key: str | None = None
        self._preview_job = WorkerRunner[ThumbnailWorker](self)
        # The photo the job in flight decodes, and the one asked for while it ran (decoded next).
        self._preview_decoding: str | None = None
        self._preview_next: Path | None = None
        # Set when the photo in flight left the list: its late result must not be cached.
        self._preview_dropped = False
        # A video's sheet at viewer size decodes dozens of frames, seconds on 4K: it is built on a
        # thread too, and the viewer opens when it is there, if that video is still on show.
        self._viewer_job = WorkerRunner[ThumbnailWorker](self)
        self._viewer_wanted: str | None = None
        self._viewer_building: str | None = None

        content = QWidget()
        box = QVBoxLayout(content)
        # Shown only when the selected photo failed to generate: carries the reason and a hint
        # that "Open logs" has the full traceback. Hidden for healthy photos.
        self._error_banner = blurb(object_name="error")
        self._error_banner.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._error_banner.hide()
        box.addWidget(self._error_banner)
        self._preview = ClickableLabel(_("Select a photo to preview it."))
        self._preview.setObjectName("preview")
        self._preview.setAccessibleName(_("Photo preview"))
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setMinimumHeight(240)
        # The picture is scaled to the box on every resize, so the label's hints ignore it, and
        # the box shares the pane's spare height with the keyword boxes.
        self._preview.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self._preview.resized.connect(self._redraw_preview)
        self._preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preview.setToolTip(
            tooltip(
                "Click the photo, or press Enter on it, to open it full size, where it can be "
                "zoomed and panned.",
            ),
        )
        self._preview.clicked.connect(self._open_viewer)
        box.addWidget(self._preview)
        box.addLayout(self._build_compare_grid())
        box.addLayout(self._build_details_section())
        box.addLayout(self._build_save_row(save_options_menu, autosave_action))

        self.setWidgetResizable(True)
        self.setWidget(content)
        self._name_fields()
        for field in self.input_widgets():
            leave_files_to_window(field)

    def _build_compare_grid(self) -> QGridLayout:
        """Existing (read-only) and New (editable) columns side by side for easy comparison."""
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        # The metadata source rides along in the Existing header (it has no "New" counterpart,
        # so a full grid row of its own broke the columns' symmetry).
        existing_header = QHBoxLayout()
        existing_header.addWidget(_section_label(_("Existing")))
        self._existing_source = _plain_label(
            object_name="hint",
            tip=tooltip(
                "Where the existing metadata was read from: the image file, an XMP sidecar, "
                "or both.",
            ),
        )
        existing_header.addWidget(self._existing_source)
        existing_header.addStretch(1)
        grid.addLayout(existing_header, 0, 1)
        # The New header carries the review note the same way, so a warning about the generated
        # text sits over the fields it is about instead of somewhere else in the pane.
        new_header = QHBoxLayout()
        new_header.addWidget(_section_label(_("New (editable)")))
        self._review_note = _plain_label(
            object_name="warning",
            tip=tooltip(
                "The generated text mixes writing systems. That is right when the photo shows "
                "that text, and a word the model failed to translate when it does not.",
            ),
        )
        new_header.addWidget(self._review_note)
        # Where a save of this photo writes, set by refresh_save_plan, after the icon of its mark.
        # The note takes the room left over and is cut short when there is too little: as wide as
        # its text, it made the New column wider than the Existing one.
        self._destination_icon = QLabel()
        self._destination = _plain_label(object_name="hint", tip="")
        self._destination.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        new_header.addWidget(self._destination_icon)
        new_header.addWidget(self._destination, stretch=1)
        grid.addLayout(new_header, 0, 2)

        self._existing_title = QLineEdit()
        self._existing_title.setReadOnly(True)
        self._title = QLineEdit()
        self._title.setToolTip(tooltip("The title to write. Edit freely before saving."))
        grid.addWidget(QLabel(_("Title")), 1, 0)
        grid.addWidget(self._existing_title, 1, 1)
        grid.addWidget(self._title, 1, 2)
        # A row of its own under the field, not a layout nested in its cell: nesting makes the grid
        # size the row by the box's sizeHint instead of its minimum, which stretches the row.
        self._title_source = _source_note()
        grid.addWidget(self._title_source, 2, 1)

        top = Qt.AlignmentFlag.AlignTop
        self._existing_description = readonly_box(44)
        self._description = QPlainTextEdit()
        self._description.setToolTip(tooltip("The description to write."))
        # Descriptions are usually a sentence or two; grow the boxes with the text instead of
        # reserving a fixed block of the pane (textChanged also fires on programmatic fills).
        self._description.textChanged.connect(lambda: fit_text_height(self._description))
        fit_text_height(self._description)
        grid.addWidget(QLabel(_("Description")), 3, 0, top)
        grid.addWidget(self._existing_description, 3, 1)
        grid.addWidget(self._description, 3, 2)
        self._description_source = _source_note()
        grid.addWidget(self._description_source, 4, 1)

        self._existing_keywords = readonly_box(150)
        self._keywords = QPlainTextEdit()
        self._keywords.setMinimumHeight(150)
        self._keywords.setPlaceholderText(_("One per line. Use < for hierarchy (Duck<Bird<Animal)"))
        self._keywords.setToolTip(
            tooltip(
                "Keywords to write, one per line. Use '<' for a hierarchy "
                "(e.g. 'Duck<Bird<Animal'); the changes and resulting paths show below.",
            ),
        )
        self._keywords.textChanged.connect(self.refresh_derived)
        grid.addWidget(QLabel(_("Keywords")), 5, 0, top)
        grid.addWidget(self._existing_keywords, 5, 1)
        grid.addWidget(self._keywords, 5, 2)
        self._add_copyright_row(grid, 6)
        return grid

    def _name_fields(self) -> None:
        """Name the fields of both columns for a screen reader, which sees no rows or columns."""
        for field, name in (
            (self._existing_title, _("Existing title")),
            (self._title, _("New title")),
            (self._existing_description, _("Existing description")),
            (self._description, _("New description")),
            (self._existing_keywords, _("Existing keywords")),
            (self._keywords, _("New keywords")),
            (self._existing_copyright, _("Existing copyright")),
            (self._planned_copyright, _("New copyright")),
        ):
            field.setAccessibleName(name)

    def _add_copyright_row(self, grid: QGridLayout, row: int) -> None:
        """
        Add the Copyright row: the notice on the file, and the one a save writes.

        Read-only on both sides: the notice is one setting for every photo, not a per-photo edit, so
        the New side only says what that setting puts on this one.
        """
        self._existing_copyright = QLineEdit()
        self._existing_copyright.setReadOnly(True)
        self._planned_copyright = QLineEdit()
        self._planned_copyright.setReadOnly(True)
        self._planned_copyright.setToolTip(
            tooltip(
                "The notice a save writes on this photo, dated by the year it was taken. Change "
                "it in Settings > Copyright.",
            ),
        )
        grid.addWidget(QLabel(_("Copyright")), row, 0)
        grid.addWidget(self._existing_copyright, row, 1)
        grid.addWidget(self._planned_copyright, row, 2)

    def _build_details_section(self) -> QVBoxLayout:
        """Collapsible keyword-change details: the diff and the resulting hierarchy paths."""
        box = QVBoxLayout()
        self._details_toggle = QToolButton()
        self._details_toggle.setText(_("Keyword changes"))
        self._details_toggle.setCheckable(True)
        self._details_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._details_toggle.setToolTip(
            tooltip(
                "Show exactly what saving will change: added and removed keywords, plus the "
                "resulting keyword tree.",
            ),
        )
        self._details_toggle.toggled.connect(self._on_details_toggled)
        box.addWidget(self._details_toggle)

        self._details_panel = QWidget()
        form = QFormLayout(self._details_panel)
        form.setContentsMargins(0, 0, 0, 0)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._diff = QTextEdit()
        self._diff.setReadOnly(True)
        self._diff.setMinimumHeight(90)
        self._diff.setToolTip(
            tooltip("Keyword changes a save will make: green added, red removed."),
        )
        self._hierarchy = readonly_box(60)
        self._hierarchy.setObjectName("tree")  # monospace, so the branch guides line up
        self._hierarchy.setToolTip(
            tooltip(
                "The keyword tree that saving will write (stored as Lightroom hierarchy paths).",
            ),
        )
        form.addRow(_("Changes"), self._diff)
        form.addRow(_("Tree"), self._hierarchy)
        self._details_panel.hide()
        box.addWidget(self._details_panel)
        return box

    def _on_details_toggled(self, expanded: bool) -> None:  # noqa: FBT001 - Qt toggled(bool) slot.
        """Expand or collapse the keyword-change details under the disclosure arrow."""
        if expanded:
            self.used.emit("keyword_changes")
        arrow = Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        self._details_toggle.setArrowType(arrow)
        self._details_panel.setVisible(expanded)

    def _build_save_row(self, save_options_menu: QMenu, autosave_action: QAction) -> QHBoxLayout:
        """Per-photo actions at the bottom of the pane; the batch actions live in the window."""
        row = QHBoxLayout()
        self._hint = QLineEdit()
        hint_caption = field_label(_("Hint for the AI"), self._hint)
        self._hint.setPlaceholderText(_("e.g. 'The animal is a deer, not a boar'"))
        self._hint.setClearButtonEnabled(True)
        self._hint.setToolTip(
            tooltip(
                "A note about this photo that the model trusts over its own reading of the "
                "image; useful when it misidentifies the subject. It is sent along on every "
                "generation of this photo (a hinted photo skips the cached result) and is "
                "never written to the file. Press Enter to regenerate right away.",
            ),
        )
        hint_caption.setToolTip(self._hint.toolTip())
        self._hint.returnPressed.connect(
            lambda: self.generate_requested.emit(True, TRIGGER_HINT),  # noqa: FBT003 - use cache
        )
        row.addWidget(hint_caption)
        row.addWidget(self._hint, stretch=1)
        # The window keeps the label and the tooltip of both Generate buttons in step, so these
        # two, and the menu, are public.
        self.generate_button = QToolButton()
        self.generate_button.setObjectName("split")
        self.generate_button.setText(_("Generate This Photo"))
        self.generate_button.setToolTip(
            tooltip("Run the model on just this photo, regardless of which photos are checked."),
        )
        self.generate_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.generate_button.clicked.connect(
            lambda: self.generate_requested.emit(True, TRIGGER_SINGLE),  # noqa: FBT003 - use cache
        )
        self.generate_menu = QMenu(self)
        self.generate_menu.setToolTipsVisible(True)
        skip_one = self.generate_menu.addAction(
            _("Generate This Photo (Skip Cache)"),
            lambda: self.generate_requested.emit(False, TRIGGER_SINGLE),  # noqa: FBT003 - no cache
        )
        skip_one.setToolTip(tooltip("One-time: call the model even when a cached result exists."))
        # The same QAction hangs in both Generate menus, so the two can never disagree about it,
        # and the save options follow it: what the toggle writes with is one click away from the
        # toggle rather than something to know about the other button.
        self.generate_menu.addSeparator()
        self.generate_menu.addAction(autosave_action)
        self.generate_menu.addMenu(save_options_menu)
        self.generate_button.setMenu(self.generate_menu)
        # The save options live on the button's own arrow, so what a save writes is
        # discoverable right where the save happens (both Save buttons share one menu).
        self.save_button = QToolButton()
        self.save_button.setObjectName("split")
        self.save_button.setText(_("Save This Photo"))
        self.save_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.save_button.clicked.connect(self.save_requested)
        self.save_button.setMenu(save_options_menu)
        row.addWidget(self.generate_button)
        row.addWidget(self.save_button)
        return row

    def input_widgets(self) -> tuple[QLineEdit | QPlainTextEdit, ...]:
        """Return the fields a review is typed into, for the window's input tracking."""
        return (self._title, self._description, self._keywords, self._hint)

    def _fill_existing(self, item: PhotoItem) -> None:
        """Populate the read-only Existing column from *item* without touching user edits."""
        sources = ", ".join(source_label(source) for source in item.existing_sources)
        self._existing_source.setText(
            _("(from {sources})").format(sources=sources) if sources else _("(no metadata found)"),
        )
        self._existing_title.setText(item.disk.title or _(NONE_LABEL))
        self._existing_description.setPlainText(item.disk.description or _(NONE_LABEL))
        fit_text_height(self._existing_description)
        self._fill_source_notes(item)
        existing_kw = format_existing_keywords(item.disk.keywords)
        self._existing_keywords.setPlainText(existing_kw or _(NONE_LABEL))
        self._existing_copyright.setText(item.disk.copyright or _(NONE_LABEL))
        self.refresh_save_plan()

    def show_photo(self, item: PhotoItem) -> None:
        """
        Fill the pane from *item*, whose metadata the window has already read, and enable it.

        The preview is drawn separately, by :meth:`render_preview`, which decodes it in the
        background.
        """
        self._forget_viewer_wish(item)
        self._item = item
        self._reading = False
        self._fill(item)
        self._set_enabled(enabled=True)

    def show_reading(self, item: PhotoItem) -> None:
        """
        Show *item* with its fields off, while the window reads its metadata in the background.

        Typing is held back until :meth:`show_photo`: the read seeds the fields, and would otherwise
        race what was typed.
        """
        self._forget_viewer_wish(item)
        self._item = item
        self._reading = True
        self._fill(item)
        self._set_enabled(enabled=False)

    def refresh_proposal(self, item: PhotoItem) -> None:
        """
        Show the proposal a run just made for the photo on show, leaving the buttons as they are.

        The run that made it still holds the window, so show_photo would turn Save and Generate back
        on in the middle of it.
        """
        if self._item is item:
            # A field edited during the run keeps its text, and the cursor in it.
            self._fill(item, keep=frozenset(item.edited_fields))

    def _fill(self, item: PhotoItem, *, keep: frozenset[str] = frozenset()) -> None:
        """Fill both columns, the review note, and the error banner from *item*."""
        self._fill_existing(item)
        if FIELD_TITLE not in keep:
            self._title.setText(item.title)
        if FIELD_DESCRIPTION not in keep:
            self._description.setPlainText(item.description)
        if FIELD_KEYWORDS not in keep:
            self._keywords.setPlainText(keywords_to_text(item.keywords))
        self._hint.setText(item.hint)
        self._review_note.setText(foreign_terms_note(item.foreign_terms))
        self.update_error(item)
        self.refresh_derived()

    def refresh_after_save(self, item: PhotoItem) -> None:
        """Refresh the read-only Existing column and diff after a save without losing user edits."""
        if self._item is not item:
            return
        self._fill_existing(item)
        # A photo that failed to save before and saved now must lose its red banner.
        self.update_error(item)
        self.refresh_derived()

    def close_photo(self) -> None:
        """Stop showing a photo: gray the fields out and put the error banner away."""
        self._forget_viewer_wish(None)
        self._item = None
        self._reading = False
        # A preview still decoding is cached when it lands, but nothing draws it any more.
        self._preview_key = None
        self._set_enabled(enabled=False)

    @property
    def reading(self) -> bool:
        """Whether the photo on show waits for its metadata read, its fields off meanwhile."""
        return self._reading

    def refresh_buttons(self) -> None:
        """Turn the photo's buttons on again after something that held them (an undo) ended."""
        # Not while the photo's metadata is still being read: what was typed would be lost to the
        # read, and a save would go out against what the file held before an undo.
        if self._item is not None and not self._reading:
            self._set_enabled(enabled=True)

    def _set_enabled(self, *, enabled: bool) -> None:
        """Turn the editable fields and the photo's own buttons on or off."""
        for widget in (self._title, self._description, self._keywords, self._hint):
            widget.setEnabled(enabled)
        # A run in flight keeps the buttons off; the window turns them on again when it ends.
        buttons_on = enabled and not self._busy()
        unreadable = self._item is not None and self._item.metadata_unreadable
        self.save_button.setEnabled(buttons_on and not unreadable)
        self.generate_button.setEnabled(buttons_on)
        if not enabled:
            self._error_banner.hide()

    def commit(self) -> None:
        """Copy the visible editable fields back onto the photo on show."""
        item = self._item
        # While its metadata is read the fields are off, so nothing was typed there. They show the
        # photo as it was when it opened, and must not overwrite what it got since.
        if item is None or self._reading:
            return
        commit_edits(
            item,
            title=self._title.text().strip(),
            description=_typed_text(self._description),
            keywords=parse_keyword_lines(_typed_text(self._keywords)),
            hint=self._hint.text().strip(),
        )

    def refresh_review_note(self) -> None:
        """Say again which words mix writing systems, once the check ran on the edited text."""
        if self._item is not None:
            self._review_note.setText(foreign_terms_note(self._item.foreign_terms))

    def set_keywords(self, keywords: list[str]) -> None:
        """Put *keywords* in the editable field, for a change made elsewhere (harmonization)."""
        self._keywords.setPlainText(keywords_to_text(keywords))

    def _fill_source_notes(self, item: PhotoItem) -> None:
        """Say under each Existing caption where it was read from, and what it shadows."""
        for field_name, label in (
            (FIELD_TITLE, self._title_source),
            (FIELD_DESCRIPTION, self._description_source),
        ):
            note = caption_source_note(item.existing_caption_sources.get(field_name, []))
            label.setText(note)
            # A field no file carries has nothing to say, and an empty label would still take a
            # line of the pane.
            label.setVisible(bool(note))

    def update_error(self, item: PhotoItem) -> None:
        """Show why a photo failed or cannot be saved; hide the banner otherwise."""
        if item.metadata_unreadable:
            self._error_banner.setText(
                _(
                    "Could not read this photo's metadata: {error}\nSaving is off for it until it "
                    "can be read. Help > Open Logs has the details.",
                ).format(error=item.error),
            )
            self._error_banner.show()
        elif item.status == FAILED and item.save_failed:
            # The error already says to save again; "Retry Failed" leaves save failures out.
            self._error_banner.setText(item.error)
            self._error_banner.show()
        elif item.status == FAILED and item.error:
            self._error_banner.setText(
                _(
                    "Generation failed: {error}\nUse 'Retry Failed' to try again, or "
                    "Help > Open Logs for the full traceback.",
                ).format(error=item.error),
            )
            self._error_banner.show()
        else:
            self._error_banner.hide()

    def refresh_derived(self) -> None:
        """Recompute the keyword-change diff and hierarchy preview from the edited fields."""
        if self._item is None:
            return
        options = self._save_options()
        if not options.write_keywords:
            # Keywords are not being written, so the diff and hierarchy do not apply.
            self._diff.setHtml(_("(keywords will not be written)"))
            self._hierarchy.setPlainText(_(NONE_LABEL))
            self._details_toggle.setText(_("Keyword changes (not written)"))
            return
        edited = parse_keyword_lines(_typed_text(self._keywords))
        written = planned_keywords(self._item, options, edited)
        self._hierarchy.setPlainText(hierarchy_tree_text(written.hierarchical) or _(NONE_LABEL))
        diff = keyword_diff(self._item.disk.keywords, written)
        self._diff.setHtml(keyword_diff_html(diff))
        # A collapsed section still tells the user whether saving changes anything.
        added = sum(1 for _kw, state in diff if state == ADDED)
        removed = sum(1 for _kw, state in diff if state == REMOVED)
        summary = f"+{added} / -{removed}" if added or removed else _("no change")
        self._details_toggle.setText(_("Keyword changes ({summary})").format(summary=summary))

    def refresh_save_plan(self) -> None:
        """Say where a save of the photo on show writes, and what it writes in the Copyright row."""
        if self._item is None:
            return
        options = self._save_options()
        targets = save_targets(options, self._item.path)
        self._show_destination(photo_destination(targets, backup=options.backup))
        fields = options.extra_fields
        sources = self._item.field_sources
        # The last target is the sidecar, when the save writes one: its notice is the one in use.
        if keeps_copyright(fields, sources, targets[-1]):
            self._planned_copyright.setText(_("(keeps the notice it has)"))
            return
        planned = planned_copyright(fields, sources, targets[-1])
        self._planned_copyright.setText(planned or _("(not written)"))

    def _show_destination(self, destination: Destination) -> None:
        """Say where a save writes, after the icon of its mark, and in amber into a photo."""
        mark = destination.mark
        self._destination.setText(destination.text)
        restyle(self._destination, "hint" if mark is SaveMark.SIDECAR else "warning")
        icon = save_mark_icon(mark)
        self._destination_icon.setPixmap(icon.pixmap(QSize(14, 14), self.devicePixelRatioF()))
        # Escaped: a file name may hold "<b>", which Qt would otherwise draw as rich text.
        tip = safe_tooltip(
            tooltip(
                "{mark} A save of this photo writes {files}. Save Options > Write To decides "
                "where, unless the config file's sidecar_overrides names this type. A video "
                "always gets a sidecar.",
                mark=mark_tooltip(mark),
                files=destination.files,
            ),
        )
        self._destination.setToolTip(tip)
        self._destination_icon.setToolTip(tip)
        # The icon alone tells a backed-up write from one with no backup, so name it for readers.
        self._destination_icon.setAccessibleName(mark_tooltip(mark))

    def render_preview(self, item: PhotoItem) -> None:
        """
        Draw *item*'s preview, scaled to the space the pane gives it.

        A preview decoded before is drawn at once. Any other is decoded in the background, and the
        pane draws it when it arrives, if *item* is still the photo on show.
        """
        key = str(item.path)
        self._preview_key = key
        pixmap = self._preview_cache.get(key)
        if pixmap is not None:
            self._preview_cache.move_to_end(key)
            self._draw_preview(pixmap)
            return
        self._preview.setText(_("Loading preview..."))
        if not self._preview_job.running:
            self._start_preview(item.path)
        elif self._preview_decoding != key or self._preview_dropped:
            # One decode at a time: browsing fast through RAW files must not start one per click.
            # A decode of this very photo that was dropped (removed, then added back) will not
            # draw anything, so it is asked for again once that one ends.
            self._preview_next = item.path

    def _start_preview(self, path: Path) -> None:
        """Decode the preview of *path* on a background thread."""
        self._preview_next = None
        self._preview_dropped = False
        self._preview_decoding = str(path)
        worker = ThumbnailWorker([path], max_size=_PREVIEW_MAX, sheet_frames=self._video_frames())
        worker.ready.connect(self._on_preview_ready)
        worker.finished.connect(self._on_preview_finished)
        self._preview_job.start(worker, quit_when_done=True)

    def _on_preview_ready(self, path: str, data: bytes) -> None:
        """Cache a decoded preview, and draw it if its photo is still on show."""
        pixmap = QPixmap()
        pixmap.loadFromData(data)
        if pixmap.isNull() or self._preview_dropped:
            return
        self._cache_preview(path, pixmap)
        if path == self._preview_key:
            self._draw_preview(pixmap)

    def _on_preview_finished(self) -> None:
        """Free the finished job, and decode the photo asked for while it ran."""
        decoded = self._preview_decoding
        self._release_preview_job()
        wanted, self._preview_next = self._preview_next, None
        asked_again = wanted is not None and str(wanted) == decoded
        if decoded == self._preview_key and decoded not in self._preview_cache and not asked_again:
            self._draw_preview(None)  # the decode failed, and the log says why
        if wanted is not None and str(wanted) == self._preview_key:
            if str(wanted) in self._preview_cache:
                self._draw_preview(self._preview_cache[str(wanted)])
            else:
                self._start_preview(wanted)

    def _release_preview_job(self, *, blocking: bool = False) -> None:
        """Let go of the preview job: wait for it when *blocking*, else only briefly."""
        if self._preview_job.worker is not None:
            self._preview_job.worker.stop()
        if blocking:
            self._preview_job.join()
        else:
            self._preview_job.release(
                timeout_ms=_PREVIEW_STOP_TIMEOUT_MS,
                detached_event="gui_preview_stop_detached",
                level="DEBUG",
            )
        self._preview_decoding = None

    def stop_preview(self) -> None:
        """Wait for the preview decode in flight, for a window that is closing."""
        self._preview_next = None
        self._release_preview_job(blocking=True)
        self._viewer_wanted = None
        self._release_viewer_job()

    def _redraw_preview(self) -> None:
        """Scale the preview on show to the box's new size, from the full cached picture."""
        if self._preview_key is not None and (pixmap := self._preview_cache.get(self._preview_key)):
            self._draw_preview(pixmap)

    def _draw_preview(self, pixmap: QPixmap | None) -> None:
        """Put *pixmap* in the preview box, scaled to fit, or say that there is no preview."""
        if pixmap is None or pixmap.isNull():
            self._preview.setText(_("(no preview available)"))
            return
        ratio = self._preview.devicePixelRatioF()
        size = self._preview.contentsRect().size() * ratio
        self._preview.setPixmap(scale_for_screen(pixmap, size, ratio))

    def _preview_pixmap(self, item: PhotoItem) -> QPixmap | None:
        """Decode *item* at preview size, reusing a bounded LRU cache."""
        key = str(item.path)
        if key in self._preview_cache:
            self._preview_cache.move_to_end(key)
            return self._preview_cache[key]
        try:
            data = preview_jpeg(
                item.path,
                max_size=_PREVIEW_MAX,
                sheet_frames=self._video_frames(),
            )
        except Exception as exc:  # noqa: BLE001
            # A preview must never crash the window; degrade to a placeholder.
            logger.warning("gui_preview_failed", file=item.path.name, error=str(exc))
            return None
        pixmap = QPixmap()
        if not pixmap.loadFromData(data):
            # Corrupt bytes: a null pixmap in the cache would be served as the preview for good.
            logger.warning("gui_preview_undecodable", file=item.path.name)
            return None
        self._cache_preview(key, pixmap)
        return pixmap

    def _cache_preview(self, key: str, pixmap: QPixmap) -> None:
        """Keep *pixmap* as the preview of *key*, dropping the oldest beyond the cache's cap."""
        self._preview_cache[key] = pixmap
        self._preview_cache.move_to_end(key)
        while len(self._preview_cache) > _MAX_PREVIEW_CACHE:
            self._preview_cache.popitem(last=False)

    def forget(self, key: str) -> None:
        """Drop every decoded image of a photo that left the list."""
        self._preview_cache.pop(key, None)
        if key == self._preview_decoding:
            self._preview_dropped = True
        if key == self._preview_key:
            self._preview_key = None
        if self._viewer_cache is not None and self._viewer_cache[0] == key:
            self._viewer_cache = None
        if key == self._viewer_wanted:
            self._viewer_wanted = None
        if key == self._viewer_building:
            # The late sheet is of a file that may change before it is added back: drop it.
            self._viewer_building = None

    def forget_all(self) -> None:
        """Drop every decoded image, for a list that was cleared."""
        self._preview_cache.clear()
        self._viewer_cache = None
        self._viewer_wanted = None
        self._viewer_building = None
        self._preview_key = None
        self._preview_next = None
        self._preview_dropped = self._preview_decoding is not None

    def _open_viewer(self) -> None:
        """Open the photo on show in a window of its own, big enough to zoom into."""
        self.used.emit("viewer")
        item = self._item
        if item is None:
            return
        key = str(item.path)
        if is_video(item.path) and not (self._viewer_cache and self._viewer_cache[0] == key):
            self._build_video_viewer(item.path)
            return
        # Decoding a RAW file at _VIEWER_MAX takes about a second, which is short enough to just
        # wait through and long enough that the window must say it is working.
        with busy_cursor():
            pixmap = self._viewer_pixmap(item)
        self._show_viewer(item, pixmap)

    def _show_viewer(self, item: PhotoItem, pixmap: QPixmap | None) -> None:
        """Open *pixmap* of *item* in the viewer window, or say that it cannot be viewed."""
        if pixmap is None or pixmap.isNull():
            self.status.emit(_("That photo cannot be opened for viewing."))
            return
        window = self.window()
        viewer = ImageViewerDialog(window, item.path, pixmap)
        try:
            viewer.resize(window.size())
            viewer.exec()
        finally:
            viewer.deleteLater()

    def _forget_viewer_wish(self, item: PhotoItem | None) -> None:
        """Drop a viewer asked for on another video: back on it later, it must not pop up."""
        if item is None or str(item.path) != self._viewer_wanted:
            self._viewer_wanted = None

    def _build_video_viewer(self, path: Path) -> None:
        """Build *path*'s sheet at viewer size on a thread; the viewer opens when it is done."""
        self._viewer_wanted = str(path)
        self.status.emit(_("Building the contact sheet to view..."))
        if self._viewer_job.running:
            return
        self._viewer_building = str(path)
        worker = ThumbnailWorker([path], max_size=_VIEWER_MAX, sheet_frames=self._video_frames())
        worker.ready.connect(self._on_viewer_ready)
        worker.finished.connect(self._on_viewer_finished)
        self._viewer_job.start(worker, quit_when_done=True)

    def _on_viewer_ready(self, path: str, data: bytes) -> None:
        """Keep the sheet built for the viewer, unless its video left the list meanwhile."""
        if path != self._viewer_building:
            return
        pixmap = QPixmap()
        pixmap.loadFromData(data)
        if not pixmap.isNull():
            self._viewer_cache = (path, pixmap)

    def _on_viewer_finished(self) -> None:
        """Open the viewer on the video still on show, or build the one asked for meanwhile."""
        self._release_viewer_job()
        built, self._viewer_building = self._viewer_building, None
        wanted, self._viewer_wanted = self._viewer_wanted, None
        item = self._item
        if wanted is None or item is None or str(item.path) != wanted:
            return
        if self._viewer_cache is not None and self._viewer_cache[0] == wanted:
            self._show_viewer(item, self._viewer_cache[1])
        elif built != wanted:
            self._build_video_viewer(item.path)
        else:
            # The build failed, and the log says why: the preview on screen is good enough to look
            # at. Only a decoded one, though: decoding it here would freeze the window again.
            self._show_viewer(item, self._preview_cache.get(wanted))

    def _release_viewer_job(self) -> None:
        """Let go of the viewer's build: it only reads, so a late result can be dropped."""
        if self._viewer_job.worker is not None:
            self._viewer_job.worker.stop()
        self._viewer_job.release(
            timeout_ms=_PREVIEW_STOP_TIMEOUT_MS,
            detached_event="gui_viewer_stop_detached",
            level="DEBUG",
        )

    def _viewer_pixmap(self, item: PhotoItem) -> QPixmap | None:
        """
        Decode *item* at viewer resolution, reusing the last one and falling back to the preview.

        A failure here is not worth an error dialog: the small preview is already on screen and good
        enough to look at, so the viewer opens on that rather than on nothing.
        """
        key = str(item.path)
        if self._viewer_cache is not None and self._viewer_cache[0] == key:
            return self._viewer_cache[1]
        try:
            data = preview_jpeg(
                item.path,
                max_size=_VIEWER_MAX,
                sheet_frames=self._video_frames(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("gui_viewer_decode_failed", file=item.path.name, error=str(exc))
            return self._preview_pixmap(item)
        pixmap = QPixmap()
        if not pixmap.loadFromData(data):
            logger.warning("gui_viewer_undecodable", file=item.path.name)
            return self._preview_pixmap(item)
        self._viewer_cache = (key, pixmap)
        return pixmap


def _typed_text(box: QPlainTextEdit) -> str:
    """
    Return the text of an editable *box*, no-break spaces included.

    Not toPlainText: it turns each one into a plain space, so a French caption ("Paris : la tour")
    read as edited once it was viewed, and the next save took them out of the file.
    """
    return normalized_text(box.document().toRawText())


def _plain_label(*, object_name: str, tip: str) -> QLabel:
    """
    Build a plain-text header note styled by *object_name* with tooltip *tip*.

    *tip* comes in translated: a string passed through as a variable is invisible to the catalog
    extraction, which only sees literals inside ``tooltip(...)`` and ``_(...)``.
    """
    label = QLabel("")
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName(object_name)
    label.setToolTip(tip)
    return label


def _section_label(text: str) -> QLabel:
    """Build the bold heading over one column of the pane."""
    label = QLabel(text)
    label.setObjectName("section")
    return label


def _source_note() -> QLabel:
    """Build the dimmed line under an Existing field that says where its value came from."""
    label = hint_label("")
    label.setToolTip(
        tooltip(
            "Which file this value came from. A sidecar wins, so a value left in the photo is "
            "named rather than hidden: only a save to the photo itself replaces it.",
        ),
    )
    return label
