# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The main window, laid out along the add -> generate -> review -> save workflow.

It owns the photo list and wires the widgets, the dialogs, and the background workers together.
"""

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from PySide6.QtCore import Qt, QUrl

# QCloseEvent, QDragEnterEvent and QDropEvent are used only in annotations, but they are imported
# here at runtime on purpose: see the note above closeEvent. Moving them into the TYPE_CHECKING
# block below reopens a PySide crash.
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from photo_tagger import __version__, telemetry
from photo_tagger.atomic import write_text_atomic
from photo_tagger.config_file import load_config
from photo_tagger.errors import ConfigFileError
from photo_tagger.gui.common import (
    CONFIG_SAVE_ERROR_TITLE,
    DEFAULT_CACHE_FILE,
    DOCS_URL,
    LOG_FOLDER,
    PICK_A_FIELD,
    VIEW_LIST,
    VIEW_TREE,
    config_target,
    show_warning,
)
from photo_tagger.gui.connection import ConnectionBar
from photo_tagger.gui.copyright import CopyrightDialog
from photo_tagger.gui.keyword_rules import KeywordRulesDialog
from photo_tagger.gui.library_panel import LibraryPanel
from photo_tagger.gui.pacing import PacingDialog
from photo_tagger.gui.review_controller import ReviewController
from photo_tagger.gui.run_bar import RunBar
from photo_tagger.gui.run_coordinator import RunCoordinator
from photo_tagger.gui.save_options import SaveOptionsMenu
from photo_tagger.gui.settings_menu import SettingsMenu
from photo_tagger.gui.style import app_icon
from photo_tagger.gui.telemetry_reporter import GuiTelemetryReporter, TelemetryHooks
from photo_tagger.gui.undo_dialog import UndoDialog
from photo_tagger.gui.vocabulary_builder import VocabularyBuilderDialog
from photo_tagger.gui.watch_controller import WatchController
from photo_tagger.gui.widgets import InputWatcher
from photo_tagger.gui_state.connection import url_carries_credentials
from photo_tagger.gui_state.copyright import capture_year
from photo_tagger.gui_state.items import (
    PENDING,
    READY,
    PhotoItem,
    hold_edits_after_undo,
    mark_for_reread,
    unsaved_count,
)
from photo_tagger.gui_state.runs import (
    search_summary,
    status_summary,
)
from photo_tagger.gui_state.saving import (
    SaveOptions,
    load_sidecar_overrides,
)
from photo_tagger.gui_state.settings_file import (
    GuiConfigValues,
    config_toml_text,
    merged_config_text,
)
from photo_tagger.gui_state.text import tooltip
from photo_tagger.gui_state.usage import (
    TRIGGER_WATCH,
    GuiUsage,
)
from photo_tagger.i18n import _, gettext_noop
from photo_tagger.pacing import SECONDS_PER_MINUTE
from photo_tagger.settings import load_defaults, to_pacing_plan


if TYPE_CHECKING:
    # Annotation-only on Python 3.14 (lazy), so no runtime import is needed.

    from photo_tagger.fields import ExtraFields
    from photo_tagger.gui.detail_pane import DetailPane
    from photo_tagger.gui.folder_grid import FolderGrid
    from photo_tagger.gui.photo_tree import PhotoTree
    from photo_tagger.settings import Defaults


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

# Edge of the small drawn icons in the row above the photo list, in pixels.
_TOOLBAR_ICON = 14

# How long the search box waits after a keystroke before it re-filters the list. Long enough that
# typing a word rebuilds the tree once rather than once per letter, short enough to feel live.
_SEARCH_DEBOUNCE_MS = 150
# A run changes the status of many photos in a row: the grid's filter is applied once after them.
_GRID_REFILTER_DELAY_MS = 200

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

# How long a closing window waits for the read of the photo just opened before it lets it go.
_OPEN_READ_STOP_TIMEOUT_MS = 250


class MainWindow(QMainWindow):
    """
    The main window, laid out along the add -> generate -> review -> save workflow.

    A one-row header picks the provider and model (URL/key live in a Connection dialog), the left
    panel holds the checkable file tree with its add/select controls, the right pane reviews one
    photo (or a folder grid), and the bottom bar carries the batch actions with a progress bar.

    Each of those parts, and each dialog, is a class of its own. What stays here is what they share:
    the photos, what the right pane has open, the generate-then-save chain that the folder watch
    feeds, and the telemetry the window reports.
    """

    def __init__(
        self,
        *,
        raw_config: dict[str, Any] | None = None,
        defaults: Defaults | None = None,
    ) -> None:
        """Build the widgets, enable drag-and-drop, and wire the actions."""
        super().__init__()
        # One disk read serves both views of the config: the Defaults dataclasses and the raw
        # dict (for keys whose CLI-oriented defaults the GUI overrides, like extensions).
        self._raw_config = load_config() if raw_config is None else raw_config
        self._defaults = load_defaults(self._raw_config) if defaults is None else defaults
        self._items: dict[str, PhotoItem] = {}
        self._init_worker_state()
        self._closing = False
        self._focus_watched = False
        # What this window does, for its telemetry: runs, saves, features, busy and idle time.
        self._usage = GuiUsage(time.monotonic())
        # The size the model sees, from [inference] jpeg_dimensions. The window used to hardcode
        # its preview size here, which silently ignored the configured value and gave CLI and GUI
        # runs different answers (and separate cache namespaces) for the same photo.
        self._model_image_size = self._defaults.inference.jpeg_dimensions
        self._init_keyword_rules()
        # Built before the dialogs: the Keyword Rules dialog reads the metadata language from it.
        self._settings_menu = SettingsMenu(
            self,
            raw_config=self._raw_config,
            defaults=self._defaults,
            # The GUI cache lives next to the GUI logs unless the config names a cache_file.
            cache_file=self._defaults.artifacts.cache_file or DEFAULT_CACHE_FILE,
        )

        self.setWindowTitle(f"Photo Tagger {__version__}")
        self.setWindowIcon(app_icon())
        self.resize(1180, 760)
        self.setAcceptDrops(True)
        # Built before the panes: both Save buttons (detail pane and bottom bar) attach it.
        self._save_options_menu = SaveOptionsMenu(
            self,
            self._defaults.output,
            sidecar_overrides=self._sidecar_overrides,
        )
        self._save_options_menu.changed.connect(self._on_save_options_changed)
        # Same here, for the one action both Generate buttons offer in their arrow menus.
        self._autosave_action = self._build_autosave_action()

        self._build_central()
        self._build_dialogs()
        self._telemetry = GuiTelemetryReporter(
            self,
            usage=self._usage,
            raw_config=self._raw_config,
            defaults=self._defaults,
            items=self._items,
            hooks=TelemetryHooks(
                connection=self._connection_bar.connection,
                config_values=self._current_config_values,
                telemetry_choice=self._settings_menu.telemetry_choice,
                telemetry_consent=self._settings_menu.consent,
                turn_telemetry_off=self._settings_menu.turn_telemetry_off,
                output_language=lambda: self._settings_menu.output_language,
                uses_cache=lambda: self._settings_menu.uses_cache,
                model_image_size=lambda: self._model_image_size,
                vocabulary_terms=lambda: (
                    len(self._keyword_rules_dialog.vocabulary.terms)
                    if self._keyword_rules_dialog.vocabulary
                    else 0
                ),
                copyright_fields=lambda: self._copyright_dialog.fields,
                watch_settings=lambda: self._watch.settings,
                sidecar_overrides_count=lambda: len(self._sidecar_overrides),
                wants_chained_save=self._runs.wants_chained_save,
                flat_list=self._library.flat_list,
            ),
        )
        self._build_menus()
        self._refresh_save_tooltips()
        self.show_empty()
        self._watch_activity()

    def _build_central(self) -> None:
        """Lay the window out: the connection row, the list beside the review pane, the run bar."""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        self._connection_bar: ConnectionBar = ConnectionBar(self, self._defaults.provider)
        layout.addWidget(self._connection_bar)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self._library: LibraryPanel = LibraryPanel(self, self)
        # The two parts of the panel the window wires to the right pane and the runs.
        self._tree = self._library.tree
        self._scan = self._library.scan
        splitter.addWidget(self._library)
        self._review: ReviewController = ReviewController(self, self)
        # The two pages of the right pane the window wires to the menus and the runs.
        self._detail = self._review.detail
        self._folder_grid = self._review.folder_grid
        self._tree.currentItemChanged.connect(self._review.on_current_changed)
        splitter.addWidget(self._review)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        # Start with the left pane wide enough for all four tree columns.
        splitter.setSizes([500, 680])
        layout.addWidget(splitter, stretch=1)
        layout.addWidget(self._build_run_bar())
        # Connected once the bottom bar exists, since the status line lives there.
        self._connection_bar.status.connect(self._status.setText)
        self._connection_bar.used.connect(self._count)
        self._folder_grid.status.connect(self._status.setText)
        self._detail.status.connect(self._status.setText)
        self._scan.status.connect(self._status.setText)
        self._runs.status.connect(self._status.setText)
        self._library.status.connect(self._status.setText)
        self._review.status.connect(self._status.setText)
        self._review.used.connect(self._count)
        self._library.used.connect(self._count)
        self._runs.used.connect(self._count)

    def _build_dialogs(self) -> None:
        """
        Build the dialogs the menus open, once each.

        Called after the panes, because these read the header and folder-scan widgets when they
        open. They are kept alive for the window's lifetime rather than rebuilt per use, so what was
        typed in one is still there the next time it opens.
        """
        self._keyword_rules_dialog = self._build_keyword_rules_dialog()
        self._copyright_dialog: CopyrightDialog = CopyrightDialog(
            self,
            self._defaults.output,
            preview_year=self._preview_year,
        )
        self._copyright_dialog.changed.connect(self._on_copyright_changed)
        self._on_copyright_changed()
        # How hard a run may push the machine, from the config file's [pacing] table.
        self._pacing_dialog = PacingDialog(self, to_pacing_plan(self._defaults.pacing))
        self._builder_dialog = VocabularyBuilderDialog(
            self,
            photo_paths=self._library.item_paths,
            connection=self._connection_bar.connection,
            output_language=lambda: self._settings_menu.output_language,
            retries=self._runs.retries(),
        )
        self._builder_dialog.status.connect(self._status.setText)
        self._builder_dialog.used.connect(self._count)
        self._builder_dialog.use_vocabulary.connect(self._keyword_rules_dialog.load_vocabulary)
        self._undo_dialog = UndoDialog(self, busy=self._runs.busy)
        self._undo_dialog.status.connect(self._status.setText)
        self._undo_dialog.used.connect(self._count)
        self._undo_dialog.undone.connect(self._on_undone)
        self._undo_dialog.idle.connect(self._on_undo_idle)
        self._watch: WatchController = WatchController(
            self,
            recursive=self._library.recursive.isChecked(),
            extensions=lambda: self._library.extensions.text().strip(),
            add_photos=self._library.add_inputs,
            photo=self._items.get,
            # Looked up on each call, so a test that patches _busy on the window reaches here too.
            busy=lambda: self._runs.busy(),  # noqa: PLW0108 - a bound method would pin the original.
            closing=lambda: self._closing,
            pacing_plan=lambda: self._pacing_dialog.plan,
        )
        self._watch.status.connect(self._status.setText)
        self._watch.used.connect(self._count)
        self._watch.generate_requested.connect(
            lambda items: self._runs.run_generation(items, trigger=TRIGGER_WATCH),
        )

    def _init_worker_state(self) -> None:
        """
        Seed the handles for the background jobs the window runs itself.

        The runs (generation, saving, harmonization) belong to the RunCoordinator, the scan to its
        ScanController, the watcher to its WatchController, and the vocabulary build to its dialog.
        """
        self._runs = RunCoordinator(self, self)

    def _init_keyword_rules(self) -> None:
        """
        Seed the settings that decide which keywords a run ends up writing.

        The vocabulary and the session gap live in the Keyword Rules dialog; this records the rest
        of what was configured.
        """
        output = self._defaults.output
        self._sidecar_overrides, overrides_error = load_sidecar_overrides(output.sidecar_overrides)
        if overrides_error:
            # A config the CLI would refuse must not take the window down with it.
            logger.warning("gui_sidecar_overrides_unusable", error=overrides_error)

    # --- what the window's parts read off it (see RunHost) ---------------------------------------

    @property
    def items(self) -> dict[str, PhotoItem]:
        """Return `_items`, for the window's parts."""
        return self._items

    @property
    def current(self) -> PhotoItem | None:
        """Return the photo the right pane has open, if any."""
        return self._review.current

    @property
    def usage(self) -> GuiUsage:
        """Return `_usage`, for the window's parts."""
        return self._usage

    @property
    def run_bar(self) -> RunBar:
        """Return `_run_bar`, for the window's parts."""
        return self._run_bar

    @property
    def detail(self) -> DetailPane:
        """Return `_detail`, for the window's parts."""
        return self._detail

    @property
    def tree(self) -> PhotoTree:
        """Return `_tree`, for the window's parts."""
        return self._tree

    @property
    def connection_bar(self) -> ConnectionBar:
        """Return `_connection_bar`, for the window's parts."""
        return self._connection_bar

    @property
    def settings_menu(self) -> SettingsMenu:
        """Return `_settings_menu`, for the window's parts."""
        return self._settings_menu

    @property
    def keyword_rules_dialog(self) -> KeywordRulesDialog:
        """Return `_keyword_rules_dialog`, for the window's parts."""
        return self._keyword_rules_dialog

    @property
    def pacing_dialog(self) -> PacingDialog:
        """Return `_pacing_dialog`, for the window's parts."""
        return self._pacing_dialog

    @property
    def watch(self) -> WatchController:
        """Return `_watch`, for the window's parts."""
        return self._watch

    @property
    def undo_dialog(self) -> UndoDialog:
        """Return `_undo_dialog`, for the window's parts."""
        return self._undo_dialog

    @property
    def test_action(self) -> QAction:
        """Return `_test_action`, for the window's parts."""
        return self._test_action

    @property
    def harmonize_action(self) -> QAction:
        """Return `_harmonize_action`, for the window's parts."""
        return self._harmonize_action

    @property
    def autosave_action(self) -> QAction:
        """Return `_autosave_action`, for the window's parts."""
        return self._autosave_action

    @property
    def defaults(self) -> Defaults:
        """Return `_defaults`, for the window's parts."""
        return self._defaults

    @property
    def raw_config(self) -> dict[str, Any]:
        """Return `_raw_config`, for the window's parts."""
        return self._raw_config

    @property
    def model_image_size(self) -> int:
        """Return `_model_image_size`, for the window's parts."""
        return self._model_image_size

    @property
    def closing(self) -> bool:
        """Return `_closing`, for the window's parts."""
        return self._closing

    @property
    def folder_grid(self) -> FolderGrid:
        """Return `_folder_grid`, for the window's parts."""
        return self._folder_grid

    @property
    def save_options_menu(self) -> SaveOptionsMenu:
        """Return `_save_options_menu`, for the window's parts."""
        return self._save_options_menu

    @property
    def library(self) -> LibraryPanel:
        """Return the photo list panel: the list, the search, the selection, and the scan."""
        return self._library

    @property
    def runs(self) -> RunCoordinator:
        """Return the runs of the window: generate, the passes, harmonize, and the saves."""
        return self._runs

    @property
    def review(self) -> ReviewController:
        """Return the right-hand pane: what is open, the grid, the detail pane, the history."""
        return self._review

    def copyright_fields(self) -> ExtraFields | None:
        """Return the copyright fields in force, or None while a template is half typed."""
        return self._copyright_dialog.fields

    def commit_current(self) -> None:
        """Fold the open photo's visible edits into its state (see ReviewController)."""
        self._review.commit_current()

    def refresh_status_cell(self, item: PhotoItem) -> None:
        """Repaint *item*'s state in the list and the grid (see ReviewController)."""
        self._review.refresh_status_cell(item)

    def show_empty(self) -> None:
        """Show the idle page in the right pane (see ReviewController)."""
        self._review.show_empty()

    def after_tree_rebuilt(self) -> None:
        """Mend what a rebuild of the list touched (see ReviewController)."""
        self._review.after_tree_rebuilt()

    def refilter_grid_now(self) -> None:
        """Apply the grid's filter at once (see ReviewController)."""
        self._review.refilter_grid_now()

    def refresh_grid_after_removal(self) -> None:
        """Rebuild a visible grid, or close it once its folder emptied (see ReviewController)."""
        self._review.refresh_grid_after_removal()

    def status_text(self) -> str:
        """Return what the status line says now."""
        return self._status.text()

    # --- menus: File, Go, Tools, and Help, and the Settings menu's requests -----------------------

    def _build_menus(self) -> None:
        """Build the menu bar: File actions, the Tools jobs, the Settings toggles, and Help."""
        menubar = self.menuBar()

        # Kept on self: QAction.menu() hands out a transient wrapper that shiboken may delete,
        # so tests (and future code) need a stable reference to the menu itself.
        file_menu = self._file_menu = menubar.addMenu(_("File"))
        file_menu.addAction(_("Add Photos..."), self._library.choose_files)
        file_menu.addAction(_("Add Folder..."), self._library.choose_folder)
        file_menu.addSeparator()
        export_action = file_menu.addAction(_("Export CSV Report..."), self._library.export_csv)
        export_action.setToolTip(
            tooltip(
                "Save a CSV report of every photo: generated and existing metadata, EXIF, and "
                "token usage.",
            ),
        )
        file_menu.addSeparator()
        file_menu.addAction(_("Clear List"), self._library.clear)
        file_menu.addSeparator()
        quit_action = file_menu.addAction(_("Quit"), self.close)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.setMenuRole(QAction.MenuRole.QuitRole)

        self._build_go_menu(menubar)
        self._build_tools_menu(menubar)
        menubar.addMenu(self._settings_menu)
        self._wire_settings_menu()

        help_menu = self._help_menu = menubar.addMenu(_("Help"))
        help_menu.addAction(_("Documentation"), self._open_docs)
        help_menu.addSeparator()
        # Held back during a run, with the Test button: a second model request beside the run's
        # competes for a local server, and its modal answer covers the window mid-run.
        self._test_action = help_menu.addAction(
            _("Test Connection"),
            self._connection_bar.test_connection,
        )
        help_menu.addAction(_("Open Logs"), self._open_logs)
        help_menu.addSeparator()
        about_action = help_menu.addAction(_("About Photo Tagger"), self._show_about)
        about_action.setMenuRole(QAction.MenuRole.AboutRole)

    def _open_docs(self) -> None:
        """Open the online documentation, counting the visit."""
        self._count("docs")
        QDesktopServices.openUrl(QUrl(DOCS_URL))

    def _build_go_menu(self, menubar: QMenuBar) -> None:
        """
        Build the Go menu: the Back/Forward trail plus the jump up to the enclosing folder.

        The actions themselves were built in ``_init_navigation`` and are already on the nav row
        above the pane; adding them to a menu is what arms their keyboard shortcuts.
        """
        menu = self._go_menu = menubar.addMenu(_("Go"))
        menu.setToolTipsVisible(True)
        menu.addAction(self._review.back_action)
        menu.addAction(self._review.forward_action)
        menu.addSeparator()
        self._review.up_action.setToolTip(
            tooltip("Show the thumbnail grid of the folder holding the open photo."),
        )
        menu.addAction(self._review.up_action)

    def _build_tools_menu(self, menubar: QMenuBar) -> None:
        """Build the Tools menu: the jobs that act on a whole library rather than one photo."""
        menu = self._tools_menu = menubar.addMenu(_("Tools"))
        menu.setToolTipsVisible(True)

        build = menu.addAction(_("Build Vocabulary..."), self._show_vocabulary_builder)
        build.setToolTip(
            tooltip(
                "Write a keyword file out of the keywords your photos already carry, which is what "
                "the strict vocabulary needs to enforce.",
            ),
        )
        self._harmonize_action = menu.addAction(_("Harmonize Shoots Now"), self._runs.harmonize_now)
        self._harmonize_action.setToolTip(
            tooltip(
                "Make the keywords of each shoot agree with each other: the spelling and the "
                "hierarchy most of the shoot used win for all of it. Runs automatically after "
                "every generation once a session gap is set (Settings > Keyword Rules).",
            ),
        )
        menu.addSeparator()
        menu.addAction(self._watch.action)
        menu.addSeparator()
        undo = menu.addAction(_("Undo Writes..."), self._show_undo_dialog)
        undo.setToolTip(
            tooltip(
                "Put back what a recorded run wrote: sidecars it created are deleted, files it "
                "overwrote are restored from the ExifTool backup. Covers CLI runs too.",
            ),
        )

    def _wire_settings_menu(self) -> None:
        """Answer the Settings menu's requests: its dialogs, the config file, a new language."""
        menu = self._settings_menu
        menu.used.connect(self._count)
        menu.status.connect(self._status.setText)
        menu.output_language_changed.connect(self._on_output_language_changed)
        menu.keyword_rules_requested.connect(self._show_keyword_rules)
        menu.copyright_requested.connect(self._show_copyright)
        menu.pacing_requested.connect(self._show_pacing)
        menu.save_defaults_requested.connect(self._save_config)
        menu.edit_config_requested.connect(self._edit_config)

    def _on_output_language_changed(self, _language: str) -> None:
        """Rebuild the vocabulary for a new metadata language."""
        rules = self._keyword_rules_dialog
        if rules.vocabulary_path is not None:
            # The language decides whether plurals fold onto their singular, and that shapes the
            # vocabulary's lookup index, so it has to be built again for the new one.
            rules.load_vocabulary(rules.vocabulary_path, announce=False)

    def _current_config_values(self) -> GuiConfigValues:
        """Collect the GUI's current choices that persist to the config file (never the API key)."""
        connection = self._connection_bar.connection()
        pacing = self._pacing_dialog.plan
        return GuiConfigValues(
            provider_name=connection.provider,
            model_name=connection.model,
            api_base_url=connection.api_base_url,
            extensions=self._library.extensions.text().strip(),
            recursive=self._library.recursive.isChecked(),
            **self._save_options_menu.config_values(),
            **self._settings_menu.config_values(),
            vocabulary=self._keyword_rules_dialog.vocabulary_path,
            vocabulary_strict=self._keyword_rules_dialog.strict,
            session_gap_minutes=self._keyword_rules_dialog.session_gap,
            **self._copyright_dialog.config_values(),
            save_after_generating=self._autosave_action.isChecked(),
            duty=pacing.duty_percent,
            battery_floor=pacing.battery_floor,
            battery_resume=pacing.battery_resume,
            work_minutes=pacing.work_seconds / SECONDS_PER_MINUTE,
            max_pause_minutes=pacing.max_pause_seconds / SECONDS_PER_MINUTE,
        )

    def _save_config(self) -> None:
        """
        Persist the GUI's current choices into the config file.

        An existing file is merged, not replaced: only the GUI-managed keys change, and comments,
        ordering, and every other setting survive. A missing file is created from a template.
        """
        self._count("save_defaults")
        if self._copyright_dialog.fields is None:
            # The CLI checks the templates when it starts, so a broken one saved here would stop
            # every later run, a scheduled watch included.
            show_warning(
                self,
                _(CONFIG_SAVE_ERROR_TITLE),
                _(
                    "Settings > Copyright holds a template with an error, so nothing was saved. "
                    "Fix it there first.",
                ),
            )
            return
        target = config_target()
        values = self._current_config_values()
        if url_carries_credentials(values.api_base_url) and not self._confirm_secret_in(target):
            self._status.setText(_("Nothing was saved."))
            return
        try:
            if target.exists():
                text = merged_config_text(
                    target.read_text(encoding="utf-8"),
                    values,
                    config_folder=target.parent.absolute(),
                )
                note = _("Updated {target} (other settings and comments preserved).")
            else:
                text = config_toml_text(values)
                note = _("Saved defaults to {target}.")
            write_text_atomic(target, text, follow_symlink=True)
        except (OSError, ConfigFileError) as exc:
            # ConfigFileError: the file on disk is not TOML we can rewrite in place. Reporting it
            # is the whole point of the dialog; letting it out of a Qt slot crashed the window.
            show_warning(self, _(CONFIG_SAVE_ERROR_TITLE), str(exc))
            return
        self._status.setText(note.format(target=target))

    def _confirm_secret_in(self, target: Path) -> bool:
        """Ask before a base URL that holds a secret goes into the config file as plain text."""
        reply = QMessageBox.question(
            self,
            _("Save a password in the configuration file?"),
            _(
                "The base URL holds a user name, a password, or a key. Saved, it is plain text in "
                "{target}, and anyone who can read that file can read it. Save anyway?",
            ).format(target=target),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _edit_config(self) -> None:
        """Open the config file in the user's editor, creating it first if it does not exist."""
        self._count("edit_config")
        target = config_target()
        if not target.exists():
            self._save_config()
        if target.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _show_about(self) -> None:
        """Show a small About dialog with the version and project link."""
        self._count("about")
        QMessageBox.about(
            self,
            _("About Photo Tagger"),
            f"<b>Photo Tagger {__version__}</b><br><br>"
            + _("Describe photos and add keywords with a vision-language model.")
            + "<br><br>"
            '<a href="https://github.com/jbsilva/photo-tagger">github.com/jbsilva/photo-tagger</a>',
        )

    def _open_logs(self) -> None:
        """Reveal the log folder in the OS file browser so the user can read the run logs."""
        self._count("open_logs")
        LOG_FOLDER.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_FOLDER)))

    # --- the photo list: its panel, the search, the view, and bulk selection ----------------------

    def update_status(self) -> None:
        """Write the photo counts to the status line, and offer Retry when something failed."""
        if self._items:
            summary = status_summary(self._items.values())
            if self._library.search.text().strip():
                shown = search_summary(self._tree.shown_count(), len(self._items))
                summary = f"{shown} · {summary}"
            self._status.setText(summary)
        # Retry only makes sense when something actually failed, and no run (or chain) holds the
        # window: a click in the pause before an extra pass would be ignored.
        if not self._runs.busy():
            self._run_bar.retry_button.setEnabled(self._runs.has_failures())

    # --- right-click menus, in the list and in the grid -------------------------------------------

    # --- adding, removing, and unchecking photos --------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt override.
        """Accept a drag that carries file/folder URLs."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt override.
        """Expand dropped files/folders and add the resulting photos to the tree."""
        self._count("drop")
        dropped = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.toLocalFile()]
        if dropped:
            self._library.add_inputs(dropped)

    # --- background metadata scan (the Tagged column) ---------------------------------------------

    # --- the right-hand pane: what is open, the folder grid, and the detail pane ------------------

    # --- back, forward, and up --------------------------------------------------------------------

    # --- what a save writes, and the dialogs the menus open ---------------------------------------

    def _on_save_options_changed(self) -> None:
        """Follow a Save Options toggle into everything that describes or previews a save."""
        self._count("save_options")
        self._refresh_save_tooltips()
        self._detail.refresh_derived()
        self._detail.refresh_planned_copyright()

    def _save_options_summary(self) -> str:
        """Describe what a save currently writes, for the Save and Generate buttons' tooltips."""
        return self._save_options_menu.summary(writes_copyright=self._writes_copyright())

    def _writes_copyright(self) -> bool:
        """Report whether a save stamps a copyright: one is set, and Write Copyright is on."""
        return self._save_options_menu.write_copyright.isChecked() and self._copyright_dialog.usable

    def _refresh_save_tooltips(self) -> None:
        """Keep both Save buttons' tooltips describing the currently chosen options."""
        summary = _("Currently writes {options}.").format(options=self._save_options_summary())
        self._detail.save_button.setToolTip(
            tooltip(
                "Write this photo. {summary} Change what is written with the arrow.",
                summary=summary,
            ),
        )
        self._run_bar.save_button.setToolTip(
            tooltip(
                "Write the checked photos that have a generated proposal. With a copyright set, "
                "also stamp it on the other checked photos, leaving their text alone. {summary} "
                "Change what is written with the arrow.",
                summary=summary,
            ),
        )
        self._refresh_generate_labels()

    def _build_autosave_action(self) -> QAction:
        """
        Build the toggle that lets a finished generation write its own photos.

        Off by default: the window is built around reviewing before writing. Turning it on is what
        an overnight batch needs, where waiting for a run to end just to press Save defeats the
        point of leaving the machine alone.
        """
        action = QAction(_("Save After Generating"), self)
        action.setCheckable(True)
        action.setChecked(bool(self._raw_config.get("gui", {}).get("save_after_generating")))
        action.setToolTip(
            tooltip(
                "Write every photo a run generates as soon as the run finishes, without "
                "reviewing them. It is the same write the Save buttons make: Save Options, just "
                "below, decides what goes onto the file, and Cancel stops it. First the run has "
                "one more go at the photos that failed and at the ones whose text came back in "
                "two writing systems, since a second answer usually settles both.",
            ),
        )
        action.toggled.connect(self._on_autosave_toggled)
        return action

    def _on_autosave_toggled(self, enabled: bool) -> None:  # noqa: FBT001 - Qt toggled(bool) slot.
        """Follow the toggle: the buttons now promise a write, and must be able to make one."""
        self._count("autosave")
        self._refresh_generate_labels()
        if enabled and not self.write_fields_chosen():
            self._status.setText(_(PICK_A_FIELD))

    def _refresh_generate_labels(self) -> None:
        """Keep both Generate buttons saying whether the run writes when it is done, and what."""
        if not self._autosave_action.isChecked():
            self._run_bar.generate_button.setText(_("Generate Selected"))
            self._run_bar.generate_button.setToolTip(
                tooltip("Run the model on the checked photos."),
            )
            self._detail.generate_button.setText(_("Generate This Photo"))
            self._detail.generate_button.setToolTip(
                tooltip(
                    "Run the model on just this photo, regardless of which photos are checked.",
                ),
            )
            return
        summary = _("Currently writes {options}.").format(options=self._save_options_summary())
        self._run_bar.generate_button.setText(_("Generate and Save Selected"))
        self._run_bar.generate_button.setToolTip(
            tooltip(
                "Run the model on the checked photos, then write them with no review, exactly as "
                "Save Selected would. {summary} Change that under Save Options, in this button's "
                "menu.",
                summary=summary,
            ),
        )
        self._detail.generate_button.setText(_("Generate and Save This Photo"))
        self._detail.generate_button.setToolTip(
            tooltip(
                "Run the model on just this photo, then write it with no review, exactly as Save "
                "This Photo would. {summary} Change that under Save Options, in this button's "
                "menu.",
                summary=summary,
            ),
        )

    def save_options(self) -> SaveOptions:
        """Snapshot the save toggles, so a background write never has to read a widget."""
        return self._save_options_menu.options(
            copyright_fields=self._copyright_dialog.fields,
            verbatim=self.verbatim_spellings(),
        )

    def verbatim_spellings(self) -> dict[str, str] | None:
        """
        Return the vocabulary's own spelling of every term, or None when there is no vocabulary.

        A save merges keywords through the same step the CLI does, which title-cases anything fully
        lower case. A catalog that writes "gegenlicht" means it, so its spellings are handed over
        untouched; without this the window would write the near-duplicate the vocabulary prevents.
        """
        vocabulary = self._keyword_rules_dialog.vocabulary
        return vocabulary.exact if vocabulary else None

    def write_fields_chosen(self) -> bool:
        """Report whether a save would write anything: a picked field, or the copyright block."""
        return self.save_options().writes_anything

    def _build_keyword_rules_dialog(self) -> KeywordRulesDialog:
        """Build the Keyword Rules dialog and put the configured vocabulary file in force."""
        dialog = KeywordRulesDialog(
            self,
            self._defaults.output,
            output_language=lambda: self._settings_menu.output_language,
        )
        dialog.status.connect(self._status.setText)
        dialog.used.connect(self._count)
        dialog.build_requested.connect(self._show_vocabulary_builder)
        # Read once the status bar exists: it is disk IO, and a refused file needs reporting.
        dialog.load_vocabulary(dialog.vocabulary_path, announce=False)
        return dialog

    def _show_keyword_rules(self) -> None:
        """Open the Keyword rules dialog on the values currently in force."""
        self._count("keyword_rules")
        self._keyword_rules_dialog.refresh()
        self._keyword_rules_dialog.exec()

    def _show_pacing(self) -> None:
        """Open the Pacing dialog; a run already in flight keeps the plan it started with."""
        self._count("pacing")
        self._pacing_dialog.exec()

    def _on_copyright_changed(self) -> None:
        """Follow an edit in the Copyright dialog: the toggle, the Save tooltips, the open photo."""
        self._save_options_menu.set_copyright_usable(usable=self._copyright_dialog.usable)
        self._refresh_save_tooltips()
        self._review.read_template_tags(self._copyright_dialog.fields)

    def _preview_year(self) -> int:
        """
        Return the year the preview stands for: the open photo's, else this one.

        A photo's capture date is already in hand once it has been opened, and showing the year of
        the photo on screen is what makes a wrong template obvious.
        """
        item = self._review.current
        year = capture_year(item.field_sources) if item is not None else None
        return year or datetime.now(tz=UTC).astimezone().year

    def _show_copyright(self) -> None:
        """Open the Copyright dialog, its preview refreshed for the photo on screen."""
        self._count("copyright")
        self._copyright_dialog.refresh()
        self._copyright_dialog.exec()

    def _show_vocabulary_builder(self) -> None:
        """Open the builder, naming the photo count it would read from."""
        self._builder_dialog.show_for(len(self._items))

    def _show_undo_dialog(self) -> None:
        """Open the undo dialog on a freshly-read list of recorded runs."""
        self._undo_dialog.show_runs()

    def _on_undone(self, images: list[str]) -> None:
        """Put the photos an undo reverted back into their pre-save state."""
        if self._closing:
            return
        # Start a fresh session journal after any undo so subsequent single saves never append
        # onto an already-reverted journal.
        self._runs.forget_session_journal()
        # Typing in the open photo is kept: committed now, it survives the reload below.
        self.commit_current()
        touched = False
        for key in images:
            item = self._items.get(key)
            if item is None:
                continue
            # What is on the file changed under us, so everything read from it is stale: the
            # proposal is still worth keeping, the file's own metadata is not.
            item.status = READY if item.has_proposal else PENDING
            if item.working_seeded and not item.has_proposal:
                # A hand edit this undo took off the file may be only in the window now: held as
                # an edit, and the next read keeps only the fields the file does not hold.
                hold_edits_after_undo(item)
            item.save_failed = False
            item.error = ""
            item.known_fields = None
            self._scan.reread(key)  # the file changed, so read it again
            mark_for_reread(item)
            item.metadata_unreadable = False
            self.refresh_status_cell(item)
            touched = True
        if not touched:
            return
        self._scan.start()
        if self._review.current is not None and str(self._review.current.path) in images:
            # Only a photo the undo changed needs its Existing column read again.
            self._review.show_item(self._review.current)

    def _on_undo_idle(self) -> None:
        """Give back what an undo held: the photo's buttons, Retry, and a queued watch batch."""
        if self._closing or self._runs.busy():
            return
        self._detail.refresh_buttons()
        # Not the whole status line: it holds the undo's own report.
        self._run_bar.retry_button.setEnabled(self._runs.has_failures())
        self._watch.take_queued()

    # --- saving -----------------------------------------------------------------------------------

    def _build_run_bar(self) -> RunBar:
        """Build the bar under the panes: the status line, then the batch generate and save."""
        bar = self._run_bar = RunBar(
            self,
            save_options_menu=self._save_options_menu,
            autosave_action=self._autosave_action,
        )
        # The window's one status line, which everything it has to say is written to.
        self._status = bar.status
        bar.generate_requested.connect(lambda use_cache: self._runs.generate(use_cache=use_cache))
        bar.save_requested.connect(self._runs.save_selected)
        bar.retry_requested.connect(self._runs.retry_failed)
        bar.cancel_requested.connect(self._runs.cancel)
        return bar

    # --- closing ----------------------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override.
        """
        Confirm discarding unsaved proposals, then stop any in-flight generation or save.

        Asking the workers to stop first means closing mid-run only waits for the photo currently in
        flight, not the whole batch. Waiting on the threads keeps a running QThread from being
        destroyed under it.

        The QCloseEvent annotation is why QtGui imports that class at runtime rather than under
        TYPE_CHECKING. PySide6 creates its wrapper types on first use, and nothing else in this
        window touches QCloseEvent, so the first close used to build it (and QEvent, its base) from
        inside this very callback. Shiboken's introduceWrapperType does not check whether that
        creation succeeded, so a failure there segfaults the process rather than raising: quitting
        an untouched window sometimes died before this method's body ran. Importing the class up
        front builds the type during a plain import instead, well away from event delivery. The
        drag-and-drop handlers below take the same precaution.
        """
        # The open photo's typing is only on the photo once committed.
        self.commit_current()
        if unsaved := unsaved_count(self._items.values()):
            reply = QMessageBox.question(
                self,
                _("Unsaved changes"),
                _("Some photos have proposals or edits that have not been saved. Close anyway?"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._closing = True
        # The application outlives the window: its focus signal, left connected, would call into
        # a window being destroyed, and the timers would fire into it.
        app = QApplication.instance()
        if isinstance(app, QApplication) and self._focus_watched:
            app.focusChanged.disconnect(self._touch)
            self._focus_watched = False
        self._library.search_timer.stop()
        self._runs.stop()
        self._run_bar.stop_clock()
        self._watch.stop_worker()
        self._review.stop()
        self._scan.stop()
        self._runs.shutdown()
        self._watch.teardown()
        self._builder_dialog.shutdown()
        # An undo in flight is writing photos back: closing must wait for it, or the QThread is
        # destroyed while it runs, which aborts the process.
        self._undo_dialog.shutdown()
        self._report_close(unsaved=unsaved)
        super().closeEvent(event)

    # --- telemetry --------------------------------------------------------------------------------

    def telemetry_choice(self) -> tuple[bool, bool]:
        """Return the live ``(enabled, opted_in)`` toggle, for the crash hook outside the window."""
        return self._settings_menu.telemetry_choice()

    def maybe_show_telemetry_notice(self) -> None:
        """
        Show the one-time telemetry disclosure on the first run telemetry is active.

        Called from :func:`launch` after the window is shown, not from ``__init__``, so the headless
        test suite (which builds the window directly) never blocks on a modal dialog.
        """
        self._telemetry.maybe_show_notice()

    def _count(self, feature: str) -> None:
        """Count one use of a feature, for the session beacon (names from GUI_FEATURES)."""
        self._usage.count(feature, time.monotonic())

    def _touch(self, *_args: object) -> None:
        """Count input as time in use; connected to signals, whose arguments do not matter."""
        self._usage.clock.touch(time.monotonic())

    def _watch_activity(self) -> None:
        """
        Count keyboard and mouse use of the window as time in use.

        A filter on the few widgets a review happens in, plus focus changes anywhere, rather than
        one on the whole application: that would run Python for every event Qt delivers.
        """
        self._input_watcher = InputWatcher(self._touch, self)
        for widget in (
            self._tree,
            self._folder_grid.view,
            *self._detail.input_widgets(),
        ):
            widget.installEventFilter(self._input_watcher)
            if hasattr(widget, "viewport"):
                widget.viewport().installEventFilter(self._input_watcher)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.focusChanged.connect(self._touch)
            self._focus_watched = True

    def _telemetry_settings(self) -> telemetry.Settings:
        """Snapshot the window's settings as the bounded values telemetry reports."""
        return self._telemetry.telemetry_settings()

    def start_run(
        self,
        job: str,
        trigger: str,
        items: list[PhotoItem],
        *,
        use_cache: bool = True,
    ) -> None:
        """Open the run the window reports when it ends."""
        self._telemetry.start_run(job, trigger, items, use_cache=use_cache)

    def finish_run(self, outcome: str | None = None) -> object:
        """Close the run in flight, if any, and send its beacon; returns the sending thread."""
        return self._telemetry.finish_run(outcome)

    def report_launch(self, startup_seconds: float) -> None:
        """Send the launch beacon: how long the window took to open, and what it opened with."""
        self._telemetry.report_launch(startup_seconds)

    def _report_close(self, *, unsaved: int) -> None:
        """Send the active run (if any) and the session beacon, and flush both."""
        self._telemetry.report_close(unsaved=unsaved)
