# mypy: ignore-errors
# static analysis: ignore
# The two lines above keep zuban and pycroscope out; see the note in gui/__init__.py.
"""
The main window, laid out along the add -> generate -> review -> save workflow.

It owns the photo list and wires the widgets, the dialogs, and the background workers together.
"""

import subprocess  # nosec B404  # only used to reveal a photo in the OS file browser
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from exiftool.exceptions import ExifToolException
from loguru import logger
from PySide6.QtCore import QPoint, QSize, Qt, QThread, QTimer, QUrl

# QCloseEvent, QDragEnterEvent and QDropEvent are used only in annotations, but they are imported
# here at runtime on purpose: see the note above closeEvent. Moving them into the TYPE_CHECKING
# block below reopens a PySide crash.
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from photo_tagger import __version__, telemetry
from photo_tagger.atomic import write_text_atomic
from photo_tagger.config import DEFAULT_USER_PROMPT
from photo_tagger.config_file import load_config
from photo_tagger.csv_report import write_report
from photo_tagger.discovery import load_skip_list, skip_list_matches
from photo_tagger.errors import ConfigFileError, DiscoveryError, MetadataReadError
from photo_tagger.failures import FAILURE_OTHER
from photo_tagger.gui.common import (
    CONFIG_SAVE_ERROR_TITLE,
    DEFAULT_CACHE_FILE,
    DOCS_URL,
    IS_DIR_ROLE,
    LOG_FOLDER,
    PATH_ROLE,
    PICK_A_FIELD,
    VIEW_LIST,
    VIEW_TREE,
    config_target,
    show_warning,
)
from photo_tagger.gui.connection import ConnectionBar
from photo_tagger.gui.context_menus import build_bulk_context_menu, build_single_context_menu
from photo_tagger.gui.copyright import CopyrightDialog
from photo_tagger.gui.detail_pane import DetailPane
from photo_tagger.gui.folder_grid import FolderGrid
from photo_tagger.gui.keyword_rules import KeywordRulesDialog
from photo_tagger.gui.pacing import PacingDialog
from photo_tagger.gui.photo_tree import PhotoTree
from photo_tagger.gui.run_bar import RunBar
from photo_tagger.gui.save_options import SaveOptionsMenu
from photo_tagger.gui.scan_controller import ScanController
from photo_tagger.gui.select_menu import SelectMenu
from photo_tagger.gui.settings_menu import SettingsMenu
from photo_tagger.gui.style import app_icon, svg_icon
from photo_tagger.gui.telemetry_reporter import GuiTelemetryReporter, TelemetryHooks
from photo_tagger.gui.threads import join_thread, release_thread, start_in_thread
from photo_tagger.gui.undo_dialog import UndoDialog
from photo_tagger.gui.vocabulary_builder import VocabularyBuilderDialog
from photo_tagger.gui.watch_controller import WatchController
from photo_tagger.gui.widgets import InputWatcher, blurb, busy_cursor, hint_label, safe_tooltip
from photo_tagger.gui.workers import (
    GenerateWorker,
    HarmonizeWorker,
    SaveWorker,
)
from photo_tagger.gui_state import (
    DEFAULT_GUI_EXTENSIONS,
    FAILED,
    FILTER_ALL,
    PENDING,
    READY,
    RERUN_FAILED,
    RERUN_MIXED_SCRIPT,
    SCAN_FILTERS,
    BatchChainState,
    GenerateOptions,
    GenerationPlan,
    GuiConfigValues,
    HarmonizeResult,
    Location,
    NavigationHistory,
    PhotoItem,
    Proposal,
    SaveJob,
    SaveOptions,
    SelectionChange,
    TaggedCriterion,
    apply_harmonized,
    apply_proposal,
    apply_selection,
    apply_write_result,
    build_save_job,
    capture_year,
    clear_left_in_photo,
    config_toml_text,
    deselect_paths,
    expand_inputs,
    extra_pass_status,
    failed_generations,
    field_tags_to_read,
    file_dialog_name_filters,
    harmonize_summary,
    hold_edits_after_undo,
    keys_by_check,
    keyword_lines,
    keywords_to_text,
    load_sidecar_overrides,
    location_crumb,
    mark_working,
    matches_name_pattern,
    merged_config_text,
    navigation_shortcuts,
    new_paths,
    normalized_text,
    note_edits_against_file,
    parse_keyword_lines,
    paths_under,
    photo_item_to_report_row,
    photo_root,
    photos_to_save,
    recheck_foreign_terms,
    release_working,
    reports_status,
    reveal_command,
    save_options_for,
    save_tally,
    search_summary,
    status_summary,
    tooltip,
    unsaved_count,
    url_carries_credentials,
)
from photo_tagger.gui_state.usage import (
    JOB_GENERATE,
    JOB_SAVE,
    TRIGGER_BATCH,
    TRIGGER_HINT,
    TRIGGER_RETRY,
    TRIGGER_SINGLE,
    TRIGGER_WATCH,
    GuiUsage,
    gui_retries,
)
from photo_tagger.i18n import _, gettext_noop, ngettext
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    first_caption,
    managed_helper,
    read_caption_values,
    read_field_sources,
    read_image_context,
    read_metadata_sources,
)
from photo_tagger.metadata.undo import open_journal
from photo_tagger.pacing import SECONDS_PER_MINUTE
from photo_tagger.settings import load_defaults, to_pacing_plan


if TYPE_CHECKING:
    # Annotation-only on Python 3.14 (lazy), so no runtime import is needed.
    from collections.abc import Callable, Iterable

    from exiftool import ExifToolHelper

    from photo_tagger.metadata.undo import UndoJournal
    from photo_tagger.settings import Defaults


# How long a run that writes by itself waits before re-running the photos it failed on. The CLI
# pauses before its own retry pass for the same reason (`_RETRY_PASS_DELAY_SECONDS` in pipeline):
# a first-pass failure usually means the model server is overloaded or mid-restart, and asking
# again straight away just retries into the same outage.
_RETRY_PASS_DELAY_MS = 5000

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

# Grace period shoot harmonization gets to finish on its own before the window detaches it rather
# than blocking the caller. Its batched capture-time read has no stop hook.
_HARMONIZE_STOP_TIMEOUT_MS = 3000
# How long closing waits for a generation's worker before letting it finish on its own. A model
# call can take minutes, and nothing is written in it. A save has no such limit: the process exits
# soon after a detach, and an exit in the middle of a write leaves a half-written photo and journal.
_GENERATE_CLOSE_TIMEOUT_MS = 5000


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
        # The Select menu's last name pattern, so refining one is a small edit, not a retype.
        self._last_name_pattern = ""
        self._init_navigation()
        self._init_worker_state()
        self._syncing = False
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
                wants_chained_save=self._wants_chained_save,
                flat_list=self._flat_list,
            ),
        )
        self._build_menus()
        self._refresh_save_tooltips()
        self._show_empty()
        self._watch_activity()

    def _build_central(self) -> None:
        """Lay the window out: the connection row, the list beside the review pane, the run bar."""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        self._connection_bar = ConnectionBar(self, self._defaults.provider)
        layout.addWidget(self._connection_bar)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_tree_panel())
        splitter.addWidget(self._build_right_pane())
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

    def _build_dialogs(self) -> None:
        """
        Build the dialogs the menus open, once each.

        Called after the panes, because these read the header and folder-scan widgets when they
        open. They are kept alive for the window's lifetime rather than rebuilt per use, so what was
        typed in one is still there the next time it opens.
        """
        self._keyword_rules_dialog = self._build_keyword_rules_dialog()
        self._copyright_dialog = CopyrightDialog(
            self,
            self._defaults.output,
            preview_year=self._preview_year,
        )
        self._field_tags_read: object = None  # the tags the sources were read for, see below
        self._copyright_dialog.changed.connect(self._on_copyright_changed)
        self._on_copyright_changed()
        # How hard a run may push the machine, from the config file's [pacing] table.
        self._pacing_dialog = PacingDialog(self, to_pacing_plan(self._defaults.pacing))
        self._builder_dialog = VocabularyBuilderDialog(
            self,
            photo_paths=self._item_paths,
            connection=self._connection_bar.connection,
            output_language=lambda: self._settings_menu.output_language,
            retries=self._retries(),
        )
        self._builder_dialog.status.connect(self._status.setText)
        self._builder_dialog.used.connect(self._count)
        self._builder_dialog.use_vocabulary.connect(self._keyword_rules_dialog.load_vocabulary)
        self._undo_dialog = UndoDialog(self, busy=self._busy)
        self._undo_dialog.status.connect(self._status.setText)
        self._undo_dialog.used.connect(self._count)
        self._undo_dialog.undone.connect(self._on_undone)
        self._undo_dialog.idle.connect(self._on_undo_idle)
        self._watch = WatchController(
            self,
            recursive=self._recursive.isChecked(),
            extensions=lambda: self._extensions.text().strip(),
            add_photos=self._add_inputs,
            photo=self._items.get,
            # Looked up on each call, so a test that patches _busy on the window reaches here too.
            busy=lambda: self._busy(),  # noqa: PLW0108 - a bound method would pin the original.
            closing=lambda: self._closing,
            pacing_plan=lambda: self._pacing_dialog.plan,
        )
        self._watch.status.connect(self._status.setText)
        self._watch.used.connect(self._count)
        self._watch.generate_requested.connect(
            lambda items: self._run_generation(items, trigger=TRIGGER_WATCH),
        )

    def _init_worker_state(self) -> None:
        """
        Seed the handles for every background job the window runs.

        Each job has its own thread so one never waits on another: generation, saving, grid
        thumbnails, the metadata scan, shoot harmonization, and the watcher. The scan belongs to its
        ScanController, the watcher to its WatchController, and the vocabulary build to its dialog.
        """
        self._thread: QThread | None = None
        self._worker: GenerateWorker | None = None
        self._cancelling = False
        self._save_thread: QThread | None = None
        self._save_worker: SaveWorker | None = None
        # Save This Photo: one photo, written on a thread of its own so the click returns at once.
        self._single_save_thread: QThread | None = None
        self._single_save_worker: SaveWorker | None = None
        # The batch being written, keyed by path: the done handler needs each job's fields to
        # update the Tagged column without re-reading the file.
        self._save_jobs: dict[str, SaveJob] = {}
        self._saved_ok = 0
        # Each queued photo's edit count when its generation started (see _on_file_done).
        self._edits_at_start: dict[str, int] = {}
        # Qt-free state machine for generate -> extra passes -> harmonize -> auto-save chains.
        self._chain = BatchChainState()
        # One timer for that pause, so ending the chain can stop it: a stray one-shot left from a
        # cancelled chain would otherwise start the pass of the next run before its own pause.
        self._pass_timer = QTimer(self)
        self._pass_timer.setSingleShot(True)
        self._pass_timer.setInterval(_RETRY_PASS_DELAY_MS)
        self._pass_timer.timeout.connect(self._run_pending_pass)
        # What a chained save adds to its closing line: the vocabulary and review counts the
        # generation reported, which nobody read if the run was left alone.
        self._save_note = ""
        # The undo journal the batch in flight is recording into. None while idle, or when
        # recording is switched off in Settings.
        self._save_journal: UndoJournal | None = None
        # The one journal every photo-by-photo save of this session shares, opened on the first.
        self._session_journal: UndoJournal | None = None
        self._harmonize_thread: QThread | None = None
        self._harmonize_worker: HarmonizeWorker | None = None
        # Distinguishes a harmonization chained after generation from a manual Tools > Harmonize.
        self._harmonize_chained = False
        # The status line a run owns while it works, restored after every pacing rest.
        self._run_status_text = ""
        # The watch already told that the prompt file cannot be read, so its next batches only
        # say so in the status line instead of raising one modal warning each.
        self._prompt_warned_watch: object | None = None

    @property
    def _generated_keys(self) -> list[str]:
        return self._chain.generated_keys

    @_generated_keys.setter
    def _generated_keys(self, value: list[str]) -> None:
        self._chain.generated_keys = value

    @property
    def _passes_done(self) -> set[str]:
        return self._chain.passes_done

    @_passes_done.setter
    def _passes_done(self, value: set[str]) -> None:
        self._chain.passes_done = value

    @property
    def _pending_pass(self) -> str | None:
        return self._chain.pending_pass

    @_pending_pass.setter
    def _pending_pass(self, value: str | None) -> None:
        self._chain.pending_pass = value

    @property
    def _chain_cancelled(self) -> bool:
        return self._chain.chain_cancelled

    @_chain_cancelled.setter
    def _chain_cancelled(self, value: bool) -> None:
        self._chain.chain_cancelled = value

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

    def _init_navigation(self) -> None:
        """
        Seed what the right-hand pane is showing and the trail of where it has been.

        The Back/Forward actions are created here, before the panes: the nav row above the pane
        attaches them, and the Go menu (built last, with the rest of the menu bar) adds them again
        so they get their keyboard shortcuts and a discoverable home.
        """
        self._current: PhotoItem | None = None
        self._history = NavigationHistory()
        back_key, forward_key, up_key = navigation_shortcuts(sys.platform)
        self._back_action = self._nav_action(_("Back"), back_key, self._go_back)
        self._forward_action = self._nav_action(_("Forward"), forward_key, self._go_forward)
        # The file manager's move up a level, and the fallback when nothing was visited yet: a
        # photo opened straight from the tree has no grid to go Back to.
        self._up_action = self._nav_action(_("Enclosing Folder"), up_key, self._go_up)

    def _nav_action(self, label: str, shortcut: str, handler: Callable[[], None]) -> QAction:
        """Build one navigation action, shown in the Go menu and driven by its shortcut."""
        action = QAction(label, self)
        action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(handler)
        return action

    # --- menus: File, Go, Tools, and Help, and the Settings menu's requests -----------------------

    def _build_menus(self) -> None:
        """Build the menu bar: File actions, the Tools jobs, the Settings toggles, and Help."""
        menubar = self.menuBar()

        # Kept on self: QAction.menu() hands out a transient wrapper that shiboken may delete,
        # so tests (and future code) need a stable reference to the menu itself.
        file_menu = self._file_menu = menubar.addMenu(_("File"))
        file_menu.addAction(_("Add Photos..."), self._choose_files)
        file_menu.addAction(_("Add Folder..."), self._choose_folder)
        file_menu.addSeparator()
        export_action = file_menu.addAction(_("Export CSV Report..."), self._export_csv)
        export_action.setToolTip(
            tooltip(
                "Save a CSV report of every photo: generated and existing metadata, EXIF, and "
                "token usage.",
            ),
        )
        file_menu.addSeparator()
        file_menu.addAction(_("Clear List"), self._clear)
        file_menu.addSeparator()
        quit_action = file_menu.addAction(_("Quit"), self.close)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.setMenuRole(QAction.MenuRole.QuitRole)

        self._build_go_menu(menubar)
        self._build_tools_menu(menubar)
        menubar.addMenu(self._settings_menu)
        self._wire_settings_menu()

        help_menu = self._help_menu = menubar.addMenu(_("Help"))
        help_menu.addAction(
            _("Documentation"),
            lambda: (self._count("docs"), QDesktopServices.openUrl(QUrl(DOCS_URL))),
        )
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

    def _build_go_menu(self, menubar: QMenu) -> None:
        """
        Build the Go menu: the Back/Forward trail plus the jump up to the enclosing folder.

        The actions themselves were built in ``_init_navigation`` and are already on the nav row
        above the pane; adding them to a menu is what arms their keyboard shortcuts.
        """
        menu = self._go_menu = menubar.addMenu(_("Go"))
        menu.setToolTipsVisible(True)
        menu.addAction(self._back_action)
        menu.addAction(self._forward_action)
        menu.addSeparator()
        self._up_action.setToolTip(
            tooltip("Show the thumbnail grid of the folder holding the open photo."),
        )
        menu.addAction(self._up_action)

    def _build_tools_menu(self, menubar: QMenu) -> None:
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
        self._harmonize_action = menu.addAction(_("Harmonize Shoots Now"), self._harmonize_now)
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
            extensions=self._extensions.text().strip(),
            recursive=self._recursive.isChecked(),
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

    def _build_tree_panel(self) -> QWidget:
        """Build the left panel: the add, select, and remove row, the search, the list, the scan."""
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.addLayout(self._build_tree_controls())
        box.addLayout(self._build_search_row())

        self._tree = PhotoTree(self, self._items)
        self._tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        self._tree.itemChanged.connect(self._on_item_changed)
        self._tree.currentItemChanged.connect(self._on_current_changed)
        for key in (QKeySequence.StandardKey.Delete, QKeySequence(Qt.Key.Key_Backspace)):
            shortcut = QShortcut(key, self._tree)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._remove_selected)
        box.addWidget(self._tree, stretch=1)
        self._scan = ScanController(
            self,
            photos=self._items.items,
            photo=self._items.get,
            closing=lambda: self._closing,
        )
        self._scan.fields_read.connect(self._on_fields_read)
        self._scan.uncheck_requested.connect(self._apply_tagged_criterion)
        box.addWidget(self._scan.row)

        hint = hint_label(
            _("Drag photos or folders here. Select one and press Delete to remove it."),
        )
        box.addWidget(hint)
        return panel

    def _build_tree_controls(self) -> QHBoxLayout:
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
        add.clicked.connect(self._choose_files)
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
                "Remove the selected folder or photo from the list (or press Delete). Open the "
                "arrow to remove every checked or every unchecked photo instead.",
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
        menu.addAction(_("Add Folder..."), self._choose_folder)
        menu.addSeparator()
        panel = QWidget()
        form = QFormLayout(panel)
        self._extensions = QLineEdit(self._raw_config.get("extensions", DEFAULT_GUI_EXTENSIONS))
        self._extensions.setMinimumWidth(280)
        self._extensions.setToolTip(
            tooltip(
                "Extensions to scan for in folders (comma-separated).\n"
                "Case-insensitive: jpg matches .JPG. Note jpeg is separate from jpg.",
            ),
        )
        form.addRow(_("File types"), self._extensions)
        self._recursive = QCheckBox(_("Include subfolders"))
        self._recursive.setChecked(bool(self._raw_config.get("recursive", True)))
        self._recursive.setToolTip(tooltip("Descend into subfolders when adding a folder."))
        form.addRow("", self._recursive)
        host = QWidgetAction(menu)
        host.setDefaultWidget(panel)
        menu.addAction(host)
        return menu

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
        self._search = QLineEdit()
        self._search.setObjectName("search")
        self._search.setPlaceholderText(_("Search photos"))
        self._search.setClearButtonEnabled(True)
        self._search.addAction(
            svg_icon("search.svg"),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self._search.setToolTip(
            tooltip(
                "Show only the photos whose name matches. Plain text matches anywhere in the "
                "name, and *, ? and [] are wildcards, so *_edit.jpg works. This changes what "
                "the list shows, not what a run processes: a hidden photo that is checked is "
                "still generated and saved.",
            ),
        )
        # Re-filtering rebuilds every row, so a long list is rebuilt once per word typed rather
        # than once per letter.
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(_SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(self._apply_search)
        self._search.textChanged.connect(lambda _text: self._search_timer.start())
        row.addWidget(self._search, stretch=1)
        row.addWidget(self._build_view_button())
        return row

    def _apply_search(self) -> None:
        """Redraw the list through the current search text."""
        if self._search.text().strip():
            self._count("search")
        self._rebuild_tree()
        self._update_status()

    def _visible_paths(self) -> list[Path]:
        """
        Return the photos the list draws: all of them, or those the search box matches.

        Only the view narrows. What a run processes is still every checked photo, the same way the
        thumbnail grid's own filter never changed what Generate Selected picks up.
        """
        query = self._search.text().strip()
        if not query:
            return self._item_paths()
        return [item.path for item in self._items.values() if matches_name_pattern(item, query)]

    def _build_view_button(self) -> QToolButton:
        """
        Build the small view-mode button that sits above the photo list.

        Deliberately quiet: an icon that opens a menu, the way a file browser offers its list and
        tree views, rather than a labelled button competing with Select and Remove for a choice most
        people make once.
        """
        button = self._view_button = QToolButton()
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
        menu = self._view_menu = QMenu(self)
        menu.setToolTipsVisible(True)
        group = self._view_group = QActionGroup(self)
        self._view_actions = {}
        for mode, label, hint in _VIEW_MODES:
            action = QAction(_(label), self)
            action.setCheckable(True)
            action.setChecked(mode == VIEW_TREE)
            action.setToolTip(tooltip(hint))
            group.addAction(action)
            menu.addAction(action)
            self._view_actions[mode] = action
        self._refresh_view_button()
        # One connection covers both directions: the group unchecks the other mode for us.
        self._view_actions[VIEW_LIST].toggled.connect(self._on_view_mode_changed)
        return button

    def _show_view_menu(self) -> None:
        """Drop the view menu under the button, the way an attached menu would."""
        self._view_menu.popup(self._view_button.mapToGlobal(self._view_button.rect().bottomLeft()))

    def _flat_list(self) -> bool:
        """Whether the photo list is flat, rather than grouped under folder rows."""
        return self._view_actions[VIEW_LIST].isChecked()

    def _on_view_mode_changed(self, _flat: bool) -> None:  # noqa: FBT001 - Qt toggled(bool) slot.
        """Rebuild the list the other way round; the rebuild restores what was open."""
        self._count("view_mode")
        self._refresh_view_button()
        self._rebuild_tree()

    def _refresh_view_button(self) -> None:
        """Name the active mode in the button's tooltip, since the button itself never says."""
        active = next(
            label for mode, label, _hint in _VIEW_MODES if self._view_actions[mode].isChecked()
        )
        self._view_button.setToolTip(
            tooltip("How the photo list is laid out. Now: {mode}.", mode=_(active)),
        )

    def _build_select_menu(self) -> SelectMenu:
        """Build the Select button's menu and carry out what its entries ask for."""
        menu = self._select_menu = SelectMenu(self, photos=self._items.values)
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
        if self._items:
            return False
        self._status.setText(_("Add photos before selecting."))
        return True

    def _select_by_pattern(self, verb: str) -> None:
        """Ask for a name pattern and apply *verb* to the photos it matches."""
        self._count("select")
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
        self._count("select")
        if self._warn_if_no_photos():
            return
        result = apply_selection(self._items.values(), matches, verb, undecided=undecided)
        if result.changed:
            self._rebuild_tree()
        self._update_status()
        self._status.setText(self._selection_message(result, phrase))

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
        if unread := self._scan.readable_unread():
            self._count("select")
            # A scan the user stopped never ends by itself, so it starts again here.
            self._scan.start()
            self._scan.show_row()
            self._status.setText(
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
        self._count("select")
        if self._warn_if_no_photos():
            return
        for item in self._items.values():
            item.selected = checked
        self._rebuild_tree()
        self._update_status()

    def _invert_checked(self) -> None:
        """Flip every photo's checkbox: checked becomes unchecked and vice versa."""
        self._count("select")
        if self._warn_if_no_photos():
            return
        for item in self._items.values():
            item.selected = not item.selected
        self._rebuild_tree()
        self._update_status()

    def _check_only_items(self, items: list[PhotoItem]) -> None:
        """Check exactly *items*: everything else in the list is unchecked."""
        keys = {str(item.path) for item in items}
        others = [item for item in self._items.values() if str(item.path) not in keys]
        self._set_items_checked(others, checked=False)
        self._set_items_checked(items, checked=True)

    def _set_items_checked(self, items: list[PhotoItem], *, checked: bool) -> None:
        """Check or uncheck *items* in place, keeping tree, folders, and grid in step."""
        self._syncing = True
        leaves = []
        for item in items:
            item.selected = checked
            leaf = self._tree.set_checked(item.path, checked=checked)
            if leaf is not None:
                leaves.append(leaf)
        # Folder tristates re-derive after every leaf is set, walking each chain upward.
        for leaf in leaves:
            self._tree.sync_ancestors(leaf)
        self._folder_grid.sync_checks()
        self._syncing = False
        self._update_status()

    def _rebuild_tree(self) -> None:
        self._syncing = True
        # Build with sorting off so items do not shuffle on every insert; re-enabling at the
        # end re-applies whatever column/direction the header is currently set to.
        self._tree.rebuild(self._visible_paths(), flat=self._flat_list())
        self._folder_grid.sync_checks()
        # Photos that just left the list have to leave the history with them, or Back would try to
        # open a row that no longer exists. Folders go too when their last photo did.
        self._history.prune(self._location_exists)
        self._refresh_nav()
        # Emptying the tree dropped the selection (_on_current_changed ignores it while _syncing,
        # so the right-hand pane kept whatever was open). Restore the highlight so bulk actions
        # (dragging photos in, Check All, Uncheck Already Tagged) do not kick the user out of
        # the photo or folder they are reviewing.
        if self._current is not None:
            self._tree.select_row(str(self._current.path), is_dir=False)
        elif self._folder_grid.folder is not None and self._right.currentIndex() == _PAGE_GRID:
            self._tree.select_row(str(self._folder_grid.folder), is_dir=True)
        self._syncing = False

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._syncing or column != 0:
            return
        self._syncing = True
        self._tree.apply_check(item)
        self._folder_grid.sync_checks()
        self._syncing = False
        self._update_status()

    def _refresh_status_cell(self, item: PhotoItem) -> None:
        """Repaint *item*'s state wherever it shows: its tree row, and its grid thumbnail."""
        self._tree.refresh(item)
        # Keep the folder grid's badge overlay in step with the tree.
        self._folder_grid.refresh(item)
        if self._folder_grid.filter != FILTER_ALL:
            # A photo that became Saved or Failed must leave or join a grid filtered by status.
            self._grid_refilter_timer.start()

    def _selected_count(self) -> int:
        """How many photos are currently checked (used in the uncheck feedback)."""
        return sum(1 for item in self._items.values() if item.selected)

    def _update_status(self) -> None:
        if self._items:
            summary = status_summary(self._items.values())
            if self._search.text().strip():
                shown = search_summary(self._tree.shown_count(), len(self._items))
                summary = f"{shown} · {summary}"
            self._status.setText(summary)
        # Retry only makes sense when something actually failed, and no run (or chain) holds the
        # window: a click in the pause before an extra pass would be ignored.
        if not self._busy():
            self._run_bar.retry_button.setEnabled(self._has_failures())

    # --- right-click menus, in the list and in the grid -------------------------------------------

    def _on_tree_context_menu(self, pos: object) -> None:
        """Show the per-row context menu for the tree item under the cursor."""
        tree_item = self._tree.itemAt(pos)
        menu = self._build_tree_context_menu(tree_item)
        if menu is not None:
            try:
                menu.exec(self._tree.viewport().mapToGlobal(pos))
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
            self._tree,
            path=path,
            is_dir=is_dir,
            item=self._items.get(path),
            busy=self._busy(),
            on_generate=lambda targets, use_cache, trigger: self._run_generation(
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
        for tree_item in self._tree.selectedItems():
            if bool(tree_item.data(0, IS_DIR_ROLE)):
                continue
            item = self._items.get(tree_item.data(0, PATH_ROLE))
            if item is not None:
                out.append(item)
        return out

    def _build_bulk_context_menu(self, items: list[PhotoItem]) -> QMenu:
        """Build the context menu shown when several photos are selected at once."""
        return build_bulk_context_menu(
            self,
            items=items,
            busy=self._busy(),
            on_set_checked=lambda targets, checked: self._set_items_checked(
                targets,
                checked=checked,
            ),
            on_check_only=self._check_only_items,
            on_generate=lambda targets, use_cache: self._run_generation(
                targets,
                use_cache=use_cache,
            ),
            on_remove=self._remove_items,
        )

    def _on_grid_context_menu(self, where: QPoint, key: str, selected: list[str]) -> None:
        """Offer a thumbnail the same right-click actions as its row in the tree."""
        if len(selected) > 1 and key in selected:
            items = [self._items[chosen] for chosen in selected if chosen in self._items]
            menu: QMenu | None = self._build_bulk_context_menu(items)
        elif (leaf := self._tree.leaf_for(Path(key))) is not None:
            menu = self._build_tree_context_menu(leaf)
        else:
            # The search hides its row in the tree, as a left click on it already allows for.
            menu = self._single_context_menu(key, is_dir=False) if key in self._items else None
        if menu is not None:
            try:
                menu.exec(where)
            finally:
                menu.deleteLater()

    def _reveal(self, path: Path) -> None:
        """Show *path* selected in the OS file browser, or open its folder where unsupported."""
        self._count("reveal")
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
            self._add_inputs(dropped)

    def _choose_files(self) -> None:
        self._count("add_photos")
        filters = file_dialog_name_filters(self._extensions.text().strip())
        files, _filter = QFileDialog.getOpenFileNames(self, _("Add Photos"), "", ";;".join(filters))
        if files:
            self._add_inputs([Path(f) for f in files], picked=True)

    def _choose_folder(self) -> None:
        self._count("add_folder")
        folder = QFileDialog.getExistingDirectory(self, _("Add a folder of photos"))
        if folder:
            self._add_inputs([Path(folder)])

    def _add_inputs(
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
            self._extensions.text().strip() if extensions is None else extensions,
            recursive=self._recursive.isChecked(),
            filter_files=not picked,
        )
        fresh = new_paths([Path(p) for p in self._items], found)
        if not fresh:
            self._update_status()
            if paths and not found:
                # Silence here looked like a broken button: say why nothing was added.
                self._status.setText(
                    _("Nothing to add: no file there has a type from the File types field."),
                )
            return []
        for path in fresh:
            self._items[str(path)] = PhotoItem(path=path)
        self._usage.photos_added += len(fresh)
        self._rebuild_tree()
        self._update_status()
        self._scan.start()
        return fresh

    def _item_paths(self) -> list[Path]:
        """Return the path of every photo currently in the list."""
        return [item.path for item in self._items.values()]

    def _remove_selected(self) -> None:
        """Remove every selected row (files, and folders with their contents) from the list."""
        self._remove_rows(
            (path, bool(tree_item.data(0, IS_DIR_ROLE)))
            for tree_item in self._tree.selectedItems()
            if (path := tree_item.data(0, PATH_ROLE)) is not None
        )

    def _remove_rows(self, rows: Iterable[tuple[str, bool]]) -> None:
        """Remove each ``(path, is_dir)`` row: a photo, or a folder with every photo under it."""
        self._count("remove")
        removed: list[str] = []
        for path, is_dir in rows:
            if is_dir:
                prefix = Path(path)
                removed += [key for key in self._items if Path(key).is_relative_to(prefix)]
            else:
                removed.append(path)
        self._remove_items(removed)

    def _remove_by_check(self, *, checked: bool) -> None:
        """Remove every photo whose checkbox matches *checked*, hidden by the search or not."""
        self._count("remove")
        keys = keys_by_check(self._items.values(), checked=checked)
        if not keys:
            self._status.setText(
                _("No checked photos to remove.")
                if checked
                else _("No unchecked photos to remove."),
            )
            return
        self._remove_items(keys)

    def _remove_items(self, keys: list[str]) -> None:
        """Drop the photos behind *keys* from the list and refresh the tree and grid."""
        if self._busy():
            # As for Clear: a save writes from its own job list, so the removed photos would still
            # be written, and its progress and tally would count photos the list no longer has.
            self._status.setText(_("Cancel the run in flight before removing photos."))
            return
        if not keys:
            return
        if not self._confirm_discard([self._items[key] for key in keys if key in self._items]):
            return
        # Before anything slower: a scan in flight is reading the list as it stood when it
        # started, and the point of removing a folder is to stop paying for it.
        self._scan.drop(keys)
        self._forget_items(keys)
        self._rebuild_tree()
        self._refresh_grid_after_removal()
        self._update_status()
        # After the summary above, so the line of an uncheck it settles is the one that stays up.
        self._scan.settle_after_removal()

    def _confirm_discard(self, items: list[PhotoItem]) -> bool:
        """
        Ask before dropping photos that hold unsaved proposals or edits; True to go ahead.

        Closing the window asked, but Remove and Clear List dropped that work without a word, a
        search-hidden photo inside a removed folder included.
        """
        self._commit_current()
        if not (unsaved := unsaved_count(items)):
            return True
        reply = QMessageBox.question(
            self,
            _("Unsaved changes"),
            ngettext(
                "{n} photo has a proposal or edits that have not been saved. Remove it anyway?",
                "{n} photos have proposals or edits that have not been saved. Remove them anyway?",
                unsaved,
            ).format(n=unsaved),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _forget_items(self, keys: list[str]) -> None:
        """Drop each key from the list, from every cache holding its pixels, and from the view."""
        for key in keys:
            self._items.pop(key, None)
            self._scan.forget(key)
            self._detail.forget(key)
            self._folder_grid.forget(key)
            if self._current is not None and str(self._current.path) == key:
                self._show_empty()

    def _refresh_grid_after_removal(self) -> None:
        """
        Rebuild a visible grid, or close it once its folder has emptied out.

        Left alone, the grid still holds the removed thumbnails: dead items whose clicks and
        checkboxes map to nothing.
        """
        folder = self._folder_grid.folder
        if folder is None or self._right.currentIndex() != _PAGE_GRID:
            return
        if paths_under(self._item_paths(), folder):
            self._show_grid(folder)
        else:
            self._folder_grid.close_folder()
            self._show_empty()

    def _clear(self) -> None:
        """Empty the list, unless a run is still working through it."""
        self._count("clear_list")
        if self._busy():
            # A save writes from its own job list, so clearing under it would keep writing photos
            # the window no longer knows about and then report every one of them as unsaved.
            self._status.setText(_("Cancel the run in flight before clearing the list."))
            return
        if not self._confirm_discard(list(self._items.values())):
            return
        self._folder_grid.clear()
        self._scan.reset()
        self._items.clear()
        self._detail.forget_all()
        self._current = None
        self._rebuild_tree()
        self._show_empty()
        self._status.setText(_("Drag photos or folders here to begin."))
        self._run_bar.retry_button.setEnabled(False)

    def _deselect(self, paths: set[Path]) -> int:
        """Uncheck the matched photos and refresh the tree; return how many changed."""
        changed = deselect_paths(self._items, paths)
        if changed:
            self._rebuild_tree()
        return changed

    def _deselect_tagged(self, criterion: TaggedCriterion) -> None:
        """
        Uncheck photos that already carry the fields *criterion* asks for.

        The fields come from the same background scan that fills the Tagged column, so the action
        agrees with what the list shows. When the scan has not covered every photo yet the criterion
        is parked and applied the moment it does: reading a few thousand photos off a network share
        takes minutes, and doing it in the click handler froze the whole window.
        """
        self._count("uncheck_tagged")
        if not self._items:
            self._status.setText(_("Add photos before unchecking."))
            return
        if all(item.known_fields is not None for item in self._items.values()):
            self._apply_tagged_criterion(criterion)
            return
        self._scan.wait_for(criterion)

    def _apply_tagged_criterion(self, criterion: TaggedCriterion) -> None:
        """Uncheck every scanned photo matching *criterion* and report what that changed."""
        presence = {
            item.path: item.known_fields
            for item in self._items.values()
            if item.known_fields is not None
        }
        changed = self._deselect(criterion.matches(presence))
        phrase = _(criterion.phrase)
        if changed:
            self._status.setText(
                ngettext(
                    "Unchecked {n} photo with {phrase}; {selected} still checked.",
                    "Unchecked {n} photos with {phrase}; {selected} still checked.",
                    changed,
                ).format(n=changed, phrase=phrase, selected=self._selected_count()),
            )
        else:
            self._status.setText(_("No checked photos have {phrase}.").format(phrase=phrase))

    def _deselect_from_file(self) -> None:
        """Pick a skip-list file and uncheck the photos it names."""
        self._count("skip_file")
        if not self._items:
            self._status.setText(_("Add photos before unchecking."))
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
            self._status.setText(
                _("That skip list had no usable entries (empty or only comments)."),
            )
            return
        matched = skip_list_matches([item.path for item in self._items.values()], entries)
        changed = self._deselect(matched)
        if changed:
            self._status.setText(
                ngettext(
                    "Unchecked {n} photo from the skip list; {selected} still checked.",
                    "Unchecked {n} photos from the skip list; {selected} still checked.",
                    changed,
                ).format(n=changed, selected=self._selected_count()),
            )
        else:
            self._status.setText(_("No photos in the list matched the skip list."))

    def _export_csv(self) -> None:
        """Write a CSV report of every photo in the list to a chosen path."""
        self._count("export_csv")
        if not self._items:
            self._status.setText(_("Add photos before exporting a CSV."))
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
            target = target.with_suffix(".csv")
        # Fold any unsaved edits in the open photo into its row before exporting.
        self._commit_current()
        overwrite = self._save_options_menu.overwrites(FIELD_KEYWORDS)
        verbatim = self._verbatim_spellings()
        rows = [
            photo_item_to_report_row(item, overwrite=overwrite, verbatim=verbatim)
            for item in self._items.values()
        ]
        try:
            write_report(target, rows)
        except OSError as exc:
            show_warning(self, _("Could not write the CSV"), str(exc))
            return
        self._status.setText(
            ngettext(
                "Exported {n} photo to {name}.",
                "Exported {n} photos to {name}.",
                len(rows),
            ).format(n=len(rows), name=target.name),
        )

    # --- background metadata scan (the Tagged column) ---------------------------------------------

    def _on_fields_read(self, presence: dict[str, set[str]]) -> None:
        """Record the scanned field sets and repaint the Tagged column."""
        for key, fields in presence.items():
            item = self._items.get(key)
            if item is not None:
                # Merge rather than replace: a save may have added fields while the scan ran.
                item.known_fields = set(fields) | (item.known_fields or set())
                self._refresh_status_cell(item)
        # The Untagged and No copyright filters depend on this scan, so a grid showing one must
        # re-evaluate once the results land; the rest read state the scan does not change.
        if self._folder_grid.filter in SCAN_FILTERS:
            self._grid_refilter_timer.stop()  # this batch is answered here, not twice
            self._refilter_grid()

    # --- the right-hand pane: what is open, the folder grid, and the detail pane ------------------

    def _build_right_pane(self) -> QWidget:
        """Build the nav row over a stack: the idle placeholder, a photo's detail, a folder grid."""
        self._right = QStackedWidget()
        self._right.addWidget(self._build_empty_state())  # _PAGE_EMPTY
        self._right.addWidget(self._build_detail_pane())  # _PAGE_DETAIL
        self._right.addWidget(self._build_folder_grid())  # _PAGE_GRID
        pane = QWidget()
        box = QVBoxLayout(pane)
        box.setContentsMargins(0, 0, 0, 0)
        box.addLayout(self._build_nav_row())
        box.addWidget(self._right, stretch=1)
        return pane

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
        grid = self._folder_grid = FolderGrid(self, self._items)
        grid.check_toggled.connect(self._on_grid_check_toggled)
        grid.photo_activated.connect(self._on_grid_photo_activated)
        grid.context_menu_requested.connect(self._on_grid_context_menu)
        grid.view_changed.connect(self._resort_grid)
        grid.used.connect(self._count)
        self._grid_refilter_timer = QTimer(self)
        self._grid_refilter_timer.setSingleShot(True)
        self._grid_refilter_timer.setInterval(_GRID_REFILTER_DELAY_MS)
        self._grid_refilter_timer.timeout.connect(self._refilter_grid)
        return grid

    def _build_detail_pane(self) -> DetailPane:
        """Build the pane that reviews one photo, sharing the window's save options and toggle."""
        pane = self._detail = DetailPane(
            self,
            save_options_menu=self._save_options_menu,
            autosave_action=self._autosave_action,
            save_options=self._save_options,
            # Looked up on each call, so a test that patches _busy on the window reaches here too.
            busy=lambda: self._busy(),  # noqa: PLW0108 - a bound method would pin the original.
        )
        pane.generate_requested.connect(
            lambda use_cache, trigger: self._generate_current(use_cache=use_cache, trigger=trigger),
        )
        pane.save_requested.connect(self._save_current)
        pane.used.connect(self._count)
        return pane

    def _on_current_changed(self, current: QTreeWidgetItem | None, _previous: object) -> None:
        if self._syncing:
            # A programmatic rebuild (tree.clear() emits currentItemChanged(None)) is not the
            # user navigating; reacting would blank the pane they are working in.
            return
        path = current.data(0, PATH_ROLE) if current is not None else None
        if current is None or path is None:
            self._commit_current()
            self._folder_grid.stop_thumbs()
            self._show_empty()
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
        self._commit_current()
        self._history.visit(location)
        if location.is_dir:
            # A folder: show its thumbnail grid instead of a single photo's detail.
            self._current = None
            self._detail.close_photo()
            self._show_grid(location.path)
        else:
            self._folder_grid.stop_thumbs()
            self._right.setCurrentIndex(_PAGE_DETAIL)
            self._current = self._items[str(location.path)]
            self._show_item(self._current)
        self._refresh_nav()

    def _show_grid(self, folder: Path) -> None:
        """Show *folder*'s thumbnail grid in the right-hand pane."""
        self._folder_grid.show_folder(folder)
        self._right.setCurrentIndex(_PAGE_GRID)

    def _refilter_grid(self) -> None:
        """Apply the grid's filter again, quietly, after photos changed state (see refilter)."""
        if self._right.currentIndex() == _PAGE_GRID:
            self._folder_grid.refilter()

    def _resort_grid(self) -> None:
        """Rebuild the grid with the current filter and order; cached thumbnails are reused."""
        folder = self._folder_grid.folder
        if folder is not None and self._right.currentIndex() == _PAGE_GRID:
            self._show_grid(folder)

    def _on_grid_check_toggled(self, key: str) -> None:
        """Mirror a thumbnail checkbox the user changed onto the photo's tree row."""
        item = self._items.get(key)
        if item is None:
            return
        self._syncing = True
        leaf = self._tree.set_checked(Path(key), checked=item.selected)
        if leaf is not None:
            self._tree.sync_ancestors(leaf)
        self._syncing = False
        self._update_status()

    def _on_grid_photo_activated(self, key: str) -> None:
        """Open the photo whose thumbnail was clicked, the way picking its tree row would."""
        leaf = self._tree.leaf_for(Path(key))
        if leaf is not None:
            self._tree.setCurrentItem(leaf)  # routes to the detail page
        elif key in self._items:
            # The search hides its row, but the grid shows every photo of the folder: open it
            # anyway, or the click did nothing. Through _show_location, which takes the tree's
            # highlight off the folder: left there, Remove took the whole folder away.
            self._show_location(Location(path=Path(key), is_dir=False))

    def _show_item(self, item: PhotoItem) -> None:
        """Read what *item* carries, if that is not done yet, and show it in the detail pane."""
        with busy_cursor():
            reads = (
                item.loaded,
                item.caption_sources_read,
                item.field_sources_read,
                item.sources_read,
            )
            if all(reads):
                self._detail.render_preview(item)
            else:
                # One ExifTool for every read a click needs: each one used to start its own.
                try:
                    with managed_helper(None) as et:
                        self._ensure_loaded(item, et=et)
                        self._ensure_caption_sources(item, et=et)
                        self._ensure_field_sources(item, et=et)
                        self._ensure_sources(item, et=et)
                except (OSError, ExifToolException) as exc:
                    # ExifTool missing, too old, or not starting: the photo still opens, with
                    # saving held back, as for a photo whose metadata could not be read.
                    logger.warning("gui_metadata_read_failed", file=item.path.name, error=str(exc))
                    if not item.loaded:
                        item.metadata_unreadable = True
                        item.error = str(exc)
                self._detail.render_preview(item)
        self._detail.show_photo(item)

    def _ensure_loaded(self, item: PhotoItem, *, et: ExifToolHelper | None = None) -> None:
        if item.loaded:
            return
        try:
            # Strict: a photo whose metadata cannot be read must not seed an empty working copy,
            # or a save would replace the keywords it already has.
            context = read_image_context(
                item.path,
                et=et,
                field_tags=field_tags_to_read(self._copyright_dialog.fields),
                strict=True,
            )
        except MetadataReadError as exc:
            logger.warning("gui_metadata_read_failed", file=item.path.name, error=str(exc))
            item.metadata_unreadable = True
            item.error = str(exc)
            return  # not loaded, so the next open tries again
        item.metadata_unreadable = False
        # Every caption value, not just the winning one: the pane names what a sidecar shadows.
        found = read_caption_values(item.path, et=et)
        item.existing_caption_sources = found
        item.caption_sources_read = True
        title = first_caption(found[FIELD_TITLE])
        description = first_caption(found[FIELD_DESCRIPTION])
        item.existing_title = title
        item.existing_description = description
        item.existing_keywords = context.existing_keywords
        item.existing_copyright = context.existing_copyright
        item.field_sources = context.field_sources
        item.field_sources_read = True
        item.loaded = True
        file_keywords = parse_keyword_lines(
            keywords_to_text(keyword_lines(context.existing_keywords)),
        )
        if item.compare_on_load:
            note_edits_against_file(
                item,
                title=title or "",
                description=description or "",
                keywords=file_keywords,
            )
        if not item.has_proposal and not item.working_seeded and not item.edited:
            # Seed the editable copy from the existing values so a file can be edited and saved
            # without generating first. Same rendering as the Existing column, so the two match.
            # Once only: a save marks the photo for a reread, and that reread must not put the
            # file's values over edits made since.
            item.working_seeded = True
            # Normalized as the pane's commit normalizes, or merely viewing a photo whose camera
            # padded its caption with spaces would count as an edit.
            item.title = normalized_text(title)
            item.description = normalized_text(description)
            item.keywords = file_keywords

    def _ensure_caption_sources(self, item: PhotoItem, *, et: ExifToolHelper | None = None) -> None:
        """Read per-file caption provenance for a photo generated before it was opened."""
        if item.caption_sources_read:
            return
        item.existing_caption_sources = read_caption_values(item.path, et=et)
        item.caption_sources_read = True

    def _ensure_field_sources(self, item: PhotoItem, *, et: ExifToolHelper | None = None) -> None:
        """Read the tags the Copyright row needs, for a photo generated before it opened."""
        if item.field_sources_read:
            return
        tags = field_tags_to_read(self._copyright_dialog.fields)
        item.field_sources = read_field_sources([item.path], tags, et=et)[item.path]
        item.field_sources_read = True

    def _ensure_sources(self, item: PhotoItem, *, et: ExifToolHelper | None = None) -> None:
        if item.sources_read:
            return
        item.existing_sources = read_metadata_sources(item.path, et=et)
        item.sources_read = True

    def _show_empty(self) -> None:
        """Show the idle placeholder page instead of an empty detail form, and clear selection."""
        self._current = None
        self._detail.close_photo()
        self._empty_message.setText(_(_EMPTY_PICK) if self._items else _(_EMPTY_START))
        self._right.setCurrentIndex(_PAGE_EMPTY)
        # Nothing is open, so Back should return to the last place rather than step past it.
        self._history.leave()
        self._refresh_nav()

    def _commit_current(self) -> None:
        """Copy the visible editable fields back onto the photo on show."""
        self._detail.commit()
        item = self._current
        if item is not None and recheck_foreign_terms(item):
            # A hand fix of the flagged words clears the flag, and with it the photo's place in the
            # mixed-script filter and in the pass that would generate it again.
            self._detail.refresh_review_note()
            self._refresh_status_cell(item)

    # --- back, forward, and up --------------------------------------------------------------------

    def _go_back(self) -> None:
        """Return to the place shown before this one."""
        self._count("go_back")
        self._walk_history(self._history.back)

    def _go_forward(self) -> None:
        """Undo a Back: return to the place it stepped away from."""
        self._count("go_forward")
        self._walk_history(self._history.forward)

    def _walk_history(self, step: Callable[[], Location | None]) -> None:
        """
        Show the next place *step* offers, skipping any that has since left the list.

        Places leave the history as their photos leave the list (see ``_rebuild_tree``), so the skip
        is only a safety net.
        """
        while (location := step()) is not None:
            if self._location_exists(location):
                self._show_location(location)
                return
        self._refresh_nav()

    def _go_up(self) -> None:
        """Show the grid of the folder holding what is open, the way Finder goes up a level."""
        self._count("go_up")
        location = self._history.current
        folder = self._enclosing_folder(location) if location is not None else None
        if folder is None:
            self._status.setText(_("Nothing above this in the list."))
            return
        self._show_location(Location(path=folder, is_dir=True))

    def _show_location(self, location: Location) -> None:
        """
        Open *location*, highlighting its tree row when it has one.

        The highlight is set without re-entering ``_on_current_changed``, since the pane is opened
        right below. A folder often has no row to highlight: the flat list has none at all, and the
        nested one can collapse a single-child chain away, so the selection is cleared instead.
        """
        self._syncing = True
        try:
            self._tree.setCurrentItem(self._tree.row_for(location))
        finally:
            self._syncing = False
        self._open_location(location)

    def _location_exists(self, location: Location) -> bool:
        """
        Whether *location* is still something the window can open.

        Asked of the photos, not of the tree rows: a folder is a real place whenever the list holds
        anything under it, whether or not this view happens to draw a row for it.
        """
        if location.is_dir:
            return bool(paths_under(self._item_paths(), location.path))
        return str(location.path) in self._items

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
        if self._flat_list():
            # The photos on this one's drive: two drives share no folder at all, which left Up
            # nowhere to go from any photo.
            anchor = location.path.anchor
            root = photo_root(path for path in self._item_paths() if path.anchor == anchor)
            return folder if root is not None and folder.is_relative_to(root) else None
        while True:
            if self._tree.has_folder_row(folder):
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
            self._back_action,
            target=behind,
            hint=(
                tooltip("Back to {place}.", place=location_crumb(behind))
                if behind is not None
                else tooltip("Nothing to go back to yet.")
            ),
        )
        self._apply_nav_state(
            self._forward_button,
            self._forward_action,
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
        if enabled and not self._write_fields_chosen():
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

    def _save_options(self) -> SaveOptions:
        """Snapshot the save toggles, so a background write never has to read a widget."""
        return self._save_options_menu.options(
            copyright_fields=self._copyright_dialog.fields,
            verbatim=self._verbatim_spellings(),
        )

    def _verbatim_spellings(self) -> dict[str, str] | None:
        """
        Return the vocabulary's own spelling of every term, or None when there is no vocabulary.

        A save merges keywords through the same step the CLI does, which title-cases anything fully
        lower case. A catalog that writes "gegenlicht" means it, so its spellings are handed over
        untouched; without this the window would write the near-duplicate the vocabulary prevents.
        """
        vocabulary = self._keyword_rules_dialog.vocabulary
        return vocabulary.exact if vocabulary else None

    def _write_fields_chosen(self) -> bool:
        """Report whether a save would write anything: a picked field, or the copyright block."""
        return self._save_options().writes_anything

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
        # A new template can read tags the last one did not ({city}, say): what each photo's
        # sources hold was read for the old one, so it is read again, the open photo at once.
        fields = self._copyright_dialog.fields
        # A template half typed (fields is None) reads nothing new, and a template that only
        # drops tags needs no read: what was read still covers it. Only new tags cost a read,
        # which then happens once, not on every keystroke.
        tags = set(field_tags_to_read(fields)) if fields is not None else set()
        known = set(self._field_tags_read or ())
        if fields is not None and not tags <= known:
            self._field_tags_read = tuple(sorted(tags | known))
            for item in self._items.values():
                item.field_sources_read = False
            current = self._current
            # Not "loaded": a save marks the open photo for a reread, and it is still on screen.
            if current is not None and not current.metadata_unreadable:
                self._ensure_field_sources(current)
        self._detail.refresh_planned_copyright()

    def _preview_year(self) -> int:
        """
        Return the year the preview stands for: the open photo's, else this one.

        A photo's capture date is already in hand once it has been opened, and showing the year of
        the photo on screen is what makes a wrong template obvious.
        """
        item = self._current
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
        self._session_journal = None
        # Typing in the open photo is kept: committed now, it survives the reload below.
        self._commit_current()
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
            item.loaded = False
            item.metadata_unreadable = False
            item.caption_sources_read = False
            item.field_sources_read = False
            item.sources_read = False
            self._refresh_status_cell(item)
            touched = True
        if not touched:
            return
        self._scan.start()
        if self._current is not None and str(self._current.path) in images:
            # Only a photo the undo changed needs its Existing column read again.
            self._show_item(self._current)

    def _on_undo_idle(self) -> None:
        """Give back what an undo held: the photo's buttons, Retry, and a queued watch batch."""
        if self._closing or self._busy():
            return
        self._detail.refresh_buttons()
        # Not the whole status line: it holds the undo's own report.
        self._run_bar.retry_button.setEnabled(self._has_failures())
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
        bar.generate_requested.connect(lambda use_cache: self._generate(use_cache=use_cache))
        bar.save_requested.connect(self._save_selected)
        bar.retry_requested.connect(self._retry_failed)
        bar.cancel_requested.connect(self._cancel_generation)
        return bar

    def _open_undo_journal(self) -> UndoJournal | None:
        """
        Open a journal for the batch about to be written, or None when recording is switched off.

        One journal per batch, the way the CLI writes one per run: undoing then puts back exactly
        the batch you regret rather than everything this window has ever written. The file is only
        created once something is actually recorded.
        """
        return open_journal(
            datetime.now(tz=UTC),
            enabled=self._settings_menu.records_undo,
        )

    def _single_save_journal(self) -> UndoJournal | None:
        """
        Return the journal that photo-by-photo saves share, opening it on the first one.

        A batch save is a run and gets a journal of its own, but clicking Save on one photo at a
        time is not fifty runs: journals are pruned to the fifty most recent, so a session spent
        reviewing photo by photo would push every command-line run out of the undo list. All of a
        session's single saves therefore land in one journal, which is also what "undo what I did
        just now" means when that is how you were working.
        """
        if not self._settings_menu.records_undo:
            return None
        if self._session_journal is None:
            self._session_journal = self._open_undo_journal()
        return self._session_journal

    def _apply_write_result(self, item: PhotoItem, job: SaveJob, *, ok: bool) -> None:
        """Fold one finished write into its item: the status word, Type, Tagged, and open pane."""
        apply_write_result(item, job, ok=ok)
        self._refresh_status_cell(item)
        if self._current is not item:
            return
        if ok:
            # Refresh only the Existing column and derived views so background saves never wipe
            # edits the user is actively typing into the New column.
            self._detail.refresh_after_save(item)
        else:
            self._detail.update_error(item)

    def _save_current(self) -> None:
        self._count("save_one")
        if self._current is None or self._busy():
            return
        if not self._write_fields_chosen():
            self._status.setText(_(PICK_A_FIELD))
            return
        if self._current.metadata_unreadable:
            self._status.setText(
                _(
                    "Could not read the metadata of {name}, so it was not saved: a save would "
                    "replace the keywords it already has. See Help > Open Logs.",
                ).format(name=self._current.path.name),
            )
            return
        self._commit_current()
        item = self._current
        options = self._save_options()
        # One photo is one job for the batch's worker: the write is ExifTool work, seconds on a
        # network share, and the window froze for it when it ran in the click handler.
        self._single_save_worker = SaveWorker(
            [build_save_job(item, options)],
            options=options,
            journal=self._single_save_journal(),
        )
        self._single_save_worker.file_done.connect(self._on_single_save_done)
        self._single_save_worker.finished.connect(self._on_single_save_finished)
        self._set_running(running=True)
        # Nothing to cancel: the write of one photo cannot stop once it started.
        self._run_bar.cancel_button.setEnabled(False)
        self._status.setText(_("Saving {name}...").format(name=item.path.name))
        self._single_save_thread = start_in_thread(self, self._single_save_worker)

    def _on_single_save_done(self, path: str, ok: bool, job: SaveJob, kept: bool) -> None:  # noqa: FBT001 - Qt signal slot arguments.
        """Fold the write of Save This Photo into its photo, and report it in the status line."""
        item = self._items.get(path)
        if item is None:
            return
        # Counted as a batch save counts: a stamp alone is no review, and a photo that kept its
        # notice wrote nothing. Both were counted as full saves.
        self._usage.saved_single(
            item,
            ok=ok,
            now=time.monotonic(),
            stamp_only=not reports_status(item, job),
            kept=kept,
        )
        # Asked before the write is folded in: it compares the clear with where the fields were.
        left_in_photo = ok and clear_left_in_photo(item, job)
        self._apply_write_result(item, job, ok=ok)
        self._tree.resort()
        self._update_status()
        # Set after _update_status() so the per-photo result stays visible in the status bar.
        name = item.path.name
        if left_in_photo:
            self._status.setText(
                _(
                    "Saved {name}, but the image file still holds what you cleared, and a sidecar "
                    "cannot hide it. To remove it, save with Save Options > Write To > into the "
                    "image file.",
                ).format(name=name),
            )
        else:
            self._status.setText(
                _("Saved {name}.").format(name=name)
                if ok
                else _("Failed to save {name}.").format(name=name),
            )

    def _on_single_save_finished(self) -> None:
        """Free the finished save of one photo and give the window back."""
        if self._closing:
            return  # closeEvent waits for the thread itself
        self._teardown_single_save()
        self._set_running(running=False)
        # A watch batch found while the photo was written waited for it.
        self._watch.take_queued()

    def _teardown_single_save(self) -> None:
        """Wait for the save of one photo to end, and free its thread and worker."""
        if self._single_save_worker is not None:
            self._single_save_worker.disconnect(self)
            self._single_save_worker.deleteLater()
            self._single_save_worker = None
        if self._single_save_thread is not None:
            # A write half done must finish: the thread is joined, not detached.
            join_thread(self._single_save_thread)
            self._single_save_thread = None

    def _save_selected(self) -> None:
        self._count("save")
        if not self._write_fields_chosen():
            self._status.setText(_(PICK_A_FIELD))
            return
        self._commit_current()
        options = self._save_options()
        targets = photos_to_save(self._items.values(), options)
        if not targets:
            self._status.setText(
                _(
                    "No checked photos have a proposal to save. To stamp only a copyright, fill in "
                    "Settings > Copyright.",
                ),
            )
            return
        self._run_save(targets)

    def _run_save(self, items: list[PhotoItem]) -> None:
        """
        Write *items* on a background thread, reporting each file as it lands.

        Writing hundreds of photos inline blocked the event loop for minutes: the window stopped
        repainting and the OS showed its busy cursor, which is indistinguishable from a hang. The
        work now runs off the UI thread behind the same progress bar and clock a generation run
        uses.
        """
        if self._busy():
            return
        if self._usage.run is None:
            self._start_run(JOB_SAVE, TRIGGER_BATCH, items)
        else:
            # The save a finished generation chains: part of that run.
            self._usage.run.save_begun(time.monotonic())
        options = self._save_options()
        jobs = [build_save_job(item, save_options_for(item, options)) for item in items]
        self._save_jobs = {str(job.path): job for job in jobs}
        self._saved_ok = 0
        for item in items:
            # A stamp on a photo that was never generated keeps its status (see reports_status),
            # so a cancelled save cannot turn a FAILED photo into a PENDING one either.
            if reports_status(item, self._save_jobs[str(item.path)]):
                mark_working(item)
                self._refresh_status_cell(item)
        self._cancelling = False
        self._set_running(running=True, total=len(jobs))
        self._status.setText(
            ngettext("Saving {n} photo...", "Saving {n} photos...", len(jobs)).format(n=len(jobs)),
        )

        self._save_journal = self._open_undo_journal()
        self._save_worker = SaveWorker(jobs, options=options, journal=self._save_journal)
        self._save_worker.file_done.connect(self._on_save_done)
        self._save_worker.finished.connect(self._on_save_finished)
        self._save_thread = start_in_thread(self, self._save_worker)

    def _on_save_done(
        self,
        path: str,
        ok: bool,  # noqa: FBT001 - Qt signal argument
        resolved_job: SaveJob | None = None,
        kept: bool = False,  # noqa: FBT001, FBT002 - Qt signal argument
    ) -> None:
        """Fold one finished write into its item and tick the progress bar."""
        item = self._items.get(path)
        job = resolved_job if resolved_job is not None else self._save_jobs.get(path)
        if item is None or job is None:
            return
        stamp_only = not reports_status(item, job)
        self._usage.saved(item, ok=ok, now=time.monotonic(), stamp_only=stamp_only, kept=kept)
        self._apply_write_result(item, job, ok=ok)
        self._saved_ok += int(ok)
        self._run_bar.advance()
        self._update_status()

    def _on_save_finished(self) -> None:
        """Report the batch tally and put the window back into its idle state."""
        if self._closing:
            # closeEvent already tore the thread down; this queued signal must not touch widgets
            # on a window that is going away.
            return
        total = len(self._save_jobs)
        if self._usage.run is not None:
            self._usage.run.save_ended(time.monotonic())
        # A cancelled save leaves the un-written photos marked WORKING; free them so they look
        # ready-again rather than stuck.
        self._reset_working()
        self._save_jobs = {}
        self._tree.resort()
        self._teardown_save_thread()
        if self._save_journal is not None and self._save_journal.entries:
            logger.info(
                "gui_undo_journal_written",
                file=str(self._save_journal.path),
                entries=self._save_journal.entries,
            )
        self._save_journal = None
        # Whatever the generation that chained this save had to report, consumed either way so a
        # later manual save never repeats it.
        note, self._save_note = self._save_note, ""
        cancelled = self._cancelling
        # Last, so the tally is not overwritten by the per-file status refresh above.
        self._status.setText(save_tally(self._saved_ok, total, cancelled=cancelled, note=note))
        self._cancelling = False
        if cancelled:
            # _reset_working just put the photos this batch never reached back to READY, which is
            # exactly what a chained save looks for. Chaining on would rewrite the photos the
            # user stopped it from writing. The watch itself keeps running, so what it queued
            # meanwhile goes ahead, as after a Cancel between the steps of a chain.
            self._chain.finish()
            self._finish_run(telemetry.OUTCOME_CANCELLED)
            self._watch.take_queued()
            return
        # Same as a finished generation: the alert is for the run nobody was watching.
        self._settings_menu.notify_run_finished(self._status.text())
        self._continue_after_run()

    def _teardown_save_thread(self, *, closing: bool = False) -> None:
        """
        Join the save thread and release both it and its worker.

        No time limit, closing included: the window asked the worker to stop first, so the wait is
        for the photo being written, and cutting that write loose would leave it half done.
        """
        if self._save_worker is not None:
            self._save_worker.disconnect(self)
            self._save_worker.deleteLater()
        if self._save_thread is not None:
            join_thread(self._save_thread)
            self._save_thread = None
        self._save_worker = None
        if not closing:
            self._set_running(running=False)

    # --- generation, and the passes, harmonization, and save a finished run may chain -------------

    def _generate(self, *, use_cache: bool = True) -> None:
        self._count("generate" if use_cache else "skip_cache")
        selected = [item for item in self._items.values() if item.selected]
        if not selected:
            self._status.setText(_("Check at least one photo first."))
            return
        self._run_generation(selected, use_cache=use_cache)

    def _generate_current(self, *, use_cache: bool = True, trigger: str = TRIGGER_SINGLE) -> None:
        self._count("hint_enter" if trigger == TRIGGER_HINT else "generate_one")
        if not use_cache:
            self._count("skip_cache")
        if self._current is None:
            self._status.setText(_("Open a photo to generate it."))
            return
        self._run_generation([self._current], use_cache=use_cache, trigger=trigger)

    def _retry_failed(self) -> None:
        self._count("retry_failed")
        failed = failed_generations(self._items.values())
        if not failed:
            self._status.setText(_("No failed photos to retry."))
            return
        self._run_generation(failed, trigger=TRIGGER_RETRY)

    def _run_generation(
        self,
        items: list[PhotoItem],
        *,
        use_cache: bool = True,
        extra_pass: str | None = None,
        refresh: bool = False,
        trigger: str = TRIGGER_BATCH,
    ) -> None:
        if self._busy() or not items:
            return
        # An extra pass asks what its batch asked: the window's settings may have changed since.
        plan = self._chain.plan if extra_pass is not None else None
        if plan is None:
            user_prompt = self._configured_user_prompt(trigger)
            if user_prompt is None:
                if extra_pass is not None:
                    self._end_run_without_pass()
                return
            plan = self._generation_plan(user_prompt, use_cache=use_cache, trigger=trigger)
        # Fold the open photo's visible edits (most importantly a just-typed hint) into its
        # state before the run reads it.
        self._commit_current()
        if extra_pass is None:
            # An extra pass is the same batch having another go at part of itself, so it keeps
            # the batch (and the passes still owed) the chain is working through, and adds to
            # that batch's tallies rather than reporting the closing line off its own handful.
            by_watch = trigger == TRIGGER_WATCH and self._watch.saves
            self._chain.begin(
                items,
                use_cache=use_cache,
                autosave=by_watch or self._autosave_action.isChecked(),
                autosave_by_watch=by_watch,
                plan=plan,
            )
            self._start_run(JOB_GENERATE, trigger, items, use_cache=use_cache)
        elif self._usage.run is not None:
            self._usage.run.pass_started(
                extra_pass,
                len(items),
                retry=extra_pass == RERUN_FAILED,
            )
        for item in items:
            # Edits made after this are the person's, typed while the run went on: its proposal
            # leaves them be (see _on_file_done).
            self._edits_at_start[str(item.path)] = item.edit_revision
            # permanent_failure stays until the photo's new outcome sets it: a photo cancelled
            # before its turn is still the hopeless one it was, and no unattended retry may take it.
            mark_working(item)
            self._refresh_status_cell(item)
        current = self._current
        if current is not None and current in items:
            # Clear a stale failure banner the moment its photo is re-queued.
            self._detail.update_error(current)
        self._cancelling = False
        self._set_running(running=True, total=len(items))
        # Kept so a pacing rest can report itself in the status line and hand it back afterwards.
        self._run_status_text = ngettext(
            "Generating {n} photo...",
            "Generating {n} photos...",
            len(items),
        ).format(n=len(items))
        self._status.setText(self._run_status_text)

        connection = plan.connection
        self._worker = GenerateWorker(
            connection.provider,
            connection.model,
            connection.api_base_url,
            [item.path for item in items],
            api_key=connection.api_key,
            cache_file=plan.cache_file,
            options=plan.options_for(
                {str(item.path): item.hint for item in items if item.hint},
                refresh=refresh,
            ),
        )
        self._worker.file_done.connect(self._on_file_done)
        self._worker.file_failed.connect(self._on_file_failed)
        self._worker.failed_usage.connect(self._on_failed_usage)
        self._worker.resting.connect(self._on_resting)
        self._worker.finished.connect(self._on_generate_finished)
        self._thread = start_in_thread(self, self._worker)

    def _generation_plan(
        self,
        user_prompt: str,
        *,
        use_cache: bool,
        trigger: str,
    ) -> GenerationPlan:
        """Read what a new batch is asked with off the window, once, as the batch begins."""
        inference_defaults = self._defaults.inference
        return GenerationPlan(
            connection=self._connection_bar.connection(),
            cache_file=self._settings_menu.active_cache_file() if use_cache else None,
            session_gap=self._keyword_rules_dialog.session_gap,
            options=GenerateOptions(
                output_language=self._settings_menu.output_language,
                vocabulary=self._keyword_rules_dialog.vocabulary,
                vocabulary_strict=self._keyword_rules_dialog.strict,
                repair_language=self._settings_menu.repair_language,
                pacing=self._pacing_dialog.plan,
                pacer=self._watch.pacer_for(trigger),
                jpeg_dimensions=self._model_image_size,
                jpeg_quality=inference_defaults.jpeg_quality,
                temperature=inference_defaults.temperature,
                max_tokens=inference_defaults.max_tokens,
                timeout_seconds=inference_defaults.timeout_seconds,
                frequency_penalty=inference_defaults.frequency_penalty,
                user_prompt=user_prompt,
                retries=self._retries(),
                max_new_keywords=self._defaults.output.max_keywords,
            ),
        )

    def _retries(self) -> int:
        """Return the retries per photo a model call from this window makes."""
        return gui_retries(self._raw_config, self._defaults.provider.retries)

    def _end_run_without_pass(self) -> None:
        """
        Close a run whose extra pass could not start; the batch itself was generated.

        The chain held the window for the pass, so without this the buttons stayed off, the run's
        telemetry never closed, and a watch never took the batches it queued meanwhile.
        """
        # The chain is over too: left as it was, its batch would be read by the next run.
        self._chain.finish()
        self._set_running(running=False)
        self._finish_run()
        self._watch.take_queued()

    def _configured_user_prompt(self, trigger: str = TRIGGER_BATCH) -> str | None:
        """
        Read the prompt file configured under [artifacts], or return the default prompt.

        Returns None (after warning the user) when a configured prompt_file cannot be read, matching
        the CLI instead of silently running with the built-in prompt. A watch gets the modal warning
        once: it may find a batch every minute, and nobody may be there to close each one.
        """
        prompt_file = self._defaults.artifacts.prompt_file
        if prompt_file is None:
            return DEFAULT_USER_PROMPT
        try:
            text = prompt_file.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError) as exc:
            # Not UTF-8 (a Latin-1 export, a binary picked by mistake) is unreadable here too.
            logger.error("gui_prompt_file_read_failed", file=str(prompt_file), error=str(exc))
            self._status.setText(
                _("Could not read the prompt file {file}.").format(file=prompt_file),
            )
            watch = self._watch.settings if trigger == TRIGGER_WATCH else None
            if watch is not None and watch is self._prompt_warned_watch:
                return None
            self._prompt_warned_watch = watch
            show_warning(
                self,
                _("Could not read the prompt file"),
                _("Could not read the configured prompt file {file}:\n{error}").format(
                    file=prompt_file,
                    error=exc,
                ),
            )
            return None
        return text or DEFAULT_USER_PROMPT

    def _on_failed_usage(self, input_tokens: int, output_tokens: int, total_tokens: int) -> None:
        """Fold tokens burned by retried model attempts before failure into the run tally."""
        if self._usage.run is not None:
            self._usage.run.add_failed_usage((input_tokens, output_tokens, total_tokens))

    def _on_resting(self, text: str) -> None:
        """Report a pacing rest, or put the run's own status line back once it ends."""
        self._status.setText(text or self._run_status_text)

    def _on_file_done(self, proposal: Proposal) -> None:
        item = self._items.get(str(proposal.path))
        if item is None:
            return
        if self._current is item:
            self._detail.commit()  # what is in the fields now, typed while the run went on
        start = self._edits_at_start.pop(str(item.path), item.edit_revision)
        # Normalizing the proposal runs the save's own merge, which must not re-capitalize a
        # catalog's terms, so the vocabulary spellings ride along.
        plan = self._chain.plan
        apply_proposal(
            item,
            proposal,
            # The spellings of the vocabulary the batch asked with, not of one picked since.
            verbatim=plan.spellings if plan is not None else self._verbatim_spellings(),
            now=time.monotonic(),
            keep_edits=item.edit_revision != start,
        )
        self._chain.record_vocabulary(
            mapped=proposal.vocabulary_mapped,
            dropped=proposal.vocabulary_dropped,
        )
        self._usage.generated(str(item.path), proposal)
        self._refresh_status_cell(item)
        self._run_bar.advance()
        if self._current is item:
            self._detail.refresh_proposal(item)
        self._update_status()

    def _on_file_failed(
        self,
        path: str,
        message: str,
        kind: str = FAILURE_OTHER,
        error_type: str = "",
        permanent: bool = False,  # noqa: FBT001, FBT002 - Qt signal slot argument.
    ) -> None:
        if self._usage.run is not None:
            self._usage.run.failed(path, kind, error_type)
        item = self._items.get(path)
        if item is None:
            return
        item.status = FAILED
        item.error = message
        # A generation failed now, whatever an earlier save did: Retry Failed must offer it.
        item.save_failed = False
        item.permanent_failure = permanent
        self._refresh_status_cell(item)
        self._run_bar.advance()
        if self._current is item:
            self._detail.update_error(item)
        self._update_status()

    def _cancel_generation(self) -> None:
        """
        Ask whichever run is in flight to stop after the photo it is on.

        One Cancel button covers both runs (they never overlap): a model call and a metadata write
        are both uninterruptible once started, so cancelling takes effect at the next photo.
        """
        worker = self._worker or self._save_worker
        if worker is None:
            if self._pending_pass is not None or self._harmonize_thread is not None:
                # Between the chain's steps: nothing to stop mid-photo, so end it at the next step.
                self._count("cancel")
                self._chain_cancelled = True
                self._run_bar.cancel_button.setEnabled(False)
                if self._harmonize_thread is None:
                    self._end_chain()
            return
        self._count("cancel")
        self._cancelling = True
        worker.stop()
        self._run_bar.cancel_button.setEnabled(False)
        self._status.setText(_("Cancelling after the current photo finishes..."))

    def _on_generate_finished(self) -> None:
        if self._closing:
            # closeEvent already tore the thread down; this queued signal arriving afterwards
            # must not touch widgets on a window that is going away, or tear down twice.
            return
        if self._usage.run is not None and self._worker is not None:
            rested, rests = self._worker.rest_totals()
            self._usage.run.generation_ended(time.monotonic(), rested=rested, rests=rests)
        # A cancelled run leaves the un-started photos marked WORKING; free them so they look
        # queued-again rather than stuck, and report what actually got done.
        reset = self._reset_working()
        if self._cancelling:
            self._status.setText(
                ngettext(
                    "Cancelled. {n} photo not generated.",
                    "Cancelled. {n} photos not generated.",
                    reset,
                ).format(n=reset),
            )
        else:
            self._status.setText(self._generation_summary())
            # Only an unattended run is worth an alert: whoever pressed Cancel is already here.
            # An extra pass or a chained save still to come is part of the same job, so let the
            # end of that job raise the one alert rather than one per step.
            if self._next_pass() is None and not self._chained_save_targets():
                self._settings_menu.notify_run_finished(self._status.text())
        cancelled = self._cancelling
        self._cancelling = False
        self._tree.resort()
        self._teardown_thread()
        if cancelled:
            # Same reasoning as the cancelled save: harmonizing and then saving unattended is
            # more work on the batch the user just stopped. What the watch queued meanwhile is not.
            self._chain.finish()
            self._finish_run(telemetry.OUTCOME_CANCELLED)
            self._watch.take_queued()
            return
        self._after_generation()

    def _generation_notes(self) -> str:
        """Report what a run has to say beyond 'it ran': failures, vocabulary, what to re-read."""
        return self._chain.generation_notes(self._items)

    def _generation_summary(self) -> str:
        """Build the closing line: the run finished, what the vocabulary did, what to re-read."""
        return self._chain.generation_summary(self._items)

    def _after_generation(self) -> None:
        """
        Ask again, harmonize, then save: the steps a finished generation still owes the batch.

        Each one hands back here (or to :meth:`_continue_after_run`) when it ends, so the chain is
        the same whether a step runs or is switched off. Harmonization is what ``--session-gap``
        does inside a CLI run; here it lands on the proposals, before the review and before any save
        that follows, so the keywords you see are the ones a save would write.
        """
        if self._chain.chain_cancelled:
            self._end_chain()
            return
        if self._start_extra_pass():
            self._hold_for_chain()
            return  # the pass comes back through here when it ends
        if self._start_harmonize(announce=False, chained=True):
            self._hold_for_chain()
            return  # _on_harmonize_finished picks the chain back up
        self._continue_after_run()

    def _hold_for_chain(self) -> None:
        """
        Keep the window busy while the chain waits (the pause before a pass, or harmonization).

        The action buttons stay off, since _busy() would ignore their clicks, and Cancel stays on to
        end the chain there.
        """
        for button in (
            self._run_bar.generate_button,
            self._detail.generate_button,
            self._detail.save_button,
            self._run_bar.save_button,
            self._run_bar.retry_button,
        ):
            button.setEnabled(False)
        self._connection_bar.set_testable(enabled=False)
        self._test_action.setEnabled(False)
        self._harmonize_action.setEnabled(False)
        self._run_bar.cancel_button.setEnabled(True)

    def _end_chain(self) -> None:
        """Close a chain that Cancel stopped between its steps: no pass, and no chained save."""
        self._chain.end_cancelled_chain()
        self._pass_timer.stop()
        self._set_running(running=False)
        self._status.setText(_("Cancelled. Nothing else was generated or saved."))
        self._finish_run(telemetry.OUTCOME_CANCELLED)
        self._watch.take_queued()

    def _next_pass(self) -> str | None:
        """Name the next extra pass this batch owes, in order, or None when it owes none."""
        return self._chain.next_pass(self._items, wants_save=self._wants_chained_save())

    def _start_extra_pass(self) -> bool:
        """
        Queue the next extra pass this batch owes; report whether one was queued.

        Only for a run that writes by itself, where these are the two things a person would do
        before saving and nobody is there to do them: press **Retry Failed**, and generate again the
        odd photo whose text came back in two writing systems. Each pass runs once per batch, so a
        provider that is down, or a photo that really does show foreign text, cannot loop.
        """
        claimed = self._chain.claim_next_pass(self._items, wants_save=self._wants_chained_save())
        if claimed is None:
            return False
        name, targets = claimed
        self._status.setText(extra_pass_status(name, len(targets)))
        self._pass_timer.start()
        return True

    def _run_pending_pass(self) -> None:
        """Start the pass the pause was for, or pick the chain back up when it has no work left."""
        if self._closing:
            return
        # Asked again: Save After Generating may have been turned off during the pause.
        taken = self._chain.take_pending_pass(self._items, wants_save=self._wants_chained_save())
        if taken is None:
            return  # Cancel already ended the chain during the pause
        name, targets = taken
        if targets and not self._busy():
            # A mixed-script pass reads past the cache: the answer it is unhappy with is the one
            # stored there, so replaying it would not be asking again at all.
            run = self._usage.run
            self._run_generation(
                targets,
                use_cache=self._chain.batch_uses_cache,
                extra_pass=name,
                refresh=name == RERUN_MIXED_SCRIPT,
                # The batch's own trigger, so a watch batch's passes rest on the watch's pacer.
                trigger=run.trigger if run is not None else TRIGGER_BATCH,
            )
            return
        # Nothing left to do, or another run claimed the window during the pause. Either way the
        # chain carries on from where it was; a new run brings its own.
        self._after_generation()

    def _wants_chained_save(self) -> bool:
        """Report whether this batch writes its photos by itself (decided when it began)."""
        return self._chain.wants_save(setting_on=self._autosave_action.isChecked())

    def _chained_save_targets(self) -> list[PhotoItem]:
        """Pick the photos a finished generation writes without being asked a second time."""
        return self._chain.chained_save_targets(
            self._items,
            wants_save=self._wants_chained_save(),
            write_fields_chosen=self._write_fields_chosen(),
        )

    def _continue_after_run(self) -> None:
        """After a finished run: write what nobody will review, then take what the watch found."""
        if self._busy():
            return
        if targets := self._chained_save_targets():
            # The save is about to replace the generation's closing line, so carry what that line
            # said into it: an unattended run is read once, when it is over.
            self._save_note = self._generation_notes()
            # Written now, so a later step in the chain cannot write them a second time.
            self._generated_keys = []
            self._run_save(targets)
            return
        if self._wants_chained_save() and self._generated_keys and not self._write_fields_chosen():
            # Silence here would mean coming back to an unattended run that wrote nothing. Not
            # after the chained save itself, though: that line is the save's tally, and the fields
            # unchecked meanwhile say nothing about it.
            self._status.setText(_(PICK_A_FIELD))
        # Nothing more is chained, so whatever the run was, it is over, and the batch with it.
        self._chain.finish()
        self._set_running(running=False)
        self._finish_run()
        self._watch.take_queued()

    def _reset_working(self) -> int:
        """
        Free any photo still marked WORKING; return how many were reset.

        Each goes back to the status the run found it in (see :func:`release_working`). Used after a
        cancelled generation or save, so an interrupted photo reads as before rather than stuck.
        """
        reset = 0
        for item in self._items.values():
            if release_working(item):
                self._refresh_status_cell(item)
                if item is self._current:
                    # Queuing hid its failure banner; the photo is back as it was, banner and all.
                    self._detail.update_error(item)
                reset += 1
        return reset

    def _busy(self) -> bool:
        """
        Whether a run is in flight, counting the steps a finished generation still owes.

        A generation and a save never overlap. Neither may start in the pause before an extra pass
        or while harmonization runs: the chain would then carry on inside the new run, spend its
        pass there, and could lay the old run's harmonized keywords over the new run's photos. A
        click or a watch batch in that window waits, and the watch picks its queue up at the end.
        """
        return (
            self._thread is not None
            or self._save_thread is not None
            or self._single_save_thread is not None
            or self._pending_pass is not None
            or self._harmonize_thread is not None
            # An undo restores the very files a save or a watch batch would write. A preview
            # writes nothing, so it holds nothing back.
            or self._undo_dialog.writing()
        )

    def _has_failures(self) -> bool:
        """Report whether any photo's generation failed (a failed save is retried by saving)."""
        return bool(failed_generations(self._items.values()))

    def _set_running(self, *, running: bool, total: int = 0) -> None:
        """Switch the window between idle and busy: buttons, progress bar, and the clock."""
        self._run_bar.generate_button.setEnabled(not running)
        self._detail.generate_button.setEnabled(not running)
        self._detail.save_button.setEnabled(not running)
        self._run_bar.save_button.setEnabled(not running)
        self._run_bar.retry_button.setEnabled(not running and self._has_failures())
        self._connection_bar.set_testable(enabled=not running)
        self._test_action.setEnabled(not running)
        self._run_bar.cancel_button.setEnabled(running)
        # Harmonizing rewrites the proposals a run is still producing, so it waits its turn.
        self._harmonize_action.setEnabled(not running)
        if running:
            self._run_bar.start_clock(total)
        else:
            self._run_bar.stop_clock()

    def _teardown_thread(self, *, closing: bool = False) -> None:
        # deleteLater releases the C++ side of the thread and the (parentless, moved) worker;
        # dropping only the Python refs would leak both once per generation run.
        if self._worker is not None:
            self._worker.disconnect(self)
            self._worker.deleteLater()
        if self._thread is not None:
            if closing:
                # A model call cannot be interrupted, and waiting it out froze the closing window
                # for as long as the request took.
                release_thread(
                    self._thread,
                    timeout_ms=_GENERATE_CLOSE_TIMEOUT_MS,
                    detached_event="gui_generate_stop_timed_out",
                )
            else:
                join_thread(self._thread)
            self._thread = None
        self._worker = None
        if not closing:
            self._set_running(running=False)

    # --- shoot harmonization ----------------------------------------------------------------------

    def _harmonize_now(self) -> None:
        """Menu action: harmonize the proposals on hand, explaining when there is nothing to do."""
        self._count("harmonize_now")
        if self._keyword_rules_dialog.session_gap <= 0:
            self._status.setText(_("Set a session gap first: Settings > Keyword Rules."))
            return
        if self._start_harmonize(announce=True, chained=False):
            self._hold_for_chain()

    def _start_harmonize(self, *, announce: bool = True, chained: bool = False) -> bool:
        """
        Harmonize the generated proposals on a background thread; report whether it started.

        Grouping photos into shoots reads every capture time through exiftool, so it does not run in
        the click handler. Callers use the return value to know whether to wait for it.
        """
        # A chained harmonization ends its batch, so it groups shoots as the batch began.
        plan = self._chain.plan if chained else None
        gap = plan.session_gap if plan is not None else self._keyword_rules_dialog.session_gap
        if self._harmonize_thread is not None or self._busy() or gap <= 0:
            return False
        self._commit_current()
        keywords = {
            item.path: list(item.keywords) for item in self._items.values() if item.has_proposal
        }
        if not keywords:
            if announce:
                self._status.setText(harmonize_summary(HarmonizeResult()))
            return False
        self._harmonize_chained = chained
        self._harmonize_worker = HarmonizeWorker(
            keywords,
            gap_minutes=gap,
            output_language=(
                plan.options.output_language
                if plan is not None
                else self._settings_menu.output_language
            ),
        )
        self._harmonize_worker.done.connect(self._on_harmonize_done)
        self._harmonize_worker.finished.connect(self._on_harmonize_finished)
        self._harmonize_thread = start_in_thread(self, self._harmonize_worker)
        return True

    def _on_harmonize_done(self, result: HarmonizeResult) -> None:
        """Apply the harmonized keywords to their photos and report what moved."""
        if self._chain.chain_cancelled:
            # The worker only reads; nothing is on the photos until this applies its result. So
            # dropping it is all Cancel needs, and the keywords stay as the user last saw them.
            return
        # Typing in the open photo counts as an edit, which harmonization leaves alone.
        self._commit_current()
        applied = 0
        for key, keywords in result.keywords.items():
            item = self._items.get(key)
            if item is not None and apply_harmonized(item, list(keywords)):
                applied += 1
                recheck_foreign_terms(item)
                self._refresh_status_cell(item)
        if self._usage.run is not None:
            self._usage.run.harmonized += applied
        current = self._current
        if current is not None and str(current.path) in result.keywords and not current.edited:
            # The open photo's keyword box is showing what harmonization just replaced.
            self._detail.set_keywords(self._current.keywords)
            self._detail.refresh_review_note()
        self._status.setText(harmonize_summary(result, applied=applied))

    def _on_harmonize_finished(self) -> None:
        """Release the harmonization thread, then continue the chain only if it was chained."""
        if self._closing:
            return
        chained, self._harmonize_chained = self._harmonize_chained, False
        self._teardown_harmonize_thread()
        if not chained:
            if self._chain_cancelled:
                self._status.setText(_("Cancelled. No keywords were changed."))
            self._chain_cancelled = False
            self._set_running(running=False)
            self._watch.take_queued()
            return
        if self._chain_cancelled:
            self._end_chain()
            return
        self._continue_after_run()

    def _teardown_harmonize_thread(self) -> None:
        """
        Join the harmonization thread and release both it and its worker.

        Harmonizing reads every photo's capture time in one batched ExifTool call, which has no stop
        hook and takes as long as it takes: minutes over a network share. Closing the window used to
        sit out the whole of it with the UI frozen, so detach on a timeout the way the scan and the
        watch do. The worker only reads, and cutting its connections first means a detached one
        cannot report back into a window that has moved on.
        """
        if self._harmonize_worker is not None:
            self._harmonize_worker.disconnect(self)
            self._harmonize_worker.deleteLater()
        if self._harmonize_thread is not None:
            release_thread(
                self._harmonize_thread,
                timeout_ms=_HARMONIZE_STOP_TIMEOUT_MS,
                detached_event="gui_harmonize_stop_timed_out",
            )
            self._harmonize_thread = None
        self._harmonize_worker = None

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
        self._commit_current()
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
        if app is not None and self._focus_watched:
            app.focusChanged.disconnect(self._touch)
            self._focus_watched = False
        self._search_timer.stop()
        self._grid_refilter_timer.stop()
        self._pass_timer.stop()
        self._run_bar.stop_clock()
        if self._worker is not None:
            self._worker.stop()
        if self._save_worker is not None:
            self._save_worker.stop()
        self._watch.stop_worker()
        self._folder_grid.stop_thumbs(blocking=True)
        self._detail.stop_preview()
        self._scan.stop()
        self._teardown_thread(closing=True)
        self._teardown_save_thread(closing=True)
        self._teardown_single_save()
        self._teardown_harmonize_thread()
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
        if app is not None:
            app.focusChanged.connect(self._touch)
            self._focus_watched = True

    def _telemetry_settings(self) -> telemetry.Settings:
        """Snapshot the window's settings as the bounded values telemetry reports."""
        return self._telemetry.telemetry_settings()

    def _start_run(
        self,
        job: str,
        trigger: str,
        items: list[PhotoItem],
        *,
        use_cache: bool = True,
    ) -> None:
        """Open the run the window reports when it ends."""
        self._telemetry.start_run(job, trigger, items, use_cache=use_cache)

    def _finish_run(self, outcome: str | None = None) -> object:
        """Close the run in flight, if any, and send its beacon; returns the sending thread."""
        return self._telemetry.finish_run(outcome)

    def report_launch(self, startup_seconds: float) -> None:
        """Send the launch beacon: how long the window took to open, and what it opened with."""
        self._telemetry.report_launch(startup_seconds)

    def _report_close(self, *, unsaved: int) -> None:
        """Send the active run (if any) and the session beacon, and flush both."""
        self._telemetry.report_close(unsaved=unsaved)
