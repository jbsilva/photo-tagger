# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""GUI telemetry beacon builder, display-fact probe, and first-run disclosure dialog."""

import time
from dataclasses import dataclass
from typing import Any
lazy import threading
lazy from collections.abc import Callable, Iterable, Mapping

from loguru import logger
from PySide6 import __version__ as pyside_version
from PySide6.QtCore import Qt, QUrl, qVersion
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QAbstractScrollArea, QApplication, QMessageBox, QWidget

from photo_tagger import i18n, telemetry
from photo_tagger.config_file import config_file_kind
from photo_tagger.gui.common import TELEMETRY_DOCS_URL, VIEW_LIST, VIEW_TREE
from photo_tagger.gui.widgets import InputWatcher
from photo_tagger.gui_state.runs import WatchSettings
from photo_tagger.gui_state.usage import (
    GUI_BASELINE,
    JOB_GENERATE,
    GuiUsage,
    RunContext,
    RunTally,
    WindowFacts,
    gui_retries,
    window_settings,
)
from photo_tagger.i18n import _
from photo_tagger.providers import get_backend
from photo_tagger.settings import Defaults, known_config_keys
from photo_tagger.telemetry.facts import changed_settings, config_key_names, env_var_names
lazy from photo_tagger.fields import ExtraFields
lazy from photo_tagger.gui_state.connection import Connection
lazy from photo_tagger.gui_state.items import PhotoItem
lazy from photo_tagger.gui_state.settings_file import GuiConfigValues


# How the OS color scheme reads in the launch and session beacons.
_COLOR_SCHEMES: frozendict[Qt.ColorScheme, str] = frozendict(
    {Qt.ColorScheme.Dark: "dark", Qt.ColorScheme.Light: "light"},
)


@dataclass(slots=True, frozen=True)
class TelemetryHooks:
    """Read-only window accessors injected into :class:`GuiTelemetryReporter`."""

    connection: Callable[[], Connection]
    config_values: Callable[[], GuiConfigValues]
    telemetry_choice: Callable[[], tuple[bool, bool]]
    telemetry_consent: Callable[[], telemetry.Consent]
    turn_telemetry_off: Callable[[], None]
    output_language: Callable[[], str]
    uses_cache: Callable[[], bool]
    model_image_size: Callable[[], int]
    vocabulary_terms: Callable[[], int]
    copyright_fields: Callable[[], ExtraFields | None]
    watch_settings: Callable[[], WatchSettings | None]
    sidecar_overrides_count: Callable[[], int]
    wants_chained_save: Callable[[], bool]
    flat_list: Callable[[], bool]


class GuiTelemetryReporter:
    """
    Collects window state snapshots and emits launch, run, and session beacons.

    Keeps the telemetry plumbing (display probing, config-diff reporting, first-run consent dialog,
    and thread flushing on close) separated from ``MainWindow``'s widget orchestration.
    """

    def __init__(  # noqa: PLR0913 - window state references plus TelemetryHooks.
        self,
        parent: QWidget,
        *,
        usage: GuiUsage,
        raw_config: Mapping[str, Any],
        defaults: Defaults,
        items: Mapping[str, PhotoItem],
        hooks: TelemetryHooks,
    ) -> None:
        """Bind read-only callables into the window; nothing is sent until a method is called."""
        self._parent = parent
        self._usage = usage
        self._raw_config = raw_config
        self._defaults = defaults
        self._items = items
        self._connection = hooks.connection
        self._config_values = hooks.config_values
        self._telemetry_choice = hooks.telemetry_choice
        self._telemetry_consent = hooks.telemetry_consent
        self._turn_telemetry_off = hooks.turn_telemetry_off
        self._output_language = hooks.output_language
        self._uses_cache = hooks.uses_cache
        self._model_image_size = hooks.model_image_size
        self._vocabulary_terms = hooks.vocabulary_terms
        self._copyright_fields = hooks.copyright_fields
        self._watch_settings = hooks.watch_settings
        self._sidecar_overrides_count = hooks.sidecar_overrides_count
        self._wants_chained_save = hooks.wants_chained_save
        self._flat_list = hooks.flat_list
        self._run_keys: list[str] = []
        self._input_watcher: InputWatcher | None = None
        self._focus_watched = False

    def watch_activity(self, widgets: Iterable[QWidget]) -> None:
        """
        Count keyboard and mouse use of *widgets* as time in use, and focus changes anywhere.

        A filter on the few widgets a review happens in, rather than one on the whole application:
        that would run Python for every event Qt delivers.
        """
        self._input_watcher = InputWatcher(self._touch, self._parent)
        for widget in widgets:
            widget.installEventFilter(self._input_watcher)
            if isinstance(widget, QAbstractScrollArea):
                widget.viewport().installEventFilter(self._input_watcher)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.focusChanged.connect(self._touch)
            self._focus_watched = True

    def stop_watching(self) -> None:
        """
        Let go of the focus signal as the window closes.

        The application outlives the window: its focus signal, left connected, would call into a
        window being destroyed.
        """
        app = QApplication.instance()
        if isinstance(app, QApplication) and self._focus_watched:
            app.focusChanged.disconnect(self._touch)
            self._focus_watched = False

    def _touch(self, *_args: object) -> None:
        """Count input as time in use; connected to signals, whose arguments do not matter."""
        self._usage.clock.touch(time.monotonic())

    def maybe_show_notice(self) -> None:
        """
        Show the one-time telemetry disclosure on the first run telemetry is active.

        Offers to turn telemetry off right here; otherwise it stays on and can be toggled later from
        the Settings menu.
        """
        if not self._telemetry_consent().send:
            return
        if not telemetry.notice_due(interface="gui"):  # already shown on an earlier run
            return
        box = QMessageBox(self._parent)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(_("Anonymous usage telemetry"))
        box.setText(_("Help improve Photo Tagger?"))
        box.setInformativeText(
            _(
                "Photo Tagger sends anonymous usage stats and crash reports. They show what to fix "
                "and improve first, so the app works better for the way you use it.\n\n"
                "Your photos, file names, and anything you write are never sent. You can change "
                "this anytime in Settings.",
            ),
        )
        keep = box.addButton(_("Keep Enabled"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(_("Turn It Off"), QMessageBox.ButtonRole.RejectRole)
        # A button and not a link in the text: the native alert of macOS shows plain text only.
        details = box.addButton(_("Show Details"), QMessageBox.ButtonRole.HelpRole)
        box.setDefaultButton(keep)
        box.exec()
        while box.clickedButton() is details:
            # A look at the page is no answer, but every button closes the box.
            QDesktopServices.openUrl(QUrl(TELEMETRY_DOCS_URL))
            box.exec()
        # Only now: until the dialog is closed, the notice has not been seen.
        telemetry.mark_notice_shown(interface="gui")
        if box.clickedButton() is not keep:
            self._turn_telemetry_off()

    def send(self, event: telemetry.Event, *, block: bool = False) -> threading.Thread | None:
        """Send one beacon under this window's toggle; returns the sending thread, if any."""
        enabled, opted_in = self._telemetry_choice()
        return telemetry.emit(event, enabled=enabled, opted_in=opted_in, block=block)

    def telemetry_settings(self) -> telemetry.Settings:
        """Snapshot the window's settings as the bounded values telemetry reports."""
        connection = self._connection()
        backend = get_backend(connection.provider)
        watching = self._watch_settings() or WatchSettings()
        inference = self._defaults.inference
        return window_settings(
            self._config_values(),
            WindowFacts(
                url=connection.api_base_url or backend.default_base_url,
                custom_url=connection.api_base_url is not None,
                api_key=bool(backend.resolve_api_key(connection.api_key)),
                cache=self._uses_cache(),
                jpeg_dimensions=self._model_image_size(),
                vocabulary_terms=self._vocabulary_terms(),
                copyright=self._copyright_fields(),
                watch_interval=watching.interval,
                watch_settle=watching.settle,
                sidecar_overrides=self._sidecar_overrides_count(),
                retries=gui_retries(self._raw_config, self._defaults.provider.retries),
                timeout_seconds=inference.timeout_seconds,
                temperature=inference.temperature,
                max_tokens=inference.max_tokens,
                frequency_penalty=inference.frequency_penalty,
                jpeg_quality=inference.jpeg_quality,
                hint_chars=len(inference.hint or ""),
                max_keywords=self._defaults.output.max_keywords or 0,
                custom_prompt=self._defaults.artifacts.prompt_file is not None,
                otel=self._defaults.log.otel,
                otel_content=self._defaults.log.otel_content,
                video_live_photos=self._defaults.video.video_live_photos,
                video_frames=self._defaults.video.video_frames,
                video_sheet_size=self._defaults.video.video_sheet_size,
                video_layout=self._defaults.video.video_layout,
            ),
        )

    def describe_run(self) -> RunContext:
        """Build the run context from the window's current settings."""
        settings = self.telemetry_settings()
        keys, unknown = config_key_names(self._raw_config, known_config_keys())
        connection = self._connection()
        return RunContext(
            provider=connection.provider,
            model=connection.model,
            output_language=self._output_language(),
            ui_language=i18n.current_language(),
            settings=settings,
            setup=telemetry.Setup(
                config_file=config_file_kind(),
                config_keys=keys,
                unknown_config_keys=unknown,
                env_vars=env_var_names(),
                changed=changed_settings(settings, GUI_BASELINE),
            ),
        )

    def run_context(self) -> RunContext:
        """Describe what a run starts with, degrading safely on any snapshot error."""
        try:
            return self.describe_run()
        except Exception as exc:  # noqa: BLE001 - any snapshot bug must not stop the window.
            logger.warning("telemetry_snapshot_failed", error=repr(exc))
            return RunContext(
                provider="",
                model="",
                output_language="",
                ui_language=i18n.current_language(),
                settings=telemetry.Settings(),
                setup=telemetry.Setup(),
            )

    def display_facts(self) -> telemetry.Display:
        """Describe the toolkit and the screen the window runs on."""
        screen = QApplication.primaryScreen()
        size = screen.size() if screen is not None else None
        scheme = QApplication.styleHints().colorScheme()
        if self._parent.isFullScreen():
            window = "full-screen"
        elif self._parent.isMaximized():
            window = "maximized"
        else:
            window = f"{self._parent.width()}x{self._parent.height()}"
        return telemetry.Display(
            qt_version=qVersion(),
            pyside_version=pyside_version,
            screen=f"{size.width()}x{size.height()}@{screen.devicePixelRatio():g}" if size else "",
            screens=len(QApplication.screens()),
            color_scheme=_COLOR_SCHEMES.get(scheme, ""),
            window=window,
        )

    def start_run(
        self,
        job: str,
        trigger: str,
        items: list[PhotoItem],
        *,
        use_cache: bool = True,
    ) -> None:
        """Open the run the window reports when it ends."""
        self.finish_run()
        self._run_keys = [str(item.path) for item in items]
        generating = job == JOB_GENERATE
        self._usage.start_run(
            RunTally(
                job=job,
                trigger=trigger,
                started=time.monotonic(),
                batch_size=len(items),
                context=self.run_context(),
                use_cache=use_cache,
                autosave=generating and self._wants_chained_save(),
                hinted=sum(1 for item in items if item.hint) if generating else 0,
                regenerated_flagged=(
                    sum(1 for item in items if item.foreign_terms) if generating else 0
                ),
            ),
        )

    def finish_run(self, outcome: str | None = None) -> threading.Thread | None:
        """Close the run in flight, if any, and send its beacon; returns the sending thread."""
        end = self._usage.run_end(
            self._run_keys,
            self._items,
            now=time.monotonic(),
            outcome=outcome,
        )
        if end is None:
            return None
        info = self._usage.finish_run(end)
        self._run_keys = []
        return self.send(info) if info is not None else None

    def report_launch(self, startup_seconds: float) -> None:
        """Send the launch beacon: how long the window took to open, and what it opened with."""
        context = self.run_context()
        self.send(
            telemetry.LaunchInfo(
                startup_seconds=startup_seconds,
                settings=context.settings,
                setup=context.setup,
                display=self.display_facts(),
            ),
        )

    def report_close(self, *, unsaved: int) -> None:
        """
        Send the run the window closed on, if any, then the session, and wait for both.

        The process exits right after closeEvent, so a beacon still on its daemon thread would be
        lost; flush waits for both within one budget, instead of one after the other.
        """
        run = self.finish_run(telemetry.OUTCOME_CANCELLED)
        session = self.send(
            self._usage.session_info(
                time.monotonic(),
                context=self.run_context(),
                unsaved=unsaved,
                closed_with_unsaved=bool(unsaved),
                view_mode=VIEW_LIST if self._flat_list() else VIEW_TREE,
                display=self.display_facts(),
            ),
        )
        telemetry.flush([run, session])
