# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
Start the desktop app: the environment, logging, and translations, then the window.

Everything here runs once per process, before (or around) the Qt event loop.
"""

import os
import sys
import time
from typing import TYPE_CHECKING

from loguru import logger
from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication

from photo_tagger import i18n, telemetry
from photo_tagger.config import otel_env_endpoint
from photo_tagger.config_file import load_config
from photo_tagger.errors import ObservabilityError
from photo_tagger.gui.common import LOG_FOLDER
from photo_tagger.gui.main_window import MainWindow
from photo_tagger.gui.style import app_icon, stylesheet
from photo_tagger.gui.threads import drain_detached_threads
from photo_tagger.gui_state.environment import ensure_path_dirs, login_shell_path
from photo_tagger.logging_setup import setup_logging
from photo_tagger.observability import configure_tracing
from photo_tagger.settings import load_defaults


if TYPE_CHECKING:
    from collections.abc import Callable


def launch(argv: list[str] | None = None) -> int:
    """Create the application, show the main window, and run the event loop."""
    started = time.monotonic()
    # A Finder/Dock launch inherits a minimal PATH, so graft on the PATH the user's login shell
    # would set. That recovers exiftool wherever their package manager put it (Homebrew, Nix,
    # MacPorts, ...). A no-op for a normal shell launch, where those dirs are already present.
    os.environ["PATH"] = ensure_path_dirs(os.environ.get("PATH", ""), login_shell_path())
    # File-only logging: the window carries the live status, so the terminal stays quiet, but a
    # durable log (with full tracebacks for failed photos) is written for the "Open logs" button.
    # Set up first: until then loguru's own DEBUG sink would print the config load to stderr.
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=LOG_FOLDER)
    # Read config.toml once for the entire launch sequence (exiftool, tracing, UI language, window).
    raw_config = load_config()
    defaults = load_defaults(raw_config)
    # And bridge a config-file exiftool path into the env var metadata reads (an exported var wins).
    if (exiftool_path := defaults.exiftool_path) is not None:
        os.environ.setdefault("PHOTO_TAGGER_EXIFTOOL", exiftool_path)
    # The GUI has no command line to pass --otel on, so tracing comes from the [log] table, and the
    # OTLP variables win as they do in the CLI. A misconfigured endpoint must not stop the window
    # from opening: the reason is logged and the app runs untraced, unlike the CLI, where the user
    # asked in this breath and deserves to be told the run will not be observed.
    log_defaults = defaults.log
    try:
        configure_tracing(
            enabled=log_defaults.otel,
            endpoint=otel_env_endpoint() or log_defaults.otel_endpoint,
            include_content=log_defaults.otel_content,
        )
    except ObservabilityError as exc:
        logger.warning("otel_setup_failed", error=str(exc))
    existing = QApplication.instance()
    arguments = argv if argv is not None else sys.argv
    app = existing if isinstance(existing, QApplication) else QApplication(arguments)
    app.setApplicationName("Photo Tagger")
    app.setApplicationDisplayName("Photo Tagger")
    app.setWindowIcon(app_icon())
    app.setStyleSheet(stylesheet())
    # Resolve the UI language before any widget is built: strings are baked at construction.
    # Qt's system locale is the hint of last resort; it knows the OS language even when no LANG
    # is exported (a Finder/Dock launch).
    configured = raw_config.get(i18n.CONFIG_KEY)
    language = i18n.activate(
        str(configured) if configured else None,
        system_hint=QLocale.system().name(),
    )
    # A Finder launch has no LANG, but Qt still knows the OS language for the beacons.
    telemetry.set_locale_hint(QLocale.system().name())
    if language != "en":
        # Also translate Qt's own stock strings (file dialogs, standard buttons). Best-effort:
        # PySide6 wheels may not ship every qtbase catalog.
        qt_translator = QTranslator(app)
        translations_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if qt_translator.load(QLocale(language), "qtbase", "_", translations_dir):
            app.installTranslator(qt_translator)

    crashes = _CrashReporter(config_enabled=defaults.telemetry.enabled)
    # Qt swallows exceptions raised inside slots (they reach sys.excepthook and the loop keeps
    # running), so an unhandled slot crash never propagates out of app.exec(). Chain a hook that
    # fires an anonymous crash beacon (type and stack trace, never the message) first.
    previous_hook = sys.excepthook

    def _crash_hook(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        crashes.report(exc, block=False)
        previous_hook(exc_type, exc, tb)  # type: ignore[arg-type]

    sys.excepthook = _crash_hook

    # The exit code, if startup or teardown raises before the event loop returns one.
    code = 1
    try:
        window = MainWindow(raw_config=raw_config, defaults=defaults)
        crashes.live_choice = window.telemetry_choice
        window.show()
        startup_seconds = time.monotonic() - started
        window.maybe_show_telemetry_notice()
        window.report_launch(startup_seconds)
        code = app.exec()
    except Exception as exc:
        # A crash outside the event loop (startup, teardown) kills the process; flush the beacon.
        crashes.report(exc, block=True)
        raise
    finally:
        sys.excepthook = previous_hook
        _drain_threads_or_exit(code)
    return code


class _CrashReporter:
    """Send a crash beacon under the telemetry toggle, once the disclosure has been shown."""

    def __init__(self, *, config_enabled: bool) -> None:
        """Start on the saved choice; the window's live toggle takes over once there is one."""
        self._config_enabled = config_enabled
        self.live_choice: Callable[[], tuple[bool, bool]] | None = None

    def report(self, exc: BaseException, *, block: bool) -> None:
        """
        Send *exc* as a crash beacon, if the toggle allows it.

        The live toggle, not the saved one: an opt-out whose save failed (a read-only home) must
        still hold for this session. emit_crash enforces the environment switches on top.
        """
        if self.live_choice is not None:
            enabled, opted_in = self.live_choice()
        else:
            enabled, opted_in = telemetry.gui_choice(config_enabled=self._config_enabled)
        if telemetry.notice_due(interface="gui"):
            # The window has not shown its disclosure yet, so nothing may be sent before it has.
            return
        telemetry.emit_crash(
            exc,
            interface="gui",
            command="gui",
            enabled=enabled,
            opted_in=opted_in,
            block=block,
        )


def _drain_threads_or_exit(code: int) -> None:
    """
    Wait a bounded time for the detached threads, then end the process at once if any still run.

    A thread stuck in an ExifTool call can run forever. Returning normally would then let
    interpreter shutdown destroy its QThread while it runs, and Qt aborts the process for that (an
    abort signal, exit code 134, and a crash report). os._exit ends the process without running any
    destructor, so nothing destroys the thread: the OS takes it down with the rest. It also skips
    atexit handlers and does not flush buffers, so the log sinks and the std streams are flushed
    first. The telemetry beacons were already flushed when the window closed.
    """
    running = drain_detached_threads()
    if not running:
        return
    logger.warning("gui_exit_threads_still_running", threads=running)
    # remove() closes every sink, which writes out what each one still holds.
    logger.complete()
    logger.remove()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:  # None under pythonw, which has no console
            stream.flush()
    os._exit(code)
