"""Loguru configuration shared by the CLI and any embedding caller."""

import contextlib
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
lazy from loguru import Record

lazy from photo_tagger.config import LogLevel


_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
    "{level: <8} | "
    "{name:<8}:{function:<25}:{line:>4} | "
    "{message:<40} | "
    "{extra}"
)

_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <7}</level> | "
    "<level>{message:<40.50}</level> | "
    "<yellow>{extra}</yellow>"
)


# Every sink is added with diagnose=False: loguru's default prints each frame's local variables
# into a traceback, and those hold request URLs, API keys, and the text of a photo's metadata.

# The id of the console sink this module added last, so a command can swap that one sink alone
# and leave every other sink (a log file, a test's capture, an embedding caller's own) in place.
_CONSOLE_SINK: dict[str, int] = {}
# The handler loguru installs on import: DEBUG to stderr, the console sink of a process that never
# configured one.
_LOGURU_DEFAULT_SINK = 0


class _CurrentStderr:
    """
    Write to whatever ``sys.stderr`` is at the time of the write, not at the time of the setup.

    The progress bar swaps ``sys.stderr`` for a proxy that prints above the bar. A sink holding the
    original stream writes past that proxy, and each log line tears the bar in two.
    """

    def write(self, message: str) -> None:
        """Send *message* to the current stderr; drop it when there is none (``pythonw``)."""
        if sys.stderr is not None:
            sys.stderr.write(message)

    def flush(self) -> None:
        """Flush the current stderr."""
        if sys.stderr is not None:
            sys.stderr.flush()

    def isatty(self) -> bool:
        """
        Answer for the current stderr, so loguru colors only a terminal by default.

        loguru looks at ``NO_COLOR`` only for the real stderr, not for a sink of our own.
        """
        return not os.environ.get("NO_COLOR") and sys.stderr is not None and sys.stderr.isatty()


_STDERR = _CurrentStderr()


def configure_default_console_logging() -> None:
    """Replace loguru's DEBUG default sink with an INFO console sink at app startup."""
    logger.remove()
    _CONSOLE_SINK["id"] = logger.add(
        _STDERR,
        diagnose=False,
        level="INFO",
        format=_CONSOLE_FORMAT,
    )


def _format_quiet_record(record: Record) -> str:
    """
    Lay out a warning as its message, its context only when it has any, and its traceback.

    A format given as a function gets no ``{exception}`` added by loguru, so it is added here, or a
    ``logger.exception`` would lose the traceback that says what went wrong.
    """
    if record["extra"]:
        return "{message} | {extra}\n{exception}"
    return "{message}\n{exception}"


def quiet_console_logging() -> None:
    """
    Swap the console sink for one that shows only warnings and errors, in a plain layout.

    For the commands whose output is the report (``show``, ``set``, ``undo``): the usual INFO stream
    would bury it, but a failed read must still reach the terminal. Only the console sink changes.
    """
    sink_id = _CONSOLE_SINK.pop("id", _LOGURU_DEFAULT_SINK)
    # Already removed (by setup_logging, or by whoever embeds us): nothing to swap out.
    with contextlib.suppress(ValueError):
        logger.remove(sink_id)
    _CONSOLE_SINK["id"] = logger.add(
        _STDERR,
        diagnose=False,
        level="WARNING",
        format=_format_quiet_record,
    )


# Log files older than this are deleted when a run starts.
_KEEP_LOG_DAYS = 10
_LOG_SUFFIX = "-photo_tagger.log"


def prune_logs(log_folder: Path, *, keep_days: int = _KEEP_LOG_DAYS) -> int:
    """
    Delete this app's log files older than *keep_days* in *log_folder*; return how many went.

    loguru's own ``retention`` only ever looks at files named like the current one, and each run
    stamps a new name, so without this the logs of earlier runs would pile up forever. Best-effort:
    a file that cannot be read or deleted is left alone.
    """
    cutoff = datetime.now(tz=UTC).timestamp() - keep_days * 86400
    removed = 0
    for path in log_folder.glob(f"*{_LOG_SUFFIX}*"):
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
    return removed


def setup_logging(
    file_log_level: LogLevel = "DEBUG",
    console_log_level: LogLevel = "INFO",
    log_folder: Path = Path("logs"),
) -> None:
    """
    Configure Loguru for both console and file logging.

    The file sink is serialized: each line is one JSON record (message, level, timestamp, and the
    structured ``extra`` fields), so the logs can be filtered and parsed with jq and friends instead
    of regexes.

    Args:
        file_log_level: Log level for file (use 'OFF' to disable)
        console_log_level: Log level for console (use 'OFF' to disable)
        log_folder: Directory where log files are stored
    """
    logger.remove()
    # The console first: a warning from setting up the file (an old log it cannot delete, a mode
    # it cannot set) must reach the terminal, not only the file it is about.
    if console_log_level != "OFF":
        _CONSOLE_SINK["id"] = logger.add(
            _STDERR,
            diagnose=False,
            level=console_log_level,
            format=_CONSOLE_FORMAT,
        )
    if file_log_level != "OFF":
        log_folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        prune_logs(log_folder)
        stamp = datetime.now(tz=UTC).strftime("%Y%m%d%H%M%S_%f")
        log_file = log_folder / f"{stamp}-{os.getpid()}{_LOG_SUFFIX}"
        # DEBUG-level records carry the `extra` context (file paths, provider URLs), so the file is
        # the owner's alone. It is created so before loguru opens it: a chmod after add() left a
        # moment in which another user could open the empty file and read, through that handle,
        # all that came later. A no-op on Windows, which has no POSIX permission bits; a file
        # rotated at 500 MB does not inherit this. Purely hardening, so a failure (an unsupported
        # filesystem) must not abort logging setup.
        try:
            os.close(os.open(log_file, os.O_CREAT | os.O_WRONLY, 0o600))
        except OSError as exc:
            logger.warning("log_file_create_failed", file=str(log_file), error=str(exc))
        logger.add(
            log_file,
            diagnose=False,
            level=file_log_level,
            format=_FILE_FORMAT,
            serialize=True,
            rotation="500 MB",
            compression="zip",
            # A file name that is not UTF-8 (Linux allows one) made loguru drop the whole record.
            errors="backslashreplace",
        )
