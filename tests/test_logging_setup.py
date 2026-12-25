"""Tests for setup_logging."""

import io
import os
import sys
import time
from pathlib import Path

import pytest
from loguru import logger

from photo_tagger.config import default_log_folder
from photo_tagger.logging_setup import prune_logs, setup_logging


def test_setup_logging_creates_log_folder(tmp_path: Path) -> None:
    """File logging creates the log folder and writes at least one file."""
    folder = tmp_path / "logs"
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=folder)
    logger.info("hello")
    logger.complete()
    assert folder.exists()
    files = list(folder.glob("*-photo_tagger.log"))
    assert files, "expected a log file to be created"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="0o600 is a POSIX permission concept; Windows ACLs do not map onto it",
)
def test_setup_logging_creates_the_log_file_owner_only(tmp_path: Path) -> None:
    """
    The log file is created 0600 so DEBUG-level records are not world-readable.

    DEBUG logs carry the `extra` context (file paths, provider URLs); on a shared multi-user
    machine, default OS permissions would let any other local user read them.
    """
    folder = tmp_path / "logs"
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=folder)
    logger.info("hello")
    logger.complete()
    log_file = next(iter(folder.glob("*-photo_tagger.log")))
    expected_mode = 0o600
    assert log_file.stat().st_mode & 0o777 == expected_mode


def test_setup_logging_survives_a_failure_to_create_the_file_owner_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hardening the log file's permissions is best-effort: a failure must not abort setup."""

    def _exploding_open(*_a: object, **_k: object) -> int:
        msg = "unsupported filesystem"
        raise OSError(msg)

    monkeypatch.setattr(os, "open", _exploding_open)
    folder = tmp_path / "logs"
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=folder)  # no raise
    logger.info("hello")
    logger.complete()
    assert list(folder.glob("*-photo_tagger.log"))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX file modes")
def test_the_log_file_is_owner_only_before_loguru_opens_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chmod after loguru opened the file left it readable to others for a moment."""
    modes: list[int] = []
    add = logger.add

    def _add(sink: object, **kwargs: object) -> int:
        if isinstance(sink, Path):
            modes.append(sink.stat().st_mode & 0o777)
        return add(sink, **kwargs)  # type: ignore[call-overload,no-any-return, ty:no-matching-overload]

    monkeypatch.setattr(logger, "add", _add)
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=tmp_path / "logs")

    assert modes == [0o600]


def test_setup_logging_writes_json_records(tmp_path: Path) -> None:
    """File logs are NDJSON: one parseable record per line, extra fields included."""
    import json  # noqa: PLC0415 - test-local parser.

    folder = tmp_path / "logs"
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=folder)
    logger.info("hello", answer=42)
    logger.complete()
    log_file = next(iter(folder.glob("*-photo_tagger.log")))
    record = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
    assert record["record"]["message"] == "hello"
    assert record["record"]["extra"]["answer"] == 42  # noqa: PLR2004  # fixture value


def test_the_log_file_keeps_a_record_with_a_file_name_that_is_not_utf8(tmp_path: Path) -> None:
    """The record that says why such a photo failed was dropped from the log."""
    import json  # noqa: PLC0415 - test-local parser.

    folder = tmp_path / "logs"
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=folder)
    logger.info("failed", file="photo-\udce9.jpg")
    logger.complete()
    log_file = next(iter(folder.glob("*-photo_tagger.log")))
    record = json.loads(log_file.read_text(encoding="utf-8"))
    assert record["record"]["extra"]["file"] == "photo-\udce9.jpg"


def test_configure_default_console_logging_caps_at_info() -> None:
    """
    Importing logging_setup has no global sink side effect; startup configures INFO explicitly.

    Runs in a subprocess so loguru starts with its untouched default handler.
    """
    import subprocess  # noqa: PLC0415 - test-local, fixed argv.
    import sys  # noqa: PLC0415

    code = (
        "from loguru import logger\n"
        "from photo_tagger.logging_setup import configure_default_console_logging\n"
        "configure_default_console_logging()\n"
        "logger.debug('hidden-debug')\n"
        "logger.info('visible-info')\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed argv, our own interpreter.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "hidden-debug" not in result.stderr
    assert "visible-info" in result.stderr
    # This stderr is a pipe, as in "photo-tagger ... 2> run.log": no color codes in the file.
    assert "\x1b[" not in result.stderr


def test_setup_logging_off_disables_handlers(tmp_path: Path) -> None:
    """OFF on both sinks leaves loguru with no handlers attached."""
    folder = tmp_path / "logs"
    setup_logging(file_log_level="OFF", console_log_level="OFF", log_folder=folder)
    # No file handler => the folder is never created.
    assert not folder.exists()


def test_setup_logging_adds_console_handler_without_file(tmp_path: Path) -> None:
    """A console level other than OFF attaches a stderr sink and skips the log folder."""
    folder = tmp_path / "logs"
    setup_logging(file_log_level="OFF", console_log_level="INFO", log_folder=folder)
    logger.info("on console only")
    logger.complete()
    # Console-only logging must not create the file log folder.
    assert not folder.exists()


def test_quiet_console_shows_context_only_when_present_and_keeps_tracebacks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No stray " | {}" on a bare warning, and logger.exception still prints its traceback."""
    from photo_tagger import logging_setup  # noqa: PLC0415

    logging_setup.quiet_console_logging()
    try:
        logger.info("hidden-info")
        logger.warning("bare-warning")
        logger.warning("with-context", file="a.jpg")
        try:
            msg = "boom"
            raise ValueError(msg)  # noqa: TRY301 - the traceback under test.
        except ValueError:
            logger.exception("read-failed")
    finally:
        logger.remove(logging_setup._CONSOLE_SINK.pop("id"))  # noqa: SLF001 - test cleanup.

    err = capsys.readouterr().err
    assert "hidden-info" not in err
    assert "bare-warning\n" in err
    assert "bare-warning |" not in err
    assert "with-context | {'file': 'a.jpg'}" in err
    assert "Traceback" in err
    assert "ValueError: boom" in err


def test_quiet_console_leaves_other_sinks_alone() -> None:
    """Going quiet swaps only the console sink, not a log file or a caller's own sink."""
    from photo_tagger import logging_setup  # noqa: PLC0415

    seen: list[str] = []
    other = logger.add(lambda message: seen.append(message.record["message"]), level="DEBUG")
    try:
        logging_setup.quiet_console_logging()
        logger.debug("still-recorded")
    finally:
        logger.remove(other)
        logger.remove(logging_setup._CONSOLE_SINK.pop("id"))  # noqa: SLF001 - test cleanup.

    assert seen == ["still-recorded"]


def _aged_log(folder: Path, name: str, days: float) -> Path:
    """Create a log file whose modification time is *days* in the past."""
    path = folder / name
    path.write_text("{}")
    old = time.time() - days * 86400
    os.utime(path, (old, old))
    return path


def test_setup_logging_deletes_the_logs_of_old_runs(tmp_path: Path) -> None:
    """
    Each run stamps a new file name, which loguru's retention never matches.

    So the logs of earlier runs are pruned at startup, or they pile up forever.
    """
    folder = tmp_path / "logs"
    folder.mkdir()
    old = _aged_log(folder, "20260101000000_0-1-photo_tagger.log", days=30)
    old_zip = _aged_log(folder, "20260101000000_0-2-photo_tagger.log.zip", days=30)
    recent = _aged_log(folder, "20261120000000_0-3-photo_tagger.log", days=2)
    unrelated = _aged_log(folder, "notes.txt", days=30)
    setup_logging(file_log_level="DEBUG", console_log_level="OFF", log_folder=folder)
    assert not old.exists()
    assert not old_zip.exists()
    assert recent.exists()
    assert unrelated.exists()


def test_prune_logs_reports_how_many_went(tmp_path: Path) -> None:
    """The count says what happened, so a caller can log it."""
    _aged_log(tmp_path, "a-photo_tagger.log", days=11)
    _aged_log(tmp_path, "b-photo_tagger.log", days=1)
    assert prune_logs(tmp_path) == 1


def test_the_cli_logs_to_the_state_folder_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run started in a photo folder must not leave a logs/ folder in the library."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert default_log_folder() == tmp_path / "state" / "photo-tagger" / "logs"


def test_console_sink_follows_a_swapped_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    """The progress bar swaps sys.stderr, and log lines must go through the swap, not past it."""
    import io  # noqa: PLC0415

    from photo_tagger import logging_setup  # noqa: PLC0415

    logging_setup.quiet_console_logging()
    try:
        swapped = io.StringIO()
        monkeypatch.setattr(sys, "stderr", swapped)
        logger.warning("after-the-swap")
    finally:
        logger.remove(logging_setup._CONSOLE_SINK.pop("id"))  # noqa: SLF001 - test cleanup.

    assert "after-the-swap" in swapped.getvalue()
    assert logging_setup._STDERR.isatty() is False  # noqa: SLF001 - a StringIO is no terminal.


def test_console_sink_drops_lines_when_there_is_no_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under pythonw sys.stderr is None, and a log line must not raise."""
    from photo_tagger import logging_setup  # noqa: PLC0415

    monkeypatch.setattr(sys, "stderr", None)
    sink = logging_setup._STDERR  # noqa: SLF001 - the sink object under test
    sink.write("lost")
    sink.flush()
    assert sink.isatty() is False


def test_no_color_turns_the_console_colors_off_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Our sink is not the stderr that loguru knows, so it never looked at NO_COLOR."""

    class _Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    def shown() -> str:
        terminal = _Terminal()
        monkeypatch.setattr(sys, "stderr", terminal)
        setup_logging("OFF", "INFO", Path("unused"))
        logger.info("hello")
        return terminal.getvalue()

    # What loguru looks at besides the sink, so the answer is the same on CI and in an IDE.
    for name in ("NO_COLOR", "FORCE_COLOR", "CI", "TF_BUILD", "GITHUB_ACTIONS", "PYCHARM_HOSTED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    try:
        assert "\x1b[" in shown()
        monkeypatch.setenv("NO_COLOR", "1")
        assert "\x1b[" not in shown()
    finally:
        logger.remove()
