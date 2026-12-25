"""Tests for the app itself: doctor, gui, and what main() does when stdout goes away."""

import contextlib
import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Iterator

import pytest
from cli_helpers import _bounded_watch, _make_jpeg, _point_config_at, _settled_photo

from photo_tagger import diagnostics, telemetry
from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
    watch as cli_watch,
)
from photo_tagger.errors import BatchError
from photo_tagger.pipeline import BatchTotals


@pytest.fixture
def _host_video_check_left_out() -> Iterator[None]:
    """Keep the doctor tests off the host's PyAV: whether it is installed is not theirs to test."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    video = CheckResult("Video", ok=True, detail="PyAV 19.1.0, FFmpeg 9.1")
    with patch("photo_tagger.diagnostics.check_video", return_value=video):
        yield


@pytest.mark.parametrize(
    ("pyav", "shown"),
    [(None, "not installed (the video extra adds it)"), ("real", "PyAV ")],
)
def test_doctor_shows_the_video_row_with_and_without_the_extra(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pyav: str | None,
    shown: str,
) -> None:
    """Either way the row is there, and neither way fails the run."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    if pyav is None:
        monkeypatch.setitem(sys.modules, "av", None)
    else:
        pytest.importorskip("av")
    ok = [CheckResult("ExifTool", ok=True, detail="/usr/bin/exiftool")]
    with patch("photo_tagger.diagnostics.run_checks", return_value=ok):
        main_module.doctor(provider="lmstudio", model="m", url=None, api_key=None)

    assert shown in capsys.readouterr().out


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_exits_zero_when_all_checks_pass() -> None:
    """A clean checklist returns normally (cyclopts treats no SystemExit as exit 0)."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    ok = [CheckResult("ExifTool", ok=True, detail="/usr/bin/exiftool")]
    with patch("photo_tagger.diagnostics.run_checks", return_value=ok):
        # No SystemExit means success; _run_app would swallow one if raised.
        main_module.doctor(provider="lmstudio", model="m", url=None, api_key=None)


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_exits_one_when_a_check_fails() -> None:
    """A failing check makes the command raise SystemExit(1)."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    bad = [CheckResult("ExifTool", ok=False, detail="missing")]
    with (
        patch("photo_tagger.diagnostics.run_checks", return_value=bad),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.doctor(provider="lmstudio", model="m", url=None, api_key=None)
    assert exc_info.value.code == 1


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_honors_the_config_file_through_the_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Invoking the real subcommand picks up config-file defaults, as its docstring promises.

    The other doctor tests call the function directly with kwargs, which can never catch a
    ConfigFileSource regression specific to subcommands (say, config keys doctor has no flag for
    suddenly erroring, or the [provider] table not reaching --model).
    """
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    _point_config_at(
        tmp_path,
        monkeypatch,
        '[provider]\nmodel_name = "configured-model"\n\n[inference]\nmax_tokens = 500\n',
    )
    received: dict[str, Any] = {}

    def fake_run_checks(provider: str, model: str, **kwargs: Any) -> list[Any]:  # noqa: ANN401
        received["provider"] = provider
        received["model"] = model
        received.update(kwargs)
        return [CheckResult("ExifTool", ok=True, detail="ok")]

    with (
        patch("photo_tagger.diagnostics.run_checks", side_effect=fake_run_checks),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(["doctor"])

    assert received["model"] == "configured-model"
    assert received["provider"] == "lmstudio"  # untouched fields keep their built-in defaults


def test_gui_reports_missing_pyside6(capsys: pytest.CaptureFixture[str]) -> None:
    """Without the optional extra, the command exits 1 with a pip install hint."""

    def raise_import_error(_name: str) -> object:
        msg = "No module named 'PySide6'"
        raise ImportError(msg, name="PySide6")

    with (
        patch("photo_tagger.cli.app.importlib.import_module", raise_import_error),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.gui()
    assert exc_info.value.code == 1
    assert "photo-tagger[gui]" in capsys.readouterr().err


def test_gui_propagates_non_qt_import_errors(capsys: pytest.CaptureFixture[str]) -> None:
    """
    An ImportError from inside the gui module chain is not "PySide6 missing".

    Regression test: a broken transitive dependency used to be reported with the pip install hint,
    sending the user to reinstall an extra that was never the problem.
    """

    def raise_import_error(_name: str) -> object:
        msg = "cannot import name 'Broken' from 'somewhere.else'"
        raise ImportError(msg, name="somewhere.else")

    with (
        patch("photo_tagger.cli.app.importlib.import_module", raise_import_error),
        pytest.raises(ImportError, match=r"somewhere\.else"),
    ):
        main_module.gui()
    assert "photo-tagger[gui]" not in capsys.readouterr().err


def test_gui_launches_when_available() -> None:
    """When PySide6 is present, the command delegates to gui.launch() and exits with its code."""
    fake_gui = type("FakeGui", (), {"launch": staticmethod(lambda: 0)})
    with (
        patch("photo_tagger.cli.app.importlib.import_module", return_value=fake_gui),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.gui()
    assert exc_info.value.code == 0


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_notes_which_checks_failed(beacons: list[object]) -> None:
    """The doctor beacon carries fixed problem codes, never the details that name paths or URLs."""
    results = [
        diagnostics.CheckResult("ExifTool", ok=False, detail="/secret", problem="not-found"),
        diagnostics.CheckResult("Model", ok=True, detail="http://host:1234"),
    ]
    with (
        patch("photo_tagger.diagnostics.run_checks", return_value=results),
        patch("photo_tagger.diagnostics.render_report", return_value=False),
        pytest.raises(SystemExit),
    ):
        main_module.main(["doctor"])

    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert command.details == {"checks_failed": 1, "problems": "not-found"}


def test_main_handles_broken_pipe_without_crash_beacon(beacons: list[object]) -> None:
    """A closed stdout (piped to head) ends quietly: no crash beacon, but no success either."""
    crashes: list[object] = []
    app = MagicMock(side_effect=BrokenPipeError)
    app.__iter__.return_value = iter(["show"])
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        patch.object(main_module, "_stdout_is_closed", return_value=True),
        # The real one would point this test process's own fd 1 at devnull.
        patch.object(os, "dup2") as dup2,
    ):
        main_module.main(["show"])

    assert crashes == []
    dup2.assert_called_once()
    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert command.outcome != telemetry.OUTCOME_OK
    assert command.exit_code == main_module.CLOSED_PIPE_EXIT


@pytest.mark.parametrize(
    ("platform", "stops_quietly"),
    [("win32", True), ("linux", False)],
)
def test_main_takes_an_invalid_write_for_a_closed_pipe_on_windows_only(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    *,
    stops_quietly: bool,
) -> None:
    """Windows reports a closed pipe as an invalid argument; elsewhere that is a real fault."""
    crashes: list[object] = []
    refused = OSError(errno.EINVAL, "Invalid argument")
    app = MagicMock(side_effect=refused)
    app.__iter__.return_value = iter(["show"])
    monkeypatch.setattr(telemetry, "emit_crash", lambda exc, **_k: crashes.append(exc))
    monkeypatch.setattr(main_module, "app", app)
    # The real one would point this test process's own fd 1 at devnull.
    monkeypatch.setattr(os, "dup2", MagicMock())
    with patch.object(sys, "stdout") as stdout, patch.object(sys, "platform", platform):
        stdout.flush.side_effect = refused
        if stops_quietly:
            main_module.main(["show"])
        else:
            with pytest.raises(OSError, match="Invalid argument"):
                main_module.main(["show"])

    assert crashes == ([] if stops_quietly else [refused])


def test_a_json_reader_that_leaves_early_ends_the_command_quietly(tmp_path: Path) -> None:
    """A real pipe, as each system closes it: `show --json | head -n 1` is no crash."""
    for number in range(100):
        _make_jpeg(tmp_path / f"{number}.jpg")
    script = (
        "import contextlib, sys\n"
        "from photo_tagger.cli import app, fields\n"
        "from photo_tagger.metadata import FieldReading\n"
        "reading = FieldReading('Title', 'x' * 50_000, 'XMP-dc:Title', 'image')\n"
        "fields.managed_helper = lambda _et: contextlib.nullcontext()\n"
        "fields.read_fields = lambda *_args, **_kwargs: ([reading], None)\n"
        "app.main(sys.argv[1:])\n"
    )
    with subprocess.Popen(  # noqa: S603 - fixed sys.executable and arguments made here.
        [sys.executable, "-c", script, "show", "--input", str(tmp_path), "--json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # The stub that keeps beacons on this machine does not reach a child process.
        env={**os.environ, "PHOTO_TAGGER_TELEMETRY": "off"},
    ) as process:
        assert process.stdout is not None
        assert process.stderr is not None
        assert json.loads(process.stdout.readline())["fields"]
        process.stdout.close()
        errors = process.stderr.read().decode(errors="replace")

    assert process.returncode == 0, errors
    assert "Traceback" not in errors


@pytest.mark.parametrize("command", [[], ["watch"]])
def test_a_run_whose_json_reader_left_ends_as_any_closed_stdout_does(
    tmp_path: Path,
    command: list[str],
) -> None:
    """The batch keeps its books, and then the run ends quietly with exit 0, a watch too."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.jpg")
    totals = BatchTotals(total_files=2, interrupted=True, output_closed=True)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=BatchError(totals)) as process,
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch.object(main_module, "_stdout_is_closed", return_value=True),
        # The real one would point this test process's own fd 1 at devnull.
        patch.object(os, "dup2") as dup2,
    ):
        main_module.main([*command, "--input", str(inbox), "--json"])

    process.assert_called_once()
    dup2.assert_called_once()


def test_main_reports_a_broken_pipe_that_is_not_stdout() -> None:
    """A pipe to another program (ExifTool, say) breaking is a real crash, not a quiet exit."""
    crashes: list[object] = []
    app = MagicMock(side_effect=BrokenPipeError)
    app.__iter__.return_value = iter(["show"])
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        patch.object(main_module, "_stdout_is_closed", return_value=False),
        patch.object(os, "dup2") as dup2,
        pytest.raises(BrokenPipeError),
    ):
        main_module.main(["show"])

    assert len(crashes) == 1
    dup2.assert_not_called()


def test_stdout_counts_as_closed_only_when_its_flush_breaks() -> None:
    """The check flushes stdout: a broken pipe there means the reader left, anything else not."""
    with patch.object(sys, "stdout") as stdout:
        stdout.flush.side_effect = BrokenPipeError
        assert main_module._stdout_is_closed() is True  # noqa: SLF001 - the check under test.
        stdout.flush.side_effect = ValueError("I/O operation on closed file")
        assert main_module._stdout_is_closed() is False  # noqa: SLF001
        stdout.flush.side_effect = None
        stdout.fileno.side_effect = ValueError("a captured stdout has no file")
        assert main_module._stdout_is_closed() is False  # noqa: SLF001


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot poll a pipe")
def test_an_unbuffered_stdout_counts_as_closed_once_its_reader_left() -> None:
    """Under PYTHONUNBUFFERED the flush has nothing to send, so it never fails: ask the pipe."""
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb", buffering=0) as raw, patch.object(sys, "stdout", raw):
        assert main_module._stdout_is_closed() is False  # noqa: SLF001
        os.close(reader)
        assert main_module._stdout_is_closed() is True  # noqa: SLF001


@pytest.mark.parametrize("reader_left", [True, False])
def test_a_closed_pipe_of_windows_is_known_without_data_left_to_flush(
    *,
    reader_left: bool,
) -> None:
    """A write past the buffer, or with none, fails and keeps nothing, so a flush then succeeds."""
    crashes: list[object] = []
    refused = OSError(errno.EINVAL, "Invalid argument")
    app = MagicMock(side_effect=refused)
    app.__iter__.return_value = iter(["show"])
    stdout = MagicMock()
    stdout.write.side_effect = refused if reader_left else None
    with (
        patch.object(telemetry, "emit_crash", lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        patch.object(main_module, "_silence_stdout"),
        patch.object(sys, "stdout", stdout),
        patch.object(sys, "platform", "win32"),
        contextlib.nullcontext() if reader_left else pytest.raises(OSError, match="Invalid"),
    ):
        main_module.main(["show"])

    assert crashes == ([] if reader_left else [refused])


def test_a_stdout_thrown_away_does_not_count_as_closed() -> None:
    """No poll of /dev/null works on macOS: a crash under "> /dev/null" ended with exit 0."""
    with Path(os.devnull).open("w", encoding="utf-8") as null, patch.object(sys, "stdout", null):
        assert main_module._stdout_is_closed() is False  # noqa: SLF001


@pytest.mark.parametrize(
    ("tokens", "meta"),
    [
        (["--help"], {"--help"}),
        (["watch", "-r", "--help"], {"--help"}),
        (["--version"], {"--version"}),
        # The value of --hint, not a request for help.
        (["--hint", "-h", "-i", "img.jpg"], set()),
        (["--hint=-h"], set()),
        # After --, nothing is a flag.
        (["--", "--help"], set()),
    ],
)
def test_only_a_help_or_version_flag_counts_not_an_option_value(
    tokens: list[str],
    meta: set[str],
) -> None:
    """`--hint -h` read as help: a broken config went unreported, and the beacon said help."""
    from photo_tagger.cli.app import meta_flags  # noqa: PLC0415

    assert meta_flags(tokens) == meta
