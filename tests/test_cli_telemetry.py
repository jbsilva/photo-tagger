"""Tests for the usage beacons of the CLI: when one goes out, and what it carries."""

import contextlib
import importlib
import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Iterator

import cyclopts
import pytest
from cli_helpers import (
    _bounded_watch,
    _make_jpeg,
    _patches,
    _point_config_at,
    _rich_outcome,
    _run_app,
    _settled_photo,
)

from photo_tagger import telemetry
from photo_tagger.cli import (
    app as main_module,
    options as cli_options,
    run as cli_run,
    telemetry as cli_telemetry,
    watch as cli_watch,
)
from photo_tagger.cli.config_source import ConfigFileSource
from photo_tagger.cli.options import (
    Defaults,
    RunOptions,
    TelemetryConfig,
    WatchConfig,
    load_defaults,
    to_telemetry_settings,
)
from photo_tagger.errors import BatchError, ProviderError
from photo_tagger.metadata.exiftool_io import ExifToolTooOldError
from photo_tagger.pipeline import BatchTotals


def _run_batch_firing_complete(
    image_files: list[Path],
    _agent: object,
    _options: object,
    **kwargs: object,
) -> object:
    """Stand-in for run_batch that drives the on_complete callback so the beacon fires."""
    on_complete = kwargs.get("on_complete")
    if on_complete is not None:
        on_complete(BatchTotals(total_files=len(image_files)))  # type: ignore[operator, ty:not-callable]
    return None


def test_cli_emits_telemetry_on_completion(tmp_path: Path) -> None:
    """A successful run reports interface, provider, model, and batch size to telemetry."""
    image = _make_jpeg(tmp_path / "img.cr3")
    emitted: dict[str, Any] = {}

    def fake_emit(run: Any, *, enabled: bool, block: bool = False) -> None:  # noqa: ANN401
        emitted["run"] = run
        emitted["enabled"] = enabled
        emitted["block"] = block

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_run_batch_firing_complete),
        patch.object(telemetry, "emit", side_effect=fake_emit),
    ):
        _run_app(["--input", str(image), "--provider", "ollama", "--model", "my-vlm"])

    assert emitted["enabled"] is True
    assert emitted["block"] is True
    assert emitted["run"].interface == "cli"
    assert emitted["run"].provider == "ollama"
    assert emitted["run"].model == "my-vlm"
    assert emitted["run"].batch_size == 1


def test_cli_no_telemetry_flag_disables_and_silences_notice(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--no-telemetry passes enabled=False to emit and suppresses the first-run notice."""
    image = _make_jpeg(tmp_path / "img.cr3")
    emitted: dict[str, Any] = {}

    def fake_emit(_run: Any, *, enabled: bool, block: bool = False) -> None:  # noqa: ANN401
        emitted["enabled"] = enabled

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_run_batch_firing_complete),
        patch.object(telemetry, "emit", side_effect=fake_emit),
    ):
        _run_app(["--input", str(image), "--no-telemetry"])

    assert emitted["enabled"] is False
    assert "anonymous usage stats" not in capsys.readouterr().err


def test_cli_telemetry_notice_shown_only_on_first_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With telemetry on (the default), the disclosure prints once and stays quiet after."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
        first_run_err = capsys.readouterr().err
        _run_app(["--input", str(image)])
        second_run_err = capsys.readouterr().err

    assert "anonymous usage stats" in first_run_err
    assert "anonymous usage stats" not in second_run_err


def test_main_reports_unhandled_crashes_and_re_raises(tmp_path: Path) -> None:
    """
    A crash escaping the CLI fires one anonymous crash beacon and still surfaces the traceback.

    SystemExit (clean error handling) must never be reported as a crash.
    """
    image = _make_jpeg(tmp_path / "img.cr3")
    crashes: list[dict[str, Any]] = []

    def fake_emit_crash(exc: BaseException, **kwargs: Any) -> None:  # noqa: ANN401
        crashes.append({"exc": exc, **kwargs})

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=RuntimeError("boom")),
        patch.object(telemetry, "emit_crash", side_effect=fake_emit_crash),
        pytest.raises(RuntimeError, match="boom"),
    ):
        main_module.main(["--input", str(image)])

    assert len(crashes) == 1
    assert isinstance(crashes[0]["exc"], RuntimeError)
    assert crashes[0]["interface"] == "cli"


def test_a_crash_honors_a_typed_telemetry_flag_once_the_line_was_parsed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parsed --telemetry beats the file's opt-out on a crash, as it does on the way out."""
    config = tmp_path / "config.toml"
    config.write_text("[telemetry]\nenabled = false\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    crashes: list[dict[str, Any]] = []

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=RuntimeError("boom")),
        patch.object(telemetry, "emit_crash", side_effect=lambda _e, **kw: crashes.append(kw)),
        pytest.raises(RuntimeError, match="boom"),
    ):
        main_module.main(["--input", str(image), "--telemetry"])

    assert crashes[0]["enabled"] is True


def test_a_first_run_crash_shows_the_notice_before_its_beacon(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A crash on the very first run is the first beacon, so the disclosure must come before it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    notice_before_send: list[bool] = []

    def fake_emit_crash(_exc: BaseException, **_kwargs: Any) -> None:  # noqa: ANN401
        notice_before_send.append(not telemetry.notice_due())

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=RuntimeError("boom")),
        patch.object(telemetry, "emit_crash", side_effect=fake_emit_crash),
        pytest.raises(RuntimeError, match="boom"),
    ):
        main_module.main(["--input", str(image)])

    assert notice_before_send == [True]
    assert "anonymous usage stats" in capsys.readouterr().err


def test_main_does_not_report_clean_exits_as_crashes() -> None:
    """SystemExit from normal error handling passes through without a crash beacon."""
    crashes: list[object] = []
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda *a, **_k: crashes.append(a)),
        patch.object(main_module, "app", side_effect=SystemExit(1)),
        pytest.raises(SystemExit),
    ):
        main_module.main([])
    assert crashes == []


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["undo", "--list"], "undo"),
        (["undo", "--help"], "help"),
        (["--version"], "version"),
        (["-i", "photo.jpg"], "tag"),
        ([], "tag"),
    ],
)
def test_command_reporter_names_the_command(tokens: list[str], expected: str) -> None:
    """Help and the version win over a subcommand, and anything else is the default tag."""
    reporter = cli_telemetry.CommandReporter(
        tokens,
        commands=frozenset({"undo", "watch"}),
        source=ConfigFileSource(),
    )

    assert reporter.command == expected


def test_telemetry_enabled_for_honors_argv_flag() -> None:
    """--no-telemetry and --telemetry=false/0 disable crash and command beacons."""
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--no-telemetry"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry=false"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry=0"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry=true"]) is True
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry", "--telemetry"]) is True
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry=false"]) is True
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry=yes"]) is False
    # cyclopts refuses an unknown spelling, so the scan fails closed on it.
    assert cli_telemetry.telemetry_enabled_for(["--telemetry=on"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--", "--no-telemetry"]) is True
    assert cli_telemetry.telemetry_enabled_for(["-i", "x"]) is True


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--telemetry", "false"], True),
        (["--telemetry", "0"], True),
        (["--telemetry=false"], False),
        (["--telemetry=0"], False),
        (["--telemetry=yes"], True),
        (["--no-telemetry"], False),
        (["--no-telemetry=false"], True),
    ],
)
def test_telemetry_enabled_for_matches_what_cyclopts_parses(
    argv: list[str],
    expected: bool,  # noqa: FBT001
) -> None:
    """The early scan agrees with cyclopts, which never takes the next word as a bool's value."""
    app = cyclopts.App(result_action="return_value")

    @app.default
    def _tag(
        inputs: list[str] | None = None,
        *,
        telemetry_config: Annotated[
            TelemetryConfig,
            cyclopts.Parameter(name="*"),
        ] = cli_options.DEFAULT_TELEMETRY_OPTIONS,
    ) -> bool:
        del inputs
        return telemetry_config.enabled

    assert app(argv) is expected
    assert cli_telemetry.telemetry_enabled_for(argv) is expected
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--", "--no-telemetry"]) is True
    assert cli_telemetry.telemetry_enabled_for(["-i", "x"]) is True


def test_telemetry_enabled_for_honors_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[telemetry] enabled = false disables crash beacons; an unclear value counts as off too."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry]\nenabled = false\n")
    assert cli_telemetry.telemetry_enabled_for([]) is False

    _point_config_at(tmp_path, monkeypatch, 'telemetry = "not-a-table"\n')
    assert cli_telemetry.telemetry_enabled_for([]) is False


@pytest.mark.parametrize(
    ("variable", "stored_off", "reason"),
    [
        (None, False, telemetry.CONSENT_DEFAULT),
        ("PHOTO_TAGGER_TELEMETRY=0", False, telemetry.CONSENT_ENV_OPT_OUT),
        ("DO_NOT_TRACK=1", False, telemetry.CONSENT_DO_NOT_TRACK),
        (None, True, telemetry.CONSENT_SETTING_OFF),
    ],
)
def test_a_typed_telemetry_flag_overrules_only_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str | None,
    *,
    stored_off: bool,
    reason: str,
) -> None:
    """docs/telemetry.md: --telemetry beats enabled = false, and no other opt-out."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry]\nenabled = false\n")
    if variable is not None:
        name, _, value = variable.partition("=")
        monkeypatch.setenv(name, value)
    if stored_off:
        telemetry.write_gui_pref(enabled=False)

    enabled = cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry"])

    assert telemetry.resolve_consent(enabled=enabled).reason == reason


def _finishing_run_batch(totals: BatchTotals) -> Any:  # noqa: ANN401 - a patch side effect.
    """Return a run_batch stand-in that reports *totals* the way the real one does."""

    def fake(image_files: list[Path], *_args: object, **kwargs: Any) -> BatchTotals:  # noqa: ANN401
        on_result = kwargs["on_image_result"]
        for path in image_files:
            on_result(_rich_outcome(path))
        kwargs["on_complete"](totals)
        return totals

    return fake


def test_a_setting_moved_by_the_environment_is_not_reported_as_changed(
    tmp_path: Path,
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """docs/telemetry.md: one moved by an environment variable shows in env_vars instead."""
    monkeypatch.setenv("PHOTO_TAGGER_TIMEOUT_SECONDS", "99")
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image), "--temperature", "0.3"])

    run = beacons[0]
    assert isinstance(run, telemetry.RunInfo)
    assert run.settings is not None
    assert run.settings.timeout_seconds == 99  # noqa: PLR2004 - the variable's value
    assert run.setup is not None
    assert "PHOTO_TAGGER_TIMEOUT_SECONDS" in run.setup.env_vars
    assert "timeout_seconds" not in run.setup.changed.split(",")
    assert "temperature" in run.setup.changed.split(",")


def test_run_beacon_describes_the_batch_and_how_it_was_set_up(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """One finished batch sends one run beacon with its outcome, settings, and setup."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image), "--temperature", "0.3", "--dry-run"])

    assert len(beacons) == 1, "a run beacon covers the invocation: no command beacon follows it"
    run = beacons[0]
    assert isinstance(run, telemetry.RunInfo)
    assert (run.command, run.job, run.outcome, run.batch_size) == ("tag", "tag", "ok", 1)
    assert run.settings is not None
    assert run.settings.temperature == 0.3  # noqa: PLR2004 - the flag's value
    assert run.settings.dry_run is True
    assert run.setup is not None
    assert run.setup.cli_flags == "--dry-run,--input,--temperature"
    assert {"dry_run", "temperature"} <= set(run.setup.changed.split(","))
    assert run.photo_seconds_median == 1.5  # noqa: PLR2004 - the outcome's model time
    assert run.keywords_mean == 2.0  # noqa: PLR2004 - the outcome's two keywords


def test_run_beacon_reports_a_batch_with_nothing_to_do(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A rerun whose filters leave nothing to tag still says so, as an empty run."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "filter_batch", return_value=[]),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image)])

    assert [type(event) for event in beacons] == [telemetry.RunInfo]
    assert beacons[0].outcome == telemetry.OUTCOME_EMPTY  # type: ignore[attr-defined, ty:missing-attribute]


def test_run_beacon_reports_a_run_that_never_started(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A model that cannot be reached stops the run before its first photo, and that is reported."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=ProviderError("down")),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image)])

    assert len(beacons) == 1
    run = beacons[0]
    assert isinstance(run, telemetry.RunInfo)
    assert (run.outcome, run.error_kind) == (telemetry.OUTCOME_SETUP_FAILED, "ProviderError")


def test_run_beacon_names_no_class_of_the_users_own_code(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A class from a script or a plugin of the user's names their code; a beacon says "?"."""

    class AcmeStudioPluginError(Exception):
        pass

    def stop(*_args: object, **_kwargs: object) -> None:
        raise SystemExit(1) from AcmeStudioPluginError("down")

    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=stop),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image)])

    runs = [event for event in beacons if isinstance(event, telemetry.RunInfo)]
    assert [run.error_kind for run in runs] == ["?"]


def test_a_telemetry_snapshot_that_raises_does_not_stop_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bug in building the beacon turns telemetry off for the run instead of a traceback."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    enabled: list[object] = []
    monkeypatch.setattr(telemetry, "_sent_any", False)
    monkeypatch.setattr(
        telemetry,
        "emit",
        lambda _event, **kwargs: enabled.append(kwargs["enabled"]),
    )
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_telemetry, "to_telemetry_settings", side_effect=ValueError("boom")),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.main(["--input", str(image)])

    assert exc_info.value.code == 0
    # The run beacon goes out disabled, and no command beacon stands in for it on the way out.
    assert enabled == [False]


def test_a_run_with_telemetry_off_is_reported_and_sends_no_fallback_beacon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-telemetry marks the run reported, so no command beacon goes out in its place."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    calls: list[tuple[type, bool]] = []
    monkeypatch.setattr(telemetry, "_sent_any", False)
    # Like the real emit with telemetry off: it records the call and never marks anything sent.
    monkeypatch.setattr(
        telemetry,
        "emit",
        lambda event, **kwargs: calls.append((type(event), kwargs["enabled"])),
    )
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image), "--no-telemetry"])

    assert calls == [(telemetry.RunInfo, False)]
    assert telemetry.sent_any() is True


@pytest.mark.parametrize(
    ("argv", "probe"),
    [(["--help"], False), (["--version"], False), (["undo", "--list"], True)],
)
def test_command_beacon_probes_hardware_only_for_real_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    probe: bool,  # noqa: FBT001
) -> None:
    """--help and --version never start the hardware probes; other commands may."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    calls: list[tuple[type, bool]] = []
    monkeypatch.setattr(telemetry, "_sent_any", False)
    monkeypatch.setattr(
        telemetry,
        "emit",
        lambda event, **kwargs: calls.append((type(event), kwargs["probe_hardware"])),
    )
    with contextlib.suppress(SystemExit):
        main_module.main(argv)

    assert calls == [(telemetry.CommandInfo, probe)]


def test_other_commands_send_a_command_beacon(
    tmp_path: Path,
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command with no run of its own reports its name, outcome, and the flags it was given."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    with pytest.raises(SystemExit):
        main_module.main(["undo", "--list"])

    assert len(beacons) == 1
    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert (command.command, command.outcome, command.exit_code) == ("undo", "ok", 0)
    assert command.setup is not None
    assert command.setup.cli_flags == "--list"


@pytest.fixture
def beacons_cut_short(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    """Press Ctrl-C while the CLI waits for each beacon; return the event and outcome of each."""
    sent: list[tuple[object, object]] = []

    class InterruptedWait(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            super().join(timeout)
            raise KeyboardInterrupt

    monkeypatch.setattr("photo_tagger.telemetry.threading.Thread", InterruptedWait)
    monkeypatch.setattr(
        telemetry,
        "_safe_post",
        lambda payload: sent.append((payload["event"], payload.get("outcome"))),
    )
    return sent


def test_ctrl_c_during_the_beacon_of_a_finished_run_reports_it_once(
    tmp_path: Path,
    beacons_cut_short: list[tuple[object, object]],
) -> None:
    """The run went out as ok, and then again as interrupted with no photo in it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["--input", str(image)])

    assert beacons_cut_short == [("run", "ok")]
    assert stopped.value.code == 0  # the run did its work


@pytest.mark.parametrize(("interrupted", "code"), [(False, 1), (True, 130)])
def test_ctrl_c_during_the_beacon_of_a_failed_run_keeps_its_exit_code(
    tmp_path: Path,
    beacons_cut_short: list[tuple[object, object]],
    *,
    interrupted: bool,
    code: int,
) -> None:
    """A script reads the exit code, which says how the run went, not how its beacon did."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, failed_files=[str(image)], interrupted=interrupted)

    def run_batch(*args: object, **kwargs: object) -> None:
        _finishing_run_batch(totals)(*args, **kwargs)
        raise BatchError(totals)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=run_batch),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["--input", str(image)])

    assert len(beacons_cut_short) == 1
    assert stopped.value.code == code


def test_ctrl_c_during_the_beacon_of_a_batch_ends_the_watch(
    tmp_path: Path,
    beacons_cut_short: list[tuple[object, object]],
) -> None:
    """Ctrl-C is how a watch stops, so it must not end only the wait for the beacon."""
    batches = [[_make_jpeg(tmp_path / name)] for name in ("a.cr3", "b.cr3")]
    totals = BatchTotals(total_files=1, success=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_watch, "watch_batches", return_value=iter(batches)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["watch", "--input", str(tmp_path)])

    assert beacons_cut_short == [("run", "ok"), ("session", None)]
    assert stopped.value.code == 0  # a second Ctrl-C ends only the wait for the session beacon


def test_ctrl_c_during_the_beacon_of_a_finished_command_keeps_its_exit_code(
    beacons_cut_short: list[tuple[object, object]],
) -> None:
    """The command did its work, so it must not end in a traceback and exit 130."""
    # A KeyboardInterrupt that got out would stop pytest itself, so it is caught here as well.
    with pytest.raises((SystemExit, KeyboardInterrupt)) as stopped:
        main_module.main(["config", "path"])

    assert isinstance(stopped.value, SystemExit)
    assert stopped.value.code == 0
    assert beacons_cut_short == [("command", "ok")]


def test_ctrl_c_during_the_beacon_of_a_crash_keeps_the_crash(
    beacons_cut_short: list[tuple[object, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The crash is what the user must see, not a KeyboardInterrupt from the wait for its beacon."""
    monkeypatch.setattr(telemetry, "_crash_beacons_sent", 0)
    app = MagicMock(side_effect=RuntimeError("the real problem"))
    app.__iter__.return_value = iter(["show"])
    # A KeyboardInterrupt that got out would stop pytest itself, so it is caught here as well.
    with (
        patch.object(main_module, "app", app),
        pytest.raises((RuntimeError, KeyboardInterrupt)) as crashed,
    ):
        main_module.main(["show"])

    assert isinstance(crashed.value, RuntimeError)
    assert beacons_cut_short == [("crash", None)]


def test_command_beacon_names_a_usage_error(beacons: list[object]) -> None:
    """A mistyped flag is reported as a usage error, without the flag's text."""
    with pytest.raises(SystemExit):
        main_module.main(["--no-such-flag"])

    assert len(beacons) == 1
    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert (command.command, command.outcome) == ("tag", telemetry.OUTCOME_USAGE_ERROR)


def test_command_beacon_names_help_and_version(beacons: list[object]) -> None:
    """Reading the help is its own kind of invocation, not a tag run."""
    with pytest.raises(SystemExit):
        main_module.main(["--help"])
    assert beacons[0].command == "help"  # type: ignore[attr-defined, ty:missing-attribute]


def test_command_beacon_respects_the_opt_out(
    tmp_path: Path,
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PHOTO_TAGGER_TELEMETRY=0 silences the fallback beacon too."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PHOTO_TAGGER_TELEMETRY", "0")
    with pytest.raises(SystemExit):
        main_module.main(["undo", "--list"])
    assert beacons == []


def test_gui_command_leaves_reporting_to_the_window(
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window reports itself under its own toggle, so the CLI sends nothing for `gui`."""

    def no_qt(_name: str) -> object:
        raise ImportError(name="PySide6")

    monkeypatch.setattr(importlib, "import_module", no_qt)
    with pytest.raises(SystemExit):
        main_module.main(["gui"])
    assert beacons == []


def test_watch_reports_each_batch_and_then_the_session(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A watch sends a run per batch, then one session covering the whole watch."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    totals = BatchTotals(total_files=1, success=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert [type(event) for event in beacons] == [telemetry.RunInfo, telemetry.SessionInfo]
    run, session = beacons
    assert (run.command, run.trigger) == ("watch", "watch")  # type: ignore[attr-defined, ty:missing-attribute]
    assert isinstance(session, telemetry.SessionInfo)
    assert (session.command, session.runs, session.photos_generated) == ("watch", 1, 1)
    assert session.settings is not None
    assert session.settings.watch_interval == WatchConfig().interval


def test_a_watch_that_dies_sends_no_session_beacon(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A fatal error is reported by the crash beacon; a session beacon too would read as a stop."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    def broken_watch(*_args: object, **_kwargs: object) -> Iterator[list[Path]]:
        msg = "the watcher fell over"
        raise RuntimeError(msg)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_watch, "watch_batches", side_effect=broken_watch),
        pytest.raises(RuntimeError),
    ):
        main_module.app(["watch", "--input", str(inbox)])

    assert not any(isinstance(event, telemetry.SessionInfo) for event in beacons)


def test_a_watch_that_an_error_ends_after_a_batch_sends_its_session(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """The batches went out, and nothing said that the watch had stopped or how long it ran."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    first, second = (_settled_photo(inbox / name) for name in ("a.cr3", "b.cr3"))
    totals = BatchTotals(total_files=1, success=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_run, "filter_batch", side_effect=[[first], ExifToolTooOldError("old")]),
        patch.object(cli_watch, "watch_batches", return_value=iter([[first], [second]])),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["watch", "--input", str(inbox)])

    assert stopped.value.code == 1
    assert [type(event) for event in beacons] == [telemetry.RunInfo, telemetry.SessionInfo]
    assert beacons[1].runs == 1  # type: ignore[attr-defined, ty:missing-attribute]


def test_a_watch_whose_json_reader_left_sends_its_session(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """The reader of --json ends a watch quietly, with no crash beacon to stand for the session."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    totals = BatchTotals(total_files=1, success=1, interrupted=True, output_closed=True)

    def run_batch(*args: object, **kwargs: object) -> None:
        _finishing_run_batch(totals)(*args, **kwargs)
        raise BatchError(totals)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=run_batch),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch.object(main_module, "_stdout_is_closed", return_value=True),
        # The real one would point this test process's own fd 1 at devnull.
        patch.object(os, "dup2"),
    ):
        main_module.main(["watch", "--input", str(inbox)])

    assert [type(event) for event in beacons] == [telemetry.RunInfo, telemetry.SessionInfo]


def test_watch_session_counts_only_the_photos_that_came_out_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch of three with two failures adds one photo to the session, as the GUI counts it."""
    monkeypatch.setattr(telemetry, "emit", lambda *_args, **_kwargs: None)
    beacons = cli_telemetry.Beacons(
        enabled=False,
        command="watch",
        provider="lmstudio",
        model="m",
        output_language="English",
        settings=telemetry.Settings(),
        setup=telemetry.Setup(),
    )
    beacons.record(replace(beacons.base_run(), batch_size=3, success_count=1))

    assert beacons.photos == 1


def test_a_clock_that_jumps_in_the_first_batch_does_not_read_as_no_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch is timed by the wall clock; -1 seconds to the first run means there was none."""
    monkeypatch.setattr(telemetry, "emit", lambda *_args, **_kwargs: None)
    beacons = cli_telemetry.Beacons(
        enabled=False,
        command="watch",
        provider="lmstudio",
        model="m",
        output_language="English",
        settings=telemetry.Settings(),
        setup=telemetry.Setup(),
    )
    beacons.record(replace(beacons.base_run(), duration_seconds=3600.0))

    assert beacons.first_run_seconds == 0.0


def _run_options(defaults: Defaults, **changes: Any) -> RunOptions:  # noqa: ANN401 - any field.
    """Build the RunOptions a run with *defaults* would parse, with *changes* on top."""
    options = RunOptions(
        provider=defaults.provider,
        inference=defaults.inference,
        output=defaults.output,
        artifacts=defaults.artifacts,
        display=defaults.display,
        filter_=defaults.filter,
        log=defaults.log,
        pacing=defaults.pacing,
        telemetry_enabled=defaults.telemetry.enabled,
        workers=defaults.workers,
        extensions=defaults.extensions,
        recursive=defaults.recursive,
    )
    return replace(options, **changes)


def test_telemetry_settings_of_the_defaults_are_the_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in option groups map onto the built-in Settings, so nothing reads as changed."""
    for name in ("LM_STUDIO_API_KEY", "OPENAI_API_KEY", "LM_STUDIO_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    defaults = load_defaults({})
    settings = to_telemetry_settings(_run_options(defaults))
    assert settings == telemetry.Settings()


def test_telemetry_settings_count_the_sidecar_overrides() -> None:
    """
    --sidecar-override is reported as how many file types it sends elsewhere, never which.

    File types, not entries: a later entry for the same type replaces the earlier one, as the GUI
    counts them.
    """
    overrides = ["dng=photo", "tif=both", "DNG=sidecar"]
    defaults = load_defaults({"output": {"sidecar_overrides": overrides}})
    settings = to_telemetry_settings(_run_options(defaults))
    assert settings.sidecar_overrides == 2  # noqa: PLR2004 - the two entries above.


def test_telemetry_settings_keep_no_path_or_text(tmp_path: Path) -> None:
    """A hint, a copyright notice, and a remote URL come out as switches and categories."""
    defaults = load_defaults(
        {
            "provider": {"api_base_url": "https://gpu.example.com/v1", "provider_name": "openai"},
            "inference": {"hint": "The animal is a deer"},
            "copyright": {"artist": "Ada", "copyright_notice": "(c) {year} Ada", "marked": True},
        },
    )
    options = _run_options(defaults, workers=1, extensions="CR3,jpg,weird", recursive=True)
    settings = to_telemetry_settings(options)
    assert (settings.endpoint, settings.secure, settings.custom_url) == ("public", True, True)
    assert (settings.hint, settings.hint_chars) == (True, len("The animal is a deer"))
    assert (settings.artist, settings.copyright_notice, settings.marked) == (
        True,
        True,
        "copyrighted",
    )
    assert settings.extensions == "cr3,jpg,other"
    assert "Ada" not in repr(settings)
    assert "example.com" not in repr(settings)


def test_a_gui_crash_is_left_to_the_window_to_report(beacons: list[object]) -> None:
    """The window reports its own crashes under its own consent, so the CLI does not add one."""
    crashes: list[object] = []
    app = MagicMock(side_effect=RuntimeError("boom"))
    app.__iter__.return_value = iter(["gui", "set", "show"])
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        pytest.raises(RuntimeError),
    ):
        main_module.main(["gui"])

    assert crashes == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('[telemetry]\nenabled = "false"\n', False),  # bool("false") used to be True
        ('[telemetry]\nenabled = "nope"\n', False),  # anything unclear counts as off
        ("[telemetry]\nenabled = 0\n", False),
        ('[telemetry]\nenabled = "yes"\n', True),
        ("[telemetry\nenabled = false\n", False),  # broken TOML might hide an opt-out
    ],
)
def test_the_telemetry_opt_out_in_the_config_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    *,
    expected: bool,
) -> None:
    """A quoted or unclear value in [telemetry] never switches telemetry on."""
    _point_config_at(tmp_path, monkeypatch, text)
    assert cli_telemetry.telemetry_enabled_for(["show"]) is expected


def test_a_command_line_that_did_not_parse_cannot_turn_telemetry_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a usage error no flag took effect, so --telemetry must not beat the config's opt-out."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry]\nenabled = false\n")
    tokens = ["--hint", "--telemetry"]
    assert cli_telemetry.telemetry_enabled_for(tokens, parsed=False) is False
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry"], parsed=False) is False
    assert cli_telemetry.telemetry_enabled_for(tokens) is True
