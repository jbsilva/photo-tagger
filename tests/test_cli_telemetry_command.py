"""The ``telemetry`` command: the switch that decides, a stored choice, and the preview."""

import contextlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from photo_tagger import telemetry
from photo_tagger.cli import (
    app as main_module,
    fields as cli_fields,
    telemetry_command,
)
from photo_tagger.telemetry import hardware


@pytest.fixture
def probed_hardware(monkeypatch: pytest.MonkeyPatch) -> hardware.HardwareInfo:
    """Look the hardware up for real, cache file included, but with a stand-in for the OS tools."""
    info = hardware.HardwareInfo(cpu="Test CPU", gpu="Test GPU", cpu_count=8, memory_gb=16)
    monkeypatch.setattr(hardware, "probe_hardware", lambda: info)
    monkeypatch.setattr(telemetry, "hardware_info", hardware.hardware_info)
    return info


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    """Run ``photo-tagger telemetry`` with *args*, and return what it printed."""
    with contextlib.suppress(SystemExit):
        main_module.app(["telemetry", *args])
    return " ".join(capsys.readouterr().out.split())


def test_status_names_the_default(capsys: pytest.CaptureFixture[str]) -> None:
    """With no switch set, telemetry is on, as the notice said."""
    assert _run(capsys).startswith("Telemetry is on. Nobody turned it off.")


def test_off_is_stored_and_named_as_the_reason(capsys: pytest.CaptureFixture[str]) -> None:
    """The choice outlives the command, and status says who made it."""
    assert "Telemetry is off. You turned it off" in _run(capsys, "off")
    assert telemetry.read_gui_pref() is False
    assert "Telemetry is off. You turned it off" in _run(capsys, "status")


def test_on_overrules_do_not_track(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DO_NOT_TRACK speaks for every tool; a choice for photo-tagger alone wins over it."""
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert "Telemetry is off. DO_NOT_TRACK is set." in _run(capsys)
    assert "Telemetry is on. You turned it on" in _run(capsys, "on")


def test_an_environment_opt_out_wins_over_on(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An export of PHOTO_TAGGER_TELEMETRY=0 turns telemetry off everywhere, as documented."""
    monkeypatch.setenv("PHOTO_TAGGER_TELEMETRY", "0")
    assert "Telemetry is off. PHOTO_TAGGER_TELEMETRY" in _run(capsys, "on")


def test_status_tells_the_config_file_from_a_stored_off(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both read as "setting-off" to a beacon, but the user needs to know which one to change."""
    monkeypatch.setattr(telemetry_command, "telemetry_enabled_for", lambda _tokens: False)
    assert "enabled = false under [telemetry]" in _run(capsys)


def test_on_refuses_while_the_config_file_turns_telemetry_off(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stored, the opt-in turned the GUI on while the CLI stayed off."""
    monkeypatch.setattr(telemetry_command, "telemetry_enabled_for", lambda _tokens: False)
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["telemetry", "on"], result_action="return_value")

    assert exit_info.value.code == 1
    assert "Set it to true there" in " ".join(capsys.readouterr().out.split())
    assert telemetry.read_gui_pref() is None


def test_preview_prints_the_beacon_and_says_when_it_is_not_sent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The preview is the real payload builder's output, and it never sends."""
    with patch.object(telemetry, "emit") as emit:
        main_module.app(["telemetry", "preview"], result_action="return_value")
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert (payload["event"], payload["command"]) == ("command", "show")
    emit.assert_not_called()

    telemetry.write_gui_pref(enabled=False)
    out = _run(capsys, "preview")
    assert "does not send this" in out


def test_preview_shows_all_that_the_beacon_of_a_show_sends(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    probed_hardware: hardware.HardwareInfo,
) -> None:
    """It hid the setup group and the hardware, which is what a user who may opt out looks for."""
    image = tmp_path / "a.jpg"
    image.touch()
    monkeypatch.setenv("PHOTO_TAGGER_MODEL", "llava")
    sent: list[dict[str, object]] = []
    monkeypatch.setattr(telemetry, "_safe_post", sent.append)

    main_module.app(["telemetry", "preview"], result_action="return_value")
    preview = json.loads(capsys.readouterr().out)
    with (
        patch.object(cli_fields, "managed_helper"),
        patch.object(cli_fields, "read_fields", return_value=([], None)),
        contextlib.suppress(SystemExit),
    ):
        main_module.main(["show", "--input", str(image)])

    # Only these differ from one beacon to the next: ids that were not stored yet, and the clock.
    varying = {"install_id", "uptime_seconds", "duration_seconds", "local_hour", "local_weekday"}
    [beacon] = sent
    assert preview.keys() == beacon.keys()
    assert {name: value for name, value in preview.items() if name not in varying} == {
        name: value for name, value in beacon.items() if name not in varying
    }
    assert preview["cpu"] == probed_hardware.cpu
    assert "PHOTO_TAGGER_MODEL" in preview["setup"]["env_vars"]


@pytest.mark.usefixtures("probed_hardware")
def test_preview_leaves_nothing_behind(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The first beacon sent makes the id and the hardware cache; a look at one makes neither."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("PHOTO_TAGGER_TELEMETRY", "0")

    payload = json.loads(_run(capsys, "preview").split(" Telemetry is off")[0])

    assert payload["install_id"]
    assert payload["cpu"] == "Test CPU"
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_the_command_sends_no_beacon_of_its_own(capsys: pytest.CaptureFixture[str]) -> None:
    """Looking at telemetry must not report that someone looked."""
    with patch.object(telemetry, "emit") as emit:
        _run(capsys, "status")
    emit.assert_not_called()


@pytest.mark.parametrize("action", ["on", "off"])
def test_a_choice_that_cannot_be_stored_fails_and_says_so(
    capsys: pytest.CaptureFixture[str],
    action: str,
) -> None:
    """It printed "Telemetry is on" and exited 0, so a script took the opt-out as done."""
    with (
        patch("photo_tagger.telemetry.consent.write_text_atomic", side_effect=PermissionError),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["telemetry", action])

    assert stopped.value.code == 1
    shown = " ".join(capsys.readouterr().out.split())
    assert "Could not store your choice" in shown
    assert ("PHOTO_TAGGER_TELEMETRY=0" in shown) is (action == "off")
