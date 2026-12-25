"""Tests for the pacing flags and the [pacing] table of the config file."""

from pathlib import Path
from typing import Any

import pytest
from cli_helpers import _make_jpeg, _patches, _point_config_at, _run_app

from photo_tagger.cli import app as main_module
from photo_tagger.cli.options import load_defaults, to_pacing_plan
from photo_tagger.pacing import SECONDS_PER_MINUTE


_CONFIG_DUTY = 60
_CONFIG_FLOOR = 25
_CLI_DUTY = 80


def test_cli_without_pacing_flags_builds_no_pacer(tmp_path: Path) -> None:
    """An ordinary run is never paced, so nothing new can slow it down."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["pacer"] is None


def test_cli_duty_flag_paces_the_run(tmp_path: Path) -> None:
    """--duty reaches run_batch as a pacer carrying the plan the flags describe."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            [
                "--input",
                str(image),
                "--duty",
                str(_CLI_DUTY),
                "--work-minutes",
                "5",
                "--max-pause-minutes",
                "3",
            ],
        )

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.duty_percent == _CLI_DUTY
    assert pacer.plan.work_seconds == 5 * SECONDS_PER_MINUTE
    assert pacer.plan.max_pause_seconds == 3 * SECONDS_PER_MINUTE


def test_cli_battery_floor_alone_paces_the_run(tmp_path: Path) -> None:
    """Watching the battery is reason enough to build a pacer, with no duty cycle at all."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--battery-floor", str(_CONFIG_FLOOR)])

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.battery_floor == _CONFIG_FLOOR


def test_pacing_reads_the_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A [pacing] table paces every run without the flags being typed each time."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        f"[pacing]\nduty = {_CONFIG_DUTY}\nbattery_floor = {_CONFIG_FLOOR}\n",
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.duty_percent == _CONFIG_DUTY
    assert pacer.plan.battery_floor == _CONFIG_FLOOR


def test_pacing_cli_flag_wins_over_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed --duty overrides the configured one, and leaves its siblings alone."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        f"[pacing]\nduty = {_CONFIG_DUTY}\nbattery_floor = {_CONFIG_FLOOR}\n",
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--duty", str(_CLI_DUTY)])

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.duty_percent == _CLI_DUTY
    assert pacer.plan.battery_floor == _CONFIG_FLOOR


def test_pacing_rejects_an_impossible_duty(tmp_path: Path) -> None:
    """A duty cycle outside 1-100 fails at parse time instead of resting forever."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--duty", "0"])

    assert exit_info.value.code != 0


def test_load_defaults_exposes_the_pacing_group() -> None:
    """The GUI path resolves [pacing] too, since it never parses a command line."""
    defaults = load_defaults({"pacing": {"duty": _CONFIG_DUTY}})
    assert to_pacing_plan(defaults.pacing).duty_percent == _CONFIG_DUTY


def test_pacing_rejects_a_resume_level_below_the_floor(tmp_path: Path) -> None:
    """The pair only means something as a band, so a contradictory one fails at parse time."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            ["--input", str(image), "--battery-floor", "30", "--battery-resume", "20"],
        )

    assert exit_info.value.code != 0


def test_pacing_accepts_zero_as_a_derived_resume_level(tmp_path: Path) -> None:
    """Zero is not a contradiction: it asks for a level a margin above the floor."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--battery-floor", "30", "--battery-resume", "0"])

    assert captured["pacer"].plan.resume_percent == 45  # noqa: PLR2004 - floor plus the margin.


def test_pacing_keeps_a_floor_near_full_and_says_it_is_a_poor_idea(tmp_path: Path) -> None:
    """The run is paced as asked; the warning is in the log, not in a refusal."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--battery-floor", "99"])

    assert captured["pacer"].plan.battery_floor == 99  # noqa: PLR2004 - exactly what was asked.


def test_pacing_rejects_a_floor_with_no_room_for_a_resume_level(tmp_path: Path) -> None:
    """A floor at full leaves the resume level nowhere to sit, so it is refused."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--battery-floor", "100"])

    assert exit_info.value.code != 0
