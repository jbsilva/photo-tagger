"""Tests for the environment diagnostics behind `photo-tagger doctor`."""

import io
import shutil
import subprocess
from http import HTTPStatus
from pathlib import Path
from typing import Any

import httpx2
import pytest
from loguru import logger
from rich.console import Console

from photo_tagger import diagnostics
from photo_tagger.diagnostics import (
    CheckResult,
    check_exiftool,
    check_provider,
    render_report,
    run_checks,
)
from photo_tagger.programs import NO_CONSOLE_WINDOW


class _DummyResponse:
    def __init__(self, status_code: int, payload: Any) -> None:  # noqa: ANN401
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:  # noqa: ANN401
        return self._payload

    @property
    def text(self) -> str:
        return repr(self._payload)


def _patch_listing(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> None:
    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> _DummyResponse:
        return _DummyResponse(HTTPStatus.OK, payload)

    monkeypatch.setattr(httpx2, "get", fake_get)


# ---------------------------------------------------------------------------
# check_exiftool
# ---------------------------------------------------------------------------


def _exiftool_answers(monkeypatch: pytest.MonkeyPatch, version: str) -> list[list[str]]:
    """Make ``exiftool -ver`` print *version*; return the argv lists it was run with."""
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=f"{version}\n", stderr="")

    monkeypatch.setattr("photo_tagger.diagnostics.subprocess.run", fake_run)
    return calls


def test_check_exiftool_reports_path_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """A binary on PATH yields ok=True, with the resolved path and its version as detail."""
    monkeypatch.setattr(shutil, "which", lambda _name, **_kwargs: "/usr/bin/exiftool")
    calls = _exiftool_answers(monkeypatch, "13.64")
    result = check_exiftool()
    assert result.ok is True
    assert result.detail == "/usr/bin/exiftool (version 13.64)"
    assert calls == [["/usr/bin/exiftool", "-ver"]]


def test_check_exiftool_opens_no_console_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """The GUI runs this check too, where a console program would flash a window on Windows."""
    monkeypatch.setattr(shutil, "which", lambda _name, **_kwargs: "/usr/bin/exiftool")
    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="13.64\n", stderr="")

    monkeypatch.setattr("photo_tagger.diagnostics.subprocess.run", fake_run)
    check_exiftool()
    assert seen["creationflags"] == NO_CONSOLE_WINDOW


def test_check_exiftool_fails_an_exiftool_older_than_the_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ExifTool before 13.00 returns number-like keywords as numbers, so doctor flags it."""
    monkeypatch.setattr(shutil, "which", lambda _name, **_kwargs: "/usr/bin/exiftool")
    _exiftool_answers(monkeypatch, "12.76")
    result = check_exiftool()
    assert result.ok is False
    assert "version 12.76" in result.detail
    assert result.problem == diagnostics.PROBLEM_TOO_OLD


def test_check_exiftool_fails_a_binary_that_does_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that cannot be started counts as no ExifTool at all."""
    monkeypatch.setattr(shutil, "which", lambda _name, **_kwargs: "/usr/bin/exiftool")

    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError(8, "Exec format error")

    monkeypatch.setattr("photo_tagger.diagnostics.subprocess.run", broken)
    result = check_exiftool()
    assert result.ok is False
    assert result.problem == diagnostics.PROBLEM_NOT_FOUND


def test_check_exiftool_reports_failure_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing binary yields ok=False with an install hint."""
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name, **_kwargs: None)
    result = check_exiftool()
    assert result.ok is False
    assert "not found" in result.detail
    assert result.problem == diagnostics.PROBLEM_NOT_FOUND


def test_check_exiftool_honors_configured_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    """With PHOTO_TAGGER_EXIFTOOL set, the check resolves and reports that exact binary."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/opt/et/exiftool")
    configured = str(Path("/opt/et/exiftool").absolute())  # D:\opt\... on Windows
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name, **_kwargs: name if name == configured else None,
    )
    _exiftool_answers(monkeypatch, "13.00")
    result = check_exiftool()
    assert result.ok is True
    assert result.detail == f"{configured} (version 13.00)"


# ---------------------------------------------------------------------------
# check_provider
# ---------------------------------------------------------------------------


def test_check_provider_ok_when_model_served(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reachable provider that lists the model passes."""
    _patch_listing(monkeypatch, {"data": [{"id": "vision-pro"}]})
    result = check_provider("lmstudio", "vision-pro", api_base_url=None, api_key=None)
    assert result.ok is True
    assert "available at" in result.detail
    assert result.problem == ""


def test_check_provider_fails_when_model_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reachable provider that does not list the model fails."""
    _patch_listing(monkeypatch, {"data": [{"id": "other"}]})
    result = check_provider("lmstudio", "vision-pro", api_base_url=None, api_key=None)
    assert result.ok is False
    assert "not served" in result.detail
    assert result.problem == diagnostics.PROBLEM_MODEL_MISSING


def test_check_provider_takes_ollama_s_bare_name_as_a_tagging_run_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ollama serves llava:latest as llava; doctor failed what a run accepted."""
    _patch_listing(monkeypatch, {"models": [{"name": "llava:latest"}]})
    result = check_provider("ollama", "llava", api_base_url=None, api_key=None)
    assert result.ok is True


def test_check_provider_passes_a_gateway_with_no_model_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A custom gateway that answers 404 on /models works in a run, so doctor passes it too.

    A mistyped URL answers 404 as well, so the pass comes with a note that says to check it.
    """

    def not_found(url: str, *, headers: dict[str, str], timeout: float) -> _DummyResponse:
        return _DummyResponse(HTTPStatus.NOT_FOUND, {})

    monkeypatch.setattr(httpx2, "get", not_found)
    result = check_provider("openai", "gpt", api_base_url="https://gw.example/v1", api_key="sk-x")
    assert result.ok is True
    assert result.note is True
    assert "lists no models" in result.detail


def test_check_provider_fails_when_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connection error is reported, not raised."""

    def boom(url: str, *, headers: dict[str, str], timeout: float) -> Any:  # noqa: ANN401
        msg = "refused"
        raise httpx2.ConnectError(msg)

    monkeypatch.setattr(httpx2, "get", boom)
    result = check_provider("ollama", "m", api_base_url="http://localhost:11434", api_key=None)
    assert result.ok is False
    assert "unreachable" in result.detail
    assert result.problem == diagnostics.PROBLEM_UNREACHABLE


def test_check_provider_flags_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hosted OpenAI backend fails fast (no network) when no key is configured."""

    def explode(*_args: object, **_kwargs: object) -> Any:  # noqa: ANN401
        msg = "network must not be touched"
        raise AssertionError(msg)

    monkeypatch.setattr(httpx2, "get", explode)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = check_provider("openai", "gpt-4o", api_base_url=None, api_key=None)
    assert result.ok is False
    assert "set OPENAI_API_KEY" in result.detail  # the variable of the provider asked about
    assert result.problem == diagnostics.PROBLEM_NO_API_KEY


# ---------------------------------------------------------------------------
# run_checks + render_report
# ---------------------------------------------------------------------------


def test_run_checks_returns_config_then_exiftool_then_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_checks runs every diagnostic in display order."""
    monkeypatch.setattr(shutil, "which", lambda _name, **_kwargs: "/usr/bin/exiftool")
    _patch_listing(monkeypatch, {"data": [{"id": "m"}]})
    results = run_checks("lmstudio", "m", api_base_url=None, api_key=None)
    assert [result.name for result in results][:2] == ["Configuration", "ExifTool"]
    assert len(results) == 3  # noqa: PLR2004 - config + exiftool + provider


def test_doctor_fails_a_config_file_that_is_not_toml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken config made every other command stop, so doctor names it as a failed check."""
    broken = tmp_path / "config.toml"
    broken.write_text("[telemetry\nenabled = false\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(broken))
    result = diagnostics.check_config()
    assert result.ok is False
    assert result.problem == diagnostics.PROBLEM_INVALID_CONFIG


def test_doctor_names_the_old_settings_variables_that_are_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run ignores MODEL_NAME since the prefix; doctor says so, and still passes the check."""
    monkeypatch.setenv("MODEL_NAME", "qwen")
    monkeypatch.setenv("TEMPERATURE", "0.2")
    result = diagnostics.check_config()
    assert result.ok is True
    assert "MODEL_NAME (now PHOTO_TAGGER_MODEL)" in result.detail
    assert "TEMPERATURE (now PHOTO_TAGGER_TEMPERATURE)" in result.detail


def test_doctor_lists_the_config_keys_it_ignores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same list the CLI warns about at startup, where a user looks when a setting fails."""
    config = tmp_path / "config.toml"
    config.write_text('language = "pt_BR"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    result = diagnostics.check_config()
    assert result.ok is True
    assert "language is now interface_language: rename it" in result.detail


def test_doctor_fails_on_a_config_value_a_run_refuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Doctor said OK for a temperature of 5, and then no run started."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[inference]\ntemperature = 5\n[provider]\nretries = "2"\n[output]\nartist = ["Old"]\n'
        '[copyright]\nartist = "Me"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    result = diagnostics.check_config()

    assert (result.ok, result.problem) == (False, diagnostics.PROBLEM_INVALID_CONFIG)
    # A quoted number is fine, and [copyright] overrules the unusable [output] key.
    assert result.detail == f"{config}; inference.temperature = 5 cannot be used"

    monkeypatch.setenv("PHOTO_TAGGER_TEMPERATURE", "0.5")  # hides the file's value from a run
    assert diagnostics.check_config().ok is True


@pytest.mark.parametrize(
    ("resume", "problem"),
    [(40, "pacing.battery_resume = 40 cannot be used"), (0, None), (60, None)],
)
def test_doctor_fails_on_a_battery_level_that_a_run_refuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resume: int,
    problem: str | None,
) -> None:
    """Each number fits on its own, but a run must not resume at or below the level it rests at."""
    config = tmp_path / "config.toml"
    config.write_text(
        f"[pacing]\nbattery_floor = 50\nbattery_resume = {resume}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    result = diagnostics.check_config()

    assert result.ok is (problem is None)
    assert result.detail == (f"{config}; {problem}" if problem else str(config))


@pytest.mark.parametrize("key", ["output.vocabulary", "artifacts.prompt_file"])
def test_doctor_fails_on_a_file_that_a_run_needs_and_cannot_find(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    """A moved keyword list stopped every run, while doctor said that all is well."""
    config = tmp_path / "config.toml"
    config.write_text(f'{key} = "words.txt"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    words = tmp_path / "words.txt"

    result = diagnostics.check_config()
    assert (result.ok, result.detail) == (False, f"{config}; {key} = {words} is not a file")

    words.mkdir()
    assert diagnostics.check_config().ok is False

    words.rmdir()
    words.write_text("Bird\n", encoding="utf-8")
    assert diagnostics.check_config().ok is True


def test_doctor_lets_the_files_that_a_run_creates_be_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first run of the resume recipe has no skip list yet."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[artifacts]\nskip_from = "done.txt"\ncache_file = "cache.sqlite"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    assert diagnostics.check_config().ok is True


@pytest.mark.parametrize(
    ("newer", "older", "ok"),
    [
        ("2025-06-01", "2025-01-01", False),
        ("2025-01-01", "2025-01-01", False),
        ("2025-01-01", "2025-06-01", True),
    ],
)
def test_doctor_fails_on_a_date_window_that_no_photo_is_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    newer: str,
    older: str,
    ok: bool,  # noqa: FBT001 - a parametrized value and not a switch.
) -> None:
    """Each date fits on its own, but a run refuses the two together."""
    config = tmp_path / "config.toml"
    config.write_text(
        f"[filter]\nnewer_than = {newer}\nolder_than = {older}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    result = diagnostics.check_config()

    assert result.ok is ok
    assert ("filter.older_than = " in result.detail) is not ok


def test_doctor_adds_nothing_when_no_old_variable_is_set() -> None:
    """The hint is only for an upgrade that left an export behind."""
    assert "no longer reads" not in diagnostics.check_config().detail


def test_render_report_returns_true_when_all_pass() -> None:
    """A clean checklist renders OK marks and returns True."""
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False)
    results = [CheckResult("ExifTool", ok=True, detail="/usr/bin/exiftool")]
    assert render_report(results, console=console) is True
    output = buf.getvalue()
    assert "All checks passed" in output
    assert "ExifTool" in output


def test_render_report_marks_a_pass_with_a_note_and_still_returns_true() -> None:
    """A note does not fail doctor (its exit code stays 0), but the summary points at it."""
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False)
    results = [
        CheckResult("ExifTool", ok=True, detail="/usr/bin/exiftool"),
        CheckResult(
            "Configuration",
            ok=True,
            detail="language is now interface_language",
            note=True,
        ),
    ]
    assert render_report(results, console=console) is True
    output = buf.getvalue()
    assert "NOTE  Configuration" in output
    assert "Read the notes above" in output


def test_render_report_returns_false_on_failure() -> None:
    """A failing check renders a FAIL mark and returns False."""
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False)
    results = [CheckResult("ExifTool", ok=False, detail="missing")]
    assert render_report(results, console=console) is False
    assert "Some checks failed" in buf.getvalue()


@pytest.mark.parametrize(
    ("status", "payload"),
    [(HTTPStatus.INTERNAL_SERVER_ERROR, "down"), (HTTPStatus.OK, {"data": [{"id": "other"}]})],
)
def test_doctor_never_shows_url_credentials_or_query_values(
    monkeypatch: pytest.MonkeyPatch,
    status: HTTPStatus,
    payload: Any,  # noqa: ANN401 - whatever the fake server answers.
) -> None:
    """Neither the report nor the log repeats the password or the key in the provider URL."""

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> _DummyResponse:
        return _DummyResponse(status, payload)

    monkeypatch.setattr(httpx2, "get", fake_get)
    records: list[str] = []
    handler = logger.add(lambda message: records.append(str(message.record)), level="DEBUG")
    try:
        result = check_provider(
            "ollama",
            "vision-pro",
            api_base_url="http://user:hunter2@gpu.example:11434/v1?api-key=SECRET42",
            api_key=None,
        )
    finally:
        logger.remove(handler)

    assert result.ok is False
    assert "gpu.example" in result.detail
    for text in (result.detail, *records):
        assert "hunter2" not in text
        assert "SECRET42" not in text


def test_doctor_prints_the_paths_the_config_file_resolves_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative path counts from the config file's folder; doctor shows where it lands."""
    import io  # noqa: PLC0415

    from rich.console import Console  # noqa: PLC0415

    cfg = tmp_path / "config.toml"
    cfg.write_text('[artifacts]\ncache_file = "cache.sqlite"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(cfg))
    buffer = io.StringIO()

    diagnostics.render_report([], console=Console(file=buffer, width=400))

    assert f"[artifacts] cache_file = {tmp_path / 'cache.sqlite'}" in buffer.getvalue()
