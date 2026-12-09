"""Tests for environment-variable parsing helpers and prompts in photo_tagger.config."""

import sys
from pathlib import Path

import pytest

from photo_tagger.config import (
    DEFAULT_OUTPUT_LANGUAGE,
    build_repair_prompt,
    build_system_prompt,
    exiftool_executable,
    state_dir,
)


def test_build_system_prompt_defaults_to_english() -> None:
    """With no argument the prompt asks for English."""
    prompt = build_system_prompt()
    assert DEFAULT_OUTPUT_LANGUAGE == "English"
    assert "Title Case, English." in prompt
    assert "English only, in every field" in prompt


def test_build_system_prompt_swaps_in_the_requested_language() -> None:
    """A chosen language replaces English in every field rule, leaving no placeholder behind."""
    prompt = build_system_prompt("Brazilian Portuguese")
    assert "Title Case, Brazilian Portuguese." in prompt
    assert "Brazilian Portuguese only, in every field" in prompt
    assert "{language}" not in prompt
    assert "English" not in prompt


def test_system_prompt_rules_out_untranslated_loanwords() -> None:
    """The language rule covers a foreign word used AS the concept, not just mixed-up spelling."""
    prompt = build_system_prompt()
    assert "'Ocarina', never '陶笛'" in prompt
    assert "only when the photo shows that text" in prompt


def test_exiftool_executable_none_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """No (or blank) PHOTO_TAGGER_EXIFTOOL means 'find exiftool on PATH' (None)."""
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    assert exiftool_executable() is None
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "")
    assert exiftool_executable() is None


def test_exiftool_executable_returns_env_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit PHOTO_TAGGER_EXIFTOOL is returned as given, made absolute on Windows."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/opt/et/exiftool")
    assert exiftool_executable() == str(Path("/opt/et/exiftool").absolute())


@pytest.mark.parametrize("value", ["tools/exiftool", "./exiftool"])
def test_exiftool_executable_makes_a_relative_path_absolute(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    value: str,
) -> None:
    """A path with a folder counts from the current folder; the lookup never searches for it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", value)
    assert exiftool_executable() == str(tmp_path / Path(value))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows expands ~name for any name")
def test_exiftool_executable_keeps_a_path_with_an_unknown_user_as_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lookup then reports it as no program, instead of a RuntimeError traceback."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "~nosuchuser-pt/bin/exiftool")
    assert exiftool_executable() == str(Path("~nosuchuser-pt/bin/exiftool").absolute())


def test_exiftool_executable_leaves_a_bare_name_for_the_path_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare name is searched for on PATH, never in the current folder (see programs.py)."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "exiftool-13")
    assert exiftool_executable() == "exiftool-13"


def test_repair_prompt_quotes_the_answer_and_names_the_terms() -> None:
    """The follow-up gives the model everything it needs to edit rather than start over."""
    prompt = build_repair_prompt(
        title="Decorated陶笛 with Geometric Pattern",
        description="A陶笛 on a white surface.",
        keywords=["陶笛<Wind Instrument", "Geometric Pattern"],
        terms=["陶笛"],
    )
    assert "Decorated陶笛 with Geometric Pattern" in prompt
    assert "陶笛<Wind Instrument, Geometric Pattern" in prompt
    assert "Not in English: 陶笛" in prompt
    # The escape hatch survives: text the photo actually shows is kept, not stripped.
    assert "If the photo actually shows that text" in prompt


def test_repair_prompt_asks_for_the_chosen_language() -> None:
    """A German run is asked for German, in every sentence that names a language."""
    prompt = build_repair_prompt(
        title="Decorated陶笛",
        description="A陶笛.",
        keywords=[],
        terms=["陶笛"],
        output_language="German",
    )
    assert "must be written in German" in prompt
    assert "Not in German" in prompt
    assert "English" not in prompt


def test_env_config_overrides_enforce_bounds_and_beat_config_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid env overrides win over config file values; out-of-range env vars warn and drop."""
    from photo_tagger.config import env_config_overrides  # noqa: PLC0415
    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    monkeypatch.setenv("PHOTO_TAGGER_MODEL", "env-model")
    monkeypatch.setenv("PHOTO_TAGGER_TEMPERATURE", "0.75")
    monkeypatch.setenv("PHOTO_TAGGER_JPEG_QUALITY", "999")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gw.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")

    with pytest.warns(RuntimeWarning, match="PHOTO_TAGGER_JPEG_QUALITY"):
        overrides = env_config_overrides(provider_name="openai")

    assert overrides["provider"]["model_name"] == "env-model"
    assert overrides["provider"]["api_base_url"] == "https://gw.example.com/v1"
    assert overrides["provider"]["api_key"] == "sk-env"
    assert overrides["inference"]["temperature"] == pytest.approx(0.75)
    assert "jpeg_quality" not in overrides["inference"]

    # Default load_defaults() (used by the GUI) must NOT inject env credentials into widgets.
    gui_defaults = load_defaults(
        {
            "provider": {
                "provider_name": "openai",
                "model_name": "cfg-model",
                "api_base_url": "https://cfg.example.com/v1",
            },
            "inference": {"temperature": 0.1, "jpeg_quality": 90},
        },
    )
    assert gui_defaults.provider.model_name == "cfg-model"
    assert gui_defaults.provider.api_base_url == "https://cfg.example.com/v1"
    assert gui_defaults.provider.api_key is None


def test_load_defaults_ignores_malformed_non_dict_tables() -> None:
    """A non-table TOML entry (e.g. provider = 'lmstudio') degrades cleanly instead of crashing."""
    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    defaults = load_defaults({"provider": "lmstudio", "inference": 123, "output": []})
    assert defaults.provider.provider_name == "lmstudio"


@pytest.mark.parametrize(
    ("raw", "problem"),
    [("high", "is not a valid integer"), ("999", "is out of range (it must be from 1 to 100)")],
)
def test_a_bad_numeric_env_var_says_what_happens_instead(
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
    problem: str,
) -> None:
    """The warning names the variable, the problem, and that the override is dropped."""
    from photo_tagger.config import env_config_overrides  # noqa: PLC0415

    monkeypatch.setenv("PHOTO_TAGGER_JPEG_QUALITY", raw)
    with pytest.warns(RuntimeWarning) as caught:
        overrides = env_config_overrides()

    assert "jpeg_quality" not in overrides.get("inference", {})
    assert len(caught) == 1
    message = str(caught[0].message)
    assert message.startswith(f"PHOTO_TAGGER_JPEG_QUALITY={raw!r} {problem}; ignoring it")
    # Attributed to the caller (this test), not to a line inside photo-tagger.
    assert caught[0].filename == __file__


def test_load_defaults_ignores_the_environment_even_at_import() -> None:
    """
    The GUI saves load_defaults() as config.toml, so no exported variable may reach it.

    Runs in a fresh interpreter with the variables set before the import, because the leak this
    guards against came from defaults read once at import time.
    """
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415 - test-local, fixed argv.
    import sys  # noqa: PLC0415

    code = (
        "from photo_tagger.settings import load_defaults\n"
        "d = load_defaults({})\n"
        "print(d.provider.model_name, d.inference.temperature, d.pacing.duty,"
        " d.provider.api_key)\n"
    )
    env = {
        **os.environ,
        "PHOTO_TAGGER_MODEL": "env-model",
        "PHOTO_TAGGER_TEMPERATURE": "0.9",
        "PHOTO_TAGGER_DUTY_PERCENT": "40",
        "LM_STUDIO_API_KEY": "sk-env",
    }
    proc = subprocess.run(  # noqa: S603 - fixed sys.executable and a static script.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert proc.stdout.split() == ["qwen/qwen3-vl-30b", "0.2", "100", "None"]


def test_state_dir_ignores_a_relative_xdg_state_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative value would put undo journals in whatever folder a run starts in."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows reads
    monkeypatch.setenv("XDG_STATE_HOME", "state")
    assert state_dir() == tmp_path / ".local" / "state" / "photo-tagger"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "abs"))
    assert state_dir() == tmp_path / "abs" / "photo-tagger"


def test_the_window_reads_a_quoted_telemetry_opt_out_as_off() -> None:
    """The window's defaults used to keep the string "false", which counts as true."""
    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    assert load_defaults({"telemetry": {"enabled": "false"}}).telemetry.enabled is False
    assert load_defaults({}).telemetry.enabled is True


def test_a_top_level_telemetry_false_counts_as_an_opt_out() -> None:
    """``telemetry = false`` outside the table used to fail open."""
    from photo_tagger.config_file import telemetry_allowed  # noqa: PLC0415

    assert telemetry_allowed({"telemetry": False}) is False
    assert telemetry_allowed({"telemetry": "off"}) is False
    assert telemetry_allowed({"telemetry": 7}) is False


def test_the_window_reads_a_broken_config_as_telemetry_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that is not TOML might hide an opt-out, so the window must not send either."""
    from photo_tagger.config_file import load_config  # noqa: PLC0415
    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    broken = tmp_path / "config.toml"
    broken.write_text("[telemetry\nenabled = false\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(broken))
    assert load_defaults(load_config()).telemetry.enabled is False


def test_a_typed_provider_never_takes_the_file_s_url_or_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The file's URL and key belong to the file's provider.

    Kept under --provider openai, the user's OpenAI key went to the LAN address saved for LM Studio;
    kept under --provider ollama, a saved OpenAI key went to Ollama.
    """
    from photo_tagger.settings import merge_env_overrides  # noqa: PLC0415

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    lan = {"provider": {"provider_name": "lmstudio", "api_base_url": "http://lan-box:1234/v1"}}
    merged = merge_env_overrides(lan, cli_provider="openai")
    assert "api_base_url" not in merged["provider"]
    assert merged["provider"]["api_key"] == "sk-env"

    saved = {"provider": {"provider_name": "openai", "api_key": "sk-real"}}
    assert "api_key" not in merge_env_overrides(saved, cli_provider="ollama")["provider"]
    # The same provider keeps its own settings (with no variable set to beat them).
    monkeypatch.delenv("OPENAI_API_KEY")
    assert merge_env_overrides(saved, cli_provider="openai")["provider"]["api_key"] == "sk-real"


def test_the_otlp_base_endpoint_keeps_its_query_and_ignores_blanks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/v1/traces was appended after the query string, and a value of spaces was an endpoint."""
    from photo_tagger.config import otel_env_endpoint  # noqa: PLC0415

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318?x=1")
    assert otel_env_endpoint() == "http://collector:4318/v1/traces?x=1"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "   ")
    assert otel_env_endpoint() is None
    # Every command reads this, so a URL too broken to split must not crash `show` or `doctor`.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://[::1")
    assert otel_env_endpoint() == "http://[::1"
