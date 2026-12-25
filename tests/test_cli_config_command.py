"""The ``config`` command, ``--config PATH``, and the effective settings behind both."""

import contextlib
import json
import os
import tomllib
from enum import StrEnum
from pathlib import Path

import pytest

from photo_tagger.cli import app as main_module
from photo_tagger.cli.app import take_config_flag
from photo_tagger.cli.config_command import render_settings
from photo_tagger.cli.telemetry import USAGE_EXIT
from photo_tagger.settings import EffectiveSetting, effective_settings


def _write(tmp_path: Path, text: str) -> Path:
    """Write a configuration file and return its path."""
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _main(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    """Run the console entry point with *args*, and return what it printed."""
    with contextlib.suppress(SystemExit):
        main_module.main(list(args))
    return capsys.readouterr().out


def _by_key(rows: list[EffectiveSetting]) -> dict[str, EffectiveSetting]:
    return {f"{row.table}.{row.key}" if row.table else row.key: row for row in rows}


@pytest.mark.parametrize(
    ("tokens", "rest", "path"),
    [
        (["--config", "a.toml", "show"], ["show"], "a.toml"),
        (["show", "--config=a.toml", "-r"], ["show", "-r"], "a.toml"),
        (["--config", "a.toml", "--config", "b.toml"], [], "b.toml"),
        # After --, a photo that happens to be called --config.
        (["--", "--config", "a.toml"], ["--", "--config", "a.toml"], None),
        (["--config"], [], ""),
        (["--config="], [], ""),
        (["-r"], ["-r"], None),
    ],
)
def test_take_config_flag(tokens: list[str], rest: list[str], path: str | None) -> None:
    """The flag is taken out wherever it is typed; the last one wins; "" means it had no path."""
    assert take_config_flag(tokens) == (rest, path)


def test_config_flag_names_the_file_for_the_whole_process(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--config sets PHOTO_TAGGER_CONFIG, which every reader of the configuration honors."""
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", os.environ["PHOTO_TAGGER_CONFIG"])
    path = _write(tmp_path, "workers = 3\n")

    out = _main(capsys, "config", "--config", str(path))

    assert f"# Configuration file: {path}" in out
    assert "workers = 3  # file" in out
    assert os.environ["PHOTO_TAGGER_CONFIG"] == str(path)


def test_config_flag_without_a_path_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A bare --config would otherwise eat the next flag, or nothing at all, without a word."""
    with pytest.raises(SystemExit) as exc_info:
        main_module.main(["show", "--config"])
    assert exc_info.value.code == USAGE_EXIT
    assert "--config needs the path of a file" in capsys.readouterr().err


def test_config_path_prints_the_file_in_use(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The path alone, so `$EDITOR "$(photo-tagger config path)"` works."""
    path = _write(tmp_path, "")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(path))
    assert _main(capsys, "config", "path").strip() == str(path)


def test_config_path_names_where_a_file_would_go(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """With no file, it prints where photo-tagger looks, so the user knows where to create one."""
    monkeypatch.delenv("PHOTO_TAGGER_CONFIG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert _main(capsys, "config", "path").strip() == str(tmp_path / "photo-tagger/config.toml")


def test_show_without_a_file_says_where_photo_tagger_looks(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Every value is a default then, and the header says why."""
    monkeypatch.delenv("PHOTO_TAGGER_CONFIG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    out = _main(capsys, "config")

    assert out.startswith("# No configuration file. photo-tagger looks for")
    assert "# file" not in out


def test_show_hides_the_api_key_and_the_credentials_in_a_url(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The output ends up in terminal logs and pasted bug reports."""
    path = _write(
        tmp_path,
        '[provider]\napi_key = "sk-secret"\napi_base_url = "http://u:pw@host/v1?key=k"\n',
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(path))

    out = _main(capsys, "config", "show")

    assert "sk-secret" not in out
    assert "pw" not in out
    assert 'api_key = "***"  # file' in out
    assert 'api_base_url = "http://***@host/v1?key=***"  # file' in out


def test_show_names_a_value_that_cannot_be_used(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """It showed the default, marked "file", while no run accepted the file."""
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(_write(tmp_path, "[inference]\ntemperature = 5")))

    out = _main(capsys, "config")

    assert "\n# inference.temperature = 5 cannot be used (file)\n" in out
    assert "\ntemperature =" not in out


def test_effective_settings_name_each_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The environment wins over the file, and a key in neither is a default."""
    monkeypatch.setenv("PHOTO_TAGGER_MODEL", "from-env")
    rows = _by_key(
        effective_settings(
            {
                "workers": 2,
                "provider": {"model_name": "from-file", "retries": 7},
                "output": {"artist": "Old"},
            },
        ),
    )

    assert (rows["provider.model_name"].value, rows["provider.model_name"].source) == (
        "from-env",
        "environment",
    )
    assert (rows["provider.retries"].value, rows["provider.retries"].source) == (7, "file")
    assert (rows["workers"].value, rows["workers"].source) == (2, "file")
    assert rows["recursive"].source == "default"
    # [output] still feeds the copyright fields, which show under [copyright] only.
    assert (rows["copyright.artist"].value, rows["copyright.artist"].source) == ("Old", "file")
    assert "output.artist" not in rows


def test_an_unusable_provider_takes_no_value_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The variables of the default provider do not apply, and showed as set to nothing."""
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://lan:1234/v1")
    monkeypatch.setenv("LM_STUDIO_API_KEY", "sk-secret")

    rows = _by_key(effective_settings({"provider": {"provider_name": "nope"}}))

    assert rows["provider.provider_name"].problem is not None
    for key in ("provider.api_base_url", "provider.api_key"):
        assert (rows[key].value, rows[key].source) == (None, "default")


def test_a_top_level_telemetry_switch_counts_as_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """telemetry_allowed reads `telemetry = false` at the top level as well as in the table."""
    monkeypatch.delenv("PHOTO_TAGGER_TELEMETRY", raising=False)
    rows = _by_key(effective_settings({"telemetry": False}))
    assert (rows["telemetry.enabled"].value, rows["telemetry.enabled"].source) == (False, "file")


@pytest.mark.parametrize(
    ("file_config", "env", "shown"),
    [
        ({}, "/env/exiftool", ("/env/exiftool", "environment")),
        ({"exiftool_path": "/file/exiftool"}, "/env/exiftool", ("/env/exiftool", "environment")),
        # The start of a command copied the file's path into the variable: still the file's.
        ({"exiftool_path": "/file/exiftool"}, "/file/exiftool", ("/file/exiftool", "file")),
        ({"exiftool_path": "/file/exiftool"}, None, ("/file/exiftool", "file")),
        ({}, None, (None, "default")),
    ],
)
def test_the_exiftool_shown_is_the_one_a_run_uses(
    monkeypatch: pytest.MonkeyPatch,
    file_config: dict[str, str],
    env: str | None,
    shown: tuple[str | None, str],
) -> None:
    """An exported PHOTO_TAGGER_EXIFTOOL wins over the file, as it does for a run."""
    if env is None:
        monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    else:
        monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", env)
    row = _by_key(effective_settings(file_config))["exiftool_path"]
    assert shown == (row.value, row.source)


@pytest.mark.parametrize(
    ("env", "note"),
    [
        ({"DO_NOT_TRACK": "1"}, "# Telemetry is off. DO_NOT_TRACK is set."),
        ({"PHOTO_TAGGER_TELEMETRY": "0"}, "# Telemetry is off. PHOTO_TAGGER_TELEMETRY"),
        ({}, None),
    ],
)
def test_show_says_when_a_switch_overrules_the_telemetry_setting(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: dict[str, str],
    note: str | None,
) -> None:
    """`enabled = true  # default` alone read as on, while DO_NOT_TRACK kept every beacon home."""
    monkeypatch.delenv("PHOTO_TAGGER_CONFIG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    for name in ("DO_NOT_TRACK", "PHOTO_TAGGER_TELEMETRY", "PHOTO_TAGGER_NO_TELEMETRY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    out = _main(capsys, "config")

    assert "enabled = true  # default" in out
    if note is None:
        assert "# Telemetry is" not in out
    else:
        assert note in out


class _Mode(StrEnum):
    RAW = "raw"


def test_render_settings_writes_toml_values() -> None:
    """Every kind of value a setting holds comes out as TOML, top-level keys before the tables."""
    out = render_settings(
        [
            EffectiveSetting("output", "sidecar_mode", _Mode.RAW, "file"),
            EffectiveSetting("output", "vocabulary", Path("/v.txt"), "file"),
            EffectiveSetting("output", "set_tags", ["A=b", "C=d"], "file"),
            EffectiveSetting("output", "max_keywords", None, "default"),
            EffectiveSetting("output", "other", object.__new__(object), "default"),
            EffectiveSetting("", "workers", 2, "default"),
        ],
    )

    lines = out.splitlines()
    assert lines[:3] == ["workers = 2  # default", "", "[output]"]
    assert 'sidecar_mode = "raw"  # file' in lines
    # A Path prints by the system's rule: \v.txt on Windows, as JSON escapes it.
    assert f"vocabulary = {json.dumps(str(Path('/v.txt')))}  # file" in lines
    assert 'set_tags = ["A=b", "C=d"]  # file' in lines
    assert "# max_keywords is not set (default)" in lines
    assert any(line.startswith('other = "<object object') for line in lines)


@pytest.mark.parametrize(
    "value",
    [
        "Zo\u00eb \U0001f4f7",
        'a "quote" and a \\ backslash',
        "delete \x7f, tab \t, line\nend",
        "a :camera: is not an emoji code",
        float("inf"),
        1e-07,
        1e300,
        ["Artist=Zo\u00eb \U0001f4f7", "x\x7f"],
    ],
)
def test_the_printed_settings_read_back_unchanged(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    value: object,
) -> None:
    """`photo-tagger config > config.toml` must give a file that the next command can read."""
    monkeypatch.setattr(
        "photo_tagger.cli.config_command.effective_settings",
        lambda _config: [
            EffectiveSetting("copyright", "artist", value, "file"),
            EffectiveSetting("telemetry", "enabled", True, "default"),  # noqa: FBT003 - a value
        ],
    )
    assert tomllib.loads(_main(capsys, "config"))["copyright"]["artist"] == value


def test_an_accented_letter_is_printed_as_itself() -> None:
    """A German or Portuguese notice full of escapes is unreadable."""
    out = render_settings([EffectiveSetting("copyright", "artist", "Zo\u00eb", "file")])
    assert 'artist = "Zo\u00eb"  # file' in out
