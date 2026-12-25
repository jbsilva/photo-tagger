"""
Config file keys reach every command that has the flag, not only the default ``tag``.

Some option names (``vocabulary``, ``set``, ``telemetry``) are also command names. Cyclopts drops
such keys from a flat config, and the hook applies them itself. These tests parse each command with
a config that holds them.
"""

import contextlib
from pathlib import Path

import pytest
from cyclopts import CycloptsError

from photo_tagger import diagnostics
from photo_tagger.cli.app import app, main
from photo_tagger.cli.options import DEFAULT_TELEMETRY_OPTIONS
from photo_tagger.cli.telemetry import USAGE_EXIT
from photo_tagger.config_file import load_config
from photo_tagger.settings import effective_settings


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a config whose keys share names with commands, and point the CLI at it."""
    (tmp_path / "kw.txt").write_text("Bird\n", encoding="utf-8")
    (tmp_path / "photo.jpg").write_bytes(b"")
    config = tmp_path / "config.toml"
    config.write_text(
        f'[output]\nvocabulary = "{(tmp_path / "kw.txt").as_posix()}"\n'
        '[copyright]\nset_tags = ["XMP-dc:Source=z"]\n'
        "[telemetry]\nenabled = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    return tmp_path


@pytest.mark.parametrize("command", [[], ["watch"]])
def test_a_run_command_reads_the_keys_that_share_a_command_name(
    config_dir: Path,
    command: list[str],
) -> None:
    """``tag`` and ``watch`` both see the vocabulary, the extra tags, and the opt-out."""
    _command, bound, _ignored = app.parse_args([*command, str(config_dir)])

    assert bound.arguments["output"].vocabulary == config_dir / "kw.txt"
    assert bound.arguments["output"].set_tags == ["XMP-dc:Source=z"]
    assert bound.arguments["telemetry_config"].enabled is False


def test_watch_honors_the_telemetry_opt_out_in_the_config_file(config_dir: Path) -> None:
    """A user who opted out in the file is not counted by a long-running watch."""
    assert DEFAULT_TELEMETRY_OPTIONS.enabled is True  # the opt-out must come from the file

    _command, bound, _ignored = app.parse_args(["watch", str(config_dir)])

    assert bound.arguments["telemetry_config"].enabled is False


@pytest.mark.parametrize("command", [[], ["watch"]])
def test_a_typed_telemetry_flag_beats_the_opt_out_in_the_config_file(
    config_dir: Path,
    command: list[str],
) -> None:
    """docs/telemetry.md: --telemetry wins over enabled = false for that run."""
    _command, bound, _ignored = app.parse_args([*command, str(config_dir), "--telemetry"])

    assert bound.arguments["telemetry_config"].enabled is True


def test_set_reads_the_extra_tags_from_the_config_file(config_dir: Path) -> None:
    """``set`` writes the configured ``--set`` tags along with the typed fields."""
    _command, bound, _ignored = app.parse_args(
        ["set", str(config_dir / "photo.jpg"), "--artist", "B"],
    )

    assert bound.arguments["copyright_config"].set_tags == ["XMP-dc:Source=z"]


@pytest.mark.parametrize("command", [["config"], ["doctor"], ["--dry-run", "photo.jpg"]])
@pytest.mark.parametrize(
    "config_text",
    [
        '[provider]\napi_key = ["hunter2"]\n',
        '[provider]\napi_base_url = ["http://me:hunter2@host/v1"]\n',
        '[log]\notel_endpoint = ["http://me:hunter2@host/v1"]\n',
    ],
)
def test_a_credential_written_as_an_array_is_never_printed(
    command: list[str],
    config_text: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The value cannot be used, and the message about it ends up in logs and bug reports."""
    config = tmp_path / "config.toml"
    config.write_text(config_text, encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    monkeypatch.setenv("COLUMNS", "500")  # no line break inside the secret
    # The one check that reads the file: the others ask a server and ExifTool.
    monkeypatch.setattr(
        diagnostics,
        "run_checks",
        lambda *_args, **_kwargs: [diagnostics.check_config()],
    )

    with contextlib.suppress(SystemExit):
        main(command)

    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert printed
    assert "hunter2" not in printed


@pytest.mark.parametrize("command", [[], ["watch"]])
def test_a_table_for_a_plain_value_stops_a_run_and_names_the_key(
    command: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run went on at the built-in temperature without a word, while doctor failed."""
    config = tmp_path / "config.toml"
    config.write_text("[inference]\ntemperature = {a = 1}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    monkeypatch.setenv("COLUMNS", "500")

    with pytest.raises(SystemExit) as stopped:
        app.parse_args([*command, str(tmp_path)])

    assert stopped.value.code == USAGE_EXIT
    assert "inference.temperature = {'a': 1} cannot be used" in capsys.readouterr().err
    # A typed flag takes its place, and a command without the flag does not care.
    _command, bound, _ignored = app.parse_args([*command, str(tmp_path), "--temperature", "0.5"])
    assert bound.arguments["inference"].temperature == 0.5  # noqa: PLR2004 - as typed
    app.parse_args(["show", str(tmp_path)])


_REFUSED = sentinel("_REFUSED")


def _value_a_run_uses(field: str, photo: Path) -> object:
    """Parse a real ``tag`` command line, and return *field* from what it hands to the command."""
    try:
        _command, bound, _ignored = app.parse_args(
            [str(photo)],
            exit_on_error=False,
            print_error=False,
        )
    except CycloptsError:
        return _REFUSED
    if (name := {"extensions": "image_extensions"}.get(field, field)) in bound.arguments:
        return bound.arguments[name]
    return next(
        getattr(group, field) for group in bound.arguments.values() if hasattr(group, field)
    )


@pytest.mark.parametrize(
    "line",
    [
        'workers = "4"',
        'workers = "0x4"',
        'workers = "2.6"',
        "workers = 2.5",
        'workers = "1e1"',
        'workers = "1e999"',
        'workers = "four"',
        "workers = true",
        "workers = 0",
        "workers = [4]",
        "workers = {a = 1}",
        "extensions = {}",
        'recursive = "YES"',
        'recursive = "f"',
        "recursive = 1",
        "recursive = 2",
        "recursive = 1.0",
        'recursive = "on"',
        "extensions = 3",
        'extensions = ["cr3", "jpg"]',
        "output.preserve_title = 'true'",
        "output.sidecar_mode = 'raw'",
        "output.sidecar_mode = 'none'",
        "output.sidecar_mode = 'RAW'",
        "output.sidecar_mode = 1",
        "output.use_sidecar = 'none'",
        "output.vocabulary = 'missing.txt'",
        "output.vocabulary = 123",
        "artifacts.prompt_file = 'missing.txt'",
        "artifacts.skip_from = 'missing.txt'",
        # A folder where a file goes, and a file where a folder goes.
        "output.vocabulary = '.'",
        "artifacts.skip_from = '.'",
        "artifacts.append_to_skip_file = '.'",
        "artifacts.prompt_file = '.'",
        "artifacts.summary_file = '.'",
        "artifacts.csv_file = '.'",
        "artifacts.cache_file = '.'",
        "artifacts.lock_file = '.'",
        "log.log_folder = 'config.toml'",
        "log.log_folder = 'missing'",
        "output.max_keywords = '7'",
        "output.max_keywords = 'none'",
        "output.max_keywords = 0",
        "output.sidecar_overrides = 'dng=photo'",
        "output.sidecar_overrides = []",
        "output.sidecar_overrides = 'dng=bogus'",
        "output.sidecar_overrides = ['cr3=photo', 'dng']",
        "copyright.artist = 2024",
        "copyright.artist = true",
        "copyright.artist = 'none'",
        "copyright.artist = ''",
        "copyright.artist = ['Me']",
        "copyright.set_tags = 'XMP-dc:Source=z'",
        "copyright.set_tags = [1, 2.5, true]",
        "copyright.set_tags = []",
        "copyright.set_tags = [[1]]",
        "copyright.set_tags = [{a = 1}]",
        "copyright.set_tags = {a = 1}",
        "copyright.marked = 'n'",
        "copyright.marked = 'maybe'",
        "filter.newer_than = 2024-01-01",
        "filter.newer_than = 2024-01-01T10:30:00Z",
        "filter.newer_than = 10:30:00",
        "filter.newer_than = 'soon'",
        "filter.older_than = ''",
        "filter.older_than = 'none'",
        "inference.temperature = 1",
        "inference.temperature = '0.5'",
        "inference.temperature = 5",
        "inference.temperature = 'warm'",
        "inference.temperature = {a = 1}",
        "provider.retries = '2'",
        "provider.api_key = 12345",
        "log.console_log_level = 'DEBUG'",
        "log.console_log_level = 10",
        "log.log_folder = []",
    ],
)
def test_the_config_command_reads_each_value_as_a_run_does(
    line: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two readers judge one file: cyclopts for a run, the settings for `config` and the GUI."""
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"")
    config = tmp_path / "config.toml"
    config.write_text(f"{line}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    field = line.partition(" = ")[0].rpartition(".")[2]

    row = next(row for row in effective_settings(load_config()) if row.key == field)
    shown = _REFUSED if row.problem else row.value

    used = _value_a_run_uses(field, photo)
    assert (type(shown), shown) == (type(used), used)
