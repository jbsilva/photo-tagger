"""
How a run's settings layer: a typed flag, then the environment, the config file, and the default.

Config file keys reach every command that has the flag, not only the default ``tag``. Some option
names (``vocabulary``, ``set``, ``telemetry``) are also command names. Cyclopts drops such keys from
a flat config, and the hook applies them itself.
"""

import contextlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from cli_helpers import _make_jpeg, _patches, _point_config_at, _run_app
from cyclopts import CycloptsError
from loguru import logger

from photo_tagger import config_file, diagnostics
from photo_tagger.cli import (
    app as main_module,
    config_source,
    run as cli_run,
)
from photo_tagger.cli.app import app, main
from photo_tagger.cli.options import (
    DEFAULT_TELEMETRY_OPTIONS,
    known_config_keys,
    load_defaults,
    resolve_notify,
)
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


def test_config_file_fills_flags_the_user_did_not_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Config values reach the pipeline when the corresponding flags are absent."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        "workers = 2\n\n[inference]\nmax_tokens = 500\n\n[output]\nbackup_xmp = false\n",
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["options"].max_tokens == 500  # noqa: PLR2004
    assert captured["options"].backup_xmp is False
    assert captured["workers"] == 2  # noqa: PLR2004


def test_config_file_survives_sibling_cli_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Passing one flag from a group must not reset the group's other fields to built-ins.

    Regression test: config defaults used to be baked into the default group instances, and cyclopts
    rebuilds a group from class defaults whenever any of its flags is passed, silently dropping the
    config values of every sibling field.
    """
    _point_config_at(tmp_path, monkeypatch, "[inference]\nmax_tokens = 500\n")
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--temperature", "0.9"])

    assert captured["options"].temperature == 0.9  # noqa: PLR2004
    assert captured["options"].max_tokens == 500  # noqa: PLR2004


def test_config_file_sets_a_flag_a_command_shares_its_name_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    ``[output] vocabulary`` must reach the run even though a ``vocabulary`` command exists.

    Regression test: cyclopts drops every flat-config key that names a subcommand before matching it
    against anything, so this key was silently ignored the moment the command was added, while the
    keys next to it in the same table kept working.
    """
    listing = tmp_path / "keywords.txt"
    listing.write_text("Osprey\n", encoding="utf-8")
    _point_config_at(
        tmp_path,
        monkeypatch,
        f'[output]\nvocabulary = "{listing.as_posix()}"\nmax_keywords = 7\nmax_keyword_depth = 2\n',
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    vocabulary = captured["options"].vocabulary
    assert vocabulary is not None
    assert vocabulary.match("ospreys") == "Osprey"
    assert captured["options"].max_new_keywords == 7  # noqa: PLR2004 - the key next to it
    assert captured["options"].max_keyword_depth == 2  # noqa: PLR2004 - the key next to it


def test_cli_flag_beats_a_config_key_a_command_shares_its_name_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command line still wins for a key applied outside cyclopts' own config layer."""
    from_config = tmp_path / "config-keywords.txt"
    from_config.write_text("Osprey\n", encoding="utf-8")
    from_flag = tmp_path / "flag-keywords.txt"
    from_flag.write_text("Tractor\n", encoding="utf-8")
    _point_config_at(
        tmp_path,
        monkeypatch,
        f'[output]\nvocabulary = "{from_config.as_posix()}"\n',
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--vocabulary", str(from_flag)])

    assert captured["options"].vocabulary.terms == ("Tractor",)


def test_cli_flag_overrides_config_file_for_the_same_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit flag beats the config file for that field."""
    _point_config_at(tmp_path, monkeypatch, "[inference]\nmax_tokens = 500\n")
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--max-tokens", "800"])

    assert captured["options"].max_tokens == 800  # noqa: PLR2004


def test_cli_config_overrides_translates_field_names_to_option_names() -> None:
    """Renamed fields map to their CLI spelling; unknown keys and tables are dropped."""
    from photo_tagger.cli.config_source import cli_config_overrides  # noqa: PLC0415

    flat = cli_config_overrides(
        {
            "provider": {"model_name": "my-vlm", "api_base_url": "http://h:1/v1", "nope": 1},
            "output": {"use_sidecar": False},
            "telemetry": {"enabled": False},
            "display": {"progress_bar": False, "json_output": True},
            "workers": 4,
            "recursive": True,
            "exiftool_path": "/x/exiftool",
            "future_table": {"key": "value"},
        },
    )

    assert flat == {
        "model": "my-vlm",
        "url": "http://h:1/v1",
        "write-sidecar": False,
        "telemetry": False,
        "progress": False,
        "json": True,
        "workers": 4,
        "recursive": True,
    }


@pytest.mark.parametrize(
    ("telemetry", "expected"),
    [(False, False), ({"enabled": "nope"}, False), ({"enabled": "on"}, True), ({}, True)],
)
def test_cli_config_overrides_reads_telemetry_like_every_frontend(
    telemetry: object,
    *,
    expected: bool,
) -> None:
    """A top-level opt-out counts for `tag`, and a value that is no clear yes fails closed."""
    from photo_tagger.cli.config_source import cli_config_overrides  # noqa: PLC0415

    assert cli_config_overrides({"telemetry": telemetry}, command="tag") == {"telemetry": expected}


def test_suite_is_isolated_from_developer_config() -> None:
    """
    Conftest points PHOTO_TAGGER_CONFIG at an empty file, so defaults are the built-ins.

    Guards that isolation: a real ~/.config/photo-tagger/config.toml must not leak into the suite.
    (A developer config setting a relative ``summary_file`` once wrote a stray file into the repo
    when the on_complete tests fired.)
    """
    defaults = load_defaults()
    assert defaults.artifacts.summary_file is None
    assert defaults.telemetry.enabled is True


def test_load_defaults_reads_exiftool_path() -> None:
    """A config-file exiftool_path surfaces on Defaults; absent means None."""
    assert load_defaults({"exiftool_path": "/x/exiftool"}).exiftool_path == "/x/exiftool"
    assert load_defaults({}).exiftool_path is None


def test_export_exiftool_path_bridges_to_env_without_overriding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fill an unset env var from config; never override an exported one; no-op when unset."""
    import os  # noqa: PLC0415 - test-local

    monkeypatch.setattr(config_file, "configured_exiftool_path", lambda: "/cfg/exiftool")
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    config_file.export_exiftool_path()
    assert os.environ["PHOTO_TAGGER_EXIFTOOL"] == "/cfg/exiftool"

    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/env/exiftool")
    config_file.export_exiftool_path()
    assert os.environ["PHOTO_TAGGER_EXIFTOOL"] == "/env/exiftool"

    monkeypatch.setattr(config_file, "configured_exiftool_path", lambda: None)
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    config_file.export_exiftool_path()
    assert "PHOTO_TAGGER_EXIFTOOL" not in os.environ


def test_tag_reads_the_copyright_table_from_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[copyright] in the config file is how "always credit my photos" is spelled."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[copyright]\nartist = "Ada Lovelace"\ncopyright_notice = "(c) {year} {artist}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["options"].extra_fields.resolve({})["EXIF:Artist"] == "Ada Lovelace"


@pytest.mark.parametrize(("line", "expected"), [("", True), ("false", False)])
def test_tag_reads_preserve_copyright_from_photo_from_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    line: str,
    expected: bool,  # noqa: FBT001 - a parametrized value.
) -> None:
    """[copyright] preserve_copyright_from_photo = false turns the photo check off for good."""
    config = tmp_path / "config.toml"
    setting = f"preserve_copyright_from_photo = {line}\n" if line else ""
    config.write_text(f'[copyright]\nartist = "Ada"\n{setting}', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["options"].extra_fields.preserve_from_photo is expected


def test_no_write_copyright_skips_a_configured_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag skips a copyright the config file sets, for one run, without editing the file."""
    config = tmp_path / "config.toml"
    config.write_text('[copyright]\nartist = "Ada Lovelace"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--no-write-copyright"])

    assert captured["options"].extra_fields.is_empty


def test_the_copyright_table_wins_over_a_stale_output_key() -> None:
    """The GUI saves [copyright]; an older [output] artist must not undo what it saved."""
    defaults = load_defaults({"output": {"artist": "Old"}, "copyright": {"artist": "Me"}})
    assert defaults.output.artist == "Me"


def test_config_hook_records_the_command_and_the_typed_flags(tmp_path: Path) -> None:
    """The hook names what was typed, by option name, and never keeps a value."""
    main_module.app.parse_args(["watch", str(tmp_path), "--interval", "5", "-w", "2"])
    invocation = config_source.CONFIG_SOURCE.invocation
    assert invocation.command == "watch"
    assert invocation.cli_flags == ("--input", "--interval", "--workers")


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # The sound implies the alert, even over a notify = false the GUI saved.
        (["--notify-sound"], (True, True)),
        # A typed --no-notify beats the saved sound.
        (["--no-notify"], (False, False)),
    ],
)
def test_a_typed_notify_flag_beats_the_saved_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: list[str],
    expected: tuple[bool, bool],
) -> None:
    """What is typed wins over what the GUI saved, in both directions."""
    config = tmp_path / "config.toml"
    saved_off = "notify = false" if "--notify-sound" in typed else "notify_sound = true"
    config.write_text(f"[display]\n{saved_off}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    _command, bound, _ignored = main_module.app.parse_args(["--input", str(tmp_path), *typed])

    assert resolve_notify(bound.arguments["display"]) == expected


def test_config_hook_reports_an_alias_by_its_option_name(tmp_path: Path) -> None:
    """``-i`` counts as ``--input``, and a negative keeps its "no"."""
    main_module.app.parse_args(
        ["-i", str(tmp_path), "--output-language", "German", "--no-backup-xmp"],
    )
    invocation = config_source.CONFIG_SOURCE.invocation
    assert invocation.cli_flags == ("--input", "--no-backup-xmp", "--output-language")


def test_known_config_keys_cover_every_table_the_config_reads() -> None:
    """Every table and top-level key photo-tagger reads can be named in a beacon."""
    known = known_config_keys()
    assert "model_name" in known["provider"]
    assert "save_after_generating" in known["gui"]
    top_level = {"extensions", "workers", "recursive", "interface_language", "exiftool_path"}
    assert top_level | {"telemetry"} <= known[""]


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [
        ([], "http://env:4318/v1/traces"),
        (["--otel-endpoint", "http://cli:4318/v1/traces"], "http://cli:4318/v1/traces"),
    ],
)
def test_otel_endpoint_takes_cli_then_env_then_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    expected: str,
) -> None:
    """The OTLP variables beat [log] otel_endpoint, like every other variable; a flag beats both."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        '[log]\notel = true\notel_endpoint = "http://cfg:4318/v1/traces"\n',
    )
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://env:4318/")
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, patch.object(cli_run, "configure_tracing") as tracing:
        _run_app(["--input", str(image), *cli_args])

    assert tracing.call_args.kwargs["endpoint"] == expected


def test_config_scoping_keeps_dry_run_and_json_out_of_other_commands() -> None:
    """[output] dry_run and [display] json_output do not hijack undo, set, or show."""
    from photo_tagger.cli.config_source import cli_config_overrides  # noqa: PLC0415

    cfg = {
        "output": {"dry_run": True, "backup_xmp": False, "sidecar_mode": "raw"},
        "display": {"json_output": True},
        "recursive": True,
    }
    assert cli_config_overrides(cfg, command="undo") == {}
    assert cli_config_overrides(cfg, command="show") == {"recursive": True}
    set_overrides = cli_config_overrides(cfg, command="set")
    assert "dry-run" not in set_overrides
    assert "json" not in set_overrides
    assert set_overrides["backup-xmp"] is False
    assert set_overrides["sidecar-mode"] == "raw"


@pytest.mark.parametrize(
    "config_text",
    [
        "[inference]\ntemperature = 2.5\n",
        "[inference]\ntimeout_seconds = 7200\n",
        "[pacing]\nduty = 0\n",
        "[provider]\nretries = 21\n",
    ],
)
def test_an_out_of_range_config_value_stops_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_text: str,
) -> None:
    """Config values pass the same validators as flags, so a bad number fails before any work."""
    _point_config_at(tmp_path, monkeypatch, config_text)
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image)])

    assert exit_info.value.code != 0
    assert "options" not in captured


def test_a_short_timeout_is_valid_from_the_flag_and_from_the_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag and the variable share one range, so a value one of them takes the other takes."""
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}
    setup, create_agent, run_batch = _patches(captured)

    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--timeout-seconds", "0.5"])
    assert captured["options"].timeout_seconds == pytest.approx(0.5)

    monkeypatch.setenv("PHOTO_TAGGER_TIMEOUT_SECONDS", "0.5")
    captured.clear()
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
    assert captured["options"].timeout_seconds == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("env", "cli_args", "expected"),
    [
        ({}, [], ("cfg-model", 0.1)),
        (
            {"PHOTO_TAGGER_MODEL": "env-model", "PHOTO_TAGGER_TEMPERATURE": "0.7"},
            [],
            ("env-model", 0.7),
        ),
        (
            {"PHOTO_TAGGER_MODEL": "env-model", "PHOTO_TAGGER_TEMPERATURE": "0.7"},
            ["--model", "cli-model", "--temperature", "1.5"],
            ("cli-model", 1.5),
        ),
    ],
)
def test_cli_then_env_then_config_for_a_string_and_a_number(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    cli_args: list[str],
    expected: tuple[str, float],
) -> None:
    """Through the real parser: a flag beats its variable, and the variable beats config.toml."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        '[provider]\nmodel_name = "cfg-model"\n\n[inference]\ntemperature = 0.1\n',
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent as agent_factory, run_batch:
        _run_app(["--input", str(image), *cli_args])

    model, temperature = expected
    assert agent_factory.call_args.args[1] == model
    assert captured["options"].temperature == pytest.approx(temperature)


def test_the_cli_warns_about_a_config_key_it_does_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A renamed key or a typo did nothing, without a word: the run used the built-in value."""
    # cspell:ignore modle nmodle - the typo the warning is for.
    _point_config_at(tmp_path, monkeypatch, 'language = "pt_BR"\n[provider]\nmodle = "qwen"\n')
    warnings: list[str] = []
    handler = logger.add(
        lambda message: warnings.append(message.record["extra"].get("detail", "")),
        level="WARNING",
    )
    try:
        # main() resets the console sinks, which would remove this handler too.
        with (
            patch.object(main_module, "app"),
            patch.object(main_module, "configure_default_console_logging"),
        ):
            main_module.main(["--input", str(tmp_path)])
    finally:
        logger.remove(handler)
    assert "language is now interface_language: rename it" in warnings
    assert "provider.modle is not a setting photo-tagger reads" in warnings


def test_a_broken_config_file_stops_the_cli_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    A file that is not TOML used to read as empty, so the run went on with built-in defaults.

    That ignored every setting in it, its telemetry opt-out included.
    """
    _point_config_at(tmp_path, monkeypatch, "[telemetry\nenabled = false\n")
    with pytest.raises(SystemExit) as stopped:
        main_module.main(["--input", str(tmp_path)])
    assert stopped.value.code == 2  # noqa: PLR2004 - a usage error
    assert "not valid TOML" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["--version"], ["tag", "--help"]])
def test_help_and_version_work_with_a_broken_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    """Help and the version read no setting, so a config that is not TOML must not block them."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry\n")
    with pytest.raises(SystemExit) as stopped:
        main_module.main(argv)
    assert stopped.value.code in {0, None}


@pytest.mark.parametrize(
    ("flag", "recorded"),
    [
        ("--telemetry=false", "--no-telemetry"),
        ("--no-telemetry", "--no-telemetry"),
        ("--telemetry", "--telemetry"),
    ],
)
def test_a_boolean_set_to_false_is_recorded_as_its_negative(
    tmp_path: Path,
    flag: str,
    recorded: str,
) -> None:
    """--telemetry=false turns telemetry off, so the beacon names the negative flag."""
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}
    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), flag])
    assert recorded in config_source.CONFIG_SOURCE.invocation.cli_flags
