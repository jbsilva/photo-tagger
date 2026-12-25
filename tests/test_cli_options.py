"""Tests for the CLI option groups in photo_tagger.cli.options, and how the flags parse."""

import dataclasses
import inspect
import re
import sys
import typing
from pathlib import Path
from typing import Any

import pytest
from cli_helpers import _make_jpeg, _patches, _point_config_at, _run_app

from photo_tagger import settings
from photo_tagger.cli import (
    app as main_module,
    config_source,
    options as cli_options,
)
from photo_tagger.cli.app import CONFIG_FLAG, app


def _settings_pairs() -> list[tuple[type, type]]:
    """Pair every flag group in cli.options with each settings dataclass it builds on."""
    pairs: list[tuple[type, type]] = []
    for _name, cls in inspect.getmembers(cli_options, inspect.isclass):
        if cls.__module__ != cli_options.__name__ or not dataclasses.is_dataclass(cls):
            continue
        pairs.extend(
            (cls, base)
            for base in cls.__mro__[1:]
            if base.__module__ == settings.__name__ and dataclasses.is_dataclass(base)
        )
    return pairs


def test_every_flag_group_builds_on_a_settings_dataclass() -> None:
    """The pairing below is found by inheritance, so it must not come back empty."""
    found = {config for config, _base in _settings_pairs()}
    assert cli_options.ProviderConfig in found
    assert cli_options.PacingConfig in found


@pytest.mark.parametrize(
    ("config_cls", "settings_cls"),
    _settings_pairs(),
    ids=lambda cls: cls.__name__,
)
def test_flag_defaults_match_the_settings_defaults(
    config_cls: type[Any],
    settings_cls: type[Any],
) -> None:
    """
    A flag re-declares its field to add the annotation, and must keep the default with it.

    Otherwise the CLI and the GUI (which reads the settings dataclasses) start from different
    values.
    """
    flag_group = config_cls()
    plain = settings_cls()
    for field in dataclasses.fields(settings_cls):
        assert getattr(flag_group, field.name) == getattr(plain, field.name), field.name


def test_old_main_module_still_runs_the_cli() -> None:
    """The conda-forge recipe still calls photo_tagger.main:main."""
    from photo_tagger.cli import main  # noqa: PLC0415
    from photo_tagger.main import main as old_main  # noqa: PLC0415

    assert old_main is main


def test_the_battery_floor_range_matches_the_pacer() -> None:
    """The pacer's own ceiling and the shared range must stay the same number."""
    from photo_tagger.config import BATTERY_FLOOR_BOUNDS  # noqa: PLC0415
    from photo_tagger.pacing import MAX_BATTERY_FLOOR  # noqa: PLC0415

    assert BATTERY_FLOOR_BOUNDS.high == MAX_BATTERY_FLOOR


@pytest.mark.parametrize(
    ("bounds_args", "inside", "outside"),
    [
        ((1, 100, False), [1, 50, 100], [0, 101]),
        ((0.0, 3600.0, True), [0.001, 3600.0], [0.0, -1.0, 3600.5]),
    ],
)
def test_bounds_take_the_edges_they_name(
    bounds_args: tuple[float, float, bool],
    inside: list[float],
    outside: list[float],
) -> None:
    """A closed range takes both edges; an open low edge refuses the edge itself."""
    from photo_tagger.config import Bounds  # noqa: PLC0415

    low, high, above_low = bounds_args
    bounds = Bounds(low, high, above_low=above_low)
    assert all(value in bounds for value in inside)
    assert not any(value in bounds for value in outside)
    assert bounds.validator_kwargs() == {"gt" if above_low else "gte": low, "lte": high}


# Flags a command has, and the config file could fill, but which it must not take from the config:
# a saved tagging default would hijack it (a dry run that writes nothing, JSON instead of a table).
_DELIBERATELY_NOT_FROM_CONFIG = {
    "show": {"json"},
    "set": {"dry-run"},
    "undo": {"dry-run"},
}


def _config_option_names() -> set[str]:
    """Name every option the config file can fill, by its long flag without the dashes."""
    names = set(settings.TOP_LEVEL_KEYS)
    for cls in config_source._CONFIG_TABLES.values():  # noqa: SLF001 - the table under test.
        names |= set(config_source._cli_option_names(cls).values())  # noqa: SLF001 - same.
    return names


def test_the_cli_reads_every_config_table() -> None:
    """
    A table the CLI does not know is ignored with no warning: its keys still count as known.

    The order matters too: when two tables hold one key, the later table wins.
    """
    cli_tables = config_source._CONFIG_TABLES  # noqa: SLF001 - the table under test.

    assert list(cli_tables) == list(settings.CONFIG_TABLES)
    for table, cls in cli_tables.items():
        assert issubclass(cls, settings.CONFIG_TABLES[table]), table


def _command_flags(command: str) -> set[str]:
    """Name every long flag *command* really takes, as cyclopts assembles it."""
    from photo_tagger.cli.app import app  # noqa: PLC0415

    return {
        name.removeprefix("--")
        for argument in app[command].assemble_argument_collection()
        for name in argument.names
        if name.startswith("--")
    }


@pytest.mark.parametrize(
    "command",
    sorted(config_source._COMMAND_ALLOWED_OPTIONS),  # noqa: SLF001 - the table under test.
)
def test_each_command_takes_every_config_option_it_has_a_flag_for(command: str) -> None:
    """A new flag on a scoped command reaches its allowlist, or is left out on purpose here."""
    allowed = config_source._COMMAND_ALLOWED_OPTIONS[command]  # noqa: SLF001 - the table under test.
    flags = _command_flags(command)
    expected = (flags & _config_option_names()) - _DELIBERATELY_NOT_FROM_CONFIG.get(command, set())

    assert allowed == expected


@pytest.mark.parametrize(
    ("config_cls", "settings_cls"),
    _settings_pairs(),
    ids=lambda cls: cls.__name__,
)
def test_flag_types_match_the_settings_types(
    config_cls: type[Any],
    settings_cls: type[Any],
) -> None:
    """
    A flag re-declares its field with the settings type, only wrapped in its annotation.

    The settings schema is the one source of what a value may be; a flag that changed the type would
    take values from the command line that the GUI and the config file refuse.
    """
    flag_hints = typing.get_type_hints(config_cls)
    for name, settings_type in typing.get_type_hints(settings_cls).items():
        assert flag_hints[name] == settings_type, name


def _flags_in(*texts: str | None) -> set[str]:
    """Return each long flag that *texts* name."""
    return {*re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text or "") for text in texts}


def test_every_flag_a_help_text_names_exists() -> None:
    """A user who copies a flag out of --help must not get a usage error."""
    # main() takes --config out before cyclopts parses, so no command declares it.
    everywhere = {CONFIG_FLAG, "--help", "--version"}
    known, named = set(everywhere), set()
    for command in (app, *(app[name] for name in app if not name.startswith("-"))):
        arguments = command.assemble_argument_collection()
        own = everywhere.union(*(argument.names for argument in arguments))
        in_options = _flags_in(*(argument.parameter.help for argument in arguments))
        # The help of an option is read under its own command, so it names only flags of that one.
        assert in_options - own == set(), command.name
        known |= own
        # The text above the options may send the reader to a flag of another command.
        named |= in_options | _flags_in(command.help, command.help_epilogue)

    assert "--from-export" in known
    assert "--duty" in named
    assert named - known == set()


@pytest.mark.parametrize(
    ("sidecar_mode", "use_sidecar", "expected"),
    [
        # Nothing asked: the non-destructive default.
        (None, None, "all"),
        # The old two-state flags still mean what they always did.
        (None, True, "all"),
        (None, False, "none"),
        # The mode is the specific answer, so it wins over the shorthand either way.
        ("raw", None, "raw"),
        ("raw", False, "raw"),
        ("none", True, "none"),
    ],
)
def test_resolve_sidecar_mode_precedence(
    sidecar_mode: str | None,
    expected: str,
    *,
    use_sidecar: bool | None,
) -> None:
    """--sidecar-mode wins; --write-sidecar/--embed-in-photo stay the two-state shorthand."""
    from photo_tagger.cli.options import OutputConfig, resolve_sidecar_mode  # noqa: PLC0415

    output = OutputConfig(sidecar_mode=sidecar_mode, use_sidecar=use_sidecar)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert resolve_sidecar_mode(output) == expected


@pytest.mark.parametrize(
    ("notify_flag", "sound_flag", "expected"),
    [
        (None, False, (False, False)),
        (False, False, (False, False)),
        (True, False, (True, False)),
        (True, True, (True, True)),
        # --notify-sound alone: the sound is how the notification announces itself.
        (None, True, (True, True)),
        # A typed --no-notify (or notify = false in the config file) beats the sound.
        (False, True, (False, False)),
    ],
)
def test_resolve_notify_precedence(
    expected: tuple[bool, bool],
    *,
    notify_flag: bool | None,
    sound_flag: bool,
) -> None:
    """The two alert flags fold into (raise an alert, make it audible)."""
    from photo_tagger.cli.options import DisplayConfig, resolve_notify  # noqa: PLC0415

    display = DisplayConfig(notify=notify_flag, notify_sound=sound_flag)

    assert resolve_notify(display) == expected


def test_sidecar_mode_reaches_the_pipeline_options() -> None:
    """A config file's [output] sidecar_mode lands on the options the pipeline writes with."""
    from photo_tagger.cli.options import load_defaults, to_processing_options  # noqa: PLC0415

    defaults = load_defaults({"output": {"sidecar_mode": "raw"}})

    options = to_processing_options(defaults.output, defaults.inference)

    assert options.sidecar_mode == "raw"


def test_sidecar_overrides_reach_the_pipeline_options() -> None:
    """A config file's [output] sidecar_overrides lands on the options, parsed per extension."""
    from photo_tagger.cli.options import load_defaults, to_processing_options  # noqa: PLC0415

    defaults = load_defaults({"output": {"sidecar_overrides": ["DNG=photo"]}})

    options = to_processing_options(defaults.output, defaults.inference)

    assert options.sidecar_overrides == {".dng": "photo"}


def test_sidecar_override_flag_reaches_the_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag wins over the config file's list, and it leaves the mode it sits beside alone."""
    _point_config_at(tmp_path, monkeypatch, '[output]\nsidecar_overrides = ["tif=both"]\n')
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--sidecar-override", "dng=photo"])

    # A list flag replaces the config's list, as every repeatable flag does.
    assert captured["options"].sidecar_overrides == {".dng": "photo"}
    assert captured["options"].sidecar_mode == "all"


def test_sidecar_override_typo_fails_before_any_photo(tmp_path: Path) -> None:
    """A wrong target is a parse error, not a run that quietly writes sidecars instead."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--sidecar-override", "dng=embed"])

    assert exit_info.value.code != 0
    assert "options" not in captured


def test_preserve_flags_reach_the_pipeline_per_field() -> None:
    """Each field's keep-or-replace answer travels on its own, keywords included."""
    from photo_tagger.cli.options import load_defaults, to_processing_options  # noqa: PLC0415

    defaults = load_defaults(
        {"output": {"preserve_description": True, "preserve_keywords": False}},
    )

    options = to_processing_options(defaults.output, defaults.inference)

    assert options.preserve_existing_description is True
    assert options.preserve_existing_title is False
    assert options.preserve_existing_kw is False


@pytest.mark.parametrize(
    "command",
    [
        [],
        ["watch"],
        ["show"],
        ["set", "--artist", "Ada"],
        ["vocabulary", "--output", "v.txt"],
    ],
    ids=["tag", "watch", "show", "set", "vocabulary"],
)
def test_input_takes_the_photos_a_shell_pattern_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
) -> None:
    """`-i trip/*.jpg` failed with "Unused Tokens": the option took the first photo only."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    photos = [_make_jpeg(tmp_path / name) for name in ("a.jpg", "b.jpg", "c.jpg")]
    first, second, third = map(str, photos)
    flags = {flag for flag in command if flag.startswith("--")} | {"--input"}

    for typed in (
        ["-i", first, second, third],
        ["-i", first, "--input", second, "~/c.jpg"],
        ["-i", first, "-i", second, "-i", third],
        [first, second, third],
    ):
        _command, bound, _ignored = main_module.app.parse_args([*command, *typed])
        assert bound.arguments["inputs"] == photos
        assert set(config_source.CONFIG_SOURCE.invocation.cli_flags) == flags


@pytest.mark.parametrize("typed", [["-i"], ["-i", "a.jpg", "missing.jpg"]])
def test_input_still_refuses_no_path_and_a_missing_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: list[str],
) -> None:
    """Taking several paths must not turn a typing mistake into a smaller run."""
    monkeypatch.chdir(tmp_path)
    _make_jpeg(tmp_path / "a.jpg")

    with pytest.raises(SystemExit):
        main_module.app.parse_args(typed)


@pytest.mark.parametrize("flag", ["--interval", "--settle"])
def test_watch_waits_of_more_than_a_day_are_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    """An endless interval ended in a traceback, and with an endless settle no photo was ready."""
    main_module.app.parse_args(["watch", str(tmp_path), flag, "86400"])

    for seconds in ("inf", "1e300", "86401"):
        with pytest.raises(SystemExit):
            main_module.app.parse_args(["watch", str(tmp_path), flag, seconds])
        assert "86400.0" in capsys.readouterr().err


def test_a_path_flag_expands_a_tilde_after_the_equals_sign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shell leaves ``--vocabulary=~/kw.txt`` alone, which named a folder called ``~``."""
    home = tmp_path / "home"
    (home / "photos").mkdir(parents=True)
    (home / "kw.txt").write_text("Bird\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # what Windows expands ~ from

    _command, bound, _ignored = main_module.app.parse_args(
        ["--input=~/photos", "--vocabulary=~/kw.txt", "--cache-file=~/cache.sqlite"],
    )

    assert bound.arguments["inputs"] == [home / "photos"]
    assert bound.arguments["output"].vocabulary == home / "kw.txt"
    assert bound.arguments["artifacts"].cache_file == home / "cache.sqlite"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows expands ~name for any name")
def test_a_path_flag_with_an_unknown_user_is_a_usage_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``~nosuchuser/kw.txt`` made Path.expanduser raise, and the CLI died with a traceback."""
    with pytest.raises(SystemExit) as stopped:
        main_module.app.parse_args(["--input", str(tmp_path), "--vocabulary=~nosuchuser-pt/kw.txt"])
    assert stopped.value.code == 2  # noqa: PLR2004 - a usage error
    captured = capsys.readouterr()
    assert "~nosuchuser-pt/kw.txt" in captured.out + captured.err
