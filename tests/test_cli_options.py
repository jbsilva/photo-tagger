"""Tests for the CLI option groups in photo_tagger.cli.options and their settings bases."""

import dataclasses
import inspect
import re
import typing
from typing import Any

import pytest

from photo_tagger import settings
from photo_tagger.cli import (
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
