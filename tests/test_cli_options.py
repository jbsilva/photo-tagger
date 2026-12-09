"""Tests for the CLI option groups in photo_tagger.cli.options and their settings bases."""

import dataclasses
import inspect

import pytest

from photo_tagger import settings
from photo_tagger.cli import options as cli_options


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
def test_flag_defaults_match_the_settings_defaults(config_cls: type, settings_cls: type) -> None:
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
