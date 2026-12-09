"""The ``config`` command: show the settings a run uses and where each came from, or the file."""

import json
import os
from enum import Enum
from pathlib import Path
from typing import Literal

from rich.console import Console

from photo_tagger.cli.telemetry_command import consent_reason, current_consent
from photo_tagger.config_file import find_config_file, load_config, user_config_path
from photo_tagger.settings import EffectiveSetting, effective_settings


type ConfigAction = Literal["show", "path"]

# Shown, these would put a secret on the screen, in a terminal log, or in a pasted bug report.
_SECRET_KEYS = frozenset({"api_key"})
_URL_KEYS = frozenset({"api_base_url", "otel_endpoint"})


def config_command(action: ConfigAction = "show", /) -> None:
    """
    Show the settings a command uses and where each comes from, or the path of the file.

    ``show`` prints every setting as TOML, each with a comment that names its source: the file, the
    environment, or the built-in default. A flag on a command still wins over all three. The API
    key is never shown, and a URL loses its password and query values. ``path`` prints the path of
    the configuration file, or where photo-tagger looks for one when there is none.

    Parameters
    ----------
    action
        What to do: ``show`` (the default) or ``path``.
    """
    console = Console(highlight=False, soft_wrap=True)
    path = find_config_file()
    if action == "path":
        console.print(str(path or user_config_path()), markup=False)
        return
    console.print(_describe_file(path), markup=False)
    settings = effective_settings(load_config())
    console.print(render_settings(settings), markup=False)
    if note := _telemetry_note(settings):
        console.print(note, markup=False)


def _describe_file(path: Path | None) -> str:
    """Say which file the settings came from, as a TOML comment."""
    if path is None:
        return f"# No configuration file. photo-tagger looks for {user_config_path()}."
    if os.getenv("PHOTO_TAGGER_CONFIG"):
        return f"# Configuration file: {path} (named by --config or PHOTO_TAGGER_CONFIG)"
    return f"# Configuration file: {path}"


def _telemetry_note(settings: list[EffectiveSetting]) -> str | None:
    """
    Say so when telemetry is not what ``[telemetry] enabled`` shows, and which switch decided.

    The environment (PHOTO_TAGGER_TELEMETRY, DO_NOT_TRACK) and the choice stored by ``telemetry on``
    or ``off`` overrule that line, and none of them is a setting of its own to list.
    """
    shown = next(s.value for s in settings if (s.table, s.key) == ("telemetry", "enabled"))
    consent = current_consent()
    if consent.send == shown:
        return None
    state = "on" if consent.send else "off"
    return f"\n# Telemetry is {state}. {consent_reason(consent.reason)}"


def render_settings(settings: list[EffectiveSetting]) -> str:
    """Render *settings* as TOML, the top-level keys first, then one table at a time."""
    lines: list[str] = []
    table: str | None = None
    for setting in sorted(settings, key=lambda s: s.table != ""):
        if setting.table != table:
            table = setting.table
            if table:
                lines.extend(["", f"[{table}]"])
        lines.append(_render_line(setting))
    return "\n".join(lines)


def _render_line(setting: EffectiveSetting) -> str:
    """Render one setting as a TOML line with its source; a value that is not set is a comment."""
    value = _shown_value(setting.key, setting.value)
    if value is None:
        return f"# {setting.key} is not set ({setting.source})"
    return f"{setting.key} = {_toml(value)}  # {setting.source}"


def _shown_value(key: str, value: object) -> object:
    """Hide a secret, and the credentials in a URL."""
    if value is None:
        return None
    if key in _SECRET_KEYS:
        return "***"
    if key in _URL_KEYS and isinstance(value, str):
        # Here, not at the top: providers loads the HTTP client, which a CLI start must not.
        from photo_tagger.providers import redact_url  # noqa: PLC0415

        return redact_url(value)
    return value


def _toml(value: object) -> str:
    """Render one value as TOML: JSON's strings, numbers, and arrays are valid TOML as well."""
    match value:
        case bool():
            return "true" if value else "false"
        case Enum():
            return json.dumps(str(value.value))
        case Path():
            return json.dumps(str(value))
        case list() | tuple():
            # The case narrowed value to a list or a tuple: it is iterable.
            return "[" + ", ".join(_toml(item) for item in value) + "]"  # NOSONAR
        case int() | float() | str():
            return json.dumps(value)
        case _:
            return json.dumps(str(value))
