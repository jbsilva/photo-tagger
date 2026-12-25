"""
The CLI's config-file layer: the user's config and environment, under the flags not typed.

:class:`ConfigFileSource` is the hook cyclopts calls at parse time. It reads the config file and the
environment again per invocation, translates their field names into option names, and records the
command and the options typed on it (:class:`Invocation`), which telemetry reports.
"""

import functools
import typing
from dataclasses import dataclass
from typing import Any, get_args

from cyclopts import App, ArgumentCollection, CycloptsError, Parameter
from cyclopts.argument import Argument, update_argument_collection
lazy from cyclopts.token import Token

from photo_tagger.cli.options import (
    ArtifactConfig,
    CopyrightConfig,
    DisplayConfig,
    FilterConfig,
    InferenceConfig,
    LogConfig,
    OutputConfig,
    PacingConfig,
    ProviderConfig,
    TelemetryConfig,
    VideoConfig,
)
from photo_tagger.config_file import (
    describe_misfit,
    find_config_file,
    fits,
    load_config,
    telemetry_allowed,
)
from photo_tagger.settings import (
    TOP_LEVEL_TYPES,
    merge_env_overrides,
)


# The config-file tables and the option group each one feeds. Drives the translation of
# config field names into CLI option names inside `ConfigFileSource`.
_CONFIG_TABLES: frozendict[str, type] = frozendict(
    {
        "provider": ProviderConfig,
        "output": OutputConfig,
        # After [output], which inherits these same fields: later tables win, and [copyright] is the
        # table the docs name and the GUI saves, so a change made there must not lose to a stale
        # [output] key.
        "copyright": CopyrightConfig,
        "inference": InferenceConfig,
        "log": LogConfig,
        "display": DisplayConfig,
        "artifacts": ArtifactConfig,
        "filter": FilterConfig,
        "telemetry": TelemetryConfig,
        "pacing": PacingConfig,
        "video": VideoConfig,
    },
)


@functools.cache
def _cli_option_names(cls: type) -> dict[str, str]:
    """Map each of *cls*'s field names to its primary long CLI option, without the dashes."""
    names: dict[str, str] = {}
    for field_name, hint in typing.get_type_hints(cls, include_extras=True).items():
        for meta in get_args(hint)[1:]:
            if not isinstance(meta, Parameter):
                continue
            declared = (meta.name,) if isinstance(meta.name, str) else (meta.name or ())
            if long_name := next((n for n in declared if n.startswith("--")), None):
                names[field_name] = long_name.removeprefix("--")
            break
    return names


# Per-command allowlist of config option names (beyond ``tag`` and ``watch`` which accept all
# tables). Scoping prevents tagging defaults like ``[output] dry_run = true`` or ``[display]
# json_output = true`` from silently hijacking ``undo``, ``set``, or ``show``. A test checks each
# list against the command's real flags, so a new flag must be added here or excluded on purpose.
# The video flags of a scan, which the commands that only call ExifTool take as well.
_VIDEO_SCAN_OPTIONS = ("videos", "video-ext", "video-live-photos")
_COMMAND_ALLOWED_OPTIONS: frozendict[str, frozenset[str]] = frozendict(
    {
        "doctor": frozenset({"model", "provider", "url", "api-key"}),
        "show": frozenset({"extensions", "recursive", *_VIDEO_SCAN_OPTIONS}),
        "set": frozenset(
            {
                "extensions",
                "recursive",
                "artist",
                "copyright",
                "rights",
                "marked",
                "preserve-copyright",
                "preserve-copyright-from-photo",
                "set",
                "backup-xmp",
                "sidecar-mode",
                "write-sidecar",
                "sidecar-override",
                "undo-log",
                *_VIDEO_SCAN_OPTIONS,
            },
        ),
        "undo": frozenset(),
        "vocabulary": frozenset(
            {
                "extensions",
                "recursive",
                "model",
                "provider",
                "url",
                "api-key",
                "retries",
                "output-language",
                *_VIDEO_SCAN_OPTIONS,
            },
        ),
        "gui": frozenset(),
    },
)


@dataclass(slots=True, frozen=True)
class _Misfit:
    """Stands for an array or a table that its flag cannot take, with the message that says so."""

    message: str


def _flag_value(name: str, annotation: object, value: object) -> object:
    """
    Return the *value* of the setting *name* for its flag, or a :class:`_Misfit`.

    Cyclopts judges each plain value itself. It skips a table without a word, though, and reads an
    array in an array as text and an empty one as the current folder.
    """
    if isinstance(value, list | dict) and not fits(annotation, value):
        return _Misfit(describe_misfit(name, value))
    return value


def cli_config_overrides(
    file_config: dict[str, Any],
    *,
    command: str | None = None,
) -> dict[str, Any]:
    """
    Flatten the nested TOML *file_config* into a dict keyed by CLI option names.

    Config files use dataclass field names (``[provider] model_name = ...``) while cyclopts matches
    config keys against the declared option names (``--model``), so each known field is translated.
    Unknown keys are dropped, keeping older versions tolerant of forward-compatible entries. When
    *command* names a non-tagging subcommand, only the options that command shares with the config
    file are returned.
    """
    flat: dict[str, Any] = {}
    for table, cls in _CONFIG_TABLES.items():
        entries = file_config.get(table)
        if table == "telemetry" or not isinstance(entries, dict):
            continue
        names = _cli_option_names(cls)
        hints = typing.get_type_hints(cls, include_extras=True)
        for key, value in entries.items():
            if (option := names.get(key)) is not None:
                flat[option] = _flag_value(f"{table}.{key}", hints[key], value)
    for key, annotation in TOP_LEVEL_TYPES.items():
        if key in file_config:
            flat[key] = _flag_value(key, annotation, file_config[key])
    if "telemetry" in file_config:
        # Read the one way every frontend reads it: a top-level `telemetry = false` counts, and a
        # value that is not a clear yes fails closed instead of stopping cyclopts.
        flat["telemetry"] = telemetry_allowed(file_config)
    if command is not None and (allowed := _COMMAND_ALLOWED_OPTIONS.get(command)) is not None:
        return {k: v for k, v in flat.items() if k in allowed}
    return flat


def _apply_config_keys(
    values: dict[str, Any],
    arguments: ArgumentCollection,
    *,
    source: str,
) -> None:
    """
    Hand each flat config key to the argument it names, with cyclopts' own matching step.

    Cyclopts' ``Dict`` config layer drops every flat key that names a command of the root app
    before it matches anything (see ``cyclopts.config._common.ConfigBase.__call__``). That is right
    for hierarchical configs and wrong for ours: our keys are option names, so ``vocabulary``,
    ``set_tags``, and ``telemetry`` were lost. An earlier version applied those keys by hand when
    ``key in app``, but under ``watch`` or ``set`` the hook gets the subcommand's app, which has no
    commands, so they were lost there (a config telemetry opt-out did not stop ``watch``).

    Calling the matching step for all keys keeps conversion, validation, and "a flag the user
    passed wins" exactly as cyclopts does them, with no filter to get wrong.
    """
    for key, value in values.items():
        if isinstance(value, _Misfit) and any(
            f"--{key}" in argument.names and not argument.tokens for argument in arguments
        ):
            msg = f"{value.message} (from {source})"
            raise CycloptsError(msg=msg)
    values = {key: value for key, value in values.items() if not isinstance(value, _Misfit)}
    if not values:
        return
    update_argument_collection(
        values,
        source,
        arguments,
        # No table nesting: these keys are option names, and a command that has no such flag
        # (doctor, gui) must skip it rather than fail.
        root_keys=(),
        allow_unknown=True,
    )


@dataclass(slots=True, frozen=True)
class Invocation:
    """What the command line asked for: the command, and the names of the options typed on it."""

    command: str = "tag"
    cli_flags: tuple[str, ...] = ()


def _typed_flags(arguments: ArgumentCollection) -> tuple[str, ...]:
    """
    Name the options typed on the command line, never their values.

    Every spelling of an option is reported by its own long name, so an alias, a short name, or a
    positional path counts as the one option it sets. A negative keeps its "no", named by the
    option's first negative, so ``--no-backup-xmp`` stays apart from ``--backup-xmp``.
    """
    names: set[str] = set()
    for argument in arguments:
        negatives = tuple(argument.negatives)
        names.update(
            _typed_flag_name(argument, token, negatives)
            for token in argument.tokens
            if token.source == "cli"
        )
    return tuple(sorted(names))


def _typed_flag_name(argument: Argument, token: Token, negatives: tuple[str, ...]) -> str:
    """Name the option one command-line token sets."""
    # A boolean's value can sit in the token: --telemetry=false turns it off, so it is the
    # negative, and --no-telemetry=false turns it on. The keyword alone said the opposite.
    if isinstance(token.implicit_value, bool) and negatives:
        return argument.name if token.implicit_value else negatives[0]
    keyword = (token.keyword or "").split("=", 1)[0]
    return negatives[0] if keyword in negatives else argument.name


# The two-state shorthand for --sidecar-mode, as typed on the command line.
_SIDECAR_SHORTHAND = frozenset({"--write-sidecar", "--embed-in-photo"})


def _drop_modes_the_shorthand_overrules(overrides: dict[str, Any], typed: tuple[str, ...]) -> None:
    """
    Leave the config file's sidecar mode out when the command line typed the shorthand for one.

    An explicit --sidecar-mode wins over --embed-in-photo, which is right when both are typed. The
    GUI writes a mode whenever it saves its settings as defaults, though, so without this a typed
    --embed-in-photo would lose to a mode the user never typed at all: what is typed wins over what
    is saved.
    """
    if _SIDECAR_SHORTHAND.intersection(typed) and "--sidecar-mode" not in typed:
        overrides.pop("sidecar-mode", None)


_FALSY_BOOL_TOKENS = frozenset({"0", "false", "no", "off"})


def _cli_flag_truthy(arguments: ArgumentCollection, option_name: str) -> bool:
    """Return True when *option_name* was explicitly enabled on the CLI (ignoring ``=false``)."""
    for argument in arguments:
        if argument.name != option_name:
            continue
        negatives = tuple(argument.negatives)
        enabled: bool | None = None
        for token in argument.tokens:
            if token.source != "cli":
                continue
            # Cyclopts parses ``--flag=false`` into an empty value with the boolean set aside as
            # the implicit value, so the text alone would read it as switched on.
            if isinstance(token.implicit_value, bool):
                enabled = token.implicit_value
                continue
            keyword = (token.keyword or "").split("=", 1)[0]
            is_falsy = bool(token.value and token.value.strip().casefold() in _FALSY_BOOL_TOKENS)
            enabled = not (keyword in negatives or is_falsy)
        return bool(enabled)
    return False


def _drop_a_notify_the_sound_implies(
    overrides: dict[str, Any],
    typed: tuple[str, ...],
    arguments: ArgumentCollection,
) -> None:
    """
    Leave the config file's ``notify`` out when the command line typed --notify-sound alone.

    --notify-sound implies --notify, but the GUI saves ``notify`` with its settings, so a saved
    ``notify = false`` would silence the sound just typed. A typed --no-notify or
    ``--notify-sound=false`` still wins.
    """
    if (
        "--notify-sound" in typed
        and _cli_flag_truthy(arguments, "--notify-sound")
        and not {"--notify", "--no-notify"}.intersection(typed)
    ):
        overrides.pop("notify", None)


def _cli_provider_token(arguments: ArgumentCollection) -> str | None:
    """Return the provider name typed via ``--provider`` on the command line, if any."""
    for argument in arguments:
        if argument.name == "--provider":
            for token in argument.tokens:
                if token.source == "cli" and token.value:
                    return token.value
    return None


class ConfigFileSource:
    """
    Cyclopts config hook that fills flags the user did not pass from env vars and the TOML file.

    Cyclopts constructs a fresh option-group instance whenever any flag from that group appears on
    the command line, so config values baked into the *default instances* would be dropped for the
    group's other fields. Routing the file and active environment overrides through cyclopts'
    config layer instead yields per-field precedence: CLI flag > env var > config file > built-in.

    The file and environment are re-read on every invocation, so tests (and long-lived processes)
    observe changes to ``$PHOTO_TAGGER_CONFIG`` and env vars without re-importing ``main``. The
    hook also records which command ran and which options were typed (:attr:`invocation`), for
    telemetry.
    """

    invocation: Invocation

    def __init__(self) -> None:
        """Start with an empty invocation until cyclopts calls the hook."""
        self.invocation = Invocation()

    def reset(self) -> None:
        """Clear the recorded invocation before a new CLI run starts."""
        self.invocation = Invocation()

    def __call__(self, _app: App, commands: tuple[str, ...], arguments: ArgumentCollection) -> None:
        """Feed env and config overrides to cyclopts for any argument without CLI tokens."""
        self.invocation = Invocation(
            command=commands[-1] if commands else "tag",
            cli_flags=_typed_flags(arguments),
        )
        merged = merge_env_overrides(
            load_config(),
            cli_provider=_cli_provider_token(arguments),
        )
        overrides = cli_config_overrides(merged, command=self.invocation.command)
        _drop_modes_the_shorthand_overrules(overrides, self.invocation.cli_flags)
        _drop_a_notify_the_sound_implies(overrides, self.invocation.cli_flags, arguments)
        if not overrides:
            return
        source = find_config_file()
        source_name = str(source) if source is not None else "environment"
        _apply_config_keys(overrides, arguments, source=source_name)


# The user's TOML config (never one in the current folder) and the environment are layered onto
# flags the user does not pass by the ConfigFileSource hook at parse time, giving per-field
# precedence (CLI flag > env var > config file > built-in). The hook re-reads both per invocation,
# so nothing config-dependent is captured at import. It also records the command and the options
# typed on it, which telemetry reports. One instance serves the whole CLI: cli/app.py builds the
# app around it, and the commands read what it recorded.
CONFIG_SOURCE = ConfigFileSource()
