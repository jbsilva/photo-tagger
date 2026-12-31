"""
TOML-based configuration file loader.

Searches for a config file in standard locations and returns its contents as a nested dict. The CLI
feeds it through cyclopts' config layer (``cli.config_source.ConfigFileSource``) so flags the
user does not pass pick up config values, while the GUI folds it into concrete defaults via
``settings.load_defaults``.

Search order (first match wins):
1. ``$PHOTO_TAGGER_CONFIG`` environment variable (explicit path)
2. ``$XDG_CONFIG_HOME/photo-tagger/config.toml`` (or ``~/.config/photo-tagger/config.toml``)

Project-local files in the current working directory are deliberately not auto-loaded: running
inside an untrusted folder (an unpacked archive, a cloned repo) must never silently redirect
``exiftool_path``, provider URLs, or prompts.
"""

import contextlib
import copy
import functools
import os
import threading
import tomllib
import types
import typing
from dataclasses import fields, replace
from pathlib import Path
from typing import Annotated, Any, get_args, get_origin
lazy from collections.abc import Callable

from loguru import logger
lazy from _typeshed import DataclassInstance

from photo_tagger.config import DEFAULT_USER_PROMPT, Bounds, expand_tilde
from photo_tagger.errors import PromptFileError


def user_config_path() -> Path:
    """
    Return the XDG-style user config path, honoring ``XDG_CONFIG_HOME``.

    A relative ``XDG_CONFIG_HOME`` is ignored, as the XDG spec says: it would resolve against the
    current folder, and ``XDG_CONFIG_HOME=.`` would bring back the project-local loading that this
    module refuses on purpose.
    """
    base = os.getenv("XDG_CONFIG_HOME")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / "photo-tagger" / "config.toml"


# The project-local file that older versions read from the current folder.
LOCAL_CONFIG_NAME = ".photo-tagger.toml"


@functools.cache
def _warn_local_config_ignored(folder: Path) -> None:
    """
    Say once per folder that its ``.photo-tagger.toml`` is no longer read.

    Older versions loaded it, so without this a user upgrading would see their settings vanish with
    no word as to why.
    """
    local = folder / LOCAL_CONFIG_NAME
    if local.is_file():
        logger.warning(
            "local_config_ignored",
            path=str(local),
            fix=f"set PHOTO_TAGGER_CONFIG={local}, or move it to {user_config_path()}",
        )


def find_config_file() -> Path | None:
    """Return the first existing config path from the search order, or None."""
    if env_path := os.getenv("PHOTO_TAGGER_CONFIG"):
        candidate = expand_tilde(env_path)
        if candidate.is_file():
            return candidate
        logger.warning("config_file_env_not_found", path=str(candidate))
        return None

    # The current folder can be gone (deleted under a running shell); then there is no file in it.
    with contextlib.suppress(OSError):
        _warn_local_config_ignored(Path.cwd())
    candidate = user_config_path()
    return candidate if candidate.is_file() else None


def config_file_kind() -> str:
    """Name where the config came from, never its path: ``env``, ``user``, or ``none``."""
    path = find_config_file()
    if path is None:
        return "none"
    return "env" if os.getenv("PHOTO_TAGGER_CONFIG") else "user"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """
    Read the TOML config file and return its contents as a nested dict.

    Returns an empty dict when *path* is None or the file cannot be read. Each caller gets a copy of
    its own, so a change one makes never reaches another.
    """
    if path is None:
        path = find_config_file()
    if path is None:
        return {}
    data, problem = _parse(path)
    if data is None:
        logger.warning("config_file_load_failed", path=str(path), error=problem)
        return {}
    logger.debug("config_file_loaded", path=str(path))
    # Absolute, so a relative PHOTO_TAGGER_CONFIG still anchors its paths to a real folder.
    return resolve_config_paths(copy.deepcopy(data), path.parent.absolute())


# The last file parsed, keyed by its path and what stat says of it. One command reads the config
# from several places (options, settings, telemetry, the exiftool path); each read parsed the file
# again. A changed file has another stat signature, so it is parsed again.
_PARSED: dict[tuple[str, int, int, int], tuple[dict[str, Any] | None, str | None]] = {}
_PARSED_LOCK = threading.Lock()


def _parse(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Return the parsed TOML of *path* and None, or None and what went wrong with it."""
    try:
        stat = path.stat()
    except OSError as exc:
        return None, f"the configuration file {path} cannot be read: {exc.strerror or exc}"
    key = (str(path.absolute()), stat.st_mtime_ns, stat.st_size, stat.st_ino)
    # Locked: when the file changes while two threads read it, one thread's clear() could fall
    # between the other's store and its lookup, which raised KeyError.
    with _PARSED_LOCK:
        if key not in _PARSED:
            _PARSED.clear()  # one config per process: only the last file is worth keeping
            _PARSED[key] = _parse_uncached(path)
        return _PARSED[key]


def _parse_uncached(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Parse *path*, naming the problem when it is not valid TOML or cannot be read."""
    try:
        # utf-8-sig: Windows PowerShell 5.1 and some editors start a file with a BOM. From the
        # bytes, because read_text turns a lone CR, which TOML forbids, into a line end.
        return tomllib.loads(path.read_bytes().decode("utf-8-sig")), None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        return None, f"the configuration file {path} is not valid TOML: {exc}"
    except OSError as exc:
        return None, f"the configuration file {path} cannot be read: {exc.strerror or exc}"


# The keys that hold a file or folder, by table ("" is the top level). A test keeps this list in
# step with the Path fields of the settings classes.
PATH_KEYS: frozendict[str, tuple[str, ...]] = frozendict(
    {
        "output": ("vocabulary",),
        "log": ("log_folder",),
        "artifacts": (
            "skip_from",
            "append_to_skip_file",
            "prompt_file",
            "summary_file",
            "csv_file",
            "cache_file",
            "lock_file",
        ),
    },
)


def resolve_config_paths(data: dict[str, Any], base: Path) -> dict[str, Any]:
    """
    Expand ``~`` in every path of a loaded config, and anchor a relative one to *base*.

    *base* is the folder of the config file. Without this, ``vocabulary = "~/keywords.txt"`` named a
    folder called ``~``, and ``log_folder = "logs"`` meant a different folder for every folder the
    command ran in, a photo library included. A blank path is dropped (it meant the current folder).
    ``exiftool_path`` is expanded too, and anchored only when it names a folder: a bare
    ``exiftool`` is a program name, looked up on PATH.
    """
    for table, keys in PATH_KEYS.items():
        entries = data.get(table)
        if not isinstance(entries, dict):
            continue
        for key in keys:
            # A number or a date is the name of a file that lost its quotes (see _converted).
            if key in entries and not isinstance(entries[key], list | dict):
                resolved = anchor_config_path(str(entries[key]), base)
                if resolved is None:
                    logger.warning("config_path_blank_ignored", table=table, key=key)
                    del entries[key]
                else:
                    entries[key] = resolved
    _resolve_exiftool_path(data, base)
    return data


def _resolve_exiftool_path(data: dict[str, Any], base: Path) -> None:
    """Expand ``exiftool_path`` in place, anchoring it only when it names a folder."""
    exiftool = data.get("exiftool_path")
    if not isinstance(exiftool, str):
        return
    if not exiftool.strip():
        logger.warning("config_path_blank_ignored", table="", key="exiftool_path")
        del data["exiftool_path"]
        return
    expanded = expand_tilde(exiftool)
    # "./exiftool" is one part once Path drops the dot, yet it names a file in a folder, as
    # the ExifTool lookup reads it: anchored here, it never runs from the current folder.
    named_folder = (
        expanded.is_absolute() or len(expanded.parts) > 1 or Path(exiftool).name != exiftool
    )
    if named_folder:
        data["exiftool_path"] = str(anchor_config_path(exiftool, base))


def anchor_config_path(value: str, base: Path) -> str | None:
    """Return *value* with ``~`` expanded and, when relative, under *base*; None when blank."""
    if not value.strip():
        return None
    path = expand_tilde(value)
    return str(path if path.is_absolute() else base / path)


def config_file_problem(path: Path | None = None) -> str | None:
    """
    Name what is wrong with the config file when it is not valid TOML or cannot be read, else None.

    :func:`load_config` reads such a file as empty, which runs everything on built-in defaults,
    telemetry on and copyright off included. The CLI stops on this instead, and telemetry counts
    as off: the file might hold the opt-out.
    """
    if path is None:
        path = find_config_file()
        named = os.getenv("PHOTO_TAGGER_CONFIG")
        if path is None and named:
            # Asked for by name, so its absence is a mistake (a typo, a volume not mounted), not
            # "no config": the defaults would run, telemetry on and the copyright off included.
            return f"PHOTO_TAGGER_CONFIG names {named}, which is not a file"
    if path is None:
        return None
    return _parse(path)[1]


_TRUE_WORDS = frozenset({"true", "1", "yes", "on"})


def telemetry_allowed(config: dict[str, Any]) -> bool:
    """
    Read ``[telemetry] enabled`` from a loaded config, failing closed.

    A real boolean is taken as it is, and so are the usual words for one (``"true"``, ``"off"``).
    Anything else counts as off: ``bool("false")`` is True, so a quoted opt-out used to switch
    telemetry on, and a consent setting must never be undone by a typo.
    """
    if "telemetry" not in config:
        return True
    table = config["telemetry"]
    if isinstance(table, dict):
        if "enabled" not in table:
            return True
        value = table["enabled"]
    else:
        value = table  # a top-level ``telemetry = false`` means the same thing
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().casefold() in _TRUE_WORDS


def configured_exiftool_path() -> str | None:
    """Return the top-level ``exiftool_path`` config value, or None when unset or not a path."""
    return exiftool_path_in(load_config())


def exiftool_path_in(config: dict[str, Any]) -> str | None:
    """
    Return *config*'s top-level ``exiftool_path``, or None when it is unset or not a path.

    A number or a table there (``exiftool_path = 1``) was turned into a string and then run as a
    program name, and crashed the window, which puts it in the environment. It is ignored with a
    warning instead, so ExifTool is looked for as usual.
    """
    value = config.get("exiftool_path")
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        logger.warning("config_value_ignored", key="exiftool_path", value=repr(value)[:80])
        return None
    return value


def export_exiftool_path() -> None:
    """Bridge a config ``exiftool_path`` into ``PHOTO_TAGGER_EXIFTOOL`` (an exported var wins)."""
    if os.getenv("PHOTO_TAGGER_EXIFTOOL"):
        return
    if path := configured_exiftool_path():
        os.environ.setdefault("PHOTO_TAGGER_EXIFTOOL", path)


_TRUE_TEXTS = frozenset({"yes", "y", "1", "true", "t"})
_FALSE_TEXTS = frozenset({"no", "n", "0", "false", "f"})


def _read_bool(text: str) -> bool:
    """Read the words that a flag takes for a boolean."""
    word = text.lower()
    if word not in _TRUE_TEXTS | _FALSE_TEXTS:
        raise ValueError
    return word in _TRUE_TEXTS


def _read_int(text: str) -> int:
    """Read a whole number as a flag does: a prefix names its base, and a decimal is rounded."""
    number = text.lower()
    if number.lstrip("+-").startswith(("0x", "0o", "0b")):
        return int(number, 0)
    return round(float(number)) if "." in number or "e" in number else int(number)


def _read_none(text: str) -> None:
    """Read the words that a flag takes for "not set"."""
    if text.lower() not in {"none", "null"}:
        raise ValueError


# How the command line reads the text of each plain type (see cyclopts' own converters).
_READERS: frozendict[object, Callable[[str], object]] = frozendict(
    {
        bool: _read_bool,
        int: _read_int,
        float: float,
        str: str,
        Path: Path,
        type(None): _read_none,
    },
)


def _within_bounds(value: object, metadata: list[object]) -> object:
    """Return *value*, or raise ValueError for a number outside a Bounds of *metadata*."""
    if isinstance(value, int | float) and any(
        isinstance(bounds, Bounds) and value not in bounds for bounds in metadata
    ):
        raise ValueError
    return value


def _converted(annotation: object, value: object) -> object:
    """
    Convert a raw TOML *value* to the type of a field, or raise ValueError when it does not fit.

    The CLI hands the file to cyclopts, which reads each value as the text of a flag: ``"4"`` is a
    number, ``"yes"`` a boolean, and a date the text of one. The GUI and the ``config`` command read
    the file here, and must get the same value. This module stays free of cyclopts, so the rules are
    written again, and a test compares the two.

    A number outside the field's :class:`~photo_tagger.config.Bounds` does not fit either: the
    flag's validator refuses it. An annotation this does not know keeps the value as it is.
    """
    if get_origin(annotation) is Annotated:
        annotation, *metadata = get_args(annotation)
        return _within_bounds(_converted(annotation, value), metadata)
    origin = get_origin(annotation)
    if origin in (types.UnionType, typing.Union):
        for member in get_args(annotation):
            with contextlib.suppress(ValueError, OverflowError):
                return _converted(member, value)
    elif origin is list:
        # One value alone is a list of one, as for a flag typed once.
        items = value if isinstance(value, list) else [value]
        return [_converted(get_args(annotation)[0], item) for item in items]
    elif origin is typing.Literal:
        if value in get_args(annotation):
            return value
    elif annotation not in _READERS:
        return value
    elif not isinstance(value, list | dict):
        return _READERS[annotation](str(value))
    raise ValueError


def fits(
    annotation: object,
    value: object,
    check: Callable[[Any], object] | None = None,
) -> bool:
    """
    Say whether a raw TOML *value* can stand for a field typed *annotation*.

    *check* gets the converted value, and raises ValueError for one that its type does not rule out.
    """
    try:
        converted = _converted(annotation, value)
        if check is not None:
            check(converted)
    except ValueError, OverflowError:
        return False
    return True


# Shown, these would put a secret on the screen, in a log file, or in a pasted bug report. A URL can
# hold a password or a key: as text it is shown without them, and any other value is not shown.
SECRET_KEYS = frozenset({"api_key"})
URL_KEYS = frozenset({"api_base_url", "otel_endpoint"})
CREDENTIAL_KEYS = SECRET_KEYS | URL_KEYS


def shown_misfit(key: str, value: object) -> str:
    """Show a value that does not fit *key* in a message, or only its type for a credential."""
    if key in CREDENTIAL_KEYS:
        return f"*** ({type(value).__name__})"
    return repr(value)[:80]


def describe_misfit(name: str, value: object) -> str:
    """Say that *value* does not fit the setting *name* (``table.key``), for a run and doctor."""
    return f"{name} = {shown_misfit(name.rpartition('.')[2], value)} cannot be used"


def fitting_value[V](key: str, annotation: object, value: object, default: V) -> V:
    """
    Return *value* read as *annotation* (see :func:`_converted`), or warn and return *default*.

    A value of the wrong kind ("four" workers, sidecar_mode = "bogus") is left out this way: kept,
    it crashed a widget or a worker long after the read.
    """
    try:
        return _converted(annotation, value)  # type: ignore[return-value, ty:invalid-explicit-return]
    except ValueError, OverflowError:
        logger.warning("config_value_ignored", key=key, value=shown_misfit(key, value))
        return default


def apply_overrides[T: DataclassInstance](instance: T, overrides: dict[str, Any]) -> T:
    """
    Return a copy of *instance* with dataclass fields replaced by *overrides*.

    Only keys that match an existing field name are applied; unknown keys are silently skipped so
    the TOML file can contain forward-compatible entries that older versions ignore.
    """
    valid = {f.name for f in fields(instance)}
    applicable = {k: v for k, v in overrides.items() if k in valid}
    if not applicable:
        return instance

    try:
        hints = typing.get_type_hints(type(instance), include_extras=True)
    except NameError, AttributeError, TypeError:
        hints = {}

    read = {
        key: fitting_value(key, hints.get(key, object), value, getattr(instance, key))
        for key, value in applicable.items()
    }
    return replace(instance, **read)  # type: ignore[misc,no-any-return]


def read_prompt_file(prompt_file: Path | None) -> str:
    """
    Return the text of the prompt file the config names, stripped, or the default prompt for none.

    Raises :class:`~photo_tagger.errors.PromptFileError` for a file that cannot be read (a file that
    is not UTF-8 included) or that holds only whitespace. One rule for both frontends: the CLI
    stopped on an empty file, while the window quietly sent the default prompt instead.
    """
    if prompt_file is None:
        return DEFAULT_USER_PROMPT
    try:
        text = prompt_file.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"Could not read the prompt file {prompt_file}: {exc}"
        raise PromptFileError(msg) from exc
    if not text:
        msg = f"The prompt file {prompt_file} is empty"
        raise PromptFileError(msg)
    return text
