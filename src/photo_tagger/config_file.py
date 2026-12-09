"""
TOML-based configuration file loader.

Searches for a config file in standard locations and returns its contents as a nested dict. The CLI
feeds it through cyclopts' config layer (``cli.options.ConfigFileSource``) so flags the user does
not pass pick up config values, while the GUI folds it into concrete defaults via
``settings.load_defaults``.

Search order (first match wins):
1. ``$PHOTO_TAGGER_CONFIG`` environment variable (explicit path)
2. ``$XDG_CONFIG_HOME/photo-tagger/config.toml`` (or ``~/.config/photo-tagger/config.toml``)

Project-local files in the current working directory are deliberately not auto-loaded: running
inside an untrusted folder (an unpacked archive, a cloned repo) must never silently redirect
``exiftool_path``, provider URLs, or prompts.
"""

import contextlib
import functools
import os
import tomllib
import types
import typing
from dataclasses import fields, replace
from pathlib import Path
from typing import Annotated, Any, get_args, get_origin

from loguru import logger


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
        candidate = Path(env_path)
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

    Returns an empty dict when *path* is None or the file cannot be read.
    """
    if path is None:
        path = find_config_file()
    if path is None:
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        logger.warning("config_file_load_failed", path=str(path), error=str(exc))
        return {}
    logger.debug("config_file_loaded", path=str(path))
    return data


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
    try:
        with path.open("rb") as fh:
            tomllib.load(fh)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        return f"the configuration file {path} is not valid TOML: {exc}"
    except OSError as exc:
        return f"the configuration file {path} cannot be read: {exc.strerror or exc}"
    return None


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
    """Return the top-level ``exiftool_path`` config value, or None when unset."""
    value = load_config().get("exiftool_path")
    return str(value) if value else None


def export_exiftool_path() -> None:
    """Bridge a config ``exiftool_path`` into ``PHOTO_TAGGER_EXIFTOOL`` (an exported var wins)."""
    if os.getenv("PHOTO_TAGGER_EXIFTOOL"):
        return
    if path := configured_exiftool_path():
        os.environ.setdefault("PHOTO_TAGGER_EXIFTOOL", path)


def _coerce_field(annotation: object, value: object) -> object:
    """
    Convert a raw TOML value to the type required by *annotation*.

    TOML only knows strings, ints, floats, bools, datetimes, arrays, and tables. Dataclass fields
    typed as ``Path`` or ``Path | None`` therefore arrive as plain strings and must be wrapped
    explicitly.
    """
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]

    if not isinstance(value, str):
        return value

    origin = get_origin(annotation)
    if origin in (types.UnionType, typing.Union):
        if Path in get_args(annotation):
            return Path(value)
    elif annotation is Path:
        return Path(value)

    return value


def apply_overrides[T](instance: T, overrides: dict[str, Any]) -> T:
    """
    Return a copy of *instance* with dataclass fields replaced by *overrides*.

    Only keys that match an existing field name are applied; unknown keys are silently skipped so
    the TOML file can contain forward-compatible entries that older versions ignore.
    """
    valid = {f.name for f in fields(instance)}  # type: ignore[arg-type]
    applicable = {k: v for k, v in overrides.items() if k in valid}
    if not applicable:
        return instance

    try:
        hints = typing.get_type_hints(type(instance), include_extras=True)
    except NameError, AttributeError, TypeError:
        hints = {}

    coerced = {k: _coerce_field(hints.get(k, type(v)), v) for k, v in applicable.items()}
    return replace(instance, **coerced)  # type: ignore[misc,no-any-return]
