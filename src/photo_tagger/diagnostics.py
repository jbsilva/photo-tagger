"""
Environment diagnostics for the ``photo-tagger doctor`` command.

Runs a short checklist (ExifTool on PATH, provider reachable, requested model served, the video
extra) and reports each result. The checks are plain functions that return structured
:class:`CheckResult` values instead of printing, so they are easy to unit-test; only
:func:`render_report` touches the terminal.
"""

import subprocess  # nosec B404  # only used to ask ExifTool for its version
from dataclasses import dataclass

from rich.console import Console
from rich.markup import escape as escape_markup

from photo_tagger import __version__
from photo_tagger.config import (
    PROVIDER_API_KEY_ENV,
    ProviderName,
    exiftool_executable,
    legacy_env_vars_set,
)
from photo_tagger.config_file import (
    PATH_KEYS,
    config_file_problem,
    find_config_file,
    load_config,
)
from photo_tagger.errors import ProviderError, VideoSupportError
from photo_tagger.metadata.exiftool_io import (
    MINIMUM_EXIFTOOL_VERSION,
    parse_exiftool_version,
)
from photo_tagger.programs import NO_CONSOLE_WINDOW, find_program
from photo_tagger.providers import PROVIDER_LABELS, get_backend, redact_url
from photo_tagger.settings import (
    describe_ignored_key,
    ignored_config_keys,
    merge_env_overrides,
    unusable_settings,
)
lazy from photo_tagger.video import video_support


# Why a check failed, as a fixed code telemetry may report (the detail text names paths and URLs).
PROBLEM_NOT_FOUND = "not-found"
PROBLEM_NO_API_KEY = "no-api-key"
PROBLEM_UNREACHABLE = "unreachable"
PROBLEM_MODEL_MISSING = "model-missing"
PROBLEM_TOO_OLD = "too-old"

# `exiftool -ver` answers at once; this only bounds a broken install.
_VERSION_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of one diagnostic check."""

    name: str
    ok: bool
    detail: str
    problem: str = ""  # one of the PROBLEM_* codes when the check failed
    # A pass with something to look at: a run goes ahead, but may not do what the user meant.
    note: bool = False


def check_exiftool() -> CheckResult:
    """
    Verify the ExifTool binary is available (pyexiftool shells out to it).

    Resolves the same way the pipeline does: an explicit ``PHOTO_TAGGER_EXIFTOOL`` / config
    ``exiftool_path`` if set, otherwise ``exiftool`` on PATH. ``find_program`` handles both: it
    checks an absolute path, and searches PATH (never the current folder) for a bare name.
    """
    target = exiftool_executable() or "exiftool"
    path = find_program(target)
    if path is None:
        return CheckResult(
            "ExifTool",
            ok=False,
            detail=f"{target!r} not found; install ExifTool (https://exiftool.org) or set "
            "PHOTO_TAGGER_EXIFTOOL",
            problem=PROBLEM_NOT_FOUND,
        )
    try:
        completed = subprocess.run(  # noqa: S603  # nosec B603  # fixed argv: the binary and -ver
            [path, "-ver"],
            capture_output=True,
            text=True,
            timeout=_VERSION_TIMEOUT_SECONDS,
            check=True,
            creationflags=NO_CONSOLE_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult(
            "ExifTool",
            ok=False,
            detail=f"{path} did not run: {exc}",
            problem=PROBLEM_NOT_FOUND,
        )
    version = completed.stdout.strip()
    if parse_exiftool_version(version) < parse_exiftool_version(MINIMUM_EXIFTOOL_VERSION):
        return CheckResult(
            "ExifTool",
            ok=False,
            detail=f"{path} is version {version}; photo-tagger needs {MINIMUM_EXIFTOOL_VERSION} "
            "or later (https://exiftool.org)",
            problem=PROBLEM_TOO_OLD,
        )
    return CheckResult("ExifTool", ok=True, detail=f"{path} (version {version})")


def check_provider(
    provider_name: ProviderName,
    model_name: str,
    *,
    api_base_url: str | None,
    api_key: str | None,
) -> CheckResult:
    """
    Verify the provider is reachable and serves *model_name*.

    Returns a single result describing the first problem found (no key, provider unreachable, or
    model absent) or success with the resolved endpoint.
    """
    backend = get_backend(provider_name)
    base_url = api_base_url or backend.default_base_url
    safe_url = redact_url(base_url)
    resolved_key = backend.resolve_api_key(api_key)

    label = f"Model '{model_name}' on {PROVIDER_LABELS.get(provider_name, provider_name)}"
    if backend.requires_api_key and not resolved_key:
        return CheckResult(
            label,
            ok=False,
            detail=(
                "provider requires an API key; set "
                f"{PROVIDER_API_KEY_ENV.get(provider_name, 'OPENAI_API_KEY')} or give a key "
                "(--api-key)"
            ),
            problem=PROBLEM_NO_API_KEY,
        )
    try:
        models = backend.list_models(base_url, resolved_key)
    except ProviderError as exc:
        if backend.lists_no_models(base_url, exc):
            # A tagging run goes on here too: the first request tells whether the model is served.
            return CheckResult(
                label,
                ok=True,
                detail=f"{safe_url} lists no models (HTTP 404), so this one is not checked. "
                "A gateway may have no list; a mistyped URL answers the same, so check it",
                note=True,
            )
        return CheckResult(
            label,
            ok=False,
            detail=f"{safe_url} unreachable: {exc}",
            problem=PROBLEM_UNREACHABLE,
        )
    if not backend.serves(model_name, models):
        return CheckResult(
            label,
            ok=False,
            detail=f"not served at {safe_url}",
            problem=PROBLEM_MODEL_MISSING,
        )
    return CheckResult(label, ok=True, detail=f"available at {safe_url}")


PROBLEM_INVALID_CONFIG = "invalid-config"


def check_config() -> CheckResult:
    """Check that the config file, if there is one, is valid TOML and holds values a run can use."""
    if (problem := config_file_problem()) is not None:
        return CheckResult(
            "Configuration",
            ok=False,
            detail=problem,
            problem=PROBLEM_INVALID_CONFIG,
        )
    path = find_config_file()
    notes: list[str] = []
    if legacy := legacy_env_vars_set():
        # Not a failure: another tool may own TEMPERATURE. But a user upgrading from 0.10 whose
        # export stopped working looks here first.
        renames = ", ".join(f"{old} (now {new})" for old, new in legacy)
        notes.append(f"photo-tagger no longer reads {renames}")
    config = load_config()
    notes += [describe_ignored_key(*entry) for entry in ignored_config_keys(config)]
    # With the environment on top: a variable that is set hides the file's value from a run.
    unusable = unusable_settings(merge_env_overrides(config))
    detail = "; ".join([str(path) if path else "none (defaults)", *unusable.values(), *notes])
    return CheckResult(
        "Configuration",
        ok=not unusable,
        detail=detail,
        problem=PROBLEM_INVALID_CONFIG if unusable else "",
        note=bool(notes),
    )


def check_video() -> CheckResult:
    """
    Report whether the video extra is installed, and what its FFmpeg cannot decode.

    Never a failure: video tagging is optional, and doctor exits 1 on any failed check. A missing
    extra is a plain line, not a note, so a photo-only install still reads as all clear.
    """
    try:
        support = video_support()
    except VideoSupportError as exc:
        if isinstance(exc.__cause__, ImportError):
            return CheckResult("Video", ok=True, detail="not installed (the video extra adds it)")
        # Installed but broken: the user asked for video tagging, so this is worth a note.
        return CheckResult("Video", ok=True, detail=str(exc), note=True)
    detail = f"PyAV {support.av_version}, FFmpeg {support.ffmpeg_version}"
    if support.missing_decoders:
        missing = ", ".join(support.missing_decoders)
        return CheckResult("Video", ok=True, detail=f"{detail}; cannot decode {missing}", note=True)
    return CheckResult("Video", ok=True, detail=detail)


def run_checks(
    provider_name: ProviderName,
    model_name: str,
    *,
    api_base_url: str | None,
    api_key: str | None,
) -> list[CheckResult]:
    """Run every diagnostic and return the results in display order."""
    return [
        check_config(),
        check_exiftool(),
        check_provider(
            provider_name,
            model_name,
            api_base_url=api_base_url,
            api_key=api_key,
        ),
    ]


def render_report(results: list[CheckResult], *, console: Console | None = None) -> bool:
    """
    Print *results* as a checklist and return True when every check passed.

    Output goes to stdout by default; tests pass a ``Console(file=...)`` to capture it.
    """
    # Unwrapped: a line break inside a path makes it useless to a script, or to copy.
    console = console or Console(soft_wrap=True)
    console.print(f"photo-tagger {__version__} environment check\n")
    for result in results:
        if not result.ok:
            mark = "[red]FAIL[/red]"
        else:
            mark = "[yellow]NOTE[/yellow]" if result.note else "[green]OK  [/green]"
        console.print(f"  {mark}  {escape_markup(result.name)}: {escape_markup(result.detail)}")
    if paths := configured_paths():
        # Relative paths in the file count from the file's own folder, which is easy to forget.
        console.print("\n  Paths from the configuration file, as photo-tagger reads them:")
        for key, value in paths:
            console.print(f"    {escape_markup(key)} = {escape_markup(value)}")
    all_ok = all(result.ok for result in results)
    if not all_ok:
        summary = "[red]Some checks failed.[/red]"
    elif any(result.note for result in results):
        summary = "[green]All checks passed.[/green] [yellow]Read the notes above.[/yellow]"
    else:
        summary = "[green]All checks passed.[/green]"
    console.print(f"\n{summary}")
    return all_ok


def configured_paths() -> list[tuple[str, str]]:
    """List the file and folder settings of the config file, ``~`` expanded and anchored."""
    config = load_config()
    found: list[tuple[str, str]] = []
    for table, keys in PATH_KEYS.items():
        entries = config.get(table)
        if isinstance(entries, dict):
            found += [(f"[{table}] {key}", str(entries[key])) for key in keys if key in entries]
    if isinstance(exiftool := config.get("exiftool_path"), str):
        found.append(("exiftool_path", exiftool))
    return found
