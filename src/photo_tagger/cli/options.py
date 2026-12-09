"""
CLI option groups and their config-file-aware defaults.

Each dataclass below is a group of related ``photo-tagger`` flags. Cyclopts' ``Parameter(name="*")``
flattens the fields onto the top-level CLI, so users still pass ``--temperature 0.5``, ``--no-
backup-xmp``, etc. The grouping keeps the ``tag`` entry point's signature small enough to satisfy
Sonar's S107 parameter-count rule without burying the option metadata inside ``main``.

Splitting this out of ``main`` keeps the CLI *schema* (what flags exist, their help, their defaults)
separate from the orchestration logic that consumes it.

A TOML config file, if found, supplies values for flags the user does not pass on the command line.
It is fed through cyclopts' own config layer (:class:`ConfigFileSource`) rather than baked into the
default instances, because cyclopts builds a *fresh* group instance whenever any flag from that
group appears on the command line; baked-in defaults would silently drop the config values of every
sibling field in that group. The hook gives true per-field precedence: CLI flag > config file >
built-in default. It also means config values pass through the same conversion and validation as
flags, so a mistyped value fails with a clean CLI error instead of a traceback later.

``load_defaults`` still resolves the config into concrete instances for callers that never parse a
command line (the GUI).
"""

import functools
import typing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, get_args

from cyclopts import App, ArgumentCollection, Parameter, Token, validators
from cyclopts.argument import update_argument_collection
from cyclopts.config import Dict as _CycloptsDictConfig

from photo_tagger import telemetry

# Runtime import (not type-only): cyclopts evaluates the Annotated[ProviderName, ...] field
# below to validate the --provider choices, so the name must exist at class-definition time. From
# config, not providers, which loads the HTTP client for every command, --help included.
from photo_tagger.config import (
    BATTERY_FLOOR_BOUNDS,
    BATTERY_RESUME_BOUNDS,
    DEFAULT_BATTERY_FLOOR,
    DEFAULT_BATTERY_RESUME,
    DEFAULT_DIMENSIONS,
    DEFAULT_DUTY_PERCENT,
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_INTERVAL_SECONDS,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_PAUSE_MINUTES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_NAME,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_RETRIES,
    DEFAULT_SETTLE_SECONDS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_WORK_MINUTES,
    DUTY_PERCENT_BOUNDS,
    FREQUENCY_PENALTY_BOUNDS,
    INTERVAL_BOUNDS,
    JPEG_DIMENSIONS_BOUNDS,
    JPEG_QUALITY_BOUNDS,
    MAX_KEYWORDS_BOUNDS,
    MAX_PAUSE_MINUTES_BOUNDS,
    MAX_TERMS_BOUNDS,
    MAX_TOKENS_BOUNDS,
    MIN_USES_BOUNDS,
    RETRIES_BOUNDS,
    SESSION_GAP_BOUNDS,
    SETTLE_BOUNDS,
    TEMPERATURE_BOUNDS,
    TIMEOUT_SECONDS_BOUNDS,
    WORK_MINUTES_BOUNDS,
    WORKERS_BOUNDS,
    LogLevel,
    ProviderName,
    SidecarMode,
    expand_tilde,
)
from photo_tagger.config_file import find_config_file, load_config, telemetry_allowed
from photo_tagger.metadata.write_plan import parse_sidecar_overrides
from photo_tagger.settings import (
    DEFAULT_EXTENSIONS,
    DEFAULT_RECURSIVE,
    DEFAULT_WORKERS,
    TOP_LEVEL_KEYS,
    ArtifactSettings,
    CopyrightSettings,
    Defaults,
    DisplaySettings,
    FilterSettings,
    InferenceSettings,
    LogSettings,
    OutputSettings,
    PacingSettings,
    ProviderSettings,
    TelemetrySettings,
    VocabularyBuildSettings,
    WatchSettingsConfig,
    known_config_keys,
    load_defaults,
    merge_env_overrides,
    resolve_notify,
    resolve_sidecar_mode,
    resolve_sidecar_overrides,
    to_extra_fields,
    to_pacing_plan,
    to_processing_options,
    to_trim_rules,
)
from photo_tagger.telemetry.facts import endpoint_kind, extension_list, marked_label


if typing.TYPE_CHECKING:
    from collections.abc import Sequence


__all__ = [
    "CONFIG_SOURCE",
    "DEFAULT_ARTIFACTS_OPTIONS",
    "DEFAULT_COPYRIGHT_OPTIONS",
    "DEFAULT_DISPLAY_OPTIONS",
    "DEFAULT_EXTENSIONS",
    "DEFAULT_FILTER_OPTIONS",
    "DEFAULT_INFERENCE_OPTIONS",
    "DEFAULT_LOG_OPTIONS",
    "DEFAULT_OUTPUT_OPTIONS",
    "DEFAULT_PACING_OPTIONS",
    "DEFAULT_PROVIDER_OPTIONS",
    "DEFAULT_RECURSIVE",
    "DEFAULT_TELEMETRY_OPTIONS",
    "DEFAULT_WATCH_OPTIONS",
    "DEFAULT_WORKERS",
    "ArtifactConfig",
    "ConfigFileSource",
    "CopyrightConfig",
    "Defaults",
    "DisplayConfig",
    "DoctorApiKeyFlag",
    "DoctorModelFlag",
    "DoctorProviderFlag",
    "DoctorUrlFlag",
    "FilterConfig",
    "ImageExtensionsFlag",
    "InferenceConfig",
    "InputsFlag",
    "Invocation",
    "LogConfig",
    "OutputConfig",
    "PacingConfig",
    "ProviderConfig",
    "RunOptions",
    "ScanExtensionsFlag",
    "ScanRecursiveFlag",
    "SetBackupXmpFlag",
    "SetDryRunFlag",
    "SetSidecarModeFlag",
    "SetSidecarOverridesFlag",
    "SetUndoLogFlag",
    "SetUseSidecarFlag",
    "ShowAllTagsFlag",
    "ShowAsJsonFlag",
    "TagRecursiveFlag",
    "TagWorkersFlag",
    "TelemetryConfig",
    "UndoDryRunFlag",
    "UndoForceFlag",
    "UndoRunFlag",
    "UndoShowListFlag",
    "VocabularyBuildConfig",
    "VocabularyFromExportFlag",
    "VocabularyInputsFlag",
    "VocabularyOutputFlag",
    "WatchConfig",
    "WatchInputsFlag",
    "WatchRecursiveFlag",
    "cli_config_overrides",
    "expand_home",
    "known_config_keys",
    "load_defaults",
    "resolve_notify",
    "resolve_sidecar_mode",
    "resolve_sidecar_overrides",
    "to_extra_fields",
    "to_pacing_plan",
    "to_processing_options",
    "to_telemetry_settings",
    "to_trim_rules",
    "validate_pacing",
    "validate_sidecar_overrides",
]


def expand_home(type_: object, tokens: Sequence[Token]) -> Path | list[Path]:
    """
    Turn a path flag's text into a Path, with a leading ``~`` expanded.

    A shell expands ``~`` only at the start of a word, so ``--vocabulary=~/kw.txt`` arrived as a
    folder named ``~`` in the current folder.
    """
    paths = [expand_tilde(token.value) for token in tokens]
    return paths if typing.get_origin(type_) is list else paths[0]


@dataclass(frozen=True)
class ProviderConfig(ProviderSettings):
    """Backend provider, model id, and credential overrides."""

    model_name: Annotated[
        str,
        Parameter(name=("--model", "-m"), help="Vision-language model name"),
    ] = DEFAULT_MODEL_NAME
    provider_name: Annotated[
        ProviderName,
        Parameter(
            name=("--provider",),
            help=(
                "Backend provider: 'ollama', 'lmstudio', 'llamacpp', or 'openai' (any "
                "OpenAI-compatible API)"
            ),
        ),
    ] = "lmstudio"
    api_base_url: Annotated[
        str | None,
        Parameter(name=("--url", "-u"), help="Provider API base URL"),
    ] = None
    api_key: Annotated[
        str | None,
        Parameter(
            name=("--api-key", "-k"),
            help=(
                "Provider API key. Prefer env vars (OLLAMA_API_KEY, LM_STUDIO_API_KEY,"
                " LLAMA_CPP_API_KEY, OPENAI_API_KEY) over this flag. Note: CLI args are visible"
                " in process listings!"
            ),
        ),
    ] = None
    retries: Annotated[
        int,
        Parameter(
            name=("--retries",),
            validator=validators.Number(**RETRIES_BOUNDS.validator_kwargs()),
            help="Number of automatic validation retries",
        ),
    ] = DEFAULT_RETRIES


@dataclass(frozen=True)
class InferenceConfig(InferenceSettings):
    """Sampling, prompt (language, hint), and image-encoding knobs sent to the model."""

    output_language: Annotated[
        str,
        Parameter(
            name=("--output-language",),
            help=(
                "Language for the generated title, description, and keywords (any language "
                "name the model understands, e.g. 'German' or 'Brazilian Portuguese')"
            ),
        ),
    ] = DEFAULT_OUTPUT_LANGUAGE
    repair_language: Annotated[
        bool,
        Parameter(
            name=("--repair-language",),
            negative="--no-repair-language",
            help=(
                "When the generated text mixes writing systems, spend one more model call asking "
                "for it in the output language (e.g. 'Ocarina' for a stray '陶笛'). Off by "
                "default; the photos are flagged either way"
            ),
        ),
    ] = False
    hint: Annotated[
        str | None,
        Parameter(
            name=("--hint",),
            help=(
                "A note about every photo in this run that the model must trust over its own "
                "reading of the image, e.g. 'The animal in these photos is a deer'. Useful when "
                "the model keeps misidentifying a subject"
            ),
        ),
    ] = None
    temperature: Annotated[
        float,
        Parameter(
            name=("--temperature",),
            validator=validators.Number(**TEMPERATURE_BOUNDS.validator_kwargs()),
            help="Sampling temperature (0.0-2.0)",
        ),
    ] = DEFAULT_TEMPERATURE
    max_tokens: Annotated[
        int,
        Parameter(
            name=("--max-tokens",),
            validator=validators.Number(**MAX_TOKENS_BOUNDS.validator_kwargs()),
            help="Maximum tokens to generate",
        ),
    ] = DEFAULT_MAX_TOKENS
    timeout_seconds: Annotated[
        float,
        Parameter(
            name=("--timeout-seconds",),
            validator=validators.Number(**TIMEOUT_SECONDS_BOUNDS.validator_kwargs()),
            help=(
                "Timeout of one model request, in seconds. A timed-out request is sent once more, "
                "then the photo waits for the retry pass"
            ),
        ),
    ] = DEFAULT_TIMEOUT_SECONDS
    frequency_penalty: Annotated[
        float,
        Parameter(
            name=("--frequency-penalty",),
            validator=validators.Number(**FREQUENCY_PENALTY_BOUNDS.validator_kwargs()),
            help="Penalty on repeated tokens (-2.0 to 2.0); discourages chant-style output loops",
        ),
    ] = DEFAULT_FREQUENCY_PENALTY
    jpeg_dimensions: Annotated[
        int,
        Parameter(
            name=("--jpeg-dimensions",),
            validator=validators.Number(**JPEG_DIMENSIONS_BOUNDS.validator_kwargs()),
            help=(
                "Longest edge in pixels of the JPEG sent to the model, and the biggest lever on "
                "speed: prefill scales with the pixel count. 640 (faster), 768 (more detail), "
                "896 (large text), 1024 (fine text). Changing it starts a fresh cache namespace"
            ),
        ),
    ] = DEFAULT_DIMENSIONS
    jpeg_quality: Annotated[
        int,
        Parameter(
            name=("--jpeg-quality",),
            validator=validators.Number(**JPEG_QUALITY_BOUNDS.validator_kwargs()),
            help="JPEG quality (1-100) for the image sent to the model",
        ),
    ] = DEFAULT_JPEG_QUALITY


@dataclass(frozen=True)
class CopyrightConfig(CopyrightSettings):
    """
    Authorship and rights fields, plus the raw escape hatch for any other tag.

    Nothing here involves the model: these are the fields only the photographer knows. The ``set``
    command takes this group on its own, to stamp photos without calling a model; ``tag`` and
    ``watch`` inherit it through :class:`OutputConfig` and write it in the same ExifTool call as the
    generated metadata, so a run credits every photo it touches.
    """

    artist: Annotated[
        str | None,
        Parameter(
            name=("--artist", "--creator"),
            help=(
                "Who took the photo. Written to EXIF:Artist, XMP-dc:Creator, and IPTC:By-line, so "
                "every application that shows a credit finds one"
            ),
        ),
    ] = None
    copyright_notice: Annotated[
        str | None,
        Parameter(
            name=("--copyright",),
            help=(
                "The copyright notice, written to EXIF:Copyright, IPTC:CopyrightNotice, and "
                "XMP-dc:Rights. Use {year} for the year the photo was taken and {artist} for the "
                "name, e.g. 'Copyright (c) {year} {artist}, All rights reserved'. A placeholder "
                'can read any tag and fall back: {EXIF:Artist|XMP-dc:Creator|"Unknown"}'
            ),
        ),
    ] = None
    rights: Annotated[
        str | None,
        Parameter(
            name=("--rights",),
            help=(
                "XMP-dc:Rights, for when it should read differently from --copyright: XMP is UTF-8 "
                "and safe for '© {year}' where EXIF gets '(c) {year}'. Defaults to --copyright"
            ),
        ),
    ] = None
    marked: Annotated[
        bool | None,
        Parameter(
            name=("--marked",),
            negative="--not-marked",
            help=(
                "Set XMP-xmpRights:Marked, the flag that says whether the photo is under copyright "
                "(--marked) or in the public domain (--not-marked). Left alone unless asked for"
            ),
        ),
    ] = None
    preserve_copyright: Annotated[
        bool,
        Parameter(
            name=("--preserve-copyright",),
            help=(
                "Keep the name and the notice a photo already has. --no-preserve-copyright "
                "replaces them"
            ),
        ),
    ] = True
    preserve_copyright_from_photo: Annotated[
        bool,
        Parameter(
            name=("--preserve-copyright-from-photo",),
            help=(
                "When writing an XMP sidecar, also preserve a credit or copyright notice already "
                "embedded in the photo so the sidecar cannot shadow it. "
                "--no-preserve-copyright-from-photo checks only the sidecar itself"
            ),
        ),
    ] = True
    set_tags: Annotated[
        list[str] | None,
        Parameter(
            name=("--set",),
            help=(
                "Write any other tag, as TAG=VALUE, using ExifTool's own tag names (repeat this "
                "option). For example --set 'XMP-xmpRights:WebStatement=https://example.com/terms'."
                " An empty value deletes the tag. Applied after everything else, so it wins"
            ),
        ),
    ] = None


def validate_filter_date(_type: type, value: str | None) -> None:
    """
    Refuse a --newer-than or --older-than that is no ISO 8601 date, as a usage error (exit 2).

    Checked when the run had already started, it exited 1, like a run that failed.
    """
    if value is None:
        return
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            # The run attaches the local zone to a naive date: 0001-01-01 then overflows in an
            # east zone. An aware date is used as it is, so it is not converted here either.
            parsed.astimezone()
    except ValueError, OverflowError, OSError:
        msg = f"{value!r} is not an ISO 8601 date, such as 2024-01-01 or 2024-01-01T14:30"
        raise ValueError(msg) from None


def validate_sidecar_overrides(_type: type, entries: list[str] | None) -> None:
    """Refuse a malformed --sidecar-override at parse time, before the first photo is read."""
    parse_sidecar_overrides(entries)


@dataclass(frozen=True)
class OutputConfig(OutputSettings, CopyrightConfig):
    """
    How metadata is merged with existing tags and where it is written.

    Inherits :class:`CopyrightConfig` so ``tag`` and ``watch`` accept the authorship flags without a
    tenth option-group parameter, which would put both commands over the parameter count a single
    function can be read at. The same reason ``--otel`` lives in :class:`LogConfig`. It is the right
    group either way: a copyright notice is part of what a run writes.
    """

    preserve_keywords: Annotated[
        bool,
        Parameter(
            name=("--preserve-keywords",),
            negative="--overwrite-keywords",
            help="Preserve existing keywords in XMP files (merge) vs overwrite them",
        ),
    ] = True
    preserve_title: Annotated[
        bool,
        Parameter(
            name=("--preserve-title",),
            negative="--overwrite-title",
            help="Keep a title the photo already has (the default replaces it)",
        ),
    ] = False
    preserve_description: Annotated[
        bool,
        Parameter(
            name=("--preserve-description",),
            negative="--overwrite-description",
            help="Keep a description the photo already has (the default replaces it)",
        ),
    ] = False
    write_description: Annotated[
        bool,
        Parameter(
            name=("--write-description",),
            negative="--no-write-description",
            help="Also generate and write a short description (IFD0/XMP)",
        ),
    ] = True
    write_title: Annotated[
        bool,
        Parameter(
            name=("--write-title",),
            negative="--no-write-title",
            help="Also generate and write a title (XMP-dc:Title / IPTC:ObjectName)",
        ),
    ] = True
    write_keywords: Annotated[
        bool,
        Parameter(
            name=("--write-keywords",),
            negative="--no-write-keywords",
            help=(
                "Write keywords (merged with existing ones per --preserve-keywords). Pass "
                "--no-write-keywords to leave existing keywords untouched, e.g. to refresh only "
                "the title and description"
            ),
        ),
    ] = True
    write_copyright: Annotated[
        bool,
        Parameter(
            name=("--write-copyright",),
            negative="--no-write-copyright",
            help=(
                "Write the copyright block (--artist, --copyright, --rights, --marked, --set). On "
                "by default, and writes nothing unless one of those is set. Pass "
                "--no-write-copyright to skip it for one run without clearing your config file"
            ),
        ),
    ] = True
    backup_xmp: Annotated[
        bool,
        Parameter(
            name=("--backup-xmp",),
            negative="--no-backup-xmp",
            help="Keep a copy of each file (*_original) before its first metadata write",
        ),
    ] = True
    sidecar_mode: Annotated[
        SidecarMode | None,
        Parameter(
            name=("--sidecar-mode",),
            help=(
                "Where metadata goes: 'all' (the default) writes an XMP sidecar next to every "
                "photo, 'none' embeds it in the photo itself, 'raw' splits by file type (a sidecar "
                "for RAW files, embedded for everything else), and 'both' writes each photo and a "
                "sidecar beside it. 'raw' is the answer for a folder of RAW+JPEG pairs, where the "
                "RAWs should keep their bytes untouched but the JPEGs should carry their own "
                "metadata"
            ),
        ),
    ] = None
    use_sidecar: Annotated[
        bool | None,
        Parameter(
            name=("--write-sidecar",),
            negative="--embed-in-photo",
            help=(
                "Shorthand for --sidecar-mode: --write-sidecar is 'all' (the default), "
                "--embed-in-photo is 'none'. An explicit --sidecar-mode wins over both"
            ),
        ),
    ] = None
    sidecar_overrides: Annotated[
        list[str] | None,
        Parameter(
            name=("--sidecar-override",),
            validator=validate_sidecar_overrides,
            help=(
                "Send one file type somewhere else than --sidecar-mode says, as EXT=TARGET with "
                "TARGET one of 'sidecar', 'photo', or 'both' (repeat this option). For example, "
                "--sidecar-override dng=photo writes into each DNG, which is where Lightroom "
                "Classic keeps a DNG's metadata"
            ),
        ),
    ] = None
    dry_run: Annotated[
        bool,
        Parameter(
            name=("--dry-run",),
            help=(
                "Run the model and log the proposed metadata for each photo, but write no "
                "metadata at all: no sidecar, and nothing into the photo. Useful for previewing "
                "prompts before committing to a batch"
            ),
        ),
    ] = False
    max_keywords: Annotated[
        int | None,
        Parameter(
            name=("--max-keywords",),
            validator=validators.Number(**MAX_KEYWORDS_BOUNDS.validator_kwargs()),
            help=(
                "Cap the number of AI-generated keywords kept per photo before merging with "
                "existing tags. Lightroom users with already-curated catalogs typically want a "
                "lower cap (e.g. 10) so the merged keyword cloud stays readable"
            ),
        ),
    ] = None
    vocabulary: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--vocabulary",),
            validator=validators.Path(exists=True, file_okay=True, dir_okay=False),
            help=(
                "Restrict generated keywords to the terms in this file: a Lightroom keyword-list "
                "export, or a plain list of terms and 'Animal|Bird|Osprey' paths. Terms are "
                "matched ignoring case, punctuation, and plurals, and every match is rewritten to "
                "the file's own spelling and hierarchy, so a run cannot seed your catalog with "
                "near-duplicates of keywords you already have"
            ),
        ),
    ] = None
    vocabulary_strict: Annotated[
        bool,
        Parameter(
            name=("--vocabulary-strict",),
            help=(
                "Drop generated keywords that --vocabulary does not cover instead of writing them "
                "as-is. The run summary lists every dropped term and how often it came up, so the "
                "vocabulary can grow on purpose rather than by accident"
            ),
        ),
    ] = False
    session_gap_minutes: Annotated[
        float,
        Parameter(
            name=("--session-gap",),
            validator=validators.Number(**SESSION_GAP_BOUNDS.validator_kwargs()),
            help=(
                "Group photos into shoots separated by this many idle minutes (by capture time, "
                "falling back to file mtime) and make each shoot's keywords agree with itself: "
                "the spelling and the hierarchy most of the session used win for all of it. "
                "Nothing in a session is written until every photo in it has been analyzed. "
                "0 (the default) processes each photo on its own, as before"
            ),
        ),
    ] = 0.0


@dataclass(frozen=True)
class LogConfig(LogSettings):
    """
    Where a run's diagnostics go: the loguru sinks, and optional OpenTelemetry tracing.

    The ``--otel`` flags share this group rather than forming their own because a tenth option group
    would push ``watch`` past the parameter count a single function can be read at. They are the
    same kind of thing as the log sinks anyway: output about the run, for whoever is debugging it.
    """

    file_log_level: Annotated[
        LogLevel,
        Parameter(name="--file-log-level", help="Log level for file (use 'OFF' to disable)"),
    ] = "DEBUG"
    console_log_level: Annotated[
        LogLevel,
        Parameter(
            name="--console-log-level",
            help="Log level for console (use 'OFF' to disable)",
        ),
    ] = "INFO"
    log_folder: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--log-folder",),
            validator=validators.Path(file_okay=False, dir_okay=True),
            help=(
                "Folder where log files are stored. Default: 'logs' in the state folder "
                "(~/.local/state/photo-tagger/logs)"
            ),
        ),
    ] = None
    otel: Annotated[
        bool,
        Parameter(
            name=("--otel",),
            negative="--no-otel",
            help=(
                "Export an OpenTelemetry trace of every model call (timings, tokens, failures) to "
                "your own collector: Logfire, Jaeger, Grafana Tempo, anything speaking OTLP over "
                "HTTP. Off by default, and needs an endpoint from --otel-endpoint, "
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT, or OTEL_EXPORTER_OTLP_ENDPOINT. The photos "
                "themselves are never exported"
            ),
        ),
    ] = False
    otel_endpoint: Annotated[
        str | None,
        Parameter(
            name=("--otel-endpoint",),
            help=(
                "Where to send traces, e.g. http://localhost:4318/v1/traces. Defaults to "
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT, then OTEL_EXPORTER_OTLP_ENDPOINT plus "
                "/v1/traces"
            ),
        ),
    ] = None
    otel_content: Annotated[
        bool,
        Parameter(
            name=("--otel-content",),
            negative="--no-otel-content",
            help=(
                "Include the prompt and the generated title, description, and keywords in the "
                "exported traces. Off by default because that text describes your photos; turn it "
                "on when debugging a prompt against a collector you trust. Photo bytes stay out "
                "either way"
            ),
        ),
    ] = False


@dataclass(frozen=True)
class FilterConfig(FilterSettings):
    """Filters applied to the resolved file list before the pipeline runs."""

    skip_tagged: Annotated[
        bool,
        Parameter(
            name=("--skip-tagged",),
            help=(
                "Skip files whose image or XMP sidecar already has keywords, a description, "
                "or a title (set by an earlier run, Lightroom, or another tool)"
            ),
        ),
    ] = False
    newer_than: Annotated[
        str | None,
        Parameter(
            name=("--newer-than",),
            validator=validate_filter_date,
            help=(
                "Drop files whose mtime is on or before this ISO 8601 timestamp "
                "(e.g. 2024-01-01 or 2024-01-01T14:30). Naive timestamps are treated as "
                "local time"
            ),
        ),
    ] = None
    older_than: Annotated[
        str | None,
        Parameter(
            name=("--older-than",),
            validator=validate_filter_date,
            help=(
                "Drop files whose mtime is on or after this ISO 8601 timestamp. "
                "Combine with --newer-than to select a window"
            ),
        ),
    ] = None


@dataclass(frozen=True)
class DisplayConfig(DisplaySettings):
    """
    How a run makes itself visible: the progress bar, per-image NDJSON, the alert when it ends.

    The desktop notification lives here rather than in a group of its own because it answers the
    same question the other two do, and because one more option group would put ``tag`` and
    ``watch`` over Sonar's parameter cap for no gain in clarity.
    """

    progress_bar: Annotated[
        bool,
        Parameter(
            name=("--progress",),
            negative="--no-progress",
            help=(
                "Show a live rich progress bar (default on interactive terminals). Disabled "
                "automatically when stderr is not a tty (CI, redirected output)"
            ),
        ),
    ] = True
    json_output: Annotated[
        bool,
        Parameter(
            name=("--json",),
            help=(
                "Emit one NDJSON line per processed photo to stdout (file, status, title, "
                "description, keywords, written_keywords, token usage, seconds, cache flag, "
                "retry flag, foreign_terms, error). Useful for piping into other tools. Logs and "
                "progress stay on stderr"
            ),
        ),
    ] = False
    # None is "not set", so --notify-sound alone can imply it while a typed --no-notify still wins.
    notify: Annotated[
        bool | None,
        Parameter(
            name=("--notify",),
            negative="--no-notify",
            help=(
                "Raise a desktop notification when the batch finishes, so a long run can be "
                "started and walked away from. Uses whatever notifier the OS already ships "
                "(osascript, notify-send, a PowerShell toast); best-effort, and skipped in "
                "silence on a machine that has none"
            ),
        ),
    ] = None
    notify_sound: Annotated[
        bool,
        Parameter(
            name=("--notify-sound",),
            negative="--no-notify-sound",
            help=(
                "Play a sound with the notification, falling back to the terminal bell where "
                "the platform offers nothing better. Implies --notify, unless --no-notify is set"
            ),
        ),
    ] = False


@dataclass(frozen=True)
class ArtifactConfig(ArtifactSettings):
    """Optional sidecar files the run reads (prompt, skip list) or writes (summary, cache)."""

    skip_from: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--skip-from",),
            # No exists=True: a missing file is an empty list, so the resume recipe works on the
            # first run, when --append-to-skip-file has not created the file yet.
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "Path to a newline-delimited text file that lists the photos to skip: bare "
                "filenames or full paths, matched case-insensitively"
            ),
        ),
    ] = None
    append_to_skip_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--append-to-skip-file",),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "Append the path of each successfully-processed file to this file. "
                "Created if it does not exist. Pass the same path to --skip-from on later "
                "runs to resume work without redoing finished photos"
            ),
        ),
    ] = None
    prompt_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--prompt-file",),
            validator=validators.Path(exists=True, file_okay=True, dir_okay=False),
            help=(
                "Override the default user prompt with the contents of this file. The "
                "prompt is used as-is; existing photo metadata (keywords, GPS, location) "
                "is appended automatically as before"
            ),
        ),
    ] = None
    summary_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--summary-file",),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "Write a JSON summary of the run (success counts, failed files, token usage, "
                "wall time) to this path on completion. Created if missing"
            ),
        ),
    ] = None
    csv_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--csv-file",),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "Write a CSV report with one row per photo: filename, generated title, "
                "description, and keywords, the keywords already on the file, the camera/location "
                "EXIF read as context, and per-photo token usage and timing. Rows stream as photos "
                "finish, so a stopped run still leaves a valid file. Created if missing"
            ),
        ),
    ] = None
    cache_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--cache-file",),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "SQLite cache of model outputs keyed by image-content hash and model name. "
                "The hash covers the image data only and ignores metadata, so embedding tags "
                "does not change it: a second run over the same folder still hits the cache "
                "instead of calling the model again. (Formats ExifTool cannot content-hash "
                "fall back to a whole-file hash, which re-embedding does change.) Created if "
                "missing; safe to delete to clear the cache"
            ),
        ),
    ] = None
    undo_log: Annotated[
        bool,
        Parameter(
            name=("--undo-log",),
            negative="--no-undo-log",
            help=(
                "Record every file this run writes to a journal under the state directory, so "
                "'photo-tagger undo' can put it back. On by default: the runs worth undoing are "
                "the ones nobody planned to. Journals are small and pruned automatically"
            ),
        ),
    ] = True
    lock_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--lock-file",),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "Acquire an exclusive file lock on this path before running. Refuses "
                "to start if another photo-tagger process holds the same lock, preventing "
                "two runs from racing on the same folder"
            ),
        ),
    ] = None


@dataclass(frozen=True)
class WatchConfig(WatchSettingsConfig):
    """
    How the ``watch`` command scans for photos, waits for each one, and works through a batch.

    Only the ``watch`` command takes these, and like the vocabulary build flags they have no entry
    in ``_CONFIG_TABLES``: ``interval`` and ``settle`` belong to one command, not to a run.
    ``workers`` is the exception. It is the same knob ``tag`` takes, and it still reads its config
    key from the file's top level, because config keys resolve by CLI option name rather than by
    which group holds the field. It lives here so ``watch`` stays inside the parameter budget.
    """

    interval: Annotated[
        float,
        Parameter(
            name=("--interval",),
            validator=validators.Number(**INTERVAL_BOUNDS.validator_kwargs()),
            help="Seconds between folder scans",
        ),
    ] = DEFAULT_INTERVAL_SECONDS
    settle: Annotated[
        float,
        Parameter(
            name=("--settle",),
            validator=validators.Number(**SETTLE_BOUNDS.validator_kwargs()),
            help=(
                "Seconds a file must sit unchanged before it is tagged, so a photo still being "
                "copied is left alone until the copy finishes"
            ),
        ),
    ] = DEFAULT_SETTLE_SECONDS
    workers: Annotated[
        int,
        Parameter(
            name=("--workers", "-w"),
            validator=validators.Number(**WORKERS_BOUNDS.validator_kwargs()),
            help="Photos to process concurrently per batch",
        ),
    ] = DEFAULT_WORKERS


@dataclass(frozen=True)
class VocabularyBuildConfig(VocabularyBuildSettings):
    """Filters the ``vocabulary`` command applies when turning a keyword census into a file."""

    min_uses: Annotated[
        int,
        Parameter(
            name=("--min-uses",),
            validator=validators.Number(**MIN_USES_BOUNDS.validator_kwargs()),
            help=(
                "Keep a keyword only when the library uses it at least this many times. The "
                "single most useful knob: in a catalog an AI has been writing to, most keywords "
                "are used once and are one-offs, not vocabulary"
            ),
        ),
    ] = 2
    max_terms: Annotated[
        int | None,
        Parameter(
            name=("--max-terms",),
            validator=validators.Number(**MAX_TERMS_BOUNDS.validator_kwargs()),
            help=(
                "Cap the file at this many keywords, dropping the least used first. A model's "
                "prompt lists only the first 120, so a smaller file is more of it seen. Pass 0 "
                "for no cap"
            ),
        ),
    ] = 4800
    allow_digits: Annotated[
        bool,
        Parameter(
            name=("--allow-digits",),
            help=(
                "Keep keywords containing digits. They are dropped by default because they are "
                "nearly always measurements or model numbers ('19.5V', '0 Percent Battery') "
                "rather than subjects"
            ),
        ),
    ] = False
    output_language: Annotated[
        str,
        Parameter(
            name=("--output-language",),
            help=(
                "Language the catalog's keywords are in. Only English plurals can be folded "
                "onto their singular; naming any other language keeps 'Alles' and 'Alle' apart "
                "instead of dropping one of them as a variant"
            ),
        ),
    ] = DEFAULT_OUTPUT_LANGUAGE
    flat: Annotated[
        bool,
        Parameter(
            name=("--flat",),
            help=(
                "Write bare keywords instead of their hierarchies. Worth using when the source "
                "hierarchy is not trustworthy, since a vocabulary imposes its own on every photo "
                "it matches"
            ),
        ),
    ] = False
    report_file: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--report",),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help=(
                "Write a CSV of every dropped keyword, its usage count, and the rule that cut it. "
                "This is what makes the thresholds tunable rather than a guess"
            ),
        ),
    ] = None
    organize: Annotated[
        bool,
        Parameter(
            name=("--organize",),
            help=(
                "Ask the model for the two things counting cannot settle: which keywords are "
                "synonyms of each other (folded into one, the others kept as {synonyms} so they "
                "still match), and what hierarchy the list should have. Never decides what to "
                "keep, and never invents a keyword. Needs a reachable provider"
            ),
        ),
    ] = False
    organize_workers: Annotated[
        int,
        Parameter(
            name=("--organize-workers",),
            validator=validators.Number(**WORKERS_BOUNDS.validator_kwargs()),
            help="Model requests to run at once while organizing. The list is sent in chunks",
        ),
    ] = 1


@dataclass(frozen=True)
class TelemetryConfig(TelemetrySettings):
    """Anonymous, opt-out usage telemetry toggle."""

    enabled: Annotated[
        bool,
        Parameter(
            name=("--telemetry",),
            negative="--no-telemetry",
            help=(
                "Send anonymous usage stats (the settings and features used, model, batch size, "
                "OS, CPU/GPU model, RAM size, timing, outcomes) and anonymous crash reports (error "
                "type and stack trace, code locations only) to help guide development. No photos, "
                "file paths, filenames, tags, prompts, error messages, or personal data are ever "
                "sent. Disable with --no-telemetry, enabled = false under [telemetry] in the "
                "config file, PHOTO_TAGGER_TELEMETRY=0, or the cross-tool DO_NOT_TRACK=1 (the last "
                "three also cover the commands without this flag). PHOTO_TAGGER_TELEMETRY=1 sends "
                "anyway when DO_NOT_TRACK is set"
            ),
        ),
    ] = True


@dataclass(frozen=True)
class PacingConfig(PacingSettings):
    """
    How hard a run is allowed to push the machine (see :mod:`photo_tagger.pacing`).

    Everything here is off by default. A run that is not asked to slow down never does.
    """

    duty: Annotated[
        int,
        Parameter(
            name=("--duty",),
            validator=validators.Number(**DUTY_PERCENT_BOUNDS.validator_kwargs()),
            help=(
                "Percentage of the time the run may work, resting for the remainder. 100 (the "
                "default) works flat out. Use it to keep the fans quiet, to leave the machine "
                "usable, or to draw less power on average than the charger supplies"
            ),
        ),
    ] = DEFAULT_DUTY_PERCENT
    battery_floor: Annotated[
        int,
        Parameter(
            name=("--battery-floor",),
            validator=validators.Number(**BATTERY_FLOOR_BOUNDS.validator_kwargs()),
            help=(
                "Battery percentage at which the run rests until the charge comes back. 0 never "
                "watches the battery. Above 90 the run warns and carries on: a plugged-in laptop "
                "is rarely brim full, so a floor up there rests after nearly every window. Only "
                "ever rests while a charger is plugged in, since on battery power a rest "
                "recharges nothing"
            ),
        ),
    ] = DEFAULT_BATTERY_FLOOR
    battery_resume: Annotated[
        int,
        Parameter(
            name=("--battery-resume",),
            validator=validators.Number(**BATTERY_RESUME_BOUNDS.validator_kwargs()),
            help=(
                "Battery percentage that ends a rest started by --battery-floor. Defaults to 15 "
                "points above the floor"
            ),
        ),
    ] = DEFAULT_BATTERY_RESUME
    work_minutes: Annotated[
        float,
        Parameter(
            name=("--work-minutes",),
            validator=validators.Number(**WORK_MINUTES_BOUNDS.validator_kwargs()),
            help=(
                "Minutes of work between rests, for a run that --duty or --battery-floor has "
                "asked to rest; on its own it changes nothing. A rest falls at the first photo "
                "boundary after the window, never in the middle of a photo, and never after "
                "every photo: short rests charge nothing and give a model server the chance to "
                "unload"
            ),
        ),
    ] = DEFAULT_WORK_MINUTES
    max_pause_minutes: Annotated[
        float,
        Parameter(
            name=("--max-pause-minutes",),
            validator=validators.Number(**MAX_PAUSE_MINUTES_BOUNDS.validator_kwargs()),
            help=(
                "Longest a single rest may last, in minutes, for a run that --duty or "
                "--battery-floor has asked to rest. Bounds the wait for a battery that is "
                "charging slowly, and keeps the run under the idle timeout that makes a model "
                "server unload its model"
            ),
        ),
    ] = DEFAULT_MAX_PAUSE_MINUTES


# The config-file tables and the option group each one feeds. Drives the translation of
# config field names into CLI option names inside `ConfigFileSource`.
_CONFIG_TABLES: dict[str, type] = {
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
}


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
_COMMAND_ALLOWED_OPTIONS: dict[str, frozenset[str]] = {
    "doctor": frozenset({"model", "provider", "url", "api-key"}),
    "show": frozenset({"extensions", "recursive"}),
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
        },
    ),
    "gui": frozenset(),
}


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
        for key, value in entries.items():
            if (option := names.get(key)) is not None:
                flat[option] = value
    for key in TOP_LEVEL_KEYS:
        if key in file_config:
            flat[key] = file_config[key]
    if "telemetry" in file_config:
        # Read the one way every frontend reads it: a top-level `telemetry = false` counts, and a
        # value that is not a clear yes fails closed instead of stopping cyclopts.
        flat["telemetry"] = telemetry_allowed(file_config)
    if command is not None and (allowed := _COMMAND_ALLOWED_OPTIONS.get(command)) is not None:
        return {k: v for k, v in flat.items() if k in allowed}
    return flat


def _apply_shadowed_keys(
    values: dict[str, Any],
    arguments: ArgumentCollection,
    *,
    source: str,
) -> None:
    """
    Set the flags cyclopts' own config layer refuses to look at, because a command shares the name.

    Cyclopts drops every flat-config key that names a subcommand before it matches anything (see
    ``cyclopts.config._common.ConfigBase.__call__``), which is right for hierarchical configs and
    wrong for ours: our keys are option names, so ``[output] vocabulary`` was silently ignored the
    moment a ``vocabulary`` command existed. These keys are therefore handed to the argument they
    name directly, mirroring what cyclopts would have done with them.

    This is cyclopts' own matching step, called directly on the keys its filter removed, rather than
    a second implementation of it: conversion, validation, and "a flag the user passed wins" all
    behave exactly as they do for every other key.
    """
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
        for token in argument.tokens:
            if token.source != "cli":
                continue
            # A boolean's value can sit in the token: --telemetry=false turns it off, so it is the
            # negative, and --no-telemetry=false turns it on. The keyword alone said the opposite.
            if isinstance(token.implicit_value, bool) and negatives:
                names.add(argument.name if token.implicit_value else negatives[0])
                continue
            keyword = (token.keyword or "").split("=", 1)[0]
            names.add(negatives[0] if keyword in negatives else argument.name)
    return tuple(sorted(names))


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

    def __call__(self, app: App, commands: tuple[str, ...], arguments: ArgumentCollection) -> None:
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
        # Keys that share a name with a command never reach the delegate below, so take them out
        # first and apply them by hand.
        shadowed = {key: value for key, value in overrides.items() if key in app}
        for key in shadowed:
            del overrides[key]
        delegate = _CycloptsDictConfig(
            data=overrides,
            # The keys are global option names, not per-command tables, and commands that lack a
            # given flag (gui, doctor) must ignore it rather than error.
            use_commands_as_keys=False,
            allow_unknown=True,
            source=source_name,
        )
        delegate(app, commands, arguments)
        _apply_shadowed_keys(shadowed, arguments, source=source_name)


@dataclass(slots=True, frozen=True)
class RunOptions:
    """
    Everything one ``tag`` or ``watch`` invocation parsed, as one value.

    The run hands it from step to step whole, instead of a dozen groups by hand, and telemetry reads
    its settings off the same value.
    """

    provider: ProviderSettings
    inference: InferenceSettings
    output: OutputSettings
    artifacts: ArtifactSettings
    display: DisplaySettings
    filter_: FilterSettings
    log: LogSettings
    pacing: PacingSettings
    telemetry_enabled: bool
    workers: int
    extensions: str
    recursive: bool
    inputs: list[Path] | None = None
    watch: WatchSettingsConfig | None = None


def to_telemetry_settings(options: RunOptions) -> telemetry.Settings:
    """
    Reduce a run's option groups to the bounded values telemetry reports.

    Mirrors :func:`to_processing_options`: this module owns the flags, telemetry owns what is sent.
    Nothing here keeps a path or free text: a file becomes "one is set", a hint its length.
    """
    provider, inference, output = options.provider, options.inference, options.output
    artifacts, display, filter_ = options.artifacts, options.display, options.filter_
    pacing, log = options.pacing, options.log
    from photo_tagger.providers import get_backend  # noqa: PLC0415 - loads the HTTP client

    backend = get_backend(provider.provider_name)
    url = provider.api_base_url or backend.default_base_url
    notify, notify_sound = resolve_notify(display)
    watching = options.watch or WatchConfig()
    return telemetry.Settings(
        endpoint=endpoint_kind(url),
        secure=url.lower().startswith("https://"),
        custom_url=provider.api_base_url is not None,
        api_key=bool(backend.resolve_api_key(provider.api_key)),
        retries=provider.retries,
        timeout_seconds=inference.timeout_seconds,
        temperature=inference.temperature,
        max_tokens=inference.max_tokens,
        frequency_penalty=inference.frequency_penalty,
        jpeg_dimensions=inference.jpeg_dimensions,
        jpeg_quality=inference.jpeg_quality,
        repair_language=inference.repair_language,
        hint=bool(inference.hint),
        hint_chars=len(inference.hint or ""),
        custom_prompt=artifacts.prompt_file is not None,
        workers=options.workers,
        cache=artifacts.cache_file is not None,
        max_keywords=output.max_keywords or 0,
        vocabulary=output.vocabulary is not None,
        vocabulary_strict=output.vocabulary_strict,
        session_gap_minutes=output.session_gap_minutes,
        sidecar_mode=resolve_sidecar_mode(output),
        sidecar_overrides=len(resolve_sidecar_overrides(output)),
        write_title=output.write_title,
        write_description=output.write_description,
        write_keywords=output.write_keywords,
        write_copyright=output.write_copyright,
        overwrite_title=not output.preserve_title,
        overwrite_description=not output.preserve_description,
        overwrite_keywords=not output.preserve_keywords,
        backup=output.backup_xmp,
        undo_log=artifacts.undo_log,
        dry_run=output.dry_run,
        artist=bool(output.artist),
        copyright_notice=bool(output.copyright_notice),
        rights=bool(output.rights),
        marked=marked_label(output.marked),
        overwrite_copyright=not output.preserve_copyright,
        set_tags=len(output.set_tags or []),
        paced=to_pacing_plan(pacing).rests,
        duty=pacing.duty,
        battery_floor=pacing.battery_floor,
        battery_resume=pacing.battery_resume,
        work_minutes=pacing.work_minutes,
        max_pause_minutes=pacing.max_pause_minutes,
        notify=notify,
        notify_sound=notify_sound,
        extensions=extension_list(options.extensions.split(",")),
        recursive=options.recursive,
        skip_tagged=filter_.skip_tagged,
        date_filter=bool(filter_.newer_than or filter_.older_than),
        skip_list=artifacts.skip_from is not None,
        resume_list=artifacts.append_to_skip_file is not None,
        summary_file=artifacts.summary_file is not None,
        csv_report=artifacts.csv_file is not None,
        json_output=display.json_output,
        progress_bar=display.progress_bar,
        lock_file=artifacts.lock_file is not None,
        otel=log.otel,
        otel_content=log.otel_content,
        console_log_level=log.console_log_level,
        file_log_level=log.file_log_level,
        watch_interval=watching.interval,
        watch_settle=watching.settle,
    )


def validate_pacing(_type: type, config: PacingConfig) -> None:
    """
    Refuse a resume level at or below the floor, rather than quietly ignoring it.

    The pair only means anything as a band: resuming where the rest began would rest again a photo
    later, so :class:`~photo_tagger.pacing.PacingPlan` falls back to a level above the floor. That
    fallback is right for the flag nobody set, and wrong as an answer to two numbers somebody typed
    on purpose, which is why this is a parse-time error rather than a silent correction.
    """
    if 0 < config.battery_resume <= config.battery_floor:
        msg = (
            f"--battery-resume {config.battery_resume} must be above --battery-floor "
            f"{config.battery_floor}, or 0 to sit a margin above it. As written, the run would "
            f"rest again as soon as it resumed."
        )
        raise ValueError(msg)


# The user's TOML config (never one in the current folder) and the environment are layered onto
# flags the user does not pass by the ConfigFileSource hook at parse time, giving per-field
# precedence (CLI flag > env var > config file > built-in). The hook re-reads both per invocation,
# so nothing config-dependent is captured at import. It also records the command and the options
# typed on it, which telemetry reports. One instance serves the whole CLI: cli/app.py builds the
# app around it, and the commands read what it recorded.
CONFIG_SOURCE = ConfigFileSource()

# Built-in default option groups, hoisted to module scope so the function-default expressions of
# the commands are simple name lookups, which keeps ruff's B008 (no function call in a default
# argument) satisfied. Do NOT fold the config file into these instances: cyclopts rebuilds a group
# from its class defaults whenever any of the group's flags is passed, which would drop the config
# values of every sibling field in that group.
DEFAULT_PROVIDER_OPTIONS = ProviderConfig()
DEFAULT_OUTPUT_OPTIONS = OutputConfig()
DEFAULT_INFERENCE_OPTIONS = InferenceConfig()
DEFAULT_LOG_OPTIONS = LogConfig()
DEFAULT_DISPLAY_OPTIONS = DisplayConfig()
DEFAULT_ARTIFACTS_OPTIONS = ArtifactConfig()
DEFAULT_FILTER_OPTIONS = FilterConfig()
DEFAULT_TELEMETRY_OPTIONS = TelemetryConfig()
DEFAULT_PACING_OPTIONS = PacingConfig()
DEFAULT_WATCH_OPTIONS = WatchConfig()
# The `set` command's own group. `tag` and `watch` get these flags through OutputConfig, which
# inherits them; only a command that takes them *without* the rest of the output group needs this.
DEFAULT_COPYRIGHT_OPTIONS = CopyrightConfig()


# --- flags of a single command -----------------------------------------------------------------
#
# Declared here, never in a command module (AGENTS.md): every flag lives in this one file. A flag
# with no setting behind it (show's --all, undo's --list) is an Annotated alias that the command's
# signature names, so cyclopts sees it exactly as if it were written there.

# doctor
DoctorProviderFlag = Annotated[
    ProviderName,
    Parameter(name=("--provider",), help="Backend provider to check"),
]

# doctor
DoctorModelFlag = Annotated[
    str,
    Parameter(name=("--model", "-m"), help="Model name expected to be served"),
]

# doctor
DoctorUrlFlag = Annotated[
    str | None,
    Parameter(name=("--url", "-u"), help="Provider API base URL"),
]

# doctor
DoctorApiKeyFlag = Annotated[
    str | None,
    Parameter(name=("--api-key", "-k"), help="Provider API key (prefer env vars)"),
]

# set_fields, show, tag
InputsFlag = Annotated[
    list[Path] | None,
    Parameter(
        converter=expand_home,
        name=("--input", "-i"),
        validator=validators.Path(exists=True),
        help="One or more paths: files and/or directories (repeat this option)",
    ),
]

# tag, watch
ImageExtensionsFlag = Annotated[
    str,
    Parameter(
        name=("--ext", "--extensions"),
        help="Comma-separated image file extensions to process (case insensitive)",
    ),
]

# tag
TagRecursiveFlag = Annotated[
    bool,
    Parameter(
        name=("--recursive", "-r"),
        help="Process files in subdirectories recursively",
    ),
]

# tag
TagWorkersFlag = Annotated[
    int,
    Parameter(
        name=("--workers", "-w"),
        validator=validators.Number(**WORKERS_BOUNDS.validator_kwargs()),
        help=(
            "Number of photos to process concurrently. Defaults to 1 (serial). The model "
            "server is the bottleneck; raising this past what your provider can serve in "
            "parallel will not help"
        ),
    ),
]

# watch
WatchInputsFlag = Annotated[
    list[Path] | None,
    Parameter(
        converter=expand_home,
        name=("--input", "-i"),
        validator=validators.Path(exists=True),
        help="One or more folders (or files) to watch (repeat this option)",
    ),
]

# watch
WatchRecursiveFlag = Annotated[
    bool,
    Parameter(name=("--recursive", "-r"), help="Watch subdirectories too"),
]

# set_fields, show, vocabulary
ScanExtensionsFlag = Annotated[
    str,
    Parameter(name=("--ext", "--extensions"), help="Extensions to scan for (case insensitive)"),
]

# set_fields, show, vocabulary
ScanRecursiveFlag = Annotated[
    bool,
    Parameter(name=("--recursive", "-r"), help="Scan subdirectories too"),
]

# show
ShowAllTagsFlag = Annotated[
    bool,
    Parameter(
        name=("--all",),
        help="Print every tag ExifTool reports, not the curated list. Binary payloads are cut",
    ),
]

# show
ShowAsJsonFlag = Annotated[
    bool,
    Parameter(name=("--json",), help="Emit one JSON object per photo instead of a table"),
]

# set_fields
SetSidecarModeFlag = Annotated[
    SidecarMode | None,
    Parameter(
        name=("--sidecar-mode",),
        help=(
            "Where the fields go: 'all' (the default) writes an XMP sidecar next to every "
            "photo, 'none' embeds them in the photo itself, 'raw' splits by file type, 'both' "
            "writes each photo and a sidecar beside it"
        ),
    ),
]

# set_fields
SetUseSidecarFlag = Annotated[
    bool | None,
    Parameter(
        name=("--write-sidecar",),
        negative="--embed-in-photo",
        help="Shorthand for --sidecar-mode: 'all' or 'none'. An explicit mode wins over both",
    ),
]

# set_fields
SetSidecarOverridesFlag = Annotated[
    list[str] | None,
    Parameter(
        name=("--sidecar-override",),
        validator=validate_sidecar_overrides,
        help=(
            "Send one file type somewhere else than --sidecar-mode says, as EXT=TARGET with "
            "TARGET one of 'sidecar', 'photo', or 'both' (repeat this option)"
        ),
    ),
]

# set_fields
SetBackupXmpFlag = Annotated[
    bool,
    Parameter(
        name=("--backup-xmp",),
        negative="--no-backup-xmp",
        help="Create an ExifTool backup (_original) before overwriting metadata",
    ),
]

# set_fields
SetUndoLogFlag = Annotated[
    bool,
    Parameter(
        name=("--undo-log",),
        negative="--no-undo-log",
        help="Record what this run writes so 'photo-tagger undo' can put it back",
    ),
]

# set_fields
SetDryRunFlag = Annotated[
    bool,
    Parameter(name=("--dry-run",), help="Print the tags each photo would get, and write none"),
]

# vocabulary
VocabularyInputsFlag = Annotated[
    list[Path] | None,
    Parameter(
        converter=expand_home,
        name=("--input", "-i"),
        validator=validators.Path(exists=True),
        help="Photos or folders to read existing keywords from (repeat this option)",
    ),
]

# vocabulary
VocabularyOutputFlag = Annotated[
    Path,
    Parameter(
        converter=expand_home,
        name=("--output", "-o"),
        validator=validators.Path(file_okay=True, dir_okay=False),
        help="Where to write the vocabulary file",
    ),
]

# vocabulary
VocabularyFromExportFlag = Annotated[
    Path | None,
    Parameter(
        converter=expand_home,
        name=("--from-export",),
        validator=validators.Path(exists=True, file_okay=True, dir_okay=False),
        help=(
            "Read a Lightroom keyword export (.txt or .csv) instead of, or as well as, the "
            "photos. Counts from an export are tree occurrences, not photos"
        ),
    ),
]

# undo
UndoRunFlag = Annotated[
    Path | None,
    Parameter(
        converter=expand_home,
        name=("--run",),
        validator=validators.Path(exists=True, file_okay=True, dir_okay=False),
        help="Undo this journal instead of the most recent run",
    ),
]

# undo
UndoShowListFlag = Annotated[
    bool,
    Parameter(name=("--list",), help="List the recorded runs and exit"),
]

# undo
UndoDryRunFlag = Annotated[
    bool,
    Parameter(name=("--dry-run",), help="Report what would be put back, without touching it"),
]

# undo
UndoForceFlag = Annotated[
    bool,
    Parameter(
        name=("--force",),
        help=(
            "Revert files that changed after the run wrote them. Without this they are left "
            "alone, because a change means someone edited the file since"
        ),
    ),
]
