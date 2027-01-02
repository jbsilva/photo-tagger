"""
Cyclopts-free settings schema shared by the CLI and the desktop GUI.

Holds the option dataclasses, TOML table metadata, ``CLI > env > config > built-in`` resolution
helpers, ``load_defaults``, and the mappers that turn settings into pipeline, pacing, copyright, and
vocabulary objects. Neither Qt nor cyclopts is imported here, so the GUI never depends on the CLI
layer.
"""

import os
import typing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
lazy from collections.abc import Callable, Mapping

from loguru import logger

from photo_tagger import i18n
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
    DEFAULT_ORGANIZE_TIMEOUT_SECONDS,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_RETRIES,
    DEFAULT_SETTLE_SECONDS,
    DEFAULT_SIDECAR_MODE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_VIDEO_EXTENSIONS,
    DEFAULT_VIDEO_FRAMES,
    DEFAULT_VIDEO_LAYOUT,
    DEFAULT_VIDEO_SHEET_SIZE,
    DEFAULT_VIDEOS,
    DEFAULT_WORK_MINUTES,
    DUTY_PERCENT_BOUNDS,
    FREQUENCY_PENALTY_BOUNDS,
    INTERVAL_BOUNDS,
    JPEG_DIMENSIONS_BOUNDS,
    JPEG_QUALITY_BOUNDS,
    MAX_KEYWORD_DEPTH_BOUNDS,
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
    VIDEO_FRAMES_BOUNDS,
    VIDEO_SHEET_SIZE_BOUNDS,
    WORK_MINUTES_BOUNDS,
    WORKERS_BOUNDS,
    FileTypeTarget,
    LogLevel,
    ProviderName,
    SidecarMode,
    VideoLayout,
    env_config_overrides,
)
from photo_tagger.config_file import (
    apply_overrides,
    config_file_problem,
    describe_misfit,
    exiftool_path_in,
    fits,
    fitting_value,
    load_config,
    telemetry_allowed,
)
from photo_tagger.fields import ExtraFields, build_extra_fields
from photo_tagger.metadata.write_plan import parse_sidecar_overrides
from photo_tagger.pacing import SECONDS_PER_MINUTE, PacingPlan
from photo_tagger.vocabulary import Vocabulary, folds_plurals
from photo_tagger.vocabulary.trim import TrimRules
lazy from photo_tagger.pipeline import ProcessingOptions


# Built-in defaults for the top-level (non-grouped) settings, shared by CLI and load_defaults.
DEFAULT_EXTENSIONS = "cr3,jpg"
DEFAULT_WORKERS = 1
DEFAULT_RECURSIVE = False


@dataclass(frozen=True)
class ProviderSettings:
    """Backend provider, model id, and credential overrides."""

    model_name: str = DEFAULT_MODEL_NAME
    provider_name: ProviderName = "lmstudio"
    api_base_url: str | None = None
    api_key: str | None = None
    retries: Annotated[int, RETRIES_BOUNDS] = DEFAULT_RETRIES


@dataclass(frozen=True)
class InferenceSettings:
    """Sampling, prompt (language, hint), and image-encoding knobs sent to the model."""

    output_language: str = DEFAULT_OUTPUT_LANGUAGE
    repair_language: bool = False
    # True leaves the choice to the model and its server; False asks for no thinking.
    thinking: bool = True
    hint: str | None = None
    temperature: Annotated[float, TEMPERATURE_BOUNDS] = DEFAULT_TEMPERATURE
    max_tokens: Annotated[int, MAX_TOKENS_BOUNDS] = DEFAULT_MAX_TOKENS
    timeout_seconds: Annotated[float, TIMEOUT_SECONDS_BOUNDS] = DEFAULT_TIMEOUT_SECONDS
    frequency_penalty: Annotated[float, FREQUENCY_PENALTY_BOUNDS] = DEFAULT_FREQUENCY_PENALTY
    jpeg_dimensions: Annotated[int, JPEG_DIMENSIONS_BOUNDS] = DEFAULT_DIMENSIONS
    jpeg_quality: Annotated[int, JPEG_QUALITY_BOUNDS] = DEFAULT_JPEG_QUALITY


@dataclass(frozen=True)
class CopyrightSettings:
    """Authorship and rights fields, plus the raw escape hatch for any other tag."""

    artist: str | None = None
    copyright_notice: str | None = None
    rights: str | None = None
    marked: bool | None = None
    preserve_copyright: bool = True
    preserve_copyright_from_photo: bool = True
    set_tags: list[str] | None = None


@dataclass(frozen=True)
class OutputSettings(CopyrightSettings):
    """
    How metadata is merged with existing tags and where it is written.

    Inherits :class:`CopyrightSettings` so ``tag`` and ``watch`` accept the authorship flags without
    a tenth option-group parameter, which would put both commands over the parameter count a single
    function can be read at. It is the right group either way: a copyright notice is part of what a
    run writes.
    """

    preserve_keywords: bool = True
    preserve_title: bool = False
    preserve_description: bool = False
    write_description: bool = True
    write_title: bool = True
    write_keywords: bool = True
    write_copyright: bool = True
    backup_xmp: bool = True
    sidecar_mode: SidecarMode | None = None
    use_sidecar: bool | None = None
    sidecar_overrides: list[str] | None = None
    pair_raw_jpeg: bool = True
    dry_run: bool = False
    max_keywords: Annotated[int | None, MAX_KEYWORDS_BOUNDS] = None
    max_keyword_depth: Annotated[int | None, MAX_KEYWORD_DEPTH_BOUNDS] = None
    vocabulary: Path | None = None
    vocabulary_strict: bool = False
    session_gap_minutes: Annotated[float, SESSION_GAP_BOUNDS] = 0.0


@dataclass(frozen=True)
class LogSettings:
    """Where a run's diagnostics go: loguru sinks and optional OpenTelemetry tracing."""

    file_log_level: LogLevel = "DEBUG"
    console_log_level: LogLevel = "INFO"
    # None means the default under the state folder (see config.default_log_folder).
    log_folder: Path | None = None
    otel: bool = False
    otel_endpoint: str | None = None
    otel_content: bool = False


@dataclass(frozen=True)
class FilterSettings:
    """Filters applied to the resolved file list before the pipeline runs."""

    skip_tagged: bool = False
    newer_than: str | None = None
    older_than: str | None = None

    @property
    def matches_no_date(self) -> bool:
        """Whether the two dates are the wrong way round, so that no photo is between them."""
        newer, older = parse_filter_date(self.newer_than), parse_filter_date(self.older_than)
        return newer is not None and older is not None and newer >= older


@dataclass(frozen=True)
class DisplaySettings:
    """How a run makes itself visible: progress bar, per-image NDJSON, desktop alert."""

    progress_bar: bool = True
    json_output: bool = False
    notify: bool | None = None
    notify_sound: bool = False


@dataclass(frozen=True)
class ArtifactSettings:
    """Optional sidecar files the run reads (prompt, skip list) or writes (summary, cache)."""

    skip_from: Path | None = None
    append_to_skip_file: Path | None = None
    prompt_file: Path | None = None
    summary_file: Path | None = None
    csv_file: Path | None = None
    cache_file: Path | None = None
    undo_log: bool = True
    lock_file: Path | None = None


@dataclass(frozen=True)
class WatchSettingsConfig:
    """Polling intervals and worker concurrency for folder watching."""

    interval: Annotated[float, INTERVAL_BOUNDS] = DEFAULT_INTERVAL_SECONDS
    settle: Annotated[float, SETTLE_BOUNDS] = DEFAULT_SETTLE_SECONDS
    workers: Annotated[int, WORKERS_BOUNDS] = DEFAULT_WORKERS


@dataclass(frozen=True)
class VocabularyBuildSettings:
    """Filters applied when turning a keyword census into a vocabulary file."""

    # None: 2 for a build from photos, 1 for one from a catalog export alone.
    min_uses: Annotated[int | None, MIN_USES_BOUNDS] = None
    max_terms: Annotated[int | None, MAX_TERMS_BOUNDS] = 4800
    allow_digits: bool = False
    output_language: str = DEFAULT_OUTPUT_LANGUAGE
    flat: bool = False
    report_file: Path | None = None
    organize: bool = False
    organize_workers: Annotated[int, WORKERS_BOUNDS] = 1
    organize_timeout: Annotated[float, TIMEOUT_SECONDS_BOUNDS] = DEFAULT_ORGANIZE_TIMEOUT_SECONDS


@dataclass(frozen=True)
class TelemetrySettings:
    """Anonymous, opt-out usage telemetry toggle."""

    enabled: bool = True


@dataclass(frozen=True)
class VideoScanSettings:
    """
    Whether a folder scan takes videos, and which.

    The part of the video group that ``show``, ``set``, and ``vocabulary`` take: they only call
    ExifTool on what a scan finds, so they need no decoder and no sheet settings.
    """

    videos: bool = DEFAULT_VIDEOS
    video_ext: str = DEFAULT_VIDEO_EXTENSIONS
    # The MOV of an iPhone Live Photo is skipped by a folder scan unless this is on.
    video_live_photos: bool = False


@dataclass(frozen=True)
class VideoSettings(VideoScanSettings):
    """Videos in a run: what a scan takes, and the contact sheet each one becomes."""

    video_frames: Annotated[int, VIDEO_FRAMES_BOUNDS] = DEFAULT_VIDEO_FRAMES
    video_sheet_size: Annotated[int, VIDEO_SHEET_SIZE_BOUNDS] = DEFAULT_VIDEO_SHEET_SIZE
    video_layout: VideoLayout = DEFAULT_VIDEO_LAYOUT


def scan_extensions(extensions: str, video: VideoScanSettings) -> str:
    """
    Return the extensions a folder scan takes: the photo ones, and the video ones with --videos.

    A file named on the command line is taken whatever its extension, so a video named there is a
    video with or without the flag.
    """
    if not video.videos or not video.video_ext.strip():
        return extensions
    return f"{extensions},{video.video_ext}"


@dataclass(frozen=True)
class PacingSettings:
    """How hard a run is allowed to push the machine (see :mod:`photo_tagger.pacing`)."""

    duty: Annotated[int, DUTY_PERCENT_BOUNDS] = DEFAULT_DUTY_PERCENT
    battery_floor: Annotated[int, BATTERY_FLOOR_BOUNDS] = DEFAULT_BATTERY_FLOOR
    battery_resume: Annotated[int, BATTERY_RESUME_BOUNDS] = DEFAULT_BATTERY_RESUME
    work_minutes: Annotated[float, WORK_MINUTES_BOUNDS] = DEFAULT_WORK_MINUTES
    max_pause_minutes: Annotated[float, MAX_PAUSE_MINUTES_BOUNDS] = DEFAULT_MAX_PAUSE_MINUTES

    @property
    def rests_again_at_once(self) -> bool:
        """Whether a run would resume at a level where it rests (0 means a bit above the floor)."""
        return 0 < self.battery_resume <= self.battery_floor


# The config-file tables and the settings dataclass each one feeds, in the order that
# `photo-tagger config` prints them. The CLI has the same tables with its flags on them.
CONFIG_TABLES: frozendict[str, type] = frozendict(
    {
        "provider": ProviderSettings,
        "output": OutputSettings,
        # After [output], which inherits these same fields: later tables win, and [copyright] is the
        # table the docs name and the GUI saves, so a change made there must not lose to a stale
        # [output] key.
        "copyright": CopyrightSettings,
        "inference": InferenceSettings,
        "log": LogSettings,
        "display": DisplaySettings,
        "artifacts": ArtifactSettings,
        "filter": FilterSettings,
        "telemetry": TelemetrySettings,
        "pacing": PacingSettings,
        "video": VideoSettings,
    },
)

# Top-level config keys that are plain flags on `tag` (their config key equals the CLI name).
# `exiftool_path` is deliberately absent: it has no flag and is bridged into the environment.
TOP_LEVEL_TYPES: frozendict[str, object] = frozendict(
    {"extensions": str, "workers": Annotated[int, WORKERS_BOUNDS], "recursive": bool},
)
TOP_LEVEL_KEYS = tuple(TOP_LEVEL_TYPES)


def known_config_keys() -> dict[str, frozenset[str]]:
    """Map each config table to the keys photo-tagger reads, with "" for the top level."""
    known = {table: frozenset(typing.get_type_hints(cls)) for table, cls in CONFIG_TABLES.items()}
    # A top-level `telemetry = false` is read too (see telemetry_allowed), and said no less.
    known[""] = frozenset((*TOP_LEVEL_KEYS, "exiftool_path", i18n.CONFIG_KEY, "telemetry"))
    known["gui"] = frozenset({"save_after_generating"})
    return known


# Keys an earlier release read, mapped to the key that took their place, as ``table.key``.
RENAMED_CONFIG_KEYS: frozendict[str, str] = frozendict({"language": "interface_language"})


def ignored_config_keys(config: Mapping[str, object]) -> list[tuple[str, str | None]]:
    """
    Name each key in *config* that photo-tagger does not read, as ``table.key``, best first.

    Each comes with the key that replaced it, or None. A typo or an old key does nothing at all,
    and nothing said so: the run went on with the built-in value.
    """
    known = known_config_keys()
    ignored: list[tuple[str, str | None]] = []
    for key, value in config.items():
        if isinstance(value, dict) and key in known:
            names = [f"{key}.{inner}" for inner in value if inner not in known[key]]
        elif isinstance(value, dict) or key not in known[""]:
            names = [key]
        else:
            names = []
        ignored.extend((name, RENAMED_CONFIG_KEYS.get(name)) for name in names)
    return ignored


def describe_ignored_key(name: str, replacement: str | None) -> str:
    """Say in one line that *name* is ignored, and what to write instead when there is a key."""
    if replacement is None:
        return f"{name} is not a setting photo-tagger reads"
    return f"{name} is now {replacement}: rename it"


def table_entries(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return a TOML table as a dict, ignoring malformed non-table entries."""
    entries = config.get(name)
    return entries if isinstance(entries, dict) else {}


def file_provider(config: dict[str, Any]) -> str:
    """Return the provider a config file is about: the one it names, else the built-in one."""
    name = table_entries(config, "provider").get("provider_name")
    return name if name and isinstance(name, str) else ProviderSettings.provider_name


def merge_env_overrides(
    file_config: dict[str, Any],
    *,
    cli_provider: str | None = None,
) -> dict[str, Any]:
    """
    Layer active environment variables on top of *file_config*.

    Gives uniform ``CLI > env > config > built-in`` precedence for both CLI parsing and the GUI.
    """
    effective_provider = cli_provider or file_provider(file_config)
    if effective_provider != file_provider(file_config):
        # The file's URL and key belong to its own provider. Kept under another one, an OpenAI key
        # went to the LAN address saved for LM Studio, or a saved OpenAI key went to Ollama.
        provider_table = {
            key: value
            for key, value in table_entries(file_config, "provider").items()
            if key not in {"api_base_url", "api_key"}
        }
        file_config = {**file_config, "provider": provider_table}
    env_tables = env_config_overrides(provider_name=effective_provider)
    if not env_tables:
        return file_config
    merged = dict(file_config)
    for table, values in env_tables.items():
        file_values = table_entries(file_config, table)
        for key, value in values.items():
            if key in file_values and file_values[key] != value:
                # In 0.10 the file won. Names only: the value can be an API key.
                logger.info("environment_overrides_config_file", setting=f"{table}.{key}")
        merged[table] = {**file_values, **values}
    return merged


def resolve_sidecar_mode(output: OutputSettings) -> SidecarMode:
    """
    Fold the two ways of asking for a write target into the one the pipeline uses.

    ``sidecar_mode`` is the primary option; ``use_sidecar`` stays as the two-state shorthand. Both
    default to None so an explicit mode wins over the boolean.
    """
    if output.sidecar_mode is not None:
        return output.sidecar_mode
    if output.use_sidecar is None:
        return DEFAULT_SIDECAR_MODE
    return "all" if output.use_sidecar else "none"


def resolve_sidecar_overrides(output: OutputSettings) -> dict[str, FileTypeTarget]:
    """
    Parse ``--sidecar-override`` into the per-extension answers the writer uses.

    The CLI has already refused a malformed entry at parse time. The GUI reads the config file
    without that step, so it catches the :class:`ValueError` this raises in that case.
    """
    return parse_sidecar_overrides(output.sidecar_overrides)


def parse_filter_date(value: str | None) -> datetime | None:
    """
    Parse the ISO 8601 text of --newer-than or --older-than into an aware datetime, or None.

    A naive date like ``2024-01-01`` is local time, as in ``git log --since``: it gets the system's
    zone, so it compares with the UTC times of the files. An aware date is used as it is. Converted,
    the last day of the calendar overflowed in an east zone.
    """
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        # 0001-01-01 overflows here in an east zone, so the conversion is part of the check.
        return parsed if parsed.tzinfo is not None else parsed.astimezone()
    except ValueError, OverflowError, OSError:
        msg = f"{value!r} is not an ISO 8601 date, such as 2024-01-01 or 2024-01-01T14:30"
        raise ValueError(msg) from None


def resolve_notify(display: DisplaySettings) -> tuple[bool, bool]:
    """
    Fold the two notification settings into (raise an alert, make it audible).

    ``--notify-sound`` on its own is read as asking for both: the sound is how the notification
    announces itself, so nobody means it to play without one. A ``--no-notify`` (or
    ``notify = false``) wins, and silences the sound with it.
    """
    enabled = display.notify_sound if display.notify is None else display.notify
    return (enabled, enabled and display.notify_sound)


def to_extra_fields(config: CopyrightSettings) -> ExtraFields:
    """
    Translate the copyright settings group into the writer's own value object.

    Mirrors :func:`to_trim_rules`: this module owns the settings, :mod:`photo_tagger.fields` owns
    the behavior. Raises :class:`~photo_tagger.errors.FieldError` on a malformed ``--set`` or a
    placeholder it cannot fill, so the run stops before it stamps the first photo.
    """
    return build_extra_fields(
        artist=config.artist,
        notice=config.copyright_notice,
        rights=config.rights,
        marked=config.marked,
        assignments=config.set_tags,
        preserve=config.preserve_copyright,
        preserve_from_photo=config.preserve_copyright_from_photo,
    )


def to_processing_options(
    output: OutputSettings,
    inference: InferenceSettings,
    *,
    vocabulary: Vocabulary | None = None,
    retries: int = DEFAULT_RETRIES,
    video: VideoSettings | None = None,
) -> ProcessingOptions:
    """
    Combine output and inference settings into the pipeline's :class:`ProcessingOptions`.

    *vocabulary* is passed in already loaded rather than read from ``output.vocabulary`` here:
    parsing the file is IO that can fail, and this module is pure schema.
    """
    video = video or VideoSettings()
    return ProcessingOptions(
        preserve_existing_kw=output.preserve_keywords,
        preserve_existing_title=output.preserve_title,
        preserve_existing_description=output.preserve_description,
        write_description=output.write_description,
        write_title=output.write_title,
        write_keywords=output.write_keywords,
        backup_xmp=output.backup_xmp,
        sidecar_mode=resolve_sidecar_mode(output),
        sidecar_overrides=resolve_sidecar_overrides(output),
        pair_raw_jpeg=output.pair_raw_jpeg,
        dry_run=output.dry_run,
        temperature=inference.temperature,
        max_tokens=inference.max_tokens,
        timeout_seconds=inference.timeout_seconds,
        retries=retries,
        frequency_penalty=inference.frequency_penalty,
        jpeg_dimensions=inference.jpeg_dimensions,
        jpeg_quality=inference.jpeg_quality,
        video_frames=video.video_frames,
        video_sheet_size=video.video_sheet_size,
        video_layout=video.video_layout,
        max_new_keywords=output.max_keywords,
        max_keyword_depth=output.max_keyword_depth,
        vocabulary=vocabulary,
        vocabulary_strict=output.vocabulary_strict,
        output_language=inference.output_language,
        repair_language=inference.repair_language,
        thinking=inference.thinking,
        # OutputSettings is a CopyrightSettings (see its docstring), so the authorship fields
        # arrive with the rest of the output group. --no-write-copyright switches the whole block
        # off without anyone having to empty the fields that hold it.
        extra_fields=to_extra_fields(output) if output.write_copyright else ExtraFields(),
    )


def to_pacing_plan(config: PacingSettings) -> PacingPlan:
    """
    Translate the pacing settings group into the plan the pacer reads.

    The settings are in minutes because that is how a person thinks about resting a laptop; the plan
    is in seconds because that is how the code measures one.
    """
    return PacingPlan(
        duty_percent=config.duty,
        battery_floor=config.battery_floor,
        battery_resume=config.battery_resume,
        work_seconds=config.work_minutes * SECONDS_PER_MINUTE,
        max_pause_seconds=config.max_pause_minutes * SECONDS_PER_MINUTE,
    )


def to_trim_rules(config: VocabularyBuildSettings) -> TrimRules:
    """
    Translate vocabulary-build settings into the builder's own rules.

    Mirrors :func:`to_processing_options`: this module owns the settings, the builder owns the
    behavior, and neither imports the other's vocabulary. ``--max-terms 0`` reads as "no cap",
    because a cyclopts flag cannot take ``None`` on the command line.
    """
    return TrimRules(
        min_uses=config.min_uses,
        max_terms=config.max_terms or None,
        allow_digits=config.allow_digits,
        # Folding plurals is English morphology, and _collapse_variants drops the loser of every
        # collision. Left on for a German catalog it keys "Alles" as "alle" and deletes one of two
        # real keywords. load_vocabulary and the session builder already gate on the language;
        # this is the third caller.
        fold_plurals=folds_plurals(config.output_language),
    )


@dataclass(slots=True, frozen=True)
class Defaults:
    """The fully-resolved default option groups, after folding in the TOML config and env vars."""

    provider: ProviderSettings
    output: OutputSettings
    inference: InferenceSettings
    log: LogSettings
    display: DisplaySettings
    artifacts: ArtifactSettings
    filter: FilterSettings
    telemetry: TelemetrySettings
    pacing: PacingSettings
    video: VideoSettings
    extensions: str
    workers: int
    recursive: bool
    exiftool_path: str | None


def _top_level_value[V](config: dict[str, Any], key: str, default: V) -> V:
    """Read a top-level setting of *config*, or *default* when it is absent or does not fit."""
    return fitting_value(key, TOP_LEVEL_TYPES[key], config.get(key, default), default)


def load_defaults(config: dict[str, Any] | None = None) -> Defaults:
    """
    Build the default settings groups, layering the TOML config over built-ins.

    The CLI resolves its config and environment overrides through ``ConfigFileSource`` at parse time
    instead; this is for callers that never parse a command line, such as the GUI. It reads no
    environment variable on purpose: ambient credentials (``OPENAI_API_KEY``, a proxy
    ``OPENAI_BASE_URL`` with a password in it) must never pre-fill GUI widgets or get written back
    to ``config.toml`` by Save Settings as Defaults, and the same goes for ``PHOTO_TAGGER_MODEL``
    and the rest.
    """
    merged = load_config() if config is None else config
    return Defaults(
        provider=apply_overrides(ProviderSettings(), table_entries(merged, "provider")),
        # The authorship fields are part of OutputSettings but keep their own [copyright] table, so
        # both feed the same instance here. [copyright] wins, as the later one (see CONFIG_TABLES).
        output=apply_overrides(
            OutputSettings(),
            {**table_entries(merged, "output"), **table_entries(merged, "copyright")},
        ),
        inference=apply_overrides(InferenceSettings(), table_entries(merged, "inference")),
        log=apply_overrides(LogSettings(), table_entries(merged, "log")),
        display=apply_overrides(DisplaySettings(), table_entries(merged, "display")),
        artifacts=apply_overrides(ArtifactSettings(), table_entries(merged, "artifacts")),
        filter=apply_overrides(FilterSettings(), table_entries(merged, "filter")),
        # A file that is not TOML reads as empty, which would mean "on": it might hold the opt-out.
        telemetry=TelemetrySettings(
            enabled=telemetry_allowed(merged) and config_file_problem() is None,
        ),
        pacing=apply_overrides(PacingSettings(), table_entries(merged, "pacing")),
        video=apply_overrides(VideoSettings(), table_entries(merged, "video")),
        extensions=_top_level_value(merged, "extensions", DEFAULT_EXTENSIONS),
        workers=_top_level_value(merged, "workers", DEFAULT_WORKERS),
        recursive=_top_level_value(merged, "recursive", DEFAULT_RECURSIVE),
        exiftool_path=exiftool_path_in(merged),
    )


# What the flag of a field refuses beyond the type of the value.
_CHECKS: frozendict[str, Callable[[Any], object]] = frozendict(
    {
        "newer_than": parse_filter_date,
        "older_than": parse_filter_date,
        "sidecar_overrides": parse_sidecar_overrides,
    },
)
# Two settings that fit one by one, and only make sense together. The second is the one named.
_BATTERY_BAND = ("battery_floor", "battery_resume")
_DATE_WINDOW = ("newer_than", "older_than")
# The files that a run reads and cannot start without. A missing skip list is an empty one.
_NEEDED_FILES = ("vocabulary", "prompt_file")
_FILES = (
    *_NEEDED_FILES,
    "skip_from",
    "append_to_skip_file",
    "summary_file",
    "csv_file",
    "cache_file",
    "lock_file",
)
_FOLDER = "log_folder"


def unusable_settings(config: dict[str, Any]) -> dict[str, str]:
    """
    Describe each setting of *config* that no run of the CLI starts with, by the name of its field.

    The GUI goes on with the default for a value that does not fit. It keeps a path or a date that
    is wrong only on this disk or next to another setting.
    Telemetry is not here: anything there that is not a clear yes counts as off (see
    telemetry_allowed).
    """
    candidates: dict[str, tuple[str, object, object]] = {
        key: (key, annotation, config[key])
        for key, annotation in TOP_LEVEL_TYPES.items()
        if key in config
    }
    for table, cls in CONFIG_TABLES.items():
        hints = typing.get_type_hints(cls, include_extras=True)
        # By field, so a [copyright] key takes the place of the [output] one it overrules.
        candidates |= {
            key: (f"{table}.{key}", hints[key], value)
            for key, value in table_entries(config, table).items()
            if key in hints and table != "telemetry"
        }
    unusable = {
        key
        for key, (_, annotation, value) in candidates.items()
        if not fits(annotation, value, _CHECKS.get(key))
    }
    fitting = {key: value for key, (_, _, value) in candidates.items() if key not in unusable}
    band = {key: fitting[key] for key in _BATTERY_BAND if key in fitting}
    if unusable.isdisjoint(_BATTERY_BAND) and (
        apply_overrides(PacingSettings(), band).rests_again_at_once
    ):
        unusable.add(_BATTERY_BAND[1])
    window = {key: fitting[key] for key in _DATE_WINDOW if key in fitting}
    if apply_overrides(FilterSettings(), window).matches_no_date:
        unusable.add(_DATE_WINDOW[1])
    problems = {
        key: describe_misfit(name, value)
        for key, (name, _, value) in candidates.items()
        if key in unusable
    }
    for key in sorted(fitting.keys() & {*_FILES, _FOLDER}):
        path = Path(str(fitting[key]))
        # A named pipe is fine, as for the flag.
        of_wrong_kind = path.is_file() if key == _FOLDER else path.is_dir()
        if of_wrong_kind or (key in _NEEDED_FILES and not path.exists()):
            kind = "folder" if key == _FOLDER else "file"
            problems[key] = f"{candidates[key][0]} = {path} is not a {kind}"
    return problems


type SettingSource = Literal["file", "environment", "default"]


@dataclass(slots=True, frozen=True)
class EffectiveSetting:
    """One setting as a run sees it: its value, and the layer it came from."""

    table: str
    key: str
    value: object
    source: SettingSource
    # Why no run starts with what the file or the environment holds (see unusable_settings).
    problem: str | None = None


_COPYRIGHT_FIELDS = tuple(typing.get_type_hints(CopyrightSettings))


def _shown_fields(table: str) -> tuple[str, ...]:
    """
    Name the fields shown under *table*, in the order the dataclass declares them.

    [copyright] shows the fields that OutputSettings inherits, so [output] leaves them out.
    """
    names = tuple(typing.get_type_hints(CONFIG_TABLES[table]))
    if table == "output":
        return tuple(name for name in names if name not in _COPYRIGHT_FIELDS)
    return names


def _file_tables(table: str) -> tuple[str, ...]:
    """Name the file tables a field of *table* can be read from: [output] still feeds copyright."""
    return ("copyright", "output") if table == "copyright" else (table,)


def _source(
    file_config: dict[str, Any],
    env_tables: dict[str, dict[str, object]],
    table: str,
    key: str,
) -> SettingSource:
    """Name the layer that set *table*.*key*: the environment, the file, or neither."""
    if key in env_tables.get(table, {}):
        return "environment"
    if any(key in table_entries(file_config, name) for name in _file_tables(table)):
        return "file"
    # telemetry_allowed also reads a top-level `telemetry = false`.
    if table == "telemetry" and not isinstance(file_config.get("telemetry", {}), dict):
        return "file"
    return "default"


def effective_settings(file_config: dict[str, Any]) -> list[EffectiveSetting]:
    """
    List every setting with the value a command without flags uses, and where that value came from.

    The environment wins over the file, as for the CLI. A value the file holds but no command can
    use (out of range, the wrong type) still says "file", and names the problem.
    """
    merged = merge_env_overrides(file_config)
    problems = unusable_settings(merged)
    defaults = load_defaults(merged)
    # The provider that merge_env_overrides asked for, even an unusable one: the default takes its
    # place in *defaults*, but not its variables, which would show here with no value.
    env_tables = env_config_overrides(provider_name=file_provider(file_config))
    groups = {table: getattr(defaults, table) for table in CONFIG_TABLES if table != "copyright"}
    groups["copyright"] = defaults.output
    rows: list[EffectiveSetting] = []
    for table in CONFIG_TABLES:
        for key in _shown_fields(table):
            source = _source(file_config, env_tables, table, key)
            value = getattr(groups[table], key)
            rows.append(EffectiveSetting(table, key, value, source, problems.get(key)))
    for key in TOP_LEVEL_KEYS:
        source = "file" if key in file_config else "default"
        rows.append(EffectiveSetting("", key, getattr(defaults, key), source, problems.get(key)))
    rows.append(_exiftool_setting(file_config, defaults.exiftool_path))
    return rows


def _exiftool_setting(file_config: dict[str, Any], from_file: str | None) -> EffectiveSetting:
    """
    Show the ExifTool a run uses: an exported PHOTO_TAGGER_EXIFTOOL wins over the file.

    The start of a command copies the file's path into that variable when it is unset, so the
    variable counts as the source only when it holds another path.
    """
    if (env := os.getenv("PHOTO_TAGGER_EXIFTOOL")) and env != from_file:
        return EffectiveSetting("", "exiftool_path", env, "environment")
    source: SettingSource = "file" if "exiftool_path" in file_config else "default"
    return EffectiveSetting("", "exiftool_path", from_file, source)
