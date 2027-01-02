"""The data the pipeline takes and gives back: options, outcomes, and batch totals."""

from dataclasses import dataclass, field
from typing import Protocol
lazy from collections.abc import Callable
lazy from pathlib import Path

lazy from pydantic_ai import BinaryContent

from photo_tagger.config import (
    DEFAULT_DIMENSIONS,
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_RETRIES,
    DEFAULT_SIDECAR_MODE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_USER_PROMPT,
    DEFAULT_VIDEO_FRAMES,
    DEFAULT_VIDEO_LAYOUT,
    DEFAULT_VIDEO_SHEET_SIZE,
    MediaKind,
    SidecarMode,
    SidecarOverrides,
    VideoLayout,
)
lazy from photo_tagger.fields import ExtraFields
lazy from photo_tagger.metadata import ImageContext
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike
lazy from photo_tagger.models import InferenceResult
lazy from photo_tagger.vocabulary import Vocabulary


# A dataclass reads the types of its fields as it is built. Behind an alias, a lazy import stays
# lazy, so a caller that only wants the options does not load pydantic and ExifTool's modules.
type _Vocabulary = Vocabulary
type _ExtraFields = ExtraFields
type _ImageContext = ImageContext
type _InferenceResult = InferenceResult


@dataclass(slots=True, frozen=True)
class ImageOutcome:
    """
    Per-image result the pipeline streams to consumers via ``on_image_result``.

    Carries the AI fields (or what the cache replayed) plus the success bit and a ``from_cache``
    flag. The CLI uses this to emit one NDJSON line per photo when ``--json`` is set, so downstream
    tools can act on each result as soon as it lands instead of waiting for the BatchTotals summary
    at the end.

    The trailing fields carry the rest of what ``--csv-file`` reports: the final keywords actually
    written (``written_keywords`` / ``hierarchical_keywords``), the keywords already on the file,
    and the camera/location EXIF read as context. They default to empty so a photo that fails before
    inference still yields a row with whatever was read. ``keywords`` stays the raw AI list (what
    NDJSON emits); ``written_keywords`` is the merged set that landed on the file.

    A non-empty ``foreign_terms`` marks the photo for review: the generated text mixes writing
    systems (see :mod:`photo_tagger.script_guard`), and these are the bits in the odd one out.
    """

    file: Path
    success: bool
    from_cache: bool
    retry: bool
    title: str | None
    description: str | None
    keywords: list[str]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    seconds: float
    written_keywords: list[str] = field(default_factory=list)
    hierarchical_keywords: list[str] = field(default_factory=list)
    existing_keywords: list[str] = field(default_factory=list)
    existing_title: str = ""
    existing_description: str = ""
    camera_info: dict[str, str] = field(default_factory=dict)
    location_tags: dict[str, str] = field(default_factory=dict)
    gps_position: str | None = None
    foreign_terms: list[str] = field(default_factory=list)
    error: str = ""
    # "photo" or "video", and for a video the times (in seconds) of the frames its sheet showed.
    media: str = "photo"
    frame_timestamps: list[float] = field(default_factory=list)
    # For a video, its length and how long its sheet took to build, in seconds (telemetry only).
    video_seconds: float = 0.0
    decode_seconds: float = 0.0


@dataclass(slots=True)
class ProcessingOptions:
    """Bundle of per-photo settings that the CLI hands to the pipeline."""

    preserve_existing_kw: bool = True
    # Keywords merge, so preserving them is the default. A title and a description hold one value
    # each, so preserving one drops the generated text; replacing stays the default there.
    preserve_existing_title: bool = False
    preserve_existing_description: bool = False
    write_description: bool = True
    write_title: bool = True
    write_keywords: bool = True
    backup_xmp: bool = True
    # Sidecar, embedded, or both: resolved per photo by photo_tagger.metadata.plan_writes.
    sidecar_mode: SidecarMode = DEFAULT_SIDECAR_MODE
    # Per-extension answers that win over the mode (--sidecar-override dng=photo).
    sidecar_overrides: SidecarOverrides = field(default_factory=dict)
    # Analyze a RAW and the JPEG of the same shot once, from the JPEG (see pipeline.pairs).
    pair_raw_jpeg: bool = True
    dry_run: bool = False
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    # The agent's own retry budget, for bounding how long a photo can take (see requests_per_photo).
    retries: int = DEFAULT_RETRIES
    frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY
    jpeg_dimensions: int = DEFAULT_DIMENSIONS
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    video_frames: int = DEFAULT_VIDEO_FRAMES
    video_sheet_size: int = DEFAULT_VIDEO_SHEET_SIZE
    video_layout: VideoLayout = DEFAULT_VIDEO_LAYOUT
    max_new_keywords: int | None = None
    # The most levels a written keyword hierarchy keeps; 1 writes flat keywords, None any depth.
    max_keyword_depth: int | None = None
    # Terms the generated keywords are snapped onto (see photo_tagger.vocabulary). None leaves the
    # model's own wording alone; vocabulary_strict additionally drops what the vocabulary lacks.
    vocabulary: _Vocabulary | None = None
    vocabulary_strict: bool = False
    # The language the keywords are in. The pipeline itself does not generate text, but session
    # harmonization has to know which morphology rules may be applied when matching terms, and the
    # repair prompt has to name the language to rewrite into.
    output_language: str = DEFAULT_OUTPUT_LANGUAGE
    # Spend a second model call rewriting an answer that mixed writing systems. Off by default: the
    # flag alone is free and always right, while a repair costs a call and can strip a foreign term
    # the photo genuinely showed.
    repair_language: bool = False
    # False asks a reasoning model to answer without thinking first.
    thinking: bool = True
    # Copyright, creator, and any raw tag assignment, written alongside the generated fields. None
    # (and an empty one) means the run touches only what the model produced.
    extra_fields: _ExtraFields | None = None

    @property
    def field_tags(self) -> tuple[str, ...]:
        """Name the tags the copyright templates read, for the photo's one context read."""
        fields = self.extra_fields
        return fields.source_tags if fields is not None and not fields.is_empty else ()

    def analysis_config(self, user_prompt: str) -> AnalysisConfig:
        """Return the per-photo analysis settings these options ask for, with *user_prompt*."""
        return AnalysisConfig(
            user_prompt=user_prompt,
            output_language=self.output_language,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
            frequency_penalty=self.frequency_penalty,
            jpeg_dimensions=self.jpeg_dimensions,
            jpeg_quality=self.jpeg_quality,
            video_frames=self.video_frames,
            video_sheet_size=self.video_sheet_size,
            video_layout=self.video_layout,
            retries=self.retries,
            repair_language=self.repair_language,
            thinking=self.thinking,
            vocabulary=self.vocabulary,
            vocabulary_strict=self.vocabulary_strict,
            max_new_keywords=self.max_new_keywords,
            max_keyword_depth=self.max_keyword_depth,
            field_tags=self.field_tags,
        )


@dataclass(slots=True, frozen=True)
class AnalysisConfig:
    """
    Per-photo analysis settings shared by the CLI pipeline and the desktop GUI.

    Covers everything up to (and excluding) writing metadata: reading context, building the prompt,
    checking and populating the cache, invoking the model, repairing mixed scripts, snapping to a
    controlled vocabulary, and capping generated keywords.
    """

    user_prompt: str = DEFAULT_USER_PROMPT
    # Base prompt before vocabulary listing; used only when a per-photo *hint* is present so hint
    # text is inserted before the vocabulary listing in the same canonical order as the CLI.
    raw_user_prompt: str | None = None
    output_language: str = DEFAULT_OUTPUT_LANGUAGE
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY
    jpeg_dimensions: int = DEFAULT_DIMENSIONS
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    # A video's contact sheet: at most this many frames, on a sheet with this long side, sent as
    # the sheet or as the frames apart (video_layout).
    video_frames: int = DEFAULT_VIDEO_FRAMES
    video_sheet_size: int = DEFAULT_VIDEO_SHEET_SIZE
    video_layout: VideoLayout = DEFAULT_VIDEO_LAYOUT
    retries: int = DEFAULT_RETRIES
    repair_language: bool = False
    # False asks a reasoning model to answer without thinking first.
    thinking: bool = True
    vocabulary: _Vocabulary | None = None
    vocabulary_strict: bool = False
    max_new_keywords: int | None = None
    max_keyword_depth: int | None = None
    field_tags: tuple[str, ...] = ()
    hint: str = ""
    # GUI refresh: skip reading the cache so a bad cached answer is replaced, but still write back.
    bypass_cache_read: bool = False
    # Per-photo hint: skip both cache lookup and cache write so one-off hints never pollute cache.
    bypass_cache_all: bool = False


class PixelSource(Protocol):
    """
    What the model sees for one file, and the cache key of it.

    The analysis asks a source for these two things and nothing else, so the cache, the in-flight
    de-duplication, and the language repair run the same whatever the pixels come from: a photo, the
    JPEG that stands in for its RAW, or the frames of a video.
    """

    @property
    def path(self) -> Path:
        """The file the pixels come from, the one log lines name."""
        ...

    @property
    def media(self) -> MediaKind:
        """Say what the model looks at, so a follow-up prompt names it right."""
        ...

    @property
    def reads_content_hash(self) -> bool:
        """Say whether the metadata read must also ask ExifTool for the image data hash."""
        ...

    def cache_key(self, context: ImageContext, *, et: ExifToolLike) -> str | None:
        """Return the key the cache files the answer under, or None if there is none."""
        ...

    def load(self) -> BinaryContent | tuple[BinaryContent, ...]:
        """Return the image or images the model gets, prepared once and kept for later calls."""
        ...


@dataclass(slots=True, frozen=True)
class AnalysisCallbacks:
    """Optional hooks fired during :func:`analyze_photo` for usage and telemetry accounting."""

    on_context: Callable[[_ImageContext], None] | None = None
    on_inference: Callable[[_InferenceResult], None] | None = None
    on_failed_usage: Callable[[tuple[int, int, int]], None] | None = None
    on_cache_hit: Callable[[], None] | None = None
    on_repair: Callable[[], None] | None = None


@dataclass(slots=True, frozen=True)
class PhotoAnalysis:
    """Everything learned from analyzing one photo before any session merge or file write."""

    context: _ImageContext
    inference: _InferenceResult
    keywords: list[str]
    from_cache: bool
    replayed: bool
    repaired: bool
    vocabulary_mapped: int
    vocabulary_dropped: list[str]
    foreign_terms: list[str]
    # The keywords no vocabulary term matched, kept or dropped, for the run's near-match report.
    vocabulary_unmatched: list[str] = field(default_factory=list)
    # For a video, the times of the frames its sheet showed, in seconds; empty for a photo.
    frame_timestamps: tuple[float, ...] = ()
    # For a video, its length and how long its sheet took to build, in seconds, for telemetry.
    video_seconds: float = 0.0
    decode_seconds: float = 0.0
    # The file whose pixels the answer is cached under: the photo, or the other file of its shot
    # that it was analyzed from. None without a cache.
    answered_from: Path | None = None


@dataclass(slots=True)
class BatchTotals:
    """
    Public summary of one ``run_batch`` invocation.

    The CLI surfaces this in logs and uses it to write the optional JSON summary file.
    """

    total_files: int = 0
    # How many of total_files are videos.
    videos: int = 0
    success: int = 0
    initial_failures: int = 0
    retry_successes: int = 0
    failed_files: list[str] = field(default_factory=list)
    # How many of the failed_files a stopped batch left undone without a failure. initial_failures
    # counts them too.
    not_reached: int = 0
    # The failed_files that fail again however often they are tried (a file that is no image, a
    # rejected key): a watch does not offer these again.
    permanently_failed_files: list[str] = field(default_factory=list)
    successful_files: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    inference_seconds: float = 0.0
    inference_calls: int = 0
    cache_hits: int = 0
    workers: int = 1
    dry_run: bool = False
    # Final failures bucketed by coarse kind (timeout, connection, model-validation, ...), so
    # the summary file and telemetry can say WHY photos failed, not just how many.
    failure_kinds: dict[str, int] = field(default_factory=dict)
    # The exception behind each of those failures, with an HTTP status when it has one:
    # {"ModelHTTPError(404)": 3} says a model name is wrong, where "model-api" only says "the API".
    failure_types: dict[str, int] = field(default_factory=dict)
    # What --vocabulary did: how many keywords it rewrote to the catalog's spelling, and which
    # terms strict mode rejected most (with how often), so the summary file names the gaps to fill.
    vocabulary_mapped: int = 0
    vocabulary_dropped: dict[str, int] = field(default_factory=dict)
    # Unmatched keywords that are close to a term ("Ospray" to "Osprey"): the synonyms to add.
    vocabulary_near: dict[str, str] = field(default_factory=dict)
    # Photos whose generated text mixes writing systems (see photo_tagger.script_guard). They were
    # written like any other; the list is what to go back and read. Any that --repair-language
    # rewrote are already gone from it; language_repairs counts the repair calls that answered,
    # fixed or not.
    flagged_files: list[str] = field(default_factory=list)
    language_repairs: int = 0
    # Wall-clock seconds the run spent resting on purpose (see photo_tagger.pacing), and how many
    # rests that took. Both stay zero unless the run was paced.
    rested_seconds: float = 0.0
    rests_taken: int = 0
    # Ctrl-C, or a reader of --json that went away, stopped the batch before every photo had its
    # turn. output_closed says it was the reader.
    interrupted: bool = False
    output_closed: bool = False
    # Clips of iPhone Live Photos that the folder scan left out (see --video-live-photos).
    live_photos_skipped: int = 0
    # Videos the folder scan found while the video extra was missing, so the run left them out.
    videos_without_extra: int = 0
