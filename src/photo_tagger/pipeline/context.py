"""The state one batch shares across its passes, and what it records per photo."""

import threading
from dataclasses import dataclass, field
from typing import Any
lazy from collections.abc import Callable, Iterable
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import media_kind
from photo_tagger.failures import failure_type
from photo_tagger.pipeline.types import BatchTotals, ImageOutcome, ProcessingOptions
from photo_tagger.vocabulary import record_dropped_terms
lazy from photo_tagger.metadata import ImageContext
lazy from photo_tagger.metadata.undo import UndoJournal
lazy from photo_tagger.models import InferenceResult, KeywordSet
lazy from photo_tagger.pacing import Pacer
lazy from photo_tagger.pipeline.analyzer import Analyzer
lazy from photo_tagger.vocabulary.sessions import SessionPlan


# The callbacks a batch reports through. Type aliases evaluate lazily, so the names they use may
# be imported for type checking alone.
type OnSuccess = Callable[[Path], None]
type ProgressCallback = Callable[[Path, bool], None]
type OnComplete = Callable[[BatchTotals], None]
type OnImageResult = Callable[[ImageOutcome], None]


@dataclass(slots=True)
class UsageAccumulator:
    """Thread-safe running totals of one batch: usage, failures, vocabulary, and review flags."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    inference_seconds: float = 0.0
    inference_calls: int = 0
    cache_hits: int = 0
    failure_kinds: dict[str, int] = field(default_factory=dict)
    failure_types: dict[str, int] = field(default_factory=dict)
    vocabulary_mapped: int = 0
    vocabulary_dropped: dict[str, int] = field(default_factory=dict)
    vocabulary_unmatched: dict[str, int] = field(default_factory=dict)
    flagged_for_review: set[Path] = field(default_factory=set)
    language_repairs: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, result: InferenceResult) -> None:
        """Fold *result*'s usage into the running totals under the lock."""
        with self._lock:
            self.input_tokens += result.input_tokens
            self.output_tokens += result.output_tokens
            self.total_tokens += result.total_tokens
            self.inference_seconds += result.seconds
            self.inference_calls += 1

    def add_cache_hit(self) -> None:
        """Count one photo that skipped the model call thanks to a cache hit."""
        with self._lock:
            self.cache_hits += 1

    def add_failed_usage(self, usage: tuple[int, int, int]) -> None:
        """
        Fold tokens burned by a call that ultimately failed into the running totals.

        pydantic-ai retries invalid structured output internally before giving up; each attempt is a
        real, billed request even though the run as a whole raises. inference_calls and
        inference_seconds are deliberately left untouched: they count completed, usable calls, and
        folding a failure into them would blur that meaning.
        """
        input_tokens, output_tokens, total_tokens = usage
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.total_tokens += total_tokens

    def add_failure(self, kind: str, exc: BaseException | None = None) -> None:
        """Count one photo that failed for good, by coarse *kind* and by the exception behind it."""
        with self._lock:
            self.failure_kinds[kind] = self.failure_kinds.get(kind, 0) + 1
            if exc is not None:
                name = failure_type(exc)
                self.failure_types[name] = self.failure_types.get(name, 0) + 1

    def add_review(self, path: Path) -> None:
        """
        Mark one photo as worth a second look before its metadata is trusted.

        A set, not a counter: a photo that fails its write and comes back through the retry pass is
        analyzed twice, and the same flag raised twice is still one photo to review.
        """
        with self._lock:
            self.flagged_for_review.add(path)

    def add_repair(self) -> None:
        """Count one extra model call spent rewriting an answer into the output language."""
        with self._lock:
            self.language_repairs += 1

    def add_vocabulary(
        self,
        *,
        mapped: int,
        dropped: Iterable[str],
        unmatched: Iterable[str] = (),
    ) -> None:
        """
        Fold one photo's vocabulary rewrites and rejections into the running totals.

        The dropped-term tally is what a user acts on after a strict run (these are the concepts the
        catalog has no name for yet), so it is kept per term rather than as a bare count, and capped
        (see :func:`~photo_tagger.vocabulary.record_dropped_terms`). The unmatched keywords are
        tallied the same way, for the near-match report at the end of the run.
        """
        with self._lock:
            self.vocabulary_mapped += mapped
            record_dropped_terms(self.vocabulary_dropped, dropped)
            record_dropped_terms(self.vocabulary_unmatched, unmatched)


@dataclass(slots=True)
class PendingWrite:
    """
    One analyzed photo waiting for its session to finish before it is written.

    Holds everything the write still needs: the keywords (which harmonization may rewrite), the two
    text fields, what the photo already carries in all three (to merge keywords into, and to decide
    whether a preserved title or description is written at all), and the record the deferred
    :class:`ImageOutcome` is built from.

    ``extra_tags`` is resolved here rather than at write time because its copyright notice is filled
    from this photo's own tags (its capture date, above all), read with the rest of its context.
    """

    keywords: list[str]
    title: str
    description: str
    existing: KeywordSet
    record: PhotoRecord
    existing_title: str | None = None
    existing_description: str | None = None
    extra_tags: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class BatchContext:
    """
    Shared state threaded through every function in a single run_batch call.

    Bundles the agent, options, callbacks, and accumulator so individual functions don't need 10+
    keyword arguments each.
    """

    # The run's agents (one per worker thread), cache, and in-flight table.
    analyzer: Analyzer
    options: ProcessingOptions
    usage: UsageAccumulator
    on_success: OnSuccess | None = None
    on_image_result: OnImageResult | None = None
    progress: ProgressCallback | None = None
    # First-pass failures classified as permanent (see failures.is_permanent_failure), keyed by
    # path so run_batch can route them straight to the final tally instead of a doomed retry pass.
    permanently_failed: dict[Path, str] = field(default_factory=dict)
    # Those of them a much later try may still save (see failures.is_out_of_reach), for a watch.
    out_of_reach: set[Path] = field(default_factory=set)
    permanently_failed_lock: threading.Lock = field(default_factory=threading.Lock)
    # Set when --session-gap groups the batch into shoots. Photos are then analyzed a session at a
    # time and written only once the whole session agrees on its keywords.
    session_plan: SessionPlan | None = None
    # Non-None while a session is being analyzed: finished analyses land here instead of on disk.
    # Everything that must wait for the write (success counting, the skip list, the per-photo
    # outcome) checks this flag rather than firing early.
    pending: dict[Path, PendingWrite] | None = None
    pending_lock: threading.Lock = field(default_factory=threading.Lock)
    # Answers whose write failed, kept so the retry pass writes them again without a model call.
    unwritten: dict[Path, PendingWrite] = field(default_factory=dict)
    # The photos that were tried and failed, for a batch that is stopped: it lists the photos it
    # never reached as failed too.
    failed: set[Path] = field(default_factory=set)
    # What a photo that waits for the retry pass learned in the first one. Its report waits too, so
    # that each photo has one: the retry's, or this one if the run stops before it.
    held_failures: dict[Path, PhotoRecord] = field(default_factory=dict)
    # Records every file this run writes, so `photo-tagger undo` can put it back.
    journal: UndoJournal | None = None
    # Set when the run is paced (see photo_tagger.pacing): it decides, at each photo boundary,
    # whether the machine has earned a rest. None means the run works flat out.
    pacer: Pacer | None = None
    # Seconds to wait before the retry pass: a first-pass failure often means the server is
    # overloaded or mid-restart, and asking again at once retries into the same outage.
    retry_delay: float = 0.0
    # Each JPEG of the batch to the RAW of the same name: a sidecar the JPEG makes starts from the
    # RAW's XMP (see WritePolicy).
    seed_raws: dict[Path, Path] = field(default_factory=dict)
    # Set once on_image_result meets a closed pipe: the reader of --json has gone, so the batch
    # starts no further photo and ends as it does on a Ctrl-C.
    output_closed: bool = False


@dataclass(slots=True)
class PhotoRecord:
    """
    What processing one photo learned as it went, for the ImageOutcome reported at the end.

    A photo can fail at any step, so every piece is optional: a failure still reports what was known
    by then (its EXIF and existing keywords, say), and a CSV row needs no second read.
    """

    context: ImageContext | None = None
    inference: InferenceResult | None = None
    from_cache: bool = False
    merged_keywords: KeywordSet | None = None
    foreign_terms: list[str] = field(default_factory=list)
    error: str = ""
    frame_timestamps: tuple[float, ...] = ()
    video_seconds: float = 0.0
    decode_seconds: float = 0.0

    def outcome(self, image_file: Path, *, success: bool, retry: bool) -> ImageOutcome:
        """Build the outcome of *image_file* from what is known."""
        return ImageOutcome(
            file=image_file,
            success=success,
            from_cache=self.from_cache,
            retry=retry,
            foreign_terms=list(self.foreign_terms),
            error="" if success else self.error,
            media=media_kind(image_file),
            frame_timestamps=list(self.frame_timestamps),
            video_seconds=self.video_seconds,
            decode_seconds=self.decode_seconds,
            **self._inference_fields(),
            **self._keyword_fields(),
            **self._context_fields(),
        )

    def _inference_fields(self) -> dict[str, Any]:
        """Return the outcome fields from the model's answer, or blanks when there is none."""
        inference = self.inference
        if inference is None:
            return {
                "title": None,
                "description": None,
                "keywords": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "seconds": 0.0,
            }
        return {
            "title": inference.title,
            "description": inference.description,
            "keywords": list(inference.keywords),
            "input_tokens": inference.input_tokens,
            "output_tokens": inference.output_tokens,
            "total_tokens": inference.total_tokens,
            "seconds": inference.seconds,
        }

    def _keyword_fields(self) -> dict[str, Any]:
        """Return the outcome fields for the keywords a write would carry."""
        merged = self.merged_keywords
        if merged is None:
            return {}
        return {
            "written_keywords": list(merged.subject),
            "hierarchical_keywords": list(merged.hierarchical),
        }

    def _context_fields(self) -> dict[str, Any]:
        """Return the outcome fields from what the photo already carried."""
        context = self.context
        if context is None:
            return {}
        return {
            "existing_keywords": list(context.existing_keywords.subject),
            "existing_title": context.existing_title or "",
            "existing_description": context.existing_description or "",
            "camera_info": dict(context.camera_info),
            "location_tags": dict(context.location_tags),
            "gps_position": context.gps_position,
        }


def emit_outcome(
    ctx: BatchContext,
    image_file: Path,
    record: PhotoRecord,
    *,
    success: bool,
    retry: bool,
) -> None:
    """
    Report the outcome of *image_file* to ``ctx.on_image_result``, which may not break the batch.

    A closed pipe stops the batch, but between photos: raised here, it lost the photo just written
    from the totals and the skip list.
    """
    if ctx.on_image_result is None:
        return
    ctx.held_failures.pop(image_file, None)
    outcome = record.outcome(image_file, success=success, retry=retry)
    try:
        ctx.on_image_result(outcome)
    except BrokenPipeError:
        ctx.output_closed = True
    except Exception as exc:  # noqa: BLE001 - callback errors must not break the batch.
        logger.exception("on_image_result_callback_failed", file=image_file.name, error=str(exc))


def report_failure(
    ctx: BatchContext,
    image_file: Path,
    record: PhotoRecord,
    *,
    retry: bool,
) -> None:
    """Report a failed photo, or hold its report while the retry pass may still save the photo."""
    ctx.failed.add(image_file)
    if retry or image_file in ctx.permanently_failed:
        emit_outcome(ctx, image_file, record, success=False, retry=retry)
    else:
        ctx.held_failures[image_file] = record


def notify_success(ctx: BatchContext, image_file: Path) -> None:
    """
    Invoke ``ctx.on_success`` defensively; a callback failure must not abort the batch.

    Silent while a session is being analyzed: nothing has been written yet, and the callback is what
    appends to the resume skip list. The flush calls this once the write lands.
    """
    if ctx.on_success is None or ctx.pending is not None:
        return
    try:
        ctx.on_success(image_file)
    except Exception as exc:  # noqa: BLE001 - any callback error must not break the batch.
        logger.exception("on_success_callback_failed", file=image_file.name, error=str(exc))
