"""High-level photo processing pipeline shared by the CLI and the retry loop."""

import contextlib
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from loguru import logger

from photo_tagger.ai import (
    ThreadModels,
    analyze_image_with_ai,
    client_of_agent,
    partial_usage_from,
    requests_per_photo,
)
from photo_tagger.cache import InferenceCache, content_cache_key, safe_cache_get, safe_cache_put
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
    SidecarMode,
    SidecarOverrides,
)
from photo_tagger.errors import BatchError
from photo_tagger.failures import (
    FAILURE_METADATA_WRITE,
    classify_failure,
    failure_type,
    is_permanent_failure,
)
from photo_tagger.image_io import prepare_image_for_agent
from photo_tagger.keywords import merge_keywords
from photo_tagger.language_repair import RepairStatus, repair_mixed_script, repair_replay
from photo_tagger.metadata import (
    ImageContext,
    managed_helper,
    read_image_context,
    write_metadata_everywhere,
)
from photo_tagger.metadata.write_plan import plan_writes
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.prompt_context import build_contextual_prompt, prompt_with_hint
from photo_tagger.providers import redact_urls_in, scrubbed_traceback, sent_api_key
from photo_tagger.script_guard import find_in_result
from photo_tagger.vocabulary import prompt_with_vocabulary, record_dropped_terms
from photo_tagger.vocabulary.sessions import build_session_vocabulary


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from pathlib import Path

    from exiftool import ExifToolHelper  # type: ignore[attr-defined]
    from pydantic_ai import Agent, BinaryContent

    from photo_tagger.fields import ExtraFields
    from photo_tagger.metadata.undo import UndoJournal
    from photo_tagger.models import GeneratedMetadata
    from photo_tagger.pacing import Pacer
    from photo_tagger.vocabulary import Vocabulary
    from photo_tagger.vocabulary.sessions import SessionPlan

    OnSuccess = Callable[[Path], None]
    ProgressCallback = Callable[[Path, bool], None]
    OnComplete = Callable[["BatchTotals"], None]
    OnImageResult = Callable[["ImageOutcome"], None]


# Pause between the first pass and the retry pass. First-pass failures often mean the model
# server is overloaded or mid-restart; re-hitting it immediately retries into the same outage.
# The test suite zeroes this via a conftest fixture.
_RETRY_PASS_DELAY_SECONDS = 5.0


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
    dry_run: bool = False
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    # The agent's own retry budget, for bounding how long a photo can take (see requests_per_photo).
    retries: int = DEFAULT_RETRIES
    frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY
    jpeg_dimensions: int = DEFAULT_DIMENSIONS
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    max_new_keywords: int | None = None
    # Terms the generated keywords are snapped onto (see photo_tagger.vocabulary). None leaves the
    # model's own wording alone; vocabulary_strict additionally drops what the vocabulary lacks.
    vocabulary: Vocabulary | None = None
    vocabulary_strict: bool = False
    # The language the keywords are in. The pipeline itself does not generate text, but session
    # harmonization has to know which morphology rules may be applied when matching terms, and the
    # repair prompt has to name the language to rewrite into.
    output_language: str = DEFAULT_OUTPUT_LANGUAGE
    # Spend a second model call rewriting an answer that mixed writing systems. Off by default: the
    # flag alone is free and always right, while a repair costs a call and can strip a foreign term
    # the photo genuinely showed.
    repair_language: bool = False
    # Copyright, creator, and any raw tag assignment, written alongside the generated fields. None
    # (and an empty one) means the run touches only what the model produced.
    extra_fields: ExtraFields | None = None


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
    retries: int = DEFAULT_RETRIES
    repair_language: bool = False
    vocabulary: Vocabulary | None = None
    vocabulary_strict: bool = False
    max_new_keywords: int | None = None
    field_tags: tuple[str, ...] = ()
    hint: str = ""
    # GUI refresh: skip reading the cache so a bad cached answer is replaced, but still write back.
    bypass_cache_read: bool = False
    # Per-photo hint: skip both cache lookup and cache write so one-off hints never pollute cache.
    bypass_cache_all: bool = False


@dataclass(slots=True, frozen=True)
class AnalysisCallbacks:
    """Optional hooks fired during :func:`analyze_photo` for usage and telemetry accounting."""

    on_context: Callable[[ImageContext], None] | None = None
    on_inference: Callable[[InferenceResult], None] | None = None
    on_failed_usage: Callable[[tuple[int, int, int]], None] | None = None
    on_cache_hit: Callable[[], None] | None = None
    on_repair: Callable[[], None] | None = None


@dataclass(slots=True, frozen=True)
class PhotoAnalysis:
    """Everything learned from analyzing one photo before any session merge or file write."""

    context: ImageContext
    inference: InferenceResult
    keywords: list[str]
    from_cache: bool
    replayed: bool
    repaired: bool
    vocabulary_mapped: int
    vocabulary_dropped: list[str]
    foreign_terms: list[str]


@contextlib.contextmanager
def _no_helper() -> Generator[None]:
    """Yield None as the shared ExifToolHelper for the concurrent path."""
    yield None


@dataclass(slots=True)
class _UsageAccumulator:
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

    def add_vocabulary(self, *, mapped: int, dropped: Iterable[str]) -> None:
        """
        Fold one photo's vocabulary rewrites and rejections into the running totals.

        The dropped-term tally is what a user acts on after a strict run (these are the concepts the
        catalog has no name for yet), so it is kept per term rather than as a bare count, and capped
        (see :func:`~photo_tagger.vocabulary.record_dropped_terms`).
        """
        with self._lock:
            self.vocabulary_mapped += mapped
            record_dropped_terms(self.vocabulary_dropped, dropped)


@dataclass(slots=True)
class _PendingWrite:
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
    record: _PhotoRecord
    existing_title: str | None = None
    existing_description: str | None = None
    extra_tags: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class _BatchContext:
    """
    Shared state threaded through every function in a single run_batch call.

    Bundles the agent, options, callbacks, and accumulator so individual functions don't need 10+
    keyword arguments each.
    """

    agent: Agent[None, GeneratedMetadata]
    options: ProcessingOptions
    user_prompt: str
    usage: _UsageAccumulator
    cache: InferenceCache | None = None
    # Builds one agent per worker thread (see thread_agent). None: every thread uses `agent`.
    agent_factory: Callable[[], Agent[None, GeneratedMetadata]] | None = None
    _thread_agents: ThreadModels[Agent[None, GeneratedMetadata]] | None = None
    _owner_thread: int = field(default_factory=threading.get_ident)
    on_success: OnSuccess | None = None
    on_image_result: OnImageResult | None = None
    progress: ProgressCallback | None = None
    # In-flight inference coordination for the concurrent path: content key -> the Event the
    # first worker (the leader) will set once its result is cached. Followers with the same
    # pixels wait on it and replay the cache instead of paying a duplicate model call.
    inflight: dict[str, threading.Event] = field(default_factory=dict)
    inflight_lock: threading.Lock = field(default_factory=threading.Lock)
    # First-pass failures classified as permanent (see failures.is_permanent_failure), keyed by
    # path so run_batch can route them straight to the final tally instead of a doomed retry pass.
    permanently_failed: dict[Path, str] = field(default_factory=dict)
    permanently_failed_lock: threading.Lock = field(default_factory=threading.Lock)
    # Set when --session-gap groups the batch into shoots. Photos are then analyzed a session at a
    # time and written only once the whole session agrees on its keywords.
    session_plan: SessionPlan | None = None
    # Non-None while a session is being analyzed: finished analyses land here instead of on disk.
    # Everything that must wait for the write (success counting, the skip list, the per-photo
    # outcome) checks this flag rather than firing early.
    pending: dict[Path, _PendingWrite] | None = None
    pending_lock: threading.Lock = field(default_factory=threading.Lock)
    # Answers whose write failed, kept so the retry pass writes them again without a model call.
    unwritten: dict[Path, _PendingWrite] = field(default_factory=dict)
    # Records every file this run writes, so `photo-tagger undo` can put it back.
    journal: UndoJournal | None = None
    # Set when the run is paced (see photo_tagger.pacing): it decides, at each photo boundary,
    # whether the machine has earned a rest. None means the run works flat out.
    pacer: Pacer | None = None

    def thread_agent(self) -> Agent[None, GeneratedMetadata]:
        """
        Return the agent the calling thread must use: its own, in a worker thread.

        pydantic-ai runs each call on the calling thread's event loop. An HTTP connection pool
        shared between those loops fails with "bound to a different event loop", which failed a
        third of the photos of a ``--workers`` run. The thread that built the batch keeps ``agent``.
        """
        if self.agent_factory is None or threading.get_ident() == self._owner_thread:
            return self.agent
        with self.pending_lock:
            if self._thread_agents is None:
                self._thread_agents = ThreadModels(self.agent_factory, client_of_agent)
        return self._thread_agents.get()

    def close_thread_agents(self) -> None:
        """Close the worker threads' agents, their clients and loops, once the batch is over."""
        if self._thread_agents is not None:
            self._thread_agents.close()


def _invoke_model(
    agent: Agent[None, GeneratedMetadata],
    jpeg_bytes: BinaryContent,
    prompt: str,
    config: AnalysisConfig,
    callbacks: AnalysisCallbacks,
) -> InferenceResult:
    """Run one inference on prepared bytes, reporting both completed and failed retry usage."""
    try:
        inference = analyze_image_with_ai(
            image_bytes=jpeg_bytes,
            agent=agent,
            user_prompt=prompt,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout_seconds=config.timeout_seconds,
            frequency_penalty=config.frequency_penalty,
        )
    except Exception as exc:
        # Tokens burned by attempts pydantic-ai retried internally before giving up would
        # otherwise vanish from the batch summary: there is no successful InferenceResult to
        # report below.
        partial = partial_usage_from(exc)
        if partial is not None and callbacks.on_failed_usage is not None:
            callbacks.on_failed_usage(partial)
        raise
    if callbacks.on_inference is not None:
        callbacks.on_inference(inference)
    return inference


def _as_written(
    inference: InferenceResult,
    config: AnalysisConfig,
    file_name: str,
) -> InferenceResult:
    """Return *inference* with only the keywords the vocabulary and the cap will keep."""
    kept, _mapped, _dropped = _apply_vocabulary_and_cap(
        inference.keywords,
        config,
        file_name=file_name,
        log=False,
    )
    return replace(inference, keywords=kept)


def _mixes_as_written(inference: InferenceResult, config: AnalysisConfig, file_name: str) -> bool:
    """
    Say whether what will be written mixes writing systems.

    A foreign keyword that --vocabulary-strict or --max-keywords drops later still cost a repair
    call and flagged the photo, though nothing foreign reached the file.
    """
    return find_in_result(_as_written(inference, config, file_name)) is not None


def _run_model_for_photo(
    image_path: Path,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    contextual_prompt: str,
    callbacks: AnalysisCallbacks,
) -> tuple[InferenceResult, bool]:
    """Prepare JPEG bytes, call the model, and repair mixed writing systems when enabled."""
    jpeg_bytes = prepare_image_for_agent(
        image_path,
        jpg_quality=config.jpeg_quality,
        max_size=config.jpeg_dimensions,
    )
    inference = _invoke_model(agent, jpeg_bytes, contextual_prompt, config, callbacks)
    if not config.repair_language or not _mixes_as_written(inference, config, image_path.name):
        return inference, False
    result, status = repair_mixed_script(
        inference,
        lambda prompt: _invoke_model(agent, jpeg_bytes, prompt, config, callbacks),
        output_language=config.output_language,
        file_name=image_path.name,
        as_written=lambda answer: _as_written(answer, config, image_path.name),
        api_key=sent_api_key(client_of_agent(agent)),
    )
    if status.answered and callbacks.on_repair is not None:
        callbacks.on_repair()
    return result, status.answered


def _repair_cached_result(  # noqa: PLR0913 - cache replay repair needs path and cache context.
    image_path: Path,
    cached: InferenceResult,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    cache: InferenceCache,
    content_key: str,
    callbacks: AnalysisCallbacks,
) -> tuple[InferenceResult, bool]:
    """Repair a replayed mixed-script answer when enabled and update the cache if fixed."""
    if not config.repair_language or not _mixes_as_written(cached, config, image_path.name):
        return cached, False
    try:
        jpeg_bytes = prepare_image_for_agent(
            image_path,
            jpg_quality=config.jpeg_quality,
            max_size=config.jpeg_dimensions,
        )
    except Exception as exc:  # noqa: BLE001 - a failed repair keeps the cached answer.
        # The cached answer is still good; losing it to a decoder hiccup would fail a tagged photo.
        logger.warning("foreign_script_repair_failed", file=image_path.name, error=str(exc))
        return cached, False
    result, status = repair_replay(
        cached,
        lambda prompt: _invoke_model(agent, jpeg_bytes, prompt, config, callbacks),
        output_language=config.output_language,
        file_name=image_path.name,
        as_written=lambda answer: _as_written(answer, config, image_path.name),
        api_key=sent_api_key(client_of_agent(agent)),
    )
    if status.answered and callbacks.on_repair is not None:
        callbacks.on_repair()
    if status is RepairStatus.FIXED:
        safe_cache_put(cache, content_key, result, file_name=image_path.name)
    return result, status.answered


def _resolve_inflight_miss(  # noqa: PLR0913 - coordinates leader/follower cache deduplication.
    image_path: Path,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    contextual_prompt: str,
    cache: InferenceCache,
    content_key: str,
    inflight: tuple[dict[str, threading.Event], threading.Lock],
    callbacks: AnalysisCallbacks,
) -> tuple[InferenceResult, bool, bool, bool]:
    """Coordinate concurrent workers hashing to the same pixels so only one calls the model."""
    inflight_map, inflight_lock = inflight
    with inflight_lock:
        leader_event = inflight_map.get(content_key)
        if leader_event is None:
            inflight_map[content_key] = threading.Event()
    if leader_event is not None:
        # Another worker is already inferring these pixels; wait (bounded by every request it may
        # make, a repair included, plus slack for image preparation) and replay its cached result.
        repairs = 2 if config.repair_language else 1
        requests = requests_per_photo(config.retries) * repairs
        leader_event.wait(timeout=config.timeout_seconds * requests + 30.0)
        cached = safe_cache_get(cache, content_key, file_name=image_path.name)
        if cached is not None:
            logger.info("cache_hit", file=image_path.name)
            if callbacks.on_cache_hit is not None:
                callbacks.on_cache_hit()
            return cached, True, True, False
        # The leader failed or could not cache; pay our own call rather than give up, and cache it
        # like a leader would, so the next photo with these pixels need not pay again.
        inference, repaired = _run_model_for_photo(
            image_path,
            agent,
            config,
            contextual_prompt,
            callbacks,
        )
        safe_cache_put(cache, content_key, inference, file_name=image_path.name)
        return inference, False, False, repaired
    try:
        inference, repaired = _run_model_for_photo(
            image_path,
            agent,
            config,
            contextual_prompt,
            callbacks,
        )
        safe_cache_put(cache, content_key, inference, file_name=image_path.name)
        return inference, False, False, repaired
    finally:
        # Wake the waiters whether we succeeded or raised; they re-check the cache either way.
        with inflight_lock:
            our_event = inflight_map.pop(content_key, None)
        if our_event is not None:
            our_event.set()


def _resolve_photo_inference(  # noqa: PLR0913 - coordinates cache and inflight dedup and callbacks.
    image_path: Path,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    contextual_prompt: str,
    cache: InferenceCache | None,
    content_key: str | None,
    inflight: tuple[dict[str, threading.Event], threading.Lock] | None,
    callbacks: AnalysisCallbacks,
) -> tuple[InferenceResult, bool, bool, bool]:
    """
    Resolve ``(inference, from_cache, replayed, repaired)`` for *image_path*.

    Coordinates cache lookups, optional per-content-key concurrent deduplication (*inflight*), cache
    refresh bypasses, and mixed-script repair before caching.

    Cache I/O failures are logged at warning level but never raised: a broken SQLite file or full
    disk degrades the run to "no cache" without aborting photos the model would otherwise process.
    """
    if cache is None or content_key is None or config.bypass_cache_all:
        inference, repaired = _run_model_for_photo(
            image_path,
            agent,
            config,
            contextual_prompt,
            callbacks,
        )
        return inference, False, False, repaired

    if not config.bypass_cache_read:
        cached = safe_cache_get(cache, content_key, file_name=image_path.name)
        if cached is not None:
            logger.info("cache_hit", file=image_path.name)
            result, repaired = _repair_cached_result(
                image_path,
                cached,
                agent,
                config,
                cache=cache,
                content_key=content_key,
                callbacks=callbacks,
            )
            # Only an answer the cache settled is a hit: a repaired one paid for a model call, and
            # counting it as both made the summary's hits and calls add up to more than the photos.
            if not repaired and callbacks.on_cache_hit is not None:
                callbacks.on_cache_hit()
            return result, not repaired, True, repaired
        if inflight is not None:
            return _resolve_inflight_miss(
                image_path,
                agent,
                config,
                contextual_prompt=contextual_prompt,
                cache=cache,
                content_key=content_key,
                inflight=inflight,
                callbacks=callbacks,
            )

    inference, repaired = _run_model_for_photo(
        image_path,
        agent,
        config,
        contextual_prompt,
        callbacks,
    )
    safe_cache_put(cache, content_key, inference, file_name=image_path.name)
    return inference, False, False, repaired


def _build_analysis_prompt(config: AnalysisConfig, context: ImageContext) -> str:
    """Assemble the per-photo prompt from config, optional hint, and existing EXIF/IPTC context."""
    hint = config.hint.strip()
    if hint:
        base = config.raw_user_prompt if config.raw_user_prompt is not None else config.user_prompt
        prompt_base = prompt_with_vocabulary(prompt_with_hint(base, hint), config.vocabulary)
    else:
        prompt_base = config.user_prompt
    gps_info = {"position": context.gps_position} if context.gps_position else {}
    return build_contextual_prompt(
        prompt_base,
        # build_contextual_prompt de-duplicates its flat keywords itself.
        context.existing_keywords.subject,
        context.location_tags,
        gps_info,
        camera_info=context.camera_info,
    )


def _apply_vocabulary_and_cap(
    raw_keywords: list[str],
    config: AnalysisConfig,
    *,
    file_name: str,
    log: bool = True,
) -> tuple[list[str], int, list[str]]:
    """
    Snap *raw_keywords* against the controlled vocabulary (when set) and enforce max_new.

    The vocabulary runs before the cap so the cap counts keywords that will actually be written: in
    strict mode it would otherwise be spent on terms about to be dropped.
    """
    keywords = list(raw_keywords)
    mapped = 0
    dropped: list[str] = []
    if config.vocabulary:
        snapped = config.vocabulary.snap(keywords, strict=config.vocabulary_strict)
        keywords = snapped.keywords
        mapped = len(snapped.mapped)
        dropped = list(snapped.dropped)
        if log and (snapped.mapped or snapped.dropped):
            logger.info(
                "vocabulary_applied",
                file=file_name,
                mapped=snapped.mapped,
                dropped=snapped.dropped,
            )
    if config.max_new_keywords is not None and len(keywords) > config.max_new_keywords:
        if log:
            logger.info(
                "trimming_ai_keywords",
                returned=len(keywords),
                cap=config.max_new_keywords,
            )
        keywords = keywords[: config.max_new_keywords]
    return keywords, mapped, dropped


def analyze_photo(  # noqa: PLR0913 - single entry point shared by CLI and GUI frontends.
    image_path: Path,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    et: ExifToolHelper | None = None,
    cache: InferenceCache | None = None,
    inflight: tuple[dict[str, threading.Event], threading.Lock] | None = None,
    callbacks: AnalysisCallbacks | None = None,
) -> PhotoAnalysis:
    """
    Read metadata, run the model (or replay cache), repair scripts, and snap keywords.

    This is the single analysis path shared by both the CLI batch pipeline and the desktop GUI so
    prompt assembly, cache keying, mixed-script repair, vocabulary snapping, keyword caps, and
    ExifTool helper reuse stay identical across frontends.
    """
    cb = callbacks or AnalysisCallbacks()
    use_cache = cache is not None and not config.bypass_cache_all
    with managed_helper(et) as helper:
        context = read_image_context(
            image_path,
            et=helper,
            include_content_hash=use_cache,
            field_tags=config.field_tags,
            # The write that follows replaces keywords and captions with what it was given, so
            # a photo whose metadata could not be read fails rather than lose it.
            strict=True,
        )
        if not context.existing_keywords.is_empty():
            logger.info("existing_keywords_found", count=len(context.existing_keywords.subject))
        if cb.on_context is not None:
            cb.on_context(context)

        contextual_prompt = _build_analysis_prompt(config, context)
        content_key = content_cache_key(image_path, context.content_hash) if use_cache else None
        inference, from_cache, replayed, repaired = _resolve_photo_inference(
            image_path,
            agent,
            config,
            contextual_prompt=contextual_prompt,
            cache=cache,
            content_key=content_key,
            inflight=inflight,
            callbacks=cb,
        )

        finding = find_in_result(_as_written(inference, config, image_path.name))
        foreign_terms: list[str] = []
        if finding is not None:
            logger.warning(
                "foreign_script_in_output",
                file=image_path.name,
                dominant=finding.dominant,
                terms=finding.terms,
            )
            foreign_terms = list(finding.terms)

        keywords, mapped, dropped = _apply_vocabulary_and_cap(
            inference.keywords,
            config,
            file_name=image_path.name,
        )
        return PhotoAnalysis(
            context=context,
            inference=inference,
            keywords=keywords,
            from_cache=from_cache,
            replayed=replayed,
            repaired=repaired,
            vocabulary_mapped=mapped,
            vocabulary_dropped=dropped,
            foreign_terms=foreign_terms,
        )


@dataclass(slots=True)
class _PhotoRecord:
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

    def outcome(self, image_file: Path, *, success: bool, retry: bool) -> ImageOutcome:
        """Build the outcome of *image_file* from what is known."""
        inference, context, merged = self.inference, self.context, self.merged_keywords
        return ImageOutcome(
            file=image_file,
            success=success,
            from_cache=self.from_cache,
            retry=retry,
            title=inference.title if inference is not None else None,
            description=inference.description if inference is not None else None,
            keywords=list(inference.keywords) if inference is not None else [],
            input_tokens=inference.input_tokens if inference is not None else 0,
            output_tokens=inference.output_tokens if inference is not None else 0,
            total_tokens=inference.total_tokens if inference is not None else 0,
            seconds=inference.seconds if inference is not None else 0.0,
            written_keywords=list(merged.subject) if merged is not None else [],
            hierarchical_keywords=list(merged.hierarchical) if merged is not None else [],
            existing_keywords=list(context.existing_keywords.subject) if context else [],
            existing_title=(context.existing_title or "") if context else "",
            existing_description=(context.existing_description or "") if context else "",
            camera_info=dict(context.camera_info) if context is not None else {},
            location_tags=dict(context.location_tags) if context is not None else {},
            gps_position=context.gps_position if context is not None else None,
            foreign_terms=list(self.foreign_terms),
            error="" if success else self.error,
        )


def _apply_session_vocabulary(
    keywords: list[str],
    ctx: _BatchContext,
    image_path: Path,
) -> list[str]:
    """
    Snap keywords onto the vocabulary this photo's session settled on, if it has one yet.

    Only the retry pass finds one: while a session is being analyzed there is nothing to agree with
    yet, and the flush that follows harmonizes the whole session at once. A photo that comes back
    through the retry pass afterwards still lands on the same terms as the rest of its shoot.
    """
    if ctx.session_plan is None:
        return keywords
    vocabulary = ctx.session_plan.vocabulary_for(image_path)
    if not vocabulary:
        return keywords
    return vocabulary.snap(keywords).keywords


def _resolve_extra_tags(
    image_path: Path,
    context: ImageContext,
    options: ProcessingOptions,
) -> dict[str, str]:
    """
    Render this photo's copyright and ``--set`` tags from the tags its template reads.

    Those tags were read with the rest of *context* (see :func:`_field_tags`), so a notice dated per
    photo costs no extra exiftool call.
    """
    if options.extra_fields is None or options.extra_fields.is_empty:
        return {}
    sources = context.field_sources
    targets = plan_writes(image_path, options.sidecar_mode, options.sidecar_overrides)
    return options.extra_fields.resolve(
        sources.values,
        existing=sources.written(
            targets,
            include_photo_for_sidecar=options.extra_fields.preserve_from_photo,
        ),
        photo=str(image_path),
    )


def _field_tags(options: ProcessingOptions) -> tuple[str, ...]:
    """Name the tags the copyright templates read, for the photo's one context read."""
    fields = options.extra_fields
    return fields.source_tags if fields is not None and not fields.is_empty else ()


def _analysis_config(ctx: _BatchContext) -> AnalysisConfig:
    """Build an :class:`AnalysisConfig` from a batch context."""
    options = ctx.options
    return AnalysisConfig(
        user_prompt=ctx.user_prompt,
        output_language=options.output_language,
        temperature=options.temperature,
        max_tokens=options.max_tokens,
        timeout_seconds=options.timeout_seconds,
        frequency_penalty=options.frequency_penalty,
        jpeg_dimensions=options.jpeg_dimensions,
        jpeg_quality=options.jpeg_quality,
        retries=options.retries,
        repair_language=options.repair_language,
        vocabulary=options.vocabulary,
        vocabulary_strict=options.vocabulary_strict,
        max_new_keywords=options.max_new_keywords,
        field_tags=_field_tags(options),
    )


def process_photo(
    image_path: Path,
    ctx: _BatchContext,
    *,
    et: ExifToolHelper | None = None,
    record: _PhotoRecord | None = None,
) -> bool:
    """
    Convert an image to JPEG bytes in memory, query the model, and persist metadata.

    Args:
        image_path: Image to process.
        ctx: Shared batch context (agent, options, user_prompt, cache, usage).
        et: Optional pre-opened ExifToolHelper. Reused for every read/write in this call
            when supplied, otherwise one helper is opened for the duration of this photo.
            Concurrent callers must NOT share a helper across threads (the underlying
            -stay_open subprocess uses a single stdin/stdout pipe); a concurrent pass hands
            each thread its own (see :class:`_WorkerHelperPool`).
        record: Optional record of what this call learns (the context, the answer, the merged
            keywords, the review flag), so the caller can build an ImageOutcome without
            retracing the work.

    Returns:
        True if every step succeeded, False if metadata writing failed. In session mode the write
        is deferred (see :class:`_PendingWrite`), so True there means "analyzed, queued to write".
    """
    logger.info("processing_photo")
    record = record if record is not None else _PhotoRecord()
    options = ctx.options
    with ctx.pending_lock:
        unwritten = ctx.unwritten.pop(image_path, None)
    if unwritten is not None:
        return _retry_write(image_path, unwritten, ctx, record=record, et=et)

    def _stash_context(context: ImageContext) -> None:
        # Stash the read context early so even a photo that fails during inference still carries
        # its EXIF/existing-keyword columns into the CSV report.
        record.context = context

    with managed_helper(et) as helper:
        analysis = analyze_photo(
            image_path,
            ctx.thread_agent(),
            _analysis_config(ctx),
            et=helper,
            cache=ctx.cache,
            inflight=(ctx.inflight, ctx.inflight_lock),
            callbacks=AnalysisCallbacks(
                on_context=_stash_context,
                on_inference=ctx.usage.add,
                on_failed_usage=ctx.usage.add_failed_usage,
                on_cache_hit=ctx.usage.add_cache_hit,
                on_repair=ctx.usage.add_repair,
            ),
        )
        record.inference = analysis.inference
        record.from_cache = analysis.from_cache
        if analysis.foreign_terms:
            ctx.usage.add_review(image_path)
            record.foreign_terms = list(analysis.foreign_terms)
        if analysis.vocabulary_mapped or analysis.vocabulary_dropped:
            ctx.usage.add_vocabulary(
                mapped=analysis.vocabulary_mapped,
                dropped=analysis.vocabulary_dropped,
            )

        keywords = _apply_session_vocabulary(analysis.keywords, ctx, image_path)
        context = analysis.context
        pending = _PendingWrite(
            keywords=keywords,
            title=analysis.inference.title,
            description=analysis.inference.description,
            existing=context.existing_keywords if options.preserve_existing_kw else KeywordSet(),
            record=record,
            existing_title=context.existing_title,
            existing_description=context.existing_description,
            extra_tags=_resolve_extra_tags(image_path, context, options),
        )
        if ctx.pending is not None:
            # Session mode: hold the analysis until the whole shoot has one shared vocabulary.
            with ctx.pending_lock:
                ctx.pending[image_path] = pending
            return True

        written = _write_pending(image_path, pending, ctx, et=helper)
        if not written and image_path not in ctx.permanently_failed:
            # Keep the answer: the retry pass only has to write again, not ask the model again.
            with ctx.pending_lock:
                ctx.unwritten[image_path] = pending
        return written


def _retry_write(
    image_path: Path,
    pending: _PendingWrite,
    ctx: _BatchContext,
    *,
    record: _PhotoRecord,
    et: ExifToolHelper | None,
) -> bool:
    """
    Write an answer from an earlier pass whose write failed, without a second model call.

    Without a cache file (the default) the retry pass used to run the model again for a photo whose
    only failure was the write, paying twice for one answer.
    """
    logger.info("retrying_the_write_only")
    old = pending.record
    record.context, record.inference, record.from_cache = old.context, old.inference, old.from_cache
    record.foreign_terms = old.foreign_terms
    with managed_helper(et) as helper:
        return _write_pending(image_path, replace(pending, record=record), ctx, et=helper)


def _caption_to_write(
    generated: str,
    existing: str | None,
    *,
    write: bool,
    preserve: bool,
) -> str | None:
    """
    Decide what a title or a description field puts on the file, None meaning "leave it alone".

    One place, so the dry-run preview and the real write cannot disagree.
    """
    if not write:
        return None
    if preserve and existing:
        return None
    # An empty answer writes nothing: "" would clear the field the file already fills.
    return generated or None


def _write_pending(
    image_path: Path,
    pending: _PendingWrite,
    ctx: _BatchContext,
    *,
    et: ExifToolHelper | None = None,
) -> bool:
    """
    Merge one analyzed photo's keywords with what is already on it and write the result.

    Split out of :func:`process_photo` so session mode can run it later, after harmonization has had
    its say over ``pending.keywords``. Returns True on a successful write or a dry run.
    """
    options = ctx.options
    # An empty set when keywords are disabled, so write_metadata emits no keyword tags and
    # leaves whatever is already on the file untouched (e.g. refresh only title/description).
    # The user's vocabulary spelled its own terms; the session vocabulary only mirrors what the
    # model said, so only the former overrides the merge step's capitalization.
    verbatim = options.vocabulary.exact if options.vocabulary else None
    merged_keywords = (
        merge_keywords(pending.existing, pending.keywords, verbatim=verbatim)
        if options.write_keywords
        else KeywordSet()
    )
    if options.write_keywords and not options.preserve_existing_kw:
        merged_keywords.replace = True
    pending.record.merged_keywords = merged_keywords
    title = _caption_to_write(
        pending.title,
        pending.existing_title,
        write=options.write_title,
        preserve=options.preserve_existing_title,
    )
    description = _caption_to_write(
        pending.description,
        pending.existing_description,
        write=options.write_description,
        preserve=options.preserve_existing_description,
    )

    if options.dry_run:
        logger.info(
            "dry_run_preview",
            file=image_path.name,
            title=title,
            description=description,
            subject_keywords=merged_keywords.subject,
            hierarchical_keywords=merged_keywords.hierarchical,
            extra_tags=pending.extra_tags,
        )
        return True

    if (
        not merged_keywords.writes_something()
        and title is None
        and description is None
        and not pending.extra_tags
    ):
        # Every field is switched off or kept as the photo has it, so there is nothing to put on
        # it. That is the photo as asked: sent to the writer, the empty write failed it, and the
        # retry pass paid for a second answer.
        logger.info("metadata_unchanged", file=image_path.name)
        return True

    written, _targets = write_metadata_everywhere(
        image_path,
        merged_keywords,
        description=description,
        title=title,
        extra=pending.extra_tags,
        backup=options.backup_xmp,
        sidecar_mode=options.sidecar_mode,
        sidecar_overrides=options.sidecar_overrides,
        et=et,
        keep_current=options.preserve_existing_kw,
        journal=ctx.journal,
        on_refused=lambda _target: _refused(ctx, image_path),
    )
    return written


def _refused(ctx: _BatchContext, image_path: Path) -> None:
    """
    Mark a photo whose write ExifTool refused as failed for good.

    The retry pass would write the same refused value again: it waited 5 seconds, rewrote the file,
    and added a second history event, only to be refused once more.
    """
    with ctx.permanently_failed_lock:
        ctx.permanently_failed[image_path] = FAILURE_METADATA_WRITE


def _emit_outcome(
    on_image_result: OnImageResult | None,
    image_file: Path,
    record: _PhotoRecord,
    *,
    success: bool,
    retry: bool,
) -> None:
    """Report the outcome of *image_file* to *on_image_result*, which may not break the batch."""
    if on_image_result is None:
        return
    outcome = record.outcome(image_file, success=success, retry=retry)
    try:
        on_image_result(outcome)
    except BrokenPipeError:
        raise
    except Exception as exc:  # noqa: BLE001 - callback errors must not break the batch.
        logger.exception("on_image_result_callback_failed", file=image_file.name, error=str(exc))


def _rest_before_photo(ctx: _BatchContext, image_file: Path) -> bool:
    """
    Let a paced run rest before *image_file* starts; False means the run is stopping.

    Every worker thread calls this, and they all rest together: the pacer lets one of them do the
    sleeping while the rest queue behind it.
    """
    if ctx.pacer is None or ctx.pacer.wait_before_next():
        return True
    logger.info("photo_not_started", file=image_file.name)
    return False


def _record_processing_exception(
    image_file: Path,
    ctx: _BatchContext,
    record: _PhotoRecord,
    exc: Exception,
    *,
    retry: bool,
) -> None:
    """Log, classify, and report an exception raised while processing *image_file*."""
    event = "processing_retry_exception" if retry else "processing_exception"
    # The log and the reports print this text, and an SDK error can quote the URL with its key, or
    # the key itself when a proxy echoes the request headers.
    key = sent_api_key(client_of_agent(ctx.agent))
    error = redact_urls_in(str(exc), api_key=key)
    # Not logger.exception: the traceback carries the causes too, and an SDK error's cause quotes
    # the request URL. The scrubbed traceback goes in as text instead.
    logger.error(event, error=error, traceback=scrubbed_traceback(exc, api_key=key))
    record.error = error or type(exc).__name__
    if retry:
        # Only the retry pass records a kind: it is the photo's final failure.
        ctx.usage.add_failure(classify_failure(exc), exc)
    elif is_permanent_failure(exc):
        # No retry pass could recover this one (e.g. a rejected credential). This is its final
        # failure too, so classify it now and flag it so run_batch routes it straight to the tally
        # instead of into a pass doomed to repeat it.
        kind = classify_failure(exc)
        ctx.usage.add_failure(kind, exc)
        with ctx.permanently_failed_lock:
            ctx.permanently_failed[image_file] = kind
    _emit_outcome(ctx.on_image_result, image_file, record, success=False, retry=retry)


def execute_process(  # noqa: PLR0913 - photo context plus retry and helper hooks.
    image_file: Path,
    ctx: _BatchContext,
    *,
    index: str,
    retry: bool = False,
    et: ExifToolHelper | None = None,
    et_factory: Callable[[], ExifToolHelper | None] | None = None,
) -> bool:
    """
    Run process_photo once with consistent logging and error handling.

    A paced run may rest here first, before the photo starts: this is the photo boundary, the one
    place where stopping costs nothing. A rest that gets cancelled means the run is ending, so the
    photo is left untouched and reported as still pending.
    """
    if not _rest_before_photo(ctx, image_file):
        return False

    context_kwargs: dict[str, Any] = {"file": image_file.name}
    if retry:
        context_kwargs["retry"] = True

    record = _PhotoRecord()
    with logger.contextualize(**context_kwargs):
        try:
            helper = et
            if helper is None and et_factory is not None:
                helper = et_factory()
            ok = process_photo(
                image_file,
                ctx,
                et=helper,
                record=record,
            )
        except Exception as exc:  # noqa: BLE001 - process_photo wraps several SDKs
            _record_processing_exception(image_file, ctx, record, exc, retry=retry)
            return False

        if ok:
            event = "retry_success" if retry else "processing_success"
            logger.info(event, index=index)
            if ctx.pending is None:
                # In session mode the photo is only analyzed at this point; the flush emits its
                # outcome once the write has actually happened and can be reported truthfully.
                _emit_outcome(ctx.on_image_result, image_file, record, success=True, retry=retry)
            return True

        record.error = "metadata write failed"
        if retry:
            logger.error("retry_failed", index=index)
            # A clean False from process_photo means every step up to the write succeeded.
            ctx.usage.add_failure(FAILURE_METADATA_WRITE)
        elif image_file in ctx.permanently_failed:
            # ExifTool refused a value: this is the photo's final failure, as a retry's would be.
            ctx.usage.add_failure(FAILURE_METADATA_WRITE)
            logger.error("processing_failed", index=index, queued_for_retry=False)
        else:
            logger.error("processing_failed", index=index, queued_for_retry=True)
        _emit_outcome(ctx.on_image_result, image_file, record, success=False, retry=retry)
        return False


@dataclass(slots=True)
class BatchTotals:
    """
    Public summary of one ``run_batch`` invocation.

    The CLI surfaces this in logs and uses it to write the optional JSON summary file.
    """

    total_files: int = 0
    success: int = 0
    initial_failures: int = 0
    retry_successes: int = 0
    failed_files: list[str] = field(default_factory=list)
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
    # terms strict mode rejected (with how often), so the summary file names the gaps to fill.
    vocabulary_mapped: int = 0
    vocabulary_dropped: dict[str, int] = field(default_factory=dict)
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
    # Ctrl-C stopped the batch before every photo had its turn.
    interrupted: bool = False


def _notify_success(ctx: _BatchContext, image_file: Path) -> None:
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


@dataclass(slots=True)
class _PassTally:
    """The photos one pass finished, so the serial and the threaded pass count them the same way."""

    successes: int = 0
    failed: list[Path] = field(default_factory=list)

    def settle(self, ctx: _BatchContext, image_file: Path, *, ok: bool, retry: bool) -> None:
        """Count one photo, log a failure, and tick the progress bar when the photo is done."""
        if ok:
            self.successes += 1
            _notify_success(ctx, image_file)
        else:
            if retry:
                logger.error("file_failed_after_retry", file=image_file.name)
            elif image_file in ctx.permanently_failed:
                # No retry pass will take it, so saying it was queued for one misled.
                logger.error("file_failed_for_good", file=image_file.name)
            else:
                logger.warning("file_queued_for_retry", file=image_file.name)
            self.failed.append(image_file)
        # A first-pass failure waits for the retry pass, so it must not tick yet: the bar would
        # overshoot when the retry ticks it again. A session's photos tick later too, because the
        # flush writes them and reports each one with the result of its write.
        if ctx.progress is not None and (ok or retry) and ctx.pending is None:
            ctx.progress(image_file, ok)


def _run_pass_serial(
    image_files: list[Path],
    ctx: _BatchContext,
    *,
    retry: bool,
    et: ExifToolHelper | None,
) -> tuple[int, list[Path], bool]:
    """
    Run *image_files* one after another in the calling thread.

    A ``KeyboardInterrupt`` raised between photos stops the pass and returns ``(successes, still-
    pending, interrupted=True)`` so the caller can still emit a BatchTotals + summary file. Photos
    that were not yet attempted land in the failed list so they show up in the summary too.
    """
    total = len(image_files)
    tally = _PassTally()
    for idx, image_file in enumerate(image_files, start=1):
        try:
            ok = execute_process(
                image_file,
                ctx,
                index=f"{idx}/{total}",
                retry=retry,
                et=et,
            )
        except KeyboardInterrupt:
            logger.warning("batch_interrupted_by_user", remaining=total - idx + 1)
            tally.failed.extend(image_files[idx - 1 :])
            return tally.successes, tally.failed, True
        tally.settle(ctx, image_file, ok=ok, retry=retry)
    return tally.successes, tally.failed, False


class _WorkerHelperPool:
    """
    Lazy thread-local pool of ExifToolHelper instances for concurrent batch passes.

    Each worker thread opens at most one ExifTool subprocess (via :func:`managed_helper`) and reuses
    it across all photos assigned to that thread. Calling :meth:`close` after the thread pool shuts
    down tears down every opened helper cleanly.
    """

    __slots__ = ("_local", "_lock", "_stacks")

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._stacks: list[contextlib.ExitStack] = []

    def get(self) -> ExifToolHelper:
        """Return this worker thread's ExifToolHelper, opening one on first use."""
        if not hasattr(self._local, "helper"):
            stack = contextlib.ExitStack()
            helper = stack.enter_context(managed_helper(None))
            with self._lock:
                self._stacks.append(stack)
            self._local.helper = helper
        return self._local.helper  # type: ignore[no-any-return]

    def close(self) -> None:
        """Close every thread-local ExifToolHelper opened during the pass."""
        with self._lock:
            stacks = list(self._stacks)
            self._stacks.clear()
        with contextlib.ExitStack() as closer:
            for stack in stacks:
                closer.callback(stack.close)


def _run_pass_concurrent(
    image_files: list[Path],
    ctx: _BatchContext,
    *,
    retry: bool,
    workers: int,
) -> tuple[int, list[Path], bool]:
    """
    Run *image_files* across a thread pool, giving each worker thread one reusable ExifToolHelper.

    pyexiftool's -stay_open subprocess uses one stdin/stdout pipe per helper, so a helper cannot be
    shared across threads safely. A thread-local helper pool gives each worker its own persistent
    process instead of spawning a new ExifTool for every photo.

    A ``KeyboardInterrupt`` during the as_completed loop cancels pending futures and returns
    ``(successes, still-pending, interrupted=True)``. Already in-flight workers cannot be
    interrupted from the outside, so this is a best-effort quick stop rather than an instant abort.
    """
    total = len(image_files)
    tally = _PassTally()
    interrupted = False
    indexed = list(enumerate(image_files, start=1))

    helper_pool = _WorkerHelperPool()

    def _run_one(image_file: Path, index: str) -> bool:
        return execute_process(
            image_file,
            ctx,
            index=index,
            retry=retry,
            et_factory=helper_pool.get,
        )

    pool = ThreadPoolExecutor(max_workers=workers)
    # Submission happens inside the KeyboardInterrupt-handling try below: a Ctrl-C while futures
    # are still being queued must take the same cancel-and-drain path as one during the loop,
    # not fall through to the blocking shutdown(wait=True).
    future_to_image: dict[Future[bool], Path] = {}
    consumed: set[Future[bool]] = set()
    try:
        try:
            for idx, image_file in indexed:
                future = pool.submit(_run_one, image_file, f"{idx}/{total}")
                future_to_image[future] = image_file
            for future in as_completed(future_to_image):
                consumed.add(future)
                image_file = future_to_image[future]
                try:
                    ok = future.result()
                except BrokenPipeError:
                    # Wake workers asleep in a pacing rest too: the shutdown below waits for them.
                    if ctx.pacer is not None:
                        ctx.pacer.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                except Exception as exc:  # noqa: BLE001 - per-file failure stays per-file.
                    key = sent_api_key(client_of_agent(ctx.agent))
                    logger.error(
                        "concurrent_worker_exception",
                        file=image_file.name,
                        error=redact_urls_in(str(exc), api_key=key),
                        traceback=scrubbed_traceback(exc, api_key=key),
                    )
                    ok = False
                tally.settle(ctx, image_file, ok=ok, retry=retry)
        except KeyboardInterrupt:
            interrupted = True
            # Workers asleep in a pacing rest would otherwise hold the drain below for minutes.
            if ctx.pacer is not None:
                ctx.pacer.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            remaining = {f: img for f, img in future_to_image.items() if f not in consumed}
            drained_ok, drained_failed, cancelled = _drain_after_interrupt(remaining, ctx)
            # Images the interrupt caught before submission are pending too.
            submitted = set(future_to_image.values())
            never_submitted = [img for _, img in indexed if img not in submitted]
            tally.successes += drained_ok
            tally.failed.extend([*drained_failed, *cancelled, *never_submitted])
            logger.warning(
                "batch_interrupted_by_user",
                pending=len(cancelled) + len(never_submitted),
                drained=drained_ok + len(drained_failed),
            )
    finally:
        pool.shutdown(wait=True)
        helper_pool.close()
        # This pass's threads are gone, and the next pass (a session, the retry) starts new ones:
        # their clients and loops would otherwise pile up until the batch ends.
        ctx.close_thread_agents()
    return tally.successes, tally.failed, interrupted


def _drain_after_interrupt(
    remaining: dict[Future[bool], Path],
    ctx: _BatchContext,
) -> tuple[int, list[Path], list[Path]]:
    """
    Settle the futures a KeyboardInterrupt left behind; return (successes, failures, cancelled).

    Queued futures were cancelled and stay pending, but a task already in flight cannot be
    interrupted and runs to completion anyway. A photo whose metadata was written during that drain
    is a real success (it is on disk); reporting it as pending would miscount the summary and make a
    resume redo finished work.
    """
    drained_successes = 0
    failures: list[Path] = []
    cancelled: list[Path] = []
    for future, image_file in remaining.items():
        if future.cancelled():
            cancelled.append(image_file)
            continue
        # exception() blocks until the in-flight task settles and hands the error back without
        # re-raising, so a worker that also hit the KeyboardInterrupt cannot abort the drain.
        error = future.exception()
        if error is not None:
            logger.error(
                "concurrent_worker_exception",
                file=image_file.name,
                error=redact_urls_in(str(error), api_key=sent_api_key(client_of_agent(ctx.agent))),
            )
        ok = future.result() if error is None else False
        if ok:
            drained_successes += 1
            _notify_success(ctx, image_file)
        else:
            failures.append(image_file)
    return drained_successes, failures, cancelled


def _run_pass(
    image_files: list[Path],
    ctx: _BatchContext,
    *,
    retry: bool,
    et: ExifToolHelper | None,
    workers: int,
) -> tuple[int, list[Path], bool]:
    """
    Run a single pass (initial or retry) over the batch.

    Returns ``(success_count, still_failing, interrupted)``. The first pass logs failures with
    ``file_queued_for_retry``; the retry pass logs them with ``file_failed_after_retry``. The
    interrupted flag is True if a Ctrl-C caused the pass to abort early; the caller uses it to skip
    the retry pass and to mark the run as a partial completion.
    """
    if not image_files:
        return 0, [], False

    if retry:
        logger.info("retrying_failed_files", count=len(image_files))

    if workers <= 1:
        return _run_pass_serial(
            image_files,
            ctx,
            retry=retry,
            et=et,
        )
    return _run_pass_concurrent(
        image_files,
        ctx,
        retry=retry,
        workers=workers,
    )


@dataclass(slots=True, frozen=True)
class _SessionOutcome:
    """
    What one pass over the session plan produced.

    ``retryable`` are photos that failed during analysis and are worth another model call.
    ``final_failures`` are photos whose analysis succeeded but whose write did not: the model work
    is already done and harmonized, and an exiftool write that failed (unwritable folder, full disk)
    is not the kind of failure a second attempt clears, so they skip the retry pass.
    """

    successes: int = 0
    retryable: list[Path] = field(default_factory=list)
    final_failures: list[Path] = field(default_factory=list)
    interrupted: bool = False


def _flush_session(
    files: list[Path],
    ctx: _BatchContext,
    collected: dict[Path, _PendingWrite],
    *,
    index: int,
    et: ExifToolHelper | None,
) -> tuple[list[Path], list[Path], bool]:
    """
    Harmonize one session's keywords, then write every photo in it.

    Returns ``(written, write_failures, interrupted)``. The written list is what the caller settles
    the pass's bookkeeping against: a photo the pass reported as unfinished (a Ctrl-C caught between
    its analysis and the end of the pass) is on disk all the same and must not also be queued for a
    retry. A Ctrl-C during the writes returns what was written by then, interrupted. The session's
    vocabulary is kept on the plan so the retry pass can apply it to any photo that reaches the
    write later.
    """
    if not collected:
        return [], [], False

    # Iterate in capture order (files) rather than dict insertion order (worker finish order) so
    # session harmonization is strictly deterministic under --workers > 1.
    vocabulary = build_session_vocabulary(
        (collected[path].keywords for path in files if path in collected),
        output_language=ctx.options.output_language,
    )
    if ctx.session_plan is not None:
        ctx.session_plan.remember(index, vocabulary)
    logger.info(
        "session_harmonized",
        session=index + 1,
        photos=len(collected),
        terms=len(vocabulary.terms),
    )

    written: list[Path] = []
    failures: list[Path] = []
    try:
        _write_session(files, ctx, collected, vocabulary, done=(written, failures), et=et)
    except KeyboardInterrupt:
        # Report what was written so far, and let the caller end the run as interrupted: escaping
        # from here skipped the batch summary and on_complete.
        logger.warning("session_write_interrupted", written=len(written))
        return written, failures, True
    return written, failures, False


def _write_session(  # noqa: PLR0913 - the flush's state, passed through to one loop.
    files: list[Path],
    ctx: _BatchContext,
    collected: dict[Path, _PendingWrite],
    vocabulary: Vocabulary,
    *,
    done: tuple[list[Path], list[Path]],
    et: ExifToolHelper | None,
) -> None:
    """Write one harmonized session, adding each photo to written or failed (*done*) as it goes."""
    written, failures = done
    # Reuse one ExifTool helper across the entire flush even when workers > 1 passed et=None.
    with managed_helper(et) as helper:
        for image_file in files:
            pending = collected.get(image_file)
            if pending is None:
                continue  # Analysis failed; already counted and queued for the retry pass.
            pending.keywords = vocabulary.snap(pending.keywords).keywords
            ok = _write_pending(image_file, pending, ctx, et=helper)
            if not ok:
                pending.record.error = "metadata write failed"
            _emit_outcome(ctx.on_image_result, image_file, pending.record, success=ok, retry=False)
            if ctx.progress is not None:
                # The photo is finished only now, and a write that failed is final: there is no
                # retry pass for it, so the bar must show it as the failure it is.
                ctx.progress(image_file, ok)
            if ok:
                written.append(image_file)
                _notify_success(ctx, image_file)
            else:
                logger.error("session_write_failed", file=image_file.name)
                ctx.usage.add_failure(FAILURE_METADATA_WRITE)
                failures.append(image_file)


def _run_session_passes(
    image_files: list[Path],
    ctx: _BatchContext,
    *,
    et: ExifToolHelper | None,
    workers: int,
) -> _SessionOutcome:
    """
    Analyze, harmonize, and write the batch one session at a time.

    Sessions run in sequence so a shoot is complete (and can agree with itself) before the next one
    starts; the photos inside a session still run across the thread pool. A Ctrl-C stops after the
    session in flight has been written, so no analyzed photo is lost.
    """
    plan = ctx.session_plan
    if plan is None:  # pragma: no cover - callers check before getting here
        return _SessionOutcome()

    wanted = set(image_files)
    successes = 0
    retryable: list[Path] = []
    final_failures: list[Path] = []
    for index, session in enumerate(plan.sessions):
        files = [path for path in session if path in wanted]
        if not files:
            continue
        ctx.pending = {}
        _, failed, interrupted = _run_pass(
            files,
            ctx,
            retry=False,
            et=et,
            # A one-photo session has nothing to parallelize, and a pool per photo would cost
            # more than it saves on a batch of singletons.
            workers=min(workers, len(files)),
        )
        collected = ctx.pending
        ctx.pending = None
        written, write_failures, flush_interrupted = _flush_session(
            files,
            ctx,
            collected,
            index=index,
            et=et,
        )
        interrupted = interrupted or flush_interrupted
        successes += len(written)
        final_failures.extend(write_failures)
        # A photo the pass called unfinished but the flush wrote anyway (Ctrl-C between the two)
        # is done; only what never reached disk is worth another model call.
        settled = set(written) | set(write_failures)
        retryable.extend(path for path in failed if path not in settled)
        if interrupted:
            # The flush stopped part way: photos it analyzed but never wrote are unfinished too.
            unfinished = set(failed)
            retryable.extend(
                path for path in files if path not in settled and path not in unfinished
            )
            done = {path for session_files in plan.sessions[: index + 1] for path in session_files}
            retryable.extend(path for path in image_files if path not in done)
            return _SessionOutcome(successes, retryable, final_failures, interrupted=True)
    return _SessionOutcome(successes, retryable, final_failures)


def _run_retry_phase(
    pending: list[Path],
    ctx: _BatchContext,
    *,
    et: ExifToolHelper | None,
    workers: int,
) -> tuple[int, list[Path], bool]:
    """
    Pause, then retry *pending*, skipping failures already known unrecoverable.

    Returns ``(retry_successes, still_failing, interrupted)``. A Ctrl-C in the pause or the pass
    reports itself, so a watch stops on it as it would on one in the first pass.

    Failures execute_process already flagged as permanent (see failures.is_permanent_failure) skip
    the pass entirely, and the delay before it: nothing about waiting and asking again fixes a
    rejected credential, and doing so anyway would double the batch's wall-clock time and outbound
    requests for a photo that cannot succeed. A Ctrl-C during the pre-retry pause is treated the
    same as one mid-pass: nothing in the retryable set was attempted, so it all stays pending for
    the summary.
    """
    permanent = [path for path in pending if path in ctx.permanently_failed]
    retryable = [path for path in pending if path not in ctx.permanently_failed]
    for path in permanent:
        # Already classified and counted in execute_process; this only settles the progress
        # bar, which otherwise waits for a retry pass these will never enter.
        if ctx.progress is not None:
            ctx.progress(path, False)  # noqa: FBT003 - progress callback's own signature

    if not retryable:
        return 0, permanent, False

    if _RETRY_PASS_DELAY_SECONDS > 0:
        logger.info("pausing_before_retry_pass", seconds=_RETRY_PASS_DELAY_SECONDS)
        try:
            time.sleep(_RETRY_PASS_DELAY_SECONDS)
        except KeyboardInterrupt:
            logger.warning("batch_interrupted_by_user", remaining=len(retryable))
            return 0, retryable + permanent, True

    retry_successes, still_failing_from_retry, interrupted = _run_pass(
        retryable,
        ctx,
        retry=True,
        et=et,
        workers=workers,
    )
    return retry_successes, still_failing_from_retry + permanent, interrupted


def _log_totals(totals: BatchTotals, *, workers: int) -> None:
    """
    Report one finished batch: the tally always, then whatever else the run has to say.

    The conditional lines exist because a summary file is optional and a console is not: a strict
    vocabulary that discarded half the keywords, a photo whose text needs a second look, and a photo
    that never got written are all things a user has to learn without opening a report.
    """
    logger.info(
        "processing_summary",
        total_files=totals.total_files,
        successful=totals.success,
        failed=len(totals.failed_files),
        initial_failures=totals.initial_failures,
        retry_successes=totals.retry_successes,
        input_tokens=totals.input_tokens,
        output_tokens=totals.output_tokens,
        total_tokens=totals.total_tokens,
        inference_calls=totals.inference_calls,
        inference_seconds=totals.inference_seconds,
        cache_hits=totals.cache_hits,
        dry_run=totals.dry_run,
        workers=workers,
    )
    if totals.vocabulary_mapped or totals.vocabulary_dropped:
        logger.info(
            "vocabulary_summary",
            mapped=totals.vocabulary_mapped,
            dropped_terms=len(totals.vocabulary_dropped),
            dropped=totals.vocabulary_dropped,
        )
    if totals.language_repairs:
        logger.info("language_repairs", calls=totals.language_repairs)
    if totals.rests_taken:
        logger.info(
            "pacing_summary",
            rests=totals.rests_taken,
            seconds=totals.rested_seconds,
        )
    if totals.flagged_files:
        logger.warning(
            "files_flagged_for_review",
            count=len(totals.flagged_files),
            files=totals.flagged_files,
        )
    if totals.failed_files:
        logger.error("files_failed_after_retry", files=totals.failed_files)


@dataclass(slots=True)
class _PassResults:
    """What the passes over one batch came to, before the totals are added up."""

    success: int
    # The photos the first pass failed, which the retry pass took on.
    pending: list[Path]
    retry_successes: int
    still_failing: list[Path]
    # Session-mode write failures, which never enter the retry pass.
    unrecoverable: list[Path]
    interrupted: bool


def _run_all_passes(image_files: list[Path], ctx: _BatchContext, *, workers: int) -> _PassResults:
    """
    Run the first pass (by session, when there is a plan) and then the retry pass.

    One ExifToolHelper serves the whole batch on one worker. With more, each worker thread keeps one
    of its own for the pass (see :class:`_WorkerHelperPool`), since pyexiftool's -stay_open pipe is
    not safe to share across threads.
    """
    with managed_helper(None) if workers <= 1 else _no_helper() as et:
        unrecoverable: list[Path] = []
        if ctx.session_plan is not None:
            outcome = _run_session_passes(image_files, ctx, et=et, workers=workers)
            success, pending, interrupted = (
                outcome.successes,
                outcome.retryable,
                outcome.interrupted,
            )
            unrecoverable = outcome.final_failures
        else:
            success, pending, interrupted = _run_pass(
                image_files,
                ctx,
                retry=False,
                et=et,
                workers=workers,
            )
        if interrupted:
            # Don't retry after the user asked us to stop. Mark everything that was still pending
            # as failed so the summary file reflects reality.
            return _PassResults(success, pending, 0, pending, unrecoverable, interrupted=True)
        retry_successes, still_failing, interrupted = _run_retry_phase(
            pending,
            ctx,
            et=et,
            workers=workers,
        )
    return _PassResults(
        success,
        pending,
        retry_successes,
        still_failing,
        unrecoverable,
        interrupted=interrupted,
    )


def _rests_since(
    pacer: Pacer | None,
    seconds_before: float,
    count_before: int,
) -> tuple[float, int]:
    """
    Return the seconds rested and the rests taken since the batch started.

    A watch shares its pacer across batches, so a batch reports only the rests it took.
    """
    if pacer is None:
        return 0.0, 0
    return round(pacer.rested_seconds - seconds_before, 1), pacer.rests_taken - count_before


def run_batch(  # noqa: PLR0913 - public entry point; each kwarg is a distinct caller knob.
    image_files: list[Path],
    agent: Agent[None, GeneratedMetadata],
    options: ProcessingOptions,
    *,
    on_success: OnSuccess | None = None,
    user_prompt: str = DEFAULT_USER_PROMPT,
    workers: int = 1,
    progress: ProgressCallback | None = None,
    on_complete: OnComplete | None = None,
    cache: InferenceCache | None = None,
    on_image_result: OnImageResult | None = None,
    session_plan: SessionPlan | None = None,
    journal: UndoJournal | None = None,
    pacer: Pacer | None = None,
    agent_factory: Callable[[], Agent[None, GeneratedMetadata]] | None = None,
) -> BatchTotals:
    """
    Run the initial pass plus a single retry pass and return summary totals.

    With *workers* above 1, pass *agent_factory* too (a callable that builds a fresh agent):
    each worker thread then gets an agent with its own HTTP connections. Without it every thread
    shares *agent*, and its connection pool fails across their event loops.

    When workers == 1 a single ExifToolHelper is opened for the whole batch so every metadata read
    and write reuses one long-running exiftool subprocess. When workers > 1 the tasks run on a
    ThreadPoolExecutor and each worker thread reuses one helper of its own for the pass
    (pyexiftool's -stay_open pipe is not safe to share across threads).

    The optional *on_success* callback fires once per image that completes successfully (whether on
    the first pass or after a retry). It receives the image path. The CLI uses this to append
    filenames to a skip list as work progresses, so a killed run can be resumed without redoing
    finished photos. Dry runs never fire it: nothing was written, so nothing may be recorded as
    done.

    The optional *progress* callback fires once per image when the pipeline is finally done with it:
    on first-pass success, on a permanent first-pass failure (which skips the retry), on retry-pass
    success or failure, or, in session mode, at the write. Other first-pass failures are silent
    because they are still pending retry, so the bar reaches 100% without overshooting on flaky
    files. Photos an interrupt left untouched never tick.

    With a *pacer*, the run rests between work windows instead of tagging flat out, so it stays
    inside the machine's power and heat budget (see :mod:`photo_tagger.pacing`). Rests happen at
    photo boundaries only, and ``rested_seconds`` in the totals says how much time they cost.

    With a *session_plan*, the batch is processed one shoot at a time: every photo in a session is
    analyzed first, the session's keywords are harmonized (see
    :mod:`photo_tagger.vocabulary.sessions`), and only then is anything written. Progress and the
    *on_success* callback still fire once per photo, the latter after its write rather than after
    its analysis.

    Raises:
        BatchError: when any photo failed, or Ctrl-C interrupted the batch. It carries the totals,
            which *on_complete* has already received.
    """
    usage = _UsageAccumulator()
    successful_files: list[Path] = []
    # A watch shares its pacer across batches, so this batch reports only the rests it took.
    rested_before = pacer.rested_seconds if pacer is not None else 0.0
    rests_before = pacer.rests_taken if pacer is not None else 0

    def _record_success(path: Path) -> None:
        successful_files.append(path)
        # A dry run writes no metadata, so the caller's callback must not fire: the CLI wires it
        # to the --append-to-skip-file appender, and recording previewed photos there would make
        # a later real run silently skip them.
        if on_success is not None and not options.dry_run:
            on_success(path)

    ctx = _BatchContext(
        agent=agent,
        options=options,
        user_prompt=user_prompt,
        usage=usage,
        cache=cache,
        on_success=_record_success,
        on_image_result=on_image_result,
        progress=progress,
        session_plan=session_plan,
        journal=journal,
        pacer=pacer,
        agent_factory=agent_factory,
    )

    try:
        passes = _run_all_passes(image_files, ctx, workers=workers)
    finally:
        ctx.close_thread_agents()
        # Waiting for the next batch of a watch is not work.
        if pacer is not None:
            pacer.pause()

    rested_seconds, rests_taken = _rests_since(pacer, rested_before, rests_before)
    # Session-mode write failures never entered the retry pass, so fold them in here.
    still_failing = passes.still_failing + passes.unrecoverable
    totals = BatchTotals(
        total_files=len(image_files),
        success=passes.success + passes.retry_successes,
        initial_failures=len(passes.pending) + len(passes.unrecoverable),
        retry_successes=passes.retry_successes,
        failed_files=[str(path) for path in still_failing],
        successful_files=[str(path) for path in successful_files],
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        inference_seconds=round(usage.inference_seconds, 3),
        inference_calls=usage.inference_calls,
        cache_hits=usage.cache_hits,
        workers=workers,
        dry_run=options.dry_run,
        failure_kinds=dict(usage.failure_kinds),
        failure_types=dict(usage.failure_types),
        vocabulary_mapped=usage.vocabulary_mapped,
        vocabulary_dropped=dict(usage.vocabulary_dropped),
        flagged_files=sorted(str(path) for path in usage.flagged_for_review),
        language_repairs=usage.language_repairs,
        rested_seconds=rested_seconds,
        rests_taken=rests_taken,
        interrupted=passes.interrupted,
    )

    _log_totals(totals, workers=workers)

    if on_complete is not None:
        try:
            on_complete(totals)
        except Exception as exc:  # noqa: BLE001 - summary writers must not abort the run.
            logger.exception("on_complete_callback_failed", error=str(exc))

    # An interrupted batch is an error even when every photo got done, so a watch stops on it.
    if totals.interrupted or totals.success < len(image_files):
        raise BatchError(totals)
    return totals
