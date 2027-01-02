"""
Get the answer for one photo: replay it from the cache or ask the model, and repair mixed scripts.

The pixels stay behind the :class:`PixelSource` seam: this module asks a source for its bytes, its
path, and its kind, and never knows whether they come from a photo or a video.
"""

import threading
from dataclasses import dataclass, replace

from loguru import logger
lazy from pydantic_ai import Agent, BinaryContent

from photo_tagger.ai import (
    analyze_image_with_ai,
    client_of_agent,
    partial_usage_from,
    requests_per_photo,
)
from photo_tagger.cache import InferenceCache, safe_cache_get, safe_cache_put
from photo_tagger.keywords import cap_keywords, limit_keyword_depth
from photo_tagger.language_repair import RepairStatus, repair_mixed_script, repair_replay
from photo_tagger.providers import sent_api_key
from photo_tagger.script_guard import find_in_result
lazy from photo_tagger.models import GeneratedMetadata, InferenceResult
lazy from photo_tagger.pipeline.types import AnalysisCallbacks, AnalysisConfig, PixelSource


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    """One photo's question to the model: every step that gets its answer takes this one value."""

    source: PixelSource
    agent: Agent[None, GeneratedMetadata]
    config: AnalysisConfig
    prompt: str
    callbacks: AnalysisCallbacks

    @property
    def file_name(self) -> str:
        """The name the log lines give the photo: the file its pixels come from."""
        return self.source.path.name


@dataclass(frozen=True, slots=True)
class CacheSlot:
    """Where a photo's answer is kept: the run's cache, and the key of the photo's pixels."""

    cache: InferenceCache
    key: str


@dataclass(frozen=True, slots=True)
class Resolution:
    """
    A photo's answer, and where it came from.

    ``replayed`` says the cache held an answer for these pixels; ``from_cache`` that it settled the
    photo with no model call (a replay the repair had to redo is not one); ``repaired`` that a
    mixed-script answer was asked again. Named fields, where a 4-tuple of booleans was easy to
    unpack in the wrong order.
    """

    inference: InferenceResult
    from_cache: bool = False
    replayed: bool = False
    repaired: bool = False


def _invoke_model(
    request: AnswerRequest,
    jpeg_bytes: BinaryContent | tuple[BinaryContent, ...],
    prompt: str,
) -> InferenceResult:
    """Run one inference on prepared bytes, reporting both completed and failed retry usage."""
    config, callbacks = request.config, request.callbacks
    try:
        inference = analyze_image_with_ai(
            image_bytes=jpeg_bytes,
            agent=request.agent,
            user_prompt=prompt,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout_seconds=config.timeout_seconds,
            frequency_penalty=config.frequency_penalty,
            thinking=config.thinking,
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


def apply_vocabulary_and_cap(
    raw_keywords: list[str],
    config: AnalysisConfig,
    *,
    file_name: str,
    log: bool = True,
) -> tuple[list[str], int, list[str], list[str]]:
    """
    Snap *raw_keywords* to the vocabulary, enforce max_new, and cut chains to max_keyword_depth.

    The vocabulary runs before the cap so the cap counts keywords that will actually be written: in
    strict mode it would otherwise be spent on terms about to be dropped. Returns the keywords,
    how many were rewritten, the ones strict mode dropped, and the ones no term matched.
    """
    keywords = list(raw_keywords)
    mapped = 0
    dropped: list[str] = []
    unmatched: list[str] = []
    if config.vocabulary:
        snapped = config.vocabulary.snap(keywords, strict=config.vocabulary_strict)
        keywords = snapped.keywords
        mapped = len(snapped.mapped)
        dropped = list(snapped.dropped)
        unmatched = list(snapped.unmatched)
        if log and (snapped.mapped or snapped.dropped):
            logger.info(
                "vocabulary_applied",
                file=file_name,
                mapped=snapped.mapped,
                dropped=snapped.dropped,
            )
    kept = cap_keywords(keywords, config.max_new_keywords)
    if log and len(kept) < len(keywords):
        logger.info("trimming_ai_keywords", returned=len(keywords), cap=config.max_new_keywords)
    # After the cap, so the cap still counts what the model said: a chain that turns into flat
    # keywords at depth 1 does not crowd the other keywords out.
    keywords = limit_keyword_depth(kept, config.max_keyword_depth)
    return keywords, mapped, dropped, unmatched


def as_written(
    inference: InferenceResult,
    config: AnalysisConfig,
    file_name: str,
) -> InferenceResult:
    """Return *inference* with only the keywords the vocabulary and the cap will keep."""
    kept, _mapped, _dropped, _unmatched = apply_vocabulary_and_cap(
        inference.keywords,
        config,
        file_name=file_name,
        log=False,
    )
    # dataclasses.replace returns the class it is given.
    return replace(inference, keywords=kept)  # NOSONAR


def _mixes_as_written(request: AnswerRequest, inference: InferenceResult) -> bool:
    """
    Say whether what will be written mixes writing systems.

    A foreign keyword that --vocabulary-strict or --max-keywords drops later still cost a repair
    call and flagged the photo, though nothing foreign reached the file.
    """
    written = as_written(inference, request.config, request.file_name)
    return find_in_result(written) is not None


_ONE_IMAGE = "if the model takes one image per request, use --video-layout sheet"


def _ask_model(request: AnswerRequest) -> tuple[InferenceResult, bool]:
    """Load the source's bytes, call the model, and repair mixed writing systems when enabled."""
    source, config = request.source, request.config
    jpeg_bytes = source.load()
    try:
        inference = _invoke_model(request, jpeg_bytes, request.prompt)
    except Exception:
        if source.media == "video" and config.video_layout == "frames":
            # Some backends take one image per request and fail on several in their own words.
            logger.warning("video_frames_request_failed", file=request.file_name, hint=_ONE_IMAGE)
        raise
    if not config.repair_language or not _mixes_as_written(request, inference):
        return inference, False
    result, status = repair_mixed_script(
        inference,
        lambda prompt: _invoke_model(request, jpeg_bytes, prompt),
        output_language=config.output_language,
        file_name=request.file_name,
        as_written=lambda answer: as_written(answer, config, request.file_name),
        api_key=sent_api_key(client_of_agent(request.agent)),
        media=source.media,
    )
    if status.answered and request.callbacks.on_repair is not None:
        request.callbacks.on_repair()
    return result, status.answered


def _repair_cached_result(
    request: AnswerRequest,
    slot: CacheSlot,
    cached: InferenceResult,
) -> tuple[InferenceResult, bool]:
    """Repair a replayed mixed-script answer when enabled and update the cache if fixed."""
    config, file_name = request.config, request.file_name
    if not config.repair_language or not _mixes_as_written(request, cached):
        return cached, False
    if _repair_tried(slot):
        # An earlier run asked and got a mixed answer back: the photo shows that text.
        logger.info("foreign_script_repair_skipped", file=file_name, reason="tried_before")
        return cached, False
    try:
        jpeg_bytes = request.source.load()
    except Exception as exc:  # noqa: BLE001 - a failed repair keeps the cached answer.
        # The cached answer is still good; losing it to a decoder hiccup would fail a tagged photo.
        logger.warning("foreign_script_repair_failed", file=file_name, error=str(exc))
        return cached, False
    result, status = repair_replay(
        cached,
        lambda prompt: _invoke_model(request, jpeg_bytes, prompt),
        output_language=config.output_language,
        file_name=file_name,
        as_written=lambda answer: as_written(answer, config, file_name),
        api_key=sent_api_key(client_of_agent(request.agent)),
        media=request.source.media,
    )
    if status.answered and request.callbacks.on_repair is not None:
        request.callbacks.on_repair()
    if status is RepairStatus.FIXED:
        safe_cache_put(slot.cache, slot.key, result, file_name=file_name)
    elif status is RepairStatus.MIXED_AGAIN:
        _mark_repair_tried(slot, file_name=file_name)
    return result, status.answered


def _repair_tried(slot: CacheSlot) -> bool:
    """Say whether the cache holds a failed repair for the answer; a read error says no."""
    try:
        return slot.cache.repair_tried(slot.key)
    except Exception:  # noqa: BLE001 - sqlite errors must not abort the photo.
        return False


def _mark_repair_tried(slot: CacheSlot, *, file_name: str) -> None:
    """Flag the cached answer as repaired once already, best-effort."""
    try:
        slot.cache.mark_repair_tried(slot.key)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the photo.
        logger.warning("inference_cache_put_failed", file=file_name, error=str(exc))


def _replay_cached(request: AnswerRequest, slot: CacheSlot) -> Resolution | None:
    """
    Replay the answer the cache holds, or return None on a miss.

    An answer that mixes writing systems is repaired first.
    """
    cached = safe_cache_get(slot.cache, slot.key, file_name=request.file_name)
    if cached is None:
        return None
    logger.info("cache_hit", file=request.file_name)
    result, repaired = _repair_cached_result(request, slot, cached)
    # Only an answer the cache settled is a hit: a repaired one paid for a model call, and counting
    # it as both made the summary's hits and calls add up to more than the photos.
    if not repaired and request.callbacks.on_cache_hit is not None:
        request.callbacks.on_cache_hit()
    return Resolution(result, from_cache=not repaired, replayed=True, repaired=repaired)


def _ask_and_cache(request: AnswerRequest, slot: CacheSlot) -> Resolution:
    """
    Ask the model and cache its answer, flagged when its repair came back mixed again.

    A repair that fixed the answer leaves one script; one that answered and still mixes is the
    MIXED_AGAIN case, and a rerun must not pay to ask the same question once more.
    """
    inference, repaired = _ask_model(request)
    tried = repaired and _mixes_as_written(request, inference)
    safe_cache_put(slot.cache, slot.key, inference, file_name=request.file_name, repair_tried=tried)
    return Resolution(inference, repaired=repaired)


def _replay_or_ask(request: AnswerRequest, slot: CacheSlot) -> Resolution:
    """Replay the cached answer, or pay for a model call on a miss."""
    return _replay_cached(request, slot) or _ask_and_cache(request, slot)


def _resolve_in_turn(
    request: AnswerRequest,
    slot: CacheSlot,
    inflight: tuple[dict[str, threading.Event], threading.Lock],
) -> Resolution:
    """
    Let one worker at a time resolve these pixels: the first one leads, the others wait for it.

    Every cache lookup of a run goes through here, a hit included: a replay may pay for a repair,
    and two workers replaying one mixed-script answer (a RAW+JPEG pair) each paid for their own.
    """
    inflight_map, inflight_lock = inflight
    while True:
        with inflight_lock:
            leader_event = inflight_map.get(slot.key)
            if leader_event is None:
                inflight_map[slot.key] = threading.Event()
        if leader_event is None:
            return _lead_inference(request, slot, inflight)
        # Another worker is already on these pixels. When it is done, lead in turn: its answer is in
        # the cache by then. If it failed, one waiter at a time asks again, so a rate limit that
        # failed the leader does not get one call from every waiter at once.
        if not leader_event.wait(timeout=_leader_wait_seconds(request.config)):
            break
    # The leader hangs past every request it may make: replay or pay our own call rather than wait
    # on, and cache it like a leader would, so the next photo with these pixels need not pay again.
    return _replay_or_ask(request, slot)


def _leader_wait_seconds(config: AnalysisConfig) -> float:
    """Bound a wait by every request a leader may make, a repair included, plus image prep."""
    repairs = 2 if config.repair_language else 1
    requests = requests_per_photo(config.retries) * repairs
    return config.timeout_seconds * requests + 30.0


def _lead_inference(
    request: AnswerRequest,
    slot: CacheSlot,
    inflight: tuple[dict[str, threading.Event], threading.Lock],
) -> Resolution:
    """Replay or ask for the pixels this worker now leads, then wake the workers waiting on them."""
    inflight_map, inflight_lock = inflight
    try:
        return _replay_or_ask(request, slot)
    finally:
        # Wake the waiters whether we succeeded or raised; they re-check the cache either way.
        with inflight_lock:
            our_event = inflight_map.pop(slot.key, None)
        if our_event is not None:
            our_event.set()


def resolve_answer(
    request: AnswerRequest,
    slot: CacheSlot | None,
    inflight: tuple[dict[str, threading.Event], threading.Lock] | None,
) -> Resolution:
    """
    Resolve the answer to *request* and where it came from (see :class:`Resolution`).

    Coordinates cache lookups in *slot* (None without a cache), optional concurrent deduplication
    per key (*inflight*), cache refresh bypasses, and mixed-script repair before caching.

    Cache I/O failures are logged at warning level but never raised: a broken SQLite file or full
    disk degrades the run to "no cache" without aborting photos the model would otherwise process.
    """
    if slot is None:
        inference, repaired = _ask_model(request)
        return Resolution(inference, repaired=repaired)
    if request.config.bypass_cache_read:
        return _ask_and_cache(request, slot)
    if inflight is None:
        return _replay_or_ask(request, slot)
    return _resolve_in_turn(request, slot, inflight)
