"""
Analyze one photo or video: its prompt, the model call, the cache, the repair, and the vocabulary.

A video goes the same way as a photo: only what the model sees (a contact sheet), its cache key, and
the line that opens its prompt differ, behind the :class:`PixelSource` seam.
"""

import threading
from dataclasses import dataclass, field, replace
from typing import Any
lazy from pathlib import Path

from loguru import logger
lazy from pydantic_ai import Agent, BinaryContent

from photo_tagger.ai import (
    analyze_image_with_ai,
    client_of_agent,
    partial_usage_from,
    requests_per_photo,
)
from photo_tagger.cache import (
    InferenceCache,
    KnownSheet,
    content_cache_key,
    safe_cache_get,
    safe_cache_put,
    video_cache_key,
)
from photo_tagger.config import MediaKind, is_video
from photo_tagger.image_io import decodes, prepare_image_for_agent
from photo_tagger.keywords import limit_keyword_depth
from photo_tagger.language_repair import RepairStatus, repair_mixed_script, repair_replay
from photo_tagger.metadata import (
    ImageContext,
    managed_helper,
    read_content_hash,
    read_image_context,
)
from photo_tagger.metadata.exiftool_io import ExifToolLike, target_lock
from photo_tagger.pipeline.types import (
    AnalysisCallbacks,
    AnalysisConfig,
    PhotoAnalysis,
    PixelSource,
)
from photo_tagger.prompt_context import build_contextual_prompt, prompt_with_hint, video_preface
from photo_tagger.providers import sent_api_key
from photo_tagger.script_guard import find_in_result
from photo_tagger.vocabulary import prompt_with_vocabulary
lazy from photo_tagger.models import GeneratedMetadata, InferenceResult
lazy from photo_tagger.video.prepare import PreparedVideo, SheetSettings


# A dataclass reads the types of its fields as it is built. Behind an alias, a lazy import stays
# lazy, so a photo run does not load the video modules, and numpy with them.
type _PreparedVideo = PreparedVideo


def _invoke_model(
    agent: Agent[None, GeneratedMetadata],
    jpeg_bytes: BinaryContent | tuple[BinaryContent, ...],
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
    kept, _mapped, _dropped, _unmatched = _apply_vocabulary_and_cap(
        inference.keywords,
        config,
        file_name=file_name,
        log=False,
    )
    # dataclasses.replace returns the class it is given.
    return replace(inference, keywords=kept)  # NOSONAR


def _mixes_as_written(inference: InferenceResult, config: AnalysisConfig, file_name: str) -> bool:
    """
    Say whether what will be written mixes writing systems.

    A foreign keyword that --vocabulary-strict or --max-keywords drops later still cost a repair
    call and flagged the photo, though nothing foreign reached the file.
    """
    return find_in_result(_as_written(inference, config, file_name)) is not None


def _load_pixels(image_path: Path, config: AnalysisConfig) -> BinaryContent:
    """
    Load the image the model sees, while no worker of this run writes into the file.

    The JPEG of a RAW+JPEG pair is read by the RAW's worker too, and the JPEG's own worker may be
    embedding its metadata at that moment: ExifTool rewrites the file in place, and a read halfway
    through gets a broken image.
    """
    with target_lock(image_path):
        return prepare_image_for_agent(
            image_path,
            jpg_quality=config.jpeg_quality,
            max_size=config.jpeg_dimensions,
        )


_ONE_IMAGE = "if the model takes one image per request, use --video-layout sheet"


def _run_model_for_photo(
    source: PixelSource,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    contextual_prompt: str,
    callbacks: AnalysisCallbacks,
) -> tuple[InferenceResult, bool]:
    """Load the source's bytes, call the model, and repair mixed writing systems when enabled."""
    jpeg_bytes = source.load()
    try:
        inference = _invoke_model(agent, jpeg_bytes, contextual_prompt, config, callbacks)
    except Exception:
        if source.media == "video" and config.video_layout == "frames":
            # Some backends take one image per request and fail on several in their own words.
            logger.warning("video_frames_request_failed", file=source.path.name, hint=_ONE_IMAGE)
        raise
    if not config.repair_language or not _mixes_as_written(inference, config, source.path.name):
        return inference, False
    result, status = repair_mixed_script(
        inference,
        lambda prompt: _invoke_model(agent, jpeg_bytes, prompt, config, callbacks),
        output_language=config.output_language,
        file_name=source.path.name,
        as_written=lambda answer: _as_written(answer, config, source.path.name),
        api_key=sent_api_key(client_of_agent(agent)),
        media=source.media,
    )
    if status.answered and callbacks.on_repair is not None:
        callbacks.on_repair()
    return result, status.answered


def _repair_cached_result(  # noqa: PLR0913 - cache replay repair needs path and cache context.
    source: PixelSource,
    cached: InferenceResult,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    cache: InferenceCache,
    content_key: str,
    callbacks: AnalysisCallbacks,
) -> tuple[InferenceResult, bool]:
    """Repair a replayed mixed-script answer when enabled and update the cache if fixed."""
    if not config.repair_language or not _mixes_as_written(cached, config, source.path.name):
        return cached, False
    if _repair_tried(cache, content_key):
        # An earlier run asked and got a mixed answer back: the photo shows that text.
        logger.info("foreign_script_repair_skipped", file=source.path.name, reason="tried_before")
        return cached, False
    try:
        jpeg_bytes = source.load()
    except Exception as exc:  # noqa: BLE001 - a failed repair keeps the cached answer.
        # The cached answer is still good; losing it to a decoder hiccup would fail a tagged photo.
        logger.warning("foreign_script_repair_failed", file=source.path.name, error=str(exc))
        return cached, False
    result, status = repair_replay(
        cached,
        lambda prompt: _invoke_model(agent, jpeg_bytes, prompt, config, callbacks),
        output_language=config.output_language,
        file_name=source.path.name,
        as_written=lambda answer: _as_written(answer, config, source.path.name),
        api_key=sent_api_key(client_of_agent(agent)),
        media=source.media,
    )
    if status.answered and callbacks.on_repair is not None:
        callbacks.on_repair()
    if status is RepairStatus.FIXED:
        safe_cache_put(cache, content_key, result, file_name=source.path.name)
    elif status is RepairStatus.MIXED_AGAIN:
        _mark_repair_tried(cache, content_key, file_name=source.path.name)
    return result, status.answered


def _cache_answer(  # noqa: PLR0913 - the cache row and what decides its repair flag.
    cache: InferenceCache,
    content_key: str,
    inference: InferenceResult,
    *,
    repaired: bool,
    config: AnalysisConfig,
    path: Path,
) -> None:
    """
    Cache a fresh answer, flagged when its repair came back mixed again.

    A repair that fixed the answer leaves one script; one that answered and still mixes is the
    MIXED_AGAIN case, and a rerun must not pay to ask the same question once more.
    """
    tried = repaired and _mixes_as_written(inference, config, path.name)
    safe_cache_put(cache, content_key, inference, file_name=path.name, repair_tried=tried)


def _repair_tried(cache: InferenceCache, content_key: str) -> bool:
    """Say whether the cache holds a failed repair for *content_key*; a read error says no."""
    try:
        return cache.repair_tried(content_key)
    except Exception:  # noqa: BLE001 - sqlite errors must not abort the photo.
        return False


def _mark_repair_tried(cache: InferenceCache, content_key: str, *, file_name: str) -> None:
    """Flag the cached answer for *content_key* as repaired once already, best-effort."""
    try:
        cache.mark_repair_tried(content_key)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the photo.
        logger.warning("inference_cache_put_failed", file=file_name, error=str(exc))


@dataclass(frozen=True, slots=True)
class _Resolution:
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


def _replay(  # noqa: PLR0913 - the cached answer and what a repair of it needs.
    source: PixelSource,
    cached: InferenceResult,
    *,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    cache: InferenceCache,
    content_key: str,
    callbacks: AnalysisCallbacks,
) -> _Resolution:
    """Replay a cached answer, repairing it first when it mixes writing systems."""
    logger.info("cache_hit", file=source.path.name)
    result, repaired = _repair_cached_result(
        source,
        cached,
        agent,
        config,
        cache=cache,
        content_key=content_key,
        callbacks=callbacks,
    )
    # Only an answer the cache settled is a hit: a repaired one paid for a model call, and counting
    # it as both made the summary's hits and calls add up to more than the photos.
    if not repaired and callbacks.on_cache_hit is not None:
        callbacks.on_cache_hit()
    return _Resolution(result, from_cache=not repaired, replayed=True, repaired=repaired)


def _replay_cached(  # noqa: PLR0913 - the lookup and what a replay of it needs.
    source: PixelSource,
    *,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    cache: InferenceCache,
    content_key: str,
    callbacks: AnalysisCallbacks,
) -> _Resolution | None:
    """Replay the answer the cache holds for *content_key*, or return None on a miss."""
    cached = safe_cache_get(cache, content_key, file_name=source.path.name)
    if cached is None:
        return None
    return _replay(
        source,
        cached,
        agent=agent,
        config=config,
        cache=cache,
        content_key=content_key,
        callbacks=callbacks,
    )


def _resolve_inflight_miss(  # noqa: PLR0913 - coordinates leader/follower cache deduplication.
    source: PixelSource,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    contextual_prompt: str,
    cache: InferenceCache,
    content_key: str,
    inflight: tuple[dict[str, threading.Event], threading.Lock],
    callbacks: AnalysisCallbacks,
) -> _Resolution:
    """Coordinate concurrent workers hashing to the same pixels so only one calls the model."""
    inflight_map, inflight_lock = inflight
    while True:
        with inflight_lock:
            leader_event = inflight_map.get(content_key)
            if leader_event is None:
                inflight_map[content_key] = threading.Event()
        if leader_event is None:
            return _lead_inference(
                source,
                agent,
                config,
                contextual_prompt=contextual_prompt,
                cache=cache,
                content_key=content_key,
                inflight=inflight,
                callbacks=callbacks,
            )
        # Another worker is already inferring these pixels; wait and replay its cached result.
        finished = leader_event.wait(timeout=_leader_wait_seconds(config))
        # As any cache hit: a leader whose repair failed cached its mixed-script answer.
        hit = _replay_cached(
            source,
            agent=agent,
            config=config,
            cache=cache,
            content_key=content_key,
            callbacks=callbacks,
        )
        if hit is not None:
            return hit
        if not finished:
            break
        # The leader failed or could not cache: elect a new one among the waiters, so a rate
        # limit that failed the leader does not get one call from every waiter at once.
    # The leader hangs past every request it may make: pay our own call rather than wait on, and
    # cache it like a leader would, so the next photo with these pixels need not pay again.
    inference, repaired = _run_model_for_photo(
        source,
        agent,
        config,
        contextual_prompt,
        callbacks,
    )
    _cache_answer(cache, content_key, inference, repaired=repaired, config=config, path=source.path)
    return _Resolution(inference, repaired=repaired)


def _leader_wait_seconds(config: AnalysisConfig) -> float:
    """Bound a wait by every request a leader may make, a repair included, plus image prep."""
    repairs = 2 if config.repair_language else 1
    requests = requests_per_photo(config.retries) * repairs
    return config.timeout_seconds * requests + 30.0


def _lead_inference(  # noqa: PLR0913 - the leader's call and the entry its waiters watch.
    source: PixelSource,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    contextual_prompt: str,
    cache: InferenceCache,
    content_key: str,
    inflight: tuple[dict[str, threading.Event], threading.Lock],
    callbacks: AnalysisCallbacks,
) -> _Resolution:
    """Call the model for pixels this worker now leads, then wake the workers waiting on them."""
    inflight_map, inflight_lock = inflight
    try:
        # A leader that finished between our cache miss and the lock left no entry to wait on, but
        # its answer: a second look saves paying for the same pixels twice.
        hit = _replay_cached(
            source,
            agent=agent,
            config=config,
            cache=cache,
            content_key=content_key,
            callbacks=callbacks,
        )
        if hit is not None:
            return hit
        inference, repaired = _run_model_for_photo(
            source,
            agent,
            config,
            contextual_prompt,
            callbacks,
        )
        _cache_answer(
            cache,
            content_key,
            inference,
            repaired=repaired,
            config=config,
            path=source.path,
        )
        return _Resolution(inference, repaired=repaired)
    finally:
        # Wake the waiters whether we succeeded or raised; they re-check the cache either way.
        with inflight_lock:
            our_event = inflight_map.pop(content_key, None)
        if our_event is not None:
            our_event.set()


def _resolve_photo_inference(  # noqa: PLR0913 - coordinates cache and inflight dedup and callbacks.
    source: PixelSource,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    contextual_prompt: str,
    cache: InferenceCache | None,
    content_key: str | None,
    inflight: tuple[dict[str, threading.Event], threading.Lock] | None,
    callbacks: AnalysisCallbacks,
) -> _Resolution:
    """
    Resolve the answer for *source* and where it came from (see :class:`_Resolution`).

    Coordinates cache lookups, optional per-content-key concurrent deduplication (*inflight*), cache
    refresh bypasses, and mixed-script repair before caching.

    Cache I/O failures are logged at warning level but never raised: a broken SQLite file or full
    disk degrades the run to "no cache" without aborting photos the model would otherwise process.
    """
    if cache is None or content_key is None or config.bypass_cache_all:
        inference, repaired = _run_model_for_photo(
            source,
            agent,
            config,
            contextual_prompt,
            callbacks,
        )
        return _Resolution(inference, repaired=repaired)

    if not config.bypass_cache_read:
        hit = _replay_cached(
            source,
            agent=agent,
            config=config,
            cache=cache,
            content_key=content_key,
            callbacks=callbacks,
        )
        if hit is not None:
            return hit
        if inflight is not None:
            return _resolve_inflight_miss(
                source,
                agent,
                config,
                contextual_prompt=contextual_prompt,
                cache=cache,
                content_key=content_key,
                inflight=inflight,
                callbacks=callbacks,
            )

    inference, repaired = _run_model_for_photo(
        source,
        agent,
        config,
        contextual_prompt,
        callbacks,
    )
    _cache_answer(cache, content_key, inference, repaired=repaired, config=config, path=source.path)
    return _Resolution(inference, repaired=repaired)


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
    if config.max_new_keywords is not None and len(keywords) > config.max_new_keywords:
        if log:
            logger.info(
                "trimming_ai_keywords",
                returned=len(keywords),
                cap=config.max_new_keywords,
            )
        keywords = keywords[: config.max_new_keywords]
    # After the cap, so the cap still counts what the model said: a chain that turns into flat
    # keywords at depth 1 does not crowd the other keywords out.
    keywords = limit_keyword_depth(keywords, config.max_keyword_depth)
    return keywords, mapped, dropped, unmatched


def _usable_stand_in(
    image_path: Path,
    stand_in: Path | None,
    config: AnalysisConfig,
) -> Path | None:
    """
    Return *stand_in* when it decodes, else None: the RAW is then analyzed from its own pixels.

    Under the write lock, as every read of a stand-in's pixels (see _load_pixels).
    """
    if stand_in is None:
        return None
    with target_lock(stand_in):
        if decodes(stand_in, config.jpeg_dimensions):
            return stand_in
    logger.warning("pair_jpeg_unusable", file=image_path.name, jpeg=stand_in.name)
    return None


@dataclass(slots=True)
class _PhotoPixels:
    """
    A photo's pixels as the model sees them, or those of the JPEG that stands in for its RAW.

    The bytes are prepared on the first :meth:`load` and kept: a repair asks for them again.
    """

    image_path: Path
    stand_in: Path | None
    config: AnalysisConfig
    _loaded: BinaryContent | None = field(default=None, init=False)

    @property
    def path(self) -> Path:
        """The stand-in, when there is one, else the photo."""
        return self.stand_in or self.image_path

    @property
    def media(self) -> MediaKind:
        """A photo, which the repair prompt names as such."""
        return "photo"

    @property
    def reads_content_hash(self) -> bool:
        """The photo's own read carries its hash; a stand-in's is read apart (see cache_key)."""
        return self.stand_in is None

    def cache_key(self, context: ImageContext, *, et: ExifToolLike) -> str | None:
        """Return the cache key of the pixels the model sees: the stand-in's, when there is one."""
        if self.stand_in is None:
            return content_cache_key(self.image_path, context.content_hash)
        # The stand-in's own worker may be writing it (see _load_pixels).
        with target_lock(self.stand_in):
            return content_cache_key(self.stand_in, read_content_hash(self.stand_in, et=et))

    def load(self) -> BinaryContent:
        """Prepare the JPEG the model gets, once."""
        if self._loaded is None:
            self._loaded = _load_pixels(self.path, self.config)
        return self._loaded


def _video_fields(source: PixelSource) -> dict[str, Any]:
    """Return what a video's analysis reports about the video itself; nothing for a photo."""
    if not isinstance(source, _VideoPixels):
        return {}
    times, duration = source.summary()
    return {
        "frame_timestamps": times,
        "video_seconds": duration,
        "decode_seconds": source.decode_seconds,
    }


@dataclass(slots=True)
class _VideoPixels:
    """
    A video as the model sees it: one contact sheet of its frames.

    The sheet is built on first use and kept: the prompt's preface needs its frame count and the
    cache its hash before the model gets its bytes. With a *cache*, the file's fingerprint comes
    first: a video seen before replays its answer and builds its prompt with no decode. The video
    is only read, so no write lock.
    """

    video_path: Path
    config: AnalysisConfig
    cache: InferenceCache | None = None
    _prepared: _PreparedVideo | None = field(default=None, init=False)
    _known: KnownSheet | None = field(default=None, init=False)

    @property
    def path(self) -> Path:
        """The video."""
        return self.video_path

    @property
    def media(self) -> MediaKind:
        """A video, which the repair prompt names as such."""
        return "video"

    @property
    def reads_content_hash(self) -> bool:
        """Never: ExifTool's ImageDataHash reads every byte of a video, minutes on a NAS."""
        return False

    @property
    def decode_seconds(self) -> float:
        """How long the sheet took; nothing when the fingerprint spared the decode."""
        return self._prepared.seconds if self._prepared is not None else 0.0

    def _settings(self) -> SheetSettings:
        # Here, not at the top: a photo run never loads the video modules.
        from photo_tagger.video.prepare import SheetSettings  # noqa: PLC0415 - see above.

        return SheetSettings(
            max_frames=self.config.video_frames,
            sheet_size=self.config.video_sheet_size,
            jpeg_quality=self.config.jpeg_quality,
            layout=self.config.video_layout,
        )

    def prepared(self) -> PreparedVideo:
        """Decode the frames and build the sheet, once."""
        if self._prepared is None:
            from photo_tagger.video.prepare import (  # noqa: PLC0415 - see _settings.
                prepare_video_for_agent,
            )

            self._prepared = prepare_video_for_agent(self.video_path, self._settings())
        return self._prepared

    def summary(self) -> tuple[tuple[float, ...], float]:
        """Return the times of the sheet's frames and the clip's length; decode only if unknown."""
        if self._prepared is None and self._known is not None:
            return self._known.times, self._known.duration
        prepared = self.prepared()
        return prepared.times, prepared.info.duration

    def cache_key(
        self,
        context: ImageContext,  # noqa: ARG002 - the PixelSource signature; a sheet needs no read.
        *,
        et: ExifToolLike,  # NOSONAR S1172 - PixelSource passes it  # noqa: ARG002
    ) -> str | None:
        """
        Return the sheet's hash: it changes with the frames and every sheet setting.

        A fingerprint the cache knows gives the hash with no decode. A miss decodes and records the
        fingerprint, so the next run takes the fast way.
        """
        if self.cache is None:
            return video_cache_key(self.prepared().sheet_hash)
        from photo_tagger.video.fingerprint import video_fingerprint  # noqa: PLC0415 - see above.

        fingerprint = video_fingerprint(self.video_path, self._settings())
        if not self.config.bypass_cache_read and (
            known := _answered(self.cache, fingerprint, self.video_path.name)
        ):
            self._known = known
            logger.debug("video_fingerprint_hit", file=self.video_path.name)
            return known.sheet_key
        prepared = self.prepared()
        key = video_cache_key(prepared.sheet_hash)
        sheet = KnownSheet(sheet_key=key, times=prepared.times, duration=prepared.info.duration)
        _remember_sheet(self.cache, fingerprint, sheet, file_name=self.video_path.name)
        return key

    def load(self) -> tuple[BinaryContent, ...]:
        """Return the sheet's JPEG, or each frame's with the "frames" layout."""
        return self.prepared().images


def _answered(cache: InferenceCache, fingerprint: str, name: str) -> KnownSheet | None:
    """
    Return the sheet *fingerprint* names, if *cache*'s namespace holds an answer for it.

    A known sheet with no answer here (another model, another prompt) is no shortcut: the model
    needs the sheet anyway, and its decode then checks the key the fingerprint gave.
    """
    known = _known_sheet(cache, fingerprint, file_name=name)
    if known is None or safe_cache_get(cache, known.sheet_key, file_name=name) is None:
        return None
    return known


def _known_sheet(cache: InferenceCache, fingerprint: str, *, file_name: str) -> KnownSheet | None:
    """Look *fingerprint* up, treating a read error as a miss: the decode then finds the key."""
    try:
        return cache.known_sheet(fingerprint)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the video.
        logger.warning("inference_cache_get_failed", file=file_name, error=str(exc))
        return None


def _remember_sheet(
    cache: InferenceCache,
    fingerprint: str,
    sheet: KnownSheet,
    *,
    file_name: str,
) -> None:
    """Record *sheet* under *fingerprint*, logging and swallowing a storage error."""
    try:
        cache.remember_sheet(fingerprint, sheet)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the video.
        logger.warning("inference_cache_put_failed", file=file_name, error=str(exc))


def _source_for(
    image_path: Path,
    stand_in: Path | None,
    config: AnalysisConfig,
    cache: InferenceCache | None,
) -> PixelSource:
    """Return what the model sees of *image_path*: a video's sheet, or a photo's (or stand-in's)."""
    if is_video(image_path):
        return _VideoPixels(image_path, config, cache)
    return _PhotoPixels(image_path, _usable_stand_in(image_path, stand_in, config), config)


def _prompt_for(source: PixelSource, config: AnalysisConfig, context: ImageContext) -> str:
    """Build the prompt, opened for a video by a line that says what the sheet is."""
    prompt = _build_analysis_prompt(config, context)
    if not isinstance(source, _VideoPixels):
        return prompt
    times, duration = source.summary()
    return f"{video_preface(len(times), duration, config.video_layout)}\n\n{prompt}"


def analyze_photo(  # noqa: PLR0913 - single entry point shared by CLI and GUI frontends.
    image_path: Path,
    agent: Agent[None, GeneratedMetadata],
    config: AnalysisConfig,
    *,
    et: ExifToolLike | None = None,
    cache: InferenceCache | None = None,
    inflight: tuple[dict[str, threading.Event], threading.Lock] | None = None,
    callbacks: AnalysisCallbacks | None = None,
    stand_in: Path | None = None,
) -> PhotoAnalysis:
    """
    Read metadata, run the model (or replay cache), repair scripts, and snap keywords.

    This is the single analysis path shared by both the CLI batch pipeline and the desktop GUI so
    prompt assembly, cache keying, mixed-script repair, vocabulary snapping, keyword caps, and
    ExifTool helper reuse stay identical across frontends.

    With *stand_in* (the JPEG of a RAW+JPEG pair), the model sees that file's pixels and the cache
    keys the answer by them, so the pair shares one answer and one model call. The metadata, the
    prompt's context, and the write stay *image_path*'s own. A stand-in that does not decode is left
    out, and the photo is analyzed from its own pixels.
    """
    cb = callbacks or AnalysisCallbacks()
    use_cache = cache is not None and not config.bypass_cache_all
    source = _source_for(image_path, stand_in, config, cache if use_cache else None)
    with managed_helper(et) as helper:
        context = read_image_context(
            image_path,
            et=helper,
            include_content_hash=use_cache and source.reads_content_hash,
            field_tags=config.field_tags,
            # The write that follows replaces keywords and captions with what it was given, so
            # a photo whose metadata could not be read fails rather than lose it.
            strict=True,
        )
        if not context.existing_keywords.is_empty():
            logger.info("existing_keywords_found", count=len(context.existing_keywords.subject))
        if cb.on_context is not None:
            cb.on_context(context)

        if source.path != image_path:
            logger.info("analyzing_pair_from", file=image_path.name, pixels=source.path.name)
        # The key first: a video's fingerprint hit gives the prompt its frame times with no decode.
        content_key = source.cache_key(context, et=helper) if use_cache else None
        contextual_prompt = _prompt_for(source, config, context)
        resolution = _resolve_photo_inference(
            source,
            agent,
            config,
            contextual_prompt=contextual_prompt,
            cache=cache,
            content_key=content_key,
            inflight=inflight,
            callbacks=cb,
        )
        inference = resolution.inference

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

        keywords, mapped, dropped, unmatched = _apply_vocabulary_and_cap(
            inference.keywords,
            config,
            file_name=image_path.name,
        )
        return PhotoAnalysis(
            context=context,
            inference=inference,
            keywords=keywords,
            from_cache=resolution.from_cache,
            replayed=resolution.replayed,
            repaired=resolution.repaired,
            vocabulary_mapped=mapped,
            vocabulary_dropped=dropped,
            foreign_terms=foreign_terms,
            vocabulary_unmatched=unmatched,
            **_video_fields(source),
        )
