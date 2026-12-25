"""
Analyze one photo or video: read it, build its prompt, get its answer, and fit the vocabulary.

:mod:`~photo_tagger.pipeline.pixels` holds what the model sees, and
:mod:`~photo_tagger.pipeline.answers` how its answer is had: the cache, the model, and the repair. A
video goes the same way as a photo: only its pixels and the line that opens its prompt differ.
"""

from typing import Any
lazy import threading
lazy from pathlib import Path

from loguru import logger
lazy from pydantic_ai import Agent

from photo_tagger.metadata import ImageContext, managed_helper, read_image_context
from photo_tagger.pipeline.answers import (
    AnswerRequest,
    CacheSlot,
    apply_vocabulary_and_cap,
    as_written,
    resolve_answer,
)
from photo_tagger.pipeline.pixels import VideoPixels, source_for
from photo_tagger.pipeline.types import (
    AnalysisCallbacks,
    AnalysisConfig,
    PhotoAnalysis,
    PixelSource,
)
from photo_tagger.prompt_context import build_contextual_prompt, prompt_with_hint, video_preface
from photo_tagger.script_guard import find_in_result
from photo_tagger.vocabulary import prompt_with_vocabulary
lazy from photo_tagger.cache import InferenceCache
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike
lazy from photo_tagger.models import GeneratedMetadata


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


def _video_fields(source: PixelSource) -> dict[str, Any]:
    """Return what a video's analysis reports about the video itself; nothing for a photo."""
    if not isinstance(source, VideoPixels):
        return {}
    times, duration = source.summary()
    return {
        "frame_timestamps": times,
        "video_seconds": duration,
        "decode_seconds": source.decode_seconds,
    }


def _prompt_for(source: PixelSource, config: AnalysisConfig, context: ImageContext) -> str:
    """Build the prompt, opened for a video by a line that says what the sheet is."""
    prompt = _build_analysis_prompt(config, context)
    if not isinstance(source, VideoPixels):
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
    if config.bypass_cache_all:
        cache = None
    source = source_for(image_path, stand_in, config, cache)
    with managed_helper(et) as helper:
        context = read_image_context(
            image_path,
            et=helper,
            include_content_hash=cache is not None and source.reads_content_hash,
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
        slot = None
        if cache is not None and (key := source.cache_key(context, et=helper)) is not None:
            slot = CacheSlot(cache, key)
        prompt = _prompt_for(source, config, context)
        request = AnswerRequest(source, agent, config, prompt, cb)
        resolution = resolve_answer(request, slot, inflight)
        inference = resolution.inference

        finding = find_in_result(as_written(inference, config, image_path.name))
        foreign_terms: list[str] = []
        if finding is not None:
            logger.warning(
                "foreign_script_in_output",
                file=image_path.name,
                dominant=finding.dominant,
                terms=finding.terms,
            )
            foreign_terms = list(finding.terms)

        keywords, mapped, dropped, unmatched = apply_vocabulary_and_cap(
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
            answered_from=source.path if slot is not None else None,
            **_video_fields(source),
        )
