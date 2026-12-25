"""One photo of a batch: analyze it, then write it, or keep the answer for the retry pass."""

from dataclasses import replace
from typing import Any
lazy from collections.abc import Callable
lazy from pathlib import Path

from loguru import logger

from photo_tagger.failures import (
    FAILURE_METADATA_WRITE,
    classify_failure,
    is_out_of_reach,
    is_permanent_failure,
)
from photo_tagger.keywords import merge_keywords
from photo_tagger.metadata import (
    ImageContext,
    PhotoChanges,
    WritePolicy,
    managed_helper,
    write_photo,
)
from photo_tagger.metadata.codec import caption_in_targets
from photo_tagger.metadata.tags import FIELD_DESCRIPTION, FIELD_TITLE
from photo_tagger.metadata.write_plan import WriteTarget, plan_writes
from photo_tagger.models import KeywordSet
from photo_tagger.pipeline.context import (
    BatchContext,
    PendingWrite,
    PhotoRecord,
    emit_outcome,
    report_failure,
)
from photo_tagger.pipeline.types import AnalysisCallbacks, ProcessingOptions
from photo_tagger.providers import redact_urls_in, scrubbed_traceback
from photo_tagger.vocabulary.sessions import join_shoot
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


def _apply_session_vocabulary(
    keywords: list[str],
    ctx: BatchContext,
    image_path: Path,
) -> list[str]:
    """
    Snap keywords onto the vocabulary this photo's session settled on, if it has one yet.

    Only the retry pass finds one: while a session is being analyzed there is nothing to agree with
    yet, and the flush that follows harmonizes the whole session at once. A photo that comes back
    through the retry pass afterwards still lands on the same terms as the rest of its shoot. A
    shoot that failed whole has none in the retry pass either: it is harmonized there, by a flush.
    """
    if ctx.session_plan is None:
        return keywords
    vocabulary = ctx.session_plan.vocabulary_for(image_path)
    if not vocabulary:
        return keywords
    return join_shoot(keywords, vocabulary, ctx.options.vocabulary)


def _existing_caption(
    context: ImageContext,
    field_name: str,
    fallback: str | None,
    targets: list[WriteTarget],
) -> str | None:
    """
    Return the title or description that --preserve-title or --preserve-description keeps.

    Only a caption in a file the save writes counts (see caption_in_targets). A context built
    without the per-file captions keeps *fallback*, the caption in use.
    """
    values = context.captions.get(field_name)
    return fallback if values is None else caption_in_targets(values, targets)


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


def _process_photo(
    image_path: Path,
    ctx: BatchContext,
    *,
    et: ExifToolLike | None = None,
    record: PhotoRecord | None = None,
) -> bool:
    """
    Convert an image to JPEG bytes in memory, query the model, and persist metadata.

    Args:
        image_path: Image to process.
        ctx: Shared batch context (analyzer, options, usage).
        et: Optional pre-opened ExifTool helper. Reused for every read/write in this call
            when supplied, otherwise one helper is opened for the duration of this photo.
            Concurrent callers must NOT share a helper across threads (the underlying
            -stay_open subprocess uses a single stdin/stdout pipe); a concurrent pass hands
            each thread its own (see :class:`_WorkerHelperPool`).
        record: Optional record of what this call learns (the context, the answer, the merged
            keywords, the review flag), so the caller can build an ImageOutcome without
            retracing the work.

    Returns:
        True if every step succeeded, False if metadata writing failed. In session mode the write
        is deferred (see :class:`PendingWrite`), so True there means "analyzed, queued to write".
    """
    logger.info("processing_photo")
    record = record if record is not None else PhotoRecord()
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
        analysis = ctx.analyzer.analyze(
            image_path,
            et=helper,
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
        record.frame_timestamps = analysis.frame_timestamps
        record.video_seconds, record.decode_seconds = (
            analysis.video_seconds,
            analysis.decode_seconds,
        )
        if analysis.foreign_terms:
            ctx.usage.add_review(image_path)
            record.foreign_terms = list(analysis.foreign_terms)
        if analysis.vocabulary_mapped or analysis.vocabulary_unmatched:
            ctx.usage.add_vocabulary(
                mapped=analysis.vocabulary_mapped,
                dropped=analysis.vocabulary_dropped,
                unmatched=analysis.vocabulary_unmatched,
            )

        keywords = _apply_session_vocabulary(analysis.keywords, ctx, image_path)
        context = analysis.context
        targets = plan_writes(image_path, options.sidecar_mode, options.sidecar_overrides)
        pending = PendingWrite(
            keywords=keywords,
            title=analysis.inference.title,
            description=analysis.inference.description,
            existing=context.existing_keywords if options.preserve_existing_kw else KeywordSet(),
            record=record,
            existing_title=_existing_caption(
                context,
                FIELD_TITLE,
                context.existing_title,
                targets,
            ),
            existing_description=_existing_caption(
                context,
                FIELD_DESCRIPTION,
                context.existing_description,
                targets,
            ),
            extra_tags=_resolve_extra_tags(image_path, context, options),
        )
        if ctx.pending is not None:
            # Session mode: hold the analysis until the whole shoot has one shared vocabulary.
            with ctx.pending_lock:
                ctx.pending[image_path] = pending
            return True

        try:
            written = write_pending(image_path, pending, ctx, et=helper)
        except Exception:
            # The same as a write that failed: the retry pass must not pay for the answer again.
            _keep_unwritten(ctx, image_path, pending)
            raise
        if not written:
            _keep_unwritten(ctx, image_path, pending)
        return written


def _keep_unwritten(ctx: BatchContext, image_path: Path, pending: PendingWrite) -> None:
    """Keep an answer whose write failed: the retry pass only has to write it again."""
    if image_path in ctx.permanently_failed:
        return
    with ctx.pending_lock:
        ctx.unwritten[image_path] = pending


def _retry_write(
    image_path: Path,
    pending: PendingWrite,
    ctx: BatchContext,
    *,
    record: PhotoRecord,
    et: ExifToolLike | None,
) -> bool:
    """
    Write an answer from an earlier pass whose write failed, without a second model call.

    Without a cache file (the default) the retry pass used to run the model again for a photo whose
    only failure was the write, paying twice for one answer.
    """
    logger.info("retrying_the_write_only")
    old = pending.record
    record.context, record.inference, record.from_cache = old.context, old.inference, old.from_cache
    record.foreign_terms, record.frame_timestamps = old.foreign_terms, old.frame_timestamps
    record.video_seconds, record.decode_seconds = old.video_seconds, old.decode_seconds
    with managed_helper(et) as helper:
        # replace() returns a PendingWrite, which SonarQube types as any dataclass.
        retried = replace(pending, record=record)
        return write_pending(image_path, retried, ctx, et=helper)  # NOSONAR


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


def write_pending(
    image_path: Path,
    pending: PendingWrite,
    ctx: BatchContext,
    *,
    et: ExifToolLike | None = None,
) -> bool:
    """
    Merge one analyzed photo's keywords with what is already on it and write the result.

    Split out of :func:`_process_photo` so session mode can run it later, after harmonization had
    its say over ``pending.keywords``. Returns True on a successful write or a dry run.
    """
    options = ctx.options
    # An empty set when keywords are disabled, so write_metadata emits no keyword tags and
    # leaves whatever is already on the file untouched (e.g. refresh only title/description).
    # The user's vocabulary spelled its own terms; the session vocabulary only mirrors what the
    # model said, so only the former overrides the merge step's capitalization and the chain the
    # photo already has for a term.
    vocabulary = options.vocabulary
    merged_keywords = (
        merge_keywords(
            pending.existing,
            pending.keywords,
            verbatim=vocabulary.spellings if vocabulary else None,
            fixed=(
                vocabulary.own_chains(pending.keywords, pending.existing.hierarchical)
                if vocabulary
                else ()
            ),
        )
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

    changes = PhotoChanges(
        keywords=merged_keywords,
        title=title,
        description=description,
        extra=pending.extra_tags,
    )
    policy = WritePolicy(
        sidecar_mode=options.sidecar_mode,
        sidecar_overrides=options.sidecar_overrides,
        backup=options.backup_xmp,
        keep_current=options.preserve_existing_kw,
        seed_raws=ctx.seed_raws,
    )
    # A change that keeps every field as the photo has it saves without a write: sent to the
    # writer as a failure, the empty write made the retry pass pay for a second answer.
    saved, _written = write_photo(
        image_path,
        changes,
        policy,
        et=et,
        journal=ctx.journal,
        on_refused=lambda _target: _refused(ctx, image_path),
    )
    return saved


def _refused(ctx: BatchContext, image_path: Path) -> None:
    """
    Mark a photo whose write ExifTool refused as failed for good.

    The retry pass would write the same refused value again: it waited 5 seconds, rewrote the file,
    and added a second history event, only to be refused once more.
    """
    with ctx.permanently_failed_lock:
        ctx.permanently_failed[image_path] = FAILURE_METADATA_WRITE


def _rest_before_photo(ctx: BatchContext, image_file: Path) -> bool:
    """
    Let a paced run rest before *image_file* starts; False means the run is stopping.

    Every worker thread calls this, and they all rest together: the pacer lets one of them do the
    sleeping while the rest queue behind it.
    """
    if not ctx.output_closed and (ctx.pacer is None or ctx.pacer.wait_before_next()):
        return True
    logger.info("photo_not_started", file=image_file.name)
    return False


def _record_processing_exception(
    image_file: Path,
    ctx: BatchContext,
    record: PhotoRecord,
    exc: Exception,
    *,
    retry: bool,
) -> None:
    """Log, classify, and report an exception raised while processing *image_file*."""
    event = "processing_retry_exception" if retry else "processing_exception"
    # The log and the reports print this text, and an SDK error can quote the URL with its key, or
    # the key itself when a proxy echoes the request headers.
    key = ctx.analyzer.api_key()
    error = redact_urls_in(str(exc), api_key=key)
    # Not logger.exception: the traceback carries the causes too, and an SDK error's cause quotes
    # the request URL. The scrubbed traceback goes in as text instead.
    logger.error(event, error=error, traceback=scrubbed_traceback(exc, api_key=key))
    record.error = error or type(exc).__name__
    kind = classify_failure(exc)
    permanent = is_permanent_failure(exc)
    if retry or permanent:
        # Only a photo's final failure is counted: the retry pass's, or one that no retry could
        # recover (e.g. a rejected credential).
        ctx.usage.add_failure(kind, exc)
    if permanent:
        # Flagged so run_batch routes it straight to the tally instead of into a pass doomed to
        # repeat it, and so a watch does not offer it again, unless the file may come back.
        with ctx.permanently_failed_lock:
            ctx.permanently_failed[image_file] = kind
            if is_out_of_reach(exc):
                ctx.out_of_reach.add(image_file)
    report_failure(ctx, image_file, record, retry=retry)


def execute_process(  # noqa: PLR0913 - photo context plus retry and helper hooks.
    image_file: Path,
    ctx: BatchContext,
    *,
    index: str,
    retry: bool = False,
    et: ExifToolLike | None = None,
    et_factory: Callable[[], ExifToolLike | None] | None = None,
) -> bool:
    """
    Run _process_photo once with consistent logging and error handling.

    A paced run may rest here first, before the photo starts: this is the photo boundary, the one
    place where stopping costs nothing. A rest that gets cancelled means the run is ending, so the
    photo is left untouched and reported as still pending.
    """
    if not _rest_before_photo(ctx, image_file):
        return False

    context_kwargs: dict[str, Any] = {"file": image_file.name}
    if retry:
        context_kwargs["retry"] = True

    record = PhotoRecord()
    with logger.contextualize(**context_kwargs):
        try:
            helper = et
            if helper is None and et_factory is not None:
                helper = et_factory()
            ok = _process_photo(
                image_file,
                ctx,
                et=helper,
                record=record,
            )
        except Exception as exc:  # noqa: BLE001 - _process_photo wraps several SDKs
            _record_processing_exception(image_file, ctx, record, exc, retry=retry)
            return False

        if ok:
            event = "retry_success" if retry else "processing_success"
            logger.info(event, index=index)
            if ctx.pending is None:
                # In session mode the photo is only analyzed at this point; the flush emits its
                # outcome once the write has actually happened and can be reported truthfully.
                emit_outcome(ctx, image_file, record, success=True, retry=retry)
            return True

        record.error = "metadata write failed"
        if retry:
            logger.error("retry_failed", index=index)
            # A clean False from _process_photo means every step up to the write succeeded.
            ctx.usage.add_failure(FAILURE_METADATA_WRITE)
        elif image_file in ctx.permanently_failed:
            # ExifTool refused a value: this is the photo's final failure, as a retry's would be.
            ctx.usage.add_failure(FAILURE_METADATA_WRITE)
            logger.error("processing_failed", index=index, queued_for_retry=False)
        else:
            logger.error("processing_failed", index=index, queued_for_retry=True)
        report_failure(ctx, image_file, record, retry=retry)
        return False
