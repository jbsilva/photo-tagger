"""Shoot mode: analyze a session, agree on its keywords, then write it, one shoot at a time."""

import contextlib
from dataclasses import dataclass, field
lazy from pathlib import Path

from loguru import logger

from photo_tagger.failures import FAILURE_METADATA_WRITE
from photo_tagger.metadata import managed_helper
from photo_tagger.pipeline.context import (
    BatchContext,
    PendingWrite,
    emit_outcome,
    notify_success,
)
from photo_tagger.pipeline.passes import Crew, run_pass
from photo_tagger.pipeline.photo import write_pending
from photo_tagger.vocabulary.sessions import harmonize_shoot
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


@dataclass(slots=True, frozen=True)
class _AnalyzedSession:
    """One session after its pass: its photos in capture order, and the answers to write."""

    index: int
    files: list[Path]
    collected: dict[Path, PendingWrite]
    # True in the retry pass, for the outcome each photo reports.
    retry: bool


@dataclass(slots=True, frozen=True)
class _SessionOutcome:
    """
    What one pass over the session plan produced.

    ``retryable`` are photos that failed during analysis and are worth another model call, unless
    this was the retry pass. ``final_failures`` are photos whose analysis succeeded but whose write
    did not: the model work is already done and harmonized, and an exiftool write that failed
    (unwritable folder, full disk) is not the kind of failure a second attempt clears, so they skip
    the retry pass.
    """

    successes: int = 0
    retryable: list[Path] = field(default_factory=list)
    final_failures: list[Path] = field(default_factory=list)
    interrupted: bool = False


def _flush_helper(et: ExifToolLike | None, crew: Crew | None) -> ExifToolLike | None:
    """
    Return the helper that writes a session: *et*, or the calling thread's helper from the crew.

    The crew's is the same one for every session, rather than one opened per session. If it will not
    start, None makes the write open its own, which reports that failure photo by photo. Raised
    here, it escaped the batch after the model calls were paid, and lost their answers.
    """
    if et is not None or crew is None:
        return et
    try:
        return crew.helpers.get()
    except Exception as exc:  # noqa: BLE001 - the write reports whatever stops ExifTool
        logger.warning("session_helper_failed", error=str(exc))
        return None


def _flush_session(
    session: _AnalyzedSession,
    ctx: BatchContext,
    *,
    et: ExifToolLike | None,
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
    collected = session.collected
    if not collected:
        return [], [], False

    # In capture order (session.files), not in the order the workers finished, so session
    # harmonization is strictly deterministic under --workers > 1.
    vocabulary, snapped = harmonize_shoot(
        {path: pending.keywords for path, pending in collected.items()},
        session.files,
        output_language=ctx.options.output_language,
        user_vocabulary=ctx.options.vocabulary,
    )
    for path, keywords in snapped.items():
        collected[path].keywords = keywords
    if ctx.session_plan is not None:
        ctx.session_plan.remember(session.index, vocabulary)
    logger.info(
        "session_harmonized",
        session=session.index + 1,
        photos=len(collected),
        terms=len(vocabulary.terms),
    )

    written: list[Path] = []
    failures: list[Path] = []
    try:
        _write_session(session, ctx, done=(written, failures), et=et)
    except KeyboardInterrupt:
        # Report what was written so far, and let the caller end the run as interrupted: escaping
        # from here skipped the batch summary and on_complete.
        logger.warning("session_write_interrupted", written=len(written))
        return written, failures, True
    return written, failures, False


def _write_session(
    session: _AnalyzedSession,
    ctx: BatchContext,
    *,
    done: tuple[list[Path], list[Path]],
    et: ExifToolLike | None,
) -> None:
    """Write one harmonized session, adding each photo to written or failed (*done*) as it goes."""
    written, failures = done
    # One ExifTool helper for the whole flush: the batch's own, or one opened here when none came.
    with contextlib.ExitStack() as stack:
        try:
            helper = stack.enter_context(managed_helper(et))
        except Exception as exc:  # noqa: BLE001 - an ExifTool that will not start for any reason
            _fail_session_writes(session, ctx, failures, error=str(exc))
            return
        for image_file in session.files:
            pending = session.collected.get(image_file)
            if pending is None:
                continue  # Analysis failed; the pass already counted it.
            ok = _write_one(image_file, pending, ctx, helper)
            if not ok:
                pending.record.error = "metadata write failed"
            emit_outcome(
                ctx,
                image_file,
                pending.record,
                success=ok,
                retry=session.retry,
            )
            if ctx.progress is not None:
                # The photo is finished only now, and a write that failed is final: there is no
                # retry pass for it, so the bar must show it as the failure it is.
                ctx.progress(image_file, ok)
            if ok:
                written.append(image_file)
                notify_success(ctx, image_file)
            else:
                logger.error("session_write_failed", file=image_file.name)
                ctx.usage.add_failure(FAILURE_METADATA_WRITE)
                failures.append(image_file)


def _write_one(
    image_file: Path,
    pending: PendingWrite,
    ctx: BatchContext,
    helper: ExifToolLike,
) -> bool:
    """
    Write one photo of a session; an unexpected error fails that photo, not the whole batch.

    A first-pass write that raises is one failed photo (see ``execute_process``). Here the error
    escaped the flush and ended run_batch with no totals, and the shoot's other analyzed photos,
    their model calls paid for, were never written.
    """
    try:
        return write_pending(image_file, pending, ctx, et=helper)
    except Exception:  # noqa: BLE001 - the same catch as a first-pass photo
        logger.exception("session_write_raised", file=image_file.name)
        return False


def run_session_passes(
    image_files: list[Path],
    ctx: BatchContext,
    *,
    retry: bool,
    et: ExifToolLike | None,
    crew: Crew | None,
) -> _SessionOutcome:
    """
    Analyze, harmonize, and write the batch one session at a time.

    Sessions run in sequence so a shoot is complete (and can agree with itself) before the next one
    starts; the photos inside a session still run across the thread pool. A Ctrl-C, or a reader of
    --json that went away, stops after the session in flight has been written, so no analyzed photo
    is lost.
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
        _, failed, interrupted = run_pass(files, ctx, retry=retry, et=et, crew=crew)
        collected = ctx.pending
        ctx.pending = None
        # The terminal sends a Ctrl-C to ExifTool too, so the batch's own may be on its way out: the
        # write after one opens a new ExifTool.
        flush_et = _flush_helper(et, crew) if collected and not interrupted else None
        written, write_failures, flush_interrupted = _flush_session(
            _AnalyzedSession(index, files, collected, retry=retry),
            ctx,
            et=flush_et,
        )
        interrupted = interrupted or flush_interrupted
        successes += len(written)
        final_failures.extend(write_failures)
        # A photo the pass called unfinished but the flush wrote anyway (Ctrl-C between the two)
        # is done; only what never reached disk is worth another model call.
        settled = set(written) | set(write_failures)
        retryable.extend(path for path in failed if path not in settled)
        if interrupted or ctx.output_closed:
            # The flush stopped part way: photos it analyzed but never wrote are unfinished too.
            unfinished = set(failed)
            retryable.extend(
                path for path in files if path not in settled and path not in unfinished
            )
            done = {*session_files for session_files in plan.sessions[: index + 1]}
            retryable.extend(path for path in image_files if path not in done)
            return _SessionOutcome(successes, retryable, final_failures, interrupted=interrupted)
    return _SessionOutcome(successes, retryable, final_failures)


def _fail_session_writes(
    session: _AnalyzedSession,
    ctx: BatchContext,
    failures: list[Path],
    *,
    error: str,
) -> None:
    """Fail every analyzed photo of a session whose ExifTool could not start, with *error*."""
    logger.error("session_write_failed_to_start", error=error, photos=len(session.collected))
    for image_file in session.files:
        pending = session.collected.get(image_file)
        if pending is None:
            continue
        pending.record.error = error
        emit_outcome(
            ctx,
            image_file,
            pending.record,
            success=False,
            retry=session.retry,
        )
        if ctx.progress is not None:
            ctx.progress(image_file, False)  # noqa: FBT003 - the progress callback's own shape.
        ctx.usage.add_failure(FAILURE_METADATA_WRITE)
        failures.append(image_file)
