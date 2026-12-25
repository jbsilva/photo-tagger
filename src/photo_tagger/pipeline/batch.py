"""Run a batch: the passes, serial or on a thread pool, the retry pass, shoots, and the writes."""

import time
from collections import defaultdict
from dataclasses import dataclass
lazy from collections.abc import Callable, Iterable, Mapping, Sequence
lazy from pathlib import Path

from loguru import logger
lazy from pydantic_ai import Agent

from photo_tagger.cache import InferenceCache, open_memory_cache
from photo_tagger.config import DEFAULT_USER_PROMPT, is_video
from photo_tagger.errors import BatchError
from photo_tagger.metadata import managed_helper
from photo_tagger.metadata.write_plan import plan_writes, raws_by_jpeg
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.context import (
    BatchContext,
    OnComplete,
    OnImageResult,
    OnSuccess,
    ProgressCallback,
    UsageAccumulator,
    emit_outcome,
)
from photo_tagger.pipeline.pairs import raw_jpeg_pairs
from photo_tagger.pipeline.passes import Crew, run_pass
from photo_tagger.pipeline.sessions import run_session_passes
from photo_tagger.pipeline.types import BatchTotals, ProcessingOptions
from photo_tagger.vocabulary import busiest_terms, near_matches
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike
lazy from photo_tagger.metadata.undo import UndoJournal
lazy from photo_tagger.models import GeneratedMetadata
lazy from photo_tagger.pacing import Pacer
lazy from photo_tagger.vocabulary.sessions import SessionPlan


# Pause between the first pass and the retry pass. First-pass failures often mean the model
# server is overloaded or mid-restart; re-hitting it immediately retries into the same outage.
# The test suite zeroes this via a conftest fixture.
_RETRY_PASS_DELAY_SECONDS = 5.0


def _retry_photos(
    image_files: list[Path],
    ctx: BatchContext,
    *,
    et: ExifToolLike | None,
    crew: Crew | None,
) -> tuple[int, list[Path], bool]:
    """
    Run the retry pass over *image_files*; return ``(successes, still_failing, interrupted)``.

    A photo joins the vocabulary its shoot settled on in the first pass. A shoot that failed whole
    has none, so it goes through the session pass again: its photos must agree before any is
    written.
    """
    plan = ctx.session_plan
    unsettled = [path for path in image_files if plan and not plan.vocabulary_for(path)]
    waiting = set(unsettled)
    settled = [path for path in image_files if path not in waiting]
    successes, still_failing, interrupted = run_pass(settled, ctx, retry=True, et=et, crew=crew)
    if interrupted or ctx.output_closed:
        # A stopped pass has shut the worker threads down, so no other pass can follow it.
        return successes, still_failing + unsettled, interrupted
    if unsettled:
        outcome = run_session_passes(unsettled, ctx, retry=True, et=et, crew=crew)
        successes += outcome.successes
        still_failing += outcome.retryable + outcome.final_failures
        interrupted = outcome.interrupted
    return successes, still_failing, interrupted


def _run_retry_phase(
    pending: list[Path],
    ctx: BatchContext,
    *,
    et: ExifToolLike | None,
    crew: Crew | None,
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

    if ctx.retry_delay > 0:
        logger.info("pausing_before_retry_pass", seconds=ctx.retry_delay)
        try:
            time.sleep(ctx.retry_delay)
        except KeyboardInterrupt:
            logger.warning("batch_interrupted_by_user", remaining=len(retryable))
            return 0, retryable + permanent, True

    retry_successes, still_failing_from_retry, interrupted = _retry_photos(
        retryable,
        ctx,
        et=et,
        crew=crew,
    )
    return retry_successes, still_failing_from_retry + permanent, interrupted


def _log_totals(totals: BatchTotals, *, failed: list[str], workers: int) -> None:
    """
    Report one finished batch: the tally always, then whatever else the run has to say.

    The conditional lines exist because a summary file is optional and a console is not: a strict
    vocabulary that discarded half the keywords, a photo whose text needs a second look, and a photo
    that never got written are all things a user has to learn without opening a report. *failed* are
    the photos that failed, without the ones a stopped batch never reached.
    """
    logger.info(
        "processing_summary",
        total_files=totals.total_files,
        videos=totals.videos,
        successful=totals.success,
        failed=len(failed),
        not_reached=totals.not_reached,
        initial_failures=totals.initial_failures - totals.not_reached,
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
    if totals.vocabulary_near:
        logger.info(
            "vocabulary_near_matches",
            near=totals.vocabulary_near,
            hint="where a keyword names the same thing as its term, add it to the vocabulary "
            "file as a {synonym} of that term",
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
    if totals.output_closed:
        logger.warning(
            "batch_stopped_output_closed",
            photos_not_done=len(totals.failed_files),
            hint="the program that reads the --json output went away",
        )
    elif totals.not_reached:
        logger.warning("photos_not_reached", count=totals.not_reached)
    if failed:
        logger.error("files_failed_after_retry", files=failed)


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
    # By a Ctrl-C. A reader of --json that went away is ctx.output_closed.
    interrupted: bool


def _run_all_passes(image_files: list[Path], ctx: BatchContext, *, workers: int) -> _PassResults:
    """
    Run the first pass (by session, when there is a plan) and then the retry pass.

    On one worker, one ExifTool helper serves the whole batch. With more, one :class:`Crew` of
    threads serves every pass of the batch, each thread with a helper of its own (see
    :class:`_WorkerHelperPool`), since pyexiftool's -stay_open pipe is not safe to share across
    threads. The calling thread takes one from the same pool for a one-photo pass and the writes.
    """
    if workers <= 1:
        with managed_helper(None) as et:
            return _run_passes_with(image_files, ctx, et=et, crew=None)
    # No helper for the calling thread up front: each one opens on first use, inside a photo, so
    # an ExifTool that will not start fails each photo as it should, not the batch before it ran.
    crew = Crew(workers)
    try:
        return _run_passes_with(image_files, ctx, et=None, crew=crew)
    finally:
        crew.close(ctx)


def _run_passes_with(
    image_files: list[Path],
    ctx: BatchContext,
    *,
    et: ExifToolLike | None,
    crew: Crew | None,
) -> _PassResults:
    """Run the first pass (or the sessions) and then the retry pass, with *et* and *crew*."""
    unrecoverable: list[Path] = []
    if ctx.session_plan is not None:
        outcome = run_session_passes(image_files, ctx, retry=False, et=et, crew=crew)
        success, pending, interrupted = (
            outcome.successes,
            outcome.retryable,
            outcome.interrupted,
        )
        unrecoverable = outcome.final_failures
    else:
        success, pending, interrupted = run_pass(
            image_files,
            ctx,
            retry=False,
            et=et,
            crew=crew,
        )
    if interrupted or ctx.output_closed:
        # Don't retry once the run was told to stop. Mark everything that was still pending
        # as failed so the summary file reflects reality.
        return _PassResults(success, pending, 0, pending, unrecoverable, interrupted=interrupted)
    retry_successes, still_failing, interrupted = _run_retry_phase(
        pending,
        ctx,
        et=et,
        crew=crew,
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


def _may_hold_copies(image_files: list[Path]) -> bool:
    """
    Say whether two of *image_files* have the same size, which every exact copy has.

    A run without a cache file then keys each photo by its pixels in memory, and a copy waits for
    the first photo's answer instead of paying a model call of its own.
    """
    sizes: set[int] = set()
    for path in image_files:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size in sizes:
            return True
        sizes.add(size)
    return False


def _stand_ins(
    image_files: list[Path],
    options: ProcessingOptions,
    earlier: Sequence[Path],
) -> dict[Path, Path]:
    """Return each paired photo of the batch and the file it is analyzed from, if pairing is on."""
    if not options.pair_raw_jpeg:
        return {}
    return raw_jpeg_pairs(image_files, earlier=earlier)


def _same_stem(photo: Path, other: Path) -> bool:
    """
    Say whether the disk takes the stems of two photos in one folder, equal but for case, for one.

    The disk is asked, by the first photo under the stem of the second: "straße" is "STRASSE" on
    macOS and not on Windows, and Linux tells all of them apart.
    """
    if photo.stem == other.stem:
        return True
    try:
        return photo.with_name(other.stem + photo.suffix).samefile(photo)
    except OSError:
        return False


def _warn_shared_sidecars(
    image_files: Iterable[Path],
    options: ProcessingOptions,
    paired: Mapping[Path, Path],
) -> None:
    """
    Warn once when different photos of one name are about to write one sidecar.

    ``IMG_7.png`` and ``IMG_7.jpg`` both write ``IMG_7.xmp``, so the second title replaces the first
    and the keywords of both add up. *paired* maps a file to another one of the same shot, which may
    share its sidecar.
    """

    def shot(path: Path) -> Path:
        # In a watch, a RAW leads to its JPEG, and that one to the RAW of an earlier batch.
        while path in paired:
            path = paired[path]
        return path

    by_name: defaultdict[tuple[Path, str], list[Path]] = defaultdict(list)
    for path in image_files:
        if not is_video(path):  # a video's sidecar has a name of its own
            by_name[path.parent, path.stem.casefold()].append(path)
    by_sidecar: defaultdict[Path, list[Path]] = defaultdict(list)
    # Only these names cost a look at the disk: a folder can hold thousands of pairs.
    for group in (group for group in by_name.values() if len(set(map(shot, group))) > 1):
        for path in group:
            stem = next(other.stem for other in group if _same_stem(path, other))
            for target in plan_writes(path, options.sidecar_mode, options.sidecar_overrides):
                if target.use_sidecar:
                    name = target.path.name.replace(path.stem, stem, 1)
                    by_sidecar[target.path.with_name(name)].append(path)
    shared = [
        [path.name for path in paths]
        for paths in by_sidecar.values()
        if len(set(map(shot, paths))) > 1
    ]
    if shared:
        logger.warning(
            "photos_share_a_sidecar",
            photos=sum(map(len, shared)),
            example=shared[0],
            hint="the last one written keeps its title there; to keep them apart, rename the "
            "files, or write into them with --sidecar-mode raw or none",
        )


def _rest_marks(pacer: Pacer | None) -> tuple[float, int]:
    """Return the seconds rested and rests taken so far, to measure one batch against."""
    if pacer is None:
        return 0.0, 0
    return pacer.rested_seconds, pacer.rests_taken


def _notify_complete(on_complete: OnComplete | None, totals: BatchTotals) -> None:
    """Hand *totals* to *on_complete*; a failing summary writer must not abort the run."""
    if on_complete is None:
        return
    try:
        on_complete(totals)
    except Exception as exc:  # noqa: BLE001 - summary writers must not abort the run.
        logger.exception("on_complete_callback_failed", error=str(exc))


# Callers pass the 12 knobs by keyword, so grouping them would change dozens of call sites.
def run_batch(  # noqa: PLR0913 - public entry point; each kwarg is a distinct caller knob.
    image_files: list[Path],  # NOSONAR S107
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
    retry_delay: float | None = None,
    earlier: Sequence[Path] = (),
    video_agent_factory: Callable[[], Agent[None, GeneratedMetadata]] | None = None,
    video_cache: InferenceCache | None = None,
) -> BatchTotals:
    """
    Run the initial pass plus a single retry pass and return summary totals.

    With *workers* above 1, pass *agent_factory* too (a callable that builds a fresh agent):
    each worker thread then gets an agent with its own HTTP connections. Without it every thread
    shares *agent*, and its connection pool fails across their event loops.

    A single ExifTool helper serves everything the calling thread does, for the whole batch, so its
    metadata reads and writes reuse one long-running exiftool subprocess. When workers > 1 the
    tasks run on one ThreadPoolExecutor that every pass of the batch shares, and each worker thread
    reuses one helper of its own (pyexiftool's -stay_open pipe is not safe to share across threads).

    The optional *on_success* callback fires once per image that completes successfully (whether on
    the first pass or after a retry). It receives the image path. The CLI uses this to append
    filenames to a skip list as work progresses, so a killed run can be resumed without redoing
    finished photos. Dry runs never fire it: nothing was written, so nothing may be recorded as
    done.

    The optional *on_image_result* callback fires once per photo that was tried, with its final
    result. A photo that waits for the retry pass is reported by that pass, or at the end when the
    run stops before it.

    The optional *progress* callback fires once per image when the pipeline is finally done with it:
    on first-pass success, on a permanent first-pass failure (which skips the retry), on retry-pass
    success or failure, or, in session mode, at the write. Other first-pass failures are silent
    because they are still pending retry, so the bar reaches 100% without overshooting on flaky
    files. Photos an interrupt left untouched never tick.

    A video is analyzed by an agent from *video_agent_factory* (its system prompt speaks of a
    video), and its answer is cached in *video_cache* when there is one (see :class:`Analyzer`).

    *earlier* are the photos of a watch's earlier batches: a photo whose RAW+JPEG partner came in
    one of them replays the answer that partner got (see :func:`raw_jpeg_pairs`).

    Before the retry pass the run waits *retry_delay* seconds (by default
    ``_RETRY_PASS_DELAY_SECONDS``), so a server that is overloaded or mid-restart gets a moment.

    With a *pacer*, the run rests between work windows instead of tagging flat out, so it stays
    inside the machine's power and heat budget (see :mod:`photo_tagger.pacing`). Rests happen at
    photo boundaries only, and ``rested_seconds`` in the totals says how much time they cost.

    With a *session_plan*, the batch is processed one shoot at a time: every photo in a session is
    analyzed first, the session's keywords are harmonized (see
    :mod:`photo_tagger.vocabulary.sessions`), and only then is anything written. Progress and the
    *on_success* callback still fire once per photo, the latter after its write rather than after
    its analysis.

    Raises:
        BatchError: when any photo failed, or the batch was cut short (by Ctrl-C, or by a closed
            pipe that *on_image_result* met). It carries the totals, which *on_complete* has already
            received.
    """
    usage = UsageAccumulator()
    successful_files: list[Path] = []
    run_cache = None
    stand_ins = _stand_ins(image_files, options, earlier)
    # With pairing off, the name alone has to do: each pair of the folder would warn. One RAW for
    # each JPEG: a second RAW of the name may be another shot.
    paired = stand_ins if options.pair_raw_jpeg else raws_by_jpeg(image_files)
    _warn_shared_sidecars(image_files, options, paired)
    # A pair shares its answer through the cache, as copies do.
    if cache is None and (stand_ins or _may_hold_copies(image_files)):
        # Only then: keying a photo by its pixels costs an ExifTool hash of the whole image.
        cache = run_cache = open_memory_cache()
        logger.debug("duplicate_check_enabled")
    # A watch shares its pacer across batches, so this batch reports only the rests it took.
    rested_before, rests_before = _rest_marks(pacer)

    def _record_success(path: Path) -> None:
        successful_files.append(path)
        # A dry run writes no metadata, so the caller's callback must not fire: the CLI wires it
        # to the --append-to-skip-file appender, and recording previewed photos there would make
        # a later real run silently skip them.
        if on_success is not None and not options.dry_run:
            on_success(path)

    ctx = BatchContext(
        analyzer=Analyzer(
            agent,
            options.analysis_config(user_prompt),
            cache=cache,
            agent_factory=agent_factory,
            stand_ins=stand_ins,
            video_agent_factory=video_agent_factory,
            video_cache=video_cache,
        ),
        options=options,
        usage=usage,
        on_success=_record_success,
        on_image_result=on_image_result,
        progress=progress,
        session_plan=session_plan,
        journal=journal,
        pacer=pacer,
        retry_delay=_RETRY_PASS_DELAY_SECONDS if retry_delay is None else retry_delay,
        seed_raws=raws_by_jpeg(image_files),
    )

    try:
        passes = _run_all_passes(image_files, ctx, workers=workers)
    finally:
        ctx.analyzer.close()
        if run_cache is not None:
            run_cache.close()
        # Waiting for the next batch of a watch is not work.
        if pacer is not None:
            pacer.pause()

    rested_seconds, rests_taken = _rests_since(pacer, rested_before, rests_before)
    # Session-mode write failures never entered the retry pass, so fold them in here.
    still_failing = passes.still_failing + passes.unrecoverable
    for path in still_failing:
        # A stopped run never gave these their second try, so the first failure is their result.
        if (record := ctx.held_failures.get(path)) is not None:
            emit_outcome(ctx, path, record, success=False, retry=False)
    interrupted = passes.interrupted or ctx.output_closed
    # A stopped batch also lists the photos it never reached, for a resume. They did not fail.
    failed = passes.unrecoverable + [
        path for path in passes.still_failing if not interrupted or path in ctx.failed
    ]
    totals = BatchTotals(
        total_files=len(image_files),
        videos=sum(1 for path in image_files if is_video(path)),
        success=passes.success + passes.retry_successes,
        initial_failures=len(passes.pending) + len(passes.unrecoverable),
        retry_successes=passes.retry_successes,
        failed_files=[str(path) for path in still_failing],
        not_reached=len(still_failing) - len(failed),
        permanently_failed_files=[
            str(path)
            for path in still_failing
            if path in ctx.permanently_failed and path not in ctx.out_of_reach
        ],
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
        vocabulary_dropped=busiest_terms(usage.vocabulary_dropped),
        vocabulary_near=(
            near_matches(options.vocabulary, usage.vocabulary_unmatched)
            if options.vocabulary
            else {}
        ),
        flagged_files=sorted(str(path) for path in usage.flagged_for_review),
        language_repairs=usage.language_repairs,
        rested_seconds=rested_seconds,
        rests_taken=rests_taken,
        interrupted=interrupted,
        # A Ctrl-C reaches the reader too, so the run may find the pipe closed on its way out.
        output_closed=ctx.output_closed and not passes.interrupted,
    )

    _log_totals(totals, failed=[str(path) for path in failed], workers=workers)

    _notify_complete(on_complete, totals)

    # An interrupted batch is an error even when every photo got done, so a watch stops on it.
    if totals.interrupted or totals.success < len(image_files):
        raise BatchError(totals)
    return totals
