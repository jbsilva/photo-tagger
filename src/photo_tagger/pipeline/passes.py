"""One pass over a list of photos: in order on this thread, or across a pool of workers."""

import contextlib
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
lazy from collections.abc import Callable, Iterable
lazy from pathlib import Path

from loguru import logger

from photo_tagger.metadata import managed_helper
from photo_tagger.pipeline.context import BatchContext, notify_success
from photo_tagger.pipeline.photo import execute_process
from photo_tagger.providers import redact_urls_in, scrubbed_traceback
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


@dataclass(slots=True)
class _PassTally:
    """The photos one pass finished, so the serial and the threaded pass count them the same way."""

    successes: int = 0
    failed: list[Path] = field(default_factory=list)

    def settle(self, ctx: BatchContext, image_file: Path, *, ok: bool, retry: bool) -> None:
        """Count one photo, log a failure, and tick the progress bar when the photo is done."""
        if ok:
            self.successes += 1
            notify_success(ctx, image_file)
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
        # flush writes them and reports each one with the result of its write. One whose analysis
        # fails in the retry pass never reaches the flush, so it ticks here.
        finished = ctx.pending is None if ok else retry
        if ctx.progress is not None and finished:
            ctx.progress(image_file, ok)


def _run_pass_serial(
    image_files: list[Path],
    ctx: BatchContext,
    *,
    retry: bool,
    et: ExifToolLike | None,
    et_factory: Callable[[], ExifToolLike | None] | None = None,
) -> tuple[int, list[Path], bool]:
    """
    Run *image_files* one after another in the calling thread.

    A ``KeyboardInterrupt`` raised between photos stops the pass and returns ``(successes, still-
    pending, interrupted=True)`` so the caller can still emit a BatchTotals + summary file. Photos
    that were not yet attempted land in the failed list so they show up in the summary too. They do
    as well when the reader of --json has gone (``ctx.output_closed``).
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
                et_factory=et_factory,
            )
        except KeyboardInterrupt:
            logger.warning("batch_interrupted_by_user", remaining=total - idx + 1)
            tally.failed.extend(image_files[idx - 1 :])
            return tally.successes, tally.failed, True
        tally.settle(ctx, image_file, ok=ok, retry=retry)
        if ctx.output_closed:
            tally.failed.extend(image_files[idx:])
            break
    return tally.successes, tally.failed, False


class _WorkerHelperPool:
    """
    Lazy thread-local pool of ExifTool helpers for concurrent batch passes.

    Each worker thread opens at most one ExifTool subprocess (via :func:`managed_helper`) and reuses
    it across all photos assigned to that thread. Calling :meth:`close` after the thread pool shuts
    down tears down every opened helper cleanly.
    """

    __slots__ = ("_local", "_lock", "_stacks")

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._stacks: list[contextlib.ExitStack] = []

    def get(self) -> ExifToolLike:
        """Return this worker thread's ExifTool helper, opening one on first use."""
        if not hasattr(self._local, "helper"):
            stack = contextlib.ExitStack()
            helper = stack.enter_context(managed_helper(None))
            with self._lock:
                self._stacks.append(stack)
            self._local.helper = helper
        return self._local.helper  # type: ignore[no-any-return]

    def close(self) -> None:
        """Close every thread-local ExifTool helper opened during the pass."""
        with self._lock:
            stacks = list(self._stacks)
            self._stacks.clear()
        with contextlib.ExitStack() as closer:
            for stack in stacks:
                closer.callback(stack.close)


class Crew:
    """
    The worker threads of one batch and their ExifTool helpers, shared by every pass.

    A pool per pass ended its threads after each session and each retry, so every pass started new
    ones, each with a new ExifTool process and a new model client: dozens of Perl processes for a
    batch of short sessions.
    """

    __slots__ = ("helpers", "pool")

    def __init__(self, workers: int) -> None:
        """Start *workers* threads; each opens its own ExifTool helper when it first needs one."""
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.helpers = _WorkerHelperPool()

    def close(self, ctx: BatchContext) -> None:
        """Wait for the threads, then close their helpers and their agents."""
        self.pool.shutdown(wait=True)
        self.helpers.close()
        ctx.analyzer.close()


def _run_pass_concurrent(
    image_files: list[Path],
    ctx: BatchContext,
    *,
    retry: bool,
    crew: Crew,
) -> tuple[int, list[Path], bool]:
    """
    Run *image_files* across a thread pool, giving each worker thread one reusable ExifTool helper.

    pyexiftool's -stay_open subprocess uses one stdin/stdout pipe per helper, so a helper cannot be
    shared across threads safely. A thread-local helper pool gives each worker its own persistent
    process instead of spawning a new ExifTool for every photo.

    A ``KeyboardInterrupt`` during the as_completed loop cancels pending futures and returns
    ``(successes, still-pending, interrupted=True)``. Already in-flight workers cannot be
    interrupted from the outside, so this is a best-effort quick stop rather than an instant abort.
    The pass stops the same way when the reader of --json has gone (``ctx.output_closed``).
    """
    total = len(image_files)
    tally = _PassTally()
    interrupted = False
    indexed = list(enumerate(image_files, start=1))

    def _run_one(image_file: Path, index: str) -> bool:
        return execute_process(
            image_file,
            ctx,
            index=index,
            retry=retry,
            et_factory=crew.helpers.get,
        )

    pool = crew.pool
    # Submission happens inside the KeyboardInterrupt-handling try below: a Ctrl-C while futures
    # are still being queued must take the same cancel-and-drain path as one during the loop.
    future_to_image: dict[Future[bool], Path] = {}
    consumed: set[Future[bool]] = set()
    try:
        for idx, image_file in indexed:
            future = pool.submit(_run_one, image_file, f"{idx}/{total}")
            future_to_image[future] = image_file
        for future in as_completed(future_to_image):
            image_file = future_to_image[future]
            try:
                ok = future.result()
            except Exception as exc:  # noqa: BLE001 - per-file failure stays per-file.
                key = ctx.analyzer.api_key()
                logger.error(
                    "concurrent_worker_exception",
                    file=image_file.name,
                    error=redact_urls_in(str(exc), api_key=key),
                    traceback=scrubbed_traceback(exc, api_key=key),
                )
                ok = False
            # Only now: a Ctrl-C before this leaves the photo to the drain, which counts it.
            consumed.add(future)
            tally.settle(ctx, image_file, ok=ok, retry=retry)
            if ctx.output_closed:
                break
    except KeyboardInterrupt:
        interrupted = True
    if interrupted or ctx.output_closed:
        # Workers asleep in a pacing rest would otherwise hold the drain below for minutes.
        if ctx.pacer is not None:
            ctx.pacer.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        remaining = {f: img for f, img in future_to_image.items() if f not in consumed}
        # A Ctrl-C here also counts when it was the reader of --json that stopped the pass.
        interrupted = _wait_for_photos_in_flight(remaining) or interrupted
        drained_ok, drained_failed, cancelled = _drain_after_stop(remaining, ctx)
        # Images the interrupt caught before submission are pending too.
        submitted = set(future_to_image.values())
        never_submitted = [img for _, img in indexed if img not in submitted]
        tally.successes += drained_ok
        tally.failed.extend([*drained_failed, *cancelled, *never_submitted])
        if interrupted:
            logger.warning(
                "batch_interrupted_by_user",
                pending=len(cancelled) + len(never_submitted),
                drained=drained_ok + len(drained_failed),
            )
    # The pool, its helpers, and its agents outlive the pass: the next session or the retry pass
    # reuses them, and _run_all_passes closes them once the batch is over.
    return tally.successes, tally.failed, interrupted


def _wait_for_photos_in_flight(futures: Iterable[Future[bool]]) -> bool:
    """
    Wait for the tasks that a stopped pass cannot cancel; say whether a Ctrl-C came meanwhile.

    People press it twice. Letting it end the wait saved no time, as closing the crew waits for the
    same tasks, and it lost the summary and the photos they wrote. One more does end it, and the
    next one ends the crew's wait too: the way out when a server never answers.
    """
    in_flight = [future for future in futures if not future.cancelled()]
    try:
        for future in in_flight:
            future.exception()
    except KeyboardInterrupt:
        logger.warning(
            "waiting_for_photos_in_flight",
            hint="a model request cannot be stopped; the run ends when it has its answer",
        )
        for future in in_flight:
            future.exception()
        return True
    return False


def _drain_after_stop(
    remaining: dict[Future[bool], Path],
    ctx: BatchContext,
) -> tuple[int, list[Path], list[Path]]:
    """
    Settle the futures a stopped pass left behind; return (successes, failures, cancelled).

    Queued futures were cancelled and stay pending, but a task already in flight cannot be
    interrupted. It runs to completion, unless it waits for ExifTool: the terminal sends the Ctrl-C
    to ExifTool too, which exits, and that photo fails. A photo whose metadata was written during
    that drain is a real success (it is on disk); reporting it as pending would miscount the summary
    and make a resume redo finished work.
    """
    drained_successes = 0
    failures: list[Path] = []
    cancelled: list[Path] = []
    for future, image_file in remaining.items():
        if future.cancelled():
            cancelled.append(image_file)
            continue
        # exception() hands the error back without re-raising, so a worker that also hit the
        # KeyboardInterrupt cannot abort the drain.
        error = future.exception()
        if error is not None:
            logger.error(
                "concurrent_worker_exception",
                file=image_file.name,
                error=redact_urls_in(str(error), api_key=ctx.analyzer.api_key()),
            )
        ok = future.result() if error is None else False
        if ok:
            drained_successes += 1
            notify_success(ctx, image_file)
        else:
            failures.append(image_file)
    return drained_successes, failures, cancelled


def run_pass(
    image_files: list[Path],
    ctx: BatchContext,
    *,
    retry: bool,
    et: ExifToolLike | None,
    crew: Crew | None,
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

    if crew is None:
        return _run_pass_serial(image_files, ctx, retry=retry, et=et)
    if len(image_files) == 1:
        # Nothing to spread across threads (a one-photo session, say). The calling thread takes
        # its helper from the crew's pool, opened the first time and kept for the batch.
        return _run_pass_serial(image_files, ctx, retry=retry, et=None, et_factory=crew.helpers.get)
    return _run_pass_concurrent(
        image_files,
        ctx,
        retry=retry,
        crew=crew,
    )
