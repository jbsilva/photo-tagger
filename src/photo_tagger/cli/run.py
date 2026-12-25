"""
The run behind ``tag`` and ``watch``: the setup a run builds once, and one batch.

``tag`` processes one batch and ``watch`` a new one whenever photos land, so both build a
:class:`RunSetup` here and hand each batch to :func:`process_batch`.
"""

import contextlib
import sys
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Self
lazy from collections.abc import Callable, Generator, Sequence
lazy from pathlib import Path
lazy from types import TracebackType

from loguru import logger
lazy from pydantic_ai import Agent
lazy from rich.console import Console

from photo_tagger import config_file
from photo_tagger.ai import client_of_agent, close_on_current_loop, create_agent
from photo_tagger.cache import (
    InferenceCache,
    build_cache_namespace,
    build_video_cache_namespace,
    open_cache,
    open_memory_cache,
)
from photo_tagger.cli.options import (
    LogConfig,
    RunOptions,
    resolve_notify,
    to_pacing_plan,
    to_processing_options,
)
from photo_tagger.cli.reports import (
    CsvImageResultSink,
    NDJSONEmitter,
    alert_message,
    combine_image_result_callbacks,
    open_csv_report,
    write_summary_file,
)
from photo_tagger.cli.telemetry import (
    Beacons,
    PhotoStats,
    run_from_totals,
)
from photo_tagger.config import CONFIG_PATH_HINT, MediaKind, default_log_folder, is_video
from photo_tagger.config_file import export_exiftool_path
from photo_tagger.discovery import (
    apply_date_filter,
    apply_skip_file,
    apply_skip_tagged,
    make_skip_list_appender,
    skip_live_photos,
)
from photo_tagger.errors import (
    BatchError,
    ObservabilityError,
    PromptFileError,
    VideoSupportError,
)
from photo_tagger.locking import FileLock, LockHeldError
from photo_tagger.logging_setup import setup_logging
from photo_tagger.metadata.exiftool_io import find_exiftool
from photo_tagger.metadata.undo import UndoJournal, open_journal
from photo_tagger.notify import APP_NAME, notify
from photo_tagger.observability import configure_tracing
from photo_tagger.pacing import Pacer, build_pacer
from photo_tagger.pipeline import BatchTotals, ImageOutcome, ProcessingOptions, run_batch
from photo_tagger.pipeline.pairs import EarlierPhotos
from photo_tagger.progress import batch_progress
from photo_tagger.prompt_context import prompt_with_hint
from photo_tagger.providers import redact_url
from photo_tagger.vocabulary import load_vocabulary, prompt_with_vocabulary
from photo_tagger.vocabulary.sessions import plan_sessions
lazy from photo_tagger.csv_report import CsvReportWriter
lazy from photo_tagger.models import GeneratedMetadata
lazy from photo_tagger.video import video_support


def enable_tracing(log: LogConfig) -> None:
    """
    Switch on OpenTelemetry tracing when ``--otel`` asked for it, or stop with a clear reason.

    Called before any agent exists, because instrumentation is applied to the agent class rather
    than to instances. A failure here ends the run: somebody who passed ``--otel`` wants the traces,
    and silently tagging photos without them wastes the batch they were trying to observe.
    """
    try:
        configure_tracing(
            enabled=log.otel,
            endpoint=log.otel_endpoint,
            include_content=log.otel_content,
        )
    except ObservabilityError as exc:
        logger.error("otel_setup_failed", error=str(exc))
        raise SystemExit(1) from exc


def read_prompt_file(prompt_file: Path | None) -> str:
    """Return the prompt the run sends (see config_file.read_prompt_file), or exit 1 saying why."""
    try:
        text = config_file.read_prompt_file(prompt_file)
    except PromptFileError as exc:
        logger.error(
            "prompt_file_read_failed",
            file=str(prompt_file),
            error=str(exc),
            hint=CONFIG_PATH_HINT,
        )
        raise SystemExit(1) from exc
    if prompt_file is not None:
        logger.info("prompt_file_loaded", file=str(prompt_file), chars=len(text))
    return text


def parse_filter_date(value: str | None, *, flag: str) -> datetime | None:
    """
    Parse an ISO 8601 string from *flag* into a timezone-aware datetime, or None.

    A naive timestamp like ``2024-01-01`` is read as **local** time (matching ``git log --since``
    and ``find -newer`` conventions). The system local zone is attached, and the value is returned
    aware so downstream comparisons with UTC mtimes do the right thing.
    """
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        logger.error("date_filter_parse_failed", flag=flag, value=value, error=str(exc))
        raise SystemExit(1) from exc
    if parsed.tzinfo is not None:
        return parsed
    # datetime.astimezone() on a naive value attaches the system local zone
    # (per the stdlib docs), turning it into a tz-aware value without shifting
    # the wall-clock fields. That is exactly the "user meant their local time"
    # semantics we want here.
    try:
        return parsed.astimezone()
    except (ValueError, OverflowError, OSError) as exc:
        logger.error("date_filter_parse_failed", flag=flag, value=value, error=str(exc))
        raise SystemExit(1) from exc


def validate_date_window(newer_than: datetime | None, older_than: datetime | None) -> None:
    """Reject an inverted ``--newer-than`` / ``--older-than`` window that could match nothing."""
    if newer_than is not None and older_than is not None and newer_than >= older_than:
        logger.error(
            "date_filter_window_inverted",
            newer_than=newer_than.isoformat(),
            older_than=older_than.isoformat(),
        )
        raise SystemExit(1)


def _maybe_str(value: Path | None) -> str | None:
    """Return ``str(value)`` or ``None`` so loguru extras keep a clean type."""
    return str(value) if value is not None else None


def start_run(log: LogConfig) -> None:
    """Set up the log sinks, tracing, and the ExifTool path a tag or watch run needs."""
    log_folder = log.log_folder or default_log_folder()
    try:
        setup_logging(
            file_log_level=log.file_log_level,
            console_log_level=log.console_log_level,
            log_folder=log_folder,
        )
    except OSError as exc:
        # No sink is guaranteed to be active yet (setup_logging removes the default one before it
        # can fail), so this cannot rely on the logger; write directly to stderr like the gui
        # command's own pre-logging error path does.
        sys.stderr.write(f"Could not set up logging at {log_folder}: {exc}\n")
        raise SystemExit(1) from exc
    enable_tracing(log)
    export_exiftool_path()


def require_inputs(inputs: list[Path] | None) -> list[Path]:
    """Return *inputs*, or stop with the hint to pass some when there are none."""
    if not inputs:
        logger.error("no_inputs_provided", hint="Pass one or more --input/-i paths to watch")
        raise SystemExit(1)
    return inputs


@contextlib.contextmanager
def optional_lock(lock_file: Path | None) -> Generator[None]:
    """
    Hold *lock_file* for the run, when one was given, or stop with exit code 1.

    A lock another run holds, or one that cannot be opened (a folder that is not writable, a full
    disk), ends the run with a log line instead of a traceback in the user's terminal.
    """
    with contextlib.ExitStack() as stack:
        if lock_file is not None:
            try:
                stack.enter_context(FileLock(lock_file))
            except LockHeldError as exc:
                logger.error("lock_held_by_other_process", file=str(lock_file), error=str(exc))
                raise SystemExit(1) from exc
            except OSError as exc:
                logger.error("lock_file_open_failed", file=str(lock_file), error=str(exc))
                raise SystemExit(1) from exc
        yield


@dataclass(slots=True)
class RunSetup:
    """
    The collaborators a tagging run builds once and reuses for every batch it processes.

    ``tag`` processes exactly one batch, ``watch`` processes a new one whenever photos land, and
    both want the same agent, cache, and report writers for the whole invocation: reopening them per
    batch would repeat the CSV header and re-prune the cache.

    The undo journal is the exception. A watch can run for days, and one journal for all of it would
    make "undo the import" mean every photo since Tuesday; each batch is its own run, so
    :meth:`start_journal` opens one per batch. ``tag`` has a single batch and never calls it.
    """

    run: RunOptions
    options: ProcessingOptions
    agent: Agent[None, GeneratedMetadata]
    user_prompt: str
    workers: int
    beacons: Beacons
    agent_factory: Callable[[], Agent[None, GeneratedMetadata]] | None
    # Resolved from the two --notify flags, not the group itself: --notify-sound implies --notify,
    # and the batch runner should not have to know that.
    notify_enabled: bool
    notify_sound: bool
    # Builds an agent whose system prompt speaks of a video: one per thread, on the first video.
    video_agent_factory: Callable[[], Agent[None, GeneratedMetadata]] | None = None
    cache: InferenceCache | None = None
    # The cache file in the namespace videos file their answers under; None without a cache file.
    video_cache: InferenceCache | None = None
    csv_writer: CsvReportWriter | None = None
    # None unless the run was asked to slow down. Shared by every batch a watch processes, so the
    # work window carries across batches instead of restarting with each one.
    pacer: Pacer | None = None
    on_image_result: Callable[[ImageOutcome], None] | None = None
    on_success: Callable[[Path], None] | None = None
    journal: UndoJournal | None = None
    # Whether writes are recorded at all, so a rotated journal knows to stay switched off.
    journal_enabled: bool = True
    # The photos of the batches before this one: a watch pairs a RAW with a JPEG that came first.
    earlier: EarlierPhotos = field(default_factory=EarlierPhotos)

    def share_answers_across_batches(self) -> None:
        """
        Keep the model's answers in memory for the whole watch, when there is no cache file.

        A RAW that settles a batch after its JPEG replays the JPEG's answer from the cache. Each
        batch's own in-memory cache went with it, and the RAW paid for a second, different answer.
        """
        if self.cache is None:
            self.cache = open_memory_cache()

    def start_journal(self) -> None:
        """Open a journal for the batch about to run, reporting what the previous one recorded."""
        self._report_journal()
        self.journal = open_journal(datetime.now(tz=UTC), enabled=self.journal_enabled)

    def _report_journal(self) -> None:
        """Log the journal's path once it holds something, so the user can name it to undo."""
        if self.journal is not None and self.journal.entries:
            logger.info(
                "undo_journal_written",
                file=str(self.journal.path),
                entries=self.journal.entries,
            )

    def __enter__(self) -> Self:
        """Enter the run context and return self."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Release all opened resources on exit."""
        self.close()

    def close(self) -> None:
        """Release everything the run opened, ensuring every resource closes even on error."""
        with contextlib.ExitStack() as stack:
            stack.callback(self._report_journal)
            # The agent's HTTP client, used on this thread: left open, its sockets lingered.
            stack.callback(close_on_current_loop, client_of_agent(self.agent))
            if self.csv_writer is not None:
                stack.callback(self.csv_writer.close)
            if self.cache is not None:
                stack.callback(self.cache.close)


def video_support_for(inputs: Sequence[Path] | None, console: Console) -> bool:
    """
    Say whether the run can tag videos; without PyAV, stop only for a video the user named.

    A folder scan takes videos by default, so an install without the video extra (the macOS app
    has none) skips them with one line rather than refusing the folder. A video named with
    --input was asked for, so its run stops with the install hint: a VideoSupportError, a
    PhotoTaggerError, which the commands turn into a clean exit 1.
    """
    try:
        video_support()
    except VideoSupportError as exc:
        if any(is_video(path) for path in inputs or ()):
            raise
        logger.warning("videos_skipped_without_support", reason=str(exc))
        # No markup: the install hint holds "photo-tagger[video]", which rich would eat as a tag.
        console.print(f"Skipping the videos. {exc}.", style="yellow", markup=False)
        return False
    return True


def photos_only(files: Sequence[Path]) -> list[Path]:
    """Return *files* without their videos."""
    return [path for path in files if not is_video(path)]


def named_files(inputs: Sequence[Path]) -> set[Path]:
    """Return the files named on the command line, resolved as discovery lists them."""
    named: set[Path] = set()
    for path in inputs:
        try:
            resolved = path.resolve()
            if resolved.is_file():
                named.add(resolved)
        except OSError:
            continue
    return named


@dataclass(frozen=True, slots=True)
class VideoTriage:
    """The files a run goes on with, and the videos it left out of them, by reason."""

    files: list[Path]
    live_photos_skipped: int = 0
    # Videos a folder scan found while the video extra is missing (see video_support_for).
    videos_without_extra: int = 0


def triage_videos(files: list[Path], run: RunOptions, console: Console) -> VideoTriage:
    """
    Leave out the videos *run* cannot or need not tag: all of them without PyAV, else Live Photos.

    PyAV comes first: without it every video goes, so the ExifTool read that finds Live Photo
    clips would be paid for nothing.
    """
    if not any(is_video(path) for path in files):
        return VideoTriage(files)
    if not video_support_for(run.inputs, console):
        photos = photos_only(files)
        return VideoTriage(photos, videos_without_extra=len(files) - len(photos))
    if run.video.video_live_photos:
        return VideoTriage(files)
    kept, skipped = skip_live_photos(files, keep=named_files(run.inputs or []))
    return VideoTriage(kept, live_photos_skipped=skipped)


def build_run_setup(
    run: RunOptions,
    beacons: Beacons,
    *,
    open_initial_journal: bool = True,
) -> RunSetup:
    """Build the agent, cache, report sinks, pacer, and undo journal shared by every batch."""
    find_exiftool()  # no photo can do without it: stop before the CSV report is replaced
    provider, inference, output, artifacts = run.provider, run.inference, run.output, run.artifacts
    # Raises VocabularyError (a PhotoTaggerError) on an unusable file, which the commands turn into
    # a clean exit 1. Loading it up front means a typo in the path fails before any model call.
    vocabulary = (
        load_vocabulary(output.vocabulary, output_language=inference.output_language)
        if output.vocabulary is not None
        else None
    )
    if vocabulary is not None:
        beacons.settings = replace(beacons.settings, vocabulary_terms=len(vocabulary.terms))
    # Validate processing options (including --set and copyright templates) before touching the
    # network or truncating any report file.
    options = to_processing_options(
        output,
        inference,
        vocabulary=vocabulary,
        retries=provider.retries,
        video=run.video,
    )
    base_prompt = read_prompt_file(artifacts.prompt_file)
    user_prompt = prompt_with_vocabulary(prompt_with_hint(base_prompt, inference.hint), vocabulary)
    # The namespace takes what the user chose (prompt, hint, vocabulary, settings), not the text
    # the code wraps around it, so a different configuration gets a fresh slice of the cache while
    # a reworded prompt template in a new release keeps every entry readable.
    cache_namespace = build_cache_namespace(
        provider.model_name,
        base_prompt=base_prompt,
        hint=inference.hint or "",
        vocabulary=vocabulary.cache_fingerprint() if vocabulary else "",
        temperature=inference.temperature,
        frequency_penalty=inference.frequency_penalty,
        jpeg_dimensions=inference.jpeg_dimensions,
        jpeg_quality=inference.jpeg_quality,
        output_language=inference.output_language,
    )
    video_namespace = build_video_cache_namespace(
        provider.model_name,
        base_prompt=base_prompt,
        hint=inference.hint or "",
        vocabulary=vocabulary.cache_fingerprint() if vocabulary else "",
        temperature=inference.temperature,
        frequency_penalty=inference.frequency_penalty,
        output_language=inference.output_language,
    )
    # A dry run writes nothing, so there is nothing for undo to put back.
    journal_enabled = artifacts.undo_log and not output.dry_run
    notify_enabled, notify_sound = resolve_notify(run.display)
    # Validate the provider and model before opening the cache or truncating the CSV report, and
    # close everything cleanly on any BaseException (including KeyboardInterrupt).
    with contextlib.ExitStack() as cleanup:

        def build_agent(
            *,
            validate: bool = False,
            media: MediaKind = "photo",
        ) -> Agent[None, GeneratedMetadata]:
            # Only the first build checks the model: the worker threads' copies reuse that check.
            return create_agent(
                provider.provider_name,
                provider.model_name,
                api_base_url=provider.api_base_url,
                api_key=provider.api_key,
                retries=provider.retries,
                output_language=inference.output_language,
                validate=validate,
                media=media,
            )

        agent = build_agent(validate=True)
        cache = open_cache(artifacts.cache_file, namespace=cache_namespace)
        if cache is not None:
            cleanup.callback(cache.close)
        csv_writer = open_csv_report(artifacts.csv_file)
        if csv_writer is not None:
            cleanup.callback(csv_writer.close)
        ndjson_emitter = NDJSONEmitter(sys.stdout) if run.display.json_output else None
        csv_sink = CsvImageResultSink(csv_writer) if csv_writer is not None else None
        journal = (
            open_journal(datetime.now(tz=UTC), enabled=journal_enabled)
            if open_initial_journal
            else None
        )
        setup = RunSetup(
            run=run,
            options=options,
            agent=agent,
            # Each --workers thread builds its own agent: one HTTP connection pool shared between
            # the threads' event loops fails a third of the photos.
            agent_factory=build_agent if run.workers > 1 else None,
            video_agent_factory=lambda: build_agent(media="video"),
            user_prompt=user_prompt,
            workers=max(1, run.workers),
            beacons=beacons,
            notify_enabled=notify_enabled,
            notify_sound=notify_sound,
            cache=cache,
            video_cache=cache.in_namespace(video_namespace) if cache is not None else None,
            csv_writer=csv_writer,
            pacer=build_pacer(to_pacing_plan(run.pacing)),
            on_image_result=combine_image_result_callbacks(ndjson_emitter, csv_sink),
            on_success=make_skip_list_appender(artifacts.append_to_skip_file),
            journal=journal,
            journal_enabled=journal_enabled,
        )
        cleanup.pop_all()
        return setup


def log_startup(setup: RunSetup) -> None:
    """Single-shot info log so the run's full configuration is captured up-front."""
    run = setup.run
    provider, inference, artifacts = run.provider, run.inference, run.artifacts
    options = setup.options
    logger.info(
        "starting_photo_tagger",
        inputs=[str(p) for p in (run.inputs or [])],
        extensions=run.extensions,
        model=provider.model_name,
        provider=provider.provider_name,
        api_base_url=redact_url(provider.api_base_url) if provider.api_base_url else None,
        api_key_present=bool(provider.api_key),
        recursive=run.recursive,
        workers=setup.workers,
        prompt_file=_maybe_str(artifacts.prompt_file),
        summary_file=_maybe_str(artifacts.summary_file),
        csv_file=_maybe_str(artifacts.csv_file),
        cache_file=_maybe_str(artifacts.cache_file),
        lock_file=_maybe_str(artifacts.lock_file),
        json_output=run.display.json_output,
        progress_bar=run.display.progress_bar,
        notify=setup.notify_enabled,
        notify_sound=setup.notify_sound,
        telemetry=setup.beacons.enabled,
        skip_from=_maybe_str(artifacts.skip_from),
        append_to_skip_file=_maybe_str(artifacts.append_to_skip_file),
        skip_tagged=run.filter_.skip_tagged,
        newer_than=run.filter_.newer_than,
        older_than=run.filter_.older_than,
        preserve_keywords=options.preserve_existing_kw,
        preserve_title=options.preserve_existing_title,
        preserve_description=options.preserve_existing_description,
        write_description=options.write_description,
        write_title=options.write_title,
        write_keywords=options.write_keywords,
        backup_xmp=options.backup_xmp,
        sidecar_mode=options.sidecar_mode,
        dry_run=options.dry_run,
        max_keywords=options.max_new_keywords,
        vocabulary_terms=len(options.vocabulary.terms) if options.vocabulary else 0,
        vocabulary_strict=options.vocabulary_strict,
        extra_fields=not (options.extra_fields is None or options.extra_fields.is_empty),
        session_gap_minutes=run.output.session_gap_minutes,
        temperature=options.temperature,
        max_tokens=options.max_tokens,
        timeout_seconds=options.timeout_seconds,
        frequency_penalty=options.frequency_penalty,
        jpeg_dimensions=options.jpeg_dimensions,
        jpeg_quality=options.jpeg_quality,
        output_language=inference.output_language,
        hint=inference.hint,
        retries=provider.retries,
        log_folder=str(run.log.log_folder or default_log_folder()),
    )


def process_batch(
    image_files: list[Path],
    setup: RunSetup,
    *,
    live_photos_skipped: int = 0,
    videos_without_extra: int = 0,
) -> None:
    """
    Tag one resolved batch, writing the summary file and firing the telemetry beacon.

    *live_photos_skipped* is how many Live Photo clips discovery left out, for the summary, and
    *videos_without_extra* how many videos went because PyAV is missing.

    Raises :class:`~photo_tagger.errors.BatchError` when any photo fails, which ``tag`` turns into
    exit 1 and ``watch`` logs before waiting for the next batch.
    """
    started_at = datetime.now(tz=UTC)
    stats = PhotoStats()
    plan = plan_sessions(image_files, gap_minutes=setup.run.output.session_gap_minutes)
    # Every photo, until the totals say which: a batch that could not run at all tagged none.
    failed = set(image_files)

    def _on_complete(totals: BatchTotals) -> None:
        # Runs once before run_batch raises, so the summary file is written, the desktop alert
        # raised, and the telemetry beacon fired whether the batch succeeded fully or only
        # partially. A run that half failed is exactly the one worth being called back for.
        totals.live_photos_skipped = live_photos_skipped
        totals.videos_without_extra = videos_without_extra
        failed.intersection_update(map(Path, totals.failed_files))
        notify(
            APP_NAME,
            alert_message(totals),
            enabled=setup.notify_enabled,
            sound=setup.notify_sound,
            # `tag` exits right after this, and `watch` goes back to sleep; either way nothing
            # else is waiting on the few seconds the notifier takes.
            block=True,
        )
        write_summary_file(
            setup.run.artifacts.summary_file,
            totals,
            started_at=started_at,
            model_name=setup.run.provider.model_name,
            provider_name=setup.run.provider.provider_name,
            user_prompt_chars=len(setup.user_prompt),
        )
        setup.beacons.record(
            run_from_totals(
                totals,
                image_files,
                beacons=setup.beacons,
                started_at=started_at,
                stats=stats,
                plan=plan,
            ),
        )

    try:
        with batch_progress(len(image_files), enabled=setup.run.display.progress_bar) as progress:
            run_batch(
                image_files,
                setup.agent,
                setup.options,
                on_success=setup.on_success,
                on_complete=_on_complete,
                user_prompt=setup.user_prompt,
                workers=setup.workers,
                progress=progress,
                cache=setup.cache,
                on_image_result=combine_image_result_callbacks(setup.on_image_result, stats),
                session_plan=plan,
                journal=setup.journal,
                pacer=setup.pacer,
                agent_factory=setup.agent_factory,
                earlier=setup.earlier.snapshot(),
                video_agent_factory=setup.video_agent_factory,
                video_cache=setup.video_cache,
            )
    finally:
        # A failed batch's photos came first all the same: their answers are in the cache.
        setup.earlier.add(image_files, failed=failed)


def write_empty_summary(
    run: RunOptions,
    *,
    live_photos_skipped: int = 0,
    videos_without_extra: int = 0,
) -> None:
    """
    Write a summary of zero photos for a run that found nothing left to tag.

    Without it, ``--summary-file`` keeps the numbers of the last run that did tag, and a script that
    reads it after an incremental rerun counts those photos twice. No prompt was sent, so
    ``user_prompt_chars`` is 0.
    """
    write_summary_file(
        run.artifacts.summary_file,
        BatchTotals(
            workers=run.workers,
            dry_run=run.output.dry_run,
            live_photos_skipped=live_photos_skipped,
            videos_without_extra=videos_without_extra,
        ),
        started_at=datetime.now(tz=UTC),
        model_name=run.provider.model_name,
        provider_name=run.provider.provider_name,
        user_prompt_chars=0,
    )


def filter_batch(
    image_files: list[Path],
    run: RunOptions,
    *,
    newer_than: datetime | None,
    older_than: datetime | None,
    skip_list_seen: bool = False,
) -> list[Path]:
    """
    Apply the skip list, the date window, and --skip-tagged to a resolved batch.

    A missing skip list is an empty one, or an error when an earlier batch has seen it
    (*skip_list_seen*).
    """
    image_files = apply_skip_file(
        image_files,
        run.artifacts.skip_from,
        appended_to=run.artifacts.append_to_skip_file,
        must_exist=skip_list_seen,
    )
    image_files = apply_date_filter(image_files, newer_than=newer_than, older_than=older_than)
    return apply_skip_tagged(image_files, skip_tagged=run.filter_.skip_tagged)


def was_interrupted(error: BatchError) -> bool:
    """Say whether *error* reports a batch that a Ctrl-C cut short."""
    return isinstance(error.totals, BatchTotals) and error.totals.interrupted


def raise_if_output_closed(error: BatchError) -> None:
    """
    Raise BrokenPipeError when the batch of *error* stopped because the ``--json`` reader left.

    Any other write to a closed stdout raises it too, and main() ends the run for all of them.
    """
    if isinstance(error.totals, BatchTotals) and error.totals.output_closed:
        raise BrokenPipeError from error
