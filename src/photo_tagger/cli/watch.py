"""
The ``watch`` command: tag photos as they land in a folder, until Ctrl-C.

``cli.run`` and the pipeline are lazy imports: they load the model SDKs, which cost more than half a
second, and ``--help`` or another command never needs them.
"""

from dataclasses import replace
from typing import Annotated
lazy from collections.abc import Callable
lazy from datetime import datetime
lazy from pathlib import Path

from cyclopts import Parameter
from loguru import logger
from rich.console import Console

from photo_tagger.cli.config_source import CONFIG_SOURCE
from photo_tagger.cli.options import (
    DEFAULT_ARTIFACTS_OPTIONS,
    DEFAULT_DISPLAY_OPTIONS,
    DEFAULT_EXTENSIONS,
    DEFAULT_FILTER_OPTIONS,
    DEFAULT_INFERENCE_OPTIONS,
    DEFAULT_LOG_OPTIONS,
    DEFAULT_OUTPUT_OPTIONS,
    DEFAULT_PACING_OPTIONS,
    DEFAULT_PROVIDER_OPTIONS,
    DEFAULT_RECURSIVE,
    DEFAULT_TELEMETRY_OPTIONS,
    DEFAULT_VIDEO_OPTIONS,
    DEFAULT_WATCH_OPTIONS,
    ArtifactConfig,
    DisplayConfig,
    FilterConfig,
    ImageExtensionsFlag,
    InferenceConfig,
    LogConfig,
    OutputConfig,
    PacingConfig,
    ProviderConfig,
    RunOptions,
    TelemetryConfig,
    VideoConfig,
    WatchConfig,
    WatchInputsFlag,
    WatchRecursiveFlag,
    parse_filter_date,
    validate_pacing,
)
from photo_tagger.cli.reports import note_sidecar_mode_spares_videos
from photo_tagger.cli.telemetry import (
    Beacons,
    show_notice_if_due,
)
from photo_tagger.config import VIDEO_EXTENSIONS, is_video
from photo_tagger.discovery import load_skip_list, parse_extensions, skip_live_photos
from photo_tagger.errors import (
    BatchError,
    PhotoTaggerError,
)
from photo_tagger.metadata.exiftool_io import ExifToolTooOldError
from photo_tagger.settings import resolve_sidecar_mode
from photo_tagger.watch import watch_batches
lazy from photo_tagger.cli import run as cli_run
lazy from photo_tagger.cli.run import RunSetup
lazy from photo_tagger.pipeline import BatchTotals
lazy from photo_tagger.video import ready_for_watch


def watch(  # noqa: PLR0913 - a cyclopts entry point where each arg is a CLI flag group.
    inputs: WatchInputsFlag = None,  # NOSONAR S107
    *,
    image_extensions: ImageExtensionsFlag = DEFAULT_EXTENSIONS,
    recursive: WatchRecursiveFlag = DEFAULT_RECURSIVE,
    watch_config: Annotated[WatchConfig, Parameter(name="*")] = DEFAULT_WATCH_OPTIONS,
    filter_: Annotated[FilterConfig, Parameter(name="*")] = DEFAULT_FILTER_OPTIONS,
    display: Annotated[DisplayConfig, Parameter(name="*")] = DEFAULT_DISPLAY_OPTIONS,
    artifacts: Annotated[ArtifactConfig, Parameter(name="*")] = DEFAULT_ARTIFACTS_OPTIONS,
    provider: Annotated[ProviderConfig, Parameter(name="*")] = DEFAULT_PROVIDER_OPTIONS,
    output: Annotated[OutputConfig, Parameter(name="*")] = DEFAULT_OUTPUT_OPTIONS,
    inference: Annotated[InferenceConfig, Parameter(name="*")] = DEFAULT_INFERENCE_OPTIONS,
    log: Annotated[LogConfig, Parameter(name="*")] = DEFAULT_LOG_OPTIONS,
    telemetry_config: Annotated[TelemetryConfig, Parameter(name="*")] = DEFAULT_TELEMETRY_OPTIONS,
    pacing: Annotated[
        PacingConfig,
        Parameter(name="*", validator=validate_pacing),
    ] = DEFAULT_PACING_OPTIONS,
    video: Annotated[VideoConfig, Parameter(name="*")] = DEFAULT_VIDEO_OPTIONS,
) -> None:
    """
    Watch folders and tag photos as they arrive, until you stop it with Ctrl-C.

    This is the import-time workflow: point it at the folder your card reader, tethered capture, or
    sync client fills, and leave it running. Photos already in the folder are tagged first, then
    each new one as it lands.

    A file is only tagged once it has stopped changing (see ``--settle``), so a photo still being
    copied is left alone until the copy finishes. Scanning is a plain directory listing every
    ``--interval`` seconds, which behaves the same on every platform and over network shares.

    Every flag ``photo-tagger`` itself takes works here too and applies to each batch, with one
    agent, cache, and report file shared by the whole session. Each batch records its own undo
    journal, so ``photo-tagger undo`` puts back the last import rather than every import since the
    watch started. A batch where some photo fails is logged and the watch continues. The photo is
    tried again after 5 minutes, then after longer waits, up to 8 times.

    Examples:
        photo-tagger watch -i ~/Pictures/Inbox

        photo-tagger watch -i ~/Pictures/Inbox -r --interval 10 --skip-tagged
    """
    run = RunOptions(
        provider=provider,
        inference=inference,
        output=output,
        artifacts=artifacts,
        display=display,
        filter_=filter_,
        log=log,
        pacing=pacing,
        telemetry_enabled=telemetry_config.enabled,
        workers=watch_config.workers,
        extensions=image_extensions,
        recursive=recursive,
        inputs=inputs,
        watch=watch_config,
        video=video,
    )
    beacons = Beacons.for_invocation("watch", run, CONFIG_SOURCE.invocation)
    try:
        cli_run.start_run(log)
        folders = cli_run.require_inputs(inputs)
        with cli_run.optional_lock(artifacts.lock_file):
            try:
                _watch_forever(
                    replace(run, inputs=folders),  # NOSONAR S5655 - replace() preserves RunOptions
                    watch_config,
                    beacons,
                )
            except BatchError as exc:
                raise SystemExit(1) from exc  # the batch summary already said what failed
            except PhotoTaggerError as exc:
                # Some errors are logged where they are raised, but not all (a template that does
                # not parse, for one), and an exit 1 with no word is a dead end. One more line is
                # the smaller harm.
                logger.error("run_stopped", error=str(exc))
                raise SystemExit(1) from exc
    except (SystemExit, KeyboardInterrupt) as exc:
        beacons.stopped(exc)
        raise
    except BrokenPipeError as exc:
        # The reader of --json left (see raise_if_output_closed). main() ends that quietly, with no
        # crash beacon to stand for the session. Any other broken pipe is a crash.
        if isinstance(exc.__cause__, BatchError):
            beacons.emit(beacons.session())
        raise


def _watch_forever(run: RunOptions, watch_config: WatchConfig, beacons: Beacons) -> None:
    """Poll *run*'s inputs for new photos and tag each settled batch until interrupted."""
    show_notice_if_due(enabled=beacons.enabled)
    # At the start, not at the first video: a watch left running overnight must not stop hours in
    # for an extra that was never installed. --videos takes videos, and so does a video in --ext.
    console = Console(stderr=True)
    if _scans_videos(run) and not cli_run.video_support_for(run.inputs, console):
        run = _without_videos(run)
    if not parse_extensions(run.scan_extensions()):
        logger.error("no_valid_extensions_provided", raw_input=run.scan_extensions())
        raise SystemExit(1)
    if _scans_videos(run):
        note_sidecar_mode_spares_videos(console, resolve_sidecar_mode(run.output))
    newer_than = parse_filter_date(run.filter_.newer_than)
    older_than = parse_filter_date(run.filter_.older_than)
    cli_run.validate_date_window(run.filter_)
    skip_list_seen = _exists(run.artifacts.skip_from)
    if run.artifacts.skip_from is not None:
        # Each batch reads the list again, and one it cannot read is tried later. Here that is a
        # mistake to report now, before the setup replaces the CSV report of the last run.
        load_skip_list(run.artifacts.skip_from, appended_to=run.artifacts.append_to_skip_file)
    with cli_run.build_run_setup(run, beacons, open_initial_journal=False) as setup:
        setup.share_answers_across_batches()
        _watch_batches(
            run,
            watch_config,
            setup,
            newer_than=newer_than,
            older_than=older_than,
            skip_list_seen=skip_list_seen,
        )
    # Reached only when the watch ended the normal way (Ctrl-C). An error goes up to watch(),
    # which reports the stop, or to main(), whose crash beacon stands for the session instead.
    beacons.emit(beacons.session())


def _readiness_check(run: RunOptions) -> Callable[[Path], bool] | None:
    """Return the check that a settled video opens, for a watch that takes videos."""
    if not _scans_videos(run):
        return None
    return ready_for_watch


def _without_videos(run: RunOptions) -> RunOptions:
    """Return *run* with a scan of photos only: no --videos, and no video type left in --ext."""
    scanned = sorted(parse_extensions(run.extensions))
    photos = [ext.lstrip(".") for ext in scanned if ext.casefold() not in VIDEO_EXTENSIONS]
    return replace(  # NOSONAR S5886 - replace() returns the type of run
        run,
        extensions=",".join(photos),
        video=replace(run.video, videos=False),
    )


def _scans_videos(run: RunOptions) -> bool:
    """Say whether the watch takes videos: --videos, a video type in --ext, or a video by name."""
    scanned = parse_extensions(run.scan_extensions())
    return any(ext.casefold() in VIDEO_EXTENSIONS for ext in scanned) or any(
        is_video(path) for path in run.inputs or ()
    )


def _offer_failed_photos_again(
    image_files: list[Path],
    totals: BatchTotals,
    watcher: watch_batches,
) -> None:
    """Hand back the photos of a batch that a later try may still tag, and name the rest."""
    recoverable = set(totals.failed_files) - set(totals.permanently_failed_files)
    failed = [path for path in image_files if str(path) in recoverable]
    if not failed:
        return
    given_up = watcher.retry_failed(failed)
    if len(failed) > len(given_up):
        logger.info("watch_will_retry_photos", photos=len(failed) - len(given_up))
    if given_up:
        logger.warning("watch_gave_up_on_photos", files=[str(path) for path in given_up])


def _tag_watch_batch(
    image_files: list[Path],
    setup: RunSetup,
    watcher: watch_batches,
    *,
    live_photos_skipped: int = 0,
) -> int:
    """Tag one settled batch; return how many photos it tagged, and survive those that failed."""
    # Each batch is its own run to undo: a watch left running all week must not fold a
    # month of imports into one journal.
    setup.start_journal()
    try:
        cli_run.process_batch(image_files, setup, live_photos_skipped=live_photos_skipped)
    except BatchError as exc:
        cli_run.raise_if_output_closed(exc)
        # run_batch turns a Ctrl-C into an interrupted batch, and that must end the watch.
        if cli_run.was_interrupted(exc):
            raise KeyboardInterrupt from exc
        # One bad batch must not end the watch: the next photo to land deserves its turn.
        logger.error("watch_batch_had_failures", error=str(exc))
        if not isinstance(exc.totals, BatchTotals):
            return 0
        _offer_failed_photos_again(image_files, exc.totals, watcher)
        return exc.totals.success
    return len(image_files)


def _exists(skip_from: Path | None) -> bool:
    """Say whether there is a skip list right now."""
    return skip_from is not None and skip_from.exists()


def _watch_batches(  # noqa: PLR0913 - the parts of one watch passed on from the caller.
    run: RunOptions,
    watch_config: WatchConfig,
    setup: RunSetup,
    *,
    newer_than: datetime | None,
    older_than: datetime | None,
    skip_list_seen: bool,
) -> None:
    """
    Tag each settled batch the watcher yields, until Ctrl-C.

    A skip list that is not there yet is an empty one: the first batch of the resume recipe makes
    it. One that goes away once it was seen (*skip_list_seen*) is a share that dropped or an editor
    in the middle of a save, and a batch without it would write to the photos it names.
    """
    cli_run.log_startup(setup)
    inputs = run.inputs or []
    logger.info(
        "watching_for_new_photos",
        inputs=[str(path) for path in inputs],
        extensions=run.scan_extensions(),
        recursive=run.recursive,
        interval=watch_config.interval,
        settle=watch_config.settle,
    )
    batches = 0
    tagged = 0
    skip_from = run.artifacts.skip_from
    try:
        watcher = watch_batches(
            inputs,
            run.scan_extensions(),
            recursive=run.recursive,
            interval_seconds=watch_config.interval,
            settle_seconds=watch_config.settle,
            is_ready=_readiness_check(run),
        )
        named = cli_run.named_files(inputs)
        for batch in watcher:
            try:
                settled, skipped = (
                    (batch, 0)
                    if run.video.video_live_photos
                    else skip_live_photos(batch, keep=named)
                )
                skip_list_seen = skip_list_seen or _exists(skip_from)
                image_files = cli_run.filter_batch(
                    settled,
                    run,
                    newer_than=newer_than,
                    older_than=older_than,
                    skip_list_seen=skip_list_seen,
                )
                if not image_files:
                    continue
                batches += 1
                tagged += _tag_watch_batch(image_files, setup, watcher, live_photos_skipped=skipped)
                # Again, for the list that this batch made: it can be gone before the next one.
                skip_list_seen = skip_list_seen or _exists(skip_from)
            except ExifToolTooOldError:
                raise  # no later batch can do better: the watch would offer these photos for ever
            except PhotoTaggerError as exc:
                # A batch that could not run at all (a provider gone for a while, a skip list that
                # could not be read) must not end the watch either. Its photos come back in a later
                # batch, or they would wait for the next start of the watch.
                logger.error("watch_batch_failed", error=str(exc), retry_photos=len(batch))
                watcher.retry_later(batch)
    except KeyboardInterrupt:
        logger.info("watch_stopped_by_user", batches=batches, photos=tagged)
