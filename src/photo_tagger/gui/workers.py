# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The background jobs the window runs: one QObject per job, each moved onto its own QThread.

A worker talks to the window only through Qt signals and never touches a widget, and the pipeline
code it calls is not Qt-aware. Generation, saving, grid thumbnails, the metadata scan, shoot
harmonization, the vocabulary build, and the folder watch each get their own, so one never waits on
another.
"""

from dataclasses import replace
from itertools import batched, islice
lazy from collections.abc import Callable, Iterable, Iterator, Mapping
lazy from pathlib import Path

from exiftool.exceptions import ExifToolException
from loguru import logger
from PySide6.QtCore import QObject, Signal
lazy from pydantic_ai import Agent

from photo_tagger.ai import close_thread_loop
from photo_tagger.cache import (
    InferenceCache,
    open_cache,
    open_memory_cache,
)
from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE, DEFAULT_RETRIES, MediaKind, ProviderName
from photo_tagger.discovery import skip_live_photos
from photo_tagger.errors import MetadataReadError, PhotoTaggerError, ProviderError
from photo_tagger.failures import classify_failure, failure_type, is_permanent_failure
from photo_tagger.gui.services import GuiServices
from photo_tagger.gui_state.files import takes_videos
from photo_tagger.gui_state.items import Proposal
from photo_tagger.gui_state.opening import OpenNeeds, OpenReads
from photo_tagger.gui_state.pacing import pacing_status_text
from photo_tagger.gui_state.previews import preview_jpeg
from photo_tagger.gui_state.runs import (
    GUI_GENERATE_RETRIES,
    GenerateOptions,
    WatchSettings,
    cache_namespace,
    video_cache_namespace,
)
from photo_tagger.gui_state.saving import (
    SaveJob,
    SaveOptions,
    save_changes,
    with_changes_landed,
    with_targets_written,
    write_save_job,
)
from photo_tagger.gui_state.vocabulary import HarmonizeResult, harmonize_sessions
from photo_tagger.i18n import _, ngettext
from photo_tagger.metadata import (
    FieldSources,
    find_live_photo_videos,
    iter_field_presence,
    read_caption_values,
    read_field_sources,
    read_image_context,
    read_metadata_sources,
)
from photo_tagger.metadata.undo import UndoJournal, WriteRecord, settle_journal, undo_run
from photo_tagger.metadata.write_plan import existing_sidecar
from photo_tagger.pacing import Pacer, PacingPlan, build_pacer
from photo_tagger.pipeline import AnalysisCallbacks, AnalysisConfig, Analyzer
from photo_tagger.pipeline.pairs import jpegs_first, raw_jpeg_pairs
from photo_tagger.prompt_context import prompt_with_hint
from photo_tagger.providers import error_text, get_backend, scrubbed_traceback
from photo_tagger.vocabulary import Vocabulary, prompt_with_vocabulary
from photo_tagger.vocabulary.build import (
    BuildCallbacks,
    VocabularyBuildRequest,
    build_vocabulary,
)
from photo_tagger.vocabulary.organize import organize
from photo_tagger.watch import watch_batches
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike
lazy from photo_tagger.models import GeneratedMetadata
lazy from photo_tagger.video import ready_for_watch
lazy from photo_tagger.vocabulary.trim import TrimRules


_THUMB_MAX = 200  # pixels for the grid thumbnails the model never sees
# How many photos a save reads the copyright tags of at a time, right before it writes them. A read
# cannot be cut short, and closing the window waits for it: on a slow share, for as long as this
# many take.
_FIELD_READ_BATCH = 20


class GenerateWorker(QObject):
    """
    Generates AI proposals for a list of photos off the UI thread.

    For each photo it reads the existing metadata, builds the same contextual prompt as the CLI,
    runs the model, and emits a :class:`~photo_tagger.gui_state.items.Proposal`. All communication
    with the window is via Qt signals; widgets are never touched here.
    """

    started = Signal(int)
    file_done = Signal(object)  # Proposal
    file_failed = Signal(
        str,
        str,
        str,
        str,
        bool,
    )  # path, error message, failure kind, exception type, permanent
    failed_usage = Signal(
        int,
        int,
        int,
    )  # input_tokens, output_tokens, total_tokens burned on retry
    resting = Signal(str)  # status line for a pacing rest
    finished = Signal()

    def __init__(  # noqa: PLR0913 - the connection inputs plus one options value.
        self,
        provider: ProviderName,
        model: str,
        api_base_url: str | None,
        paths: list[Path],
        *,
        api_key: str | None = None,
        cache_file: Path | None = None,
        options: GenerateOptions | None = None,
        services: GuiServices | None = None,
    ) -> None:
        """
        Store the run parameters; nothing happens until :meth:`run`.

        *options* says how the run behaves (see
        :class:`~photo_tagger.gui_state.runs.GenerateOptions`).
        Its *refresh* reads past the cache and stores what comes back, for a run whose whole point
        is that the cached answer is the one it is unhappy with. Its *pacing* is followed per run: a
        window starts with this run and is forgotten when it ends, so a quick Generate on a handful
        of photos never waits. A watch batch gets the watch's own *pacer* instead, and pauses it at
        the end. *services* reach the model and ExifTool (see :class:`GuiServices`).
        """
        super().__init__()
        options = options or GenerateOptions()
        self._services = services or GuiServices.real()
        self._provider = provider
        self._model = model
        self._api_base_url = api_base_url
        self._paths = paths
        self._api_key = api_key
        self._cache_file = cache_file
        self._output_language = options.output_language
        self._hints = dict(options.hints)
        self._vocabulary = options.vocabulary
        self._vocabulary_strict = options.vocabulary_strict
        self._repair_language = options.repair_language
        self._refresh = options.refresh
        self._pair_raw_jpeg = options.pair_raw_jpeg
        self._earlier = options.earlier
        # Borrowed from the watch, which closes it: the analyzer must not (see run).
        self._shared_cache = options.shared_cache
        self._namespace = cache_namespace(model, options)
        self._video_namespace = video_cache_namespace(model, options)
        self._video_frames = options.video_frames
        self._video_sheet_size = options.video_sheet_size
        self._video_layout = options.video_layout
        # The photos whose own answer this run got (no hint), so their paired RAWs can replay it.
        self._answered: set[Path] = set()
        self._jpeg_dimensions = options.jpeg_dimensions
        self._jpeg_quality = options.jpeg_quality
        self._temperature = options.temperature
        self._max_tokens = options.max_tokens
        self._timeout_seconds = options.timeout_seconds
        self._frequency_penalty = options.frequency_penalty
        self._retries = GUI_GENERATE_RETRIES if options.retries is None else options.retries
        self._max_new_keywords = options.max_new_keywords
        self._max_keyword_depth = options.max_keyword_depth
        # A photo's own hint goes after this one (see _config).
        self._base_prompt = prompt_with_hint(options.user_prompt, options.run_hint)
        # The vocabulary listing rides in the user prompt (so the model prefers those terms in the
        # first place), which also puts it in the cache namespace below: swapping vocabularies
        # starts a fresh slice instead of replaying keywords chosen under the old one.
        self._prompt = prompt_with_vocabulary(self._base_prompt, options.vocabulary)
        self._pacing = options.pacing
        self._shared_pacer = options.pacer
        self._pacer: Pacer | None = None
        # What a shared pacer had already rested before this run, so the run reports its own share.
        self._rested_before = (0.0, 0)
        self._rest_announced = False
        self._stop = False

    def rest_totals(self) -> tuple[float, int]:
        """Return the seconds this run rested and how many rests it took."""
        if self._pacer is None:
            return 0.0, 0
        seconds, rests = self._rested_before
        return self._pacer.rested_seconds - seconds, self._pacer.rests_taken - rests

    def stop(self) -> None:
        """
        Ask the loop to stop before starting the next photo.

        The model call for the photo already in flight runs to completion (there is no way to
        interrupt a blocking request), so cancellation takes effect at the next photo boundary. A
        run that is resting wakes up instead of waiting the rest out.
        """
        self._stop = True
        if self._pacer is not None:
            self._pacer.cancel()

    def _announce_rest(self, reason: str, seconds: float) -> None:
        """Tell the window a rest has started, so it can say so instead of looking wedged."""
        plan = self._pacing or PacingPlan()
        self._rest_announced = True
        self.resting.emit(
            pacing_status_text(
                reason,
                seconds,
                duty_percent=plan.duty_percent,
                resume_percent=plan.resume_percent,
            ),
        )

    def _start_pacer(self) -> None:
        """Take up the watch's pacer, or build this run's own when it is paced at all."""
        if self._shared_pacer is not None:
            self._pacer = self._shared_pacer
            self._pacer.listen(self._announce_rest)
            self._rested_before = (self._pacer.rested_seconds, self._pacer.rests_taken)
        elif self._pacing is not None:
            self._pacer = build_pacer(self._pacing, on_rest=self._announce_rest)

    def _may_start_next(self) -> bool:
        """
        Let a paced run rest before the next photo; False means the run is stopping.

        The blank line at the end is how the window learns the rest is over and puts its own status
        text back.
        """
        if self._pacer is None:
            return True
        self._rest_announced = False
        proceed = self._pacer.wait_before_next()
        if self._rest_announced:  # NOSONAR - wait_before_next sets this via the on_rest callback.
            self.resting.emit("")
        return proceed

    def _scrubbed(self, exc: BaseException) -> str:
        """
        Return the text of *exc* with every URL secret and the API key hidden.

        The key the request carried, which is the provider's environment variable when the field is
        blank: a proxy can echo either back.
        """
        return error_text(exc, api_key=resolved_key(self._provider, self._api_key))

    def _scrubbed_traceback(self, exc: BaseException) -> str:
        """
        Return *exc*'s traceback, its causes included, with the same secrets hidden.

        Not logger.exception: an SDK error's cause quotes the request URL, and the traceback it logs
        carries that cause as it is.
        """
        return scrubbed_traceback(exc, api_key=resolved_key(self._provider, self._api_key))

    def _fail_paths(self, paths: Iterable[Path], exc: Exception, *, permanent: bool) -> None:
        """Emit file_failed for every path in *paths* with the same error classification."""
        kind, err_type = classify_failure(exc), failure_type(exc)
        # The window shows this and the CSV export keeps it: no URL secret or key may ride along.
        message = self._scrubbed(exc)
        for path in paths:
            self.file_failed.emit(str(path), message, kind, err_type, permanent)

    def _pair(self, analyzer: Analyzer, et: ExifToolLike) -> None:
        """
        Give *analyzer* the RAW+JPEG pairs of the batch, and put each RAW right after its JPEG.

        A pair shares its answer through the cache, as in the CLI, so a run without a cache file
        opens one in memory. The analyzer owns it and closes it with the rest.
        """
        if not self._pair_raw_jpeg:
            return
        stand_ins = raw_jpeg_pairs(self._paths, earlier=self._earlier, et=et)
        if not stand_ins:
            return
        analyzer.stand_ins = stand_ins
        self._paths = jpegs_first(self._paths, stand_ins)
        if analyzer.cache is None:
            analyzer.cache = open_memory_cache()

    def _run_batch(self, analyzer: Analyzer) -> None:
        """Analyze every photo in the batch through one shared ExifTool helper."""
        emitted = 0
        try:
            with self._services.open_exiftool() as helper:
                self._pair(analyzer, helper)
                for path in self._paths:
                    if self._stop or not self._may_start_next():
                        break
                    try:
                        proposal = self._generate_one(analyzer, path, et=helper)
                    except Exception as exc:  # noqa: BLE001 - one photo failure never stops batch.
                        logger.error(
                            "gui_generate_failed",
                            file=path.name,
                            error=self._scrubbed(exc),
                            traceback=self._scrubbed_traceback(exc),
                        )
                        self._fail_paths([path], exc, permanent=is_permanent_failure(exc))
                    else:
                        self.file_done.emit(proposal)
                    emitted += 1
        except Exception as exc:  # noqa: BLE001 - any ExifTool startup/shutdown error fails batch.
            logger.error(
                "gui_generate_exiftool_failed",
                error=self._scrubbed(exc),
                traceback=self._scrubbed_traceback(exc),
            )
            self._fail_paths(self._paths[emitted:], exc, permanent=True)

    def _build_agent(self, media: MediaKind = "photo") -> Agent[None, GeneratedMetadata]:
        """Build an agent for this run's model, told about a photo or a video."""
        return self._services.create_agent(
            self._provider,
            self._model,
            api_base_url=self._api_base_url,
            api_key=self._api_key,
            retries=self._retries,
            output_language=self._output_language,
            media=media,
        )

    def run(self) -> None:
        """Build the agent once, then generate a proposal per photo through one shared ExifTool."""
        try:
            agent = self._build_agent()
        except Exception as exc:  # noqa: BLE001
            # Not just PhotoTaggerError: an exception escaping this slot on the worker thread
            # means `finished` never fires, so the window stays in the "running" state (buttons
            # disabled, photos stuck at "working...") for the rest of the session.
            logger.error(
                "gui_agent_construction_failed",
                error=self._scrubbed(exc),
                traceback=self._scrubbed_traceback(exc),
            )
            self._fail_paths(self._paths, exc, permanent=is_permanent_failure(exc))
            self.finished.emit()
            return

        # Owned: the analyzer closes the cache, the agent's client, and this thread's loop.
        analyzer = Analyzer(
            agent,
            self._config(),
            owned=True,
            # Built on the first video only: a batch of photos asks for no second agent.
            video_agent_factory=lambda: self._build_agent("video"),
        )
        self._start_pacer()
        try:
            analyzer.cache = self._open_cache() or self._shared_cache
            if analyzer.cache is not None:
                # A view on the same file or memory: closing it closes nothing.
                analyzer.video_cache = analyzer.cache.in_namespace(self._video_namespace)
            self.started.emit(len(self._paths))
            self._run_batch(analyzer)
        finally:
            if analyzer.cache is self._shared_cache:
                analyzer.cache = None  # the watch's own, closed when the watch stops
            analyzer.close()
            if self._shared_pacer is not None:
                # Detach this worker's callback before releasing it so the watch's pacer never
                # calls into a deleted QObject, and pause the work clock until the next batch.
                self._shared_pacer.listen(None)
                self._shared_pacer.pause()
            # Unconditional, for the reason given above: whatever went wrong, the window has to
            # hear that the run is over, or it stays in the "running" state (buttons disabled,
            # photos stuck at "working...") for the rest of the session. Opening the cache and
            # emitting `started` used to sit outside this, so a failure in either left it stuck.
            self.finished.emit()

    def _open_cache(self) -> InferenceCache | None:
        """Open the result cache for this run, degrading to no cache on any failure."""
        # The same key the CLI builds, so both frontends share cached results. A photo's own hint
        # never reaches it: a hinted photo skips the cache (see _generate_one).
        return open_cache(self._cache_file, namespace=self._namespace)

    def _config(self, hint: str = "", *, refresh: bool | None = None) -> AnalysisConfig:
        """
        Return the run's analysis settings, with a photo's own *hint* when it has one.

        *refresh* replaces the run's own for one photo: a RAW whose JPEG this run already asked
        replays that fresh answer instead of reading past it.
        """
        return AnalysisConfig(
            user_prompt=self._prompt,
            raw_user_prompt=self._base_prompt,
            output_language=self._output_language,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            timeout_seconds=self._timeout_seconds,
            frequency_penalty=self._frequency_penalty,
            jpeg_dimensions=self._jpeg_dimensions,
            jpeg_quality=self._jpeg_quality,
            retries=self._retries,
            repair_language=self._repair_language,
            vocabulary=self._vocabulary,
            vocabulary_strict=self._vocabulary_strict,
            max_new_keywords=self._max_new_keywords,
            max_keyword_depth=self._max_keyword_depth,
            hint=hint,
            bypass_cache_read=self._refresh if refresh is None else refresh,
            bypass_cache_all=bool(hint),
            video_frames=self._video_frames,
            video_sheet_size=self._video_sheet_size,
            video_layout=self._video_layout,
        )

    def _generate_one(
        self,
        analyzer: Analyzer,
        path: Path,
        *,
        et: ExifToolLike | None = None,
    ) -> Proposal:
        """Analyze *path* through the shared core pipeline and wrap the result as a Proposal."""
        hint = self._hints.get(str(path), "").strip()
        config = self._config(hint) if hint else None
        if analyzer.stand_ins.get(path) in self._answered:
            config = self._config(hint, refresh=False)
        analysis = analyzer.analyze(
            path,
            config=config,
            et=et,
            callbacks=AnalysisCallbacks(
                on_failed_usage=lambda usage: self.failed_usage.emit(*usage),
            ),
        )
        if not hint:
            self._answered.add(path)
        context = analysis.context
        inference = analysis.inference
        return Proposal(
            path=path,
            existing_title=context.existing_title,
            existing_description=context.existing_description,
            existing_keywords=context.existing_keywords,
            title=inference.title,
            description=inference.description,
            keywords=analysis.keywords,
            camera_info=dict(context.camera_info),
            location_tags=dict(context.location_tags),
            gps_position=context.gps_position,
            existing_copyright=context.existing_copyright,
            existing_captions=dict(context.captions) or None,
            from_cache=analysis.from_cache,
            replayed=analysis.replayed,
            input_tokens=inference.input_tokens,
            output_tokens=inference.output_tokens,
            total_tokens=inference.total_tokens,
            seconds=inference.seconds,
            vocabulary_mapped=analysis.vocabulary_mapped,
            vocabulary_dropped=analysis.vocabulary_dropped,
            foreign_terms=analysis.foreign_terms,
            hinted=bool(hint),
            repaired=analysis.repaired,
        )


class SaveWorker(QObject):
    """
    Writes the resolved metadata for a list of photos off the UI thread.

    Saving a large batch is minutes of ExifTool work: doing it in the click handler froze the window
    (the OS "busy" cursor and nothing else), which reads as a crash. Here each write reports back by
    signal so the window can tick its progress bar and stay responsive.

    One ExifTool process serves the whole batch, the same way the CLI's batch reads do, instead of
    spawning one per photo.
    """

    file_done = Signal(str, bool, object, bool)  # path, write succeeded, resolved SaveJob, kept
    finished = Signal()

    def __init__(
        self,
        jobs: list[SaveJob],
        *,
        options: SaveOptions,
        journal: UndoJournal | None = None,
        services: GuiServices | None = None,
        seed_raws: Mapping[Path, Path] | None = None,
    ) -> None:
        """
        Store the resolved write jobs and the save options; nothing runs until run.

        *seed_raws* maps each JPEG in the window to the RAW of the same name (see
        :func:`~photo_tagger.metadata.write_plan.raws_by_jpeg`).
        """
        super().__init__()
        self._services = services or GuiServices.real()
        self._jobs = jobs
        self._options = options
        self._journal = journal
        self._seed_raws = seed_raws
        self._emitted = 0
        self._stop = False

    def stop(self) -> None:
        """Ask the loop to stop before the next photo; the write in flight finishes."""
        self._stop = True

    def run(self) -> None:
        """Write every job through one shared ExifTool, then report the batch as finished."""
        try:
            with self._services.open_exiftool() as helper:
                self._write_all(helper)
        except Exception as exc:  # noqa: BLE001
            # Per-photo failures are handled in the loop, so this is ExifTool itself failing to
            # start or shut down. Report whatever never got a result as failed, or the window would
            # wait forever for photos that can no longer be written.
            logger.exception("gui_save_batch_failed", error=str(exc))
            for job in self._jobs[self._emitted :]:
                self.file_done.emit(
                    str(job.path),
                    False,  # noqa: FBT003 - Qt signal argument
                    job,
                    False,  # noqa: FBT003 - Qt signal argument
                )
        self.finished.emit()

    def _field_sources(
        self,
        helper: ExifToolLike,
        jobs: Iterable[SaveJob],
    ) -> tuple[dict[Path, FieldSources], set[Path]]:
        """
        Read the tags that the copyright templates need for *jobs*.

        Return the sources, and the photos whose tags could not be read: a notice that could not be
        read would be taken for none and written over, so those photos are not saved. Skipped
        entirely when no copyright is configured, so the usual save still costs exactly one ExifTool
        write per photo and nothing else.
        """
        fields = self._options.extra_fields
        if fields is None or fields.is_empty:
            return {}, set()
        unreadable: dict[Path, str] = {}
        sources = read_field_sources(
            [job.path for job in jobs],
            fields.source_tags,
            et=helper,
            unreadable=unreadable,
        )
        for path, reason in unreadable.items():
            logger.warning("gui_field_read_failed", file=path.name, error=reason)
        return sources, set(unreadable)

    def _write_all(self, helper: ExifToolLike) -> None:
        """
        Write each job in turn, one photo's failure never stopping the rest.

        The copyright tags are read a few photos at a time: read for the whole save at its start,
        a notice that another app added to a later photo meanwhile was written over.
        """
        for jobs in batched(self._jobs, _FIELD_READ_BATCH, strict=False):
            if self._stop:
                return
            self._write_jobs(helper, jobs)

    def _write_jobs(self, helper: ExifToolLike, jobs: Iterable[SaveJob]) -> None:
        """Read what the copyright needs of *jobs*, then write them until the save is stopped."""
        sources, unreadable = self._field_sources(helper, jobs)
        for job in jobs:
            if self._stop:
                return
            resolved_job = job
            kept = False
            ok, targets = False, []
            try:
                if job.path not in unreadable:
                    changes = save_changes(job, self._options, sources)
                    ok, targets, landed = write_save_job(
                        job.path,
                        changes,
                        self._options,
                        et=helper,
                        journal=self._journal,
                        seed_raws=self._seed_raws,
                    )
                    resolved_job = with_changes_landed(job, landed)
                    kept = landed.is_empty()
            except Exception as exc:  # noqa: BLE001 - one photo's failure never stops the batch.
                logger.exception("gui_save_failed", file=job.path.name, error=str(exc))
                ok, targets = False, []
            self._emitted += 1
            resolved_job = with_targets_written(resolved_job, targets)
            self.file_done.emit(str(job.path), ok, resolved_job, kept)


def resolved_key(provider: ProviderName, typed: str | None) -> str | None:
    """
    Return the key a request to *provider* carries: the one typed, else its env variable.

    Never raises: it runs inside error handlers, and an unknown provider there would escape them
    and leave the window waiting for a worker that never reports its end.
    """
    try:
        return get_backend(provider).resolve_api_key(typed)
    except PhotoTaggerError:
        return typed


class ThumbnailWorker(QObject):
    """
    Decodes grid thumbnails, or the detail pane's preview, off the UI thread.

    Each thumbnail is a small JPEG (the same RAW-aware loader the model uses, at a tiny size). The
    bytes are emitted back to the main thread, which builds the QPixmap there (QPixmap must not be
    created off the GUI thread). :meth:`stop` lets the window abandon a folder's load when the user
    navigates away.
    """

    ready = Signal(str, bytes)  # path, JPEG bytes
    finished = Signal()

    def __init__(
        self,
        paths: list[Path],
        *,
        max_size: int = _THUMB_MAX,
        sheet_frames: int | None = None,
    ) -> None:
        """
        Store the paths to decode, and the longest edge; nothing runs until :meth:`run`.

        A video shows one frame, or with *sheet_frames* (the detail pane) its contact sheet.
        """
        super().__init__()
        self._paths = paths
        self._max_size = max_size
        self._sheet_frames = sheet_frames
        self._stop = False

    def stop(self) -> None:
        """Ask the loop to stop before the next thumbnail."""
        self._stop = True

    def run(self) -> None:
        """Decode each thumbnail and emit its bytes, until done or stopped."""
        for path in self._paths:
            if self._stop:
                break
            try:
                data = preview_jpeg(path, max_size=self._max_size, sheet_frames=self._sheet_frames)
            except Exception as exc:  # noqa: BLE001
                logger.warning("gui_thumbnail_failed", file=path.name, error=str(exc))
                continue
            self.ready.emit(str(path), data)
        self.finished.emit()


class OpenReadWorker(QObject):
    """
    Reads what opening one photo needs from its file, off the UI thread.

    One ExifTool serves every read the photo needs. They used to run in the click handler, and on a
    network share or under Windows each click froze the window for a second or more. The result goes
    back by signal as an :class:`OpenReads`, which the window folds into the photo.
    """

    done = Signal(str, int, object)  # path, the photo's reads epoch at the start, OpenReads
    finished = Signal()

    def __init__(
        self,
        path: Path,
        needs: OpenNeeds,
        *,
        field_tags: tuple[str, ...],
        epoch: int,
        services: GuiServices | None = None,
    ) -> None:
        """Store what to read; nothing runs until :meth:`run`."""
        super().__init__()
        self._services = services or GuiServices.real()
        self._path = path
        self._needs = needs
        self._field_tags = field_tags
        self._epoch = epoch
        self._reads = OpenReads()

    def run(self) -> None:
        """Read every part the photo needs, then report what was found."""
        self._reads = OpenReads()
        try:
            with self._services.open_exiftool() as et:
                self._read(et)
        except (OSError, ExifToolException) as exc:
            # ExifTool missing, too old, or not starting: the photo still opens, with saving
            # held back, as for a photo whose metadata could not be read.
            logger.warning("gui_metadata_read_failed", file=self._path.name, error=str(exc))
            self._reads = replace(self._reads, failure=str(exc))
        except Exception as exc:  # noqa: BLE001 - anything else must still end the read below.
            # Without done, the photo stayed in its reading state for good, its fields off, and no
            # other photo's read started either.
            logger.exception("gui_metadata_read_crashed", file=self._path.name, error=str(exc))
            self._reads = replace(self._reads, failure=str(exc))
        self.done.emit(str(self._path), self._epoch, self._reads)
        self.finished.emit()

    def _read(self, et: ExifToolLike | None) -> None:
        """Read the parts in turn into ``_reads``, so a failure keeps the ones read before it."""
        needs, path = self._needs, self._path
        try:
            # Strict: a photo whose metadata cannot be read must not seed an empty working copy, or
            # a save would replace the keywords it already has. Asked for a generated photo too,
            # which needs only the rest: its share may be gone since.
            context = read_image_context(path, et=et, field_tags=self._field_tags, strict=True)
        except MetadataReadError as exc:
            logger.warning("gui_metadata_read_failed", file=path.name, error=str(exc))
            self._reads = replace(self._reads, unreadable=str(exc))
            # Nothing more to read: the non-strict readers below return empty answers for a file
            # they cannot read, and the window would then take those as read for good.
            return
        self._reads = replace(self._reads, context=context, field_sources=context.field_sources)
        if needs.load or needs.captions:
            self._reads = replace(self._reads, captions=read_caption_values(path, et=et))
        if needs.sources:
            self._reads = replace(self._reads, sources=read_metadata_sources(path, et=et))


class MetadataScanWorker(QObject):
    """
    Reads which metadata fields each photo already carries, off the UI thread.

    The read is chunked, so each small batch of photos lands in the tree's Tagged column as it is
    read rather than all at once at the end, and the scan can be stopped between batches. That is
    what makes a few thousand photos on a network share bearable: the read runs for minutes there,
    and it is also what "Uncheck Already Tagged" waits on. Failures degrade to a partial report.
    """

    done = Signal(object)  # dict[str, set[str]]: path -> present fields, one batch at a time
    sidecars = Signal(object)  # dict[str, bool]: path -> has an XMP sidecar, for the same batch
    progress = Signal(int, int)  # photos read so far, photos in this scan
    finished = Signal()

    def __init__(self, paths: list[Path]) -> None:
        """Store the paths to scan; nothing runs until :meth:`run`."""
        super().__init__()
        self._paths = paths
        self._dropped: frozenset[Path] = frozenset()
        self._position = 0  # how far _live_paths has walked the list
        self._skipped = 0  # of those, how many had been removed from the list
        # Which photos of the batch being read have a sidecar. A paint of the list must not look: on
        # a network share, that froze the window while thousands of photos were added.
        self._sidecars: dict[str, bool] = {}
        self._stop = False

    def stop(self) -> None:
        """
        Ask the scan to stop after the batch it is on.

        One batched exiftool call cannot be interrupted mid-flight, so stopping takes effect at the
        next batch boundary rather than immediately.
        """
        self._stop = True

    def drop(self, paths: Iterable[Path]) -> None:
        """
        Leave these photos unread: they left the list after the scan started.

        The scan works from the list it was handed, so removing a folder of 19000 photos used to
        read all of them anyway. Rebinding the set instead of mutating it is what makes this safe to
        call from the UI thread while the scan thread reads it.
        """
        self._dropped = self._dropped | frozenset(paths)

    def _live_paths(self) -> Iterator[Path]:
        """Yield the paths still in the list, re-reading :meth:`drop` between photos."""
        for position, path in enumerate(self._paths, start=1):
            self._position = position
            if path in self._dropped:
                self._skipped += 1
            else:
                self._sidecars[str(path)] = existing_sidecar(path) is not None
                yield path

    def _total(self) -> int:
        """
        Count the photos this scan will read in all, removals taken out.

        Ahead of the cursor the removed photos have not been walked past yet, so they have to be
        counted here; otherwise a folder removed early would keep padding the progress bar for the
        rest of the scan.
        """
        if not self._dropped:
            return len(self._paths)
        ahead = islice(self._paths, self._position, None)
        return len(self._paths) - self._skipped - sum(1 for path in ahead if path in self._dropped)

    def run(self) -> None:
        """Emit each batch of per-path field sets as it is read, until done or stopped."""
        scanned = 0
        self.progress.emit(scanned, len(self._paths))
        try:
            for batch in iter_field_presence(self._live_paths()):
                scanned += batch.scanned
                found, self._sidecars = self._sidecars, {}
                self.sidecars.emit(found)
                if batch.presence:
                    self.done.emit({str(p): set(f) for p, f in batch.presence.items()})
                self.progress.emit(scanned, self._total())
                if self._stop:
                    break
        except Exception as exc:  # noqa: BLE001
            # The scan is a convenience; a broken exiftool must not take the window down.
            logger.warning("gui_metadata_scan_failed", error=str(exc))
        self.finished.emit()


class HarmonizeWorker(QObject):
    """
    Groups the finished proposals into shoots and harmonizes each one, off the UI thread.

    Grouping reads every photo's capture time through exiftool, which is a batched read but not an
    instant one, so it does not belong in a click handler. The window applies the returned keywords
    to its items when the result arrives.
    """

    done = Signal(object)  # HarmonizeResult
    finished = Signal()

    def __init__(
        self,
        keywords_by_path: dict[Path, list[str]],
        *,
        gap_minutes: float,
        output_language: str,
        vocabulary: Vocabulary | None = None,
        only: set[Path] | None = None,
    ) -> None:
        """Store the generated keywords to harmonize; nothing runs until :meth:`run`."""
        super().__init__()
        self._keywords = keywords_by_path
        self._only = only
        self._gap_minutes = gap_minutes
        self._output_language = output_language
        self._vocabulary = vocabulary

    def run(self) -> None:
        """Harmonize every session and emit the result, degrading to no change on failure."""
        try:
            result = harmonize_sessions(
                self._keywords,
                gap_minutes=self._gap_minutes,
                output_language=self._output_language,
                user_vocabulary=self._vocabulary,
                only=self._only,
            )
        except Exception as exc:  # noqa: BLE001
            # Harmonization is a refinement of proposals that are already usable; a broken
            # exiftool must not cost the user the run they just waited for.
            logger.exception("gui_harmonize_failed", error=str(exc))
            result = HarmonizeResult()
        self.done.emit(result)
        self.finished.emit()


class VocabularyBuildWorker(QObject):
    """
    Builds a controlled vocabulary out of a library's own keywords, off the UI thread.

    The same three steps as ``photo-tagger vocabulary``: count what the photos (or a Lightroom
    export) carry, trim the count with deterministic rules, and optionally ask the model to fold
    synonyms and give the list a hierarchy. Only the result file is written; no photo is touched.
    """

    progress = Signal(str)
    done = Signal(str, int)  # status message, keywords kept
    failed = Signal(str)
    finished = Signal()

    def __init__(  # noqa: PLR0913  # the source, the rules, the output, and the model are distinct
        self,
        paths: list[Path],
        export_file: Path | None,
        output: Path,
        *,
        rules: TrimRules,
        flat: bool = False,
        report_file: Path | None = None,
        organize_workers: int = 1,
        provider: ProviderName | None = None,
        model: str = "",
        api_base_url: str | None = None,
        api_key: str | None = None,
        retries: int = DEFAULT_RETRIES,
        output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    ) -> None:
        """Store what to read, how to trim it, and where to write it; nothing runs until run."""
        super().__init__()
        self._request = VocabularyBuildRequest(
            output=output,
            photo_paths=tuple(paths),
            export_file=export_file,
            rules=rules,
            flat=flat,
            report_file=report_file,
            organize_workers=organize_workers,
            provider_name=provider,
            model_name=model,
            api_base_url=api_base_url,
            api_key=api_key,
            retries=retries,
            output_language=output_language,
        )

    def _key(self) -> str | None:
        """Return the API key the organizer's requests carry, when it runs at all."""
        request = self._request
        if not request.provider_name:
            return None
        return resolved_key(request.provider_name, request.api_key)

    def _scrubbed(self, exc: BaseException) -> str:
        """Return the text of *exc* with every URL secret and the organizer's API key hidden."""
        return error_text(exc, api_key=self._key())

    def run(self) -> None:
        """Count, trim, optionally organize, and atomically write the vocabulary."""
        try:
            outcome = build_vocabulary(
                self._request,
                callbacks=BuildCallbacks(
                    on_export_read=lambda path: self.progress.emit(
                        _("Reading {file}...").format(file=path.name),
                    ),
                    on_photos_read=lambda count: self.progress.emit(
                        ngettext(
                            "Reading the keywords on {n} photo...",
                            "Reading the keywords on {n} photos...",
                            count,
                        ).format(n=count),
                    ),
                    on_organize=lambda count, model: self.progress.emit(
                        ngettext(
                            "Organizing {n} keyword with {model}...",
                            "Organizing {n} keywords with {model}...",
                            count,
                        ).format(n=count, model=model),
                    ),
                ),
                organize_fn=organize,
            )
            if outcome.empty or outcome.result is None:
                self.failed.emit(
                    _("No keywords found: there is nothing to build a vocabulary from."),
                )
                return
            result = outcome.result
            if not result.kept:
                self.failed.emit(
                    _(
                        "No keyword is used often enough to keep, so no file was written. Lower "
                        '"Used at least this often" and build again.',
                    ),
                )
                return
        except PhotoTaggerError as exc:
            logger.error("gui_vocabulary_build_failed", error=self._scrubbed(exc))
            self.failed.emit(self._scrubbed(exc))
        except Exception as exc:  # noqa: BLE001 - a broken exiftool or an unwritable path
            # Not logger.exception: the organizer's SDK errors quote the request URL in their cause.
            logger.error(
                "gui_vocabulary_build_crashed",
                error=self._scrubbed(exc),
                traceback=scrubbed_traceback(exc, api_key=self._key()),
            )
            self.failed.emit(self._scrubbed(exc))
        else:
            self.done.emit(
                ngettext(
                    "Wrote {kept} keyword to {file}, dropped {dropped}.",
                    "Wrote {kept} keywords to {file}, dropped {dropped}.",
                    len(result.kept),
                ).format(
                    kept=len(result.kept),
                    file=self._request.output.name,
                    dropped=len(result.dropped),
                ),
                len(result.kept),
            )
        finally:
            # The organize pass closed its clients on this thread's loop; the loop goes too.
            close_thread_loop()
            # Whatever happened above, the dialog must hear that the build is over.
            self.finished.emit()


class ServerQueryWorker(QObject):
    """
    Asks the model server one question for the connection row, off the UI thread.

    A server that does not answer holds a request until it times out, which froze the window.
    """

    done = Signal(object)  # what the question returned
    failed = Signal(str)  # why there is no answer
    finished = Signal()

    def __init__(self, ask: Callable[[], object]) -> None:
        """Store the question; *ask* runs on the worker's thread, so it must touch no widget."""
        super().__init__()
        self._ask = ask

    def run(self) -> None:
        """Ask, and report the answer or why there is none."""
        try:
            self.done.emit(self._ask())
        except ProviderError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - a crash here must still end the job
            logger.exception("gui_server_query_failed", error=str(exc))
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


def _readiness_check(extensions: str) -> Callable[[Path], bool] | None:
    """Return the check that a settled video opens, for a watch that takes videos."""
    if not takes_videos(extensions):
        return None
    return ready_for_watch


class LivePhotoWorker(QObject):
    """
    Finds the clips of iPhone Live Photos among videos a folder scan added, off the UI thread.

    The scan itself runs on the UI thread and reads no metadata, so the clips join the list first
    and leave it once this batched ExifTool read has named them.
    """

    found = Signal(object)  # list[Path]: the Live Photo clips
    finished = Signal()

    def __init__(self, paths: list[Path]) -> None:
        """Store the videos to check; nothing runs until :meth:`run`."""
        super().__init__()
        self._paths = paths

    def run(self) -> None:
        """Emit the Live Photo clips among the videos, then finish."""
        try:
            # A read that fails finds none: a broken ExifTool keeps the clips rather than failing.
            live = find_live_photo_videos(self._paths)
            if live:
                self.found.emit(sorted(live))
        except Exception as exc:  # noqa: BLE001 - finished must come or Generate waits forever.
            logger.warning("gui_live_photo_check_failed", error=str(exc))
        finally:
            self.finished.emit()


class WatchWorker(QObject):
    """
    Polls the watched folders for new photos, off the UI thread.

    The same loop the CLI's ``watch`` command runs: a directory listing every few seconds, and a
    file only counts once it has stopped changing. :meth:`stop` ends it at the next poll, and cuts
    the wait short, so a Stop button does not have to sit out an interval.
    """

    batch = Signal(object)  # list[Path]
    finished = Signal()

    def __init__(self, settings: WatchSettings) -> None:
        """Store what to watch; nothing runs until :meth:`run`."""
        super().__init__()
        self._settings = settings
        self._stop = False

    def stop(self) -> None:
        """Ask the loop to end at the next poll."""
        self._stop = True

    def run(self) -> None:
        """Emit each settled batch until the watch is stopped."""
        settings = self._settings
        try:
            for batch in watch_batches(
                list(settings.folders),
                settings.extensions,
                recursive=settings.recursive,
                interval_seconds=settings.interval,
                settle_seconds=settings.settle,
                should_stop=lambda: self._stop,
                is_ready=_readiness_check(settings.extensions),
            ):
                files = list(batch)
                if not settings.live_photos:
                    files, _skipped = skip_live_photos(files)
                if files:
                    self.batch.emit(files)
        except Exception as exc:  # noqa: BLE001
            # A watch that dies must not take the window with it; the user can start another.
            logger.exception("gui_watch_failed", error=str(exc))
        self.finished.emit()


class UndoWorker(QObject):
    """
    Puts back what one run wrote, off the UI thread.

    An undo of a large run copies every backup back into its photo, which held the window frozen for
    as long as that took. ``done`` carries the results, in the order undo_run returns them.

    A real undo also settles its journal here, not in a slot on the UI thread: a window that closes
    while the undo runs waits for this thread and then exits with no event loop left, so a queued
    slot never ran and the reverted run stayed listed as pending.
    """

    done = Signal(object)  # list[UndoResult]
    failed = Signal(str)  # why the undo stopped, scrubbed for the window
    finished = Signal()

    def __init__(
        self,
        records: list[WriteRecord],
        *,
        force: bool,
        dry_run: bool,
        journal: Path | None = None,
    ) -> None:
        """Store what to put back and how, and the journal to settle; nothing runs until run."""
        super().__init__()
        self._records = records
        self._journal = journal
        self._force = force
        self._dry_run = dry_run

    def run(self) -> None:
        """Put the run back (or preview it), then report the results."""
        try:
            results = undo_run(self._records, force=self._force, dry_run=self._dry_run)
            if self._journal is not None and not self._dry_run:
                settle_journal(self._journal, self._records, results)
        except Exception as exc:  # noqa: BLE001 - a crash here must still end the job
            logger.exception("gui_undo_failed", error=str(exc))
            self.failed.emit(str(exc))
        else:
            self.done.emit(results)
        finally:
            # Whatever happened, the dialog must get its buttons back.
            self.finished.emit()
