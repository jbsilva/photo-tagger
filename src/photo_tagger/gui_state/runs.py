"""Generate runs: their options, the extra passes, and the status-bar lines about them."""

from dataclasses import dataclass, field, replace
lazy from collections.abc import Iterable, Mapping
lazy from pathlib import Path

from photo_tagger.cache import (
    InferenceCache,
    build_cache_namespace,
    build_video_cache_namespace,
    open_memory_cache,
)
from photo_tagger.config import (
    DEFAULT_DIMENSIONS,
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_INTERVAL_SECONDS,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_SETTLE_SECONDS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_USER_PROMPT,
    DEFAULT_VIDEO_FRAMES,
    DEFAULT_VIDEO_LAYOUT,
    DEFAULT_VIDEO_SHEET_SIZE,
    SidecarMode,
    VideoLayout,
    is_video,
)
from photo_tagger.gui_state.files import (
    DEFAULT_GUI_EXTENSIONS,
)
from photo_tagger.gui_state.items import (
    FAILED,
    READY,
    SAVED,
    PhotoItem,
)
from photo_tagger.gui_state.text import (
    format_duration,
)
from photo_tagger.i18n import _, ngettext
from photo_tagger.metadata.write_plan import mode_skips_videos
from photo_tagger.pipeline.pairs import EarlierPhotos
lazy from photo_tagger.gui_state.connection import Connection
lazy from photo_tagger.pacing import (
    Pacer,
    PacingPlan,
)
lazy from photo_tagger.vocabulary import Vocabulary


# Retries per photo in a window run: fewer than the CLI's, since a person is watching and can retry
# a failure by hand.
GUI_GENERATE_RETRIES = 2


def gui_retries(raw_config: Mapping[str, object], configured: int) -> int:
    """
    Return the retries per photo for every model call the window makes.

    *configured* is ``[provider] retries`` as loaded, which falls back to the CLI's default when the
    file leaves it out. So it counts only when the config file names it; otherwise the window keeps
    its own lower count. Generation and the vocabulary build share this one rule.
    """
    provider = raw_config.get("provider")
    if isinstance(provider, dict) and "retries" in provider:
        return configured
    return GUI_GENERATE_RETRIES


@dataclass(frozen=True, slots=True)
class GenerateOptions:
    """
    How a Generate run behaves: what it asks the model for, and how it paces and caches.

    The window's counterpart to the pipeline's ProcessingOptions. The worker takes the connection
    (provider, model, server, key, cache file) on its own and everything else as this one value.
    """

    output_language: str = DEFAULT_OUTPUT_LANGUAGE
    # A path (as str) to the photographer's note for that photo; paths without one need no entry.
    hints: Mapping[str, str] = field(default_factory=dict)
    # Listed in the prompt and snapped onto afterwards, exactly as the CLI's --vocabulary does.
    vocabulary: Vocabulary | None = None
    vocabulary_strict: bool = False
    repair_language: bool = False
    # Rests the run between work windows. None works flat out.
    pacing: PacingPlan | None = None
    # A pacer to carry on with instead of a fresh one: a watch hands its batches one, as the CLI
    # does, so a work window spans the batches and short ones still rest.
    pacer: Pacer | None = None
    # The longest edge of the JPEG the model is shown.
    jpeg_dimensions: int = DEFAULT_DIMENSIONS
    # Sampling, image quality, prompt, retry, and keyword cap knobs from config.
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY
    thinking: bool = True
    user_prompt: str = DEFAULT_USER_PROMPT
    # The config file's note about every photo, as the CLI's --hint. Not one of the *hints*: those
    # skip the cache, and this one is part of its key.
    run_hint: str = ""
    retries: int | None = None
    max_new_keywords: int | None = None
    max_keyword_depth: int | None = None
    # Analyze a RAW and the JPEG of the same shot once, from the JPEG (see pipeline.pairs).
    pair_raw_jpeg: bool = True
    # Read past the cache and store what comes back: the cached answer is the one being replaced.
    refresh: bool = False
    # What a watch got answers for, which this batch replays and adds to. None for any other run.
    earlier: EarlierPhotos | None = None
    # The watch's cache in memory, for a batch without a cache file. The watch closes it.
    shared_cache: InferenceCache | None = None
    # A video's contact sheet: the most frames on it, and its long side in pixels.
    video_frames: int = DEFAULT_VIDEO_FRAMES
    video_sheet_size: int = DEFAULT_VIDEO_SHEET_SIZE
    video_layout: VideoLayout = DEFAULT_VIDEO_LAYOUT


def cache_namespace(model: str, options: GenerateOptions) -> str:
    """Return the cache key of the settings that shape an answer, the one the CLI builds too."""
    return build_cache_namespace(
        model,
        base_prompt=options.user_prompt,
        hint=options.run_hint,
        vocabulary=options.vocabulary.cache_fingerprint() if options.vocabulary else "",
        temperature=options.temperature,
        frequency_penalty=options.frequency_penalty,
        thinking=options.thinking,
        jpeg_dimensions=options.jpeg_dimensions,
        jpeg_quality=options.jpeg_quality,
        output_language=options.output_language,
    )


def video_cache_namespace(model: str, options: GenerateOptions) -> str:
    """
    Return the cache key of a video's answers, the one the CLI builds too.

    Apart from the photos': a sheet's size and quality are in its hash already, and a photo setting
    changed must not throw the videos' answers away.
    """
    return build_video_cache_namespace(
        model,
        base_prompt=options.user_prompt,
        hint=options.run_hint,
        vocabulary=options.vocabulary.cache_fingerprint() if options.vocabulary else "",
        temperature=options.temperature,
        frequency_penalty=options.frequency_penalty,
        thinking=options.thinking,
        output_language=options.output_language,
    )


class WatchMemory:
    """
    What a folder watch carries from one batch to the next, as the CLI's watch does.

    A JPEG often settles a poll before its RAW. The RAW's batch then pairs it with that JPEG (see
    :class:`~photo_tagger.pipeline.pairs.EarlierPhotos`), and replays the JPEG's answer from a
    cache that outlives each batch: in memory, when the window has no cache file.
    """

    def __init__(self) -> None:
        """Start empty; nothing is opened until a batch needs it."""
        self._earlier = EarlierPhotos()
        self._cache: InferenceCache | None = None
        # What the answers so far were asked with, and whether the cache here holds them.
        self._answers: tuple[str, bool] | None = None

    def lend(
        self,
        *,
        namespace: str,
        in_memory: bool,
    ) -> tuple[EarlierPhotos, InferenceCache | None]:
        """
        Return what the batches before this one got answers for, and the cache to lend it.

        *in_memory* is False for a batch that has a cache file, or that skips the cache: it gets no
        cache from here. Another *namespace* than the last batch's (a new model, prompt, or
        vocabulary), or another place for the answers, starts over: no answer from before can be
        replayed, so a photo paired with an earlier file would be analyzed from that file.
        """
        if self._answers != (namespace, in_memory):
            self.close()
            self._earlier = EarlierPhotos()
            self._answers = (namespace, in_memory)
        if in_memory and self._cache is None:
            self._cache = open_memory_cache(namespace)
        return self._earlier, self._cache

    def close(self) -> None:
        """
        Close the cache, if one is open, and forget what it answered.

        A batch still using it then just misses.
        """
        self._answers = None
        if self._cache is not None:
            self._cache.close()
            self._cache = None


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    """
    What a batch is asked with, fixed when its Generate starts.

    The steps the batch chains (the extra passes and the harmonization) reuse it. A setting changed
    while the batch runs thus applies to the next batch, and one batch never mixes two models, two
    vocabularies, or two output languages.
    """

    connection: Connection
    options: GenerateOptions
    # None when the batch skips the cache.
    cache_file: Path | None = None
    # The idle minutes between two shoots; zero means no harmonization.
    session_gap: float = 0.0

    def options_for(self, hints: Mapping[str, str], *, refresh: bool) -> GenerateOptions:
        """Return the options of one pass: the plan's, with that pass's hints and cache rule."""
        # dataclasses.replace returns the class it is given.
        return replace(self.options, hints=hints, refresh=refresh)  # NOSONAR


def review_summary(flagged: int) -> str:
    """
    One line for the status bar naming how many photos in the run mix writing systems.

    Empty when none do. The line names the menu path that isolates them: a bare count sent people
    scrolling a list of hundreds for a row it had never said how to find. :func:`mark_mixed_script`
    marks those rows and :func:`foreign_terms_note` says which words, once you are on one.
    """
    if not flagged:
        return ""
    return ngettext(
        "{n} photo mixes writing systems (Select > Check Only > Status).",
        "{n} photos mix writing systems (Select > Check Only > Status).",
        flagged,
    ).format(n=flagged)


def failure_summary(failed: int) -> str:
    """
    One line for the status bar naming how many photos of a run did not generate.

    Empty when none did. A run that writes by itself ends on its save's tally, which counts only the
    photos it wrote, so without this line a batch left alone comes back reading as a clean success
    it was not. The line names the button that tries again.
    """
    if not failed:
        return ""
    return ngettext(
        "{n} photo failed (Retry Failed to try again).",
        "{n} photos failed (Retry Failed to try again).",
        failed,
    ).format(n=failed)


def save_tally(saved: int, total: int, *, cancelled: bool, note: str = "") -> str:
    """
    One line for the status bar when a save ends: how many photos it wrote, then *note*.

    A cancelled save counts only what it wrote, since *total* is no longer what it set out to do.
    *note* is what the generation that chained this save still had to report, kept after the tally
    so neither hides the other.
    """
    if cancelled:
        tally = ngettext(
            "Cancelled after saving {saved} photo.",
            "Cancelled after saving {saved} photos.",
            saved,
        ).format(saved=saved)
    else:
        tally = ngettext(
            "Saved {saved} of {n} checked photo.",
            "Saved {saved} of {n} checked photos.",
            total,
        ).format(saved=saved, n=total)
    return " ".join(part for part in (tally, note) if part)


def video_sidecar_note(paths: Iterable[Path], mode: SidecarMode) -> str:
    """
    Return the line that says a video got a sidecar, when *mode* asked to write into files.

    Empty when the mode writes sidecars anyway, or when no video is among *paths*: the user asked
    for one thing and got another only then.
    """
    if not mode_skips_videos(mode) or not any(is_video(path) for path in paths):
        return ""
    return _("Videos got an XMP sidecar: photo-tagger never writes into a video file.")


@dataclass(frozen=True, slots=True)
class WatchSettings:
    """
    What a folder watch was started with.

    ``generate`` runs the model on each photo as it lands (the point of watching at all) while
    ``save`` writes the result without review. Saving is opt-in on purpose: the window's whole
    workflow is review-before-write, and a watch that writes unattended is the CLI's job.
    """

    folders: tuple[Path, ...] = ()
    extensions: str = DEFAULT_GUI_EXTENSIONS
    recursive: bool = True
    interval: float = DEFAULT_INTERVAL_SECONDS
    settle: float = DEFAULT_SETTLE_SECONDS
    generate: bool = True
    save: bool = False
    # Take the clips of iPhone Live Photos too, as [video] video_live_photos asks.
    live_photos: bool = False


def watch_status_text(settings: WatchSettings, *, added: int) -> str:
    """Status line while a watch runs: where it is looking, and what it has picked up so far."""
    folders = ", ".join(folder.name or str(folder) for folder in settings.folders)
    if not added:
        return _("Watching {folders} for new photos...").format(folders=folders)
    return ngettext(
        "Watching {folders}: {n} photo added so far.",
        "Watching {folders}: {n} photos added so far.",
        added,
    ).format(folders=folders, n=added)


def watch_kept_text(kept: list[Path]) -> str:
    """Status line that names the new photos whose rows hold unsaved text for older ones."""
    return ngettext(
        "{names} is now another photo, but its row holds unsaved text for the old one. Remove it "
        "from the list, then add it again.",
        "{names} are now other photos, but their rows hold unsaved text for the old ones. Remove "
        "them from the list, then add them again.",
        len(kept),
    ).format(names=", ".join(path.name for path in kept))


# The extra passes a run that writes by itself makes before it saves, in the order it makes them.
# Both are the window doing by itself what a person at the keyboard would do next: press Retry
# Failed, and generate the odd photo whose text came back in two writing systems.
RERUN_FAILED = "failed"


RERUN_MIXED_SCRIPT = "mixed-script"


EXTRA_PASSES = (RERUN_FAILED, RERUN_MIXED_SCRIPT)


def photos_for_pass(name: str, items: Iterable[PhotoItem]) -> list[PhotoItem]:
    """
    Pick the photos an extra pass re-runs.

    The failed ones (excluding permanent failures that a retry cannot fix), or the ones whose
    generated text mixes writing systems: a second answer often comes back in one script, the way a
    second attempt often succeeds. A photo edited by hand is left out: the answer would replace the
    edit, and nobody asked for this pass.
    """
    if name == RERUN_FAILED:
        return [item for item in failed_generations(items) if not item.permanent_failure]
    return [item for item in items if item.foreign_terms and not item.edited]


def failed_generations(items: Iterable[PhotoItem]) -> list[PhotoItem]:
    """
    Return the photos whose generation failed, the ones asking the model again can help.

    A failed save is FAILED too, but its proposal and the user's edits are still there; a new
    generation would replace them, so those photos are left out.
    """
    return [item for item in items if item.status == FAILED and not item.save_failed]


def failed_saves(items: Iterable[PhotoItem]) -> list[PhotoItem]:
    """
    Return the photos whose save failed and may yet succeed.

    Not one with a value that ExifTool refused: it would refuse it again, after one more write.
    """
    return [
        item
        for item in items
        if item.status == FAILED
        and item.save_failed
        and not item.permanent_failure
        and not item.metadata_unreadable
    ]


def extra_pass_status(name: str, count: int) -> str:
    """Say what a run about to ask the model again for part of its batch is doing."""
    if name == RERUN_FAILED:
        return ngettext(
            "Retrying {n} photo that failed...",
            "Retrying {n} photos that failed...",
            count,
        ).format(n=count)
    return ngettext(
        "Retrying {n} photo that mixed writing systems...",
        "Retrying {n} photos that mixed writing systems...",
        count,
    ).format(n=count)


def photos_to_write(items: Iterable[PhotoItem]) -> list[PhotoItem]:
    """
    Pick the photos a save nobody reviews is to write: generated, and not written yet.

    The caller decides the scope. A run that chains a save passes its own batch, so a proposal left
    over from an earlier run is not swept up. A watch does the same: each batch it finds is a run of
    its own.
    """
    return [
        item
        for item in items
        if item.has_proposal and item.status == READY and not item.metadata_unreadable
    ]


def status_summary(items: Iterable[PhotoItem]) -> str:
    """One-line counts for the status bar: selected, generated, saved, failed."""
    items = list(items)
    selected = sum(1 for i in items if i.selected)
    generated = sum(1 for i in items if i.has_proposal)
    saved = sum(1 for i in items if i.status == SAVED)
    failed = sum(1 for i in items if i.status == FAILED)
    files = ngettext("{n} file", "{n} files", len(items)).format(n=len(items))
    return _(
        "{files} · {selected} selected · {generated} generated · {saved} saved · {failed} failed",
    ).format(
        files=files,
        selected=selected,
        generated=generated,
        saved=saved,
        failed=failed,
    )


def search_summary(shown: int, total: int) -> str:
    """
    Lead the status line with what an active search is hiding.

    Without this a filtered list looks like a list that lost photos, and the counts beside it (which
    are of the whole list, since a hidden photo is still processed) would not add up.
    """
    return ngettext(
        "Showing {shown} of {total} photo",
        "Showing {shown} of {total} photos",
        total,
    ).format(shown=shown, total=total)


def estimate_remaining(done: int, total: int, elapsed: float) -> float | None:
    """
    Estimate the seconds left, extrapolating from how long the finished items took.

    Returns None when there is nothing honest to say: before the first item finishes there is no
    rate yet, and once the batch is complete there is nothing left to wait for.
    """
    if done <= 0 or done >= total:
        return None
    return elapsed / done * (total - done)


def progress_timing_text(done: int, total: int, elapsed: float) -> str:
    """
    Build the readout shown next to the progress bar: time spent, plus the estimate of time left.

    The estimate joins in only once the first item has finished, so a run starts out showing bare
    elapsed time. That still tells the user the program is working, which is the point.
    """
    spent = format_duration(elapsed)
    remaining = estimate_remaining(done, total, elapsed)
    if remaining is None:
        return _("{elapsed} elapsed").format(elapsed=spent)
    return _("{elapsed} elapsed · {remaining} left").format(
        elapsed=spent,
        remaining=format_duration(remaining),
    )
