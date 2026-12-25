"""
Watch folders for new photos and hand each settled batch to the caller.

Tagging on import is the natural place for this tool in a photographer's workflow: point it at the
folder the card reader (or the tethered capture, or the sync client) fills, and let it work as the
files land. Everything the batch runner needs already exists; what was missing is the loop.

Polling, not filesystem events: a poll is a directory listing every few seconds, it behaves the same
on every platform and over network shares, and it needs no extra dependency. A file must also *hold
still* before it is tagged, since a photo half-copied onto the disk is not a photo yet.
"""

import time
from dataclasses import dataclass, field
lazy from collections.abc import Callable, Collection, Iterable, Iterator
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import DEFAULT_INTERVAL_SECONDS, DEFAULT_SETTLE_SECONDS
from photo_tagger.discovery import parse_extensions, resolve_image_files


# The wait between polls is taken in slices no longer than this, so a caller that asks to stop is
# not held for a whole interval. The CLI stops on Ctrl-C and never passes a predicate; the GUI does,
# because closing a window that takes ten seconds to react reads as a freeze.
_STOP_CHECK_SECONDS = 0.2


@dataclass(slots=True, frozen=True)
class _Fingerprint:
    """The size and mtime of a candidate, as seen at one poll."""

    size: int
    mtime: float


@dataclass(slots=True, frozen=True)
class _TrackedFile:
    """A candidate's fingerprint plus when that fingerprint was first observed unchanged."""

    fingerprint: _Fingerprint
    unchanged_since: float
    # Already there when the watch started: its mtime's age may count (see _has_settled).
    preexisting: bool = True


@dataclass(slots=True)
class _PollState:
    """What the watcher remembers between polls."""

    # Every photo yielded, with its fingerprint at the last poll that found it.
    seen: dict[Path, _Fingerprint] = field(default_factory=dict)
    # The seen photos that the last poll did not find: moved away, or on a share that dropped.
    missing: set[Path] = field(default_factory=set)
    fingerprints: dict[Path, _TrackedFile] = field(default_factory=dict)
    # How many polls have run: only the first meets the files that were there before the watch.
    polls: int = 0
    # Settled files the readiness check turned down, and when (monotonic) it first did.
    unready: dict[Path, float] = field(default_factory=dict)


def _fingerprint(path: Path) -> _Fingerprint | None:
    """Return the current size and mtime of *path*, or None when it cannot be read."""
    try:
        stat = path.stat()
    except OSError:
        # Deleted or still appearing between the listing and the stat; the next poll sorts it out.
        return None
    return _Fingerprint(stat.st_size, stat.st_mtime)


def _has_settled(
    tracked: _TrackedFile,
    now: float,
    clock: float,
    settle_seconds: float,
) -> bool:
    """
    Report whether a file has stayed unchanged long enough to call it finished.

    A file that was there when the watch started may count the age of its mtime: it settled before
    the watch began. One that arrived later must be seen unchanged for *settle_seconds* (on the
    monotonic *clock*): a copy keeps the camera's mtime, hours old, while it is still being
    written, and a stalled copy holds still between two polls. A future mtime (a camera or NAS
    clock running fast) falls back to the same rule.
    """
    unchanged = (clock - tracked.unchanged_since) >= settle_seconds
    age = now - tracked.fingerprint.mtime
    if tracked.preexisting and age >= 0:
        return age >= settle_seconds or unchanged
    return unchanged


# How long a settled file may fail the readiness check before the watch yields it all the same. A
# copy that stalls this long is not coming back, and a file that is broken for good must fail in the
# batch, where the reports name it, rather than wait unseen for as long as the watch runs.
UNREADY_GIVE_UP_SECONDS = 600.0


def _is_ready(
    path: Path,
    state: _PollState,
    clock: float,
    is_ready: Callable[[Path], bool] | None,
) -> bool:
    """
    Say whether a settled file may go to a batch, as *is_ready* says, within a time limit.

    An MP4 copy writes its index last, so a video can hold still between two slow writes and still
    not open. It stays tracked and is checked again at the next poll, with one log line.
    """
    if is_ready is None or is_ready(path):
        state.unready.pop(path, None)
        return True
    since = state.unready.setdefault(path, clock)
    if since == clock:
        logger.info("watch_file_not_ready", file=str(path))
    if clock - since >= UNREADY_GIVE_UP_SECONDS:
        logger.warning("watch_file_never_ready", file=str(path), seconds=round(clock - since))
        del state.unready[path]
        return True
    return False


def _settled_files(  # noqa: PLR0913 - the poll state and both clocks and the check.
    candidates: list[Path],
    state: _PollState,
    *,
    settle_seconds: float,
    now: float,
    clock: float | None = None,
    is_ready: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """
    Return the candidates that have finished being written, updating *state*.

    A file qualifies when this poll sees exactly what the previous poll saw and either its mtime is
    at least *settle_seconds* old or (for future-stamped clocks) its fingerprint has stayed
    unchanged for at least *settle_seconds*, and *is_ready* (when given) accepts it.
    """
    clock = now if clock is None else clock
    first_poll = state.polls == 0
    state.polls += 1
    ready: list[Path] = []
    current: dict[Path, _TrackedFile] = {}
    for path in candidates:
        fingerprint = _fingerprint(path)
        if fingerprint is None:
            continue
        previous = state.fingerprints.get(path)
        if previous is not None and previous.fingerprint == fingerprint:
            tracked = previous
            if _has_settled(tracked, now, clock, settle_seconds) and _is_ready(
                path,
                state,
                clock,
                is_ready,
            ):
                ready.append(path)
        else:
            # A file first met in a later poll arrived during the watch, and one seen changing
            # is being written: either waits out settle_seconds.
            preexisting = first_poll and previous is None
            tracked = _TrackedFile(fingerprint, unchanged_since=clock, preexisting=preexisting)
            # A copy that stalled and then went on is not the file the check turned down: its
            # wait for the give-up starts again at the next stall.
            state.unready.pop(path, None)
        current[path] = tracked
    # Keep only what is still pending: anything yielded is now the caller's problem, and anything
    # that vanished between polls should not be remembered either.
    yielded = set(ready)
    state.fingerprints = {path: tracked for path, tracked in current.items() if path not in yielded}
    state.unready = {path: since for path, since in state.unready.items() if path in current}
    state.seen.update({path: current[path].fingerprint for path in ready})
    return ready


def _sleep_between_polls(seconds: float, should_stop: Callable[[], bool] | None) -> None:
    """Wait *seconds* before the next poll, cutting the wait short once *should_stop* says so."""
    if should_stop is None:
        time.sleep(seconds)
        return
    remaining = seconds
    while remaining > 0 and not should_stop():
        nap = min(_STOP_CHECK_SECONDS, remaining)
        time.sleep(nap)
        remaining -= nap


# How long a photo the caller could not process waits before the watch offers it again. Long
# enough that a provider that stays down for an hour fails a dozen times, not seven hundred.
RETRY_DELAY_SECONDS = 300.0

# A photo that failed inside a batch may fail every time, and each try can be a paid model call. So
# its wait doubles after each failure, up to an hour, and after this many offers (about five hours)
# the watch leaves it alone.
MAX_PHOTO_RETRIES = 8
_LONGEST_RETRY_DELAY_SECONDS = 3600.0


class PhotoRetries:
    """
    When a watch offers each photo that failed again, and how often it did.

    One set of rules for both watches: the CLI's, inside :class:`watch_batches`, and the window's.
    """

    def __init__(self, delay_seconds: float = RETRY_DELAY_SECONDS) -> None:
        """Start with no photo waiting; *delay_seconds* is the first wait."""
        self._delay = delay_seconds
        self._due: dict[Path, float] = {}
        # How often each photo that failed in a batch was handed back.
        self._tries: dict[Path, int] = {}

    def later(self, paths: Iterable[Path], *, seconds: float | None = None) -> None:
        """
        Offer *paths* again after the first wait, and count no try: their batch never ran.

        *seconds* is another wait: 0 for photos that only let a run before them go first.
        """
        wait = self._delay if seconds is None else seconds
        self._due.update(dict.fromkeys(paths, time.monotonic() + wait))

    def failed(self, paths: Iterable[Path]) -> list[Path]:
        """
        Offer *paths*, which failed inside a batch that ran, again later; return those given up.

        Each photo waits longer after each failure, and after :data:`MAX_PHOTO_RETRIES` offers it is
        not offered again.
        """
        clock = time.monotonic()
        given_up: list[Path] = []
        for path in paths:
            earlier = self._tries.get(path, 0)
            if earlier >= MAX_PHOTO_RETRIES:
                given_up.append(path)
                continue
            self._tries[path] = earlier + 1
            self._due[path] = clock + min(self._delay * 2**earlier, _LONGEST_RETRY_DELAY_SECONDS)
        return given_up

    def take_due(self) -> list[Path]:
        """Return the photos whose wait is over; they wait no more, and keep their count."""
        clock = time.monotonic()
        ready = [path for path, due in self._due.items() if clock >= due]
        for path in ready:
            del self._due[path]
        return ready

    def seconds_to_next(self) -> float | None:
        """Return how long until the next photo is due, or None when none waits."""
        if not self._due:
            return None
        return max(0.0, min(self._due.values()) - time.monotonic())

    def forget(self, paths: Iterable[Path]) -> None:
        """Drop the wait and the count of *paths*: another photo has the name now."""
        for path in paths:
            self._due.pop(path, None)
            self._tries.pop(path, None)

    def forget_done(self, pending: Collection[Path] = ()) -> None:
        """
        Drop the count of each photo that neither waits for a retry nor is among *pending*.

        It was tagged, given up, or deleted. Its count would grow the table for days, and count
        against a new file of that name.
        """
        self._tries = {
            path: count
            for path, count in self._tries.items()
            if path in self._due or path in pending
        }


class watch_batches:  # noqa: N801 - used like the generator function it replaced.
    """
    Yield each batch of new, finished photos found under *inputs*, forever.

    Files already present when the watch starts count as new: pointing at a folder that has waited
    all afternoon should tag it, not ignore it. Every file is yielded once per watcher, so the
    caller's own skip list and cache are only a backstop, unless the caller hands it back with
    :meth:`retry_later` or :meth:`retry_failed`. A new file under the name of one that went away is
    a file of its own.

    Polls with nothing to report yield nothing at all, so the caller's loop body runs only when
    there is work. *max_polls* bounds the loop for tests; production passes None and stops on
    Ctrl-C.

    *should_stop* ends the watch at the next poll boundary, and is checked while waiting too, so a
    caller with a Stop button does not have to wait out an interval. The CLI leaves it None.

    *is_ready* has the last word on a settled file (see :func:`_is_ready`). The watcher knows no
    video: the caller passes a check that can open one.
    """

    def __init__(  # noqa: PLR0913 - every kwarg is one independent knob.
        self,
        inputs: list[Path],
        image_extensions: str,
        *,
        recursive: bool = False,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        settle_seconds: float = DEFAULT_SETTLE_SECONDS,
        max_polls: int | None = None,
        should_stop: Callable[[], bool] | None = None,
        retry_delay_seconds: float = RETRY_DELAY_SECONDS,
        is_ready: Callable[[Path], bool] | None = None,
    ) -> None:
        """Set up the watch; nothing is read until the first batch is asked for."""
        self._state = _PollState()
        self._is_ready = is_ready
        self._retries = PhotoRetries(retry_delay_seconds)
        self._batches = self._poll(
            inputs,
            parse_extensions(image_extensions),
            recursive=recursive,
            interval_seconds=interval_seconds,
            settle_seconds=settle_seconds,
            max_polls=max_polls,
            should_stop=should_stop,
        )

    def __iter__(self) -> Iterator[list[Path]]:
        """Return the watch itself: it is its own iterator, as the generator was."""
        return self

    def __next__(self) -> list[Path]:
        """Wait for the next batch."""
        return next(self._batches)

    def retry_later(self, paths: Iterable[Path]) -> None:
        """
        Offer *paths* again in a later batch, after :data:`RETRY_DELAY_SECONDS`.

        For a batch that could not run at all (a provider gone for a while): without this, its
        photos were never offered again for as long as the watch ran.
        """
        self._retries.later(paths)

    def retry_failed(self, paths: Iterable[Path]) -> list[Path]:
        """Offer *paths* again later, as :meth:`PhotoRetries.failed` does; return those given up."""
        return self._retries.failed(paths)

    def _release_due_retries(self) -> None:
        """Forget that the photos due for a retry were yielded, so this poll may find them."""
        # A photo offered again settles first, and keeps its count until its batch.
        self._retries.forget_done(self._state.fingerprints.keys())
        for path in self._retries.take_due():
            self._state.seen.pop(path, None)

    def _forget_replaced(self, listed: list[Path]) -> None:
        """
        Forget each photo that went away once another file has its name, so this poll may find it.

        A camera starts its counter again, and the IMG_0001 it is compared with was filed in the
        library days ago. That a photo went away proves nothing: a share that drops looks the same,
        and comes back with the same files. So only a file that returns with another size or mtime
        is a new one. One that changes while it is there was edited, by this tool among others.
        """
        state = self._state
        found: set[Path] = set()
        for path in listed:
            if path not in state.seen or (fingerprint := _fingerprint(path)) is None:
                continue
            found.add(path)
            if path in state.missing and fingerprint != state.seen[path]:
                logger.info("watch_file_replaced", file=str(path))
                del state.seen[path]
                self._retries.forget([path])
            else:
                state.seen[path] = fingerprint
        state.missing = state.seen.keys() - found

    def _poll(  # noqa: PLR0913 - the knobs of __init__ passed through.
        self,
        inputs: list[Path],
        extensions: set[str],
        *,
        recursive: bool,
        interval_seconds: float,
        settle_seconds: float,
        max_polls: int | None,
        should_stop: Callable[[], bool] | None,
    ) -> Iterator[list[Path]]:
        """Run the polls, yielding each non-empty batch."""
        state = self._state
        polls = 0
        while max_polls is None or polls < max_polls:
            if polls:
                _sleep_between_polls(interval_seconds, should_stop)
            if should_stop is not None and should_stop():
                logger.info("watch_stopped", polls=polls, waiting=len(state.fingerprints))
                return
            polls += 1
            listed = resolve_image_files(inputs, extensions, recursive=recursive)
            # Before the retries: a photo that is due is no longer known, so a new file of its name
            # would take over its count of failures.
            self._forget_replaced(listed)
            self._release_due_retries()
            ready = _settled_files(
                [path for path in listed if path not in state.seen],
                state,
                settle_seconds=settle_seconds,
                now=time.time(),
                clock=time.monotonic(),
                is_ready=self._is_ready,
            )
            if ready:
                logger.info("watch_batch_ready", files=len(ready), waiting=len(state.fingerprints))
                yield sorted(ready)
                # The batch may have written into its photos, and their share can drop before the
                # next poll reads them: back again, each would look like a new photo.
                state.seen.update(
                    {path: now for path in ready if (now := _fingerprint(path)) is not None},
                )
