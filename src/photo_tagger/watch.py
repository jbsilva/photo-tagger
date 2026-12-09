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
from typing import TYPE_CHECKING

from loguru import logger

from photo_tagger.config import DEFAULT_INTERVAL_SECONDS, DEFAULT_SETTLE_SECONDS
from photo_tagger.discovery import parse_extensions, resolve_image_files


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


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

    seen: set[Path] = field(default_factory=set)
    fingerprints: dict[Path, _TrackedFile] = field(default_factory=dict)
    # How many polls have run: only the first meets the files that were there before the watch.
    polls: int = 0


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


def _settled_files(
    candidates: list[Path],
    state: _PollState,
    *,
    settle_seconds: float,
    now: float,
    clock: float | None = None,
) -> list[Path]:
    """
    Return the candidates that have finished being written, updating *state*.

    A file qualifies when this poll sees exactly what the previous poll saw and either its mtime is
    at least *settle_seconds* old or (for future-stamped clocks) its fingerprint has stayed
    unchanged for at least *settle_seconds*.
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
            if _has_settled(tracked, now, clock, settle_seconds):
                ready.append(path)
        else:
            # A file first met in a later poll arrived during the watch, and one seen changing
            # is being written: either waits out settle_seconds.
            preexisting = first_poll and previous is None
            tracked = _TrackedFile(fingerprint, unchanged_since=clock, preexisting=preexisting)
        current[path] = tracked
    # Keep only what is still pending: anything yielded is now the caller's problem, and anything
    # that vanished between polls should not be remembered either.
    yielded = set(ready)
    state.fingerprints = {path: tracked for path, tracked in current.items() if path not in yielded}
    state.seen.update(ready)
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


def watch_batches(  # noqa: PLR0913 - every kwarg is one independent knob.
    inputs: list[Path],
    image_extensions: str,
    *,
    recursive: bool = False,
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    max_polls: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[list[Path]]:
    """
    Yield each batch of new, finished photos found under *inputs*, forever.

    Files already present when the watch starts count as new: pointing at a folder that has waited
    all afternoon should tag it, not ignore it. Every file is yielded at most once per watcher, so
    the caller's own skip list and cache are only a backstop.

    Polls with nothing to report yield nothing at all, so the caller's loop body runs only when
    there is work. *max_polls* bounds the loop for tests; production passes None and stops on
    Ctrl-C.

    *should_stop* ends the watch at the next poll boundary, and is checked while waiting too, so a
    caller with a Stop button does not have to wait out an interval. The CLI leaves it None.
    """
    extensions = parse_extensions(image_extensions)
    state = _PollState()
    polls = 0
    while max_polls is None or polls < max_polls:
        if polls:
            _sleep_between_polls(interval_seconds, should_stop)
        if should_stop is not None and should_stop():
            logger.info("watch_stopped", polls=polls, waiting=len(state.fingerprints))
            return
        polls += 1
        candidates = [
            path
            for path in resolve_image_files(inputs, extensions, recursive=recursive)
            if path not in state.seen
        ]
        ready = _settled_files(
            candidates,
            state,
            settle_seconds=settle_seconds,
            now=time.time(),
            clock=time.monotonic(),
        )
        if ready:
            logger.info("watch_batch_ready", files=len(ready), waiting=len(state.fingerprints))
            yield sorted(ready)
