"""
Plan which moments of a video to look at, and choose the frames a contact sheet shows.

Pure: times in, times out. The decoder fetches the candidates this plans, the quality module scores
them, and :func:`choose_frames` picks one per segment. Keeping the policy here lets the tests try
every edge (a static clip, a 1 s clip, a black stretch) with no video at all.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from photo_tagger.video.quality import hamming


if TYPE_CHECKING:
    from collections.abc import Sequence


# The first and last 5% are left out: fades, black frames, and the hand on the record button.
TRIM_SHARE = 0.05
# Candidates per segment: enough that a blurred or dark moment has a sharper neighbor to lose to.
CANDIDATES_PER_SEGMENT = 3
# A clip gets one frame per this many seconds at most, so a 2 s clip is not nine near-copies.
MIN_SECONDS_PER_FRAME = 0.5
# Hashes this close are the same picture: the second adds nothing to the sheet.
DUPLICATE_BITS = 10


@dataclass(frozen=True, slots=True)
class Segment:
    """One stretch of the video that gets at most one tile, and the times to look at in it."""

    start: float
    end: float
    times: tuple[float, ...]

    def holds(self, time: float) -> bool:
        """Say whether *time* falls inside this stretch, ends included."""
        return self.start <= time <= self.end


@dataclass(frozen=True, slots=True)
class Candidate:
    """A decoded frame's time and scores."""

    time: float
    sharpness: float
    exposed: bool
    hash: int


def frame_count(duration: float, max_frames: int) -> int:
    """Return how many tiles a clip of *duration* seconds gets: fewer for a short clip, never 0."""
    by_length = int(duration * (1 - 2 * TRIM_SHARE) / MIN_SECONDS_PER_FRAME)
    return max(1, min(max_frames, by_length))


def plan_segments(duration: float, max_frames: int) -> list[Segment]:
    """
    Split the trimmed video into equal segments, one per tile, with evenly spaced candidate times.

    The candidates sit at the centers of equal thirds of a segment, never on its edges, so two
    segments never share a candidate.
    """
    count = frame_count(duration, max_frames)
    start = duration * TRIM_SHARE
    length = duration * (1 - 2 * TRIM_SHARE) / count
    segments = []
    for index in range(count):
        seg_start = start + index * length
        step = length / CANDIDATES_PER_SEGMENT
        times = tuple(seg_start + (k + 0.5) * step for k in range(CANDIDATES_PER_SEGMENT))
        segments.append(Segment(start=seg_start, end=seg_start + length, times=times))
    return segments


def choose_frames(
    candidates: Sequence[Sequence[Candidate]],
    *,
    duplicate_bits: int = DUPLICATE_BITS,
) -> list[Candidate]:
    """
    Pick at most one frame per segment, sharpest first, and return them in time order.

    A frame that is black, blown out, or flat never wins. A frame within *duplicate_bits* of one
    already chosen loses to its segment's next best, and a segment with nothing new is left out: a
    static clip gives one tile, not nine copies of it.
    """
    chosen: list[Candidate] = []
    for segment in candidates:
        ranked = sorted(
            (candidate for candidate in segment if candidate.exposed),
            key=lambda candidate: -candidate.sharpness,
        )
        for candidate in ranked:
            if all(hamming(candidate.hash, kept.hash) > duplicate_bits for kept in chosen):
                chosen.append(candidate)
                break
    return sorted(chosen, key=lambda candidate: candidate.time)
