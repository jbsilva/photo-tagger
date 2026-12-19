"""Tests for the frame scores and the pure frame selection, on arrays made by hand."""

import numpy as np
import pytest
from hypothesis import (
    given,
    strategies as st,
)

from photo_tagger.video.quality import dhash, hamming, is_exposed, sharpness
from photo_tagger.video.sampling import (
    CANDIDATES_PER_SEGMENT,
    TRIM_SHARE,
    Candidate,
    choose_frames,
    frame_count,
    plan_segments,
)


_RNG = np.random.default_rng(7)
_SIZE = (90, 160)
# Noise moves a few hash bits; another scene moves about half of the 64.
_NEAR_BITS, _FAR_BITS = 4, 16
_MAX_FRAMES = 9


def _scene(seed: int) -> np.ndarray:
    """Return a mid-gray frame with a random pattern: exposed, sharp, unlike any other seed."""
    return np.random.default_rng(seed).integers(40, 216, _SIZE, dtype=np.uint8)


def _blurred(frame: np.ndarray) -> np.ndarray:
    """Average each pixel with its neighbors, as motion blur would."""
    image = frame.astype(np.float32)
    out = image.copy()
    out[1:-1, 1:-1] = (
        image[:-2, 1:-1] + image[2:, 1:-1] + image[1:-1, :-2] + image[1:-1, 2:] + image[1:-1, 1:-1]
    ) / 5
    return out.astype(np.uint8)


def _candidate(time: float, frame: np.ndarray) -> Candidate:
    return Candidate(time, sharpness(frame), is_exposed(frame), dhash(frame))


def test_a_sharp_frame_scores_above_its_blurred_copy() -> None:
    """The variance of the Laplacian drops under blur."""
    frame = _scene(1)

    assert sharpness(frame) > sharpness(_blurred(frame))


@pytest.mark.parametrize("value", [0, 5, 250, 255])
def test_a_black_or_blown_out_frame_is_not_exposed(value: int) -> None:
    """A fade to black and a flash-blinded frame both show nothing."""
    assert not is_exposed(np.full(_SIZE, value, dtype=np.uint8))


def test_a_flat_gray_frame_is_not_exposed() -> None:
    """One flat color (a title card's background) has nothing to tag."""
    assert not is_exposed(np.full(_SIZE, 128, dtype=np.uint8))


def test_a_normal_frame_is_exposed() -> None:
    """A frame with detail in the middle of the range passes."""
    assert is_exposed(_scene(2))


def test_a_mostly_clipped_frame_is_not_exposed() -> None:
    """Half black and half white has a fine mean, but shows nothing but clipping."""
    frame = np.zeros(_SIZE, dtype=np.uint8)
    frame[:, 80:] = 255

    assert not is_exposed(frame)


def test_near_identical_frames_hash_close_and_different_ones_far() -> None:
    """A little noise moves a few bits; another scene moves about half of them."""
    frame = _scene(3)
    noisy = np.clip(frame.astype(int) + _RNG.integers(-2, 3, _SIZE), 0, 255).astype(np.uint8)

    assert hamming(dhash(frame), dhash(noisy)) <= _NEAR_BITS
    assert hamming(dhash(frame), dhash(_scene(4))) > _FAR_BITS


def test_a_tiny_frame_has_no_sharpness() -> None:
    """A frame smaller than the kernel has no inner pixel to measure."""
    assert sharpness(np.zeros((2, 2), dtype=np.uint8)) == 0.0


@pytest.mark.parametrize(
    ("duration", "expected"),
    [(0.2, 1), (1.0, 1), (2.0, 3), (4.0, 7), (60.0, 9), (3600.0, 9)],
)
def test_a_short_clip_gets_fewer_frames(duration: float, expected: int) -> None:
    """At most one frame per half second of the trimmed clip, at least one, at most the maximum."""
    assert frame_count(duration, 9) == expected


def test_the_segments_cover_the_trimmed_clip_in_order() -> None:
    """The first and last 5% are left out, and each segment has its candidates inside it."""
    segments = plan_segments(100.0, _MAX_FRAMES)

    assert len(segments) == _MAX_FRAMES
    assert segments[0].start == pytest.approx(5.0)
    assert segments[-1].end == pytest.approx(95.0)
    for segment in segments:
        assert len(segment.times) == CANDIDATES_PER_SEGMENT
        assert all(segment.start < time < segment.end for time in segment.times)


def test_a_black_frame_never_wins_even_when_sharpest() -> None:
    """Exposure is a gate, not a score: a sharp black frame still loses."""
    black = Candidate(1.0, sharpness=1e9, exposed=False, hash=0)
    normal = _candidate(2.0, _scene(5))

    assert choose_frames([[black, normal]]) == [normal]


def test_the_sharper_of_two_frames_wins() -> None:
    """Within a segment, the blurred moment loses to the crisp one."""
    frame = _scene(6)
    sharp, soft = _candidate(1.0, frame), _candidate(2.0, _blurred(frame))

    assert choose_frames([[soft, sharp]]) == [sharp]


def test_a_near_copy_of_a_chosen_frame_gives_way_to_the_next_best() -> None:
    """Segment two's sharpest frame repeats segment one's, so its other candidate is taken."""
    first = _candidate(1.0, _scene(7))
    copy = Candidate(2.0, sharpness=first.sharpness * 2, exposed=True, hash=first.hash)
    other = _candidate(2.5, _scene(8))

    assert choose_frames([[first], [copy, other]]) == [first, other]


def test_a_static_clip_gives_one_tile_not_nine_copies() -> None:
    """Every segment shows the same scene, so only the first one adds a tile."""
    frame = _scene(9)
    segments = [[_candidate(float(index), frame)] for index in range(9)]

    assert len(choose_frames(segments)) == 1


def test_a_segment_with_nothing_usable_is_left_out() -> None:
    """A black stretch and an empty segment give no tile; the sheet just has fewer."""
    black = Candidate(1.0, sharpness=5.0, exposed=False, hash=0)
    normal = _candidate(2.0, _scene(10))

    assert choose_frames([[black], [normal], []]) == [normal]


@given(
    duration=st.floats(min_value=0.1, max_value=7200.0),
    max_frames=st.integers(min_value=1, max_value=16),
    data=st.data(),
)
def test_chosen_frames_stay_in_the_trimmed_clip_and_in_order(
    duration: float,
    max_frames: int,
    data: st.DataObject,
) -> None:
    """Whatever the scores, the sheet shows moments inside the clip, in the order they happened."""
    segments = plan_segments(duration, max_frames)
    candidates = [
        [
            Candidate(
                time,
                sharpness=data.draw(st.floats(0, 1000)),
                exposed=data.draw(st.booleans()),
                hash=data.draw(st.integers(0, 2**64 - 1)),
            )
            for time in segment.times
        ]
        for segment in segments
    ]

    chosen = choose_frames(candidates)

    times = [candidate.time for candidate in chosen]
    assert times == sorted(times)
    assert len(chosen) <= len(segments)
    assert all(
        duration * TRIM_SHARE <= time <= duration * (1 - TRIM_SHARE) + 1e-9 for time in times
    )
