"""
Turn a video into the one contact sheet the model sees: decode, choose, lay out, encode.

The decoder, the selection policy, and the sheet each live in a module of their own; this one only
runs them in order and keeps the frames each candidate came from.
"""

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger
from pydantic_ai import BinaryContent

from photo_tagger.config import DEFAULT_JPEG_QUALITY, DEFAULT_VIDEO_FRAMES, DEFAULT_VIDEO_SHEET_SIZE
from photo_tagger.errors import VideoDecodeError
from photo_tagger.video.decode import open_video
from photo_tagger.video.quality import dhash, is_exposed, sharpness
from photo_tagger.video.sampling import Candidate, Segment, choose_frames, plan_segments
from photo_tagger.video.sheet import SheetLayout, compose, plan_layout


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

    from photo_tagger.video.decode import DecodedFrame, VideoInfo, VideoReader


# The version of how a sheet is made: the decode, the tone map, the frame choice, and the layout.
# The file fingerprint includes it, so a release that changes any of them builds the sheet again
# instead of replaying the answer about the old one. Bump it with each such change.
SHEET_VERSION = 1
# 128-bit BLAKE2b, as the photo cache's file hash.
_SHEET_DIGEST_BYTES = 16


@dataclass(frozen=True, slots=True)
class SheetSettings:
    """What shapes a sheet; each one changes the bytes, so each one is part of its cache key."""

    max_frames: int = DEFAULT_VIDEO_FRAMES
    sheet_size: int = DEFAULT_VIDEO_SHEET_SIZE
    jpeg_quality: int = DEFAULT_JPEG_QUALITY


@dataclass(frozen=True, slots=True)
class PreparedVideo:
    """The sheet the model gets, and what the prompt and the cache need to know about it."""

    content: BinaryContent
    info: VideoInfo
    # The times of the tiles, in seconds, in the order the sheet shows them.
    times: tuple[float, ...]
    sheet_hash: str
    # How long the decode and the sheet took, for telemetry's coarse bucket.
    seconds: float = 0.0


def prepare_video_for_agent(path: Path, settings: SheetSettings | None = None) -> PreparedVideo:
    """
    Build the contact sheet of *path*.

    The video is only read. Raises :class:`~photo_tagger.errors.VideoDecodeError` when no frame of
    it decodes.
    """
    settings = settings or SheetSettings()
    started = time.perf_counter()
    with open_video(path) as reader:
        info = reader.info
        segments = plan_segments(info.duration, settings.max_frames)
        layout = plan_layout(len(segments), (info.width, info.height), settings.sheet_size)
        frames: dict[float, DecodedFrame] = {}
        scored = [_candidates(reader, segment, layout.tile_side, frames) for segment in segments]
        chosen = choose_frames(scored) or _best_of(scored)
        if not chosen:
            msg = f"{path.name}: no frame of the video could be decoded"
            raise VideoDecodeError(msg)
        tiles, layout = _tiles(
            reader,
            info=info,
            chosen=chosen,
            frames=frames,
            settings=settings,
            layout=layout,
        )
    jpeg = compose(tiles, layout, settings.jpeg_quality)
    digest = hashlib.blake2b(jpeg, digest_size=_SHEET_DIGEST_BYTES).hexdigest()
    seconds = round(time.perf_counter() - started, 3)
    logger.debug(
        "video_sheet_built",
        file=path.name,
        frames=len(chosen),
        candidates=len(frames),
        seconds=seconds,
    )
    return PreparedVideo(
        content=BinaryContent(data=jpeg, media_type="image/jpeg"),
        info=info,
        times=tuple(candidate.time for candidate in chosen),
        sheet_hash=digest,
        seconds=seconds,
    )


def _candidates(
    reader: VideoReader,
    segment: Segment,
    tile_side: int,
    frames: dict[float, DecodedFrame],
) -> list[Candidate]:
    """
    Decode and score the frames to choose from in *segment*.

    Keyframes first: each decodes alone. A keyframe seek lands at or before its time, so with
    sparse keyframes it can land in an earlier segment; when none lands inside this one, one exact
    seek to the segment's middle decodes forward instead (slower, so only one).
    """
    found: list[Candidate] = []
    for target in segment.times:
        frame = reader.frame_at(target, exact=False, tile_side=tile_side)
        if frame is not None and segment.holds(frame.time):
            _keep(frame, frames, found)
    if not found:
        middle = segment.times[len(segment.times) // 2]
        frame = reader.frame_at(middle, exact=True, tile_side=tile_side)
        if frame is not None:
            _keep(frame, frames, found)
    return found


def _keep(frame: DecodedFrame, frames: dict[float, DecodedFrame], found: list[Candidate]) -> None:
    """Score *frame* and add it, once: two times can seek to the same keyframe."""
    if frame.time in frames:
        return
    frames[frame.time] = frame
    found.append(
        Candidate(
            time=frame.time,
            sharpness=sharpness(frame.gray),
            exposed=is_exposed(frame.gray),
            hash=dhash(frame.gray),
        ),
    )


def _best_of(scored: list[list[Candidate]]) -> list[Candidate]:
    """
    Fall back to the sharpest frame of all when none passed the exposure check.

    A clip shot at night is dark from end to end: one dark tile beats no answer.
    """
    every = [candidate for segment in scored for candidate in segment]
    return [max(every, key=lambda candidate: candidate.sharpness)] if every else []


def _tiles(  # noqa: PLR0913 - the parts of one sheet, passed on from the caller's scope.
    reader: VideoReader,
    *,
    info: VideoInfo,
    chosen: list[Candidate],
    frames: dict[float, DecodedFrame],
    settings: SheetSettings,
    layout: SheetLayout,
) -> tuple[list[np.ndarray], SheetLayout]:
    """
    Return the RGB tiles of *chosen* and the layout they fit.

    Fewer frames than planned get a smaller grid with larger tiles, so those frames decode again at
    the larger size rather than being scaled up.
    """
    final = plan_layout(len(chosen), (info.width, info.height), settings.sheet_size)
    if final.tile_side <= layout.tile_side:
        return [frames[candidate.time].rgb for candidate in chosen], final
    tiles = []
    for candidate in chosen:
        frame = reader.frame_at(candidate.time, exact=True, tile_side=final.tile_side)
        tiles.append(frame.rgb if frame is not None else frames[candidate.time].rgb)
    return tiles, final
