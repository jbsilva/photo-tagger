"""
Read a video's header and decode single frames from it with PyAV.

A contact sheet needs a few dozen frames from anywhere in the clip, never every frame. So each frame
comes from a seek: to the keyframe at or before a time (one decode, the cheap case), or on to the
exact time (a decode forward from that keyframe, for clips whose keyframes are too far apart). Each
frame leaves here only as two small arrays, already upright: a grayscale copy to score and an RGB
copy at tile size. No full-size frame stays in memory.
"""

import math
import struct
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
lazy from collections.abc import Generator, Iterator
lazy from pathlib import Path

import numpy as np
from loguru import logger
lazy import av.container
lazy import av.rational
lazy import av.stream
lazy import av.video.frame
lazy import av.video.stream

from photo_tagger.config import is_video
from photo_tagger.errors import VideoDecodeError, VideoSupportError
from photo_tagger.video.support import video_support
from photo_tagger.video.tonemap import hdr_matrix, hdr_transfer, luma, source_gamut, tone_map


# The long side of the grayscale copy a frame is scored on: enough for sharpness and exposure,
# small enough that scoring 27 candidates costs nothing next to their decode.
SCORE_SIDE = 160
_MATRIX_BYTES = 36
# How far back, in seconds, a seek that landed past its target tries again (see _frames_from).
_SEEK_LEADS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
# Damaged packets in a row, with no frame between them, before a search for a frame ends: about 3 s
# of video. A clip whose media data is all damaged would else be read from end to end many times,
# for each of its candidate times.
_MAX_REFUSED = 100
# Codecs of still images, which a container can carry as a video stream of one frame (an MKV's
# cover). MJPEG is left out: old cameras record real movies in it.
_IMAGE_CODECS = frozenset({"bmp", "gif", "png", "tiff", "webp"})
# Demuxers that read a list of other files or streams, not a movie. A text file named photo.mp4 can
# hold such a list, and FFmpeg's probe picks the demuxer from the content, not the name: it would
# then open the files the list names, and their frames would go to the model. Image sequences
# (image2) read their neighbors the same way.
_PLAYLIST_FORMATS = frozenset(
    {"concat", "hls", "applehttp", "dash", "sdp", "rtsp", "image2", "image2pipe"},
)


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """What a video's header says, as the viewer sees it (sizes after the rotation)."""

    # Seconds, or 0 when the header names no length: see VideoReader.measured_info().
    duration: float
    width: int
    height: int
    codec: str
    # Counterclockwise degrees, as the display matrix says: 90 or -90 for a phone held upright.
    rotation: int
    # The stored picture is flipped top to bottom before that rotation: a front camera's mirror.
    mirrored: bool = False


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """One frame, upright, as a grayscale copy to score and an RGB copy at tile size."""

    time: float
    gray: np.ndarray
    rgb: np.ndarray


class _TooDamagedError(Exception):
    """So many packets in a row gave no frame that none is likely to come."""


def _decode_error(path: Path, exc: BaseException) -> VideoDecodeError:
    """Word a PyAV failure for the user, who sees it per file in the summary."""
    return VideoDecodeError(f"{path.name}: not a video photo-tagger can read ({exc})")


@contextmanager
def open_video(path: Path) -> Generator[VideoReader]:
    """
    Open *path* and yield a :class:`VideoReader`; the file is closed on every way out.

    Raises :class:`VideoDecodeError` for a file that is not a video, has no video stream, or is cut
    short, and :class:`~photo_tagger.errors.VideoSupportError` without PyAV. A missing or unreadable
    file keeps its ``FileNotFoundError`` or ``PermissionError``.
    """
    video_support()
    try:
        # Local files only: a playlist that got past the check below could not reach a network.
        # Absolute, so that a relative name such as "a:b.mp4" is not read as a protocol.
        container = av.open(str(path.absolute()), options={"protocol_whitelist": "file"})
    except FileNotFoundError, PermissionError:
        raise
    except (av.FFmpegError, OSError) as exc:
        raise _decode_error(path, exc) from exc
    try:
        if _PLAYLIST_FORMATS.intersection(container.format.name.split(",")):
            msg = f"{path.name}: a playlist, not a video"
            raise VideoDecodeError(msg)
        yield VideoReader(path, container)
    except av.FFmpegError as exc:
        raise _decode_error(path, exc) from exc
    finally:
        container.close()


def probe(path: Path) -> VideoInfo:
    """
    Read *path*'s header: the cheap check that it is a whole, readable video.

    A half-copied MP4 lacks its index (the moov atom), so it fails here, which is what the watcher's
    readiness check and the cache fingerprint rely on. A live recording may name no length in its
    header, and passes with a duration of 0.
    """
    with open_video(path) as reader:
        return reader.info


def ready_for_watch(path: Path) -> bool:
    """
    Say whether the watcher may hand *path* to a batch: a photo always, a video once it opens.

    A half-copied MP4 has no index yet, so it fails the header read until the copy ends. Without
    PyAV every file passes: the batch says what is missing, once.
    """
    if not is_video(path):
        return True
    try:
        probe(path)
    except VideoSupportError:
        return True
    except VideoDecodeError, OSError:
        return False
    return True


class VideoReader:
    """An open video: its header facts, and single frames decoded by time."""

    def __init__(self, path: Path, container: av.container.InputContainer) -> None:
        """Take an open *container*; :func:`open_video` builds this and closes the container."""
        if not container.streams.video:
            msg = f"{path.name}: has no video stream"
            raise VideoDecodeError(msg)
        self._path = path
        self._container = container
        self._stream: av.video.stream.VideoStream = _movie_stream(container)
        # PyAV gives None for a time base of 0 denominator, and a 0 one divides by zero in a seek.
        time_base = self._stream.time_base
        if not time_base or time_base < 0:
            msg = f"{path.name}: the video stream has no time base; the header may be broken"
            raise VideoDecodeError(msg)
        self._time_base = time_base
        # Many MPEG-TS files (AVCHD) and cut clips start their timestamps far from 0, at 600 s
        # say. Times here count from the first frame, so a seek adds this back.
        self._origin: int = self._stream.start_time or 0
        # Old HD camcorders store 1440x1080 pixels that show as 1920x1080. A remux can say so in the
        # container alone, which wins, as in FFmpeg's av_guess_sample_aspect_ratio.
        sar = self._stream.sample_aspect_ratio or self._stream.codec_context.sample_aspect_ratio
        self._pixel_shape = float(sar) if sar and sar > 0 else 1.0
        # Slice threads, not frame threads: a frame-threaded decoder takes in a frame per thread
        # before the first comes out, so each seek decoded a dozen 4K frames to show one. On 4K
        # HEVC, 27 keyframe seeks took 16 s that way and 0.5 s with slice threads.
        self._stream.codec_context.thread_type = "SLICE"
        # Packets refused since the last frame, over all seeks: once a clip looks damaged from end
        # to end, each further seek gives up at its first bad packet, not after 100 more.
        self._refused = 0
        # The timestamp from which a read to the end of the file gave no frame (see _decoded).
        self._silent_from: int | None = None
        self.info = self._read_info()

    def _read_info(self) -> VideoInfo:
        """Gather the header facts, turning the size the way the display matrix turns the image."""
        stream = self._stream
        rotation, mirrored = _orientation(stream)
        width = round(stream.codec_context.width * self._pixel_shape)
        height = stream.codec_context.height
        if width <= 0 or height <= 0:
            msg = f"{self._path.name}: has no picture size; the header may be broken"
            raise VideoDecodeError(msg)
        if rotation % 180:
            width, height = height, width
        return VideoInfo(
            duration=max(0.0, _duration(self._container, stream)),
            width=width,
            height=height,
            codec=stream.codec_context.name,
            rotation=rotation,
            mirrored=mirrored,
        )

    def measured_info(self) -> VideoInfo:
        """
        Return the header facts, with the length read from the packets when the header has none.

        A live recorder (a browser's WebM) writes its header before it knows the length, and one
        that was killed never adds it. The measure reads the whole file, so only a caller that is
        about to decode frames asks: a header read stays cheap.
        """
        if self.info.duration > 0:
            return self.info
        ends = (
            packet.pts + (packet.duration or 0)
            for packet in self._container.demux(self._stream)
            if packet.pts is not None
        )
        end = max(ends, default=None)
        if end is None:
            msg = f"{self._path.name}: has no duration; the file may be cut short"
            raise VideoDecodeError(msg)
        # 0 for a clip of one frame whose packet names no length: that frame still makes a sheet.
        length = max(0.0, frame_time(end, self._origin, self._time_base))
        self.info = replace(self.info, duration=length)
        return self.info

    def frame_at(self, time: float, *, exact: bool, tile_side: int) -> DecodedFrame | None:
        """
        Decode the frame at *time* seconds, or None past the last frame or in a damaged stretch.

        Without *exact*, the frame is the keyframe at or before *time*: it decodes alone. With
        *exact*, decoding goes on from there to the first frame at or after *time*. *tile_side* is
        the long side of the RGB copy.
        """
        target = self._timestamp(time)
        if self._silent_from is not None and target >= self._silent_from:
            return None
        try:
            for frame in self._frames_from(target):
                if exact and frame.pts is not None and frame.pts < target:
                    continue
                return self._arrays(frame, tile_side)
        except _TooDamagedError:
            logger.debug("video_stretch_too_damaged", file=self._path.name, time=time)
        return None

    def frames_around(self, time: float, *, tile_side: int) -> Iterator[DecodedFrame]:
        """
        Yield the frame on screen at *time* seconds, then the first one after it.

        A slide of a screen recording can stay for 20 s, and :meth:`frame_at` passes over it to the
        next. Either one is missing past an end of the clip or in a damaged stretch.
        """
        target = self._timestamp(time)
        if self._silent_from is not None and target >= self._silent_from:
            return
        shown = after = None
        try:
            for frame in self._frames_from(target):
                if frame.pts is not None and frame.pts > target:
                    after = frame
                    break
                shown = frame
        except _TooDamagedError:
            logger.debug("video_stretch_too_damaged", file=self._path.name, time=time)
            # The reading stopped on its way: an earlier frame is not known to be still on screen.
            if shown is not None and shown.pts != target:
                shown = None
        for frame in (shown, after):
            if frame is not None:
                yield self._arrays(frame, tile_side)

    def _timestamp(self, time: float) -> int:
        """Return *time* seconds in stream units, counted from the first frame."""
        # Rounded, not cut: a time read back from a frame's timestamp must seek to that frame,
        # not to the one before it, which sits behind the previous keyframe.
        return self._origin + round(max(time, 0.0) / self._time_base)

    def _frames_from(self, target: int) -> Iterator[av.video.frame.VideoFrame]:
        """
        Yield the frames from a keyframe at or before *target*, a timestamp in stream units.

        An MPEG-TS file has no index, so FFmpeg's backward seek can land on the keyframe after the
        target, or past the last frame. Each miss seeks again further back, and at the end from the
        start of the file, which always lands on the first frame. Raises :class:`VideoDecodeError`
        when the file has none.
        """
        stream = self._stream
        for lead in _SEEK_LEADS:
            self._container.seek(
                target - round(lead / self._time_base),
                stream=stream,
                backward=True,
                any_frame=False,
            )
            frames = self._decoded()
            first = next(frames, None)
            if first is not None and first.pts is not None and first.pts <= target:
                yield first
                yield from frames
                return
        self._container.seek(0)
        frames = self._decoded()
        first = next(frames, None)
        if first is None:
            # The whole file was just read for nothing, and any other seek would read it all again.
            msg = f"{self._path.name}: no frame of the video could be decoded"
            raise VideoDecodeError(msg)
        yield first
        yield from frames

    def _decoded(self) -> Iterator[av.video.frame.VideoFrame]:
        """
        Yield the frames with a timestamp from here on, passing over the packets that are damaged.

        A bad stretch (a card error) costs its own frames, as in a player, not the whole clip.

        The AV1 decoder takes a packet of zeros without an error, so a bad stretch there shows only
        as silence. (It refuses the healthy packets after a seek that missed the keyframe.) When it
        lasts to the end of the file, its start is kept: each later seek into it would read the rest
        of the file again. In H.264, silence is no damage: a clip that refreshes its picture strip
        by strip gives no frame for up to 240 packets after a seek (in 4K).
        """
        silence_is_damage = self._stream.codec_context.codec.canonical_name == "av1"
        silent = 0
        silent_from: int | None = None
        for packet in self._container.demux(self._stream):
            try:
                frames = packet.decode()
            except av.FFmpegError as exc:
                self._refused += 1
                if self._refused >= _MAX_REFUSED:
                    raise _TooDamagedError from exc
                continue
            if frames:
                self._refused = silent = 0
            elif silence_is_damage:
                silent_from = silent_from if silent else packet.pts
                silent += 1
            yield from (frame for frame in frames if frame.pts is not None)
        if silent >= _MAX_REFUSED:
            self._silent_from = silent_from
            raise _TooDamagedError

    def _arrays(self, frame: av.video.frame.VideoFrame, tile_side: int) -> DecodedFrame:
        """Scale *frame* to the two small copies and turn them upright."""
        stream = self._stream.codec_context
        if (transfer := hdr_transfer(frame.color_trc, stream.color_trc)) is not None:
            gamut = source_gamut(frame.color_primaries, stream.color_primaries)
            matrix = hdr_matrix(frame.colorspace, stream.colorspace)
            # Scaled first, so the tone map runs on a tile, never on a 4K frame.
            rgb = tone_map(_rgb48(frame, tile_side, self._pixel_shape, matrix), transfer, gamut)
            gray = luma(
                tone_map(_rgb48(frame, SCORE_SIDE, self._pixel_shape, matrix), transfer, gamut),
            )
        else:
            score_size = _fit(frame, SCORE_SIDE, self._pixel_shape)
            tile_size = _fit(frame, tile_side, self._pixel_shape)
            gray = frame.reformat(*score_size, format="gray").to_ndarray()
            rgb = frame.reformat(*tile_size, format="rgb24").to_ndarray()
        return DecodedFrame(
            time=frame_time(frame.pts, self._origin, self._time_base),
            gray=self._upright(gray),
            rgb=self._upright(rgb),
        )

    def _upright(self, stored: np.ndarray) -> np.ndarray:
        """Flip and turn a stored picture the way the display matrix says."""
        if self.info.mirrored:
            stored = stored[::-1]
        return np.ascontiguousarray(np.rot90(stored, (self.info.rotation // 90) % 4))


def frame_time(pts: int | None, origin: int, time_base: Fraction | av.rational.AVRational) -> float:
    """
    Return the seconds from the first frame to a frame at *pts*; a frame with none sits at 0.

    *pts* 0 is a real time: a clip with B-frames can start at -1001 ticks, and 0 comes after it.
    """
    return float(((origin if pts is None else pts) - origin) * time_base)


def _rgb48(
    frame: av.video.frame.VideoFrame,
    long_side: int,
    pixel_shape: float,
    matrix: int | None,
) -> np.ndarray:
    """Return *frame* scaled to *long_side* as 16-bit RGB, still under its HDR curve."""
    size = _fit(frame, long_side, pixel_shape)
    return frame.reformat(*size, format="rgb48le", src_colorspace=matrix).to_ndarray()


def _fit(frame: av.video.frame.VideoFrame, long_side: int, pixel_shape: float) -> tuple[int, int]:
    """
    Return the size that fits *frame*, as shown, into *long_side*, never larger than it is shown.

    *pixel_shape* is the width of one pixel over its height, so 4:3 pixels widen the frame.
    """
    width = frame.width * pixel_shape
    scale = min(1.0, long_side / max(width, frame.height))
    return max(1, round(width * scale)), max(1, round(frame.height * scale))


def _movie_stream(container: av.container.InputContainer) -> av.video.stream.VideoStream:
    """
    Return the video stream that holds the movie, not a cover image.

    An MKV or an MP4 can carry its cover as a video stream of one picture, even ahead of the movie.
    A still-image codec loses first (an MKV muxer may drop the cover flag and keep the default one),
    then a stream that is not the default.
    """
    still = av.stream.Disposition.attached_pic | av.stream.Disposition.still_image

    def rank(stream: av.video.stream.VideoStream) -> tuple[bool, bool, bool]:
        disposition = stream.disposition
        return (
            bool(disposition & still),
            stream.codec_context.name in _IMAGE_CODECS,
            av.stream.Disposition.default not in disposition,
        )

    return min(container.streams.video, key=rank)


def _duration(container: av.container.InputContainer, stream: av.video.stream.VideoStream) -> float:
    """Return the video stream's duration in seconds, else the container's, else 0."""
    # Some MKV and WebM files give the stream a duration of 0 and the container the real one.
    if stream.duration and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return float(Fraction(container.duration, 1_000_000))
    return 0.0


def _orientation(stream: av.video.stream.VideoStream) -> tuple[int, bool]:
    """
    Return the display rotation, and whether the picture is mirrored before it.

    The rotation is in counterclockwise degrees, a multiple of 90. A mirror flips the picture top to
    bottom, before the rotation: a flip from left to right is such a mirror and then a half turn.

    Both come from the display matrix in the header, so reading them decodes no frame: the cache
    fingerprint and the watcher's readiness check promise a header read only. The matrix is nine
    32-bit fixed-point numbers, read the way FFmpeg's av_display_rotation_get reads them.
    """
    matrix = (stream.codec_context.coded_side_data or {}).get("display_matrix")
    if matrix is None or len(bytes(matrix)) != _MATRIX_BYTES:
        return 0, False
    m = struct.unpack("=9i", bytes(matrix))
    scale_x, scale_y = math.hypot(m[0], m[3]), math.hypot(m[1], m[4])
    if not scale_x or not scale_y:
        return 0, False
    degrees = -math.degrees(math.atan2(m[1] / scale_y, m[0] / scale_x))
    # The angle is that of the x axis alone. A negative determinant means that the y axis lies on
    # the other side of it than in the stored picture: a mirror.
    return round(degrees / 90) * 90, m[0] * m[4] < m[1] * m[3]
