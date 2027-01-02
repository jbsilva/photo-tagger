"""Tests for the video header probe and single-frame decoding, on the fixture clips."""

import gc
import shutil
import sys
import warnings
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
lazy from collections.abc import Callable, Iterable, Iterator

import numpy as np
import pytest
lazy from av.container import InputContainer
lazy from av.packet import Packet
lazy from av.stream import Disposition
lazy from av.video.frame import VideoFrame
lazy from av.video.stream import VideoStream

from photo_tagger.errors import VideoDecodeError
from photo_tagger.failures import classify_failure, is_permanent_failure


pytest.importorskip("av")

from photo_tagger.video.decode import (
    SCORE_SIDE,
    _movie_stream,
    frame_time,
    open_video,
    probe,
    ready_for_watch,
)
from photo_tagger.video.fingerprint import video_fingerprint
from photo_tagger.video.prepare import SheetSettings, prepare_video_for_agent
from photo_tagger.video.preview import middle_frame_jpeg


VIDEOS = Path(__file__).parent / "data" / "video"
# The display rotation make_video_fixtures.py gives portrait.mov, in counterclockwise degrees.
_QUARTER_TURN = 90
_HALF_TURN = 180
# The exact seeks of test_a_frame_time_seeks_back_to_the_same_frame.
_SEEKS = 3
# More than the damaged packets one clip may cost, and far fewer than its seeks could read.
_FEW_READS = 200
_JPEG_START = b"\xff\xd8"


def test_probe_reads_the_size_codec_and_duration_of_a_clip() -> None:
    """The 4 s landscape fixture is 160x90 H.264."""
    info = probe(VIDEOS / "landscape.mp4")

    assert (info.width, info.height, info.codec, info.rotation) == (160, 90, "h264", 0)
    assert info.duration == pytest.approx(4.0, abs=0.05)


def test_a_portrait_phone_clip_is_upright() -> None:
    """The display matrix turns the stored 160x90 picture into a 90x160 one, as a phone shows it."""
    with open_video(VIDEOS / "portrait.mov") as reader:
        frame = reader.frame_at(0.5, exact=False, tile_side=80)

    assert reader.info.rotation == _QUARTER_TURN
    assert (reader.info.width, reader.info.height) == (90, 160)
    assert frame is not None
    assert frame.rgb.shape[0] > frame.rgb.shape[1]
    assert frame.gray.shape[0] > frame.gray.shape[1]


def test_a_frame_comes_at_the_two_small_sizes() -> None:
    """The scoring copy is gray; the tile copy is RGB; neither is larger than the frame itself."""
    with open_video(VIDEOS / "landscape.mp4") as reader:
        frame = reader.frame_at(2.0, exact=False, tile_side=80)

    assert frame is not None
    assert frame.rgb.shape == (45, 80, 3)
    # The fixture is 160x90, as wide as SCORE_SIDE, so the gray copy keeps its size.
    assert frame.gray.shape == (90, SCORE_SIDE)


def test_a_keyframe_seek_lands_on_the_keyframe_before_the_time() -> None:
    """The landscape fixture has a keyframe each second; 2.5 s gives the one at 2 s."""
    with open_video(VIDEOS / "landscape.mp4") as reader:
        frame = reader.frame_at(2.5, exact=False, tile_side=80)

    assert frame is not None
    assert frame.time == pytest.approx(2.0)


def test_an_exact_seek_decodes_on_from_the_only_keyframe() -> None:
    """With one keyframe in 6 s, a keyframe seek always gives 0 s; an exact one reaches the time."""
    with open_video(VIDEOS / "one_keyframe.mp4") as reader:
        keyframe = reader.frame_at(4.0, exact=False, tile_side=80)
        exact = reader.frame_at(4.0, exact=True, tile_side=80)

    assert keyframe is not None
    assert exact is not None
    assert keyframe.time == pytest.approx(0.0)
    assert exact.time == pytest.approx(4.0)


def test_a_seek_past_the_end_gives_no_frame() -> None:
    """An exact seek after the last frame finds nothing to return."""
    with open_video(VIDEOS / "short.mp4") as reader:
        assert reader.frame_at(30.0, exact=True, tile_side=80) is None


@pytest.mark.parametrize("name", ["truncated.mp4", "not_a_video.mp4"])
def test_a_file_that_is_no_whole_video_raises_a_decode_error(name: str) -> None:
    """A half-copied MP4 and a text file named .mp4 get a message, not a PyAV traceback."""
    with pytest.raises(VideoDecodeError, match=name):
        probe(VIDEOS / name)


def test_a_missing_file_keeps_its_own_error(tmp_path: Path) -> None:
    """A file that went away is no corrupt video: the caller already handles FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "gone.mp4")


def test_a_file_with_only_sound_has_no_video_stream(tmp_path: Path) -> None:
    """An audio-only M4A renamed .mp4 is no video."""
    av = pytest.importorskip("av")
    path = tmp_path / "voice.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("aac", rate=8000)
        frame = av.AudioFrame(format="fltp", layout="mono", samples=1024)
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        frame.rate = 8000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    with pytest.raises(VideoDecodeError, match="no video stream"):
        probe(path)


def test_no_file_stays_open_after_a_read_or_a_failure(tmp_path: Path) -> None:
    """Every path closes the container: a leaked handle would hold a file the user moves."""
    broken = Path(shutil.copy2(VIDEOS / "truncated.mp4", tmp_path / "broken.mp4"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        probe(VIDEOS / "landscape.mp4")
        with pytest.raises(VideoDecodeError):
            probe(broken)
        gc.collect()
    broken.unlink()
    assert not broken.exists()


def test_a_decode_error_is_a_permanent_video_read_failure() -> None:
    """The retry pass skips a corrupt clip, and the summary names it apart from a bad photo."""
    exc = VideoDecodeError("clip.mp4: cut short")

    assert classify_failure(exc) == "video-read"
    assert is_permanent_failure(exc)


def test_a_clip_with_a_half_turn_is_shown_turned_over() -> None:
    """The fixture stores the landscape scene; its 180 degree matrix tells players to turn it."""
    with open_video(VIDEOS / "upside_down.mp4") as reader:
        turned = reader.frame_at(0.0, exact=True, tile_side=160)
        rotation = reader.info.rotation
    with open_video(VIDEOS / "landscape.mp4") as reader:
        level = reader.frame_at(0.0, exact=True, tile_side=160)

    assert turned is not None
    assert level is not None
    assert abs(rotation) == _HALF_TURN
    upright = np.abs(turned.rgb.astype(int) - level.rgb.astype(int)).mean()
    flipped = np.abs(turned.rgb.astype(int) - np.rot90(level.rgb, 2).astype(int)).mean()
    assert flipped < upright


def _with_display_matrix(target: Path, a: int, b: int, c: int, d: int) -> Path:
    """
    Copy the landscape clip with another display matrix in its header.

    A stored pixel (x, y) is shown at (a*x + c*y, b*x + d*y), with y pointing down.
    """
    data = bytearray((VIDEOS / "landscape.mp4").read_bytes())
    # The matrix follows 40 bytes of other fields in the track header.
    # cspell:ignore tkhd - the name of that box in an MP4.
    start = data.index(b"tkhd") + 4 + 40
    one = 1 << 16
    values = (a * one, b * one, 0, c * one, d * one, 0, 0, 0, 1 << 30)
    data[start : start + 36] = b"".join(value.to_bytes(4, "big", signed=True) for value in values)
    target.write_bytes(data)
    return target


@pytest.mark.parametrize(
    ("matrix", "as_shown"),
    [
        ((-1, 0, 0, 1), lambda stored: stored[:, ::-1]),
        ((1, 0, 0, -1), lambda stored: stored[::-1]),
        ((0, 1, 1, 0), lambda stored: stored.swapaxes(0, 1)),
        ((0, -1, -1, 0), lambda stored: stored[::-1, ::-1].swapaxes(0, 1)),
    ],
    ids=["left-right", "upside-down", "transposed", "transposed-half-turn"],
)
def test_a_mirrored_clip_is_shown_as_a_player_shows_it(
    tmp_path: Path,
    matrix: tuple[int, int, int, int],
    as_shown: Callable[[np.ndarray], np.ndarray],
) -> None:
    """A mirror was read as a turn, so a clip flipped left to right came out upside down."""
    with open_video(VIDEOS / "landscape.mp4") as reader:
        stored = reader.frame_at(0.0, exact=True, tile_side=160)
    with open_video(_with_display_matrix(tmp_path / "mirrored.mp4", *matrix)) as reader:
        shown = reader.frame_at(0.0, exact=True, tile_side=160)

    assert stored is not None
    assert shown is not None
    assert np.array_equal(shown.rgb, as_shown(stored.rgb))
    assert np.array_equal(shown.gray, as_shown(stored.gray))


class _CountedReads:
    """An open container that notes each packet and each frame read from it."""

    def __init__(self, container: InputContainer, reads: list[object]) -> None:
        self._container = container
        self._reads = reads

    def __getattr__(self, name: str) -> object:
        return getattr(self._container, name)

    def _noted[T](self, items: Iterable[T]) -> Iterator[T]:
        for item in items:
            self._reads.append(item)
            yield item

    def decode(self, stream: VideoStream) -> Iterator[VideoFrame]:
        return self._noted(self._container.decode(stream))

    def demux(self, stream: VideoStream) -> Iterator[Packet[VideoStream]]:
        return self._noted(self._container.demux(stream))


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Return the packets and frames that every video opened from here on is read by."""
    av = pytest.importorskip("av")
    noted: list[object] = []
    real_open = av.open
    monkeypatch.setattr(av, "open", lambda *a, **k: _CountedReads(real_open(*a, **k), noted))
    return noted


def test_a_header_read_decodes_no_frame(reads: list[object]) -> None:
    """The cache fingerprint and the watcher rely on probe reading the header alone."""
    info = probe(VIDEOS / "portrait.mov")

    assert info.rotation == _QUARTER_TURN
    assert reads == []


def _damaged(source: Path, target: Path, *, start: float, end: float) -> Path:
    """Copy *source* with the media data between two shares of its packets set to zero."""
    av = pytest.importorskip("av")
    container = av.open(str(source))
    packets = [(p.pos or 0, p.size) for p in container.demux(container.streams.video[0])]
    container.close()
    data = bytearray(source.read_bytes())
    for pos, size in packets[int(len(packets) * start) : int(len(packets) * end)]:
        data[pos : pos + size] = bytes(size)
    target.write_bytes(data)
    return target


def test_a_damaged_stretch_costs_its_own_frames_not_the_clip(tmp_path: Path) -> None:
    """A card error in the middle: a player shows a glitch, and the rest still makes a sheet."""
    clip = _damaged(VIDEOS / "landscape.mp4", tmp_path / "glitch.mp4", start=0.4, end=0.6)

    assert prepare_video_for_agent(clip).times
    with open_video(clip) as reader:
        before = reader.frame_at(1.2, exact=True, tile_side=80)
        inside = reader.frame_at(2.0, exact=True, tile_side=80)
        after = reader.frame_at(3.0, exact=False, tile_side=80)
    assert before is not None
    assert before.time == pytest.approx(1.2)
    # The stretch runs from 1.6 s to 2.4 s, and the search goes on to the first frame past it.
    assert inside is not None
    assert inside.time == pytest.approx(2.4)
    assert after is not None
    assert after.time == pytest.approx(3.0)


def _repeated(source: Path, target: Path, *, times: int) -> Path:
    """Write the packets of *source* to *target* that many *times*, one round after the other."""
    av = pytest.importorskip("av")
    with closing(av.open(str(target), "w")) as joined:
        stream = None
        for turn in range(times):
            with closing(av.open(str(source))) as clip:
                video = clip.streams.video[0]
                shift = turn * (video.duration or 0)
                # Opaque: a plain copy asks for the encoder of the codec, which PyAV may lack.
                stream = stream or joined.add_stream_from_template(video, opaque=True)
                for packet in clip.demux(video):
                    if packet.pts is None or packet.dts is None:
                        continue  # the flush at the end
                    packet.pts += shift
                    packet.dts += shift
                    packet.stream = stream
                    joined.mux(packet)
    return target


@pytest.mark.parametrize(("start", "sheet"), [(0.0, False), (0.5, True)])
def test_a_long_clip_damaged_to_its_end_is_read_twice_at_most(
    tmp_path: Path,
    reads: list[object],
    start: float,
    *,
    sheet: bool,
) -> None:
    """The AV1 decoder reports no damage, so each seek read the rest of the file 7 times or more."""
    whole = _repeated(VIDEOS / "av1.mp4", tmp_path / "whole.mp4", times=20)
    reads.clear()
    clip = _damaged(whole, tmp_path / "gone.mp4", start=start, end=1.0)
    one_read = len(reads)
    reads.clear()

    if sheet:
        assert prepare_video_for_agent(clip).times
    else:
        with pytest.raises(VideoDecodeError, match="no frame of the video could be decoded"):
            prepare_video_for_agent(clip)

    assert 0 < len(reads) <= 2 * one_read


def test_a_clip_that_refreshes_strip_by_strip_is_not_taken_for_damaged(tmp_path: Path) -> None:
    """After a seek, H.264 of this kind gives no frame until each strip was sent once: 120 here."""
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("this PyAV has no H.264 encoder")
    clip = tmp_path / "strips.mp4"
    with closing(av.open(str(clip), "w")) as container:
        stream = container.add_stream(
            "libx264",
            rate=30,
            options={"x264-params": "intra-refresh=1:keyint=130", "sc_threshold": "0"},
        )
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 1920, 64, "yuv420p"
        for shade in range(240):
            picture = np.full((64, 1920, 3), shade, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        container.mux(stream.encode(None))

    with open_video(clip) as reader:
        late = [reader.frame_at(time, exact=True, tile_side=80) for time in (5.0, 6.0, 7.0)]

    assert [frame.time for frame in late if frame] == pytest.approx([5.0, 6.0, 7.0])


@pytest.mark.parametrize("name", ["landscape.mp4", "av1.mp4"])
def test_a_wholly_damaged_clip_fails_soon(tmp_path: Path, reads: list[object], name: str) -> None:
    """
    Each seek for a frame would else read on to the end: hours for a long clip on a NAS.

    The H.264 decoder refuses the packets, and the AV1 one takes them and gives no frame.
    """
    clip = _damaged(VIDEOS / name, tmp_path / "gone.mp4", start=0.0, end=1.0)
    reads.clear()

    with pytest.raises(VideoDecodeError, match="no frame of the video could be decoded"):
        prepare_video_for_agent(clip)

    assert len(reads) < _FEW_READS


def _recorded_live(target: Path, *, share: float = 1.0, empty_streams: int = 0) -> Path:
    """
    Write the landscape clip as a live recorder does: no length in the header, no index.

    *share* cuts the file short, and *empty_streams* puts streams with no frame ahead of the clip's.
    """
    av = pytest.importorskip("av")
    source = av.open(str(VIDEOS / "landscape.mp4"))
    live = av.open(str(target), "w", format="matroska", options={"live": "1"})
    for _ in range(empty_streams):
        live.add_stream_from_template(source.streams.video[0])
    stream = live.add_stream_from_template(source.streams.video[0])
    for packet in source.demux(source.streams.video[0]):
        if packet.dts is not None:
            packet.stream = stream
            live.mux(packet)
    live.close()
    source.close()
    data = target.read_bytes()
    target.write_bytes(data[: int(len(data) * share)])
    return target


@pytest.mark.parametrize(("share", "length"), [(1.0, 4.0), (0.6, 2.2)])
def test_a_live_recording_is_measured_for_its_sheet(
    tmp_path: Path,
    share: float,
    length: float,
) -> None:
    """A browser's WebM has no length in its header, nor has the MKV of a killed recorder."""
    clip = _recorded_live(tmp_path / "live.mkv", share=share)

    prepared = prepare_video_for_agent(clip)

    assert prepared.info.duration == pytest.approx(length, abs=0.4)
    assert prepared.times
    assert middle_frame_jpeg(clip, max_size=80).startswith(_JPEG_START)


def test_a_live_recording_can_be_measured_twice(tmp_path: Path) -> None:
    """The first measure reads to the end of the file, where a second one would find no packet."""
    with open_video(_recorded_live(tmp_path / "live.mkv")) as reader:
        first = reader.measured_info()

        assert first.duration == pytest.approx(4.0, abs=0.4)
        assert reader.measured_info() == first


def test_a_live_recording_of_one_frame_makes_a_sheet_of_it(tmp_path: Path) -> None:
    """AV1 in a WebM says nothing of how long a frame lasts, so the clip measures 0 seconds."""
    av = pytest.importorskip("av")
    clip = tmp_path / "live.webm"
    with (
        closing(av.open(str(VIDEOS / "av1.mp4"))) as source,
        closing(av.open(str(clip), "w", options={"live": "1"})) as live,
    ):
        video = source.streams.video[0]
        packet = next(source.demux(video))
        packet.stream = live.add_stream_from_template(video, opaque=True)
        live.mux(packet)

    assert prepare_video_for_agent(clip).times == (0.0,)
    assert middle_frame_jpeg(clip, max_size=80).startswith(_JPEG_START)


def test_a_header_read_does_not_measure_a_live_recording(
    tmp_path: Path,
    reads: list[object],
) -> None:
    """The measure reads the whole file; the watcher and the fingerprint ask far too often."""
    clip = _recorded_live(tmp_path / "live.mkv")
    reads.clear()

    assert probe(clip).duration == 0
    first, second = (video_fingerprint(clip, SheetSettings()) for _ in range(2))
    assert first == second
    assert ready_for_watch(clip)
    assert reads == []


def test_a_live_recording_with_no_frame_is_cut_short(tmp_path: Path) -> None:
    """The recorder announced a movie and stopped before its first frame: nothing to measure."""
    clip = _recorded_live(tmp_path / "live.mkv", empty_streams=1)

    with pytest.raises(VideoDecodeError, match="cut short"):
        prepare_video_for_agent(clip)


def test_times_count_from_the_first_frame_of_a_clip_that_starts_late() -> None:
    """An AVCHD-style clip whose timestamps start at 600 s still seeks within its own 4 s."""
    with open_video(VIDEOS / "start_offset.mts") as reader:
        first = reader.frame_at(0.0, exact=True, tile_side=80)
        middle = reader.frame_at(2.0, exact=True, tile_side=80)

    assert reader.info.duration == pytest.approx(4.0, abs=0.1)
    assert first is not None
    assert middle is not None
    assert first.time == pytest.approx(0.0, abs=0.05)
    assert middle.time == pytest.approx(2.0, abs=0.05)


def test_a_frame_time_seeks_back_to_the_same_frame() -> None:
    """A time read off a frame must land on it, not one frame early behind the last keyframe."""
    with open_video(VIDEOS / "start_offset.mts") as reader:
        times = [
            frame.time
            for second in (0.3, 1.7, 2.9)
            if (frame := reader.frame_at(second, exact=True, tile_side=40)) is not None
        ]
        again = [reader.frame_at(time, exact=True, tile_side=40) for time in times]

    assert len(times) == len(again) == _SEEKS
    assert [frame.time for frame in again if frame is not None] == times


@pytest.mark.parametrize("name", ["anamorphic.mp4", "remuxed_aspect.mp4"])
def test_wide_pixels_are_shown_at_their_shape(name: str) -> None:
    """120x90 pixels of a 4:3 shape show as 160x90, set in the codec or by the MP4 box alone."""
    with open_video(VIDEOS / name) as reader:
        frame = reader.frame_at(0.0, exact=True, tile_side=80)

    assert (reader.info.width, reader.info.height) == (160, 90)
    assert frame is not None
    assert frame.rgb.shape == (45, 80, 3)


def test_a_cover_image_ahead_of_the_movie_is_passed_over() -> None:
    """The MKV's first video stream is a one-picture PNG; the movie is the H.264 stream."""
    info = probe(VIDEOS / "cover_art.mkv")

    assert info.codec == "h264"
    assert info.duration == pytest.approx(2.0, abs=0.25)


def test_a_frame_at_tick_zero_after_a_negative_start_is_not_the_first() -> None:
    """B-frames can start a clip at -1001 ticks: 0 is then 1001 ticks in, not the first frame."""
    base = Fraction(1, 30000)

    assert frame_time(-1001, -1001, base) == 0.0
    assert frame_time(0, -1001, base) == pytest.approx(1001 / 30000)
    assert frame_time(None, -1001, base) == 0.0


def test_a_cover_flagged_default_still_loses_to_the_movie() -> None:
    """An MKV muxer can drop the cover flag yet keep the default one on the cover's track."""

    def stream(codec: str, disposition: Disposition) -> SimpleNamespace:
        return SimpleNamespace(
            codec_context=SimpleNamespace(name=codec),
            disposition=disposition,
        )

    cover = stream("png", Disposition.default)
    movie = stream("h264", Disposition(0))
    container = SimpleNamespace(streams=SimpleNamespace(video=[cover, movie]))

    assert _movie_stream(container) is movie  # type: ignore[arg-type, ty:invalid-argument-type]


@pytest.mark.parametrize("time_base", [None, Fraction(0), Fraction(-1, 90_000)])
def test_a_stream_with_no_usable_time_base_is_a_decode_error(
    time_base: Fraction | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PyAV hands over None or 0 for a broken time base; it must not reach a division."""
    from photo_tagger.video import decode  # noqa: PLC0415 - patched here only.

    stream = SimpleNamespace(time_base=time_base)
    monkeypatch.setattr(decode, "_movie_stream", lambda _container: stream)
    container = SimpleNamespace(streams=SimpleNamespace(video=[stream]))

    with pytest.raises(VideoDecodeError, match="time base"):
        decode.VideoReader(Path("odd.mp4"), container)  # type: ignore[arg-type, ty:invalid-argument-type]


def test_a_playlist_named_like_a_video_is_refused_not_followed(tmp_path: Path) -> None:
    """FFmpeg picks the demuxer by content: a concat list would open the clip it names."""
    shutil.copy(VIDEOS / "landscape.mp4", tmp_path / "secret.mp4")
    playlist = tmp_path / "holiday.mp4"
    playlist.write_text("ffconcat version 1.0\nfile 'secret.mp4'\n", encoding="utf-8")

    with pytest.raises(VideoDecodeError, match="playlist"), open_video(playlist):
        pytest.fail("a playlist must not open")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows allows no colon in a file name")
def test_a_relative_name_with_a_colon_is_a_file_not_a_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FFmpeg reads "a:b.mp4" as protocol "a"; the path goes to it in absolute form."""
    shutil.copy(VIDEOS / "landscape.mp4", tmp_path / "a:b.mp4")
    monkeypatch.chdir(tmp_path)

    assert probe(Path("a:b.mp4")).codec == "h264"


def _slides(target: Path, *seconds: int) -> Path:
    """Write a clip with one frame at each of *seconds*, each of another pattern of squares."""
    av = pytest.importorskip("av")
    with closing(av.open(str(target), "w")) as container:
        stream = container.add_stream("mpeg4", rate=1)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 320, 240, "yuv420p"
        for second in seconds:
            squares = np.random.default_rng(second).integers(40, 220, (6, 8, 1), dtype=np.uint8)
            picture = np.repeat(squares.repeat(40, axis=0).repeat(40, axis=1), 3, axis=2)
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
            frame.pts, frame.time_base = second, Fraction(1)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return target


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
def test_a_clip_of_slides_keeps_the_one_it_opens_with(tmp_path: Path, suffix: str) -> None:
    """Each look asked for the first frame after its time, so the slide on screen was passed by."""
    clip = _slides(tmp_path / f"talk{suffix}", 0, 20, 40)

    assert prepare_video_for_agent(clip).times == pytest.approx((0.0, 20.0, 40.0))


def test_the_frames_around_a_time_are_the_one_on_screen_and_the_next(tmp_path: Path) -> None:
    """The next one stands in where another look has the one on screen already."""
    clip = _slides(tmp_path / "talk.mp4", 0, 20)
    with open_video(clip) as reader:
        times = [
            [frame.time for frame in reader.frames_around(time, tile_side=80)]
            for time in (0.0, 5.0, 20.0)
        ]
    assert times == [[0.0, 20.0], [0.0, 20.0], [20.0]]


def test_a_frame_from_before_a_damaged_stretch_is_not_the_one_on_screen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reading gave up on its way to 1.8 s, and the last healthy frame stood in for it."""
    monkeypatch.setattr("photo_tagger.video.decode._MAX_REFUSED", 2)
    clip = _damaged(VIDEOS / "landscape.mp4", tmp_path / "glitch.mp4", start=0.4, end=0.6)
    with open_video(clip) as reader:
        assert list(reader.frames_around(1.8, tile_side=80)) == []
