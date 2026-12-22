"""Tests for the video header probe and single-frame decoding, on the fixture clips."""

import gc
import shutil
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
lazy from collections.abc import Iterator

import numpy as np
import pytest
lazy from av.container import InputContainer
lazy from av.stream import Disposition
lazy from av.video.frame import VideoFrame
lazy from av.video.stream import VideoStream

from photo_tagger.errors import VideoDecodeError
from photo_tagger.failures import classify_failure, is_permanent_failure


pytest.importorskip("av")

from photo_tagger.video.decode import SCORE_SIDE, _movie_stream, frame_time, open_video, probe


VIDEOS = Path(__file__).parent / "data" / "video"
# The display rotation make_video_fixtures.py gives portrait.mov, in counterclockwise degrees.
_QUARTER_TURN = 90
_HALF_TURN = 180
# The exact seeks of test_a_frame_time_seeks_back_to_the_same_frame.
_SEEKS = 3


def test_probe_reads_the_size_codec_and_duration_of_a_clip() -> None:
    """The 4 s landscape fixture is 160x90 H.264 at 10 frames a second."""
    info = probe(VIDEOS / "landscape.mp4")

    assert (info.width, info.height, info.codec, info.rotation) == (160, 90, "h264", 0)
    assert info.duration == pytest.approx(4.0, abs=0.05)
    assert info.frame_rate == pytest.approx(10.0)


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


def test_a_header_read_decodes_no_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache fingerprint and the watcher rely on probe reading the header alone."""
    av = pytest.importorskip("av")
    decodes: list[object] = []
    real_open = av.open

    class Counting:
        def __init__(self, container: InputContainer) -> None:
            self._container = container

        def __getattr__(self, name: str) -> object:
            return getattr(self._container, name)

        def decode(self, stream: VideoStream) -> Iterator[VideoFrame]:
            decodes.append(stream)
            return self._container.decode(stream)

    monkeypatch.setattr(av, "open", lambda *a, **k: Counting(real_open(*a, **k)))

    info = probe(VIDEOS / "portrait.mov")

    assert info.rotation == _QUARTER_TURN
    assert decodes == []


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
