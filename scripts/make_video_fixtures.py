#!/usr/bin/env python3
"""
Make the small video clips the video tests run on, with the real ffmpeg and ExifTool.

Tests of video decoding need real containers: a mock of PyAV is shaped like what its author
expected, not like what a phone writes. Each clip here is a few kilobytes and stands for one edge
case (see tests/data/video/README.md). The clips are committed; run this script again only to add
or change one:

uv run poe make-video-fixtures

It needs ffmpeg (with libx264, libx265, and libsvtav1) and ExifTool on PATH. The output bytes
differ from run to run (encoder versions), so the tests check what a clip holds, never its hash.
"""

import shutil
import subprocess  # nosec B404  # runs only ffmpeg and ExifTool, found by absolute path
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


OUTPUT = Path(__file__).parent.parent / "tests" / "data" / "video"
SIZE = "160x90"
WIDTH, HEIGHT = 160, 90
RATE = 10
# The x264 settings every H.264 clip shares: small, and a keyframe each second unless a clip says
# otherwise.
H264 = ("-c:v", "libx264", "-preset", "veryslow", "-crf", "32", "-pix_fmt", "yuv420p")


def _program(name: str) -> str:
    """Find *name* on PATH, by absolute path, or stop with a message that names it."""
    found = shutil.which(name)
    if found is None:
        sys.exit(f"{name} is not on PATH; it is needed to make the video fixtures")
    return found


FFMPEG = _program("ffmpeg")
EXIFTOOL = _program("exiftool")


def _run(*args: str | Path, stdin: bytes | None = None) -> None:
    """Run a command quietly, and stop on failure with its error output."""
    done = subprocess.run(  # noqa: S603  # nosec B603  # fixed programs by absolute path
        [str(arg) for arg in args],
        input=stdin,
        capture_output=True,
        check=False,
    )
    if done.returncode:
        sys.exit(f"{args[0]} failed:\n{done.stderr.decode(errors='replace')}")


def _ffmpeg(*args: str | Path, stdin: bytes | None = None) -> None:
    """Run ffmpeg with no banner, no prompt, and no container metadata of its own."""
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args, stdin=stdin)


def _exiftool(path: Path, *assignments: str) -> None:
    """Write tags into *path* in place."""
    _run(EXIFTOOL, "-q", "-overwrite_original", *assignments, path)


def _pattern(path: Path, seconds: float, *extra: str) -> Path:
    """Encode a moving test pattern of *seconds* to *path* as H.264."""
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration={seconds}:size={SIZE}:rate={RATE}",
        *H264,
        "-g",
        str(RATE),
        "-map_metadata",
        "-1",
        *extra,
        path,
    )
    return path


def landscape(out: Path) -> None:
    """Make a plain 4 s landscape H.264 MP4 with a keyframe each second."""
    _pattern(out / "landscape.mp4", 4, "-movflags", "+faststart")


def av1(out: Path) -> None:
    """Make a 4 s AV1 clip: its decoder skips packets of zeros, where H.264's refuses them."""
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration=4:size={SIZE}:rate=5",
        "-c:v",
        "libsvtav1",
        "-crf",
        "50",
        "-g",
        "5",
        "-pix_fmt",
        "yuv420p",
        "-map_metadata",
        "-1",
        out / "av1.mp4",
    )


def portrait(out: Path, work: Path) -> None:
    """Make a 160x90 clip with a 90 degree display matrix, shown as 90x160 like a phone clip."""
    plain = _pattern(work / "portrait_plain.mp4", 2)
    _ffmpeg("-display_rotation", "90", "-i", plain, "-c", "copy", out / "portrait.mov")


def upside_down(out: Path, work: Path) -> None:
    """Make a clip with a 180 degree display matrix, as a camera held upside down records."""
    plain = _pattern(work / "upside_down_plain.mp4", 1)
    _ffmpeg("-display_rotation", "180", "-i", plain, "-c", "copy", out / "upside_down.mp4")


def start_offset(out: Path) -> None:
    """Make an MPEG-TS clip whose timestamps start at 600 s, as AVCHD cameras write them."""
    _pattern(out / "start_offset.mts", 4, "-output_ts_offset", "600")


def anamorphic(out: Path) -> None:
    """Make 120x90 pixels with a 4:3 pixel shape, shown as 160x90, as old HD camcorders store it."""
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration=1:size=120x90:rate={RATE}",
        *H264,
        "-vf",
        "setsar=4/3",
        "-map_metadata",
        "-1",
        out / "anamorphic.mp4",
    )


def remuxed_aspect(out: Path, work: Path) -> None:
    """Make 120x90 square pixels that the MP4 box alone says to show as 160x90, as a remux does."""
    plain = work / "remux_plain.mp4"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration=1:size=120x90:rate={RATE}",
        *H264,
        "-map_metadata",
        "-1",
        plain,
    )
    _ffmpeg("-i", plain, "-c", "copy", "-aspect", "16:9", out / "remuxed_aspect.mp4")


def cover_art(out: Path, work: Path) -> None:
    """Make an MKV whose first video stream is a cover image, before the movie itself."""
    plain = _pattern(work / "cover_plain.mp4", 2)
    cover = work / "cover.png"
    Image.new("RGB", (64, 64), (200, 30, 30)).save(cover)
    _ffmpeg(
        "-i",
        plain,
        "-i",
        cover,
        "-map",
        "1",
        "-map",
        "0",
        "-c",
        "copy",
        "-disposition:v:0",
        "attached_pic",
        out / "cover_art.mkv",
    )


def short(out: Path) -> None:
    """Make a clip shorter than one second: five frames."""
    _pattern(out / "short.mp4", 0.5, "-movflags", "+faststart")


def one_keyframe(out: Path) -> None:
    """Make a 6 s clip whose only keyframe is the first frame, as a screen recording can be."""
    _pattern(
        out / "one_keyframe.mp4",
        6,
        "-g",
        "1000",
        "-keyint_min",
        "1000",
        "-x264-params",
        "scenecut=0",
        "-movflags",
        "+faststart",
    )


def live_photo(out: Path) -> None:
    """Make an iPhone Live Photo: a JPEG and a MOV of one stem, linked by ContentIdentifier."""
    folder = out / "live_photo"
    folder.mkdir(exist_ok=True)
    clip = _pattern(folder / "IMG_0001.MOV", 1.5)
    _exiftool(clip, "-Keys:ContentIdentifier=8A3C2F1E-1111-4C2B-9D8E-000000000001")
    Image.new("RGB", (160, 120), (90, 140, 200)).save(folder / "IMG_0001.JPG", quality=80)


def truncated(out: Path, work: Path) -> None:
    """Make an MP4 cut short, as a copy in progress leaves it: no moov atom at the end."""
    whole = _pattern(work / "whole.mp4", 2)
    data = whole.read_bytes()
    (out / "truncated.mp4").write_bytes(data[: len(data) * 6 // 10])


def embedded_xmp(out: Path) -> None:
    """Make an MP4 with an XMP packet of its own, as Lightroom writes into video files."""
    clip = _pattern(out / "embedded_xmp.mp4", 1, "-movflags", "+faststart")
    _exiftool(
        clip,
        "-XMP-dc:Title=Embedded title",
        "-XMP-dc:Subject=Embedded keyword",
        "-XMP-xmp:Rating=3",
    )


def context(out: Path) -> None:
    """Make an MP4 with a phone's camera, capture time with its offset, GPS, and keywords."""
    clip = _pattern(out / "context.mp4", 1, "-movflags", "+faststart")
    _exiftool(
        clip,
        "-Keys:Make=Apple",
        "-Keys:Model=iPhone 15 Pro",
        "-Keys:CreationDate=2026:05:01 10:30:00+02:00",
        "-Keys:GPSCoordinates=52.52, 13.405, 34",
        "-Keys:Keywords=harbor",
        "-QuickTime:CreateDate=2026:05:01 08:30:00",
    )


def _scene() -> np.ndarray:
    """Return one second of frames in linear light, BT.709 primaries, 0.0 to 1.0."""
    x = np.linspace(0.0, 1.0, WIDTH, dtype=np.float64)
    frames = []
    for index in range(RATE):
        frame = np.empty((HEIGHT, WIDTH, 3))
        frame[..., 0] = x  # a red ramp
        frame[..., 1] = 0.5 * x[::-1]  # a green ramp the other way
        frame[..., 2] = 0.25
        left = 20 + index * 8
        frame[30:60, left : left + 30] = (0.9, 0.6, 0.1)  # a moving orange square
        frames.append(frame)
    return np.stack(frames)


# BT.709 to BT.2020 primaries, in linear light (ITU-R BT.2087).
_TO_BT2020 = np.array(
    [
        [0.6274, 0.3293, 0.0433],
        [0.0691, 0.9195, 0.0114],
        [0.0164, 0.0880, 0.8956],
    ],
)


# Scene light of HDR reference white (ITU-R BT.2408): 75% of the HLG signal, 203 cd/m2 in PQ. A
# camera puts diffuse white there, and so do these clips: the scene's 1.0 is SDR white.
_HLG_REFERENCE_WHITE = 0.26497
_PQ_REFERENCE_WHITE = 203.0


def _pq(nits: np.ndarray) -> np.ndarray:
    """Apply the PQ transfer function (SMPTE ST 2084) to light in cd/m2."""
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    power = np.power(np.clip(nits / 10000.0, 0.0, 1.0), m1)
    return np.power((c1 + c2 * power) / (1.0 + c3 * power), m2)


def _hlg(linear: np.ndarray) -> np.ndarray:
    """Apply the HLG transfer function (ITU-R BT.2100) to scene light in 0.0 to 1.0."""
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    low = np.sqrt(3.0 * linear)
    high = a * np.log(np.maximum(12.0 * linear - b, 1e-9)) + c
    return np.where(linear <= 1.0 / 12.0, low, high)


# Below this scene light, BT.709 is a straight line; above it, a power curve.
_BT709_KNEE = 0.018


def _bt709(linear: np.ndarray) -> np.ndarray:
    """Apply the BT.709 transfer function to scene light in 0.0 to 1.0."""
    curve = 1.099 * np.power(linear, 0.45) - 0.099
    return np.where(linear < _BT709_KNEE, 4.5 * linear, curve)


def _encode_rgb48(frames: np.ndarray, out_path: Path, *codec: str) -> None:
    """Feed 16-bit RGB frames (0.0 to 1.0) to ffmpeg on stdin."""
    raw = (np.clip(frames, 0.0, 1.0) * 65535.0).round().astype("<u2").tobytes()
    _ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        SIZE,
        "-r",
        str(RATE),
        "-i",
        "-",
        *codec,
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        out_path,
        stdin=raw,
    )


def _encode_hevc_hdr(frames: np.ndarray, out_path: Path, transfer: str) -> None:
    """Encode 16-bit BT.2020 frames, already under *transfer*, as 10-bit HEVC tagged with it."""
    _encode_rgb48(
        frames,
        out_path,
        "-vf",
        # setparams tags the frames: the encoder takes the color values from them, not from
        # the -color_* options alone.
        "scale=out_color_matrix=bt2020:out_range=tv,format=yuv420p10le,"
        f"setparams=color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc",
        "-c:v",
        "libx265",
        "-x265-params",
        "log-level=error",
        "-crf",
        "30",
        "-tag:v",
        "hvc1",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        transfer,
        "-colorspace",
        "bt2020nc",
    )


def hdr(out: Path) -> None:
    """
    Make 10-bit HEVC clips in HLG and PQ and an 8-bit SDR encode of one scene, for tone mapping.

    All start from the same linear-light frames, with SDR white at the HDR reference white; only the
    transfer, the primaries, and the bit depth differ, so a tone-mapped sheet can be compared with
    the SDR one.
    """
    scene = _scene()
    wide = np.clip(scene @ _TO_BT2020.T, 0.0, 1.0)
    _encode_hevc_hdr(_hlg(wide * _HLG_REFERENCE_WHITE), out / "hdr_hlg.mp4", "arib-std-b67")
    _encode_hevc_hdr(_pq(wide * _PQ_REFERENCE_WHITE), out / "hdr_pq.mp4", "smpte2084")
    _encode_rgb48(
        _bt709(scene),
        out / "hdr_sdr.mp4",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        *H264[:6],
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
    )


def not_a_video(out: Path) -> None:
    """Make a file with a video extension that holds no video."""
    (out / "not_a_video.mp4").write_text("This file holds no video.\n", encoding="utf-8")


def main() -> None:
    """Make every clip into tests/data/video/."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        landscape(OUTPUT)
        av1(OUTPUT)
        portrait(OUTPUT, work)
        upside_down(OUTPUT, work)
        start_offset(OUTPUT)
        anamorphic(OUTPUT)
        remuxed_aspect(OUTPUT, work)
        cover_art(OUTPUT, work)
        short(OUTPUT)
        one_keyframe(OUTPUT)
        live_photo(OUTPUT)
        truncated(OUTPUT, work)
        embedded_xmp(OUTPUT)
        context(OUTPUT)
        hdr(OUTPUT)
        not_a_video(OUTPUT)
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.suffix != ".md":
            sys.stdout.write(f"{path.relative_to(OUTPUT)}: {path.stat().st_size // 1024} KB\n")


if __name__ == "__main__":
    main()
