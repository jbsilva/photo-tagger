"""Say whether video tagging can run here: PyAV, and the decoders of the FFmpeg it bundles."""

from dataclasses import dataclass

from photo_tagger.errors import VideoSupportError


INSTALL_HINT = (
    "Video tagging needs the video extra. Install it with "
    "`pip install 'photo-tagger[video]'`, `uv tool install 'photo-tagger[video]'`, "
    "or `conda install photo-tagger av`"
)

# The codecs phones, action cameras, and editors write. A build without one of them still runs,
# but cannot read those clips, so doctor names the ones it lacks.
DECODERS = ("h264", "hevc", "av1", "prores", "vp9")


@dataclass(frozen=True, slots=True)
class VideoSupport:
    """What the installed PyAV can do."""

    av_version: str
    ffmpeg_version: str
    # The names in DECODERS this FFmpeg lacks, in that order.
    missing_decoders: tuple[str, ...] = ()


def video_support() -> VideoSupport:
    """
    Load PyAV and report its version, its FFmpeg's, and the decoders it lacks.

    Raises :class:`~photo_tagger.errors.VideoSupportError` when PyAV is not installed (its message
    says how to install the extra) or its native libraries will not load (its message says why).
    """
    try:
        import av  # noqa: PLC0415 - the optional video extra, loaded only when asked for.
        from av.codec.codec import UnknownCodecError  # noqa: PLC0415 - as above.
    except ImportError as exc:
        raise VideoSupportError(INSTALL_HINT) from exc
    except OSError as exc:
        # PyAV is there, but the dynamic linker refused its FFmpeg: a reinstall of the extra may
        # not help, so the linker's own words go along.
        msg = f"PyAV is installed, but its FFmpeg libraries would not load: {exc}"
        raise VideoSupportError(msg) from exc

    missing: list[str] = []
    for name in DECODERS:
        try:
            av.Codec(name, "r")
        except UnknownCodecError:
            missing.append(name)
    return VideoSupport(
        av_version=av.__version__,
        ffmpeg_version=str(av.ffmpeg_version_info),
        missing_decoders=tuple(missing),
    )
