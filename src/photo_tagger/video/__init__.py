"""
Video tagging: turn a video into one contact sheet of frames the model can describe.

Only this package imports PyAV (an import-linter contract), and it does so lazily: PyAV is the
optional ``video`` extra, and a photo run must start without it. The package itself imports
nothing heavy, so a pure submodule can be imported without pulling in a decoder.

* :mod:`~photo_tagger.video.support`: whether PyAV loads here, and what its FFmpeg can decode.
* :mod:`~photo_tagger.video.decode`: a video's header, and single frames decoded by time.
* :mod:`~photo_tagger.video.quality` and :mod:`~photo_tagger.video.sampling`: the frame scores and
  the pure policy that plans and chooses the frames.
* :mod:`~photo_tagger.video.sheet`: the grid, and the JPEG of it.
* :mod:`~photo_tagger.video.prepare`: :func:`prepare_video_for_agent`, all of the above in order.
* :mod:`~photo_tagger.video.fingerprint`: a cheap fingerprint of the file, so a rerun skips the
  decode.
"""

lazy from photo_tagger.video.decode import (
    DecodedFrame,
    VideoInfo,
    VideoReader,
    open_video,
    probe,
    ready_for_watch,
)
lazy from photo_tagger.video.fingerprint import video_fingerprint
lazy from photo_tagger.video.prepare import PreparedVideo, SheetSettings, prepare_video_for_agent
lazy from photo_tagger.video.support import (
    INSTALL_HINT,
    VideoSupport,
    install_hint,
    video_support,
    videos_available,
)


__all__ = [
    "INSTALL_HINT",
    "DecodedFrame",
    "PreparedVideo",
    "SheetSettings",
    "VideoInfo",
    "VideoReader",
    "VideoSupport",
    "install_hint",
    "open_video",
    "prepare_video_for_agent",
    "probe",
    "ready_for_watch",
    "video_fingerprint",
    "video_support",
    "videos_available",
]
