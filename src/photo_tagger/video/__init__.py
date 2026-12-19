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

import importlib
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from photo_tagger.video.decode import (
        DecodedFrame,
        VideoInfo,
        VideoReader,
        open_video,
        probe,
        ready_for_watch,
    )
    from photo_tagger.video.fingerprint import video_fingerprint
    from photo_tagger.video.prepare import PreparedVideo, SheetSettings, prepare_video_for_agent
    from photo_tagger.video.support import (
        INSTALL_HINT,
        VideoSupport,
        install_hint,
        video_support,
        videos_available,
    )


_LAZY_EXPORTS: dict[str, str] = {
    "DecodedFrame": "photo_tagger.video.decode",
    "VideoInfo": "photo_tagger.video.decode",
    "VideoReader": "photo_tagger.video.decode",
    "open_video": "photo_tagger.video.decode",
    "PreparedVideo": "photo_tagger.video.prepare",
    "SheetSettings": "photo_tagger.video.prepare",
    "prepare_video_for_agent": "photo_tagger.video.prepare",
    "probe": "photo_tagger.video.decode",
    "ready_for_watch": "photo_tagger.video.decode",
    "INSTALL_HINT": "photo_tagger.video.support",
    "VideoSupport": "photo_tagger.video.support",
    "video_support": "photo_tagger.video.support",
    "install_hint": "photo_tagger.video.support",
    "videos_available": "photo_tagger.video.support",
    "video_fingerprint": "photo_tagger.video.fingerprint",
}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 lazy re-export returns any symbol.
    if module_name := _LAZY_EXPORTS.get(name):
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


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
