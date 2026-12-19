"""
Video tagging: turn a video into one contact sheet of frames the model can describe.

Only this package imports PyAV (an import-linter contract), and it does so lazily: PyAV is the
optional ``video`` extra, and a photo run must start without it. The package itself imports
nothing heavy, so a pure submodule can be imported without pulling in a decoder.

* :mod:`~photo_tagger.video.support`: whether PyAV loads here, and what its FFmpeg can decode.
* :mod:`~photo_tagger.video.decode`: a video's header, and single frames decoded by time.
"""

import importlib
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from photo_tagger.video.decode import DecodedFrame, VideoInfo, VideoReader, open_video, probe
    from photo_tagger.video.support import INSTALL_HINT, VideoSupport, video_support


_LAZY_EXPORTS: dict[str, str] = {
    "DecodedFrame": "photo_tagger.video.decode",
    "VideoInfo": "photo_tagger.video.decode",
    "VideoReader": "photo_tagger.video.decode",
    "open_video": "photo_tagger.video.decode",
    "probe": "photo_tagger.video.decode",
    "INSTALL_HINT": "photo_tagger.video.support",
    "VideoSupport": "photo_tagger.video.support",
    "video_support": "photo_tagger.video.support",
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
    "VideoInfo",
    "VideoReader",
    "VideoSupport",
    "open_video",
    "probe",
    "video_support",
]
