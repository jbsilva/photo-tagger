"""Tests for the video extra's availability check and its doctor line."""

import importlib.util
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest

from photo_tagger import diagnostics
from photo_tagger.errors import VideoSupportError
from photo_tagger.video import (
    INSTALL_HINT,
    VideoSupport,
    install_hint,
    video_support,
)
from photo_tagger.video.support import FROZEN_HINT, videos_available


def _without_pyav(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import av`` fail, as on an install without the video extra."""
    monkeypatch.setitem(sys.modules, "av", None)


def test_video_support_names_the_versions_and_finds_the_usual_decoders() -> None:
    """The PyPI wheel bundles an FFmpeg that reads every codec phones and cameras write."""
    av = pytest.importorskip("av")

    support = video_support()

    assert support.av_version == av.__version__
    assert support.ffmpeg_version == str(av.ffmpeg_version_info)
    assert support.missing_decoders == ()


def test_video_support_without_pyav_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The error is the install hint itself, so the CLI can print it as it is."""
    _without_pyav(monkeypatch)

    with pytest.raises(VideoSupportError) as raised:
        video_support()

    assert str(raised.value) == INSTALL_HINT
    assert "photo-tagger[video]" in INSTALL_HINT


def test_video_support_lists_the_decoders_its_ffmpeg_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A trimmed FFmpeg build still loads, but cannot read some clips: those codecs are named."""
    av = pytest.importorskip("av")
    from av.codec.codec import UnknownCodecError  # noqa: PLC0415 - only with the extra.

    real_codec = av.Codec

    def codec(name: str, mode: str = "r") -> object:
        if name in {"hevc", "prores"}:
            raise UnknownCodecError(name)
        return real_codec(name, mode)

    monkeypatch.setattr(av, "Codec", codec)

    assert video_support().missing_decoders == ("hevc", "prores")


def test_doctor_names_pyav_and_ffmpeg_when_the_extra_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full install is a plain pass."""
    monkeypatch.setattr(
        "photo_tagger.video.video_support",
        lambda: VideoSupport(av_version="19.1.0", ffmpeg_version="9.1"),
    )

    result = diagnostics.check_video()

    assert (result.ok, result.note) == (True, False)
    assert result.detail == "PyAV 19.1.0, FFmpeg 9.1"


def test_doctor_notes_the_decoders_ffmpeg_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run goes ahead, but some clips will fail: a note, not a failure."""
    monkeypatch.setattr(
        "photo_tagger.video.video_support",
        lambda: VideoSupport("19.1.0", "9.1", missing_decoders=("hevc",)),
    )

    result = diagnostics.check_video()

    assert (result.ok, result.note) == (True, True)
    assert result.detail.endswith("cannot decode hevc")


def test_doctor_passes_without_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Video tagging is optional, and doctor exits 1 on a failed check: a missing extra passes."""
    _without_pyav(monkeypatch)

    result = diagnostics.check_video()

    assert (result.ok, result.note, result.problem) == (True, False, "")
    assert "not installed" in result.detail


def test_doctor_notes_a_pyav_whose_ffmpeg_will_not_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken install is not a missing one: the linker's words reach the user."""
    real_import = __import__

    def refuse_av(name: str, *args: Any, **kwargs: Any) -> ModuleType:  # noqa: ANN401 - as __import__.
        if name == "av":
            msg = "libavformat.so.61: cannot open shared object file"
            raise OSError(msg)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", refuse_av)

    result = diagnostics.check_video()

    assert (result.ok, result.note) == (True, True)
    assert "libavformat.so.61" in result.detail
    assert "not installed" not in result.detail


def test_importing_the_package_does_not_load_pyav() -> None:
    """A photo-only install has no PyAV: only a call that needs it may import it."""
    code = (
        "import sys, photo_tagger, photo_tagger.video, photo_tagger.diagnostics, "
        "photo_tagger.cli.app; assert 'av' not in sys.modules, 'av was imported'"
    )
    # A fresh interpreter: this one has imported av already, in the tests above.
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603 - our own interpreter.


def test_the_video_package_has_no_other_names() -> None:
    """The lazy exports end in a plain AttributeError, as a module's would."""
    from photo_tagger import video  # noqa: PLC0415 - the module object itself.

    with pytest.raises(AttributeError, match="no_such_name"):
        _ = video.no_such_name  # type: ignore[attr-defined]


def test_the_app_says_it_has_no_video_support(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frozen app cannot take the extra: its hint points to the installed package instead."""
    _without_pyav(monkeypatch)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    with pytest.raises(VideoSupportError, match="does not tag videos"):
        video_support()
    assert install_hint() == FROZEN_HINT


def test_a_normal_install_says_how_to_add_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside the app, the hint names pip, uv, and conda."""
    monkeypatch.delattr(sys, "frozen", raising=False)

    assert install_hint() == INSTALL_HINT


@pytest.mark.parametrize(("spec", "expected"), [(object(), True), (None, False)])
def test_videos_available_asks_for_pyav_without_importing_it(
    monkeypatch: pytest.MonkeyPatch,
    spec: object,
    expected: bool,  # noqa: FBT001 - a parametrized expectation.
) -> None:
    """The window asks at start; a find_spec costs nothing next to the import."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: spec)

    assert videos_available() is expected
