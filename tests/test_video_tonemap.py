"""Tests for tone-mapping HDR video frames (HLG and PQ) to SDR before the sheet."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photo_tagger.video.tonemap import Gamut, hdr_matrix, hdr_transfer, luma, source_gamut, tone_map


VIDEOS = Path(__file__).parent / "data" / "video"
# How far a tone-mapped sheet's mean saturation and contrast may be from the SDR encode's. A plain
# conversion of the HLG clip missed the saturation by 0.3.
_SATURATION_SLACK = 0.05
_CONTRAST_SLACK = 0.02
# 75% of the HLG signal and 203 cd/m2 in PQ: the HDR reference white, which must come out white.
_HLG_WHITE = 0.75
_PQ_WHITE = 0.5807
# The roll-off starts under white, so reference white comes out a little under 255.
_NEAR_WHITE = 235
_BRIGHTEST = 250
# FFmpeg's AVCOL_SPC_UNSPECIFIED.
_UNSPECIFIED_MATRIX = 2


def _sheet_stats(name: str) -> tuple[float, float]:
    """Return the mean saturation and the luminance contrast of the clip's sheet."""
    prepare = pytest.importorskip("photo_tagger.video.prepare")
    pytest.importorskip("av")
    prepared = prepare.prepare_video_for_agent(VIDEOS / name)
    rgb = np.asarray(Image.open(io.BytesIO(prepared.content.data)).convert("RGB")) / 255.0
    brightest, darkest = rgb.max(axis=2), rgb.min(axis=2)
    saturation = np.where(brightest > 0, (brightest - darkest) / np.maximum(brightest, 1e-6), 0)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    return float(saturation.mean()), float(lum.std())


@pytest.mark.parametrize("name", ["hdr_hlg.mp4", "hdr_pq.mp4"])
def test_an_hdr_sheet_looks_like_its_sdr_encode(name: str) -> None:
    """The same scene in HDR and SDR gives sheets of about the same saturation and contrast."""
    saturation, contrast = _sheet_stats(name)
    sdr_saturation, sdr_contrast = _sheet_stats("hdr_sdr.mp4")

    assert abs(saturation - sdr_saturation) < _SATURATION_SLACK
    assert abs(contrast - sdr_contrast) < _CONTRAST_SLACK


@pytest.mark.parametrize(
    ("color_trc", "expected"),
    [(16, "pq"), (18, "hlg"), (1, None), (None, None)],
)
def test_only_hlg_and_pq_are_tone_mapped(color_trc: int | None, expected: str | None) -> None:
    """BT.709 and an untagged stream go the plain way."""
    assert hdr_transfer(color_trc) == expected


@pytest.mark.parametrize(("transfer", "white"), [("hlg", _HLG_WHITE), ("pq", _PQ_WHITE)])
def test_reference_white_is_white_and_black_is_black(transfer: str, white: float) -> None:
    """The HDR reference white lands near SDR white, and no signal stays black."""
    frame = np.array([[[0, 0, 0], [round(white * 65535)] * 3]], dtype=np.uint16)

    out = tone_map(frame, transfer)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[0, 1].min() >= _NEAR_WHITE


@pytest.mark.parametrize("transfer", ["hlg", "pq"])
def test_highlights_roll_off_in_order_and_keep_their_hue(transfer: str) -> None:
    """Brighter in, brighter or equal out, up to white; a bright red stays red."""
    ramp = np.linspace(0, 65535, 64).astype(np.uint16)
    gray = tone_map(np.stack([ramp] * 3, axis=-1)[None], transfer)[0, :, 0]  # type: ignore[arg-type, ty:invalid-argument-type]
    red = tone_map(np.array([[[65535, 20000, 20000]]], dtype=np.uint16), transfer)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert np.all(np.diff(gray.astype(int)) >= 0)
    assert gray[-1] >= _BRIGHTEST
    assert red[0, 0, 0] > red[0, 0, 1]


def test_luma_weighs_green_most() -> None:
    """The gray copy that scores a frame follows BT.709's weights."""
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)

    assert luma(rgb).tolist() == [[54, 182, 18]]


@pytest.mark.parametrize(
    ("frame_trc", "stream_trc", "expected"),
    [(2, 18, "hlg"), (None, 16, "pq"), (1, 18, None), (2, 2, None), (18, 1, "hlg")],
)
def test_a_frame_that_does_not_say_takes_the_streams_transfer(
    frame_trc: int | None,
    stream_trc: int,
    expected: str | None,
) -> None:
    """HLG tagged only in the MP4 colr atom still gets the tone map; a frame that says wins."""
    assert hdr_transfer(frame_trc, stream_trc) == expected


@pytest.mark.parametrize(
    ("frame", "stream", "expected"),
    [
        (9, None, "bt2020"),
        (1, 9, "bt709"),
        (12, None, "p3"),
        (2, 1, "bt709"),
        (None, None, "bt2020"),
    ],
)
def test_the_gamut_follows_the_primaries(
    frame: int | None,
    stream: int | None,
    expected: str,
) -> None:
    """BT.2020 unless the frame or, failing that, the stream names another."""
    assert source_gamut(frame, stream) == expected


def test_bt709_primaries_skip_the_gamut_matrix() -> None:
    """Gray stays gray in every gamut, and a BT.709 red is not pushed past the BT.2020 one."""
    gray = np.full((1, 1, 3), round(0.6 * 65535), dtype=np.uint16)
    red = np.array([[[50000, 20000, 20000]]], dtype=np.uint16)

    gamuts: tuple[Gamut, ...] = ("bt709", "bt2020", "p3")
    grays = {gamut: tone_map(gray, "hlg", gamut)[0, 0].tolist() for gamut in gamuts}
    narrow = tone_map(red, "hlg", "bt709")[0, 0]
    wide = tone_map(red, "hlg", "bt2020")[0, 0]

    assert all(len(set(value)) == 1 for value in grays.values())
    assert int(narrow[0]) - int(narrow[1]) < int(wide[0]) - int(wide[1])


@pytest.mark.parametrize(
    ("frame", "stream", "expected"),
    [(9, None, None), (1, 9, None), (2, 1, 1), (None, 6, 5), (2, 10, 9), (2, None, 9), (2, 2, 9)],
)
def test_a_frame_that_names_no_matrix_takes_the_streams_or_bt2020(
    frame: int | None,
    stream: int | None,
    expected: int | None,
) -> None:
    """Swscale would decode an unnamed matrix as BT.601, which tints an HDR clip."""
    assert hdr_matrix(frame, stream) == expected


def test_an_hdr_frame_with_no_matrix_decodes_by_the_streams_matrix() -> None:
    """A clip tagged only in its header must look as it does when each frame says it too."""
    pytest.importorskip("av")
    decode = pytest.importorskip("photo_tagger.video.decode")
    with decode.open_video(VIDEOS / "hdr_hlg.mp4") as reader:
        frame = next(reader._container.decode(reader._stream))  # noqa: SLF001 - one raw frame.
        tagged = reader._arrays(frame, 64)  # noqa: SLF001
        frame.colorspace = _UNSPECIFIED_MATRIX
        assert frame.colorspace == _UNSPECIFIED_MATRIX
        untagged = reader._arrays(frame, 64)  # noqa: SLF001

    assert np.array_equal(tagged.rgb, untagged.rgb)
