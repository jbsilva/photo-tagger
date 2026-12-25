"""
Map the frames of an HDR video (HLG or PQ) to the SDR colors the model expects.

A 10-bit HDR frame converted straight to 8-bit RGB looks flat and pale: its values mean light levels
in a wider gamut, under a different curve. This module undoes that curve, puts the HDR reference
white where SDR white is (ITU-R BT.2408), rolls off the brighter highlights, converts the BT.2020
primaries to BT.709, and applies the BT.709 curve. It is plain numpy on tile-sized arrays, so it
needs no FFmpeg filter (zscale) that a PyAV wheel may lack. The image loader maps HDR HEIF stills
with it too: they name their curve and primaries by the same numbers.
"""

from typing import Literal

import numpy as np


type Transfer = Literal["hlg", "pq"]

type Gamut = Literal["bt2020", "bt709", "p3"]

# FFmpeg's AVColorTransferCharacteristic values, as PyAV's frame.color_trc gives them.
_TRANSFERS: frozendict[int, Transfer] = frozendict({16: "pq", 18: "hlg"})
# FFmpeg's AVColorPrimaries values. HDR is BT.2020 nearly always; a few cameras pair HLG with
# BT.709 primaries, and some phones with Display P3 (12, SMPTE EG 432).
_GAMUTS: frozendict[int, Gamut] = frozendict({1: "bt709", 9: "bt2020", 12: "p3"})
# FFmpeg's "unspecified": the frame does not say, so the stream's header decides.
_UNSPECIFIED = 2

# Scene light of HLG reference white: 75% of the signal (ITU-R BT.2408).
_HLG_REFERENCE_WHITE = 0.26497
_HLG_A, _HLG_B, _HLG_C = 0.17883277, 0.28466892, 0.55991073
# Below this signal, the HLG curve is a square root; above it, a logarithm.
_HLG_SPLIT = 0.5
# PQ reference white, in cd/m2, of a PQ peak of 10000 (ITU-R BT.2408).
_PQ_REFERENCE_WHITE = 203.0
_PQ_PEAK = 10000.0
_PQ_M1, _PQ_M2 = 2610 / 16384, 2523 / 4096 * 128
_PQ_C1, _PQ_C2, _PQ_C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32

# Below this level, relative to SDR white, light passes unchanged; above it, the highlights roll
# off toward white instead of clipping.
_KNEE = 0.8

# Each gamut to BT.709 primaries, in linear light. BT.2020's is the inverse of ITU-R BT.2087's
# matrix; Display P3's (D65) is the usual one. BT.709 needs none.
_TO_BT709: frozendict[Gamut, np.ndarray | None] = frozendict(
    {
        "bt2020": np.array(
            [
                [1.6605, -0.5876, -0.0728],
                [-0.1246, 1.1329, -0.0083],
                [-0.0182, -0.1006, 1.1187],
            ],
        ),
        "p3": np.array(
            [
                [1.2249, -0.2247, 0.0],
                [-0.0420, 1.0419, 0.0],
                [-0.0197, -0.0786, 1.0979],
            ],
        ),
        "bt709": None,
    },
)
_BT709_KNEE = 0.018
_LUMA = np.array([0.2126, 0.7152, 0.0722])


# FFmpeg's AVColorSpace values to the ones swscale takes (PyAV's Colorspace): 709, FCC, 601 (BT.470
# BG and SMPTE 170M alike), 240M, and BT.2020 (constant luminance too, which swscale lacks).
_MATRICES: frozendict[int, int] = frozendict({1: 1, 4: 4, 5: 5, 6: 5, 7: 7, 9: 9, 10: 9})
_BT2020_MATRIX = 9


def _said(frame_value: int | None, stream_value: int | None) -> int | None:
    """Return the frame's color value, or the stream's when the frame leaves it unspecified."""
    return stream_value if frame_value in {None, _UNSPECIFIED} else frame_value


def hdr_transfer(frame_trc: int | None, stream_trc: int | None = None) -> Transfer | None:
    """
    Return the HDR transfer a frame's *frame_trc* names, or None for SDR.

    Some files tag HLG or PQ only in the container (the MP4 colr atom), and their frames say
    "unspecified": the stream's *stream_trc* decides then.
    """
    trc = _said(frame_trc, stream_trc)
    return _TRANSFERS.get(trc) if trc is not None else None


def hdr_matrix(frame_space: int | None, stream_space: int | None = None) -> int | None:
    """
    Return the YUV matrix to decode an HDR frame with, or None to keep the frame's own.

    A frame that names no matrix is decoded with BT.601 by swscale, which tints an HDR clip. The
    stream's header may name one; failing that, HDR is BT.2020 nearly always, as for the gamut.
    """
    if frame_space not in {None, _UNSPECIFIED}:
        return None
    return (
        _MATRICES.get(stream_space, _BT2020_MATRIX) if stream_space is not None else _BT2020_MATRIX
    )


def source_gamut(frame_primaries: int | None, stream_primaries: int | None = None) -> Gamut:
    """Return the primaries of an HDR frame; BT.2020 when neither the frame nor the stream says."""
    primaries = _said(frame_primaries, stream_primaries)
    return _GAMUTS.get(primaries, "bt2020") if primaries is not None else "bt2020"


def _hlg_to_relative(signal: np.ndarray) -> np.ndarray:
    """Undo the HLG curve: return light where 1.0 is reference white."""
    low = signal * signal / 3.0
    high = (np.exp((np.maximum(signal, _HLG_SPLIT) - _HLG_C) / _HLG_A) + _HLG_B) / 12.0
    return np.where(signal <= _HLG_SPLIT, low, high) / _HLG_REFERENCE_WHITE


def _pq_to_relative(signal: np.ndarray) -> np.ndarray:
    """Undo the PQ curve: return light where 1.0 is reference white."""
    power = np.power(signal, 1.0 / _PQ_M2)
    nits = np.power(np.maximum(power - _PQ_C1, 0.0) / (_PQ_C2 - _PQ_C3 * power), 1.0 / _PQ_M1)
    return nits * (_PQ_PEAK / _PQ_REFERENCE_WHITE)


def _roll_off(light: np.ndarray) -> np.ndarray:
    """
    Pull the highlights above the knee under 1.0, on the brightest channel to keep the hue.

    The curve meets the straight line at the knee with the same slope, so no band shows there.
    """
    brightest = light.max(axis=-1, keepdims=True)
    over = np.maximum(brightest - _KNEE, 0.0)
    rolled = _KNEE + (1.0 - _KNEE) * over / (over + (1.0 - _KNEE))
    scale = np.where(brightest > _KNEE, rolled / np.maximum(brightest, 1e-9), 1.0)
    return np.multiply(light, scale)


def _bt709(linear: np.ndarray) -> np.ndarray:
    """Apply the BT.709 curve to light in 0.0 to 1.0."""
    curve = 1.099 * np.power(linear, 0.45) - 0.099
    return np.where(linear < _BT709_KNEE, 4.5 * linear, curve)


def tone_map(rgb48: np.ndarray, transfer: Transfer, gamut: Gamut = "bt2020") -> np.ndarray:
    """Turn a 16-bit RGB frame in *gamut* under *transfer* into 8-bit BT.709 RGB."""
    signal = rgb48.astype(np.float64) / 65535.0
    light = _hlg_to_relative(signal) if transfer == "hlg" else _pq_to_relative(signal)
    light = _roll_off(light)
    if (matrix := _TO_BT709[gamut]) is not None:
        light = light @ matrix.T
    light = np.clip(light, 0.0, 1.0)
    return np.round(_bt709(light) * 255.0).astype(np.uint8)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Return the 8-bit luma of an 8-bit RGB frame: the gray copy a frame is scored on."""
    weighted: np.ndarray = np.matmul(rgb.astype(np.float64), _LUMA)
    return np.round(weighted).astype(np.uint8)
