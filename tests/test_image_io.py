"""Tests for image preparation helpers using synthetic in-memory images."""

import struct
import sys
import warnings
import zlib
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
lazy from pathlib import Path

import numpy as np
import pillow_heif
import pytest
from PIL import ExifTags, Image, UnidentifiedImageError
from pydantic_ai import BinaryContent

from photo_tagger.errors import ImageDecodeError
from photo_tagger.image_io import (
    _open_image,
    _shrink_then_convert,
    _to_rgb,
    decodes,
    prepare_image_for_agent,
)


_RESIZE_TARGET = 16


def _save_png(path: Path, *, mode: str = "RGB", size: tuple[int, int] = (16, 16)) -> Path:
    img = Image.new(mode, size, color="red" if "RGB" in mode else 255)
    img.save(path, format="PNG")
    return path


def test_to_rgb_returns_rgb_for_opaque_image() -> None:
    """An RGB image is converted (a no-op) but never grows an alpha channel."""
    img = Image.new("RGB", (4, 4), color="blue")
    flat = _to_rgb(img)
    assert flat.mode == "RGB"


def test_to_rgb_composites_rgba_onto_white() -> None:
    """An RGBA image is composited so transparent pixels become white."""
    img = Image.new("RGBA", (2, 2), (10, 20, 30, 0))
    flat = _to_rgb(img)
    assert flat.mode == "RGB"
    # Fully transparent pixel should now be white.
    assert flat.getpixel((0, 0)) == (255, 255, 255)


def test_prepare_image_for_agent_returns_jpeg_binary(tmp_path: Path) -> None:
    """A PNG on disk goes in, JPEG bytes wrapped in BinaryContent come out."""
    src = _save_png(tmp_path / "tiny.png")
    out = prepare_image_for_agent(src, jpg_quality=70, max_size=8)
    assert isinstance(out, BinaryContent)
    assert out.media_type == "image/jpeg"
    assert out.data[:3] == b"\xff\xd8\xff"  # JPEG SOI marker


def test_prepare_image_for_agent_resizes_when_max_size_smaller(tmp_path: Path) -> None:
    """``thumbnail()`` shrinks the image when ``max_size`` is below either dimension."""
    src = _save_png(tmp_path / "big.png", size=(64, 32))
    out = prepare_image_for_agent(src, max_size=_RESIZE_TARGET)
    decoded = Image.open(BytesIO(out.data))
    assert max(decoded.size) <= _RESIZE_TARGET


def test_a_video_is_refused_before_any_decoder_tries_it(tmp_path: Path) -> None:
    """A video would fail in rawpy and then in Pillow, with errors that do not say why."""
    clip = tmp_path / "clip.MOV"
    clip.write_bytes(b"not decoded")

    with (
        patch("photo_tagger.image_io._open_raw") as open_raw,
        pytest.raises(ImageDecodeError, match=r"clip\.MOV is a video"),
    ):
        _open_image(clip)
    open_raw.assert_not_called()


def test_decodes_tells_a_whole_jpeg_from_a_cut_one(tmp_path: Path) -> None:
    """A JPEG cut short keeps its header but not its image: it does not decode."""
    whole = tmp_path / "whole.jpg"
    Image.new("RGB", (64, 64), color="red").save(whole, format="JPEG")
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(whole.read_bytes()[:200])

    assert decodes(whole) is True
    assert decodes(cut) is False
    assert decodes(tmp_path / "gone.jpg") is False


def test_prepare_image_for_agent_raises_on_missing_file(tmp_path: Path) -> None:
    """Missing files surface as exceptions, not silent empty buffers."""
    with pytest.raises(FileNotFoundError):
        prepare_image_for_agent(tmp_path / "nope.png")


def _save_jpeg_with_orientation(path: Path, orientation: int) -> Path:
    """Write a 4x16 JPEG with the EXIF orientation tag set to *orientation*."""
    img = Image.new("RGB", (4, 16), color="red")
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def test_open_image_honors_exif_orientation_rotate_90(tmp_path: Path) -> None:
    """A JPEG flagged orientation=6 (rotate 90 CW) comes back transposed."""
    src = _save_jpeg_with_orientation(tmp_path / "rotated.jpg", orientation=6)
    img = _open_image(src)
    # Source is 4x16; after rotating 90 CW the dimensions swap to 16x4.
    assert img.size == (16, 4)


def test_open_image_passes_through_when_orientation_is_normal(tmp_path: Path) -> None:
    """An image flagged orientation=1 (normal) keeps its original dimensions."""
    src = _save_jpeg_with_orientation(tmp_path / "upright.jpg", orientation=1)
    img = _open_image(src)
    assert img.size == (4, 16)


# ---------------------------------------------------------------------------
# rawpy paths
# ---------------------------------------------------------------------------


def test_open_image_uses_rawpy_for_raw_extension(tmp_path: Path) -> None:
    """A .cr3 suffix is handled by rawpy when rawpy.imread succeeds."""
    import numpy as np  # noqa: PLC0415

    fake_rgb = np.zeros((4, 8, 3), dtype=np.uint8)
    raw_ctx = MagicMock()
    raw_ctx.__enter__ = MagicMock(return_value=raw_ctx)
    raw_ctx.__exit__ = MagicMock(return_value=False)
    raw_ctx.postprocess.return_value = fake_rgb
    raw_ctx.sizes = SimpleNamespace(width=8, height=4)

    src = tmp_path / "photo.cr3"
    src.write_bytes(b"raw-data")
    with patch("photo_tagger.image_io.rawpy") as mock_rawpy:
        mock_rawpy.imread.return_value = raw_ctx
        img = _open_image(src)

    assert img.size == (8, 4)  # numpy shape (h, w, c) -> PIL (w, h)
    mock_rawpy.imread.assert_called_once()


@pytest.mark.parametrize(("width", "half"), [(6000, True), (1200, False)])
def test_a_raw_decodes_at_half_size_only_when_that_is_still_big_enough(
    tmp_path: Path,
    *,
    width: int,
    half: bool,
) -> None:
    """Half size is several times faster, but must not leave the model a smaller image."""
    raw_ctx = MagicMock()
    raw_ctx.__enter__ = MagicMock(return_value=raw_ctx)
    raw_ctx.__exit__ = MagicMock(return_value=False)
    raw_ctx.postprocess.return_value = np.zeros((4, 8, 3), dtype=np.uint8)
    raw_ctx.sizes = SimpleNamespace(width=width, height=width * 2 // 3)
    src = tmp_path / "photo.cr3"
    src.write_bytes(b"raw-data")
    with patch("photo_tagger.image_io.rawpy") as mock_rawpy:
        mock_rawpy.imread.return_value = raw_ctx
        _open_image(src, max_size=1024)
    assert raw_ctx.postprocess.call_args.kwargs["half_size"] is half
    # The camera's white balance, not LibRaw's daylight default.
    assert raw_ctx.postprocess.call_args.kwargs["use_camera_wb"] is True


def test_a_large_jpeg_is_decoded_at_a_reduced_scale(tmp_path: Path) -> None:
    """The DCT draft keeps the long side at least max_size and skips most of the pixels."""
    full, wanted = 4000, 640
    src = tmp_path / "big.jpg"
    Image.new("RGB", (full, full * 3 // 4), "red").save(src)
    img = _open_image(src, max_size=wanted)
    assert wanted <= max(img.size) < full


def test_open_image_falls_back_to_pil_when_rawpy_fails(tmp_path: Path) -> None:
    """If rawpy fails on a non-known extension, PIL is used as fallback."""
    src = tmp_path / "photo.dng"
    # A real PNG so PIL can open it (the extension does not matter to PIL), and a photo's size: a
    # small one is the RAW's preview, which is refused.
    _save_png(src, size=(1200, 800))
    with patch("photo_tagger.image_io.rawpy") as mock_rawpy:
        mock_rawpy.imread.side_effect = Exception("unsupported format")
        img = _open_image(src)
    assert img.mode in {"RGB", "RGBA"}


@pytest.mark.parametrize("suffix", [".tga", ".psd", ".ico"])
def test_a_format_pillow_reads_never_goes_to_rawpy(tmp_path: Path, suffix: str) -> None:
    """Pillow's own registry decides: a TGA outside the hand-kept list logged a rawpy failure."""
    src = tmp_path / f"photo{suffix}"
    _save_png(src, size=(64, 48))
    with patch("photo_tagger.image_io.rawpy") as mock_rawpy:
        img = _open_image(src)
    mock_rawpy.imread.assert_not_called()
    assert img.size == (64, 48)


def test_a_raw_rawpy_cannot_read_is_not_sent_as_its_tiny_preview(tmp_path: Path) -> None:
    """Pillow found the 160x120 preview inside the RAW, and the model described a postage stamp."""
    src = tmp_path / "photo.nef"
    Image.new("RGB", (160, 120), "red").save(src, format="TIFF")
    with patch("photo_tagger.image_io.rawpy") as mock_rawpy:
        mock_rawpy.imread.side_effect = Exception("unsupported format")
        with pytest.raises(ImageDecodeError, match="160x120"):
            _open_image(src)


# ---------------------------------------------------------------------------
# Alpha compositing edge cases
# ---------------------------------------------------------------------------


def test_to_rgb_composites_la_mode_onto_white() -> None:
    """An LA (luminance + alpha) image gets flattened to RGB with white background."""
    img = Image.new("LA", (2, 2), (0, 0))
    flat = _to_rgb(img)
    assert flat.mode == "RGB"
    assert flat.getpixel((0, 0)) == (255, 255, 255)


def test_to_rgb_handles_palette_with_transparency() -> None:
    """A P-mode image with transparency info gets composited."""
    img = Image.new("P", (2, 2))
    img.info["transparency"] = 0
    flat = _to_rgb(img)
    assert flat.mode == "RGB"


# ---------------------------------------------------------------------------
# prepare_image_for_agent sizing
# ---------------------------------------------------------------------------


def test_prepare_image_for_agent_preserves_small_images(tmp_path: Path) -> None:
    """An image already smaller than max_size is not enlarged."""
    src = _save_png(tmp_path / "small.png", size=(4, 4))
    out = prepare_image_for_agent(src, max_size=100)
    decoded = Image.open(BytesIO(out.data))
    assert decoded.size == (4, 4)


def _decoded_pixel(content: BinaryContent) -> tuple[int, int, int]:
    """Decode the JPEG the model would get and return its top-left pixel."""
    with Image.open(BytesIO(content.data)) as img:
        pixel = img.convert("RGB").getpixel((0, 0))
    assert isinstance(pixel, tuple)
    red, green, blue = pixel[:3]
    return int(red), int(green), int(blue)


# 32768 of 65535 is 128 of 255; JPEG compression may move it a little.
_MID_GRAY = 128
_JPEG_TOLERANCE = 8


@pytest.mark.parametrize("suffix", [".png", ".tif"])
def test_a_16_bit_grayscale_image_keeps_its_gray(tmp_path: Path, suffix: str) -> None:
    """
    Pillow's convert("RGB") clips 16-bit values above 255 instead of scaling them.

    A mid-gray film scan (32768 of 65535) reached the model solid white.
    """
    path = tmp_path / f"scan{suffix}"
    Image.fromarray(np.full((8, 8), 32768, dtype=np.uint16)).save(path)
    red, green, blue = _decoded_pixel(prepare_image_for_agent(path))
    assert abs(red - _MID_GRAY) <= _JPEG_TOLERANCE
    assert red == green == blue


def _gray_tiff(path: Path, rows: np.ndarray, *, bits: int, photometric: int | None) -> Path:
    """
    Write *rows* as a grayscale TIFF of 12, 16, or 32 *bits*, which Pillow cannot save itself.

    *photometric* is 0 when the lowest value is white and 1 when it is black. None omits the tag.
    """
    height, width = rows.shape
    if bits == 12:  # noqa: PLR2004 - two pixels share three bytes
        joined = "".join(f"{value:03x}" for value in rows.flat)
        data = bytes.fromhex(joined)
    else:
        data = rows.astype(f"<u{bits // 8}").tobytes()
    tags = {
        256: width,
        257: height,
        258: bits,
        259: 1,  # no compression
        262: photometric,
        273: 0,  # where the data starts, set below
        277: 1,  # one channel
        278: height,
        279: len(data),
    }
    tags = {tag: value for tag, value in tags.items() if value is not None}
    tags[273] = 8 + 2 + len(tags) * 12 + 4  # after the header and the tags
    fields = [(len(tags), 2)]
    for tag, value in tags.items():
        fields += [(tag, 2), (4, 2), (1, 4), (value, 4)]  # one 32-bit number for each tag
    head = b"II*\x00\x08\x00\x00\x00"
    table = b"".join(value.to_bytes(size, "little") for value, size in fields) + bytes(4)
    path.write_bytes(head + table + data)
    return path


@pytest.mark.parametrize(
    ("bits", "photometric"),
    [
        (12, 1),
        (16, 1),
        (16, 0),
        (16, None),  # Pillow takes a missing tag for 0, and inverts such an 8-bit file itself
    ],
)
def test_a_gray_tiff_reaches_the_model_as_its_scanner_meant_it(
    tmp_path: Path,
    bits: int,
    photometric: int | None,
) -> None:
    """A 12-bit scan came out almost black, and one that stores white as 0 came out a negative."""
    white = 2**bits - 1
    ramp = np.tile(np.linspace(0, white, 64).round().astype(np.uint16), (16, 1))
    stored = ramp if photometric == 1 else white - ramp
    path = _gray_tiff(tmp_path / "scan.tif", stored, bits=bits, photometric=photometric)

    with Image.open(BytesIO(prepare_image_for_agent(path).data)) as img:
        shown = np.asarray(img.convert("L"))[8, [0, 32, 63]].tolist()

    assert shown == pytest.approx([0, 130, 255], abs=_JPEG_TOLERANCE)


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
@pytest.mark.parametrize("white", [65_535, 1_000_000])
def test_a_32_bit_grayscale_image_is_scaled_by_its_range(dtype: type, white: int) -> None:
    """A file with values above the 16-bit range was clipped to it: the model saw a white page."""
    img = Image.fromarray(np.array([[-5, white // 2 + 1, white]], dtype=dtype))

    shown = np.asarray(_shrink_then_convert(img, 640))[0, :, 0].tolist()

    assert shown == pytest.approx([0, _MID_GRAY, 255], abs=1)


@pytest.mark.parametrize("white", [2**32 - 1, 65_535])
def test_an_unsigned_32_bit_scan_keeps_its_bright_half(tmp_path: Path, white: int) -> None:
    """Pillow reads the values as signed, so everything above the middle came out black."""
    stored = np.zeros((16, 64), dtype=np.uint32)
    stored[:, 20:40], stored[:, 40:] = white // 2 + 1, white
    path = _gray_tiff(tmp_path / "scan.tif", stored, bits=32, photometric=1)

    with Image.open(BytesIO(prepare_image_for_agent(path).data)) as img:
        shown = np.asarray(img.convert("L"))[8, [0, 32, 63]].tolist()

    assert shown == pytest.approx([0, _MID_GRAY, 255], abs=_JPEG_TOLERANCE)


@pytest.mark.parametrize("mode", ["L", "I;16", "RGBA", "CMYK"])
def test_a_rotated_uncompressed_tiff_keeps_its_rows(tmp_path: Path, mode: str) -> None:
    """Pillow maps such a file into memory at its upright size, which skewed every row."""
    upright = np.zeros((40, 64), dtype=np.uint16 if mode == "I;16" else np.uint8)
    upright[:, :20] = 65_535 if mode == "I;16" else 255
    img = Image.fromarray(upright)
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6  # shown turned a quarter clockwise
    path = tmp_path / "scan.tif"
    (img if img.mode == mode else img.convert(mode)).save(path, exif=exif)

    opened = _open_image(path)

    assert opened.size == (40, 64)
    gray = np.asarray(opened if mode == "I;16" else opened.convert("L")) > 0
    assert gray[:20].all()
    assert not gray[20:].any()


def test_an_image_with_premultiplied_alpha_is_put_on_white() -> None:
    """An RGBa image (TIFF with associated alpha) is transparent too: it must not come out black."""
    clear = Image.new("RGBA", (4, 4), (0, 0, 0, 0)).convert("RGBa")
    assert _shrink_then_convert(clear, 640).getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("with_profile", [False, True])
def test_an_rgb_png_with_a_color_key_is_put_on_white(tmp_path: Path, *, with_profile: bool) -> None:
    """A tRNS color key makes an RGB pixel clear: it must not come out as its stored red."""
    img = Image.new("RGB", (16, 16), (255, 0, 0))
    path = tmp_path / "keyed.png"
    from PIL import ImageCms  # noqa: PLC0415

    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img.save(path, transparency=(255, 0, 0), icc_profile=profile if with_profile else None)

    content = prepare_image_for_agent(path)

    assert _decoded_pixel(content) == pytest.approx((255, 255, 255), abs=_JPEG_TOLERANCE)


def _png_header_only(path: Path, width: int, height: int) -> Path:
    """
    Write a PNG that claims *width* x *height* but holds no pixels.

    Image.open reads no more.
    """

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    # cspell:ignore IIBBBBB IHDR IEND - the struct layout and the PNG chunk names.
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b""))
    return path


def test_a_200_megapixel_photo_is_not_refused_as_a_decompression_bomb(tmp_path: Path) -> None:
    """Pillow's default refuses anything over 179 MP, which stops a 200 MP phone camera."""
    path = _png_header_only(tmp_path / "phone.png", 16320, 12240)
    with Image.open(path) as img:
        assert img.size == (16320, 12240)


def test_an_iphone_heic_photo_is_prepared_for_the_model(tmp_path: Path) -> None:
    """Pillow alone cannot open HEIC, the format an iPhone saves; every .heic photo failed."""
    path = tmp_path / "IMG_0001.heic"
    pillow_heif.from_pillow(Image.new("RGB", (64, 48), "red")).save(path)
    red, green, blue = _decoded_pixel(prepare_image_for_agent(path))
    strong = 200  # lossy HEIC and JPEG move pure red a little
    assert red > strong > max(green, blue)


def _heif_still(
    path: Path,
    pixel: tuple[float, ...],
    *,
    transfer: int,
    primaries: int = 9,
) -> Path:
    """Write a 10-bit HEIF of one gray, RGB, or RGBA signal level, with no ICC profile."""
    values = np.full((48, 64, len(pixel)), pixel) * 65535
    mode = {1: "L;16", 3: "RGB;16", 4: "RGBA;16"}[len(pixel)]
    heif = pillow_heif.from_bytes(mode, (64, 48), values.astype(np.uint16).tobytes())
    heif.save(
        path,
        quality=-1,
        color_primaries=primaries,
        transfer_characteristics=transfer,
        matrix_coefficients=9,
        full_range_flag=1,
    )
    return path


@pytest.mark.parametrize(
    ("transfer", "signal", "shown"),
    [
        (16, 0.58, 242),  # PQ at its reference white, which is the white of a normal photo
        (18, 0.75, 242),  # HLG at its own
        (1, 0.58, 148),  # a normal curve: the value stays as it is
    ],
)
def test_an_hdr_heif_still_is_tone_mapped(
    tmp_path: Path,
    transfer: int,
    signal: float,
    shown: int,
) -> None:
    """A Canon (PQ) or Sony (HLG) .HIF reached the model flat, with its whites a mid gray."""
    path = _heif_still(tmp_path / "IMG_0001.HIF", (signal,) * 3, transfer=transfer)

    pixel = _decoded_pixel(prepare_image_for_agent(path))

    assert pixel == pytest.approx((shown,) * 3, abs=_JPEG_TOLERANCE)


@pytest.mark.parametrize(
    ("primaries", "shown"),
    [
        (9, (219, 0, 41)),  # BT.2020
        (12, (190, 33, 41)),  # Display P3
        (1, (173, 46, 46)),  # BT.709, the model's own
    ],
)
def test_an_hdr_still_is_read_in_the_gamut_it_names(
    tmp_path: Path,
    primaries: int,
    shown: tuple[int, int, int],
) -> None:
    """
    The same values are a deeper red in a wider gamut.

    Gray is the same in all of them.
    """
    path = _heif_still(
        tmp_path / "IMG_0001.HIF",
        (0.5, 0.3, 0.3),
        transfer=16,
        primaries=primaries,
    )

    pixel = _decoded_pixel(prepare_image_for_agent(path))

    assert pixel == pytest.approx(shown, abs=_JPEG_TOLERANCE)


def test_a_monochrome_hdr_still_is_tone_mapped(tmp_path: Path) -> None:
    """One 16-bit channel is scaled to 8 bits first, and must not lose the name of its curve."""
    path = _heif_still(tmp_path / "IMG_0001.HIF", (0.58,), transfer=16)

    pixel = _decoded_pixel(prepare_image_for_agent(path))

    assert pixel == pytest.approx((242,) * 3, abs=_JPEG_TOLERANCE)


@pytest.mark.parametrize(("alpha", "shown"), [(1.0, 125), (0.0, 255)])
def test_an_hdr_still_keeps_its_transparency(tmp_path: Path, alpha: float, shown: int) -> None:
    """The tone map takes three channels; the clear areas still go onto white."""
    path = _heif_still(tmp_path / "cut-out.heic", (0.435, 0.435, 0.435, alpha), transfer=16)

    pixel = _decoded_pixel(prepare_image_for_agent(path))

    assert pixel == pytest.approx((shown,) * 3, abs=_JPEG_TOLERANCE)


def test_a_lab_image_is_converted_as_color_not_as_alpha() -> None:
    """Lab's bands are L, A, and B: read as alpha, a mid-gray Lab image came out in false colors."""
    img = Image.new("LAB", (4, 4), (128, 128, 128))  # mid-gray: a and b at their neutral 128

    rgb = _to_rgb(img)

    assert rgb.mode == "RGB"
    red, green, blue = rgb.getpixel((0, 0))  # type: ignore[misc, ty:not-iterable]
    assert max(red, green, blue) - min(red, green, blue) < 8  # noqa: PLR2004 - still gray


def test_a_float_image_of_zero_to_one_is_not_black() -> None:
    """Converted by clipping, every pixel of a 0.0 to 1.0 image became 0 or 1."""
    img = Image.new("F", (4, 4), 0.5)

    assert _shrink_then_convert(img, 640).getpixel((0, 0)) == (127, 127, 127)


@pytest.mark.parametrize(
    ("values", "shown"),
    [
        ([0.0, 128.0, 255.1], [0, 128, 255]),
        ([0.0, 128.0, np.inf], [0, 128, 255]),
        ([0.0, 0.5, np.inf], [0, 127, 255]),
        ([0.0, 2048.0, 4096.0], [0, 127, 255]),
    ],
)
def test_a_float_image_is_scaled_by_the_range_it_holds(
    values: list[float],
    shown: list[int],
) -> None:
    """A little over 255, or one infinite pixel, must not turn the whole picture black."""
    img = Image.fromarray(np.array([values], dtype=np.float32))

    assert np.asarray(_shrink_then_convert(img, 640))[0, :, 0].tolist() == shown


def test_an_embedded_profile_is_applied_and_a_broken_one_ignored() -> None:
    """The model's JPEG has no profile, so the pixels must already be in sRGB."""
    from PIL import ImageCms  # noqa: PLC0415

    from photo_tagger.image_io import _to_srgb  # noqa: PLC0415 - private helper

    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tagged = Image.new("RGB", (4, 4), (200, 40, 40))
    tagged.info["icc_profile"] = srgb
    assert _to_srgb(tagged).getpixel((0, 0)) == (200, 40, 40)

    broken = Image.new("RGB", (4, 4), (200, 40, 40))
    broken.info["icc_profile"] = b"not a profile"
    assert _to_srgb(broken) is broken


def _gray_profile(gamma: int = 0x0233) -> bytes:
    """
    Build a minimal ICC v2 gray profile (a white point and a gamma), as scanners embed.

    The gamma is 8.8 fixed point: 0x0233 is 2.2, and 0x0100 is 1.0, the linear light of a raw scan.
    """

    def s15(value: float) -> bytes:
        return struct.pack(">i", round(value * 65536))

    d50 = s15(0.9642) + s15(1.0) + s15(0.8249)
    # cspell:ignore wtpt curv mntr GRAYXYZ acsp - ICC signatures, spelled as the format does.
    tags = [
        (b"wtpt", b"XYZ " + bytes(4) + d50),
        (b"kTRC", b"curv" + bytes(4) + struct.pack(">IH", 1, gamma) + bytes(2)),
    ]
    offset = 128 + 4 + 12 * len(tags)
    table, data = struct.pack(">I", len(tags)), b""
    for signature, body in tags:
        table += signature + struct.pack(">II", offset + len(data), len(body))
        data += body
    header = (
        struct.pack(">I", offset + len(data))
        + bytes(4)
        + bytes([2, 0x10, 0, 0])
        + b"mntrGRAYXYZ "
        + bytes(12)
        + b"acsp"
        + bytes(28)
        + d50
        + bytes(48)
    )
    return header + table + data


def test_a_gray_image_with_a_profile_is_converted_to_srgb() -> None:
    """The color library refused gray to sRGB as gray, so every gray scan stayed unconverted."""
    from photo_tagger.image_io import _to_srgb  # noqa: PLC0415 - private helper

    gray = Image.new("L", (4, 4), 128)
    gray.info["icc_profile"] = _gray_profile()
    converted = _to_srgb(gray)
    assert converted is not gray
    assert converted.mode == "RGB"


@pytest.mark.parametrize("mode", ["I;16", "I"])
def test_a_linear_16_bit_gray_scan_gets_its_profile_applied(mode: str) -> None:
    """Scaled to 8 bits first, the scan lost its profile, and linear light reached it too dark."""
    scan = Image.new(mode, (8, 8), 32768)
    scan.info["icc_profile"] = _gray_profile(gamma=0x0100)

    red, green, blue = _shrink_then_convert(scan, 640).getpixel((0, 0))  # type: ignore[misc, ty:not-iterable]

    # Half the light is 128 as written, and about 188 in sRGB's curve.
    assert red == green == blue
    assert red > 180  # noqa: PLR2004 - sRGB's value for half the light, less rounding


def test_an_icc_profile_wins_over_the_hdr_curve_a_still_also_names() -> None:
    """The profile says exactly what the values mean, so the tone map must not run as well."""
    still = Image.new("L", (8, 8), 148)
    still.info["icc_profile"] = _gray_profile(gamma=0x0100)
    still.info["nclx_profile"] = {"color_primaries": 9, "transfer_characteristics": 16}

    shown = _shrink_then_convert(still, 640).getpixel((0, 0))

    # 148 is 58% of the light, and 200 in sRGB's curve. Read as PQ, it would be 242.
    assert shown == pytest.approx((200,) * 3, abs=2)


@pytest.mark.parametrize(("mode", "pixel"), [("LA", (128, 255)), ("RGBa", (200, 40, 40, 255))])
def test_an_image_with_alpha_and_a_profile_gets_it_applied(
    mode: str,
    pixel: tuple[int, ...],
) -> None:
    """The profile step takes no LA or RGBa, so these reached the model unconverted."""
    from photo_tagger import image_io  # noqa: PLC0415 - private helpers

    seen: list[str] = []
    real = image_io._to_srgb  # noqa: SLF001

    def watching(img: Image.Image) -> Image.Image:
        seen.append(img.mode)
        return real(img)

    img = Image.new(mode, (4, 4), pixel)
    img.info["icc_profile"] = b"a profile"
    with patch.object(image_io, "_to_srgb", watching):
        result = image_io._shrink_then_convert(img, 640)  # noqa: SLF001

    assert seen == [{"LA": "L", "RGBa": "RGBA"}[mode]]
    assert result.mode == "RGB"


def test_a_transparent_gray_pixel_turns_white() -> None:
    """A gray image's clear areas go onto white, as an RGB image's do."""
    img = Image.new("LA", (2, 1), (0, 0))
    img.putpixel((1, 0), (0, 255))

    result = _shrink_then_convert(img, 640)

    assert [result.getpixel((x, 0)) for x in range(2)] == [(255, 255, 255), (0, 0, 0)]


def test_a_panorama_is_decoded_at_a_reduced_scale(tmp_path: Path) -> None:
    """Asked for a square, the panorama's short side could not be reached, so it decoded in full."""
    src = tmp_path / "panorama.jpg"
    Image.new("RGB", (8000, 1000), "red").save(src)

    img = _open_image(src, max_size=1000)

    assert max(img.size) < 8000  # noqa: PLR2004 - decoded at a reduced scale
    assert max(img.size) >= 1000  # noqa: PLR2004 - still at least what the model asked for


def test_the_color_conversion_gets_an_expanded_shrunk_image() -> None:
    """
    An indexed image skipped the conversion, and a large one was converted at full size.

    A Display P3 GIF reached the model with its colors read as sRGB, and a 200 MP TIFF went through
    the color engine pixel by pixel before it was scaled to 640.
    """
    from photo_tagger import image_io  # noqa: PLC0415 - private helpers

    seen: list[tuple[str, tuple[int, int]]] = []
    real = image_io._to_srgb  # noqa: SLF001

    def watching(img: Image.Image) -> Image.Image:
        seen.append((img.mode, img.size))
        return real(img)

    indexed = Image.new("P", (4000, 3000))
    indexed.info["icc_profile"] = b"a profile"
    with patch.object(image_io, "_to_srgb", watching):
        result = image_io._shrink_then_convert(indexed, 640)  # noqa: SLF001

    assert seen == [("RGBA", (640, 480))]
    assert result.size == (640, 480)


def test_a_heif_library_that_will_not_load_costs_only_heic(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pillow-heif wheel is native; one that failed to load stopped every command that tags."""
    from photo_tagger.image_io import _register_heif  # noqa: PLC0415 - private helper

    monkeypatch.setitem(sys.modules, "pillow_heif", None)  # an import of it now raises ImportError
    assert _register_heif() is False
    monkeypatch.undo()
    assert _register_heif() is True


def test_an_image_under_twice_the_cap_opens_without_pillow_s_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 300 MP panorama printed a DecompressionBombWarning on stderr; the log names it instead."""
    from photo_tagger import image_io  # noqa: PLC0415

    path = tmp_path / "wide.png"
    Image.new("RGB", (15, 10), "blue").save(path)
    # 150 pixels: over a cap of 100, under the refusal at 200, as 300 MP is to the real 250 MP cap.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    monkeypatch.setattr(image_io, "MAX_PIXELS", 100)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image_io._quiet_decompression_bomb_warning()  # noqa: SLF001 - what the import runs
        image_io.prepare_image_for_agent(path, max_size=8)
    assert not [w for w in caught if issubclass(w.category, Image.DecompressionBombWarning)]


def test_a_heif_wheel_without_its_native_module_costs_only_heic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pillow-heif imports without its C module and raises only when the opener registers."""
    from photo_tagger.image_io import _register_heif  # noqa: PLC0415 - private helper

    missing = ImportError("No module named '_pillow_heif'")
    monkeypatch.setattr(pillow_heif, "register_heif_opener", Mock(side_effect=missing))
    assert _register_heif() is False


def _iptc_field(tag: tuple[int, int], data: bytes) -> bytes:
    return b"\x1c" + bytes(tag) + struct.pack(">H", len(data)) + data


@pytest.mark.parametrize("nested", [False, True])
def test_a_jpg_that_holds_postscript_is_never_run(tmp_path: Path, *, nested: bool) -> None:
    """
    Pillow picks a decoder by content, and for EPS it runs Ghostscript with no time limit.

    An IPTC file can hold the EPS as its image data, which Pillow opens in a second call of its own.
    """
    data = (
        b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 40 30\n%%EndComments\n{ 1 pop } loop\n%%EOF\n"
    )
    if nested:
        data = (
            _iptc_field((3, 20), struct.pack(">H", 40))  # width
            + _iptc_field((3, 30), struct.pack(">H", 30))  # height
            + _iptc_field((3, 60), b"\x01\x00")  # one gray layer
            + _iptc_field((3, 120), b"\x05")  # the data is a JPEG, or so it says
            + _iptc_field((8, 10), data)
            + _iptc_field((8, 11), b"")
        )
    photo = tmp_path / "IMG_0001.jpg"
    photo.write_bytes(data)

    with (
        patch("subprocess.Popen", side_effect=AssertionError("a helper program was started")),
        pytest.raises(UnidentifiedImageError),
    ):
        prepare_image_for_agent(photo)
