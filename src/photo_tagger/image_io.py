"""In-memory image preparation: load (with rawpy fallback), resize, encode JPEG."""

import warnings
from io import BytesIO
lazy from pathlib import Path

import numpy as np
import rawpy
from loguru import logger
from PIL import ExifTags, Image, ImageCms, ImageOps
from PIL.TiffImagePlugin import TiffImageFile
from pydantic_ai import BinaryContent

from photo_tagger.config import (
    DEFAULT_DIMENSIONS,
    DEFAULT_JPEG_QUALITY,
    NON_RAW_EXTENSIONS,
    is_video,
)
from photo_tagger.deflate_dng import MAX_PIXELS, open_deflate_dng
from photo_tagger.errors import DngDecodeError, ImageDecodeError
from photo_tagger.video.tonemap import hdr_transfer, source_gamut, tone_map


def _open_image(image_path: Path, max_size: int = DEFAULT_DIMENSIONS) -> Image.Image:
    """
    Open an image with PIL, using rawpy unless the suffix is a format PIL handles natively.

    Returns a fully loaded, upright image, in whatever mode the file has (see :func:`_to_rgb`). The
    underlying file handle is closed before this function returns, so the caller can operate on the
    result without holding the source file open. *max_size* is a hint: a decoder may return a
    smaller image, but never one with a long side below it, unless the photo itself is smaller.

    A video is refused at once: rawpy and Pillow would each fail on it, with errors that do not
    say why.
    """
    if is_video(image_path):
        msg = f"{image_path.name} is a video, not a photo"
        raise ImageDecodeError(msg)
    suffix = image_path.suffix.lower()
    raw = suffix not in _PILLOW_EXTENSIONS
    if not raw:
        logger.info("skipping_rawpy_for_known_format", extension=suffix)
    elif (img := _open_raw(image_path, max_size)) is not None:
        return img

    logger.info("opening_image_with_pil", extension=suffix or "")
    # Use Image.open in a with-block so PIL closes the file handle eagerly even
    # when the worker is part of a thread pool. exif_transpose returns a copy
    # with rotation/mirror EXIF applied, so the model sees the image upright.
    # It gets the open file, not the path: with a path, Pillow maps an uncompressed TIFF into memory
    # and lays a rotated one out at its upright size, which skews every row.
    with image_path.open("rb") as file, Image.open(file, formats=_PILLOW_FORMATS) as img:
        if img.width * img.height > MAX_PIXELS:
            logger.info("large_image_opened", megapixels=img.width * img.height // 1_000_000)
        # A JPEG can decode at 1/2, 1/4, or 1/8 scale straight from its DCT data, which cut peak
        # memory on a 24 MP photo from about 200 MB to 17 MB. draft() keeps both sides at least the
        # size asked for, so it is asked for the photo's own shape at the size it will be scaled
        # to: a square request left a panorama's short side unreachable, and it decoded in full.
        # Both sides scale by one factor, so a later rotation changes nothing. Other formats ignore
        # it.
        img.draft("RGB", _draft_size(img.size, max_size))
        img.load()
        # Typed as returning None, which only happens with in_place=True; the guard is for the
        # type checker.
        transposed = ImageOps.exif_transpose(img)
        opened = transposed if transposed is not None else img
        # Only the file's own image has the TIFF tags: the upright copy lost them.
        if isinstance(img, TiffImageFile) and img.mode == "I;16":
            opened = _plain_16_bit_gray(
                opened,
                bits=img.tag_v2.get(ExifTags.Base.BitsPerSample, (_SIXTEEN_BITS,))[0],
                # Without the tag it is 0, as Pillow reads an 8-bit file.
                white_is_zero=img.tag_v2.get(ExifTags.Base.PhotometricInterpretation, 0) == 0,
            )
        elif isinstance(img, TiffImageFile) and img.mode == "I":
            opened = _plain_32_bit_gray(opened, img.tag_v2.get(ExifTags.Base.SampleFormat, (1,))[0])
        if raw:
            _refuse_a_preview(image_path, opened, max_size)
        return opened


_SIXTEEN_BITS = 16


def _plain_16_bit_gray(img: Image.Image, *, bits: int, white_is_zero: bool) -> Image.Image:
    """
    Bring the gray of a TIFF to 16 bits from black to white, as the rest of this module reads it.

    Pillow opens a 12-bit scan in its 16-bit mode with the values as they are, so white was 4095 of
    65535: almost black. It also leaves a 16-bit scan that stores white as 0 a negative, though it
    inverts an 8-bit one.
    """
    if bits == _SIXTEEN_BITS and not white_is_zero:
        return img
    values = np.asarray(img) << (_SIXTEEN_BITS - bits)
    plain = Image.fromarray(_SIXTEEN_BIT_MAX - values if white_is_zero else values)
    plain.info = img.info
    return plain


_UNSIGNED = 1


def _plain_32_bit_gray(img: Image.Image, sample_format: int) -> Image.Image:
    """Halve unsigned 32-bit values: Pillow reads them as signed, so the brightest turn negative."""
    values = np.asarray(img)
    if sample_format != _UNSIGNED or values.min(initial=0) >= 0:
        return img
    plain = Image.fromarray((values.view(np.uint32) >> 1).astype(np.int32))
    plain.info = img.info
    return plain


# What Pillow finds first in a RAW it can open at all is the camera's preview: 160x120 in a NEF,
# ARW, or CR2. A photo has a long side of at least this, or the size the model asked for.
_MIN_RAW_EDGE = 1024


def _refuse_a_preview(image_path: Path, img: Image.Image, max_size: int) -> None:
    """Raise when Pillow, reading a RAW that rawpy could not, found only its small preview."""
    if max(img.size) < min(max_size, _MIN_RAW_EDGE):
        msg = (
            f"{image_path.name}: the RAW data could not be decoded, and its {img.width}x"
            f"{img.height} preview is too small to describe"
        )
        raise ImageDecodeError(msg)


def _draft_size(size: tuple[int, int], max_size: int) -> tuple[int, int]:
    """Return *size* scaled so its long side is *max_size*, rounded up, never above *size*."""
    width, height = size
    longest = max(width, height, 1)
    if longest <= max_size:
        return size
    return (-(-width * max_size // longest), -(-height * max_size // longest))


def _open_raw(image_path: Path, max_size: int) -> Image.Image | None:
    """
    Decode a RAW file with rawpy, or a DNG that LibRaw rejects with ours.

    None if neither can.
    """
    try:
        with rawpy.imread(str(image_path)) as raw:  # type: ignore[no-untyped-call]
            # Half size skips the demosaic and has a quarter of the pixels, which is several times
            # faster. Only when the long side still reaches max_size, so the model loses nothing.
            half = max(raw.sizes.width, raw.sizes.height) // 2 >= max_size
            # The camera's own white balance, as the DNG fallback below already uses. LibRaw's
            # default is daylight, so an indoor photo under tungsten reached the model orange.
            rgb = raw.postprocess(half_size=half, use_camera_wb=True)
    except Exception as exc:  # noqa: BLE001 - rawpy raises bare Exception subclasses
        logger.warning("rawpy_failed", error=str(exc))
    else:
        logger.info("image_opened_with_rawpy")
        # rawpy.postprocess() already applies camera orientation; return as-is.
        return Image.fromarray(rgb)

    if image_path.suffix.lower() != ".dng":
        return None
    # LibRaw inflates only floating-point DNG data, so it fails on the Insta360 X6 files.
    try:
        img = open_deflate_dng(image_path, max_size)
    except DngDecodeError as exc:
        logger.warning("deflate_dng_fallback_failed", error=str(exc))
        return None
    logger.info("image_opened_with_deflate_dng_fallback")
    return img


def _register_heif() -> bool:
    """
    Teach Pillow to open HEIC and HEIF, and say whether that worked.

    Pillow has no HEIC decoder of its own, and HEIC is what an iPhone saves: every .heic photo
    failed with "cannot identify image file". pillow-heif registers one. It is a native wheel
    (libheif and its codecs), and one that will not load must cost the HEIC photos, not the run.
    """
    try:
        from pillow_heif import register_heif_opener  # noqa: PLC0415 - may fail to load.

        # Without its native module, pillow-heif still imports: the error waits for this call.
        register_heif_opener()
    except (ImportError, OSError) as exc:
        logger.warning("heif_support_unavailable", error=str(exc))
        return False
    return True


_register_heif()

# What Pillow decodes itself, by its own registry (pillow-heif's formats included), and the list the
# sidecar modes keep. Any other suffix is taken for a RAW and tried with rawpy first: a PSD or a TGA
# outside the hand-kept list logged a rawpy failure for every photo before Pillow opened it.
_PILLOW_EXTENSIONS = frozenset(Image.registered_extensions()) | NON_RAW_EXTENSIONS

# Pillow picks a decoder by what a file holds, not by its name. For EPS it runs Ghostscript, with no
# time limit, so a "photo" named .jpg could run a PostScript program on this machine. WMF goes to
# Windows' own renderer, and an IPTC file can hold either one, which Pillow opens in a call of its
# own. No photo comes in these. Read after registered_extensions(), which loads all of the decoders.
_PILLOW_FORMATS = tuple(name for name in Image.ID if name not in {"EPS", "WMF", "IPTC"})

# Pillow refuses an image over twice MAX_IMAGE_PIXELS as a "decompression bomb". Its default (89
# MP, so a refusal at 179 MP) stops real photos: a 200 MP phone camera or a stitched panorama. The
# cap is raised to match the DNG decoder's 250 MP, which puts the refusal at 500 MP.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def _quiet_decompression_bomb_warning() -> None:
    """
    Keep Pillow from printing a DecompressionBombWarning for an image under twice the cap.

    Pillow opens it, but the warning on stderr reads like an attack for a 300 MP panorama. The open
    logs a line instead. A filter set once here, not around each open: catch_warnings changes the
    process-wide filters, and the worker threads open images side by side.
    """
    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)


_quiet_decompression_bomb_warning()

# Pillow's integer modes for one 16-bit (or wider) channel: 16-bit grayscale PNG and TIFF open as
# one of these, film scans among them.
_WIDE_GRAY_MODES = frozenset({"I;16", "I;16B", "I;16L", "I;16N", "I"})
_SIXTEEN_BIT_MAX = 65535
# Above this, a float image does not hold 0 to 255: twice that range leaves room for an overshoot.
_EIGHT_BIT_OVERSHOOT = 510


def _wide_gray_to_8bit(img: Image.Image) -> Image.Image:
    """
    Scale a 16-bit grayscale image down to 8 bits.

    ``convert("RGB")`` clips every value above 255 instead of scaling it, so a mid-gray film scan
    (32768 of 65535) reached the model solid white. Mode ``I`` holds 32-bit integers, and a file
    with values above the 16-bit range is scaled by its brightest one.

    The array keeps Pillow's own type (2 bytes a pixel for 16-bit, 4 for ``I``). Widened to int64, a
    400 MP scan took 3.2 GB per worker.
    """
    values = np.asarray(img)
    if img.mode == "I":
        white = float(values.max(initial=0))
        values = values.clip(0)
        if white > _SIXTEEN_BIT_MAX:
            scaled = values.astype(np.float32) * (255.0 / white)
            return Image.fromarray(scaled.astype(np.uint8), mode="L")
    return Image.fromarray((values >> 8).astype(np.uint8), mode="L")


# Modes that carry an alpha band. Not "has a band named A": Lab's bands are L, A, and B, and that A
# is the green-red axis, so a Lab TIFF went down the alpha path and came out in false colors.
_ALPHA_MODES = frozenset({"RGBA", "RGBa", "LA", "La", "PA"})


def _float_to_8bit(img: Image.Image) -> Image.Image:
    """
    Scale a floating-point grayscale image to 8 bits.

    Such files hold 0.0 to 1.0 more often than 0 to 255, and ``convert`` clips rather than scales:
    every pixel came out 0 or 1, a black image. A file far above 255 has a wider range, and is
    scaled by its brightest value. One just above it is an 8-bit range with a little overshoot.
    """
    # float32 is the type Pillow holds: float64 doubled the memory and changed no 8-bit value.
    values = np.asarray(img, dtype=np.float32)
    brightest = float(values.max(initial=0, where=np.isfinite(values)))
    if brightest <= 1.0:
        white = 1.0
    elif brightest <= _EIGHT_BIT_OVERSHOOT:
        white = 255.0
    else:
        white = brightest
    values = np.nan_to_num(values, posinf=white) * (255.0 / white)
    return Image.fromarray(values.clip(0, 255).astype(np.uint8), mode="L")


def _lab_to_rgb(img: Image.Image) -> Image.Image:
    """Convert a Lab image to sRGB, which Pillow's own ``convert`` cannot do."""
    transform = ImageCms.buildTransform(
        ImageCms.createProfile("LAB"),
        ImageCms.createProfile("sRGB"),
        "LAB",
        "RGB",
    )
    return ImageCms.applyTransform(img, transform) or img


def _to_rgb(img: Image.Image) -> Image.Image:
    """
    Convert to RGB for the JPEG, compositing any transparency onto white rather than black.

    Not for wide or float gray, whose values ``convert`` clips: :func:`_to_8bit_keeping_profile`
    scales it first.
    """
    # An RGB image can still have a color key (a PNG's tRNS) that makes some pixels clear.
    if img.mode == "RGB" and "transparency" not in img.info:
        return img
    if img.mode == "LAB":
        logger.info("converting_lab_to_rgb")
        return _lab_to_rgb(img)
    has_alpha = img.mode in _ALPHA_MODES or "transparency" in img.info
    if not has_alpha:
        logger.info("converting_image_to_rgb")
        return img.convert("RGB")

    logger.info("compositing_alpha_to_white")
    alpha = img.convert("RGBA")
    bg = Image.new("RGBA", alpha.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, alpha).convert("RGB")


# The color spaces an embedded profile can be converted from, with the mode the result keeps. Gray
# becomes RGB: LittleCMS cannot build a transform that writes one channel through the sRGB profile,
# so "L" to "L" failed on every gray scan with a profile, and left it unconverted.
_PROFILE_MODES: frozendict[str, str] = frozendict(
    {"RGB": "RGB", "RGBA": "RGBA", "CMYK": "RGB", "L": "RGB"},
)


def _hdr_to_sdr(img: Image.Image) -> Image.Image:
    """
    Tone-map an HDR HEIF still (PQ or HLG) as a video frame is, and leave any other image alone.

    Canon and Sony cameras name the curve in the file's nclx color box, with no ICC profile. Read as
    sRGB, the whites of such a photo are a mid gray and its colors pale.
    """
    nclx = img.info.get("nclx_profile") or {}
    transfer = hdr_transfer(nclx.get("transfer_characteristics"))
    if transfer is None:
        return img
    logger.info("tone_mapping_hdr_still", transfer=transfer)
    # 257 takes 8 bits to 16, which the tone map reads: 255 becomes 65535.
    rgb48 = np.asarray(img.convert("RGB")).astype(np.uint16) * 257
    sdr = Image.fromarray(tone_map(rgb48, transfer, source_gamut(nclx.get("color_primaries"))))
    if img.mode == "RGBA":
        sdr.putalpha(img.getchannel("A"))
    return sdr


def _to_srgb(img: Image.Image) -> Image.Image:
    """
    Convert an image with an embedded color profile, or an HDR one, to sRGB, as the model assumes.

    The JPEG for the model has no profile, so a Display P3 phone photo or an Adobe RGB or ProPhoto
    export reached it with its numbers read as sRGB: washed out, and reds and greens shifted. A
    profile that cannot be read leaves the image as it is.
    """
    icc = img.info.get("icc_profile")
    mode = _PROFILE_MODES.get(img.mode)
    if mode is None:
        return img
    if not icc:
        return _hdr_to_sdr(img)
    try:
        source = ImageCms.ImageCmsProfile(BytesIO(icc))
        target = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        converted = ImageCms.profileToProfile(img, source, target, outputMode=mode)
    except (ImageCms.PyCMSError, OSError, ValueError) as exc:
        logger.warning("color_profile_not_applied", error=str(exc))
        return img
    return converted if converted is not None else img


def _to_8bit_keeping_profile(img: Image.Image) -> Image.Image:
    """
    Bring a wide or float grayscale image to 8-bit L, and a gray one with alpha onto white.

    Each keeps its color profile (ICC, or the nclx values of a HEIF), which :func:`_to_srgb` reads
    next: its modes take only 8-bit L, RGB, RGBA, and CMYK, so a linear-gamma 16-bit scan with a
    profile reached the model unconverted, far too dark.
    """
    match img.mode:
        case mode if mode in _WIDE_GRAY_MODES:
            logger.info("scaling_16_bit_grayscale")
            flat = _wide_gray_to_8bit(img)
        case "F":
            logger.info("scaling_float_grayscale")
            flat = _float_to_8bit(img)
        case "LA" | "La":
            logger.info("compositing_alpha_to_white")
            gray = img.convert("LA")
            flat = Image.new("L", img.size, 255)
            flat.paste(gray.getchannel("L"), mask=gray.getchannel("A"))
        case _:
            return img
    for profile in ("icc_profile", "nclx_profile"):
        if profile in img.info:
            flat.info[profile] = img.info[profile]
    return flat


def _shrink_then_convert(img: Image.Image, max_size: int) -> Image.Image:
    """
    Scale *img* down to *max_size*, then bring it to 8-bit sRGB, shrinking first where it can.

    The color conversion ran on every pixel of the full image before the scale-down: seconds and
    hundreds of megabytes for a 200 MP TIFF headed for a 640 px JPEG. An indexed image is expanded
    first, keeping its profile: as indexes it was never converted, and a Display P3 GIF or PNG
    reached the model with its colors read as sRGB. An RGB image with a color key is expanded too:
    the resize blends the key color away, and the profile step drops the key.
    """
    if img.mode in {"P", "PA", "RGBa"} or (img.mode == "RGB" and "transparency" in img.info):
        img = img.convert("RGBA")  # RGBa is RGBA with premultiplied alpha
    img = _to_8bit_keeping_profile(img)
    logger.info("resizing_image", max_size=max_size)
    if img.mode in _PROFILE_MODES:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    img = _to_rgb(_to_srgb(img))
    # A mode no profile step covers (Lab, 1-bit, YCbCr) is 8-bit RGB only now.
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return img


def decodes(image_path: Path, max_size: int = DEFAULT_DIMENSIONS) -> bool:
    """
    Say whether *image_path* decodes, at the reduced size the model would get it.

    For the JPEG of a RAW+JPEG pair: a JPEG cut short by a failed card copy keeps its EXIF, so it
    still pairs, and the RAW must not fail with it. At the reduced size a JPEG decodes in a fraction
    of the full time.
    """
    try:
        _open_image(image_path, max_size)
    except Exception as exc:  # noqa: BLE001 - every decoder failure means the same: it does not.
        logger.warning("image_does_not_decode", file=image_path.name, error=str(exc))
        return False
    return True


def prepare_image_for_agent(
    image_path: Path,
    jpg_quality: int = DEFAULT_JPEG_QUALITY,
    max_size: int = DEFAULT_DIMENSIONS,
) -> BinaryContent:
    """
    Open an image, resize it, and encode it to a JPEG buffer ready for the model.

    Args:
        image_path: Path to the input image.
        jpg_quality: JPEG compression quality (1-100; recommended ~80).
        max_size: Maximum dimension in pixels for the resized JPEG.

    Returns:
        BinaryContent wrapping the in-memory JPEG bytes.
    """
    try:
        img = _shrink_then_convert(_open_image(image_path, max_size), max_size)

        logger.info("encoding_image_to_jpeg", quality=jpg_quality)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=jpg_quality)
        jpeg_bytes = buf.getvalue()
    except Exception as exc:
        logger.exception("image_preparation_failed", error=str(exc))
        raise

    logger.debug(
        "image_prepared_for_agent",
        width=img.width,
        height=img.height,
        size_kb=len(jpeg_bytes) // 1024,
    )
    return BinaryContent(data=jpeg_bytes, media_type="image/jpeg")
