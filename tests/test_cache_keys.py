"""
Pin the cache keys of photos to what ExifTool says about their pixels.

A change in how a key is made empties every user's cache: each photo pays for its model call again.
ExifTool itself is the oracle here, called on its own, so a refactor of the analysis cannot move a
key and still pass.
"""

import os
import shutil
import subprocess
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from fakes import fake_agent
from PIL import Image
from pydantic_ai import BinaryContent

from photo_tagger.cache import InferenceCache, open_memory_cache
from photo_tagger.pipeline.analysis import analyze_photo
from photo_tagger.pipeline.types import AnalysisConfig


if TYPE_CHECKING:
    from pathlib import Path


_EXIFTOOL = shutil.which("exiftool")
if _EXIFTOOL is None and os.environ.get("PHOTO_TAGGER_REQUIRE_EXIFTOOL") == "1":
    msg = "PHOTO_TAGGER_REQUIRE_EXIFTOOL=1 but no exiftool binary is on PATH"
    raise RuntimeError(msg)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(_EXIFTOOL is None, reason="exiftool binary not available on PATH"),
]


def _image_data_hash(path: Path) -> str:
    """Ask ExifTool directly for the SHA-256 of the image data, as the cache key is meant to be."""
    assert _EXIFTOOL is not None
    done = subprocess.run(  # noqa: S603 - a fixed program on a test file.
        [_EXIFTOOL, "-s3", "-api", "ImageHashType=SHA256", "-ImageDataHash", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _photo(path: Path, color: tuple[int, int, int]) -> Path:
    """Save a small image; a TIFF under a RAW name stands for a RAW that ExifTool can hash."""
    Image.new("RGB", (64, 48), color).save(path, format="TIFF" if path.suffix == ".NEF" else "JPEG")
    return path


def _keys_written(image: Path, cache: InferenceCache, stand_in: Path | None = None) -> list[str]:
    """Analyze *image* and return the keys its answer was cached under."""
    keys: list[str] = []

    def record(_cache: object, key: str, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
        keys.append(key)

    with (
        patch("photo_tagger.pipeline.analysis.safe_cache_put", side_effect=record),
        # The pixels reach the model only; a fake RAW would not decode, and need not.
        patch(
            "photo_tagger.pipeline.analysis.prepare_image_for_agent",
            return_value=BinaryContent(data=b"jpeg", media_type="image/jpeg"),
        ),
    ):
        analyze_photo(image, fake_agent(), AnalysisConfig(), cache=cache, stand_in=stand_in)
    return keys


def test_the_cache_keys_of_a_photo_a_raw_and_a_pair_stay_the_hash_of_their_pixels(
    tmp_path: Path,
) -> None:
    """A photo and a RAW are keyed by their own image data; a RAW with a stand-in by the JPEG's."""
    jpeg = _photo(tmp_path / "IMG_1.JPG", (200, 30, 30))
    raw = _photo(tmp_path / "IMG_1.NEF", (30, 200, 30))
    cache = open_memory_cache()
    assert cache is not None

    with cache:
        assert _keys_written(jpeg, cache) == [_image_data_hash(jpeg)]
        assert _keys_written(raw, cache) == [_image_data_hash(raw)]
        assert _keys_written(raw, cache, stand_in=jpeg) == [_image_data_hash(jpeg)]
