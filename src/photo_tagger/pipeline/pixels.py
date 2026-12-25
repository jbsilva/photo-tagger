"""
What the model sees of one file, and the cache key of it: a photo's pixels or a video's sheet.

Each class here is a :class:`~photo_tagger.pipeline.types.PixelSource`, so the steps that get an
answer run the same for both.
"""

from dataclasses import dataclass, field
lazy from pathlib import Path

from loguru import logger
lazy from pydantic_ai import BinaryContent

from photo_tagger.cache import (
    InferenceCache,
    KnownSheet,
    content_cache_key,
    safe_cache_get,
    video_cache_key,
)
from photo_tagger.config import MediaKind, is_video
from photo_tagger.image_io import decodes, prepare_image_for_agent
from photo_tagger.metadata import ImageContext, read_content_hash
from photo_tagger.metadata.exiftool_io import ExifToolLike, target_lock
lazy from photo_tagger.pipeline.types import AnalysisConfig, PixelSource
lazy from photo_tagger.video.fingerprint import video_fingerprint
lazy from photo_tagger.video.prepare import PreparedVideo, SheetSettings, prepare_video_for_agent


# A dataclass reads the types of its fields as it is built. Behind an alias, a lazy import stays
# lazy, so a photo run does not load the video modules, and numpy with them.
type _PreparedVideo = PreparedVideo


def _load_pixels(image_path: Path, config: AnalysisConfig) -> BinaryContent:
    """
    Load the image the model sees, while no worker of this run writes into the file.

    The JPEG of a RAW+JPEG pair is read by the RAW's worker too, and the JPEG's own worker may be
    embedding its metadata at that moment: ExifTool rewrites the file in place, and a read halfway
    through gets a broken image.
    """
    with target_lock(image_path):
        return prepare_image_for_agent(
            image_path,
            jpg_quality=config.jpeg_quality,
            max_size=config.jpeg_dimensions,
        )


def _usable_stand_in(
    image_path: Path,
    stand_in: Path | None,
    config: AnalysisConfig,
) -> Path | None:
    """
    Return *stand_in* when it decodes, else None: the RAW is then analyzed from its own pixels.

    Under the write lock, as every read of a stand-in's pixels (see _load_pixels).
    """
    if stand_in is None:
        return None
    with target_lock(stand_in):
        if decodes(stand_in, config.jpeg_dimensions):
            return stand_in
    logger.warning("pair_jpeg_unusable", file=image_path.name, jpeg=stand_in.name)
    return None


@dataclass(slots=True)
class PhotoPixels:
    """
    A photo's pixels as the model sees them, or those of the JPEG that stands in for its RAW.

    The bytes are prepared on the first :meth:`load` and kept: a repair asks for them again.
    """

    image_path: Path
    stand_in: Path | None
    config: AnalysisConfig
    _loaded: BinaryContent | None = field(default=None, init=False)

    @property
    def path(self) -> Path:
        """The stand-in, when there is one, else the photo."""
        return self.stand_in or self.image_path

    @property
    def media(self) -> MediaKind:
        """A photo, which the repair prompt names as such."""
        return "photo"

    @property
    def reads_content_hash(self) -> bool:
        """The photo's own read carries its hash; a stand-in's is read apart (see cache_key)."""
        return self.stand_in is None

    def cache_key(self, context: ImageContext, *, et: ExifToolLike) -> str | None:
        """Return the cache key of the pixels the model sees: the stand-in's, when there is one."""
        if self.stand_in is None:
            return content_cache_key(self.image_path, context.content_hash)
        # The stand-in's own worker may be writing it (see _load_pixels).
        with target_lock(self.stand_in):
            return content_cache_key(self.stand_in, read_content_hash(self.stand_in, et=et))

    def load(self) -> BinaryContent:
        """Prepare the JPEG the model gets, once."""
        if self._loaded is None:
            self._loaded = _load_pixels(self.path, self.config)
        return self._loaded


@dataclass(slots=True)
class VideoPixels:
    """
    A video as the model sees it: one contact sheet of its frames.

    The sheet is built on first use and kept: the prompt's preface needs its frame count and the
    cache its hash before the model gets its bytes. With a *cache*, the file's fingerprint comes
    first: a video seen before replays its answer and builds its prompt with no decode. The video
    is only read, so no write lock.
    """

    video_path: Path
    config: AnalysisConfig
    cache: InferenceCache | None = None
    _prepared: _PreparedVideo | None = field(default=None, init=False)
    _known: KnownSheet | None = field(default=None, init=False)

    @property
    def path(self) -> Path:
        """The video."""
        return self.video_path

    @property
    def media(self) -> MediaKind:
        """A video, which the repair prompt names as such."""
        return "video"

    @property
    def reads_content_hash(self) -> bool:
        """Never: ExifTool's ImageDataHash reads every byte of a video, minutes on a NAS."""
        return False

    @property
    def decode_seconds(self) -> float:
        """How long the sheet took; nothing when the fingerprint spared the decode."""
        return self._prepared.seconds if self._prepared is not None else 0.0

    def _settings(self) -> SheetSettings:
        return SheetSettings(
            max_frames=self.config.video_frames,
            sheet_size=self.config.video_sheet_size,
            jpeg_quality=self.config.jpeg_quality,
            layout=self.config.video_layout,
        )

    def prepared(self) -> PreparedVideo:
        """Decode the frames and build the sheet, once."""
        if self._prepared is None:
            self._prepared = prepare_video_for_agent(self.video_path, self._settings())
        return self._prepared

    def summary(self) -> tuple[tuple[float, ...], float]:
        """Return the times of the sheet's frames and the clip's length; decode only if unknown."""
        if self._prepared is None and self._known is not None:
            return self._known.times, self._known.duration
        prepared = self.prepared()
        return prepared.times, prepared.info.duration

    def cache_key(
        self,
        context: ImageContext,  # noqa: ARG002 - the PixelSource signature; a sheet needs no read.
        *,
        et: ExifToolLike,  # NOSONAR S1172 - PixelSource passes it  # noqa: ARG002
    ) -> str | None:
        """
        Return the sheet's hash: it changes with the frames and every sheet setting.

        A fingerprint the cache knows gives the hash with no decode. A miss decodes and records the
        fingerprint, so the next run takes the fast way.
        """
        if self.cache is None:
            return video_cache_key(self.prepared().sheet_hash)
        fingerprint = video_fingerprint(self.video_path, self._settings())
        if not self.config.bypass_cache_read and (
            known := _answered(self.cache, fingerprint, self.video_path.name)
        ):
            self._known = known
            logger.debug("video_fingerprint_hit", file=self.video_path.name)
            return known.sheet_key
        prepared = self.prepared()
        key = video_cache_key(prepared.sheet_hash)
        sheet = KnownSheet(sheet_key=key, times=prepared.times, duration=prepared.info.duration)
        _remember_sheet(self.cache, fingerprint, sheet, file_name=self.video_path.name)
        return key

    def load(self) -> tuple[BinaryContent, ...]:
        """Return the sheet's JPEG, or each frame's with the "frames" layout."""
        return self.prepared().images


def _answered(cache: InferenceCache, fingerprint: str, name: str) -> KnownSheet | None:
    """
    Return the sheet *fingerprint* names, if *cache*'s namespace holds an answer for it.

    A known sheet with no answer here (another model, another prompt) is no shortcut: the model
    needs the sheet anyway, and its decode then checks the key the fingerprint gave.
    """
    known = _known_sheet(cache, fingerprint, file_name=name)
    if known is None or safe_cache_get(cache, known.sheet_key, file_name=name) is None:
        return None
    return known


def _known_sheet(cache: InferenceCache, fingerprint: str, *, file_name: str) -> KnownSheet | None:
    """Look *fingerprint* up, treating a read error as a miss: the decode then finds the key."""
    try:
        return cache.known_sheet(fingerprint)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the video.
        logger.warning("inference_cache_get_failed", file=file_name, error=str(exc))
        return None


def _remember_sheet(
    cache: InferenceCache,
    fingerprint: str,
    sheet: KnownSheet,
    *,
    file_name: str,
) -> None:
    """Record *sheet* under *fingerprint*, logging and swallowing a storage error."""
    try:
        cache.remember_sheet(fingerprint, sheet)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the video.
        logger.warning("inference_cache_put_failed", file=file_name, error=str(exc))


def source_for(
    image_path: Path,
    stand_in: Path | None,
    config: AnalysisConfig,
    cache: InferenceCache | None,
) -> PixelSource:
    """Return what the model sees of *image_path*: a video's sheet, or a photo's (or stand-in's)."""
    if is_video(image_path):
        return VideoPixels(image_path, config, cache)
    return PhotoPixels(image_path, _usable_stand_in(image_path, stand_in, config), config)
