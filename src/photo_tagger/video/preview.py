"""
The pictures the window shows of a video: a frame for a thumbnail, the contact sheet up close.

Neither is what the model sees at the run's settings: a thumbnail is a few hundred pixels, and the
sheet here is sized to the pane that shows it.
"""

from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image

from photo_tagger.config import DEFAULT_JPEG_QUALITY, DEFAULT_VIDEO_FRAMES
from photo_tagger.errors import VideoDecodeError
from photo_tagger.video.decode import open_video
from photo_tagger.video.prepare import SheetSettings, prepare_video_for_agent


if TYPE_CHECKING:
    from pathlib import Path


def middle_frame_jpeg(path: Path, *, max_size: int) -> bytes:
    """
    Return a JPEG of the frame in the middle of *path*, its long side at most *max_size*.

    The keyframe before the middle, not the exact frame: a thumbnail must come fast, and one
    keyframe decodes alone. The first frames are often black or a lens cap, the middle rarely is.
    """
    with open_video(path) as reader:
        frame = reader.frame_at(reader.info.duration / 2, exact=False, tile_side=max_size)
        if frame is None:
            frame = reader.frame_at(0.0, exact=False, tile_side=max_size)
    if frame is None:
        msg = f"{path.name}: no frame of the video could be decoded"
        raise VideoDecodeError(msg)
    buffer = BytesIO()
    Image.fromarray(frame.rgb).save(buffer, format="JPEG", quality=DEFAULT_JPEG_QUALITY)
    return buffer.getvalue()


def sheet_jpeg(path: Path, *, max_size: int, frames: int = DEFAULT_VIDEO_FRAMES) -> bytes:
    """Return the contact sheet of *path* as a JPEG, its long side *max_size*."""
    settings = SheetSettings(max_frames=frames, sheet_size=max_size)
    return bytes(prepare_video_for_agent(path, settings).content.data)
