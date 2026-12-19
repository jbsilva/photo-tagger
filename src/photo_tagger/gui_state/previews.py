"""The picture the window shows of a file: a photo's own pixels, or a video's frames."""

from typing import TYPE_CHECKING

from photo_tagger.config import is_video
from photo_tagger.image_io import prepare_image_for_agent


if TYPE_CHECKING:
    from pathlib import Path


def preview_jpeg(path: Path, *, max_size: int, sheet_frames: int | None = None) -> bytes:
    """
    Return a JPEG of *path*, its long side at most *max_size*.

    A video shows its middle frame in a thumbnail, and with *sheet_frames* (the detail pane and the
    viewer) its contact sheet of at most that many frames: the sheet is what the model is asked
    about, so it takes the run's [video] video_frames. Raises what the decoders raise; each caller
    has its own placeholder.
    """
    if not is_video(path):
        return bytes(prepare_image_for_agent(path, max_size=max_size).data)
    # Here, not at the top: a window without videos never loads the video modules.
    from photo_tagger.video.preview import middle_frame_jpeg, sheet_jpeg  # noqa: PLC0415

    if sheet_frames is not None:
        return sheet_jpeg(path, max_size=max_size, frames=sheet_frames)
    return middle_frame_jpeg(path, max_size=max_size)
