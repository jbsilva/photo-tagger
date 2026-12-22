"""
Lay out the chosen frames as one contact sheet and encode it as a JPEG.

One image per video works with every backend and costs one model call. The grid is as square as the
frame count allows, so a 3x3 sheet has the shape of the video itself, landscape or portrait. Thin
gray gutters keep the model from reading the tiles as one scene. No text goes on the sheet: words in
the image leak into the keywords, so the prompt says the order and the duration instead.
"""

import math
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image


if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np


# The gutter is this share of the sheet's long side: 8 px on a 1536 px sheet, never under 2 px.
_GUTTER_SHARE = 1 / 192
_MIN_GUTTER = 2
_GUTTER_GRAY = (128, 128, 128)


@dataclass(frozen=True, slots=True)
class SheetLayout:
    """Where the tiles go: the grid, each tile's size, and the gutter between and around them."""

    columns: int
    rows: int
    tile_width: int
    tile_height: int
    gutter: int

    @property
    def size(self) -> tuple[int, int]:
        """The sheet's width and height in pixels."""
        width = self.columns * self.tile_width + (self.columns + 1) * self.gutter
        height = self.rows * self.tile_height + (self.rows + 1) * self.gutter
        return width, height

    @property
    def tile_side(self) -> int:
        """The long side of a tile, the size the decoder scales each frame to."""
        return max(self.tile_width, self.tile_height)


def grid(count: int) -> tuple[int, int]:
    """
    Return the columns and rows for *count* tiles: 1, 2x1, 2x2, 3x2, 3x3, and on.

    Columns first, so two frames sit side by side and the grid only grows a row when it must.
    """
    columns = math.ceil(math.sqrt(count))
    return columns, math.ceil(count / columns)


def plan_layout(count: int, frame_size: tuple[int, int], sheet_size: int) -> SheetLayout:
    """Fit *count* tiles of the video's shape (*frame_size*, upright) into *sheet_size* pixels."""
    columns, rows = grid(count)
    gutter = max(_MIN_GUTTER, round(sheet_size * _GUTTER_SHARE))
    frame_width, frame_height = frame_size
    aspect = frame_width / frame_height
    by_width = (sheet_size - (columns + 1) * gutter) / columns
    room_height = (sheet_size - (rows + 1) * gutter) / rows
    tile_width = max(1, math.floor(min(by_width, room_height * aspect)))
    # Capped by the room: rounding can add a pixel, and an extreme pixel aspect ratio (1 by 100000)
    # would make a tile far taller than the sheet, which Pillow refuses or runs out of memory on.
    tile_height = max(1, min(round(tile_width / aspect), math.floor(room_height)))
    return SheetLayout(columns, rows, tile_width, tile_height, gutter)


def compose(tiles: Sequence[np.ndarray], layout: SheetLayout, quality: int) -> bytes:
    """
    Paste *tiles* (RGB arrays, in time order) row by row and return the sheet's JPEG bytes.

    The same tiles give the same bytes: no timestamp or other run state enters the file, so the
    hash of the sheet can key the cache.
    """
    sheet = Image.new("RGB", layout.size, _GUTTER_GRAY)
    for index, pixels in enumerate(tiles):
        row, column = divmod(index, layout.columns)
        tile = Image.fromarray(pixels)
        if tile.size != (layout.tile_width, layout.tile_height):
            tile = tile.resize((layout.tile_width, layout.tile_height), Image.Resampling.LANCZOS)
        left = layout.gutter + column * (layout.tile_width + layout.gutter)
        top = layout.gutter + row * (layout.tile_height + layout.gutter)
        sheet.paste(tile, (left, top))
    return _jpeg(sheet, quality)


def encode_frame(pixels: np.ndarray, quality: int) -> bytes:
    """Return one frame (an RGB array) as JPEG bytes, for the layout that sends frames apart."""
    return _jpeg(Image.fromarray(pixels), quality)


def _jpeg(image: Image.Image, quality: int) -> bytes:
    """Encode *image* as a JPEG; the same pixels give the same bytes."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
