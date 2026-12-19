"""
Score a small grayscale frame: is it sharp, is it exposed, and what does it look like.

Pure numpy, no decoder: the frame selection compares candidates by these numbers, and the tests
build their frames by hand.
"""

import numpy as np


# A mean below this is a black frame (a fade, a lens cap); above the other, a blown-out one.
DARK_MEAN = 18.0
BRIGHT_MEAN = 237.0
# More than this share of pixels at the ends of the range, and the frame shows little but clipping.
MAX_CLIPPED_SHARE = 0.85
_CLIP_LOW, _CLIP_HIGH = 8, 247
# Below this spread the frame is one flat color (a title card, a black screen): nothing to tag.
MIN_SPREAD = 4.0

# The Laplacian's kernel is 3x3, so a smaller frame has no inner pixel.
_KERNEL = 3
# dHash compares each of 8 rows of 9 samples with its right neighbor: 64 bits.
_HASH_ROWS, _HASH_COLS = 8, 9


def sharpness(gray: np.ndarray) -> float:
    """
    Return the variance of the Laplacian: high when edges are crisp, low under blur.

    The four-neighbor Laplacian by array slicing, so no image library is needed.
    """
    image = gray.astype(np.float32)
    if min(image.shape) < _KERNEL:
        return 0.0
    laplacian = (
        image[:-2, 1:-1] + image[2:, 1:-1] + image[1:-1, :-2] + image[1:-1, 2:]
    ) - 4.0 * image[1:-1, 1:-1]
    return float(laplacian.var())


def is_exposed(gray: np.ndarray) -> bool:
    """Say whether a frame shows something: not black, not blown out, not one flat color."""
    mean = float(gray.mean())
    if not DARK_MEAN <= mean <= BRIGHT_MEAN:
        return False
    if float(gray.std()) < MIN_SPREAD:
        return False
    clipped = int(np.count_nonzero((gray <= _CLIP_LOW) | (gray >= _CLIP_HIGH)))
    return clipped / gray.size <= MAX_CLIPPED_SHARE


def dhash(gray: np.ndarray) -> int:
    """
    Return a 64-bit difference hash: near-identical frames get hashes a few bits apart.

    The frame shrinks to 9x8 by averaging blocks, and each bit says whether a sample is brighter
    than its right neighbor.
    """
    small = _block_mean(gray.astype(np.float32), _HASH_ROWS, _HASH_COLS)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << index for index, bit in enumerate(bits) if bit))


def hamming(first: int, second: int) -> int:
    """Return how many bits two hashes differ in."""
    return (first ^ second).bit_count()


def _block_mean(image: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Shrink *image* to *rows* x *cols* by averaging the block under each output pixel."""
    height, width = image.shape
    row_edges = np.linspace(0, height, rows + 1).astype(int)
    col_edges = np.linspace(0, width, cols + 1).astype(int)
    out = np.empty((rows, cols), dtype=np.float32)
    for row in range(rows):
        top, bottom = row_edges[row], max(row_edges[row + 1], row_edges[row] + 1)
        for col in range(cols):
            left, right = col_edges[col], max(col_edges[col + 1], col_edges[col] + 1)
            out[row, col] = image[top:bottom, left:right].mean()
    return out
