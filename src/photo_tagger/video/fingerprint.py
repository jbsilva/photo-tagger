"""
Fingerprint a video file cheaply, so a rerun finds its answer without decoding a frame.

A sheet's hash keys a video's answer, but the hash needs the sheet, and the sheet needs about 27
decoded frames: slow for hundreds of 4K clips on a NAS. The fingerprint reads the header and the
first and last 64 KB instead. Those hold the index (the moov atom) and the first and last media
data, so an edit to the file (a trim, a re-encode, a tool that rewrites the index) changes it.
"""

import hashlib
import os
lazy from pathlib import Path

from photo_tagger.video.decode import probe
from photo_tagger.video.prepare import SHEET_VERSION, SheetSettings


# How much of each end of the file goes into the hash.
EDGE_BYTES = 64 * 1024
_DIGEST_BYTES = 16


def video_fingerprint(path: Path, settings: SheetSettings) -> str:
    """
    Return the fingerprint of *path* as sampled with *settings*.

    The settings and the sheet version go in because they change the sheet. Raises what
    :func:`~photo_tagger.video.decode.probe` raises for a file that is not a readable video.
    """
    info = probe(path)
    with path.open("rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        head = fh.read(EDGE_BYTES)
        fh.seek(max(size - EDGE_BYTES, 0))
        tail = fh.read(EDGE_BYTES)
    digest = hashlib.blake2b(digest_size=_DIGEST_BYTES)
    # Named only for a mirrored video, so that every other one keeps its fingerprint, and with that
    # its cached answer.
    mirror = " mirrored" if info.mirrored else ""
    facts = (
        f"v{SHEET_VERSION}\0{size}\0{info.codec}\0{info.duration!r}"
        f"\0{info.width}x{info.height}\0{info.rotation}{mirror}"
        f"\0{settings.max_frames}\0{settings.sheet_size}\0{settings.jpeg_quality}"
        f"\0{settings.layout}\0"
    )
    digest.update(facts.encode())
    digest.update(head)
    digest.update(tail)
    return f"video-file:{digest.hexdigest()}"
