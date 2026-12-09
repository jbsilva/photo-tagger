"""Write a text file so that readers see either the old content or the new, never half of it."""

import contextlib
import os
import tempfile
from pathlib import Path


def write_text_atomic(target: Path, text: str) -> None:
    """
    Write *text* to *target* through a temp file in the same folder, then rename it into place.

    A crash or a full disk mid-write leaves the old file intact. The rename is atomic only on one
    filesystem, which is why the temp file sits next to the target. ``mkstemp`` picks an
    unpredictable name and opens it with ``O_EXCL``, so a symlink planted in a shared folder cannot
    redirect the write. Missing parent folders are created.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1  # fdopen owns the descriptor now and closes it with the with-block.
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(target)
    except BaseException:
        if fd != -1:
            # fdopen itself failed, so the raw descriptor is still open. Close it before the
            # unlink: Windows refuses to delete a file that still has an open handle.
            with contextlib.suppress(OSError):
                os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
