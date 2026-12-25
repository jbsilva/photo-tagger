"""
File writes that keep what readers and users rely on.

A text file is written so that readers see either the old content or the new, never half of it. A
photo is copied, or copied back, without losing what the file system keeps beside its bytes.
"""

import contextlib
import ctypes
import errno as errno_module
import functools
import os
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import cast
lazy from collections.abc import Callable

from loguru import logger


# macOS copyfile(3) flags: ACLs, POSIX stat, extended attributes, and data, cloned on APFS when it
# can be. Extended attributes hold Finder tags, which shutil.copy2 drops on macOS.
_COPYFILE_ALL = 0xF
_COPYFILE_CLONE = 1 << 24
# Fail when the target exists rather than write over it, or through a symlink that stands there.
_COPYFILE_EXCL = 1 << 17


@functools.cache
def _copyfile() -> Callable[[bytes, bytes, None, int], int]:
    """Load macOS ``copyfile(3)`` once, typed, so a pointer is never passed as a 32-bit int."""
    function = ctypes.CDLL("libSystem.B.dylib", use_errno=True).copyfile
    function.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32)
    function.restype = ctypes.c_int
    return cast("Callable[[bytes, bytes, None, int], int]", function)


def write_text_atomic(
    target: Path,
    text: str,
    *,
    follow_symlink: bool = False,
    errors: str = "strict",
) -> None:
    """
    Write *text* to *target* through a temp file in the same folder, then rename it into place.

    A crash or a full disk mid-write leaves the old file intact. The rename is atomic only on one
    filesystem, which is why the temp file sits next to the target. ``mkstemp`` picks an
    unpredictable name and opens it with ``O_EXCL``, so a symlink planted in a shared folder cannot
    redirect the write. Missing parent folders are created.

    An existing file keeps its permissions: a config file made private (0600) stayed private only
    until the first save. With *follow_symlink*, a symlink at *target* is written through, so a
    config file kept in a dotfiles repository and linked into place stays linked; without it, the
    link is replaced, which suits a file in a folder someone else could write to.

    *errors* is what :func:`open` does with text that UTF-8 cannot hold.
    """
    if follow_symlink and target.is_symlink():
        # Strict about loops: a link that points at itself must fail, not be replaced by a file.
        target = Path(os.path.realpath(target, strict=os.path.ALLOW_MISSING))
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = _mode_to_keep(target)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors=errors) as handle:
            fd = -1  # fdopen owns the descriptor now and closes it with the with-block.
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            tmp_path.chmod(mode)
        _replace(tmp_path, target)
    except BaseException:
        if fd != -1:
            # fdopen itself failed, so the raw descriptor is still open. Close it before the
            # unlink: Windows refuses to delete a file that still has an open handle.
            with contextlib.suppress(OSError):
                os.close(fd)
        discard_copy(tmp_path)
        raise


# A virus scanner or a search indexer on Windows opens a new file for a moment, and a rename over
# it (or a delete of it) fails with PermissionError until it lets go. About a second in all.
_HELD_ATTEMPTS = 5
_HELD_PAUSE_SECONDS = 0.1


def _while_held(action: Callable[[], object]) -> None:
    """Run *action*, retrying a while on Windows when another program holds its file."""
    for attempt in range(1, _HELD_ATTEMPTS + 1):
        try:
            action()
        except PermissionError:
            if sys.platform != "win32" or attempt == _HELD_ATTEMPTS:
                raise
            time.sleep(_HELD_PAUSE_SECONDS * attempt)
        else:
            return


def _replace(source: Path, target: Path) -> None:
    """Rename *source* over *target*, waiting out a program that holds it on Windows."""
    _while_held(lambda: source.replace(target))


def unlink_when_free(path: Path) -> None:
    """Delete *path*, waiting out a program that holds it on Windows (a scanner, an indexer)."""
    _while_held(path.unlink)


def _mode_to_keep(target: Path) -> int | None:
    """
    Return the permission bits of the regular file at *target*, or None for none.

    A symlink being replaced, or a missing file, keeps mkstemp's 0600: the mode of a link's target
    belongs to that file. Set-ID and sticky bits are never carried to a new file.
    """
    try:
        info = target.lstat()
    except OSError:
        return None
    return stat.S_IMODE(info.st_mode) & 0o777 if stat.S_ISREG(info.st_mode) else None


def copy_with_metadata(source: Path, target: Path) -> None:
    """
    Copy *source* to the new file *target*, with its times, permissions, and extended attributes.

    On macOS this is the system copyfile, which keeps Finder tags (an extended attribute) and clones
    on APFS, so a backup of a large RAW costs no space until one side changes. Elsewhere
    ``shutil.copystat`` copies extended attributes where the system has them.

    A copy that fails partway (a full disk, a Ctrl-C, a share that refuses the permissions) is
    deleted: a cut-off ``*_original`` would pass for a good backup, and undo would restore it over
    the photo. A file that was at *target* before the call is never touched.
    """
    if sys.platform == "darwin":
        # copyfile reports a missing source and an existing target alike, as a failure; only a
        # target that was not there before can be this call's own.
        existed = os.path.lexists(target)
        try:
            _system_copy(source, target)
        except FileExistsError:
            # Another process made the target after the check: copyfile left it alone, and so
            # must this.
            raise
        except BaseException:
            if not existed:
                discard_copy(target)
            raise
        return
    # Exclusive in the open itself ("x" is O_CREAT | O_EXCL, which also refuses a symlink): a check
    # first left a moment in which a symlink planted at the target's name took the copy elsewhere.
    with source.open("rb") as src:
        dst = target.open("xb")
        try:
            with dst:
                shutil.copyfileobj(src, dst)
            shutil.copystat(source, target)
        except BaseException:
            discard_copy(target)
            raise


def _system_copy(source: Path, target: Path) -> None:
    """Copy with macOS's copyfile: data, metadata, and a clone on APFS, never over a file."""
    flags = _COPYFILE_ALL | _COPYFILE_CLONE | _COPYFILE_EXCL
    if _copyfile()(os.fsencode(source), os.fsencode(target), None, flags) != 0:
        errno = ctypes.get_errno()
        # Name both: the failure can be either side (a full disk, a folder not writable).
        raise OSError(errno, os.strerror(errno), str(source), None, str(target))


# The macOS file flags that refuse a delete: the Finder's lock, and append-only.
_LOCK_FLAGS = stat.UF_IMMUTABLE | stat.UF_APPEND


def discard_copy(copy: Path) -> bool:
    """
    Delete *copy*, a file that photo-tagger itself made, and say whether it is gone.

    A copy takes over the lock of the photo it was made from: the Finder's on macOS, the read-only
    attribute on Windows. Neither lets it be deleted, so both go first. That is only right for a
    file of our own, never for the user's photo.

    A failure is logged, not raised: it must not hide the one that made the copy useless.
    """
    # One block each: a file system without flags or permission bits (FAT, SMB) fails these, and
    # the delete must still run.
    if sys.platform == "darwin":
        with contextlib.suppress(OSError):
            os.chflags(copy, copy.lstat().st_flags & ~_LOCK_FLAGS, follow_symlinks=False)
    with contextlib.suppress(OSError):
        copy.chmod(stat.S_IREAD | stat.S_IWRITE)
    try:
        unlink_when_free(copy)
    except FileNotFoundError:
        return True
    except OSError as exc:
        logger.warning("copy_not_deleted", file=str(copy), error=str(exc))
        return False
    return True


def _open_no_follow(path: str, flags: int) -> int:
    """Open *path* as ``open()``'s opener would, refusing a symlink as the last component."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))


def copy_back_in_place(backup: Path, target: Path) -> None:
    """
    Put *backup*'s bytes and times back into *target* without replacing the file.

    Writing into the file that is there keeps its inode, so a symlink still points at it, hard links
    still share it, and its Finder tags and creation date stay. Renaming the backup over it lost all
    of those. Undo refuses a symlinked target before it gets here; neither file is opened through a
    symlink either, so one swapped in after that check cannot take the bytes elsewhere.
    """
    with (
        open(backup, "rb", opener=_open_no_follow) as src,
        open(target, "r+b", opener=_open_no_follow) as dst,
    ):
        if not stat.S_ISREG(os.fstat(dst.fileno()).st_mode):
            raise OSError(errno_module.EINVAL, "not a regular file", str(target))
        shutil.copyfileobj(src, dst)
        dst.truncate()
        dst.flush()
        os.fsync(dst.fileno())
        times = os.fstat(src.fileno())
    # Only a file's owner may set its times. On a share where the group may write the photo, the
    # bytes are back by now, and failing here made every later undo of it fail too.
    with contextlib.suppress(PermissionError):
        os.utime(target, ns=(times.st_atime_ns, times.st_mtime_ns))
