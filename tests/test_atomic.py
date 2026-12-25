"""Tests for the one atomic text write every report, state, and config file goes through."""

import errno
import os
import stat
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from photo_tagger.atomic import copy_with_metadata, discard_copy, write_text_atomic


def test_write_text_atomic_creates_parents_and_replaces_content(tmp_path: Path) -> None:
    """A fresh nested path works, and a second write replaces the first in full."""
    target = tmp_path / "reports" / "run.json"

    write_text_atomic(target, "first ü\n")
    write_text_atomic(target, "second\n")

    assert target.read_text(encoding="utf-8") == "second\n"
    assert [path.name for path in target.parent.iterdir()] == ["run.json"]


def test_write_text_atomic_closes_the_descriptor_when_fdopen_fails(tmp_path: Path) -> None:
    """A failed fdopen leaks no descriptor (Windows could not delete the temp file) and no file."""
    target = tmp_path / "output.json"
    real_close = os.close
    closed: list[int] = []

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    with (
        patch("photo_tagger.atomic.os.fdopen", side_effect=OSError("disk full")),
        patch("photo_tagger.atomic.os.close", side_effect=spy_close),
        pytest.raises(OSError, match="disk full"),
    ):
        write_text_atomic(target, "content")

    assert len(closed) == 1
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_write_text_atomic_keeps_the_old_file_when_the_rename_fails(tmp_path: Path) -> None:
    """A failure after the temp file was written removes it and leaves the old content."""
    target = tmp_path / "output.json"
    target.write_text("old", encoding="utf-8")

    with (
        patch("photo_tagger.atomic.Path.replace", side_effect=OSError("read-only filesystem")),
        patch("photo_tagger.atomic.os.close") as close,
        pytest.raises(OSError, match="read-only"),
    ):
        write_text_atomic(target, "new")

    close.assert_not_called()
    assert target.read_text(encoding="utf-8") == "old"
    assert [path.name for path in tmp_path.iterdir()] == ["output.json"]


def test_a_rename_held_up_on_windows_is_tried_again(tmp_path: Path) -> None:
    """A scanner holding the file a moment fails the first renames; a later one goes through."""
    target = tmp_path / "output.json"
    real_replace = Path.replace
    held = [PermissionError("in use"), PermissionError("in use")]

    def replace(self: Path, other: Path) -> Path:
        if held:
            raise held.pop()
        return real_replace(self, other)

    with (
        patch.object(sys, "platform", "win32"),
        patch("photo_tagger.atomic.Path.replace", replace),
        patch("photo_tagger.atomic.time.sleep") as sleep,
    ):
        write_text_atomic(target, "new")

    assert target.read_text(encoding="utf-8") == "new"
    assert sleep.call_count == len(["first", "second"])


def test_a_refused_rename_elsewhere_fails_at_once(tmp_path: Path) -> None:
    """Off Windows, a PermissionError is a real refusal: no waiting."""
    with (
        patch.object(sys, "platform", "linux"),
        patch("photo_tagger.atomic.Path.replace", side_effect=PermissionError("denied")),
        patch("photo_tagger.atomic.time.sleep") as sleep,
        pytest.raises(PermissionError),
    ):
        write_text_atomic(tmp_path / "output.json", "new")
    sleep.assert_not_called()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_copy_with_metadata_copies_bytes_and_times(tmp_path: Path, platform: str) -> None:
    """The backup holds the photo's bytes and keeps its modification time."""
    from photo_tagger.atomic import copy_with_metadata  # noqa: PLC0415

    source = tmp_path / "a.jpg"
    source.write_bytes(b"photo")
    os.utime(source, (1_000_000, 1_000_000))
    target = tmp_path / "a.jpg_original"
    if platform == "darwin" and sys.platform != "darwin":
        pytest.skip("the system copyfile is macOS only")

    with patch.object(sys, "platform", platform):
        copy_with_metadata(source, target)

    assert target.read_bytes() == b"photo"
    assert target.stat().st_mtime == pytest.approx(1_000_000)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_copy_with_metadata_never_writes_through_a_link(tmp_path: Path, platform: str) -> None:
    """A dangling symlink at the backup's name must not send the copy somewhere else."""
    from photo_tagger.atomic import copy_with_metadata  # noqa: PLC0415

    source = tmp_path / "a.jpg"
    source.write_bytes(b"photo")
    elsewhere = tmp_path / "elsewhere"
    target = tmp_path / "a.jpg_original"
    target.symlink_to(elsewhere)
    if platform == "darwin" and sys.platform != "darwin":
        pytest.skip("the system copyfile is macOS only")
    if sys.platform == "win32":
        pytest.skip("O_NOFOLLOW, which the POSIX copy relies on, is POSIX only")

    with patch.object(sys, "platform", platform), pytest.raises(OSError, match="exists"):
        copy_with_metadata(source, target)
    assert not elsewhere.exists()


def test_a_copy_that_fails_partway_leaves_no_file(tmp_path: Path) -> None:
    """A cut-off *_original would pass for a good backup, and undo would restore it."""
    from photo_tagger.atomic import copy_with_metadata  # noqa: PLC0415

    source = tmp_path / "a.jpg"
    source.write_bytes(b"photo")
    target = tmp_path / "a.jpg_original"

    def half(_src: object, dst: Any) -> None:  # noqa: ANN401 - shutil's file object.
        dst.write(b"ph")
        raise KeyboardInterrupt

    with (
        patch.object(sys, "platform", "linux"),
        patch("photo_tagger.atomic.shutil.copyfileobj", side_effect=half),
        pytest.raises(KeyboardInterrupt),
    ):
        copy_with_metadata(source, target)
    assert not target.exists()


def test_a_copy_whose_source_is_gone_leaves_the_file_already_at_the_target(
    tmp_path: Path,
) -> None:
    """The cleanup takes only a file this copy made, never an earlier backup at the name."""
    from photo_tagger.atomic import copy_with_metadata  # noqa: PLC0415

    target = tmp_path / "a.jpg_original"
    target.write_bytes(b"earlier backup")

    with patch.object(sys, "platform", "linux"), pytest.raises(FileNotFoundError):
        copy_with_metadata(tmp_path / "gone.jpg", target)
    assert target.read_bytes() == b"earlier backup"


def test_a_system_copy_beaten_to_the_target_leaves_the_other_file(tmp_path: Path) -> None:
    """
    Another process made the target between the existence check and the copy: it is not ours.

    copyfile refuses to replace it (EEXIST), and deleting the "partial copy" deleted that other
    process's backup.
    """
    source = tmp_path / "a.jpg"
    source.write_bytes(b"photo")
    target = tmp_path / "a.jpg_original"

    def beaten(_source: Path, destination: Path) -> None:
        destination.write_bytes(b"the other process's backup")
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))

    with (
        patch.object(sys, "platform", "darwin"),
        patch("photo_tagger.atomic._system_copy", beaten),
        pytest.raises(FileExistsError),
    ):
        copy_with_metadata(source, target)
    assert target.read_bytes() == b"the other process's backup"


@pytest.mark.skipif(sys.platform != "darwin", reason="the system copyfile is macOS only")
def test_a_failed_system_copy_leaves_no_file_and_spares_one_that_was_there(tmp_path: Path) -> None:
    """Copyfile reports a missing source like any failure; only a new target is its own."""
    from photo_tagger.atomic import copy_with_metadata  # noqa: PLC0415

    target = tmp_path / "a.jpg_original"
    target.write_bytes(b"earlier backup")
    with pytest.raises(OSError, match=r"gone\.jpg"):
        copy_with_metadata(tmp_path / "gone.jpg", target)
    assert target.read_bytes() == b"earlier backup"

    fresh = tmp_path / "b.jpg_original"
    source = tmp_path / "b.jpg"
    source.write_bytes(b"photo")

    def cut_off(_source: bytes, destination: bytes, *_args: object) -> int:
        Path(os.fsdecode(destination)).write_bytes(b"ph")  # what a full disk leaves
        return -1

    with (
        patch("photo_tagger.atomic._copyfile", return_value=cut_off),
        pytest.raises(OSError, match=r"b\.jpg"),
    ):
        copy_with_metadata(source, fresh)
    assert not fresh.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX file modes")
def test_write_text_atomic_keeps_the_mode_of_the_file_it_replaces(tmp_path: Path) -> None:
    """A config file made private stayed private only until the first save."""
    target = tmp_path / "config.toml"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o640)

    write_text_atomic(target, "new")

    assert target.read_text(encoding="utf-8") == "new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640  # noqa: PLR2004 - the mode set above


def test_write_text_atomic_writes_through_a_link_only_when_asked(tmp_path: Path) -> None:
    """A config file linked from a dotfiles repository stays linked; other files replace links."""
    real = tmp_path / "dotfiles" / "config.toml"
    real.parent.mkdir()
    real.write_text("old", encoding="utf-8")
    link = tmp_path / "config.toml"
    link.symlink_to(real)

    write_text_atomic(link, "through", follow_symlink=True)
    assert link.is_symlink()
    assert real.read_text(encoding="utf-8") == "through"

    write_text_atomic(link, "replaced")
    assert not link.is_symlink()
    assert real.read_text(encoding="utf-8") == "through"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX file modes")
def test_a_replaced_link_keeps_the_new_file_private(tmp_path: Path) -> None:
    """The mode came from the link's target, a file that is not the one being written."""
    shared = tmp_path / "shared.txt"
    shared.write_text("x", encoding="utf-8")
    shared.chmod(0o644)
    link = tmp_path / "summary.json"
    link.symlink_to(shared)

    write_text_atomic(link, "new")

    assert stat.S_IMODE(link.stat().st_mode) == 0o600  # noqa: PLR2004 - mkstemp's mode


def test_a_link_loop_fails_instead_of_turning_into_a_file(tmp_path: Path) -> None:
    """Realpath without strictness returned the loop, and the write replaced it."""
    loop = tmp_path / "config.toml"
    loop.symlink_to(loop)
    with pytest.raises(OSError):  # noqa: PT011 - the loop error's class depends on the platform
        write_text_atomic(loop, "x", follow_symlink=True)
    assert loop.is_symlink()


def test_a_failed_write_removes_its_temp_file_where_chmod_fails(tmp_path: Path) -> None:
    """FAT and SMB refuse the chmod, and the unlink after it in the same block never ran."""
    target = tmp_path / "output.json"

    with (
        patch("photo_tagger.atomic.Path.replace", side_effect=OSError("read-only filesystem")),
        patch("photo_tagger.atomic.Path.chmod", side_effect=OSError("not supported")),
        pytest.raises(OSError, match="read-only"),
    ):
        write_text_atomic(target, "new")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="O_NOFOLLOW is POSIX only")
def test_copy_back_in_place_never_writes_or_reads_through_a_link(tmp_path: Path) -> None:
    """A symlink swapped in after undo's own check must not take the restore elsewhere."""
    from photo_tagger.atomic import copy_back_in_place  # noqa: PLC0415

    real = tmp_path / "real.jpg"
    real.write_bytes(b"original")
    backup = tmp_path / "real.jpg_original"
    backup.write_bytes(b"backup")
    link = tmp_path / "link.jpg"
    link.symlink_to(real)
    backup_link = tmp_path / "link.jpg_original"
    backup_link.symlink_to(backup)

    with pytest.raises(OSError, match="symbolic links"):
        copy_back_in_place(backup, link)
    with pytest.raises(OSError, match="symbolic links"):
        copy_back_in_place(backup_link, real)
    assert real.read_bytes() == b"original"


def test_a_delete_held_up_on_windows_is_tried_again(tmp_path: Path) -> None:
    """Undo restored the photo, then said it failed when a scanner held the backup a moment."""
    from photo_tagger.atomic import unlink_when_free  # noqa: PLC0415

    backup = tmp_path / "a.jpg_original"
    backup.write_bytes(b"x")
    real_unlink = Path.unlink
    held = [PermissionError("in use")]

    def unlink(self: Path, *, missing_ok: bool = False) -> None:
        if held:
            raise held.pop()
        real_unlink(self, missing_ok=missing_ok)

    with (
        patch.object(sys, "platform", "win32"),
        patch("photo_tagger.atomic.Path.unlink", unlink),
        patch("photo_tagger.atomic.time.sleep"),
    ):
        unlink_when_free(backup)

    assert not backup.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="a folder's permissions are POSIX only")
def test_a_copy_that_cannot_be_deleted_does_not_hide_the_first_failure(tmp_path: Path) -> None:
    """The cleanup runs while another error is on its way up, so it only says that it failed."""
    folder = tmp_path / "locked"
    folder.mkdir()
    copy = folder / "a.jpg_original"
    copy.write_bytes(b"x")
    folder.chmod(0o500)
    try:
        assert not discard_copy(copy)
    finally:
        folder.chmod(0o700)

    assert discard_copy(copy)
    assert discard_copy(copy)  # gone already is gone
