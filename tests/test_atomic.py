"""Tests for the one atomic text write every report, state, and config file goes through."""

import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from photo_tagger.atomic import write_text_atomic


if TYPE_CHECKING:
    from pathlib import Path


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


def test_a_link_loop_fails_instead_of_turning_into_a_file(tmp_path: Path) -> None:
    """Realpath without strictness returned the loop, and the write replaced it."""
    loop = tmp_path / "config.toml"
    loop.symlink_to(loop)
    with pytest.raises(OSError):  # noqa: PT011 - the loop error's class depends on the platform
        write_text_atomic(loop, "x", follow_symlink=True)
    assert loop.is_symlink()
