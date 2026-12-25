"""Tests for the files the window lists: dropped paths, file types, and the reveal command."""

from pathlib import Path
from unittest.mock import patch

import pytest

from photo_tagger.gui_state.files import (
    DEFAULT_GUI_EXTENSIONS,
    expand_inputs,
    file_dialog_name_filters,
    file_type_label,
    new_paths,
    reveal_command,
    reveal_label,
)
from photo_tagger.gui_state.items import PhotoItem


def test_expand_inputs_walks_folders_and_keeps_files(tmp_path: Path) -> None:
    """Directories are extension-filtered and recursed; explicit files pass through."""
    (tmp_path / "a.jpg").write_text("x")
    (tmp_path / "b.cr3").write_text("x")
    (tmp_path / "skip.txt").write_text("x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.jpg").write_text("x")

    flat = expand_inputs([tmp_path], "jpg", recursive=False)
    assert flat == [(tmp_path / "a.jpg").resolve()]

    deep = expand_inputs([tmp_path], "jpg,cr3", recursive=True)
    assert set(deep) == {
        (tmp_path / "a.jpg").resolve(),
        (tmp_path / "b.cr3").resolve(),
        (sub / "c.jpg").resolve(),
    }


def test_dropped_files_go_through_the_extension_filter(tmp_path: Path) -> None:
    """A sidecar or a document dropped with the photos joined the list as a photo."""
    names = ["a.JPG", "a.xmp", "notes.txt"]
    for name in names:
        (tmp_path / name).write_text("x")
    dropped = [tmp_path / name for name in names]
    assert expand_inputs(dropped, "jpg,xmp", recursive=False) == [(tmp_path / "a.JPG").resolve()]


def test_files_picked_in_the_dialog_keep_any_type_but_a_sidecar(tmp_path: Path) -> None:
    """The dialog offers every RAW format and All files; filtering its picks dropped them."""
    names = ["a.cr2", "a.xmp"]
    for name in names:
        (tmp_path / name).write_text("x")
    picked = [tmp_path / name for name in names]
    kept = expand_inputs(picked, "jpg", recursive=False, filter_files=False)
    assert kept == [(tmp_path / "a.cr2").resolve()]


@pytest.mark.parametrize("types", ["", "xmp"])
def test_files_picked_in_the_dialog_stay_with_no_file_types(tmp_path: Path, types: str) -> None:
    """
    A blank File types box made Add Photos...

    add nothing; it still walks no folder.
    """
    (tmp_path / "a.cr2").write_text("x")
    (tmp_path / "a.xmp").write_text("x")
    picked = [tmp_path / "a.cr2", tmp_path / "a.xmp", tmp_path]
    kept = expand_inputs(picked, types, recursive=False, filter_files=False)
    assert kept == [(tmp_path / "a.cr2").resolve()]


def test_expand_inputs_empty_extensions_yields_nothing(tmp_path: Path) -> None:
    """A blank extension string returns no files rather than raising."""
    (tmp_path / "a.jpg").write_text("x")
    assert expand_inputs([tmp_path], "  ", recursive=False) == []


def test_new_paths_filters_already_present() -> None:
    """Only paths not already tracked are returned, in order, de-duplicated."""
    existing = [Path("/a.jpg"), Path("/b.jpg")]
    found = [Path("/b.jpg"), Path("/c.jpg"), Path("/c.jpg"), Path("/d.jpg")]
    assert new_paths(existing, found) == [Path("/c.jpg"), Path("/d.jpg")]


def test_default_gui_extensions_includes_jpg_and_jpeg() -> None:
    """The broad default lists jpg and jpeg separately (matching is not variant-aware)."""
    exts = DEFAULT_GUI_EXTENSIONS.split(",")
    assert "jpg" in exts
    assert "jpeg" in exts


def test_reveal_command_per_platform(tmp_path: Path) -> None:
    """MacOS and Windows get a reveal argv; Linux falls back to opening the folder (None)."""
    photo = tmp_path / "a.jpg"
    with patch("photo_tagger.programs.shutil.which", lambda name, **_kwargs: f"/bin/{name}"):
        assert reveal_command(photo, "darwin") == ["/bin/open", "-R", "--", str(photo)]
        assert reveal_command(photo, "win32") == ["/bin/explorer", f"/select,{photo}"]
        assert reveal_command(photo, "linux") is None


def test_reveal_command_is_none_when_the_browser_is_not_on_path(tmp_path: Path) -> None:
    """
    The browser is resolved here, so the caller opens the folder instead of failing to spawn.

    Leaving the lookup to the OS is also how the current working directory (whichever folder the
    user last opened photos from) gets searched before PATH on Windows.
    """
    with patch("photo_tagger.programs.shutil.which", return_value=None):
        assert reveal_command(tmp_path / "a.jpg", "darwin") is None


def test_reveal_label_names_the_platform_browser() -> None:
    """The context-menu label matches each platform's file browser name."""
    assert reveal_label("darwin") == "Reveal in Finder"
    assert reveal_label("win32") == "Show in Explorer"
    assert reveal_label("linux") == "Show in File Manager"


def test_file_type_label_flags_a_sidecar_without_a_look_at_the_disk(tmp_path: Path) -> None:
    """The list and the grid ask for each photo on every paint, over a network share too."""
    photo = tmp_path / "IMG_0001.CR3"
    (tmp_path / "IMG_0001.xmp").write_text("<x/>", encoding="utf-8")
    assert file_type_label(PhotoItem(path=photo)) == "cr3"
    assert file_type_label(PhotoItem(path=photo, has_sidecar=True)) == "cr3+xmp"


def test_file_dialog_name_filters_puts_configured_types_first() -> None:
    """The default filter is the user's configured types, sorted, deduped, and lowercased."""
    filters = file_dialog_name_filters("jpg, cr3 ,JPG")
    assert filters[0] == "Your file types (*.cr3 *.jpg)"
    assert filters[1].startswith("All known image formats (*.arw ")
    assert "JPEG (*.jpg *.jpeg)" in filters
    assert "Camera Raw (*.arw *.cr2 *.cr3 *.dng *.nef *.orf *.raf *.rw2)" in filters
    assert filters[-1] == "All files (*)"


def test_file_dialog_name_filters_without_configured_types_still_offers_known_formats() -> None:
    """With no parseable extensions, the known-format hints and 'All files' remain."""
    filters = file_dialog_name_filters("  ,, ")
    assert filters[0].startswith("All known image formats (")
    assert "PNG (*.png)" in filters
    assert filters[-1] == "All files (*)"
