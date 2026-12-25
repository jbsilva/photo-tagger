# mypy: ignore-errors
"""Headless window tests: opening photos, and Back, Forward, and Up."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _jpeg,
    _open_grid,
    _patch_gui,
    _select,
    _stub_reads,
)

from photo_tagger import gui
from photo_tagger.errors import MetadataReadError
from photo_tagger.gui import review_controller
from photo_tagger.metadata import ImageContext


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_back_and_forward_walk_between_two_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back returns to the photo seen before this one, and Forward comes back to it."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001
    _select(window, window._tree.leaf_for(files["b.jpg"]))  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001
    assert window.review.current is window._items[str(files["a.jpg"])]  # noqa: SLF001

    window.review._go_forward()  # noqa: SLF001
    assert window.review.current is window._items[str(files["b.jpg"])]  # noqa: SLF001


def test_back_keeps_the_edits_typed_before_leaving(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stepping back commits the open photo's fields, like any other navigation."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001
    _select(window, window._tree.leaf_for(files["b.jpg"]))  # noqa: SLF001
    window._detail._hint.setText("the second frame")  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert window._items[str(files["b.jpg"])].hint == "the second frame"  # noqa: SLF001


def test_nav_arrows_are_disabled_until_there_is_somewhere_to_go(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both arrows start gray, Back arms on the second place, Forward only after a Back."""
    assert not window.review._back_button.isEnabled()  # noqa: SLF001
    assert not window.review._forward_button.isEnabled()  # noqa: SLF001

    files = _open_grid(window, tmp_path, monkeypatch)
    assert not window.review._back_button.isEnabled()  # noqa: SLF001 - the grid is the first place

    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001
    assert window.review._back_button.isEnabled()  # noqa: SLF001
    assert not window.review._forward_button.isEnabled()  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001
    assert window.review._forward_button.isEnabled()  # noqa: SLF001


def test_nav_arrows_name_their_target_and_the_crumb_says_where_you_are(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hints name the place they lead to, so the arrows are not two mystery buttons."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001

    assert tmp_path.name in window.review._back_button.toolTip()  # noqa: SLF001
    assert "a.jpg" in window.review._crumb.text()  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert "a.jpg" in window.review._forward_button.toolTip()  # noqa: SLF001
    assert window.review._crumb.text() == tmp_path.name  # noqa: SLF001


def test_back_skips_a_photo_that_left_the_list(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing a photo takes it out of the trail, so Back never opens a dead row."""
    files = _open_grid(window, tmp_path, monkeypatch, names=("a.jpg", "b.jpg", "c.jpg"))
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        _select(window, window._tree.leaf_for(files[name]))  # noqa: SLF001

    window.library.remove_items([str(files["b.jpg"])])
    window.review._go_back()  # noqa: SLF001

    assert window.review.current is window._items[str(files["a.jpg"])]  # noqa: SLF001


def test_removing_the_open_photo_leaves_back_pointing_at_it_no_more(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pane empties, and Back returns to the grid rather than the removed photo."""
    files = _open_grid(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(files["a.jpg"]))  # noqa: SLF001

    window.library.remove_items([str(files["a.jpg"])])
    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001

    window.review._go_back()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001


def test_back_on_an_empty_trail_does_nothing(window: gui.MainWindow) -> None:
    """The keyboard shortcut still fires when there is nothing behind; it must be a no-op."""
    window.review._go_back()  # noqa: SLF001
    window.review._go_forward()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001


def test_enclosing_folder_at_the_top_says_so(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The top folder has nothing above it in the list, and the status bar explains that."""
    _open_grid(window, tmp_path, monkeypatch)

    window.review._go_up()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_GRID  # noqa: SLF001 - stayed put
    assert window._status.text() != ""  # noqa: SLF001


def test_enclosing_folder_with_nothing_open_is_a_no_op(window: gui.MainWindow) -> None:
    """Nothing is open, so there is no enclosing folder to show."""
    window.review._go_up()  # noqa: SLF001

    assert window.review._right.currentIndex() == review_controller._PAGE_EMPTY  # noqa: SLF001


def test_go_menu_holds_the_navigation_actions(window: gui.MainWindow) -> None:
    """The three moves are in the menu bar, which is also what arms their shortcuts."""
    actions = [action for action in window._menus.go.actions() if not action.isSeparator()]  # noqa: SLF001
    assert actions == [
        window.review.back_action,
        window.review.forward_action,
        window.review.up_action,
    ]
    assert all(not action.shortcut().isEmpty() for action in actions)


def test_an_unreadable_photo_is_read_once_per_opening(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It stays unloaded, but the window does not read it again and again while it is open."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    reads: list[Path] = []

    def unreadable(path: Path, **_kwargs: object) -> ImageContext:
        reads.append(path)
        msg = "bad file"
        raise MetadataReadError(msg)

    _patch_gui(monkeypatch, "read_image_context", unreadable)
    _add_dir(window, {"a": img})

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert reads == [img]
    assert window._items[str(img)].metadata_unreadable  # noqa: SLF001
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001


@pytest.mark.parametrize("generated", [False, True], ids=["new", "generated"])
def test_an_unreadable_photo_keeps_its_follow_up_reads_open(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    generated: bool,
) -> None:
    """
    Empty answers from a file that could not be read must not count as read for good.

    A photo generated before it was opened passed for one with no title of its own, and a save that
    cleared the title then said it was gone.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def unreadable(_path: Path, **_kwargs: object) -> ImageContext:
        msg = "share gone"
        raise MetadataReadError(msg)

    _patch_gui(monkeypatch, "read_image_context", unreadable)
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    # Generating reads the existing metadata too, strictly, so the photo counts as loaded.
    item.loaded = generated

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert item.metadata_unreadable is not generated
    assert not item.caption_sources_read
    assert not item.field_sources_read
    assert not item.sources_read


def test_a_read_that_crashes_still_ends_the_reading_state(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ExifTool's own errors were caught: any other one left the photo reading for good."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def crash(_path: Path, **_kwargs: object) -> ImageContext:
        msg = "a bug"
        raise RuntimeError(msg)

    _patch_gui(monkeypatch, "read_image_context", crash)
    _add_dir(window, {"a": img})

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert not window._detail.reading  # noqa: SLF001
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001


def test_a_photo_still_opens_when_exiftool_cannot_start(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing ExifTool escaped the click as a traceback and left the pane on the last photo."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})

    def missing(_et: object) -> object:
        msg = "exiftool not found"
        raise FileNotFoundError(msg)

    _patch_gui(monkeypatch, "managed_helper", missing)
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    item = window._items[str(img)]  # noqa: SLF001
    assert item.metadata_unreadable
    assert "exiftool not found" in item.error
    assert window._detail._item is item  # noqa: SLF001
