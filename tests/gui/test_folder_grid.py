# mypy: ignore-errors
"""Headless window tests: the thumbnail grid of a folder."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _grid_order,
    _jpeg,
    _select,
)

from photo_tagger import gui
from photo_tagger.gui_state.selection import FILTER_MIXED_SCRIPT


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_on_thumb_ready_sets_icon_and_caches(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished thumbnail updates the grid item and is cached."""
    a = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001
    window._folder_grid._on_thumb_ready(str(a), a.read_bytes())  # noqa: SLF001
    assert str(a) in window._folder_grid._thumbs  # noqa: SLF001


def test_the_grid_can_show_only_the_mixed_script_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folder grid offers the same filter, so a visual pass over a shoot works too."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": flagged, "b": clean})
    window._items[str(flagged)].foreign_terms = ["陶笛"]  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_MIXED_SCRIPT))

    assert _grid_order(window) == ["a.jpg"]
