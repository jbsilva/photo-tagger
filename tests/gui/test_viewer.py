# mypy: ignore-errors
"""Headless window tests: the preview and the full-screen viewer."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import _add_dir, _drain_viewer, _jpeg, _opened_viewers, _select, _stub_reads

from photo_tagger import gui


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_viewer_cache_holds_one_photo_at_a_time(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The viewer's decode is kept for the last photo only, so long sessions do not grow."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})

    opened = _opened_viewers(monkeypatch)
    for path in (a, b, b):
        _select(window, window._tree.leaf_for(path))  # noqa: SLF001
        window._detail.preview.clicked.emit()  # noqa: SLF001
        _drain_viewer(window)
        assert window._detail.preview._viewer_cache[0] == str(path)  # noqa: SLF001
    assert [title for title, _width in opened] == ["a.jpg", "b.jpg", "b.jpg"]

    # Removing the cached photo drops its pixmap with it.
    window.library.remove_items([str(b)])
    assert window._detail.preview._viewer_cache is None  # noqa: SLF001
