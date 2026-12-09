# mypy: ignore-errors
"""The Qt application and the window the GUI tests share."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _patch_gui,
)
from PySide6.QtWidgets import (
    QApplication,
    QMessageBox,
)

from photo_tagger import gui


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """One QApplication for the module (Qt allows only a single instance)."""
    return cast("QApplication", QApplication.instance() or QApplication([]))


@pytest.fixture(autouse=True)
def _cache_off_the_users_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep every test's cache writes inside tmp_path.

    The window falls back to ``~/.photo-tagger/cache.sqlite`` when the config names no cache file,
    so a test that starts a real run (``run_generation`` spawns a worker that opens the cache) wrote
    its stub answer into whatever the person running the suite had tagged. Six such rows had
    accumulated in one real cache since July, one per test session.
    """
    _patch_gui(monkeypatch, "DEFAULT_CACHE_FILE", tmp_path / "test-cache.sqlite")


@pytest.fixture
def window(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> Iterator[gui.MainWindow]:
    """Yield a fresh main window, closing it (and its thread) after each test."""
    win = gui.MainWindow()
    # Adding photos kicks off the background exiftool scan for the Tagged column; keep tests
    # deterministic (and exiftool-free) by driving the scan's _on_done directly where needed.
    monkeypatch.setattr(win._scan, "start", lambda: None)  # noqa: SLF001
    # The teardown close() below must never block on a real modal: most tests leave an unsaved
    # proposal behind on purpose and are not testing the close-confirmation dialog itself. Default
    # to "close anyway"; a test that specifically exercises the prompt overrides this again.
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_a, **_k: QMessageBox.StandardButton.Yes,
    )
    yield win
    win.close()
