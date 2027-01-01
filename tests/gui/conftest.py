# mypy: ignore-errors
"""The Qt application and the window the GUI tests share."""

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _patch_gui,
    _set_aside_leftover_threads,
)
from PySide6.QtWidgets import (
    QApplication,
    QMessageBox,
)

from photo_tagger import gui


# Longer than a gated test worker takes to end once its gate opens; only a leak waits this long.
_LEFTOVER_THREAD_TIMEOUT_MS = 5_000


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


@pytest.fixture(autouse=True)
def _never_end_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Fail a test that reaches the app's hard exit.

    ``gui.launch`` ends the process with ``os._exit`` when a detached thread outlives it. In a test
    that is the pytest process: the run stopped partway with status 0, which CI took for a pass.
    """

    def refuse(code: int) -> None:
        pytest.fail(f"os._exit({code}) would end the whole pytest run")

    monkeypatch.setattr(os, "_exit", refuse)


@pytest.fixture(autouse=True)
def _no_thread_left_behind() -> Iterator[None]:
    """Fail the test that leaves a detached thread running, by name."""
    yield
    leftover = _set_aside_leftover_threads(_LEFTOVER_THREAD_TIMEOUT_MS)
    assert not leftover, "the test left a detached thread"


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


@pytest.fixture
def wait_until(qapp: QApplication) -> Callable[[Callable[[], bool]], None]:
    """Return a wait that runs the event loop until a condition holds, for at most 5 seconds."""

    def wait(condition: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 5.0
        while not condition():
            assert time.monotonic() < deadline, "the condition never held"
            qapp.processEvents()
            time.sleep(0.005)

    return wait
