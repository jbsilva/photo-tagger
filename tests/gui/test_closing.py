# mypy: ignore-errors
"""Headless window tests: the questions before unsaved work is dropped."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _jpeg,
)
from PySide6.QtWidgets import QMessageBox

from photo_tagger import gui
from photo_tagger.gui_state.items import (
    READY,
    SAVED,
    ProposalSnapshot,
)


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


@pytest.mark.parametrize("answer", [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
def test_remove_and_clear_ask_before_dropping_unsaved_work(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: QMessageBox.StandardButton,
) -> None:
    """Closing asked about unsaved edits, but Remove and Clear List dropped them silently."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        return answer

    monkeypatch.setattr(QMessageBox, "question", question)
    window.library.remove_items([str(b)])
    assert asked == []
    window.library.clear()
    assert len(asked) == 1
    assert "1 photo has" in asked[0]
    kept = answer == QMessageBox.StandardButton.No
    assert (str(a) in window._items) is kept  # noqa: SLF001


@pytest.mark.parametrize("action", ["remove", "clear"])
def test_remove_and_clear_stop_when_a_run_starts_during_the_question(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """The discard question is modal; a run that starts meanwhile must not lose its photos."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001

    def question(*_a: object) -> object:
        window.runs._pending_pass = "failed"  # noqa: SLF001 - any busy phase will do
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    if action == "remove":
        window.library.remove_items([str(a)])
    else:
        window.library.clear()

    assert str(a) in window._items  # noqa: SLF001
    assert "Cancel the run in flight" in window._status.text()  # noqa: SLF001
    window.runs._pending_pass = None  # noqa: SLF001


@pytest.mark.parametrize("action", ["remove", "clear"])
def test_remove_and_clear_ask_again_about_work_done_during_the_question(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """A short watch batch can start and end behind the question, which did not count its photo."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([a, b] if action == "remove" else [a], picked=True)
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        if len(asked) > 1:
            return QMessageBox.StandardButton.No
        window.library.add_inputs([b], picked=True)  # the watch adds what it finds
        window._items[str(b)].proposal = ProposalSnapshot()  # noqa: SLF001
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    if action == "remove":
        window.library.remove_items([str(a), str(b)])
    else:
        window.library.clear()

    assert ["1 photo has" in asked[0], "2 photos have" in asked[-1]] == [True, True]
    assert set(window._items) == {str(a), str(b)}  # noqa: SLF001


def test_remove_asks_again_about_a_photo_replaced_during_the_question(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watch gives a replaced file a new row, and the work on that row was not counted."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([a, b], picked=True)
    window._items[str(a)].edited_fields.add("title")  # noqa: SLF001
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        if len(asked) > 1:
            return QMessageBox.StandardButton.No
        window.library.drop_replaced([b])
        window.library.add_inputs([b], picked=True)
        window._items[str(b)].proposal = ProposalSnapshot()  # noqa: SLF001
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    window.library.remove_items([str(a), str(b)])

    assert len(asked) == 2  # noqa: PLR2004
    assert "2 photos have" in asked[1]
    assert set(window._items) == {str(a), str(b)}  # noqa: SLF001


def test_close_asks_for_confirmation_when_proposals_are_unsaved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    An unsaved proposal prompts for confirmation; declining keeps the window open.

    Regression test: closeEvent used to discard every unsaved title/description/keyword edit with no
    confirmation at all.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.status = READY

    asked: list[object] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **_k: asked.append(args) or QMessageBox.StandardButton.No,
    )

    assert window.close() is False  # declining keeps the window open
    assert asked  # the confirmation dialog was shown


def test_close_proceeds_when_user_confirms_discarding_unsaved_proposals(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirming the close-anyway prompt lets the window close as normal."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.status = READY
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_a, **_k: QMessageBox.StandardButton.Yes,
    )

    assert window.close() is True


def test_close_skips_confirmation_when_nothing_unsaved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved (or never-generated) photo needs no prompt at all."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.status = SAVED
    asked: list[object] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **_k: asked.append(args) or QMessageBox.StandardButton.Yes,
    )

    assert window.close() is True
    assert not asked
