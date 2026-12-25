# mypy: ignore-errors
"""Headless window tests: checking photos in bulk and by a rule."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import _add_dir, _jpeg, _scan_reports, _select_submenu

from photo_tagger import gui
from photo_tagger.gui import select_menu


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_tagged_presets_all_run_without_error(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Every menu preset is wired to a real criterion the deselect handler accepts."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    _scan_reports(window, {})
    for _label, criterion in select_menu._TAGGED_PRESETS:  # noqa: SLF001
        window.library._deselect_tagged(criterion)  # noqa: SLF001
        assert criterion.phrase in window._status.text()  # noqa: SLF001


def test_bulk_menu_check_only_and_skip_cache(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Only keeps just the selection checked; the bulk generate can skip the cache."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    _add_dir(window, {"a": a, "b": b, "c": c})
    for path in (a, b):
        leaf = window._tree.leaf_for(path)  # noqa: SLF001
        assert leaf is not None
        leaf.setSelected(True)

    menu = window.library._build_tree_context_menu(window._tree.leaf_for(a))  # noqa: SLF001
    assert menu is not None
    actions = {action.text(): action for action in menu.actions() if action.text()}

    actions["Check Only 2 Photos"].trigger()
    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert window._items[str(c)].selected is False  # noqa: SLF001 - not in the selection

    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **kwargs: calls.append((len(items), kwargs.get("use_cache", True))),
    )
    actions["Generate 2 Photos (Skip Cache)"].trigger()
    assert calls == [(2, False)]


def test_select_by_status_isolates_the_mixed_script_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The route the run's closing line names: Check Only > Status > Mixed writing systems."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": flagged, "b": clean})
    window._items[str(flagged)].foreign_terms = ["陶笛"]  # noqa: SLF001

    status = _select_submenu(window, "Check Only").actions()[1].menu()
    entry = next(a for a in status.actions() if a.text() == "Mixed writing systems")
    entry.trigger()

    assert window._items[str(flagged)].selected is True  # noqa: SLF001
    assert window._items[str(clean)].selected is False  # noqa: SLF001
