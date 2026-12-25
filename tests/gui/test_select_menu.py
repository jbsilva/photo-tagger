# mypy: ignore-errors
"""Headless window tests: checking photos in bulk and by a rule."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _check_state,
    _criterion,
    _jpeg,
    _scan_reports,
    _select_submenu,
)
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QInputDialog,
)

from photo_tagger import gui
from photo_tagger.gui import (
    select_menu,
)
from photo_tagger.gui_state.items import FAILED
from photo_tagger.gui_state.selection import (
    SELECT_CHECK,
    SELECT_UNCHECK,
)
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
)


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


def test_deselect_tagged_field_aware_keeps_keyword_only_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """'Title and description' skips photos that have both, keeping keyword-only ones selected."""
    a = _jpeg(tmp_path / "a.jpg")  # already has a title and a description
    b = _jpeg(tmp_path / "b.jpg")  # only keywords -> must stay selected for description generation
    _add_dir(window, {"a": a, "b": b})
    _scan_reports(
        window,
        {"a.jpg": {FIELD_TITLE, FIELD_DESCRIPTION}, "b.jpg": {FIELD_KEYWORDS}},
    )

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion(
            {FIELD_TITLE, FIELD_DESCRIPTION},
            match_all=True,
            phrase="a title and a description",
        ),
    )

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    # The rendered tree checkbox, not just the model flag, must reflect the deselection.
    assert _check_state(window, a) == Qt.CheckState.Unchecked
    assert _check_state(window, b) == Qt.CheckState.Checked
    assert "Unchecked 1" in window._status.text()  # noqa: SLF001
    assert "a title and a description" in window._status.text()  # noqa: SLF001


def test_deselect_tagged_any_metadata_uses_or_semantics(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The 'any metadata' criterion deselects a photo that has even one indicator field."""
    a = _jpeg(tmp_path / "a.jpg")  # keywords only
    b = _jpeg(tmp_path / "b.jpg")  # nothing
    _add_dir(window, {"a": a, "b": b})
    _scan_reports(window, {"a.jpg": {FIELD_KEYWORDS}})

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion(
            {FIELD_TITLE, FIELD_DESCRIPTION, FIELD_KEYWORDS},
            match_all=False,
            phrase="any metadata",
        ),
    )

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001


def test_deselect_tagged_reports_when_none_match(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """When no checked photo has the field, the action says so instead of 'Unchecked 0'."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    _scan_reports(window, {})  # scanned, and no photo has any field

    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_DESCRIPTION}, match_all=True, phrase="a description"),
    )

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert "No checked photos have a description" in window._status.text()  # noqa: SLF001


def test_deselect_tagged_with_no_photos_nags(window: gui.MainWindow) -> None:
    """With nothing added, the action reports it instead of starting a scan."""
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_select_menu_checks_and_unchecks_all(window: gui.MainWindow, tmp_path: Path) -> None:
    """Uncheck All clears every checkbox (model and rendered tree); Check All restores them."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})

    window.library._set_all_checked(checked=False)  # noqa: SLF001
    assert all(not item.selected for item in window._items.values())  # noqa: SLF001
    assert _check_state(window, a) == Qt.CheckState.Unchecked

    window.library._set_all_checked(checked=True)  # noqa: SLF001
    assert all(item.selected for item in window._items.values())  # noqa: SLF001
    assert _check_state(window, b) == Qt.CheckState.Checked


def test_set_all_checked_with_no_photos_nags(window: gui.MainWindow) -> None:
    """With nothing added, the bulk-select actions report it instead of rebuilding the tree."""
    window.library._set_all_checked(checked=False)  # noqa: SLF001
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_select_by_file_type_lists_what_is_in_the_list(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """
    Check Only > File Type > dng leaves exactly the RAW files checked.

    The DNG+JPEG folder this exists for: the file-type entries are built when the menu opens, so
    they name the types actually present, with a count each.
    """
    raw = _jpeg(tmp_path / "IMG_0001.dng")  # a real JPEG under a RAW name: only the suffix matters
    photo = _jpeg(tmp_path / "IMG_0001.jpg")
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])

    types = _select_submenu(window, "Check Only").actions()[0].menu()
    types.aboutToShow.emit()
    labels = [action.text() for action in types.actions()]
    assert labels == ["dng (1)", "jpg (1)"]
    next(action for action in types.actions() if action.text() == "dng (1)").trigger()

    assert window._items[str(raw)].selected is True  # noqa: SLF001
    assert window._items[str(photo)].selected is False  # noqa: SLF001
    assert _check_state(window, photo) == Qt.CheckState.Unchecked
    assert "Changed 1 photo (dng)" in window._status.text()  # noqa: SLF001


def test_select_by_status_reuses_the_grid_filters(window: gui.MainWindow, tmp_path: Path) -> None:
    """Uncheck > Status > Failed clears the failures and leaves the rest of the batch checked."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].status = FAILED  # noqa: SLF001

    status = _select_submenu(window, "Uncheck").actions()[1].menu()
    next(action for action in status.actions() if action.text() == "Failed").trigger()

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert "Changed 1 photo (Failed)" in window._status.text()  # noqa: SLF001


def test_select_by_name_pattern_asks_and_remembers_the_pattern(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed pattern unchecks what it matches and comes back prefilled next time."""
    edit = _jpeg(tmp_path / "sunset_edit.jpg")
    keep = _jpeg(tmp_path / "sunset.jpg")
    _add_dir(window, {"edit": edit, "keep": keep})
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("*_edit.jpg", True))

    window.library._select_by_pattern(SELECT_UNCHECK)  # noqa: SLF001

    assert window._items[str(edit)].selected is False  # noqa: SLF001
    assert window._items[str(keep)].selected is True  # noqa: SLF001
    assert window.library._last_name_pattern == "*_edit.jpg"  # noqa: SLF001


def test_select_by_name_pattern_that_matches_nothing_says_so(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A criterion nothing matched reads differently from one that changed nothing."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("IMG", True))

    window.library._select_by_pattern(SELECT_CHECK)  # noqa: SLF001
    assert "No photos match IMG." in window._status.text()  # noqa: SLF001

    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("a.jpg", True))
    window.library._select_by_pattern(SELECT_CHECK)  # noqa: SLF001
    assert "Nothing to change for a.jpg" in window._status.text()  # noqa: SLF001


def test_select_by_pattern_cancelled_changes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dismissing the dialog, or leaving it blank, leaves every checkbox alone."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    for reply in (("a.jpg", False), ("   ", True)):
        monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: reply)  # noqa: B023
        window.library._select_by_pattern(SELECT_UNCHECK)  # noqa: SLF001
        assert window._items[str(a)].selected is True  # noqa: SLF001


def test_select_by_criteria_with_no_photos_nags(window: gui.MainWindow) -> None:
    """Every criterion path reports an empty list rather than acting on nothing."""
    types = _select_submenu(window, "Check").actions()[0].menu()
    types.aboutToShow.emit()
    assert [action.isEnabled() for action in types.actions()] == [False]

    window.library._select_by_pattern(SELECT_CHECK)  # noqa: SLF001
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_apply_skip_file_unchecks_listed_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A skip-list file deselects every photo it names, by bare filename or full path."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    _add_dir(window, {"a": a, "b": b, "c": c})
    skip = tmp_path / "skip.txt"
    skip.write_text(f"a.jpg\n{c}\n", encoding="utf-8")

    window.library._apply_skip_file(skip)  # noqa: SLF001

    assert window._items[str(a)].selected is False  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert window._items[str(c)].selected is False  # noqa: SLF001
    # The rendered tree must repaint: a and c unchecked, b still checked.
    assert _check_state(window, a) == Qt.CheckState.Unchecked
    assert _check_state(window, b) == Qt.CheckState.Checked
    assert _check_state(window, c) == Qt.CheckState.Unchecked
    assert "Unchecked 2" in window._status.text()  # noqa: SLF001


def test_select_menu_inverts_the_checkboxes(window: gui.MainWindow, tmp_path: Path) -> None:
    """Invert Checked flips every checkbox, model and rendered tree alike."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].selected = False  # noqa: SLF001
    texts = [action.text() for action in window.library.select_menu.actions()]
    assert "Invert Checked" in texts

    window.library._invert_checked()  # noqa: SLF001

    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert window._items[str(b)].selected is False  # noqa: SLF001
    assert _check_state(window, a) == Qt.CheckState.Checked
    assert _check_state(window, b) == Qt.CheckState.Unchecked
