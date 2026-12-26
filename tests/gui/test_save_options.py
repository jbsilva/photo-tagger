# mypy: ignore-errors
"""Headless window tests: what a save writes, and where the window says so."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _capture_write,
    _jpeg,
    _patch_gui,
    _save_one,
    _select,
    _stub_reads,
    _unwrapped,
)
from PySide6.QtWidgets import QApplication

from photo_tagger import gui, metadata
from photo_tagger.gui.common import COL_TYPE, VIEW_LIST
from photo_tagger.gui_state.destination import Destination, SaveMark
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
)


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_save_keeps_a_caption_whose_overwrite_entry_is_off(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking Overwrite Existing > Description leaves it alone without touching keywords."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured: dict[str, object] = {}

    def fake_write(*args: object, **kwargs: object) -> bool:
        captured.update(kwargs)
        captured["keywords"] = args[1]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._save_options_menu.overwrite_actions[FIELD_DESCRIPTION].setChecked(False)  # noqa: SLF001
    window._detail._description.setPlainText("A new caption.")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle")  # noqa: SLF001
    _save_one(window)

    assert captured["description"] is None  # the photo keeps "Old caption."
    assert captured["title"] == "New Title"  # its own entry is still checked
    assert sorted(captured["keywords"].subject) == ["Beach", "Eagle"]  # type: ignore[attr-defined]


def test_detail_pane_names_the_caption_a_sidecar_shadows(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The camera's placeholder is named under the field instead of vanishing behind the sidecar."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(
        monkeypatch,
        keywords=[],
        captions={
            FIELD_TITLE: [CaptionValue("A Title", SOURCE_SIDECAR)],
            FIELD_DESCRIPTION: [
                CaptionValue("A real caption.", SOURCE_SIDECAR),
                CaptionValue("default", SOURCE_IMAGE),
            ],
        },
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._existing_description.toPlainText() == "A real caption."  # noqa: SLF001
    note = window._detail._description_source.text()  # noqa: SLF001
    assert 'shadows "default" in the image file' in note
    assert not window._detail._description_source.isHidden()  # noqa: SLF001
    # The title has one source, so its note says where it came from and nothing more.
    assert window._detail._title_source.text() == "from XMP sidecar"  # noqa: SLF001


def test_save_writes_only_title_and_description_when_keywords_unchecked(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking 'Keywords' writes title + description and hands write_metadata no keywords."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._description.setPlainText("New description.")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle")  # noqa: SLF001
    window._save_options_menu.write_keywords.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["title"] == "New Title"
    assert captured["description"] == "New description."
    # An empty KeywordSet means write_metadata emits no keyword tags, so existing ones survive.
    assert captured["keywords"].subject == []  # type: ignore[attr-defined]


def test_save_skips_title_when_title_unchecked(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking 'Title' nulls the title kwarg while the keywords still write."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle")  # noqa: SLF001
    window._save_options_menu.write_title.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["title"] is None
    assert captured["keywords"].writes_something()  # type: ignore[attr-defined]


def test_save_with_no_write_fields_nags_and_writes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every write toggle off, Save reports it and never touches the file."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    wrote: list[int] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda *_a, **_k: wrote.append(1) or True,
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    options = window._save_options_menu  # noqa: SLF001
    for checkbox in (options.write_title, options.write_description, options.write_keywords):
        checkbox.setChecked(False)

    _save_one(window)

    assert wrote == []
    assert "at least one field" in window._status.text()  # noqa: SLF001


def test_save_keeps_the_exiftool_backup_by_default(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out of the box the GUI matches the CLI default and lets ExifTool keep *_original."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    _save_one(window)

    assert window._save_options_menu.backup.isChecked()  # noqa: SLF001
    assert captured["backup"] is True


def test_unchecking_backup_writes_without_an_original_copy(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning the backup off passes backup=False, so ExifTool overwrites in place."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._save_options_menu.backup.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["backup"] is False


def test_unchecking_write_keywords_disables_overwrite_and_blanks_diff(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning keywords off grays out Overwrite and shows the diff is moot."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    window._save_options_menu.write_keywords.setChecked(False)  # noqa: SLF001 - fires _on_write_field_toggled

    assert not window._save_options_menu.overwrite_actions[FIELD_KEYWORDS].isEnabled()  # noqa: SLF001
    assert "keywords will not be written" in window._detail._diff.toPlainText().lower()  # noqa: SLF001


def test_save_options_default_to_writing_all_fields(window: gui.MainWindow) -> None:
    """The Save options menu defaults match the CLI: write every field, merge, sidecar."""
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        assert action.isCheckable()
        assert action.isChecked()
    overwrite = window._save_options_menu.overwrite_actions  # noqa: SLF001
    assert not overwrite[FIELD_KEYWORDS].isChecked()  # merge, not overwrite
    # A title and a description hold one value each, so the generated one replaces it.
    assert overwrite[FIELD_TITLE].isChecked()
    assert overwrite[FIELD_DESCRIPTION].isChecked()
    assert window._save_options_menu.sidecar_mode() == "all"  # noqa: SLF001 - sidecar, not embed
    assert window._save_options_menu.backup.isChecked()  # noqa: SLF001 - keep ExifTool's *_original


def test_save_buttons_share_the_options_menu(window: gui.MainWindow) -> None:
    """Both Save buttons carry the same arrow menu holding the write toggles."""
    options = window._save_options_menu  # noqa: SLF001
    actions = options.actions()
    assert options.write_title in actions
    assert options.backup in actions
    # The Write To and Overwrite Existing choices hang off submenus of that same menu.
    submenus = [action.menu() for action in actions if action.menu() is not None]
    assert any(options.sidecar_actions["raw"] in menu.actions() for menu in submenus)
    keywords = options.overwrite_actions[FIELD_KEYWORDS]
    assert any(keywords in menu.actions() for menu in submenus)


def test_save_tooltips_follow_the_chosen_options(window: gui.MainWindow) -> None:
    """Toggling a save option rewrites the Save buttons' current-options summary."""
    assert "title, description, keywords" in _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001
    assert "XMP sidecar" in _unwrapped(window._detail.save_button.toolTip())  # noqa: SLF001

    window._save_options_menu.write_description.setChecked(False)  # noqa: SLF001
    window._save_options_menu.sidecar_actions["none"].setChecked(True)  # noqa: SLF001

    tip = _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001
    assert "title, keywords" in tip
    assert "into the image file" in tip
    assert "keeping a *_original backup" in tip

    window._save_options_menu.sidecar_actions["raw"].setChecked(True)  # noqa: SLF001
    assert "to a sidecar for RAW" in _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001

    window._save_options_menu.sidecar_actions["both"].setChecked(True)  # noqa: SLF001
    tip = _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001
    assert "into the image file and an XMP sidecar" in tip

    window._save_options_menu.backup.setChecked(False)  # noqa: SLF001
    assert "with no *_original backup" in _unwrapped(window._run_bar.save_button.toolTip())  # noqa: SLF001


def test_the_run_bar_marks_the_write_to_choice_and_the_backup(window: gui.MainWindow) -> None:
    """Two icons, in view without a hover: one opens Write To, the other flips the backup."""
    options = window._save_options_menu  # noqa: SLF001
    bar = window._run_bar  # noqa: SLF001
    assert bar.destination.menu() is options.write_to_menu
    assert not bar.destination.text()

    options.sidecar_actions["all"].setChecked(True)
    assert "Write To: XMP Sidecar. A save writes XMP sidecars" in _unwrapped(
        bar.destination.toolTip(),
    )

    options.sidecar_actions["raw"].setChecked(True)
    assert "A save writes into photo files" in _unwrapped(bar.destination.toolTip())

    assert options.backup.isChecked()
    assert bar.backup_button.isChecked()
    assert "Keep ExifTool Backup is on" in _unwrapped(bar.backup_button.toolTip())
    bar.backup_button.click()
    assert not options.backup.isChecked()
    assert not bar.backup_button.isChecked()
    assert "Keep ExifTool Backup is off" in _unwrapped(bar.backup_button.toolTip())
    assert "keeps no backup" in _unwrapped(bar.destination.toolTip())


def test_the_run_bar_save_marks_are_off_during_a_run(window: gui.MainWindow) -> None:
    """A run writes with the options it started with, so they cannot be changed under it."""
    bar = window._run_bar  # noqa: SLF001
    window.runs.set_running(running=True, total=1)
    assert not bar.destination.isEnabled()
    assert not bar.backup_button.isEnabled()

    window.runs.set_running(running=False)
    assert bar.destination.isEnabled()
    assert bar.backup_button.isEnabled()


def test_the_list_marks_each_photo_a_save_writes_into(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A mixed folder: the mixed mode writes into the HEIC and the JPEG, but not the RAWs."""
    paths = [_jpeg(tmp_path / name) for name in ("a.dng", "a.cr3", "b.jpg", "c.heic")]
    window.library.extensions.setText("dng,cr3,jpg,heic")
    window.library.add_inputs([tmp_path])
    options = window._save_options_menu  # noqa: SLF001

    def marked() -> set[str]:
        rows = {path.name: window._tree.leaf_for(path) for path in paths}  # noqa: SLF001
        return {name for name, row in rows.items() if not row.icon(COL_TYPE).isNull()}

    assert marked() == set()
    options.sidecar_actions["raw"].setChecked(True)
    assert marked() == {"b.jpg", "c.heic"}
    row = window._tree.leaf_for(tmp_path / "c.heic")  # noqa: SLF001
    assert "*_original backup" in _unwrapped(row.toolTip(COL_TYPE))

    options.backup.setChecked(False)
    assert "keeps no backup" in _unwrapped(row.toolTip(COL_TYPE))

    # A rebuild draws the rows anew; they keep the marks, and so does a photo added later.
    window.library.view_actions[VIEW_LIST].setChecked(True)
    assert marked() == {"b.jpg", "c.heic"}
    late = _jpeg(tmp_path / "d.jpg")
    window.library.add_inputs([late])
    assert not window._tree.leaf_for(late).icon(COL_TYPE).isNull()  # noqa: SLF001


def test_the_detail_pane_names_the_file_a_save_writes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per photo: a HEIC under the mixed mode is written into, which a tooltip hid before."""
    img = _jpeg(tmp_path / "a.heic")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("heic")
    window.library.add_inputs([tmp_path])
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    options = window._save_options_menu  # noqa: SLF001
    detail = window._detail  # noqa: SLF001

    options.sidecar_actions["all"].setChecked(True)
    assert detail._destination.text() == "(saves to a sidecar)"  # noqa: SLF001
    assert detail._destination.objectName() == "hint"  # noqa: SLF001

    options.sidecar_actions["raw"].setChecked(True)
    assert detail._destination.text() == "(saves into the photo)"  # noqa: SLF001
    assert detail._destination.objectName() == "warning"  # noqa: SLF001
    assert not detail._destination_icon.pixmap().isNull()  # noqa: SLF001

    options.backup.setChecked(False)
    tip = _unwrapped(detail._destination.toolTip())  # noqa: SLF001
    assert "keeps no backup" in tip
    assert "A save of this photo writes a.heic." in tip


def test_the_detail_pane_note_follows_the_photo_on_show(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving from a photo written into to a RAW under the mixed mode dims the note again."""
    heic = _jpeg(tmp_path / "a.heic")
    raw = _jpeg(tmp_path / "b.cr3")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("heic,cr3")
    window.library.add_inputs([tmp_path])
    window._save_options_menu.sidecar_actions["raw"].setChecked(True)  # noqa: SLF001
    detail = window._detail  # noqa: SLF001

    _select(window, window._tree.leaf_for(heic))  # noqa: SLF001
    assert detail._destination.objectName() == "warning"  # noqa: SLF001

    _select(window, window._tree.leaf_for(raw))  # noqa: SLF001
    assert detail._destination.text() == "(saves to a sidecar)"  # noqa: SLF001
    assert detail._destination.objectName() == "hint"  # noqa: SLF001


def test_the_detail_pane_note_escapes_the_file_name(window: gui.MainWindow) -> None:
    """
    A name like "a<b>1.heic" shows as text, not in bold.

    No file: Windows allows no such name.
    """
    detail = window._detail  # noqa: SLF001

    detail._show_destination(  # noqa: SLF001
        Destination(text="", mark=SaveMark.SIDECAR, files="a<b>1.heic"),
    )

    assert "a&lt;b&gt;1.heic" in detail._destination.toolTip()  # noqa: SLF001


def test_both_generate_menus_hold_the_one_set_of_save_options(
    window: gui.MainWindow,
) -> None:
    """A button that writes has to show what it writes with, not point at the other button."""
    options = window._save_options_menu  # noqa: SLF001
    for menu in (window._run_bar.generate_menu, window._detail.generate_menu):  # noqa: SLF001
        assert options.menuAction() in menu.actions()
    # The very same menu, so a field unchecked here is unchecked for every save there is.
    assert window._detail.save_button.menu() is options  # noqa: SLF001
    assert window._run_bar.save_button.menu() is options  # noqa: SLF001
    assert options.title() == "Save Options"


def test_a_window_follows_the_config_file_sidecar_overrides(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save writes into each DNG as the CLI would, and the tooltip and the run bar say so."""
    _patch_gui(
        monkeypatch,
        "load_config",
        lambda: {"output": {"sidecar_overrides": ["dng=photo"]}},
    )
    win = gui.MainWindow()
    try:
        assert win.save_options().sidecar_overrides == {".dng": "photo"}
        assert "but DNG into the image file" in win._save_options_summary()  # noqa: SLF001
        # The Lightroom Classic setup: sidecars by default, but DNG files are written into.
        tip = _unwrapped(win._run_bar.destination.toolTip())  # noqa: SLF001
        assert "Write To: XMP Sidecar, but DNG into the image file." in tip
        assert "A save writes into photo files" in tip
    finally:
        win.close()


def test_a_window_opens_despite_a_bad_sidecar_override(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo the CLI refuses leaves the window usable, following the Write To mode alone."""
    _patch_gui(
        monkeypatch,
        "load_config",
        lambda: {"output": {"sidecar_overrides": ["dng=embed"]}},
    )
    win = gui.MainWindow()
    try:
        assert win.save_options().sidecar_overrides == {}
    finally:
        win.close()


def test_save_options_write_to_switch_emits_changed_once(window: gui.MainWindow) -> None:
    """Switching exclusive Write To radio entries announces one change, not two."""
    emissions: list[int] = []
    window._save_options_menu.changed.connect(lambda: emissions.append(1))  # noqa: SLF001
    window._save_options_menu.sidecar_actions["none"].setChecked(True)  # noqa: SLF001
    assert len(emissions) == 1
