# mypy: ignore-errors
"""Headless window tests: Save Settings and the CSV export."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _jpeg,
    _patch_gui,
    _patch_save_dialog,
    _select,
    _stub_reads,
)
from PySide6.QtWidgets import QMessageBox

from photo_tagger import gui


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_export_csv_without_items_shows_hint(window: gui.MainWindow) -> None:
    """Exporting with an empty list nudges the user instead of writing a file."""
    window.library.export_csv()
    assert "Add photos" in window._status.text()  # noqa: SLF001


def test_export_csv_writes_report(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export writes one CSV row per photo, folding in the edited working fields."""
    import csv as csv_module  # noqa: PLC0415 - test-local parser.

    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle\nSky")  # noqa: SLF001

    target = tmp_path / "report.csv"
    _patch_save_dialog(monkeypatch, target)
    window.library.export_csv()

    with target.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv_module.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["filename"] == "a.jpg"
    assert rows[0]["title"] == "New Title"
    assert "Eagle" in rows[0]["keywords"]
    assert "Beach" in rows[0]["keywords"]  # merged with the existing keyword
    assert rows[0]["existing_keywords"] == "Beach"
    assert "Exported 1" in window._status.text()  # noqa: SLF001


def test_export_csv_appends_missing_suffix(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chosen path without a .csv suffix gets one so the file is unambiguous."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _patch_save_dialog(monkeypatch, tmp_path / "report")  # no extension
    window.library.export_csv()
    assert (tmp_path / "report.csv").exists()


def test_export_csv_keeps_all_of_a_name_with_a_dot(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The date after the dot was cut as a suffix, and the report went over photos.csv."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    other = tmp_path / "photos.csv"
    other.write_text("keep me", encoding="utf-8")
    _patch_save_dialog(monkeypatch, tmp_path / "photos.2024-05")

    window.library.export_csv()

    assert (tmp_path / "photos.2024-05.csv").exists()
    assert other.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_export_csv_asks_before_the_name_it_completed_replaces_a_file(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    """The save dialog asked about "report", not about the report.csv it becomes."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    report = tmp_path / "report.csv"
    report.write_text("keep me", encoding="utf-8")
    asked: list[str] = []

    def question(_parent: object, _title: str, text: str, *_a: object) -> object:
        asked.append(text)
        return QMessageBox.StandardButton[answer]

    monkeypatch.setattr(QMessageBox, "question", question)
    _patch_save_dialog(monkeypatch, tmp_path / "report")
    window.library.export_csv()
    assert len(asked) == 1
    assert "report.csv" in asked[0]
    assert (report.read_text(encoding="utf-8") == "keep me") is (answer == "No")

    # Picked by its full name, the file was asked about in the save dialog itself.
    _patch_save_dialog(monkeypatch, report)
    window.library.export_csv()
    assert len(asked) == 1


def test_export_csv_cancel_writes_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the dialog (empty path) leaves the filesystem untouched."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _patch_save_dialog(monkeypatch, "")
    window.library.export_csv()
    assert list(tmp_path.glob("*.csv")) == []


def test_export_csv_reports_write_error(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write failure surfaces a warning dialog rather than crashing the GUI."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _patch_save_dialog(monkeypatch, tmp_path / "report.csv")

    def boom(*_a: object, **_k: object) -> None:
        msg = "disk full"
        raise OSError(msg)

    _patch_gui(monkeypatch, "write_report", boom)
    messages: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda _parent, _title, text, *_a, **_k: messages.append(text)),
    )
    window.library.export_csv()
    assert messages
    assert "disk full" in messages[0]


def test_file_menu_offers_csv_export(window: gui.MainWindow) -> None:
    """The CSV export moved off the toolbar and lives in the File menu."""
    texts = [action.text() for action in window._menus.file.actions()]  # noqa: SLF001
    assert "Export CSV Report..." in texts


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_a_secret_in_the_base_url_is_asked_about_before_it_is_saved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    """The warning came after the write, when the password was already in the file."""
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    asked: list[str] = []

    def ask(*_args: object, **_kwargs: object) -> object:
        asked.append("asked")
        assert not target.exists()  # asked first
        return getattr(QMessageBox.StandardButton, answer)

    monkeypatch.setattr(QMessageBox, "question", ask)
    window._connection_bar._url.setText("https://gw.example/v1?api-key=hunter2")  # noqa: SLF001

    window._config_saver.save()  # noqa: SLF001

    assert asked == ["asked"]
    assert target.exists() is (answer == "Yes")


def test_save_config_writes_the_gui_choices(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save Settings as Defaults writes a TOML file load_defaults understands, sans API key."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    target = tmp_path / "config.toml"
    # The file does not exist yet, so the save creates it from the template.
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    window._connection_bar._model.setCurrentText("qwen/qwen3-vl-30b")  # noqa: SLF001
    window._connection_bar._api_key.setText("sk-secret")  # noqa: SLF001 - must NOT be written
    window.library.extensions.setText("jpg,cr3")
    window._save_options_menu.sidecar_actions["raw"].setChecked(True)  # noqa: SLF001
    window._save_options_menu.backup.setChecked(False)  # noqa: SLF001

    window._config_saver.save()  # noqa: SLF001

    text = target.read_text(encoding="utf-8")
    assert "sk-secret" not in text
    data = tomllib.loads(text)
    assert data["provider"]["model_name"] == "qwen/qwen3-vl-30b"
    assert data["extensions"] == "jpg,cr3"
    assert data["output"]["sidecar_mode"] == "raw"
    assert data["output"]["backup_xmp"] is False
    assert data["telemetry"]["enabled"] is True
    assert data["display"]["notify"] is False


def test_a_config_that_starts_with_a_bom_can_be_saved_over(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Windows editor puts a BOM there; both ways of saving read past it."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    warned: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args, **_k: warned.append(str(args[-1]))),
    )
    window.library.extensions.setText("jpg")
    for save in (
        window._config_saver.save,  # noqa: SLF001
        lambda: window._settings_menu.set_output_language("Swahili"),  # noqa: SLF001
    ):
        target.write_text("[filter]\nskip_tagged = true\n", encoding="utf-8-sig")
        save()
        assert not warned
        data = tomllib.loads(target.read_text(encoding="utf-8"))
        assert data["filter"]["skip_tagged"] is True
        assert len(data) > 1  # the save added its own keys


def test_save_config_merges_into_the_config_in_effect(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving over an existing config updates GUI keys but keeps comments and other tables."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    target = tmp_path / "config.toml"
    target.write_text(
        '# hands off\nextensions = "cr3"\n\n[filter]\nskip_tagged = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    window.library.extensions.setText("jpg")

    window._config_saver.save()  # noqa: SLF001

    text = target.read_text(encoding="utf-8")
    assert "# hands off" in text
    data = tomllib.loads(text)
    assert data["extensions"] == "jpg"
    assert data["filter"]["skip_tagged"] is True  # untouched table survives
    assert "preserved" in window._status.text()  # noqa: SLF001


def test_save_config_says_that_it_removed_the_key_of_another_provider(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key may be the user's only copy, so its removal is said, without showing the key."""
    target = tmp_path / "config.toml"
    target.write_text(
        '[provider]\nprovider_name = "openai"\napi_key = "sk-test"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))

    window._config_saver.save()  # noqa: SLF001 - the window is on LM Studio

    assert "sk-test" not in target.read_text(encoding="utf-8")
    status = window.status_text()
    assert "API key" in status
    assert "sk-test" not in status

    window._config_saver.save()  # noqa: SLF001

    assert "API key" not in window.status_text()  # nothing left to remove


def test_the_repair_toggle_lands_in_the_saved_settings(window: gui.MainWindow) -> None:
    """Flipping the Settings entry is what a config save then writes."""
    window._settings_menu._repair_action.setChecked(True)  # noqa: SLF001
    assert window._current_config_values().repair_language is True  # noqa: SLF001
    window._settings_menu._repair_action.setChecked(False)  # noqa: SLF001
    assert window._current_config_values().repair_language is False  # noqa: SLF001


def test_the_thinking_toggle_reaches_the_next_run_and_the_saved_settings(
    window: gui.MainWindow,
) -> None:
    """Unchecked, a run asks for no thinking, and a config save keeps the choice."""
    assert window._settings_menu.thinking is True  # noqa: SLF001
    window._settings_menu._thinking_action.setChecked(False)  # noqa: SLF001

    plan = window.runs._generation_plan(  # noqa: SLF001
        "Describe it.",
        use_cache=False,
        trigger="all",
        paths=[],
    )

    assert plan.options.thinking is False
    assert window._current_config_values().thinking is False  # noqa: SLF001


def test_a_refused_language_write_unchecks_a_choice_for_an_unknown_code(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a code the menu does not list, the exclusive group kept the refused choice checked."""
    menu = window._settings_menu  # noqa: SLF001
    monkeypatch.setattr(menu, "_rewrite_config", lambda _rewrite: False)
    menu._language = "xx"  # noqa: SLF001 - a hand-edited config
    [english] = [a for a in menu._language_group.actions() if a.data() == "en"]  # noqa: SLF001
    english.setChecked(True)

    menu.set_language("en")

    assert not [a for a in menu._language_group.actions() if a.isChecked()]  # noqa: SLF001
    assert menu._language_group.isExclusive()  # noqa: SLF001
