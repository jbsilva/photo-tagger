# mypy: ignore-errors
"""Headless tests of the PySide6 window: the dialogs, the menus, and the settings."""

import os
import threading
import time
import tomllib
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
    _pump_until,
    _services,
    _stub_reads,
    _use_services,
)
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import (
    QAccessible,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
    QTreeWidget,
)

from photo_tagger import gui
from photo_tagger.config import DEFAULT_ORGANIZE_TIMEOUT_SECONDS
from photo_tagger.diagnostics import CheckResult
from photo_tagger.errors import ProviderError
from photo_tagger.gui import (
    select_menu,
)
from photo_tagger.gui.pacing import PacingDialog
from photo_tagger.gui.vocabulary_builder import VocabularyBuilderDialog
from photo_tagger.gui.window_menus import open_logs
from photo_tagger.gui_state.selection import (
    TaggedCriterion,
)
from photo_tagger.pacing import PacingPlan
from photo_tagger.providers import PROVIDER_LABELS, PROVIDER_NAMES
from photo_tagger.vocabulary.trim import TrimRules


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_window_builds_with_capitalized_providers(window: gui.MainWindow) -> None:
    """The combo shows capitalized labels but carries the internal names as data."""
    assert "Photo Tagger" in window.windowTitle()
    combo = window._connection_bar._provider  # noqa: SLF001
    names = [combo.itemData(i) for i in range(combo.count())]
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert names == list(PROVIDER_NAMES)
    assert labels == [PROVIDER_LABELS[n] for n in PROVIDER_NAMES]
    assert "LM Studio" in labels


def test_provider_name_returns_internal_value(window: gui.MainWindow) -> None:
    """Selecting a label resolves back to the internal provider name."""
    window._connection_bar._provider.setCurrentIndex(list(PROVIDER_NAMES).index("openai"))  # noqa: SLF001
    assert window._connection_bar.connection().provider == "openai"  # noqa: SLF001


def test_refresh_models_populates_combo_vision_first(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refresh queries the backend and lists models, vision-likely ones first."""
    fake = SimpleNamespace(
        default_base_url="http://localhost/v1",
        resolve_api_key=lambda _k: None,
        list_models=lambda _base, _key: ["llama3", "qwen3-vl-30b"],
    )
    _patch_gui(monkeypatch, "get_backend", lambda _name: fake)
    window._connection_bar.refresh_models()  # noqa: SLF001
    combo = window._connection_bar._model  # noqa: SLF001
    _pump_until(lambda: combo.count() > 0)
    items = [combo.itemText(i) for i in range(combo.count())]
    assert items[0] == "qwen3-vl-30b"
    assert "llama3" in items


def _slow_server(
    monkeypatch: pytest.MonkeyPatch,
    models: list[str] | ProviderError,
) -> threading.Event:
    """Stand in a model server that answers a listing only once the returned event is set."""
    gate = threading.Event()

    def list_models(_base: str, _key: str | None) -> list[str]:
        gate.wait(2.0)
        if isinstance(models, ProviderError):
            raise models
        return models

    fake = SimpleNamespace(
        default_base_url="http://localhost/v1",
        resolve_api_key=lambda _k: None,
        list_models=list_models,
    )
    _patch_gui(monkeypatch, "get_backend", lambda _name: fake)
    return gate


def test_the_window_stays_usable_while_the_server_lists_its_models(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that did not answer held the whole window until the request timed out."""
    bar = window._connection_bar  # noqa: SLF001
    gate = _slow_server(monkeypatch, ["qwen3-vl-30b"])

    bar.refresh_models()

    assert bar._model.count() == 0  # noqa: SLF001 - back before the answer
    assert not bar._refresh_button.isEnabled()  # noqa: SLF001 - one question at a time
    window.runs.set_running(running=False)  # a run that ends meanwhile must not free it
    assert not bar._refresh_button.isEnabled()  # noqa: SLF001
    bar._model.setCurrentText("typed-meanwhile")  # noqa: SLF001
    gate.set()
    _pump_until(bar._refresh_button.isEnabled)  # noqa: SLF001
    assert bar._model.findText("qwen3-vl-30b") == 0  # noqa: SLF001
    assert bar._model.currentText() == "typed-meanwhile"  # noqa: SLF001
    assert "Found 1 model" in window._status.text()  # noqa: SLF001


def test_a_listing_of_the_provider_just_left_does_not_fill_the_list(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its names are of models that the server now picked may not serve."""
    bar = window._connection_bar  # noqa: SLF001
    gate = _slow_server(monkeypatch, ["left-behind"])

    bar.refresh_models()
    bar._provider.setCurrentIndex((bar._provider.currentIndex() + 1) % 2)  # noqa: SLF001
    gate.set()
    _pump_until(bar._refresh_button.isEnabled)  # noqa: SLF001

    assert bar._model.count() == 0  # noqa: SLF001
    assert "Press Refresh" in window._status.text()  # noqa: SLF001


def test_a_provider_just_left_that_cannot_list_its_models_opens_no_box(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user has moved on from a dead server, and its error reads as the new one's."""
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    bar = window._connection_bar  # noqa: SLF001
    gate = _slow_server(monkeypatch, ProviderError("connection refused"))

    bar.refresh_models()
    bar._url.setText("http://elsewhere/v1")  # noqa: SLF001
    gate.set()
    _pump_until(bar._refresh_button.isEnabled)  # noqa: SLF001

    assert warnings == []
    assert "Press Refresh" in window._status.text()  # noqa: SLF001


@pytest.mark.parametrize("question", ["refresh_models", "test_connection"])
@pytest.mark.parametrize("works", [True, False], ids=["answer", "error"])
def test_an_answer_that_comes_during_a_run_leaves_the_run_alone(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    works: bool,  # noqa: FBT001 - a parametrized case
) -> None:
    """Its box covered Cancel, and its status line replaced the run's."""
    error = ProviderError("connection refused")
    gate = _slow_server(monkeypatch, ["qwen3-vl-30b"] if works else error)

    def slow_checks(*_args: object, **_kwargs: object) -> list[CheckResult]:
        gate.wait(2.0)
        if not works:
            raise error
        return []

    _patch_gui(monkeypatch, "run_checks", slow_checks)
    boxes: list[object] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: boxes.append(box))  # noqa: PLW0108 - binds
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: boxes.append(args))
    bar = window._connection_bar  # noqa: SLF001

    getattr(bar, question)()
    window.runs.set_running(running=True)
    window.runs.status.emit("Generating 2 photos...")
    gate.set()
    _pump_until(lambda: not bar._job.running)  # noqa: SLF001

    assert boxes == []
    assert window._status.text() == "Generating 2 photos..."  # noqa: SLF001
    # The list is still worth having once the run is over.
    listed = works and question == "refresh_models"
    assert bar._model.count() == int(listed)  # noqa: SLF001
    window.runs.set_running(running=False)
    assert bar.test_action.isEnabled()


def test_a_server_that_cannot_list_its_models_is_reported(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error comes back to the window, and the button with it."""
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    bar = window._connection_bar  # noqa: SLF001
    _slow_server(monkeypatch, ProviderError("connection refused")).set()

    bar.refresh_models()
    _pump_until(bar._refresh_button.isEnabled)  # noqa: SLF001

    assert len(warnings) == 1
    assert warnings[0][1] == "Could not list models"
    assert "connection refused" in str(warnings[0][2])


def test_the_window_stays_usable_during_a_connection_test(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The report comes once the checks are over; until then the window works on."""
    gate = threading.Event()

    def slow_checks(*_args: object, **_kwargs: object) -> list[CheckResult]:
        gate.wait(2.0)
        return [CheckResult("ExifTool", ok=True, detail="13.40")]

    _patch_gui(monkeypatch, "run_checks", slow_checks)
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: shown.append(box.text()))
    bar = window._connection_bar  # noqa: SLF001

    bar.test_connection()

    assert shown == []
    assert not bar._test_button.isEnabled()  # noqa: SLF001
    [entry] = [act for act in window._menus.help.actions() if act.text() == "Test Connection"]  # noqa: SLF001
    assert not entry.isEnabled()  # a click there did nothing, without a word
    gate.set()
    _pump_until(bar._test_button.isEnabled)  # noqa: SLF001
    assert entry.isEnabled()
    assert len(shown) == 1
    assert "ExifTool" in shown[0]


def test_closing_the_window_does_not_wait_for_a_server_that_does_not_answer(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer has nowhere to go any more, so the thread is let go."""
    gate = _slow_server(monkeypatch, ["late"])
    bar = window._connection_bar  # noqa: SLF001
    bar.refresh_models()
    thread = bar._job.thread  # noqa: SLF001

    window.close()

    assert thread.isRunning()  # still waiting for the server
    gate.set()
    assert thread.wait(5000)
    QApplication.processEvents()  # a late answer would arrive here
    assert bar._model.count() == 0  # noqa: SLF001


@pytest.mark.parametrize("question", ["refresh_models", "test_connection"])
def test_an_answer_that_was_on_its_way_as_the_window_closed_opens_no_box(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    question: str,
) -> None:
    """Qt still delivers a queued answer, and its box would open for a window that is gone."""
    gate = _slow_server(monkeypatch, ProviderError("connection refused"))

    def slow_checks(*_args: object, **_kwargs: object) -> list[CheckResult]:
        gate.wait(2.0)
        return []

    _patch_gui(monkeypatch, "run_checks", slow_checks)
    boxes: list[object] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: boxes.append(box))  # noqa: PLW0108 - binds
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: boxes.append(args))
    bar = window._connection_bar  # noqa: SLF001
    answered = threading.Event()

    getattr(bar, question)()
    # Direct: it runs on the worker's thread, while the answer waits for the event loop.
    bar._job.worker.finished.connect(  # noqa: SLF001
        answered.set,
        Qt.ConnectionType.DirectConnection,
    )
    gate.set()
    assert answered.wait(5)
    window.close()
    QApplication.processEvents()

    assert boxes == []


def test_api_key_value_strips_and_blank_is_none(window: gui.MainWindow) -> None:
    """A typed key is trimmed; a blank field means "use the env var" (None)."""
    window._connection_bar._api_key.setText("  sk-typed  ")  # noqa: SLF001
    assert window._connection_bar.connection().api_key == "sk-typed"  # noqa: SLF001
    window._connection_bar._api_key.setText("   ")  # noqa: SLF001
    assert window._connection_bar.connection().api_key is None  # noqa: SLF001


def test_api_key_field_is_masked(window: gui.MainWindow) -> None:
    """The key field hides its contents so a shoulder-surfer cannot read it."""
    assert window._connection_bar._api_key.echoMode() == QLineEdit.EchoMode.Password  # noqa: SLF001


def test_already_tagged_menu_actions_route_to_each_preset(window: gui.MainWindow) -> None:
    """Each preset in the Select menu asks for its own criterion (no late-binding bug)."""
    actions = window.library.select_menu._tagged_menu.actions()  # noqa: SLF001
    assert len(actions) == len(select_menu._TAGGED_PRESETS)  # noqa: SLF001

    captured: list[TaggedCriterion] = []
    window.library.select_menu.tagged_requested.connect(captured.append)
    for action in actions:
        action.trigger()

    assert captured == [criterion for _label, criterion in select_menu._TAGGED_PRESETS]  # noqa: SLF001


def test_menu_bar_has_file_tools_settings_help(window: gui.MainWindow) -> None:
    """The window carries a real menu bar with File, Tools, Settings, and Help menus."""
    titles = [action.text() for action in window.menuBar().actions()]
    assert "File" in titles
    assert "Tools" in titles
    assert "Settings" in titles
    assert "Help" in titles


def test_tools_menu_offers_every_library_job(window: gui.MainWindow) -> None:
    """Building, harmonizing, watching, and undoing all live one click away."""
    entries = [action.text() for action in window._menus.tools.actions()]  # noqa: SLF001
    assert entries == [
        "Build Vocabulary...",
        "Harmonize Shoots Now",
        "",  # separator
        "Watch Folder...",
        "",  # separator
        "Undo Writes...",
    ]


def test_notify_toggles_default_off_and_gate_each_other(window: gui.MainWindow) -> None:
    """Alerts start off, and the sound sub-toggle is only reachable once alerts are on."""
    alert = window._settings_menu._notify_action  # noqa: SLF001
    sound = window._settings_menu._notify_sound_action  # noqa: SLF001
    assert alert.isChecked() is False
    assert sound.isEnabled() is False

    alert.setChecked(True)
    assert sound.isEnabled() is True

    alert.setChecked(False)
    assert sound.isEnabled() is False


def test_alert_is_skipped_while_the_toggle_is_off(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default window still calls notify, but with enabled=False, which spawns nothing."""
    calls: list[bool] = []
    _use_services(
        window,
        _services(notify=lambda _t, _m, **kwargs: calls.append(kwargs["enabled"])),
    )

    window.runs._on_generate_finished()  # noqa: SLF001

    assert calls == [False]


def test_language_menu_lists_system_default_and_catalogs(window: gui.MainWindow) -> None:
    """The Settings > Language menu offers System Default plus every shipped language."""
    labels = [action.text() for action in window._settings_menu._language_menu.actions()]  # noqa: SLF001
    assert labels[0] == "System Default"
    assert "English" in labels
    assert "Português (Brasil)" in labels
    # No explicit choice saved: the system-default entry starts checked.
    assert window._settings_menu._language_menu.actions()[0].isChecked()  # noqa: SLF001


def test_language_choice_persists_to_the_config_file(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Picking a language writes the config key; picking System Default removes it."""
    target = tmp_path / "config.toml"
    target.write_text('# keep me\nextensions = "jpg"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))

    window._settings_menu.set_language("pt_BR")  # noqa: SLF001
    text = target.read_text(encoding="utf-8")
    assert 'interface_language = "pt_BR"' in text
    assert "# keep me" in text
    assert "Restart" in window._status.text()  # noqa: SLF001

    window._settings_menu.set_language("auto")  # noqa: SLF001
    assert "interface_language" not in target.read_text(encoding="utf-8")


def test_a_config_file_that_is_not_utf8_is_reported_not_raised(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A Latin-1 comment made the read raise out of the Qt slot instead of showing a warning."""
    target = tmp_path / "config.toml"
    target.write_bytes(b"# \xa9 2025\nextensions = 'jpg'\n")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    warned: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args, **_k: warned.append(str(args[-1]))),
    )

    window._settings_menu.set_language("pt_BR")  # noqa: SLF001
    window._config_saver.save()  # noqa: SLF001

    assert len(warned) == 2  # noqa: PLR2004 - one for each of the two writers
    assert target.read_bytes().startswith(b"# \xa9")


def test_output_language_menu_lists_english_first_then_other(window: gui.MainWindow) -> None:
    """
    The menu offers one-click language entries: English (checked) first, Other...

    last.
    """
    actions = window._settings_menu._output_language_menu.actions()  # noqa: SLF001
    labels = [action.text() for action in actions if not action.isSeparator()]
    assert labels[0] == "English"
    assert labels[-1] == "Other..."
    assert "Brazilian Portuguese" in labels
    # No explicit choice saved: the default entry starts checked.
    assert window._settings_menu._output_language_actions["English"].isChecked()  # noqa: SLF001


def test_output_language_defaults_to_english_and_persists(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The metadata language starts at English; a choice persists and English unpins it."""
    assert window._settings_menu.output_language == "English"  # noqa: SLF001
    target = tmp_path / "config.toml"
    target.write_text('# keep me\nextensions = "jpg"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))

    window._settings_menu.set_output_language("Brazilian Portuguese")  # noqa: SLF001
    text = target.read_text(encoding="utf-8")
    assert 'output_language = "Brazilian Portuguese"' in text
    assert "# keep me" in text
    assert window._settings_menu.output_language == "Brazilian Portuguese"  # noqa: SLF001
    assert window._settings_menu._output_language_actions["Brazilian Portuguese"].isChecked()  # noqa: SLF001
    assert "Brazilian Portuguese" in window._status.text()  # noqa: SLF001

    window._settings_menu.set_output_language("English")  # noqa: SLF001
    assert "output_language" not in target.read_text(encoding="utf-8")
    assert window._settings_menu._output_language_actions["English"].isChecked()  # noqa: SLF001


def test_output_language_blank_means_the_default(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    A blank Other...

    entry falls back to English instead of sending an empty language.
    """
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    window._settings_menu.set_output_language("German")  # noqa: SLF001
    window._settings_menu.set_output_language("   ")  # noqa: SLF001
    assert window._settings_menu.output_language == "English"  # noqa: SLF001
    assert window._settings_menu._output_language_actions["English"].isChecked()  # noqa: SLF001
    assert "output_language" not in target.read_text(encoding="utf-8")


def test_help_menu_links_the_documentation(window: gui.MainWindow) -> None:
    """Help offers a Documentation entry pointing at the hosted docs."""
    texts = [action.text() for action in window._menus.help.actions()]  # noqa: SLF001
    assert "Documentation" in texts


def test_single_row_right_click_keeps_the_per_photo_menu(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """With one row selected, the menu is the per-photo one (Generate, reveal, ...)."""
    a = _jpeg(tmp_path / "a.jpg")
    _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a})
    leaf = window._tree.leaf_for(a)  # noqa: SLF001
    assert leaf is not None
    window._tree.setCurrentItem(leaf)  # noqa: SLF001 - selects just this row

    menu = window.library._build_tree_context_menu(leaf)  # noqa: SLF001
    assert menu is not None
    texts = [action.text() for action in menu.actions() if action.text()]
    assert texts[0] == "Generate"


def test_starting_a_build_uses_the_dialog_settings(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rules the dialog shows are the rules the build runs with."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    monkeypatch.setattr(QThread, "start", lambda *_a, **_k: None)
    window._builder_dialog._output.setText(str(tmp_path / "v.txt"))  # noqa: SLF001
    window._builder_dialog._min_uses.setValue(5)  # noqa: SLF001
    window._builder_dialog._max_terms.setValue(0)  # noqa: SLF001 - "no cap"
    window._builder_dialog._digits.setChecked(True)  # noqa: SLF001

    window._builder_dialog._start()  # noqa: SLF001

    worker = window._builder_dialog._job.worker  # noqa: SLF001
    assert worker is not None
    req = worker._request  # noqa: SLF001
    assert req.rules == TrimRules(min_uses=5, max_terms=None, allow_digits=True)
    assert req.photo_paths == (photo,)
    assert req.provider_name is None  # organizing was left off
    assert not window._builder_dialog._button.isEnabled()  # noqa: SLF001


def _builder_on_an_export(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    answer: str,
) -> tuple[VocabularyBuilderDialog, list[str]]:
    """Point the builder at a keyword export; return it and the questions it asks from then on."""
    asked: list[str] = []

    def ask(*args: object, **_kwargs: object) -> object:
        asked.append(str(args[2]))
        return getattr(QMessageBox.StandardButton, answer)

    monkeypatch.setattr(QMessageBox, "question", ask)
    monkeypatch.setattr(QThread, "start", lambda *_a, **_k: None)
    export = tmp_path / "export.txt"
    export.write_text("Bird\n", encoding="utf-8")
    dialog = window._builder_dialog  # noqa: SLF001
    dialog._from_photos.setChecked(False)  # noqa: SLF001
    dialog._export.setText(str(export))  # noqa: SLF001
    dialog._output.setText(str(tmp_path / "new.txt"))  # noqa: SLF001
    return dialog, asked


def _pick_in_save_dialog(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Answer the system's save dialog, which asks about replacing on its own, with *path*."""
    picker = SimpleNamespace(getSaveFileName=lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr("photo_tagger.gui.vocabulary_builder.QFileDialog", picker)


@pytest.mark.parametrize("field", ["_output", "_report"])
@pytest.mark.parametrize("folder", ["{tmp}", "~"], ids=["absolute", "home"])
def test_a_build_asks_before_it_replaces_a_file(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    folder: str,
) -> None:
    """The file is meant to be edited by hand, so a second build must not wipe it in silence."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    curated = tmp_path / "curated.txt"
    curated.write_text("Animal|Bird|Osprey\n", encoding="utf-8")
    dialog, asked = _builder_on_an_export(window, tmp_path, monkeypatch, answer="No")
    getattr(dialog, field).setText(f"{folder.format(tmp=tmp_path)}/curated.txt")

    dialog._start()  # noqa: SLF001

    assert len(asked) == 1
    assert "curated.txt" in asked[0]
    assert dialog._job.thread is None  # noqa: SLF001
    assert curated.read_text(encoding="utf-8") == "Animal|Bird|Osprey\n"


def test_the_request_timeout_of_the_window_reaches_the_build(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow server needs more than the default, and the window had no way to give it."""
    dialog, _asked = _builder_on_an_export(window, tmp_path, monkeypatch, answer="No")
    assert dialog._organize_timeout.value() == DEFAULT_ORGANIZE_TIMEOUT_SECONDS  # noqa: SLF001
    dialog._organize_timeout.setValue(1200)  # noqa: SLF001

    dialog._start()  # noqa: SLF001

    assert dialog._job.worker._request.organize_timeout == 1200  # noqa: SLF001, PLR2004


def test_a_build_into_a_new_file_asks_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There is nothing to lose, so there is nothing to ask."""
    dialog, asked = _builder_on_an_export(window, tmp_path, monkeypatch, answer="No")

    dialog._start()  # noqa: SLF001

    assert asked == []
    assert dialog._job.worker is not None  # noqa: SLF001


def test_a_file_picked_in_the_save_dialog_is_asked_about_once(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The system's dialog asked already; that answer covers one build, not every later one."""
    curated = tmp_path / "curated.txt"
    curated.write_text("Osprey\n", encoding="utf-8")
    dialog, asked = _builder_on_an_export(window, tmp_path, monkeypatch, answer="Yes")
    _pick_in_save_dialog(monkeypatch, curated)
    dialog._choose_vocabulary_output()  # noqa: SLF001

    dialog._start()  # noqa: SLF001
    assert asked == []
    dialog._on_finished()  # noqa: SLF001 - the build is over

    dialog._start()  # noqa: SLF001
    assert len(asked) == 1


@pytest.mark.parametrize("before", ["Osprey\n", None], ids=["edited", "created"])
def test_a_file_changed_since_the_save_dialog_is_asked_about(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: str | None,
) -> None:
    """The system's dialog asked about the file as it was then, or not at all about a new one."""
    curated = tmp_path / "curated.txt"
    if before is not None:
        curated.write_text(before, encoding="utf-8")
    dialog, asked = _builder_on_an_export(window, tmp_path, monkeypatch, answer="No")
    _pick_in_save_dialog(monkeypatch, curated)
    dialog._choose_vocabulary_output()  # noqa: SLF001
    curated.write_text("Osprey\nRed Kite\n", encoding="utf-8")

    dialog._start()  # noqa: SLF001

    assert len(asked) == 1
    assert dialog._job.thread is None  # noqa: SLF001


@pytest.mark.parametrize("folder", ["{tmp}/", ""], ids=["absolute", "relative"])
def test_a_build_onto_its_own_keyword_export_is_refused(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    folder: str,
) -> None:
    """The save dialog does not know that the file it offers to replace is the one being read."""
    monkeypatch.chdir(tmp_path)
    dialog, asked = _builder_on_an_export(window, tmp_path, monkeypatch, answer="Yes")
    dialog._export.setText(f"{folder.format(tmp=tmp_path)}export.txt")  # noqa: SLF001
    _pick_in_save_dialog(monkeypatch, tmp_path / "export.txt")
    dialog._choose_vocabulary_output()  # noqa: SLF001

    dialog._start()  # noqa: SLF001

    assert asked == []
    assert "Choose another file" in dialog._status.text()  # noqa: SLF001
    assert dialog._job.thread is None  # noqa: SLF001


@pytest.mark.parametrize(
    "plan",
    [
        PacingPlan(duty_percent=70, max_pause_seconds=480 * 60),
        PacingPlan(duty_percent=70, work_seconds=0.05 * 60),
        PacingPlan(duty_percent=70, work_seconds=0.125 * 60),
        PacingPlan(battery_floor=20, battery_resume=0),
        PacingPlan(battery_floor=0, battery_resume=60),
    ],
    ids=["long-rest", "short-work", "three-decimals", "derived-resume", "resume-without-floor"],
)
def test_the_pacing_dialog_changes_nothing_until_a_field_is_edited(
    window: gui.MainWindow,
    plan: PacingPlan,
) -> None:
    """Runs follow this plan and Save Defaults writes it, though nobody opened the dialog."""
    assert PacingDialog(window, plan).plan == plan


def test_editing_one_pacing_field_keeps_a_long_rest(window: gui.MainWindow) -> None:
    """The dialog can hold every length that the config file can."""
    dialog = PacingDialog(window, PacingPlan(work_seconds=3, max_pause_seconds=480 * 60))

    dialog._duty_spin.setValue(50)  # noqa: SLF001

    assert dialog.plan == PacingPlan(duty_percent=50, work_seconds=3, max_pause_seconds=480 * 60)


def test_save_defaults_writes_back_the_pacing_the_config_file_sets(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save with no edit leaves each number as it is, though the plan is in seconds."""
    pacing = {
        "duty": 70,
        "battery_floor": 20,
        "battery_resume": 0,
        "work_minutes": 0.12,
        "max_pause_minutes": 480,
    }
    config = tmp_path / "config.toml"
    lines = [f"{key} = {value}" for key, value in pacing.items()]
    config.write_text("\n".join(["[pacing]", *lines]), encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    window = gui.MainWindow()
    try:
        window._config_saver.save()  # noqa: SLF001
    finally:
        window.close()

    assert tomllib.loads(config.read_text(encoding="utf-8"))["pacing"] == pacing


def test_window_reads_the_image_size_from_the_config(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured jpeg_dimensions is what the window's runs use."""
    config = tmp_path / "config.toml"
    config.write_text("[inference]\njpeg_dimensions = 896\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    window = gui.MainWindow()
    try:
        assert window._model_image_size == 896  # noqa: SLF001, PLR2004 - window state.
    finally:
        window.close()


def test_keyboard_input_on_the_list_counts_as_time_in_use(window: gui.MainWindow) -> None:
    """A key press in the photo list reaches the activity clock through the input watcher."""
    from PySide6.QtCore import QEvent  # noqa: PLC0415 - the GUI tests import Qt lazily
    from PySide6.QtGui import QKeyEvent  # noqa: PLC0415

    before = window._usage.clock.split(time.monotonic()).engaged  # noqa: SLF001
    QApplication.sendEvent(
        window._tree,  # noqa: SLF001
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier),
    )
    after = window._usage.clock.split(time.monotonic() + 1).engaged  # noqa: SLF001
    assert after > before


def test_connection_bar_isolates_credentials_per_provider(window: gui.MainWindow) -> None:
    """Switching providers never sends one provider's API key or URL to another."""
    bar = window._connection_bar  # noqa: SLF001
    openai_idx = bar._provider.findData("openai")  # noqa: SLF001
    ollama_idx = bar._provider.findData("ollama")  # noqa: SLF001
    bar._provider.setCurrentIndex(openai_idx)  # noqa: SLF001
    bar._url.setText("https://api.openai.com/v1")  # noqa: SLF001
    bar._api_key.setText("sk-secret-openai-key")  # noqa: SLF001

    bar._provider.setCurrentIndex(ollama_idx)  # noqa: SLF001
    assert bar.connection().api_key is None
    assert bar.connection().api_base_url is None

    bar._provider.setCurrentIndex(openai_idx)  # noqa: SLF001
    assert bar.connection().api_key == "sk-secret-openai-key"
    assert bar.connection().api_base_url == "https://api.openai.com/v1"


def test_switching_provider_forgets_the_old_model_list(window: gui.MainWindow) -> None:
    """The listed models belonged to the provider just left."""
    bar = window._connection_bar  # noqa: SLF001
    bar._model.addItems(["llava:latest", "qwen:7b"])  # noqa: SLF001
    bar._model.setCurrentText("llava:latest")  # noqa: SLF001
    bar._provider.setCurrentIndex((bar._provider.currentIndex() + 1) % bar._provider.count())  # noqa: SLF001
    assert bar._model.count() == 0  # noqa: SLF001
    assert bar._model.currentText() == "llava:latest"  # noqa: SLF001


def test_a_language_the_config_file_refused_leaves_the_menu_as_it_was(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The menu showed the new language although the file still held the old one."""
    menu = window._settings_menu  # noqa: SLF001
    monkeypatch.setattr(menu, "_rewrite_config", lambda _rewrite: False)
    before = menu._output_language  # noqa: SLF001

    menu.set_output_language("Klingon")

    assert menu._output_language == before  # noqa: SLF001
    checked = [a for a in menu._output_language_group.actions() if a.isChecked()]  # noqa: SLF001
    assert all("Klingon" not in action.text() for action in checked)


def test_open_logs_creates_the_folder_and_reveals_it(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open logs makes sure the folder exists and hands it to the OS file browser."""
    folder = tmp_path / "logs"
    _patch_gui(monkeypatch, "LOG_FOLDER", folder)
    opened: list[Path] = []
    _patch_gui(
        monkeypatch,
        "QDesktopServices",
        SimpleNamespace(openUrl=lambda url: opened.append(Path(url.toLocalFile())) or True),
    )
    open_logs(window._count)  # noqa: SLF001
    assert folder.is_dir()
    assert opened == [folder]


@pytest.mark.parametrize(
    ("configured", "checked"),
    [("pt-br", "pt_BR"), ("pt_BR.UTF-8", "pt_BR"), ("xx", "auto"), ("auto", "auto")],
)
def test_the_language_menu_checks_the_language_in_effect(
    window: gui.MainWindow,
    tmp_path: Path,
    configured: str,
    checked: str,
) -> None:
    """A code spelled another way, or one no catalog serves, left no entry checked."""
    from photo_tagger.gui.settings_menu import SettingsMenu  # noqa: PLC0415

    menu = SettingsMenu(
        window,
        raw_config={"interface_language": configured},
        defaults=window._defaults,  # noqa: SLF001
        cache_file=tmp_path / "cache.db",
    )

    assert [a.data() for a in menu._language_group.actions() if a.isChecked()] == [checked]  # noqa: SLF001


def test_output_language_custom_value_gets_its_own_checked_entry(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    A language typed via Other...

    joins the menu as a new checked entry above Other.
    """
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))

    window._settings_menu.set_output_language("Swahili")  # noqa: SLF001

    action = window._settings_menu._output_language_actions["Swahili"]  # noqa: SLF001
    assert action.isChecked()
    menu_actions = window._settings_menu._output_language_menu.actions()  # noqa: SLF001
    assert action in menu_actions
    assert menu_actions.index(action) < len(menu_actions) - 1  # above the Other... row
    assert 'output_language = "Swahili"' in target.read_text(encoding="utf-8")


def test_each_field_of_the_window_has_a_name_for_a_screen_reader(window: gui.MainWindow) -> None:
    """Existing and New read alike, as edit fields with no name."""
    fields = [
        *window.findChildren(QLineEdit),
        *window.findChildren(QPlainTextEdit),
        *window.findChildren(QTextEdit),
        *window.findChildren(QTreeWidget),
        *window.findChildren(QListWidget),
    ]
    names = [
        QAccessible.queryAccessibleInterface(field).text(QAccessible.Text.Name)
        for field in fields
        # A dialog of its own, and the text field of an editable box: the box takes its focus.
        if field.window() is window and not isinstance(field.parent(), QComboBox)
    ]
    assert all(names)
    assert len(set(names)) == len(names)
    assert {"Existing title", "New title"} <= set(names)

    # Qt gives a box its value as its name on macOS and Linux, and its label beside it.
    labelled = {label.buddy() for label in window.findChildren(QLabel)}
    boxes = [box for box in window.findChildren(QComboBox) if box.window() is window]
    assert boxes
    assert labelled.issuperset(boxes)


@pytest.mark.parametrize(
    ("label", "dialog"),
    [
        ("Keyword Rules...", "_keyword_rules_dialog"),
        ("Copyright...", "_copyright_dialog"),
        ("Pacing...", "_pacing_dialog"),
    ],
)
def test_settings_menu_entries_open_their_dialogs(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    dialog: str,
) -> None:
    """Each Settings entry reaches the window's own dialog, the one that holds the setting."""
    opened: list[str] = []
    monkeypatch.setattr(getattr(window, dialog), "exec", lambda: opened.append(dialog))
    actions = window._settings_menu.actions()  # noqa: SLF001

    next(action for action in actions if action.text() == label).trigger()

    assert opened == [dialog]
