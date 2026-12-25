# mypy: ignore-errors
"""Headless window tests: the vocabulary, its builder, and the keyword rules."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _census,
    _drain_generation,
    _jpeg,
    _keyword_file,
    _patch_gui,
    _stub_generation,
    _stub_reads,
    _use_services,
)
from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QApplication,
    QMessageBox,
    QPushButton,
)

from photo_tagger import gui
from photo_tagger.gui import (
    workers,
)
from photo_tagger.gui_state.items import PENDING
from photo_tagger.gui_state.runs import GUI_GENERATE_RETRIES
from photo_tagger.settings import load_defaults
from photo_tagger.vocabulary.organize import OrganizeStats
from photo_tagger.vocabulary.trim import KeywordCensus, TrimRules


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_run_generation_hands_the_vocabulary_to_the_worker(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the Keyword rules dialog set is what the run uses."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path))  # noqa: SLF001
    window._keyword_rules_dialog._strict_box.setChecked(True)  # noqa: SLF001
    monkeypatch.setattr(QThread, "start", lambda *_a, **_k: None)

    window.runs.run_generation([window._items[str(photo)]])  # noqa: SLF001

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._options.vocabulary is not None  # noqa: SLF001
    assert worker._options.vocabulary.match("ospreys") == "Osprey"  # noqa: SLF001
    assert worker._options.vocabulary_strict is True  # noqa: SLF001


def test_loading_an_unusable_vocabulary_says_why(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A file with no keywords in it is refused, and the window says so rather than writing."""
    empty = tmp_path / "empty.txt"
    empty.write_text("# just a comment\n", encoding="utf-8")

    window._keyword_rules_dialog.load_vocabulary(empty)  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary is None  # noqa: SLF001
    assert "no keywords" in window._status.text()  # noqa: SLF001
    assert "no keywords" in window._keyword_rules_dialog._vocabulary_label.text()  # noqa: SLF001


def test_keyword_rules_build_button_opens_the_vocabulary_builder(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vocabulary can be built from where it is chosen, without a trip through the Tools menu."""
    opened: list[bool] = []
    monkeypatch.setattr(window._builder_dialog, "exec", lambda: opened.append(True))  # noqa: SLF001
    buttons = window._keyword_rules_dialog.findChildren(QPushButton)  # noqa: SLF001

    next(button for button in buttons if button.text() == "Build...").click()

    assert opened == [True]


def test_the_vocabulary_question_goes_to_the_window_when_the_builder_is_closed(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asked over a closed dialog, the question had no window to sit over."""
    dialog = window._builder_dialog  # noqa: SLF001
    parents: list[object] = []

    def ask(parent: object, *_args: object, **_kwargs: object) -> object:
        parents.append(parent)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", ask)
    dialog.hide()

    dialog._on_done("Built.", 5)  # noqa: SLF001

    assert parents == [window]


def test_generation_summary_reports_what_the_vocabulary_changed(
    window: gui.MainWindow,
) -> None:
    """The closing status line of a run names the rejected terms, not just a count."""
    window.runs._chain.vocabulary_mapped = 2  # noqa: SLF001
    window.runs._chain.vocabulary_dropped = {"Tractor": 3}  # noqa: SLF001

    summary = window.runs._generation_summary()  # noqa: SLF001

    assert summary.startswith("Generation finished.")
    assert "2 keywords rewritten" in summary
    assert "Tractor" in summary


def test_vocabulary_build_worker_reports_an_empty_library(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library with no keywords cannot seed a vocabulary, and no file is written."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: KeywordCensus())
    output = tmp_path / "vocabulary.txt"
    worker = workers.VocabularyBuildWorker([Path("/a.jpg")], None, output, rules=TrimRules())
    failures: list[str] = []
    worker.failed.connect(failures.append)

    worker.run()

    assert "No keywords found" in failures[0]
    assert not output.exists()


def test_vocabulary_build_worker_organizes_when_asked(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optional model pass runs with the chosen provider, and says so in the file."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: _census())
    passed: dict[str, object] = {}

    def fake_organize(result: object, **kwargs: object) -> tuple[object, OrganizeStats]:
        passed.update(kwargs)
        return result, OrganizeStats(model_name="qwen-vl", categories=["Animal"], grouped=1)

    _patch_gui(monkeypatch, "organize", fake_organize)
    output = tmp_path / "vocabulary.txt"
    worker = workers.VocabularyBuildWorker(
        [Path("/a.jpg")],
        None,
        output,
        rules=TrimRules(min_uses=2),
        organize_workers=3,
        provider="lmstudio",
        model="qwen-vl",
    )

    worker.run()

    assert passed["workers"] == 3  # noqa: PLR2004 - the value the dialog was set to
    assert passed["provider_name"] == "lmstudio"
    assert "# Organized by qwen-vl" in output.read_text(encoding="utf-8")


def test_changing_the_metadata_language_reloads_the_vocabulary(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plural folding is English-only, so the lookup index has to be rebuilt for a new language."""
    # The file has to exist: find_config_file ignores a $PHOTO_TAGGER_CONFIG that points at
    # nothing, and the window then falls back to the real ~/.config/photo-tagger/config.toml,
    # which this test would rewrite on the developer's own machine.
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path, "Landschaft\n"))  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary.fold_plurals is True  # noqa: SLF001

    window._settings_menu.set_output_language("German")  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary.fold_plurals is False  # noqa: SLF001


def test_generate_waits_for_a_vocabulary_that_cannot_be_read(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without it, free keywords went to photos meant for its terms only; the CLI stops too."""
    raw = {"output": {"vocabulary": str(tmp_path / "keywords.txt"), "vocabulary_strict": True}}
    w = gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))
    try:
        img = _jpeg(tmp_path / "a.jpg")
        _stub_reads(monkeypatch, keywords=[])
        _use_services(w, _stub_generation(monkeypatch))
        _add_dir(w, {"a": img})
        item = w._items[str(img)]  # noqa: SLF001
        warnings: list[tuple[object, ...]] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))

        w.runs.run_generation([item])

        assert not w.runs.busy()
        assert item.status == PENDING
        assert len(warnings) == 1
        assert "keywords.txt" in str(warnings[0][2])
        assert "Clear" in str(warnings[0][2])

        _keyword_file(tmp_path, "Eagle\n")  # the drive is back
        w.runs.run_generation([item])
        _drain_generation(w)

        assert item.keywords == ["Eagle"]
        assert len(warnings) == 1
    finally:
        monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
        w.close()


def test_the_vocabulary_build_retries_as_often_as_generation_when_unset(
    qapp: QApplication,
) -> None:
    """Without [provider] retries the build keeps the window's count, not the CLI's default."""
    w = gui.MainWindow(raw_config={}, defaults=load_defaults({}))
    try:
        assert w._builder_dialog._retries == GUI_GENERATE_RETRIES  # noqa: SLF001
        assert w._telemetry.telemetry_settings().retries == GUI_GENERATE_RETRIES  # noqa: SLF001
    finally:
        w.close()


def test_clearing_the_vocabulary_writes_keywords_as_they_come(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Clearing is how you get the model's own wording back."""
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path))  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001

    window._keyword_rules_dialog.load_vocabulary(None)  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary_path is None  # noqa: SLF001
    assert window._keyword_rules_dialog._vocabulary_field.text() == ""  # noqa: SLF001
    assert "No vocabulary" in window._keyword_rules_dialog._vocabulary_label.text()  # noqa: SLF001


def test_vocabulary_build_worker_writes_a_file_and_a_report(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build keeps what earns its place and says what it dropped, without touching a photo."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: _census())
    output = tmp_path / "vocabulary.txt"
    report = tmp_path / "dropped.csv"
    worker = workers.VocabularyBuildWorker(
        [Path("/a.jpg")],
        None,
        output,
        rules=TrimRules(min_uses=2),
        report_file=report,
    )
    done: list[tuple[str, int]] = []
    worker.done.connect(lambda message, kept: done.append((message, kept)))

    worker.run()

    text = output.read_text(encoding="utf-8")
    assert "# photo-tagger vocabulary: 3 keywords kept, 1 dropped." in text
    assert "Animal|Bird" in text
    assert "Fluke" not in text
    assert "Fluke,1,rare,used 1x" in report.read_text(encoding="utf-8")
    assert done[0][1] == 3  # noqa: PLR2004 - Animal, Bird, Sunset


def test_vocabulary_build_worker_reads_an_export_too(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalog that is not on this machine is still a source, through its keyword export."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: _census())
    export = tmp_path / "export.txt"
    export.write_text("Osprey\nOsprey\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"
    worker = workers.VocabularyBuildWorker(
        [Path("/a.jpg")],
        export,
        output,
        rules=TrimRules(min_uses=2),
    )

    worker.run()

    text = output.read_text(encoding="utf-8")
    assert "Osprey" in text
    assert "keyword export export.txt" in text
    assert "photo(s)" in text


def test_reopening_the_builder_during_a_build_keeps_its_working_line(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reopened while a build ran, the dialog cleared "Working..." and looked idle."""
    dialog = window._builder_dialog  # noqa: SLF001
    monkeypatch.setattr(dialog, "exec", lambda: None)
    dialog._status.setText("Working...")  # noqa: SLF001
    dialog._job.thread = object()  # noqa: SLF001 - as if a build were running

    dialog.show_for(3)

    assert dialog._status.text() == "Working..."  # noqa: SLF001
    dialog._job.thread = None  # noqa: SLF001


def test_keyword_rules_persist_to_the_config_file(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Save Settings as Defaults carries the rules over to CLI runs too."""
    listing = _keyword_file(tmp_path)
    window._keyword_rules_dialog.load_vocabulary(listing)  # noqa: SLF001
    window._keyword_rules_dialog._strict_box.setChecked(True)  # noqa: SLF001
    window._keyword_rules_dialog._session_gap_box.setValue(45.0)  # noqa: SLF001

    values = window._current_config_values()  # noqa: SLF001

    assert values.vocabulary == listing
    assert values.vocabulary_strict is True
    assert values.session_gap_minutes == 45.0  # noqa: PLR2004 - the value just set
