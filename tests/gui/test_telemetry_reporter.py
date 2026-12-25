# mypy: ignore-errors
"""Headless window tests: the usage reports and the setting that turns them off."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _capture_beacons,
    _drain_generation,
    _drain_save,
    _jpeg,
    _stub_generation,
    _stub_reads,
    _stub_save_helper,
    _use_services,
)
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QMessageBox

from photo_tagger import gui, i18n, metadata, telemetry
from photo_tagger.gui_state.items import (
    Proposal,
)
from photo_tagger.gui_state.vocabulary import HarmonizeResult
from photo_tagger.models import KeywordSet
from photo_tagger.settings import load_defaults


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_telemetry_toggle_defaults_on_and_persists(window: gui.MainWindow) -> None:
    """The Settings toggle reflects the default (on) and persists the choice when changed."""
    action = window._settings_menu._telemetry_action  # noqa: SLF001
    assert action.isCheckable()
    assert action.isChecked() is True  # default: telemetry on, no saved preference yet
    assert window._settings_menu._telemetry_enabled is True  # noqa: SLF001

    action.setChecked(False)  # user turns it off from the menu
    assert window._settings_menu._telemetry_enabled is False  # noqa: SLF001
    assert telemetry.read_gui_pref() is False  # the choice is persisted for next launch


def test_telemetry_toggle_says_when_the_choice_cannot_be_stored(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It said "off", and the next launch sent telemetry again."""
    monkeypatch.setattr(telemetry, "write_gui_pref", lambda **_kw: False)

    window._settings_menu._telemetry_action.setChecked(False)  # noqa: SLF001

    assert window._settings_menu._telemetry_enabled is False  # noqa: SLF001 - for this session
    assert "Could not store" in window._status.text()  # noqa: SLF001


def test_telemetry_toggle_shows_do_not_track_and_checking_it_opts_in(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Under DO_NOT_TRACK the box starts unchecked, since nothing is sent, and checking it opts in.

    A box left checked would claim a send that DO_NOT_TRACK quietly stops.
    """
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    win = gui.MainWindow()
    try:
        action = win._settings_menu._telemetry_action  # noqa: SLF001
        assert action.isChecked() is False
        assert action.isEnabled() is True
        assert "DO_NOT_TRACK" in action.toolTip()

        action.setChecked(True)  # the user opts Photo Tagger in anyway
        assert telemetry.read_gui_pref() is True
        consent = win._settings_menu.consent()  # noqa: SLF001
        assert consent.send is True
        assert consent.reason == telemetry.CONSENT_GUI_OPT_IN
        assert "turned this on here" in " ".join(action.toolTip().split())
    finally:
        win.close()


def test_telemetry_toggle_is_grayed_out_under_an_environment_opt_out(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PHOTO_TAGGER_TELEMETRY=0 cannot be undone from the menu, so the toggle cannot pretend to."""
    monkeypatch.setenv("PHOTO_TAGGER_TELEMETRY", "0")
    win = gui.MainWindow()
    try:
        action = win._settings_menu._telemetry_action  # noqa: SLF001
        assert action.isChecked() is False
        assert action.isEnabled() is False
        assert "PHOTO_TAGGER_TELEMETRY" in action.toolTip()
    finally:
        win.close()


def test_close_flushes_telemetry_beacon(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Closing the window sends the session beacon and waits for it.

    The process exits right after closeEvent; a beacon still on its daemon thread would die with the
    process, so the GUI beacon would be silently lost on every run.
    """
    sent: list[object] = []
    flushed: list[list[object]] = []

    def fake_emit(event: object, **_kwargs: object) -> object:
        sent.append(event)
        return f"thread for {type(event).__name__}"

    monkeypatch.setattr(telemetry, "emit", fake_emit)
    monkeypatch.setattr(telemetry, "flush", lambda threads: flushed.append(list(threads)))
    window.close()

    assert [type(event) for event in sent] == [telemetry.SessionInfo]
    assert sent[0].interface == "gui"  # type: ignore[attr-defined]
    assert flushed == [[None, "thread for SessionInfo"]], "close waits for what it sent"


def test_close_beacon_reports_session_tagged_count_and_fields(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session beacon reports the generated-photo count and both languages."""
    runs: list[telemetry.SessionInfo] = []
    monkeypatch.setattr(telemetry, "emit", lambda run, **_: runs.append(run))
    monkeypatch.setattr(i18n, "current_language", lambda: "pt_BR")

    img_a = _jpeg(tmp_path / "a.jpg")
    img_b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": img_a, "b": img_b})
    for img in (img_a, img_b):
        window.runs._on_file_done(  # noqa: SLF001
            Proposal(
                path=img,
                existing_title=None,
                existing_description=None,
                existing_keywords=KeywordSet(),
                title="T",
                description="D",
                keywords=["K"],
            ),
        )
    window._settings_menu._output_language = "German"  # noqa: SLF001

    window.close()

    assert len(runs) == 1
    assert runs[0].photos_generated == 2  # noqa: PLR2004 - two distinct photos this session
    assert runs[0].output_language == "German"
    assert runs[0].ui_language == "pt_BR"


def test_a_generation_sends_one_run_beacon_when_it_ends(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate on two photos: one run beacon at the end, with its trigger and its counts."""
    sent = _capture_beacons(monkeypatch)
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].hint = "The bird is an eagle"  # noqa: SLF001

    window.runs.generate()
    _drain_generation(window)

    runs = [event for event in sent if isinstance(event, telemetry.RunInfo)]
    assert len(runs) == 1
    run = runs[0]
    assert (run.job, run.trigger, run.batch_size, run.success_count) == ("generate", "batch", 2, 2)
    assert run.outcome == telemetry.OUTCOME_OK
    assert run.gui is not None
    assert run.gui.hinted == 1
    assert run.settings is not None
    assert run.settings.cache is True
    assert window._usage.features["generate"] == 1  # noqa: SLF001


def test_closing_mid_run_reports_the_run_cancelled_and_then_the_session(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window closed while a run is open sends that run as cancelled before the session."""
    sent: list[object] = []
    monkeypatch.setattr(telemetry, "emit", lambda event, **_k: sent.append(event) or event)
    flushed: list[list[object]] = []
    monkeypatch.setattr(telemetry, "flush", lambda threads: flushed.append(list(threads)))
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    window.start_run("generate", "batch", [window._items[str(a)]])  # noqa: SLF001

    window.close()

    assert [type(event) for event in sent] == [telemetry.RunInfo, telemetry.SessionInfo]
    assert sent[0].outcome == telemetry.OUTCOME_CANCELLED  # type: ignore[attr-defined]
    assert flushed == [sent]


def test_the_launch_beacon_describes_the_screen(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window opening reports its startup time, settings, and display facts."""
    sent = _capture_beacons(monkeypatch)
    window.report_launch(1.25)
    launch = sent[0]
    assert isinstance(launch, telemetry.LaunchInfo)
    assert launch.startup_seconds == 1.25  # noqa: PLR2004 - what was passed
    assert launch.display is not None
    assert launch.display.qt_version
    assert "x" in launch.display.screen
    assert launch.settings is not None


def test_harmonized_keywords_do_not_count_as_edits(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Shoot harmonization rewrites the proposal itself, so a save does not see a manual edit."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="T",
            description="D",
            keywords=["Ospreys"],
        ),
    )
    window.runs._on_harmonize_done(  # noqa: SLF001
        HarmonizeResult(keywords={str(a): ["Osprey"]}, sessions=1),
    )
    item = window._items[str(a)]  # noqa: SLF001
    assert item.keywords == ["Osprey"]
    assert item.proposal is not None
    assert list(item.proposal.keywords) == ["Osprey"]


def test_gui_telemetry_reports_configured_inference_and_prompt_settings(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """GUI telemetry reflects [inference], retries, max_keywords, and prompt_file from config."""
    prompt_file = tmp_path / "custom.txt"
    prompt_file.write_text("Custom prompt", encoding="utf-8")
    raw = {
        "provider": {"retries": 5},
        "inference": {"temperature": 0.25, "jpeg_quality": 92, "max_tokens": 1024},
        "output": {"max_keywords": 12},
        "artifacts": {"prompt_file": str(prompt_file)},
    }
    w = gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))
    try:
        snap = w._telemetry.telemetry_settings()  # noqa: SLF001
        assert snap.retries == 5  # noqa: PLR2004
        assert w._builder_dialog._retries == 5  # noqa: SLF001, PLR2004
        assert snap.temperature == pytest.approx(0.25)
        assert snap.jpeg_quality == 92  # noqa: PLR2004
        assert snap.max_tokens == 1024  # noqa: PLR2004
        assert snap.max_keywords == 12  # noqa: PLR2004
        assert snap.custom_prompt is True
    finally:
        w.close()


def test_the_telemetry_notice_counts_as_shown_only_once_its_dialog_closed(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Marked before the dialog, a crash while it was open hid the disclosure for good."""
    due_while_open: list[bool] = []
    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda _self: due_while_open.append(telemetry.notice_due(interface="gui")),
    )

    window.maybe_show_telemetry_notice()

    assert due_while_open == [True]
    assert telemetry.notice_due(interface="gui") is False


def test_the_telemetry_notice_opens_the_page_that_names_what_is_sent(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A look at the page is no answer: the dialog comes back, and only then is it decided."""
    answers = ["Show Details", "Keep Enabled"]
    pages: list[str] = []

    def press(box: QMessageBox) -> None:
        label = answers.pop(0)
        next(button for button in box.buttons() if button.text() == label).click()

    monkeypatch.setattr(QMessageBox, "exec", press)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: pages.append(url.toString()))
    choice = telemetry.read_gui_pref()

    window.maybe_show_telemetry_notice()

    assert pages == ["https://docs.tagger.photo/telemetry/"]
    assert answers == []
    assert telemetry.read_gui_pref() == choice  # nothing was turned off


def test_telemetry_toggle_reflects_saved_off_preference(qapp: QApplication) -> None:
    """A window built after the user disabled telemetry comes up unchecked."""
    telemetry.write_gui_pref(enabled=False)
    win = gui.MainWindow()
    try:
        assert win._settings_menu._telemetry_enabled is False  # noqa: SLF001
        assert win._settings_menu._telemetry_action.isChecked() is False  # noqa: SLF001
    finally:
        win.close()


def test_a_batch_save_counts_what_was_changed_by_hand(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save Selected is a run of its own, and its review counts the edited title."""
    sent = _capture_beacons(monkeypatch)
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)
    _add_dir(window, {"a": a})
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Eagle",
            description="An eagle.",
            keywords=["Eagle"],
        ),
    )
    window._items[str(a)].title = "Bald Eagle"  # noqa: SLF001 - the user's own correction

    window.runs.saves.save_selected()
    _drain_save(window)

    runs = [event for event in sent if isinstance(event, telemetry.RunInfo)]
    assert [run.job for run in runs] == ["save"]
    assert runs[0].review is not None
    assert (runs[0].review.saved, runs[0].review.edited_title) == (1, 1)
