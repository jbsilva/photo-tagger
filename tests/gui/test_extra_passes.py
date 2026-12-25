# mypy: ignore-errors
"""Headless window tests: the passes a batch chains (retry, second ask, harmonize, save)."""

import os
from dataclasses import replace
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _begin_batch,
    _capture_beacons,
    _drain_harmonize,
    _jpeg,
    _patch_gui,
    _pump_until,
    _ready_pair_for_autosave,
    _select,
    _services,
    _stub_generation,
    _stub_reads,
    _two_ready_photos,
    _unwrapped,
    _use_services,
    _window_with_missing_prompt,
)
from PySide6.QtWidgets import QApplication, QMessageBox

from photo_tagger import gui, metadata
from photo_tagger.errors import ProviderError
from photo_tagger.gui_state.items import (
    FAILED,
    READY,
    SAVED,
    Proposal,
)
from photo_tagger.gui_state.runs import EXTRA_PASSES, RERUN_FAILED, RERUN_MIXED_SCRIPT
from photo_tagger.gui_state.usage import JOB_GENERATE, TRIGGER_BATCH
from photo_tagger.models import KeywordSet


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_an_extra_pass_asks_in_the_language_its_batch_began_with(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A language picked while a batch runs is for the next batch, not for its retry pass."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    window._settings_menu._output_language = "German"  # noqa: SLF001
    window.runs.run_generation([item])
    window.runs._teardown_thread()  # noqa: SLF001
    window._settings_menu._output_language = "French"  # noqa: SLF001 - changed mid-run

    window.runs.run_generation([item], extra_pass=RERUN_FAILED)

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._options.output_language == "German"  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001


def test_harmonizing_makes_a_shoot_agree_with_itself(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two frames of one bird stop landing in the catalog as two keywords."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Osprey"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Ospreys"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001

    assert window.runs._start_harmonize() is True  # noqa: SLF001
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Osprey"]  # noqa: SLF001
    assert "harmonized" in window._status.text()  # noqa: SLF001


@pytest.mark.parametrize("in_batch", [0, 1])
def test_a_chained_harmonization_leaves_photos_outside_its_batch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_batch: int,
) -> None:
    """The chain after a run changes that run's photos, not every proposal in the window."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Osprey"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Ospreys"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    mine, other = (a, b) if in_batch == 0 else (b, a)
    before = list(window._items[str(other)].keywords)  # noqa: SLF001
    window.runs._chain.generated_keys = [str(mine)]  # noqa: SLF001 - a batch of one

    assert window.runs._start_harmonize(announce=False, chained=True)  # noqa: SLF001
    _drain_harmonize(window)

    # One of the two spellings loses the vote; only a photo of the batch may be the one to change.
    assert window._items[str(other)].keywords == before  # noqa: SLF001


def test_cancel_during_a_manual_harmonize_keeps_the_keywords(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel drops what harmonization found, and says so instead of reporting a harmonize."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Osprey"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Ospreys"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001

    window.runs.harmonize_now()
    window.runs.cancel()
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Ospreys"]  # noqa: SLF001
    assert window._status.text().startswith("Cancelled")  # noqa: SLF001
    assert not window.runs.busy()
    assert window.runs._chain_cancelled is False  # noqa: SLF001


def test_harmonize_now_needs_a_session_gap(window: gui.MainWindow) -> None:
    """Without a gap there are no shoots to harmonize, so the window says what to set."""
    window._keyword_rules_dialog._session_gap_box.setValue(0.0)  # noqa: SLF001

    window.runs.harmonize_now()

    assert window.runs._harmonize_job.thread is None  # noqa: SLF001
    assert "session gap" in window._status.text()  # noqa: SLF001


def test_harmonizing_with_nothing_generated_says_so(window: gui.MainWindow) -> None:
    """Harmonization works on proposals, so an empty list is a nudge rather than a no-op."""
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001

    assert window.runs._start_harmonize() is False  # noqa: SLF001
    assert "generate some photos first" in window._status.text()  # noqa: SLF001


def test_a_finished_run_harmonizes_when_a_gap_is_set(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI harmonizes inside the run; the window does it to the proposals, before review."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    window.runs._chain.generated_keys = [str(a), str(b)]  # noqa: SLF001

    window.runs._after_generation()  # noqa: SLF001
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Sunset"]  # noqa: SLF001


def test_a_chained_harmonize_uses_the_gap_its_batch_began_with(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning harmonization off mid-run is for the next batch; this one still harmonizes."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    plan = window.runs._generation_plan(  # noqa: SLF001
        "prompt",
        use_cache=True,
        trigger=TRIGGER_BATCH,
        paths=[a, b],
    )
    batch = [window._items[str(a)], window._items[str(b)]]  # noqa: SLF001
    window.runs._chain.begin(batch, use_cache=True, plan=plan)  # noqa: SLF001
    window._keyword_rules_dialog._session_gap_box.setValue(0.0)  # noqa: SLF001 - changed mid-run

    window.runs._after_generation()  # noqa: SLF001
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Sunset"]  # noqa: SLF001


def test_a_chained_harmonize_keeps_what_the_generation_reported(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no save to carry them, the vocabulary notes must survive the harmonization line."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    batch = [window._items[str(a)], window._items[str(b)]]  # noqa: SLF001
    window.runs._chain.begin(batch, use_cache=True)  # noqa: SLF001
    window.runs._chain.vocabulary_mapped = 2  # noqa: SLF001

    window.runs._after_generation()  # noqa: SLF001
    _drain_harmonize(window)

    text = window._status.text()  # noqa: SLF001
    assert "harmonized" in text
    assert "2 keywords rewritten" in text


def test_a_chained_harmonize_raises_the_alert_when_it_ends(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The alert came at the end of generation, before the harmonization it chained had run."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    plan = window.runs._generation_plan(  # noqa: SLF001
        "prompt",
        use_cache=True,
        trigger=TRIGGER_BATCH,
        paths=[a, b],
    )
    batch = [window._items[str(a)], window._items[str(b)]]  # noqa: SLF001
    window.runs._chain.begin(batch, use_cache=True, plan=plan)  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001
    assert raised == []  # the shoot is still to be harmonized

    _drain_harmonize(window)
    assert len(raised) == 1
    assert "harmonized" in raised[0]


def test_generating_leaves_saving_to_the_user_by_default(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review-before-write stays the default, so a plain run writes nothing by itself."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._autosave_action.setChecked(False)  # noqa: SLF001
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == []
    assert window._items[str(a)].status == READY  # noqa: SLF001


def test_the_toggle_renames_both_generate_buttons(
    window: gui.MainWindow,
) -> None:
    """A button that is about to write has to say so before it is pressed."""
    assert window._run_bar.generate_button.text() == "Generate Selected"  # noqa: SLF001
    assert window._detail.generate_button.text() == "Generate This Photo"  # noqa: SLF001

    window._autosave_action.setChecked(True)  # noqa: SLF001

    assert window._run_bar.generate_button.text() == "Generate and Save Selected"  # noqa: SLF001
    assert window._detail.generate_button.text() == "Generate and Save This Photo"  # noqa: SLF001
    # And the tooltip spells out what that write covers, the way the Save buttons do.
    assert "keywords" in window._run_bar.generate_button.toolTip()  # noqa: SLF001

    window._autosave_action.setChecked(False)  # noqa: SLF001

    assert window._run_bar.generate_button.text() == "Generate Selected"  # noqa: SLF001


def test_an_unwritable_run_reports_instead_of_saving_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coming back to a finished batch that wrote nothing must not be a silent surprise."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == []
    assert "Pick at least one field" in window._status.text()  # noqa: SLF001


def test_an_unattended_run_retries_what_failed_before_saving(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo lost to a model server that blinked must not sit unwritten until someone looks."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])  # both were in the run
    window._items[str(b)].status = FAILED  # noqa: SLF001
    runs: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: runs.append([i.path for i in items]),
    )
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._after_generation()  # noqa: SLF001 - the step a finished run takes next

    assert "Retrying 1 photo that failed" in window._status.text()  # noqa: SLF001
    assert saved == []  # the save waits for the retry
    assert window.runs._pass_timer.isActive()  # noqa: SLF001 - the pause before the pass
    window.runs._run_pending_pass()  # noqa: SLF001 - fire the queued pass without its wait
    assert runs == [[b]]


def test_an_unattended_run_asks_again_for_mixed_writing_systems(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second answer usually comes back in one script, and nobody is there to ask for it."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].foreign_terms = ["陶笛"]  # noqa: SLF001
    runs: list[tuple[list[Path], bool]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **kw: runs.append(([i.path for i in items], kw.get("refresh", False))),
    )
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._after_generation()  # noqa: SLF001

    assert "Retrying 1 photo that mixed writing systems" in window._status.text()  # noqa: SLF001
    assert saved == []  # the save waits for the answer
    window.runs._run_pending_pass()  # noqa: SLF001

    # Refreshed, not cached: the answer it is unhappy with is the one in the cache.
    assert runs == [([b], True)]


def test_a_mixed_photo_whose_second_ask_fails_is_saved_with_its_first_answer(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second ask is a bonus: a server that drops out of it must not cost the photo its save."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    item = window._items[str(b)]  # noqa: SLF001
    item.title, item.foreign_terms = "Decorated陶笛", ["陶笛"]
    window.start_run(JOB_GENERATE, TRIGGER_BATCH, [window._items[str(a)], item])  # noqa: SLF001
    sent = _capture_beacons(monkeypatch)

    def server_down(*_args: object, **_kwargs: object) -> object:
        message = "the server went away"
        raise ProviderError(message)

    _use_services(window, replace(_stub_generation(monkeypatch), create_agent=server_down))
    written: dict[Path, object] = {}

    def fake_write(path: Path, *_args: object, **kwargs: object) -> bool:
        written[path] = kwargs["title"]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)

    window.runs._after_generation()  # noqa: SLF001
    window.runs._pass_timer.stop()  # noqa: SLF001
    window.runs._run_pending_pass()  # noqa: SLF001 - without its wait
    _pump_until(lambda: not window.runs.busy())

    assert written == {a: "T", b: "Decorated陶笛"}
    assert (item.status, item.error) == (SAVED, "")
    assert item.foreign_terms == ["陶笛"]  # still marked for whoever looks later
    assert "Saved 2 of 2" in window._status.text()  # noqa: SLF001
    [run] = sent
    # Telemetry must not count the photo as failed either.
    assert (run.gui.mixed_pass, run.gui.saved) == (1, 2)
    assert (run.failure_count, run.failure_kinds) == (0, "")


def test_a_fix_typed_during_the_pause_keeps_its_photo_out_of_the_extra_pass(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The open pane holds uncommitted text: the pass must look at it, or it overwrites the fix."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    item = window._items[str(b)]  # noqa: SLF001
    item.title = "Decorated陶笛"
    item.foreign_terms = ["陶笛"]
    _select(window, window._tree.leaf_for(b))  # noqa: SLF001
    runs: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_kw: runs.append([i.path for i in items]),
    )
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)

    window.runs._after_generation()  # noqa: SLF001
    window._detail._title.setText("Decorated Ocarina")  # noqa: SLF001 - typed in the 5 s pause
    window.runs._run_pending_pass()  # noqa: SLF001

    assert runs == []
    assert item.title == "Decorated Ocarina"


def test_an_automatic_retry_keeps_what_was_typed_since_the_batch_began(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry noted the edit as its own start, so the answer replaced it and was saved."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    item = window._items[str(a)]  # noqa: SLF001
    window.runs._mark_items_working([item])  # noqa: SLF001
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    window._detail._title.setText("Typed by hand")  # noqa: SLF001
    window._detail.commit()  # noqa: SLF001
    item.status = FAILED

    window.runs._mark_items_working([item])  # noqa: SLF001 - the retry pass
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Model title",
            description="Desc.",
            keywords=["Eagle"],
        ),
    )

    assert item.title == "Typed by hand"
    assert "title" in item.edited_fields


def test_the_failed_pass_runs_before_the_mixed_script_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo that failed has no text yet, so its retry can only make more work for the other."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(a)].foreign_terms = ["陶笛"]  # noqa: SLF001
    window._items[str(b)].status = FAILED  # noqa: SLF001

    chain = window.runs._chain  # noqa: SLF001
    wants_save = window.runs.wants_chained_save()
    assert chain.next_pass(window._items, wants_save=wants_save) == RERUN_FAILED  # noqa: SLF001
    chain.passes_done.add(RERUN_FAILED)  # as starting it would
    assert chain.next_pass(window._items, wants_save=wants_save) == RERUN_MIXED_SCRIPT  # noqa: SLF001


def test_a_reviewed_run_leaves_the_mixed_script_call_to_you(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed script is right when the photo shows the text, and only you can tell."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._autosave_action.setChecked(False)  # noqa: SLF001
    _begin_batch(window, [str(a)])
    window._items[str(a)].foreign_terms = ["陶笛"]  # noqa: SLF001

    assert window.runs._start_extra_pass() is False  # noqa: SLF001


def test_the_retry_pass_keeps_the_batch_tallies(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The closing line is the batch's, so a second pass over two photos must not reset it."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    services = _stub_generation(monkeypatch)
    _use_services(window, services)  # so the background worker does no real I/O
    _begin_batch(window, [str(a), str(b)])
    window.runs._chain.vocabulary_mapped = 7  # noqa: SLF001 - what the first pass rewrote

    window.runs.run_generation([window._items[str(b)]], extra_pass=True)  # noqa: SLF001

    assert window.runs._chain.vocabulary_mapped == 7  # noqa: SLF001, PLR2004 - still the batch's tally
    assert window.runs._generated_keys == [str(a), str(b)]  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the pass started


def test_the_retry_pass_happens_once_per_batch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that is simply down must not turn one batch into an endless loop."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].status = FAILED  # noqa: SLF001
    monkeypatch.setattr(window.runs, "run_generation", lambda _items, **_k: None)

    assert window.runs._start_extra_pass() is True  # noqa: SLF001
    # Still failing, but that was its one go.
    assert window.runs._start_extra_pass() is False  # noqa: SLF001

    # A fresh run is a fresh batch, so it gets its own passes again.
    _begin_batch(window, [str(a), str(b)])
    assert window.runs._start_extra_pass() is True  # noqa: SLF001


def test_a_reviewed_run_leaves_retrying_to_the_retry_button(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the toggle off you are at the keyboard, so a second round of calls is your call."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._autosave_action.setChecked(False)  # noqa: SLF001
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].status = FAILED  # noqa: SLF001

    assert window.runs._start_extra_pass() is False  # noqa: SLF001


def test_an_extra_pass_carries_on_when_its_photos_are_gone(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chain must reach the save even if the photos it queued left the list meanwhile."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )
    window.runs._chain.passes_done = set(EXTRA_PASSES)  # noqa: SLF001 - both passes already ran
    window.runs._pending_pass = "failed"  # noqa: SLF001 - the pass the pause was for

    window.runs._run_pending_pass()  # noqa: SLF001

    assert saved == [[a, b]]


def test_retry_stays_off_while_a_chain_holds_the_window(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A click in the pause before an extra pass would be ignored, so the button says so."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window._items[str(img)].status = FAILED  # noqa: SLF001
    window._run_bar.retry_button.setEnabled(False)  # noqa: SLF001
    window.runs._pending_pass = RERUN_FAILED  # noqa: SLF001

    window.update_status()
    window.runs._pending_pass = None  # noqa: SLF001

    assert window._run_bar.retry_button.isEnabled() is False  # noqa: SLF001


def test_the_steps_a_generation_still_owes_keep_the_window_busy(window: gui.MainWindow) -> None:
    """
    The pause before an extra pass, and harmonization, belong to the run that just ended.

    A click or a watch batch landing there used to start a run the chain then carried on inside.
    """
    assert window.runs.busy() is False
    window.runs._pending_pass = "failed"  # noqa: SLF001
    assert window.runs.busy() is True
    window.runs._pending_pass = None  # noqa: SLF001
    window.runs._harmonize_job.thread = object()  # type: ignore[assignment]  # noqa: SLF001
    try:
        assert window.runs.busy() is True
    finally:
        window.runs._harmonize_job.thread = None  # noqa: SLF001


def test_an_extra_pass_follows_the_batch_choice_to_skip_the_cache(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After Skip Cache, the retry pass must not replay the cached answer the user skipped."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.status = FAILED
    window._autosave_action.setChecked(True)  # noqa: SLF001 - the passes serve a chained save
    _begin_batch(window, [str(img)])
    window.runs._chain.batch_uses_cache = False  # noqa: SLF001
    window.runs._pending_pass = "failed"  # noqa: SLF001 - the retry pass (RERUN_FAILED)
    runs: list[dict[str, object]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda _items, **kwargs: runs.append(kwargs),
    )

    window.runs._run_pending_pass()  # noqa: SLF001

    assert runs
    assert runs[0]["use_cache"] is False


def test_cancel_during_the_pause_ends_the_chain(window: gui.MainWindow) -> None:
    """Cancel between the chain's steps runs no pass and no save, and frees the buttons."""
    window.runs._pending_pass = "failed"  # noqa: SLF001
    window.runs._pass_timer.start()  # noqa: SLF001 - the pause the pass waits out
    window.runs._hold_for_chain()  # noqa: SLF001
    assert not window._run_bar.generate_button.isEnabled()  # noqa: SLF001
    assert window._run_bar.cancel_button.isEnabled()  # noqa: SLF001

    window.runs.cancel()

    assert window.runs._pending_pass is None  # noqa: SLF001
    # Stopped, so it cannot start the pass of a run begun within the pause.
    assert not window.runs._pass_timer.isActive()  # noqa: SLF001
    assert window.runs.busy() is False
    assert window._run_bar.generate_button.isEnabled()  # noqa: SLF001
    window.runs._run_pending_pass()  # noqa: SLF001 - the timer firing later changes nothing
    assert window.runs.busy() is False


def test_an_extra_pass_without_its_prompt_file_ends_the_run(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window comes back, the run's beacon closes, and the watch takes what it queued."""
    w = _window_with_missing_prompt(tmp_path)
    try:
        img = _jpeg(tmp_path / "a.jpg")
        _stub_reads(monkeypatch, keywords=[])
        _add_dir(w, {"a": img})
        monkeypatch.setattr(QMessageBox, "warning", lambda *_a: None)
        item = w._items[str(img)]  # noqa: SLF001
        item.status = FAILED
        w._autosave_action.setChecked(True)  # noqa: SLF001 - the passes serve a chained save
        w.runs._chain.begin([item], use_cache=True, autosave=True)  # noqa: SLF001
        w.start_run(JOB_GENERATE, TRIGGER_BATCH, [item])
        assert w.runs._start_extra_pass()  # noqa: SLF001
        w.runs._hold_for_chain()  # noqa: SLF001
        taken: list[bool] = []
        monkeypatch.setattr(w._watch, "take_queued", lambda: taken.append(True))  # noqa: SLF001

        w.runs._pass_timer.stop()  # noqa: SLF001
        w.runs._run_pending_pass()  # noqa: SLF001

        assert not w.runs.busy()
        assert w._run_bar.generate_button.isEnabled()  # noqa: SLF001
        assert w._usage.run is None  # noqa: SLF001
        assert taken == [True]
    finally:
        w.close()


def test_save_after_generating_writes_the_run_it_just_finished(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unattended batch: the photos a run generated are written without a second click."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._continue_after_run()  # noqa: SLF001

    # Only the run's own photo: a proposal left over from an earlier one is still for review.
    assert saved == [[a]]
    assert window.runs._generated_keys == []  # noqa: SLF001 - and it cannot be written twice


def test_a_cancelled_run_writes_nothing_even_with_save_after_generating(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel means stop, not "write the part that finished"."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )
    window.runs._cancelling = True  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001

    assert saved == []


def test_the_generate_tooltip_names_what_a_chained_save_writes(
    window: gui.MainWindow,
) -> None:
    """The mode's whole risk is writing something you did not mean to, so the button says it."""
    window._autosave_action.setChecked(True)  # noqa: SLF001
    window._save_options_menu.write_description.setChecked(False)  # noqa: SLF001

    tip = _unwrapped(window._run_bar.generate_button.toolTip())  # noqa: SLF001

    assert "as Save Selected would" in tip
    assert "Currently writes title, keywords" in tip
    assert "Save Options" in tip


def test_turning_the_toggle_on_with_nothing_to_write_says_so(
    window: gui.MainWindow,
) -> None:
    """Promising an unattended write the save options cannot make is worth catching early."""
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)

    window._autosave_action.setChecked(True)  # noqa: SLF001

    assert "Pick at least one field" in window._status.text()  # noqa: SLF001


def test_fields_unchecked_during_a_chained_save_keep_its_tally(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save had written; the "pick a field" line that replaced its tally was about nothing."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)
    window.runs._continue_after_run()  # noqa: SLF001 - starts the chained save
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)
    window._status.setText("Saved 2 photos.")  # noqa: SLF001 - the save's tally

    window.runs._continue_after_run()  # noqa: SLF001 - the chain after the save

    assert window._status.text() == "Saved 2 photos."  # noqa: SLF001


def test_a_chained_save_carries_what_the_run_wants_reviewed(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save's tally replaces the generation's line, so it has to say what that line said."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._items[str(a)].foreign_terms = ["陶笛"]  # noqa: SLF001
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)

    window.runs._continue_after_run()  # noqa: SLF001
    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert "mixes writing systems" in window._status.text()  # noqa: SLF001
    assert window.runs.saves.note == ""  # consumed, so the next save starts clean


def test_a_chained_save_raises_one_alert_for_the_whole_job(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate-and-save is one job to the user, so the finished write is the one alert."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001
    assert raised == []  # the run is not over: its photos are still to be written

    window.runs.saves._on_save_finished()  # noqa: SLF001
    assert raised == ["Saved 0 of 0 checked photos."]


def test_save_after_generating_persists_to_the_config_file(
    window: gui.MainWindow,
) -> None:
    """Set once for overnight runs, and the next launch still knows it."""
    window._autosave_action.setChecked(True)  # noqa: SLF001

    assert window._current_config_values().save_after_generating is True  # noqa: SLF001


def test_a_window_built_from_that_config_comes_up_ready_to_write(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The saved choice is back before the first click, button label and all."""
    _patch_gui(monkeypatch, "load_config", lambda: {"gui": {"save_after_generating": True}})
    win = gui.MainWindow()
    try:
        assert win._autosave_action.isChecked() is True  # noqa: SLF001
        assert win._run_bar.generate_button.text() == "Generate and Save Selected"  # noqa: SLF001
    finally:
        win.close()


def test_a_pending_pass_is_dropped_when_autosave_was_turned_off_meanwhile(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The passes exist for a run that saves by itself; switched off in the pause, none runs."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window._items[str(img)].status = FAILED  # noqa: SLF001
    window.runs._generated_keys = [str(img)]  # noqa: SLF001
    window.runs._pending_pass = RERUN_FAILED  # noqa: SLF001
    monkeypatch.setattr(window.runs, "run_generation", lambda *_a, **_k: pytest.fail("no pass"))
    monkeypatch.setattr(window.runs, "_after_generation", lambda: None)

    window.runs._run_pending_pass()  # noqa: SLF001


def test_manual_harmonize_does_not_trigger_autosave(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tools > Harmonize Shoots Now finishes cleanly without triggering Save After Generating."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    window.runs._generated_keys = [str(a)]  # noqa: SLF001
    window._autosave_action.setChecked(True)  # noqa: SLF001
    window.runs._harmonize_chained = False  # noqa: SLF001
    saved: list[object] = []
    monkeypatch.setattr(window.runs.saves, "write", saved.append)

    window.runs._on_harmonize_finished()  # noqa: SLF001

    assert saved == []
    assert window._run_bar.generate_button.isEnabled()  # noqa: SLF001
