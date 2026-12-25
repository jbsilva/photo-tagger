# mypy: ignore-errors
"""Headless tests of the PySide6 window: the folder watch."""

import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import fake_agent


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _begin_batch,
    _capture_write,
    _drain_open,
    _FakeScanThread,
    _gated_agent,
    _jpeg,
    _patch_gui,
    _pump_until,
    _run_undo,
    _save_two_photos,
    _select,
    _settled,
    _SharedPacer,
    _stub_generation,
    _stub_reads,
    _stub_save_helper,
    _two_ready_photos,
    _use_services,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QMessageBox,
)

from photo_tagger import gui, metadata
from photo_tagger.cache import open_memory_cache
from photo_tagger.errors import PromptFileError, ProviderError
from photo_tagger.gui import (
    workers,
)
from photo_tagger.gui.watch_dialog import WatchDialog
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
    WORKING,
    PhotoItem,
)
from photo_tagger.gui_state.runs import (
    RERUN_FAILED,
    GenerateOptions,
    WatchMemory,
    WatchSettings,
)
from photo_tagger.gui_state.usage import (
    TRIGGER_BATCH,
    TRIGGER_WATCH,
)
from photo_tagger.metadata import FIELD_TITLE, WriteResult
from photo_tagger.settings import load_defaults
from photo_tagger.watch import PhotoRetries


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_after_an_undo_the_photo_buttons_and_a_queued_watch_batch_come_back(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Told of the undo while it was busy, the window turned the buttons off for good."""
    a, _b = _save_two_photos(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    taken: list[bool] = []
    monkeypatch.setattr(window._watch, "take_queued", lambda: taken.append(True))  # noqa: SLF001
    window._undo_dialog.refresh()  # noqa: SLF001

    _run_undo(window, dry_run=False)

    # The undo rewrote the open photo, which is read again: its fields and buttons wait for that
    # read, or what was typed meanwhile would be lost to it (REV5-03).
    if window.review._open_reads_job.running:  # noqa: SLF001
        assert not window._detail.save_button.isEnabled()  # noqa: SLF001
    _drain_open(window)
    assert window._detail.save_button.isEnabled()  # noqa: SLF001
    assert window._detail.generate_button.isEnabled()  # noqa: SLF001
    assert taken == [True]


def test_watch_worker_emits_a_batch_and_stops(qapp: QApplication, tmp_path: Path) -> None:
    """The worker hands finished photos to the window and ends when it is told to."""
    photo = _settled(tmp_path / "a.jpg")
    worker = workers.WatchWorker(
        WatchSettings(folders=(tmp_path,), extensions="jpg", interval=0.0, settle=0.0),
    )
    batches: list[list[Path]] = []
    worker.batch.connect(lambda paths: (batches.append(paths), worker.stop()))

    worker.run()

    assert batches == [[photo]]


def test_a_detached_watch_cannot_reach_the_next_one(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A late batch or finish from a watch the timeout let go must not touch a newer watch."""
    stale = workers.WatchWorker(
        WatchSettings(folders=(tmp_path,), extensions="jpg", interval=0.0, settle=0.0),
    )
    batches: list[object] = []
    stale.batch.connect(batches.append)  # a slot outside the window stays connected
    stale.batch.connect(window._watch._on_batch)  # noqa: SLF001
    stale.finished.connect(window._watch._on_finished)  # noqa: SLF001
    stale_thread = _FakeScanThread(finishes_in_time=False)
    window._watch._job.thread = stale_thread  # noqa: SLF001
    window._watch._job.worker = stale  # noqa: SLF001
    window._watch.teardown()  # noqa: SLF001

    newer = WatchSettings(folders=(tmp_path,), extensions="jpg", interval=0.0, settle=0.0)
    window._watch._settings = newer  # noqa: SLF001
    stale.batch.emit([_jpeg(tmp_path / "a.jpg")])
    stale.finished.emit()
    stale_thread.finish()

    assert window._watch._settings is newer  # noqa: SLF001
    assert window._items == {}  # noqa: SLF001
    assert len(batches) == 1


def test_watching_adds_new_photos_and_generates_them(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo that lands in the folder joins the list and is generated for review."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("jpg")
    generated: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: generated.append([item.path for item in items]),
    )
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001

    window._watch._on_batch([photo])  # noqa: SLF001

    assert str(photo) in window._items  # noqa: SLF001
    assert generated == [[photo]]
    assert "1 photo added" in window._status.text()  # noqa: SLF001


def test_a_watch_batch_keeps_the_file_types_the_watch_started_with(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Emptying the File types field mid-watch must not drop every photo the watch finds."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(window.runs, "run_generation", lambda _items, **_k: None)
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001
    window.library.extensions.setText("")

    window._watch._on_batch([photo])  # noqa: SLF001

    assert str(photo) in window._items  # noqa: SLF001


def test_watching_queues_photos_that_land_mid_run(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo arriving during a run waits for it rather than starting a second one."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    window.library.extensions.setText("jpg")
    generated: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: generated.append([item.path for item in items]),
    )
    monkeypatch.setattr(window.runs, "busy", lambda: True)
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001

    window._watch._on_batch([photo])  # noqa: SLF001
    assert generated == []
    assert window._watch._pending == [str(photo)]  # noqa: SLF001

    monkeypatch.setattr(window.runs, "busy", lambda: False)
    window._watch.take_queued()  # noqa: SLF001
    assert generated == [[photo]]


@pytest.mark.parametrize("mid_run", [False, True])
def test_a_watch_takes_up_a_new_photo_under_the_name_of_an_old_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mid_run: bool,
) -> None:
    """The row of the photo that was moved away kept the name, so the new photo was dropped."""
    photo = _jpeg(tmp_path / "IMG_0001.jpg")
    _stub_reads(monkeypatch, keywords=[])
    generated: list[list[PhotoItem]] = []
    monkeypatch.setattr(window.runs, "run_generation", lambda items, **_k: generated.append(items))
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001
    window._watch._on_batch([photo])  # noqa: SLF001
    old = window._items[str(photo)]  # noqa: SLF001
    old.title, old.status = "The old photo", SAVED

    monkeypatch.setattr(window.runs, "busy", lambda: mid_run)
    window._watch._on_batch([photo])  # noqa: SLF001 - offered again: another file has the name
    if mid_run:
        assert window._items[str(photo)] is old  # noqa: SLF001 - the run may still hold it
        monkeypatch.setattr(window.runs, "busy", lambda: False)
        window._watch.take_queued()  # noqa: SLF001

    new = window._items[str(photo)]  # noqa: SLF001
    assert new is not old
    assert new.title == ""
    assert generated == [[old], [new]]


def test_a_photo_replaced_before_its_turn_is_generated_once(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both photos of one name landed during a run, and only the second is still there."""
    photo = _jpeg(tmp_path / "IMG_0001.jpg")
    _stub_reads(monkeypatch, keywords=[])
    generated: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: generated.append([item.path for item in items]),
    )
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001
    monkeypatch.setattr(window.runs, "busy", lambda: True)
    window._watch._on_batch([photo])  # noqa: SLF001
    window._watch._on_batch([photo])  # noqa: SLF001

    monkeypatch.setattr(window.runs, "busy", lambda: False)
    window._watch.take_queued()  # noqa: SLF001

    assert generated == [[photo]]


def test_a_watch_keeps_the_unsaved_text_of_a_photo_that_was_moved_away(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody may be there to ask, so the text stays, and the window says what is in the way."""
    photo = _jpeg(tmp_path / "IMG_0001.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(window.runs, "run_generation", lambda _items, **_k: None)
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001
    window._watch._on_batch([photo])  # noqa: SLF001
    old = window._items[str(photo)]  # noqa: SLF001
    old.title = "Typed by hand"
    old.edited_fields.add("title")

    window._watch._on_batch([photo])  # noqa: SLF001

    assert window._items[str(photo)] is old  # noqa: SLF001
    assert "IMG_0001.jpg" in window._status.text()  # noqa: SLF001


def test_a_watch_leaves_a_photo_the_user_added_before_it_alone(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first batch names every photo of the folder, the ones already in the list included."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    old = window._items[str(photo)]  # noqa: SLF001
    generated: list[object] = []
    monkeypatch.setattr(window.runs, "run_generation", lambda items, **_k: generated.append(items))
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001

    window._watch._on_batch([photo])  # noqa: SLF001

    assert window._items[str(photo)] is old  # noqa: SLF001
    assert generated == []


@pytest.mark.parametrize("save", [False, True], ids=["review", "save"])
def test_text_typed_on_a_queued_photo_survives_its_watch_batch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    save: bool,
) -> None:
    """Nobody clicked Generate after typing, so the model fills in only the other fields."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    written = _capture_write(monkeypatch)
    gate = threading.Event()
    services = _stub_generation(monkeypatch)
    _use_services(window, replace(services, create_agent=_gated_agent(gate)))
    window.library.add_inputs([a], picked=True)
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg", save=save)  # noqa: SLF001
    window.runs.run_generation([window._items[str(a)]])  # noqa: SLF001
    window._watch._on_batch([b])  # noqa: SLF001 - queued: a run is in flight
    item = window._items[str(b)]  # noqa: SLF001
    _select(window, window._tree.leaf_for(b))  # noqa: SLF001
    window._detail._title.setText("Grandma's 80th birthday")  # noqa: SLF001

    gate.set()
    done = SAVED if save else READY
    _pump_until(lambda: item.status == done and not window.runs.busy())
    window._watch._settings = None  # noqa: SLF001

    assert (item.title, item.description) == ("Grandma's 80th birthday", "D")
    assert written.get("title") == ("Grandma's 80th birthday" if save else None)


def _failing_watch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PhotoItem, threading.Event, dict[str, object]]:
    """
    Run a saving watch over one photo with the model server down, until its batch is over.

    Returns the photo, the event that brings the server back, and what is written then.
    """
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    written = _capture_write(monkeypatch)
    server_up = threading.Event()

    def build(*_args: object, **_kwargs: object) -> object:
        if not server_up.is_set():
            message = "the server is down"
            raise ProviderError(message)
        return fake_agent()

    _use_services(window, replace(_stub_generation(monkeypatch), create_agent=build))
    window.runs._pass_timer.setInterval(0)  # noqa: SLF001 - no pause before the retry pass
    window._watch._retries = PhotoRetries(delay_seconds=0.2)  # noqa: SLF001
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg", save=True)  # noqa: SLF001
    window._watch._on_batch([photo])  # noqa: SLF001
    _pump_until(lambda: not window.runs.busy())
    item = window._items[str(photo)]  # noqa: SLF001
    assert item.status == FAILED
    return item, server_up, written


def test_a_watch_generates_and_saves_a_failed_photo_once_the_server_is_back(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody is there to press Retry Failed, and the CLI's watch tries again too."""
    item, server_up, written = _failing_watch(window, tmp_path, monkeypatch)

    server_up.set()
    _pump_until(lambda: item.status == SAVED and not window.runs.busy())
    window._watch._settings = None  # noqa: SLF001

    assert written["title"] == "T"


def _watch_with_a_failed_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    results: list[WriteResult],
) -> tuple[PhotoItem, list[str]]:
    """Run a saving watch over one photo whose writes end in *results*, until its batch is over."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_save_helper(monkeypatch)
    titles: list[str] = []

    def write(_path: Path, _keywords: object, **kwargs: object) -> WriteResult:
        titles.append(str(kwargs["title"]))
        return results[len(titles) - 1]

    monkeypatch.setattr(metadata.photo_write, "write_metadata", write)
    _use_services(window, _stub_generation(monkeypatch))
    window._watch._retries = PhotoRetries(delay_seconds=0.2)  # noqa: SLF001
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg", save=True)  # noqa: SLF001
    window._watch._on_batch([photo])  # noqa: SLF001
    _pump_until(lambda: not window.runs.busy())
    item = window._items[str(photo)]  # noqa: SLF001
    assert (item.status, item.save_failed) == (FAILED, True)
    return item, titles


def test_a_saving_watch_saves_a_photo_again_once_its_share_is_back(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A share down only for the write cost the photo its tags, though the CLI's watch goes on."""
    results = [WriteResult.FAILED, WriteResult.FAILED, WriteResult.WRITTEN]
    item, titles = _watch_with_a_failed_save(window, tmp_path, monkeypatch, results)
    item.title, item.edited_fields = "Grandma", {FIELD_TITLE}
    generated: list[object] = []
    window._watch.generate_requested.connect(generated.append)  # noqa: SLF001

    _pump_until(lambda: item.status == SAVED and not window.runs.busy())
    window._watch._settings = None  # noqa: SLF001

    assert titles == ["T", "Grandma", "Grandma"]
    assert generated == []  # the answer is there: only the write is tried again


def test_a_watch_does_not_save_again_what_exiftool_refused(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each more try rewrites the file, only to be refused the same value."""
    _watch_with_a_failed_save(window, tmp_path, monkeypatch, [WriteResult.REFUSED])
    window._watch._settings = None  # noqa: SLF001

    assert window._watch._retries.seconds_to_next() is None  # noqa: SLF001


def test_a_photo_due_for_a_new_answer_waits_for_the_save_that_is_due_too(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window does one run at a time, and what it does not start must not be dropped."""
    unsaved, failed = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    share_up = threading.Event()
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: share_up.wait(10))
    _add_dir(window, {"a": unsaved, "b": failed})
    for path in (unsaved, failed):
        window._items[str(path)].status = FAILED  # noqa: SLF001
    item = window._items[str(unsaved)]  # noqa: SLF001
    item.title, item.edited_fields, item.save_failed = "Heron", {FIELD_TITLE}, True
    watch = window._watch  # noqa: SLF001
    watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg", save=True)  # noqa: SLF001
    watch._retries.later([unsaved, failed], seconds=0)  # noqa: SLF001
    generated: list[tuple[list[str], str]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: generated.append(([i.path.name for i in items], item.status)),
    )

    watch.take_queued()
    during_the_save = (window.runs.busy(), list(generated))
    share_up.set()
    _pump_until(lambda: bool(generated))
    watch._settings = None  # noqa: SLF001

    assert during_the_save == (True, [])
    assert generated == [(["b.jpg"], SAVED)]


def test_a_watch_whose_save_options_refuse_a_save_offers_the_photo_later(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copyright half typed in the settings stops the save, and must not cost the photo."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    monkeypatch.setattr(window, "save_refusal", lambda: "Fix the copyright first.")
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg", save=True)  # noqa: SLF001

    window.runs.saves.save_for_watch([window._items[str(photo)]])  # noqa: SLF001
    window._watch._settings = None  # noqa: SLF001

    assert window._status.text() == "Fix the copyright first."  # noqa: SLF001
    assert window._watch._retries.seconds_to_next() > 0  # noqa: SLF001


def test_new_photos_do_not_wait_for_a_save_that_the_options_refuse(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No run came of the save, so nothing took them up until the next retry, which went first."""
    unsaved, fresh = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": unsaved, "b": fresh})
    item = window._items[str(unsaved)]  # noqa: SLF001
    item.status, item.save_failed = FAILED, True
    monkeypatch.setattr(window, "save_refusal", lambda: "Fix the copyright first.")
    asked: list[str] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: asked.extend(item.path.name for item in items),
    )
    watch = window._watch  # noqa: SLF001
    watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg", save=True)  # noqa: SLF001
    watch._retries.later([unsaved], seconds=0)  # noqa: SLF001
    watch._pending = [str(fresh)]  # noqa: SLF001

    watch.take_queued()
    watch._settings = None  # noqa: SLF001

    assert asked == ["b.jpg"]
    assert watch._retries.seconds_to_next() > 0  # noqa: SLF001 - the save is offered later


@pytest.mark.parametrize("end", ["removed", "stopped"])
def test_a_failed_photo_is_not_tried_again_once_it_is_removed_or_the_watch_stops(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    """A retry must not bring back what the user took off the list, or outlive its watch."""
    item, server_up, written = _failing_watch(window, tmp_path, monkeypatch)
    server_up.set()
    if end == "removed":
        window.library.clear()
    else:
        window._watch.stop()  # noqa: SLF001

    deadline = time.monotonic() + 0.5  # well past the wait of 0.2 s
    _pump_until(lambda: time.monotonic() > deadline)
    window._watch._settings = None  # noqa: SLF001

    assert not window.runs.busy()
    assert item.status == FAILED
    assert written == {}
    assert len(window._items) == (0 if end == "removed" else 1)  # noqa: SLF001


def test_a_watch_does_not_try_again_what_failed_in_a_batch_the_user_cancelled(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel stops the batch for good; the watch goes on with the photos that land later."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    window._items[str(photo)].status = FAILED  # noqa: SLF001
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001
    window._watch.pairing_for(TRIGGER_WATCH, [photo], namespace="", in_memory=False)  # noqa: SLF001
    window.runs._cancelling = True  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001
    window._watch._settings = None  # noqa: SLF001

    assert window._watch._retries.seconds_to_next() is None  # noqa: SLF001


def test_watching_can_save_without_reviewing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unattended import: opt in, and each generated photo in the batch is written."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    for path in (a, b):
        window._items[str(path)].status = READY  # noqa: SLF001
    _begin_batch(window, [str(a), str(b)], by_watch=True)  # photos this watch batch generated
    saved: list[int] = []
    monkeypatch.setattr(window.runs.saves, "write", lambda items: saved.append(len(items)))
    window._watch._settings = WatchSettings(folders=(tmp_path,), save=True)  # noqa: SLF001

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == [2]


def test_watch_autosave_leaves_unrelated_manual_proposals_alone(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saving watch writes only its own batch, never manual proposals awaiting review."""
    manual, watched = _two_ready_photos(window, tmp_path, monkeypatch)
    for path in (manual, watched):
        window._items[str(path)].status = READY  # noqa: SLF001
    _begin_batch(window, [str(watched)], by_watch=True)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([item.path for item in items]),
    )
    window._watch._settings = WatchSettings(folders=(tmp_path,), save=True)  # noqa: SLF001

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == [[watched]]


def test_cancelling_a_save_does_not_restart_it_under_a_watch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Cancel must stop the batch, not pause it for one event-loop turn.

    _reset_working puts the photos the save never reached back to READY, which is precisely what a
    chained save under the watch treats as "unsaved, write them", so an unattended watch used to
    rewrite them immediately and the cancel wrote every file anyway.
    """
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    for path in (a, b):
        window._items[str(path)].status = WORKING  # noqa: SLF001 - a save is mid-batch
    saved: list[int] = []
    monkeypatch.setattr(window.runs.saves, "write", lambda items: saved.append(len(items)))
    window._watch._settings = WatchSettings(folders=(tmp_path,), save=True)  # noqa: SLF001
    window.runs.saves._cancelling = True  # noqa: SLF001 - the user pressed Cancel

    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert saved == []
    assert not window.runs.saves._cancelling  # noqa: SLF001 - and the flag is cleared for the next run


def test_watching_leaves_saving_to_the_user_by_default(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review-before-write is the window's whole point, so a watch does not write by itself."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    for path in (a, b):
        window._items[str(path)].status = READY  # noqa: SLF001
    saved: list[int] = []
    monkeypatch.setattr(window.runs.saves, "write", lambda items: saved.append(len(items)))
    window._watch._settings = WatchSettings(folders=(tmp_path,))  # noqa: SLF001

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == []


def test_starting_and_stopping_a_watch_flips_the_menu_action(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """One menu entry both starts and stops the watch, and says which it will do."""
    window._watch.start(  # noqa: SLF001
        WatchSettings(folders=(tmp_path,), extensions="jpg", interval=1.0),
    )
    assert window._watch.action.text() == "Stop Watching"  # noqa: SLF001

    window._watch.toggle()  # noqa: SLF001

    assert window._watch._settings is None  # noqa: SLF001
    assert window._watch._job.thread is None  # noqa: SLF001
    assert window._watch.action.text() == "Watch Folder..."  # noqa: SLF001
    assert "Stopped watching." in window._status.text()  # noqa: SLF001


def test_the_watch_dialog_starts_the_watch_it_describes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the dialog holds when Start is pressed is the watch that runs."""
    started: list[WatchSettings] = []
    monkeypatch.setattr(window._watch, "start", started.append)  # noqa: SLF001
    window.library.extensions.setText("jpg,cr3")
    window.library.videos.setChecked(False)
    dialog = window._watch._dialog  # noqa: SLF001
    dialog._folder.setText(str(tmp_path))  # noqa: SLF001
    dialog._save.setChecked(True)  # noqa: SLF001
    monkeypatch.setattr(dialog, "exec", lambda: QDialog.DialogCode.Accepted)

    window._watch.toggle()  # noqa: SLF001

    assert len(started) == 1
    assert started[0].folders == (tmp_path,)
    assert started[0].extensions == "jpg,cr3"
    assert started[0].save is True


def test_cancelling_the_watch_dialog_starts_nothing(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel means no watch, whatever the dialog holds."""
    started: list[WatchSettings] = []
    monkeypatch.setattr(window._watch, "start", started.append)  # noqa: SLF001
    monkeypatch.setattr(window._watch._dialog, "exec", lambda: QDialog.DialogCode.Rejected)  # noqa: SLF001

    window._watch.toggle()  # noqa: SLF001

    assert started == []


def test_starting_a_watch_needs_a_folder(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty folder field is a mistake worth naming, not an empty watch."""
    warned: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, _text: warned.append(title),
    )
    window._watch._dialog._folder.setText("")  # noqa: SLF001

    window._watch._dialog._on_start()  # noqa: SLF001

    assert warned == ["Pick a folder"]
    assert window._watch._settings is None  # noqa: SLF001


def _press_start_on(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    folder: str,
    *,
    answer: str = "No",
) -> tuple[WatchDialog, list[str]]:
    """Press Start with *folder* typed, answer every box *answer*, and return what they said."""
    said: list[str] = []

    def _answer(_parent: object, _title: str, text: str, *_buttons: object) -> object:
        said.append(text)
        return QMessageBox.StandardButton[answer]

    monkeypatch.setattr(QMessageBox, "question", _answer)
    monkeypatch.setattr(QMessageBox, "warning", _answer)
    dialog = WatchDialog(window, recursive=False)
    dialog._folder.setText(folder)  # noqa: SLF001
    dialog._on_start()  # noqa: SLF001
    return dialog, said


@pytest.mark.parametrize("typed", ["~/Inbox", "Inbox"], ids=["home", "relative"])
def test_a_typed_watch_folder_is_the_real_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: str,
) -> None:
    """A path as typed was taken literally, so the watch looked in a folder named '~'."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Inbox").mkdir()

    dialog, said = _press_start_on(window, monkeypatch, typed)

    assert said == []
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.settings().folders == (tmp_path / "Inbox",)


@pytest.mark.parametrize(
    ("answer", "result"),
    [("No", QDialog.DialogCode.Rejected), ("Yes", QDialog.DialogCode.Accepted)],
)
def test_a_watch_folder_that_is_not_there_is_asked_about(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    result: QDialog.DialogCode,
) -> None:
    """It may be a typo, or a memory card that is not in yet: only the user knows."""
    missing = tmp_path / "Card"

    dialog, said = _press_start_on(window, monkeypatch, str(missing), answer=answer)

    assert len(said) == 1
    assert str(missing) in said[0]
    assert dialog.result() == result


def test_a_file_is_not_a_folder_to_watch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No later arrival can turn a file into a folder, so there is nothing to ask."""
    photo = _jpeg(tmp_path / "a.jpg")

    dialog, said = _press_start_on(window, monkeypatch, str(photo), answer="Yes")

    assert len(said) == 1
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_a_watch_batch_carries_on_with_the_watch_s_pacer(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch reports only its own rests, hears its rests, and unbinds + pauses when done."""
    services = _stub_generation(monkeypatch)
    pacer = _SharedPacer()
    options = GenerateOptions(pacer=pacer)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=options,
        services=services,
    )
    worker.file_done.connect(lambda _p: None)
    worker.run()

    assert worker.rest_totals() == (5.0, 1)
    assert pacer.listeners[0] is not None
    assert pacer.listener is None  # unbound in finally so a deleted worker is never called
    assert pacer.paused == 1


def test_the_watch_shares_one_pacer_and_renews_a_spent_one(window: gui.MainWindow) -> None:
    """Every batch of one watch gets the same pacer; a cancelled one is replaced."""
    window._pacing_dialog._duty_spin.setValue(50)  # noqa: SLF001
    assert window._watch.pacer_for(TRIGGER_WATCH) is None  # noqa: SLF001 - no watch running
    window._watch._settings = object()  # noqa: SLF001 - any running watch

    first = window._watch.pacer_for(TRIGGER_WATCH)  # noqa: SLF001
    assert first is not None
    assert window._watch.pacer_for(TRIGGER_WATCH) is first  # noqa: SLF001
    assert window._watch.pacer_for(TRIGGER_BATCH) is None  # noqa: SLF001

    first.cancel()
    assert window._watch.pacer_for(TRIGGER_WATCH) is not first  # noqa: SLF001


def test_a_watch_batch_s_extra_pass_keeps_the_watch_trigger(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry pass after a watch batch rests on the watch's pacer, not a fresh one."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window._items[str(img)].status = FAILED  # noqa: SLF001
    window._autosave_action.setChecked(True)  # noqa: SLF001 - the passes serve a chained save
    _begin_batch(window, [str(img)])
    window._usage.run = SimpleNamespace(trigger=TRIGGER_WATCH)  # noqa: SLF001
    window.runs._pending_pass = RERUN_FAILED  # noqa: SLF001
    started: list[str] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda _items, **kwargs: started.append(kwargs["trigger"]),
    )

    window.runs._run_pending_pass()  # noqa: SLF001
    window._usage.run = None  # noqa: SLF001 - the stand-in cannot be closed like a real run

    assert started == [TRIGGER_WATCH]


def test_a_cancelled_generation_lets_the_watch_queue_go_ahead(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Photos the watch queued during the run were not part of what Cancel stopped."""
    window._watch._settings = WatchSettings(folders=(tmp_path,), extensions="jpg")  # noqa: SLF001
    window._watch._pending = ["queued.jpg"]  # noqa: SLF001
    window.runs._cancelling = True  # noqa: SLF001
    drained: list[int] = []
    monkeypatch.setattr(window._watch, "_generate_queued", lambda: drained.append(1))  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001
    window._watch._settings = None  # noqa: SLF001

    assert drained == [1]


@pytest.mark.parametrize(
    ("table", "key"),
    [("artifacts", "prompt_file"), ("output", "vocabulary")],
)
def test_a_watch_is_warned_once_about_a_file_it_cannot_read(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    key: str,
) -> None:
    """Each batch a watch finds fails the same way, but only the first raises a modal warning."""
    raw = {table: {key: str(tmp_path / "missing.txt")}}
    w = gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))
    try:
        _stub_reads(monkeypatch, keywords=[])
        a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
        _add_dir(w, {"a": a, "b": b})
        warnings: list[tuple[object, ...]] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))
        w._watch._settings = WatchSettings(folders=(tmp_path,))  # noqa: SLF001

        w.runs.run_generation([w._items[str(a)]], trigger=TRIGGER_WATCH)  # noqa: SLF001
        w.runs.run_generation([w._items[str(b)]], trigger=TRIGGER_WATCH)  # noqa: SLF001
        w.runs.run_generation([w._items[str(b)]])  # noqa: SLF001 - a click still gets told

        assert len(warnings) == 2  # noqa: PLR2004 - the watch once, the click once
        assert "missing.txt" in w._status.text()  # noqa: SLF001
        w._watch._settings = None  # noqa: SLF001
    finally:
        w.close()


@pytest.mark.parametrize("status", [PENDING, FAILED], ids=["new", "retry"])
def test_a_watch_batch_that_could_not_start_is_offered_again(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    """A prompt file on a share that was down for a moment cost its photos every later try."""
    share_up = threading.Event()

    def read_prompt(_file: object) -> str:
        if not share_up.is_set():
            message = "the share is down"
            raise PromptFileError(message)
        return "Describe the photo."

    _patch_gui(monkeypatch, "read_prompt_file", read_prompt)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    _stub_reads(monkeypatch, keywords=[])
    _use_services(window, _stub_generation(monkeypatch))
    photo = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": photo})
    item = window._items[str(photo)]  # noqa: SLF001
    item.status = status
    watch = window._watch  # noqa: SLF001
    watch._retries = PhotoRetries(delay_seconds=0.05)  # noqa: SLF001
    watch._settings = WatchSettings(folders=(tmp_path,))  # noqa: SLF001
    if status == FAILED:
        watch._retries.failed([photo])  # noqa: SLF001
        time.sleep(0.1)  # past its wait
    else:
        watch._pending = [str(photo)]  # noqa: SLF001

    watch.take_queued()
    assert item.status == status

    share_up.set()
    _pump_until(lambda: item.status == READY and not window.runs.busy())
    watch._settings = None  # noqa: SLF001


def test_the_watch_dialog_will_not_save_without_generating(window: gui.MainWindow) -> None:
    """Save without Generate has nothing to save, so the box goes off and out of reach."""
    dialog = WatchDialog(window, recursive=False)
    dialog._save.setChecked(True)  # noqa: SLF001
    dialog._generate.setChecked(False)  # noqa: SLF001
    assert dialog._save.isChecked() is False  # noqa: SLF001
    assert dialog._save.isEnabled() is False  # noqa: SLF001
    dialog._generate.setChecked(True)  # noqa: SLF001
    assert dialog._save.isEnabled() is True  # noqa: SLF001


def test_a_watch_batch_borrows_the_watch_s_earlier_photos_and_cache(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As in the CLI's watch, a RAW a poll after its JPEG pairs with it and replays its answer."""
    monkeypatch.setattr(window.settings_menu, "active_cache_file", lambda: None)
    window._watch._settings = WatchSettings()  # noqa: SLF001 - any running watch
    jpeg, raw = tmp_path / "IMG_1.jpg", tmp_path / "IMG_1.cr3"

    def plan(trigger: str, path: Path) -> GenerateOptions:
        return window.runs._generation_plan(  # noqa: SLF001
            "prompt",
            use_cache=True,
            trigger=trigger,
            paths=[path],
        ).options

    first = plan(TRIGGER_WATCH, jpeg)
    window._watch.batch_ended(cancelled=False)  # noqa: SLF001
    second = plan(TRIGGER_WATCH, raw)
    manual = plan(TRIGGER_BATCH, raw)
    window._watch._memory.close()  # noqa: SLF001

    assert first.earlier is not None
    assert second.earlier is first.earlier
    assert first.shared_cache is not None
    assert second.shared_cache is first.shared_cache
    assert (manual.earlier, manual.shared_cache) == (None, None)


def test_closing_the_window_closes_the_watch_cache(window: gui.MainWindow) -> None:
    """Close runs teardown, not stop: the in-memory cache of an active watch must close there."""
    _earlier, cache = window._watch._memory.lend(namespace="ns", in_memory=True)  # noqa: SLF001
    assert cache is not None

    window._watch.teardown()  # noqa: SLF001

    assert window._watch._memory._cache is None  # noqa: SLF001


def test_a_watch_batch_pairs_with_earlier_photos_and_leaves_the_cache_open(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch pairs against the watch's earlier photos, and the watch closes its cache."""
    services = _stub_generation(monkeypatch)
    raw = Path("/IMG_1.cr3")
    earlier, _cache = WatchMemory().lend(namespace="ns", in_memory=False)
    seen: list[object] = []

    def fake_pairs(_paths: list[Path], *, earlier: object, et: object) -> dict:
        seen.append(earlier)
        return {}

    monkeypatch.setattr(workers, "raw_jpeg_pairs", fake_pairs)
    cache = open_memory_cache()
    assert cache is not None
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [raw],
        options=GenerateOptions(earlier=earlier, shared_cache=cache),
        services=services,
    )
    worker.file_done.connect(lambda _p: None)
    with cache:
        worker.run()
        cache._conn.execute("SELECT 1")  # noqa: SLF001 - raises once closed

    assert seen == [earlier]
