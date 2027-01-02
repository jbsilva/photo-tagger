# mypy: ignore-errors
"""Headless window tests: saving photos, one by one and in a batch."""

import json
import os
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path

import pytest
from exiftool import ExifToolHelper


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _capture_write,
    _drain_save,
    _fill_copyright,
    _jpeg,
    _keyword_file,
    _patch_gui,
    _save_one,
    _save_two_photos,
    _select,
    _services,
    _stub_generation,
    _stub_reads,
    _stub_save_helper,
    _taken,
    _two_ready_photos,
    _use_services,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photo_tagger import gui, metadata
from photo_tagger.errors import MetadataReadError
from photo_tagger.gui import workers
from photo_tagger.gui.common import COL_TAGGED, COL_TYPE
from photo_tagger.gui_state.copyright import build_copyright_fields
from photo_tagger.gui_state.items import (
    FAILED,
    READY,
    SAVED,
    WORKING,
    PhotoItem,
    ProposalSnapshot,
)
from photo_tagger.gui_state.saving import SaveJob, SaveOptions, apply_write_result, build_save_job
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_SIDECAR,
    CaptionValue,
    ImageContext,
)
from photo_tagger.metadata.undo import open_journal
from photo_tagger.models import KeywordSet


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_a_photo_whose_metadata_cannot_be_read_is_not_saved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty working copy from a failed read must never overwrite the file's own keywords."""
    img = _jpeg(tmp_path / "a.jpg")

    def _unreadable(_path: Path, **_kwargs: object) -> ImageContext:
        msg = "exiftool gave no output"
        raise MetadataReadError(msg)

    _patch_gui(monkeypatch, "read_image_context", _unreadable)
    writes: list[object] = []
    _patch_gui(monkeypatch, "write_save_job", lambda *a, **_k: writes.append(a))
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - open the photo

    item = window._items[str(img)]  # noqa: SLF001
    assert item.metadata_unreadable
    assert not item.loaded
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001
    _save_one(window)
    assert writes == []
    assert "not saved" in window._status.text()  # noqa: SLF001


def test_save_current_writes_and_marks_saved(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save merges keywords, calls write_metadata, and marks the item saved."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured: dict[str, object] = {}

    def fake_write(*_a: object, **kwargs: object) -> bool:
        captured.update(kwargs)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._detail._keywords.setPlainText("Eagle\nSky")  # noqa: SLF001
    # Scanned and found bare, so the column may trust what the save wrote.
    window._items[str(img)].known_fields = set()  # noqa: SLF001
    _save_one(window)

    item = window._items[str(img)]  # noqa: SLF001
    assert item.status == SAVED
    assert captured["title"] == "New Title"
    # The Tagged column reflects the two edited fields without waiting for a rescan.
    assert item.known_fields == {FIELD_TITLE, FIELD_KEYWORDS}
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(COL_TAGGED) == "TK"


def test_save_this_photo_writes_only_the_edited_fields(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo never generated keeps the fields nobody touched, as a batch save leaves them."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    _save_one(window)

    assert captured["title"] == "New Title"
    assert captured["description"] is None
    assert not captured["keywords"].writes_something()  # type: ignore[attr-defined]


def test_save_this_photo_says_when_there_is_nothing_to_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo with no proposal, no edit, and no copyright to add starts no write."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    before = window._items[str(img)].status  # noqa: SLF001

    _save_one(window)

    assert captured == {}
    assert "Nothing to save for a.jpg" in window._status.text()  # noqa: SLF001
    assert window._items[str(img)].status == before  # noqa: SLF001
    assert not window.runs.busy()


def _stub_french_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have every photo carry a caption and a keyword with the characters Qt's plain text drops."""
    _stub_reads(
        monkeypatch,
        keywords=["Bird\u00a0Park"],
        captions={
            FIELD_DESCRIPTION: [CaptionValue("Paris\u00a0: la tour\u2028Eiffel", SOURCE_SIDECAR)],
        },
    )


def test_viewing_a_caption_with_no_break_spaces_is_not_an_edit(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opened and left, such a photo counted as edited, and a save put plain spaces in its files."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_french_caption(monkeypatch)
    _stub_save_helper(monkeypatch)
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": a, "b": b})

    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    assert "no change" in window._detail._details_toggle.text()  # noqa: SLF001
    _select(window, window._tree.leaf_for(b))  # noqa: SLF001

    item = window._items[str(a)]  # noqa: SLF001
    assert item.edited_fields == set()
    assert not item.needs_close_prompt
    window.runs.saves.save_selected()
    _drain_save(window)
    assert captured == {}


def test_an_edit_keeps_the_no_break_spaces_around_it(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A word typed in a caption changes that word alone, and Shift+Enter is a plain line break."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_french_caption(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    box = window._detail._description  # noqa: SLF001
    box.moveCursor(QTextCursor.MoveOperation.End)

    QTest.keyClick(box, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(box, "2026")
    window.commit_current()

    item = window._items[str(img)]  # noqa: SLF001
    assert item.description == "Paris\u00a0: la tour\nEiffel\n2026"
    assert item.edited_fields == {FIELD_DESCRIPTION}


def test_save_this_photo_stamps_an_unedited_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copyright is worth a write on its own, and leaves every other field alone."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2025)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    assert captured["title"] is None
    assert captured["description"] is None
    assert not captured["keywords"].writes_something()  # type: ignore[attr-defined]
    assert captured["extra"]


def test_save_writes_both_targets_and_journals_each(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write To > Both saves the photo and a sidecar, and undo is told about each."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    targets: list[bool] = []

    def fake_write(image_path: Path, *_a: object, use_sidecar: bool = True, **_k: object) -> bool:
        targets.append(use_sidecar)
        # Create the sidecar the way exiftool would, so the journal can stat it.
        image_path.with_suffix(".xmp").write_text("written")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    journal = open_journal(datetime.now(tz=UTC))
    assert journal is not None
    monkeypatch.setattr(window.runs.saves, "_single_save_journal", lambda _targets: journal)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    window._save_options_menu.sidecar_actions["both"].setChecked(True)  # noqa: SLF001
    _save_one(window)

    assert targets == [False, True]  # the photo, then its sidecar
    assert window._items[str(img)].status == SAVED  # noqa: SLF001
    written = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert [entry["target"] for entry in written] == [str(img), str(img.with_suffix(".xmp"))]


def test_save_selected_writes_only_checked_generated_items(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save selected writes checked photos with a proposal; an unchecked one is skipped."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    written: list[str] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_a, **_k: written.append(path.name) or True,
    )
    _add_dir(window, {"a": a, "b": b})
    # Both generated, but only "a" is checked; "b" is generated yet unchecked -> skipped.
    for name, selected in ((a, True), (b, False)):
        item = window._items[str(name)]  # noqa: SLF001
        item.proposal = ProposalSnapshot()
        item.selected = selected
        item.title = "T"
        item.keywords = ["Eagle"]

    window.runs.saves.save_selected()
    _drain_save(window)
    assert written == ["a.jpg"]
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert "Saved 1 of 1" in window._status.text()  # noqa: SLF001


def test_save_marks_failed_when_write_fails(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed write_metadata sets the item status to failed."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: False)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    _save_one(window)
    assert window._items[str(img)].status == FAILED  # noqa: SLF001


def test_a_save_that_makes_a_shared_sidecar_marks_the_raw_too(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The RAW went on as if it had no sidecar until it was removed and added again."""
    raw, jpeg = _jpeg(tmp_path / "IMG.dng"), _jpeg(tmp_path / "IMG.jpg")
    _stub_reads(monkeypatch, keywords=[])
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])
    _select(window, window._tree.leaf_for(raw))  # noqa: SLF001
    _select(window, window._tree.leaf_for(jpeg))  # noqa: SLF001
    window._detail._title.setText("Heron")  # noqa: SLF001

    _save_one(window)

    item = window._items[str(raw)]  # noqa: SLF001
    assert (item.has_sidecar, item.loaded) == (True, False)
    assert window._tree.leaf_for(raw).text(COL_TYPE) == "dng+xmp"  # noqa: SLF001


def test_save_selected_writes_an_edit_for_both_files_of_a_pair(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The JPEG, written last into the shared sidecar, put the model's title over the typed one."""
    raw, jpeg = _jpeg(tmp_path / "IMG.dng"), _jpeg(tmp_path / "IMG.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _stub_save_helper(monkeypatch)
    titles: dict[str, object] = {}

    def fake_write(path: Path, *_a: object, **kwargs: object) -> bool:
        titles[path.name] = kwargs["title"]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    window.library.extensions.setText("jpg,dng")
    window.library.add_inputs([tmp_path])
    for path in (raw, jpeg):
        item = window._items[str(path)]  # noqa: SLF001
        item.proposal, item.title = ProposalSnapshot(title="Heron"), "Heron"
    window._items[str(raw)].title = "Egret"  # noqa: SLF001
    _select(window, window._tree.leaf_for(jpeg))  # noqa: SLF001

    window.runs.saves.save_selected()
    _drain_save(window)

    assert titles == {"IMG.dng": "Egret", "IMG.jpg": "Egret"}
    assert window._detail._title.text() == "Egret"  # noqa: SLF001


def test_save_marks_failed_when_write_raises(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    write_metadata raising (e.g. exiftool missing) fails the save instead of crashing silently.

    Regression test: the single-photo save path had no try/except around write_metadata, unlike the
    batch SaveWorker path, so this exact scenario used to propagate all the way to Qt's exception
    hook: the click handler died mid-save with no status update and no error shown.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def boom(*_a: object, **_k: object) -> bool:
        message = "exiftool missing"
        raise FileNotFoundError(message)

    monkeypatch.setattr(metadata.photo_write, "write_metadata", boom)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    _save_one(window)  # must not raise
    assert window._items[str(img)].status == FAILED  # noqa: SLF001


def test_batch_save_runs_in_the_background_with_progress(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch save shows the bar and clock, locks the buttons, and frees them when done."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)

    window.runs.saves.save_selected()
    assert window.runs.saves._batch_job.thread is not None  # noqa: SLF001 - the writes happen off the UI thread
    assert window._run_bar._progress.maximum() == 2  # noqa: SLF001, PLR2004 - both photos
    assert not window._run_bar._timing.isHidden()  # noqa: SLF001
    assert not window._run_bar.generate_button.isEnabled()  # noqa: SLF001
    assert not window._run_bar.save_button.isEnabled()  # noqa: SLF001
    assert window._run_bar.cancel_button.isEnabled()  # noqa: SLF001 - a long save is cancellable

    _drain_save(window)
    assert window._run_bar._progress.isHidden()  # noqa: SLF001
    assert window._run_bar.save_button.isEnabled()  # noqa: SLF001
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert window._items[str(b)].status == SAVED  # noqa: SLF001
    assert window._items[str(a)].known_fields == {FIELD_TITLE, FIELD_KEYWORDS}  # noqa: SLF001


def test_batch_save_reports_a_failed_write_in_the_tally(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One photo failing to write leaves the rest saved and is counted in the final message."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_a, **_k: path.name != "b.jpg",
    )

    window.runs.saves.save_selected()
    _drain_save(window)
    assert window._items[str(a)].status == SAVED  # noqa: SLF001
    assert window._items[str(b)].status == FAILED  # noqa: SLF001
    assert "Saved 1 of 2" in window._status.text()  # noqa: SLF001


def test_batch_save_refuses_to_start_while_generating(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two runs never overlap: a save asked for mid-generation is ignored."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    written: list[str] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_a, **_k: written.append(path.name),
    )

    window.runs.run_generation([window._items[str(a)]])  # noqa: SLF001
    window.runs.saves.save_selected()
    assert window.runs.saves._batch_job.thread is None  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started
    assert written == []


def test_cancelled_save_frees_the_unwritten_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a save leaves the photos it never reached ready to save again."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].status = WORKING  # noqa: SLF001 - never reached before the cancel
    window.runs.saves._cancelling = True  # noqa: SLF001

    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert window._items[str(a)].status == READY  # noqa: SLF001 - proposal still there to save
    assert "Cancelled after saving 0 photos" in window._status.text()  # noqa: SLF001


def test_cancel_stops_a_running_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one Cancel button also covers a save: the worker is asked to stop."""
    _two_ready_photos(window, tmp_path, monkeypatch)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)

    window.runs.saves.save_selected()
    window.runs.cancel()
    assert window.runs.saves._cancelling  # noqa: SLF001
    assert not window._run_bar.cancel_button.isEnabled()  # noqa: SLF001
    _drain_save(window)


def test_save_worker_shares_one_exiftool_across_the_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every write in a batch reuses the same helper instead of spawning one process per photo."""
    helper = object()
    opened = 0

    @contextmanager
    def fake_helper(_et: object) -> Iterator[object]:
        nonlocal opened
        opened += 1
        yield helper

    _patch_gui(monkeypatch, "managed_helper", fake_helper)
    seen: list[object] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda *_a, et=None, **_k: bool(seen.append(et)),
    )
    jobs = [
        SaveJob(
            path=tmp_path / name,
            keywords=KeywordSet(subject=["K"]),
            title="T",
            description=None,
        )
        for name in ("a.jpg", "b.jpg")
    ]
    worker = workers.SaveWorker(jobs, options=SaveOptions(backup=True, sidecar_mode="all"))
    results: list[tuple[str, bool]] = []
    worker.file_done.connect(lambda path, ok: results.append((Path(path).name, ok)))

    worker.run()

    assert opened == 1
    assert seen == [helper, helper]
    assert len(results) == 2  # noqa: PLR2004 - one result per job


def test_save_worker_reports_failures_when_exiftool_cannot_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken exiftool fails every photo rather than leaving the window waiting forever."""

    def boom(_et: object) -> object:
        message = "exiftool missing"
        raise OSError(message)

    _patch_gui(monkeypatch, "managed_helper", boom)
    jobs = [SaveJob(path=tmp_path / "a.jpg", keywords=KeywordSet(), title="T", description=None)]
    worker = workers.SaveWorker(jobs, options=SaveOptions(backup=True, sidecar_mode="all"))
    results: list[bool] = []
    finished: list[bool] = []
    worker.file_done.connect(lambda _path, ok: results.append(ok))
    worker.finished.connect(lambda: finished.append(True))

    worker.run()

    assert results == [False]
    assert finished == [True]


def test_save_worker_stops_before_the_next_photo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop request takes effect at the next photo; the write in flight still completes."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    jobs = [
        SaveJob(
            path=tmp_path / name,
            keywords=KeywordSet(subject=["K"]),
            title=None,
            description=None,
        )
        for name in ("a.jpg", "b.jpg", "c.jpg")
    ]
    worker = workers.SaveWorker(jobs, options=SaveOptions(backup=True, sidecar_mode="all"))
    written: list[str] = []

    def fake_write(path: Path, *_a: object, **_k: object) -> bool:
        written.append(path.name)
        worker.stop()  # asked to cancel while the first photo is being written
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    worker.run()
    assert written == ["a.jpg"]


def test_save_this_photo_writes_in_the_background(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The click returns at once: the window says it is saving, and holds its runs until done."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    writing = threading.Event()
    release = threading.Event()

    def slow_write(*_args: object, **_kwargs: object) -> bool:
        writing.set()
        release.wait(10.0)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", slow_write)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    window.runs.saves.save_current()

    try:
        assert writing.wait(5.0), "the worker never reached the write"
        assert window._status.text() == "Saving a.jpg..."  # noqa: SLF001
        assert window.runs.busy()
        assert not window._detail.save_button.isEnabled()  # noqa: SLF001
        assert not window._run_bar.cancel_button.isEnabled()  # noqa: SLF001
    finally:
        release.set()
    deadline = time.monotonic() + 10.0
    while window.runs.saves._single_job.thread is not None:  # noqa: SLF001
        assert time.monotonic() < deadline, "the save never finished"
        QApplication.processEvents()
    assert window._status.text() == "Saved a.jpg."  # noqa: SLF001
    assert not window.runs.busy()
    assert window._detail.save_button.isEnabled()  # noqa: SLF001


def test_a_saved_sound_survives_while_alerts_are_off(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sound box keeps its saved value, so turning alerts back on brings the sound with it."""
    config = tmp_path / "config.toml"
    config.write_text("[display]\nnotify = false\nnotify_sound = true\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    win = gui.MainWindow()
    try:
        assert win._settings_menu._notify_action.isChecked() is False  # noqa: SLF001
        sound = win._settings_menu._notify_sound_action  # noqa: SLF001
        assert sound.isChecked() is True
        assert sound.isEnabled() is False
    finally:
        win.close()


def test_finished_save_alerts_with_its_tally(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished write run announces how many photos it wrote."""
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001

    window.runs.saves._on_save_finished()  # noqa: SLF001

    assert raised == ["Saved 0 of 0 checked photos."]


def test_the_end_of_a_run_keeps_save_off_for_an_unreadable_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run's end turned Save This Photo on for a photo whose metadata could not be read."""
    a, _b = _save_two_photos(window, tmp_path, monkeypatch)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    window._items[str(a)].metadata_unreadable = True  # noqa: SLF001

    window.runs.set_running(running=True)
    window.runs.set_running(running=False)

    assert not window._detail.save_button.isEnabled()  # noqa: SLF001
    assert window._detail.generate_button.isEnabled()  # noqa: SLF001


def test_saving_writes_the_vocabulary_spelling_verbatim(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lower-case catalog must survive the save, or the window seeds the duplicate it prevents."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path, "gegenlicht\n"))  # noqa: SLF001
    captured = _capture_write(monkeypatch)
    _select(window, window._tree.leaf_for(photo))  # noqa: SLF001
    window._detail._keywords.setPlainText("gegenlicht")  # noqa: SLF001

    _save_one(window)

    keywords = captured["keywords"]
    assert keywords is not None
    assert keywords.subject == ["gegenlicht"]


def test_save_reads_the_photo_right_before_the_write(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single save reads what the templates need fresh, and keeps a notice the photo has."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    asked: list[tuple[str, ...]] = []

    def fake_read(paths: list[Path], tags: tuple[str, ...], **_k: object) -> dict[Path, object]:
        asked.append(tags)
        return dict.fromkeys(paths, _taken(2019, EXIF_Copyright="(c) 2011 Grace"))

    _patch_gui(monkeypatch, "read_field_sources", fake_read)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    assert "EXIF:DateTimeOriginal" in asked[0]
    extra = captured["extra"]
    assert "EXIF:Copyright" not in extra  # type: ignore[operator]
    assert extra["EXIF:Artist"] == "Ada Lovelace"  # type: ignore[index]


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not on PATH")
@pytest.mark.parametrize(
    ("keywords", "made_sidecar", "existing"),
    [([], False, ("Heron", "(c) Ada")), (["Bird"], True, ("Heron", None))],
    ids=["no sidecar", "a sidecar without them"],
)
def test_a_save_into_both_files_counts_what_only_the_photo_took(
    tmp_path: Path,
    keywords: list[str],
    existing: tuple[str | None, str | None],
    *,
    made_sidecar: bool,
) -> None:
    """The RAW kept its title and notice out of the sidecar, and the JPEG passed for bare."""
    raw, jpeg = tmp_path / "IMG.orf", _jpeg(tmp_path / "IMG.jpg")
    with ExifToolHelper() as et:
        own = {"IPTC:ObjectName": "Dawn", "EXIF:Copyright": "(c) Grace"}
        et.set_tags([str(jpeg)], own, params=["-overwrite_original"])
    jpeg.rename(raw)
    _jpeg(jpeg)
    item = PhotoItem(
        path=jpeg,
        title="Heron",
        keywords=keywords,
        edited_fields={FIELD_TITLE, FIELD_KEYWORDS} if keywords else {FIELD_TITLE},
        known_fields=set(),
    )
    fields, _error = build_copyright_fields(artist="", notice="(c) Ada", rights="", marked=None)
    options = SaveOptions(sidecar_mode="both", overwrite_title=False, extra_fields=fields)
    worker = workers.SaveWorker(
        [build_save_job(item, options)],
        options=options,
    )
    worker.file_done.connect(lambda _path, ok, job, _kept: apply_write_result(item, job, ok=ok))

    worker.run()

    assert (tmp_path / "IMG.xmp").exists() is made_sidecar
    assert item.known_fields >= {FIELD_TITLE, FIELD_COPYRIGHT}
    # The new sidecar may hold the RAW's notice, so the next read of the photo says which is in use.
    assert (item.disk.title, item.disk.copyright) == existing  # NOSONAR S3415 - the result is first


def test_save_current_preserves_saved_status_and_updates_type_column(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-photo save keeps 'Saved <name>.' visible and refreshes Type (+xmp) and Existing."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])

    def fake_write(image_path: Path, *_a: object, **_k: object) -> bool:
        image_path.with_suffix(".xmp").write_text("xmp", encoding="utf-8")
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(COL_TYPE) == "jpg"
    _select(window, leaf)
    window._detail._title.setText("Saved Title")  # noqa: SLF001

    _save_one(window)

    assert window._status.text() == "Saved a.jpg."  # noqa: SLF001
    assert leaf.text(COL_TYPE) == "jpg+xmp"
    assert window._detail._existing_title.text() == "Saved Title"  # noqa: SLF001


def test_background_save_done_preserves_user_edits_in_open_detail_pane(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finishing a background save refreshes Existing fields without erasing in-progress edits."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    _select(window, leaf)

    window._detail._title.setText("User Typing New Title")  # noqa: SLF001
    window._detail._description.setPlainText("User Typing Description")  # noqa: SLF001
    window._detail._hint.setText("User Hint")  # noqa: SLF001

    item = window._items[str(img)]  # noqa: SLF001
    job = SaveJob(
        path=img,
        keywords=KeywordSet(subject=["Tag"]),
        title="Saved Title",
        description=None,
    )
    window.runs.saves._apply_write_result(item, job, ok=True)  # noqa: SLF001

    assert window._detail._existing_title.text() == "Saved Title"  # noqa: SLF001
    assert window._detail._title.text() == "User Typing New Title"  # noqa: SLF001
    assert window._detail._description.toPlainText() == "User Typing Description"  # noqa: SLF001
    assert window._detail._hint.text() == "User Hint"  # noqa: SLF001


def test_a_failed_save_shows_its_own_banner_until_a_save_works(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The banner called a failed save a failed generation, and pointed at Retry Failed.

    It also never came up on a failed save, and stayed after the next save worked.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    _select(window, leaf)
    item = window._items[str(img)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    job = SaveJob(path=img, keywords=KeywordSet(subject=["Tag"]), title="T", description=None)
    banner = window._detail._error_banner  # noqa: SLF001

    window.runs.saves._apply_write_result(item, job, ok=False)  # noqa: SLF001
    assert not banner.isHidden()
    assert "Could not save" in banner.text()
    assert "Retry Failed" not in banner.text()

    window.runs.saves._apply_write_result(item, job, ok=True)  # noqa: SLF001
    assert banner.isHidden()


def test_a_failed_generation_after_a_failed_save_is_retried(window: gui.MainWindow) -> None:
    """A save failure left save_failed set, which kept a later failed generation out of Retry."""
    item = PhotoItem(path=Path("/a.jpg"), status=FAILED, save_failed=True)
    window._items[str(item.path)] = item  # noqa: SLF001

    window.runs._on_file_failed(str(item.path), "model timed out")  # noqa: SLF001

    assert item.save_failed is False
