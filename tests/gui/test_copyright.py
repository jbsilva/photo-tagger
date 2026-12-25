# mypy: ignore-errors
"""Headless window tests: the copyright stamp, its dialog, and its template."""

import os
import shutil
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from exiftool import ExifToolHelper


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _capture_write,
    _copyright_button,
    _drain_save,
    _fill_copyright,
    _focus_copyright,
    _grid_order,
    _jpeg,
    _patch_gui,
    _ready_pair_for_autosave,
    _save_one,
    _select,
    _select_submenu,
    _stub_reads,
    _stub_save_helper,
    _taken,
    _unwrapped,
)
from PySide6.QtWidgets import QFormLayout

from photo_tagger import gui, metadata
from photo_tagger.gui import workers
from photo_tagger.gui_state.copyright import build_copyright_fields
from photo_tagger.gui_state.items import (
    SAVED,
    PhotoItem,
    Proposal,
    ProposalSnapshot,
)
from photo_tagger.gui_state.saving import SaveJob, SaveOptions, apply_write_result, build_save_job
from photo_tagger.gui_state.selection import FILTER_NO_COPYRIGHT, photo_matches_filter
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    ImageContext,
)
from photo_tagger.models import KeywordSet


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_select_by_status_checks_only_the_photos_without_a_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Check Only > Status > No copyright leaves checked just the photos with no notice."""
    bare = _jpeg(tmp_path / "a.jpg")
    owned = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": bare, "b": owned})
    window._scan._on_done({str(bare): {FIELD_TITLE}, str(owned): {FIELD_COPYRIGHT}})  # noqa: SLF001

    status = _select_submenu(window, "Check Only").actions()[1].menu()
    next(action for action in status.actions() if action.text() == "No copyright").trigger()

    assert window._items[str(bare)].selected is True  # noqa: SLF001
    assert window._items[str(owned)].selected is False  # noqa: SLF001
    assert "Changed 1 photo (No copyright)" in window._status.text()  # noqa: SLF001


def test_grid_filter_no_copyright_refreshes_after_metadata_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No copyright reads the same scan as Untagged, so it re-filters when the scan reports."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid
    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_NO_COPYRIGHT))
    assert _grid_order(window) == []

    window._scan._on_done({str(a): {FIELD_TITLE}, str(b): {FIELD_COPYRIGHT}})  # noqa: SLF001

    assert _grid_order(window) == ["a.jpg"]


def test_a_thumbnail_with_a_notice_gets_the_copyright_badge(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The C badge draws next to M, and hovering the thumbnail names it."""
    a = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    window._scan._on_done({str(a): {FIELD_TITLE, FIELD_COPYRIGHT}})  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    tip = window._folder_grid._list.item(0).toolTip()  # noqa: SLF001
    assert tip == "a.jpg\nalready has metadata\nhas a copyright notice"


def test_save_config_refuses_a_copyright_template_with_an_error(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A template the CLI would refuse is never saved, or every later CLI run would stop."""
    target = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(target))
    warned: list[str] = []
    _patch_gui(
        monkeypatch,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args, **_k: warned.append(str(args[-1]))),
    )
    _fill_copyright(window, notice="Copyright (c) {shot_at}")
    assert window._copyright_dialog.fields is None  # noqa: SLF001 - the dialog shows the error

    window._config_saver.save()  # noqa: SLF001

    assert warned
    assert not target.exists()


def test_copyright_dialog_previews_the_resolved_tags(window: gui.MainWindow) -> None:
    """Typing a template shows what it becomes, which is how a wrong one is caught."""
    _fill_copyright(window, rights="© {year} {artist}")

    preview = window._copyright_dialog._preview.toPlainText()  # noqa: SLF001
    year = datetime.now(tz=UTC).astimezone().year
    assert f"EXIF:Copyright = Copyright (c) {year} Ada Lovelace" in preview
    assert f"XMP-dc:Rights = © {year} Ada Lovelace" in preview
    assert "XMP-xmpRights:Marked = True" in preview


def test_copyright_dialog_reports_a_template_it_cannot_fill(window: gui.MainWindow) -> None:
    """A placeholder it does not know says so, and nothing is written."""
    _fill_copyright(window, notice="Copyright (c) {year} {shot_at}")

    assert "{shot_at}" in window._copyright_dialog._preview.toPlainText()  # noqa: SLF001
    assert window._copyright_dialog.fields is None  # noqa: SLF001
    assert not window._writes_copyright()  # noqa: SLF001


def test_copyright_reaches_the_save_options_summary(window: gui.MainWindow) -> None:
    """The Save button says the copyright is part of what it writes."""
    assert "copyright" not in window._save_options_summary()  # noqa: SLF001

    _fill_copyright(window)

    assert "copyright" in window._save_options_summary()  # noqa: SLF001


def test_save_writes_the_copyright_dated_by_the_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single save stamps the credit, with the year read off that photo."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    extra = captured["extra"]
    assert extra["EXIF:Copyright"] == "Copyright (c) 2011 Ada Lovelace"  # type: ignore[index]
    assert extra["XMP-dc:Creator"] == "Ada Lovelace"  # type: ignore[index]


def test_a_photo_generated_before_it_was_opened_reads_its_copyright_tags(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proposal fills the existing metadata, not the tags the row needs, so opening reads them."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    context = ImageContext(field_sources=_taken(2011, XMP_Rights="(c) 2019 Someone Else"))
    _patch_gui(monkeypatch, "read_image_context", lambda _p, **_k: context)
    _add_dir(window, {"a": img})
    _fill_copyright(window)
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=img,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="T",
            description="D",
            keywords=[],
        ),
    )

    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._planned_copyright.text() == "(keeps the notice it has)"  # noqa: SLF001


def test_the_copyright_row_compares_the_file_with_what_a_save_writes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing shows the notice on the file; New follows the settings, dated by the photo."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    context = ImageContext(
        existing_copyright="(c) 2019 Someone Else",
        field_sources=_taken(2011, XMP_Rights="(c) 2019 Someone Else"),
    )
    _patch_gui(monkeypatch, "read_image_context", lambda _p, **_k: context)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._existing_copyright.text() == "(c) 2019 Someone Else"  # noqa: SLF001
    assert window._detail._planned_copyright.text() == "(not written)"  # noqa: SLF001

    _fill_copyright(window)
    assert window._detail._planned_copyright.text() == "(keeps the notice it has)"  # noqa: SLF001

    window._copyright_dialog._preserve_copyright_box.setChecked(False)  # noqa: SLF001
    assert window._detail._planned_copyright.text() == "Copyright (c) 2011 Ada Lovelace"  # noqa: SLF001

    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001
    assert window._detail._planned_copyright.text() == "(not written)"  # noqa: SLF001


def test_the_copyright_row_says_none_for_a_photo_without_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare photo reads '(none)' on the Existing side, like the other empty fields."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    assert window._detail._existing_copyright.text() == "(none)"  # noqa: SLF001


def test_a_saved_notice_takes_the_photo_out_of_no_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save records the notice it wrote, so the filter lets go of the photo with no rescan."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011)),
    )
    _add_dir(window, {"a": img})
    window._scan._on_done({str(img): set()})  # noqa: SLF001
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)

    _save_one(window)

    assert not photo_matches_filter(window._items[str(img)], FILTER_NO_COPYRIGHT)  # noqa: SLF001


def test_save_writes_nothing_extra_without_a_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The usual save is unchanged: no copyright configured, no extra tags."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001

    _save_one(window)

    assert captured["extra"] == {}


def test_a_copyright_alone_is_enough_to_save(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every generated field off, the save still stamps the credit rather than nagging."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2025)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    _fill_copyright(window)
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)

    _save_one(window)

    assert captured["title"] is None
    assert captured["extra"]["EXIF:Artist"] == "Ada Lovelace"  # type: ignore[index]


def test_save_selected_stamps_a_copyright_on_photos_never_generated(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An already-tagged photo gets the notice alone; the generated one gets its text as well."""
    fresh = _jpeg(tmp_path / "a.jpg")
    tagged = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=["Old"])
    _stub_save_helper(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011)),
    )
    written: dict[str, dict[str, object]] = {}

    def fake_write(path: Path, keywords: KeywordSet, **kwargs: object) -> bool:
        written[path.name] = {"keywords": keywords, **kwargs}
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    _add_dir(window, {"a": fresh, "b": tagged})
    item = window._items[str(fresh)]  # noqa: SLF001
    item.proposal = ProposalSnapshot()
    item.title = "New Title"
    _select(window, window._tree.leaf_for(tagged))  # noqa: SLF001 - opened, so its fields are seeded
    _fill_copyright(window)

    window.runs.saves.save_selected()
    _drain_save(window)

    assert written["a.jpg"]["title"] == "New Title"
    assert written["b.jpg"]["title"] is None
    assert written["b.jpg"]["description"] is None
    assert written["b.jpg"]["keywords"].is_empty()  # type: ignore[attr-defined]
    extra = written["b.jpg"]["extra"]
    assert extra["EXIF:Copyright"] == "Copyright (c) 2011 Ada Lovelace"  # type: ignore[index]
    # A stamp says nothing about generation, so the tagged photo keeps its status word.
    assert window._items[str(tagged)].status != SAVED  # noqa: SLF001
    assert window._items[str(fresh)].status == SAVED  # noqa: SLF001


def test_save_selected_without_a_copyright_still_needs_a_proposal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing to stamp, a photo never generated has nothing to save, and the line says how."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})

    window.runs.saves.save_selected()

    assert window.runs.saves._batch_job.thread is None  # noqa: SLF001
    assert "Settings > Copyright" in window._status.text()  # noqa: SLF001


def test_save_worker_dates_each_photo_in_the_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch save reads every capture year once, then stamps each photo with its own."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    old, new = tmp_path / "old.jpg", tmp_path / "new.jpg"
    reads: list[list[Path]] = []

    def fake_sources(paths: list[Path], _tags: object, **_kwargs: object) -> dict[Path, object]:
        reads.append(list(paths))
        return {old: _taken(2011), new: _taken(2025)}

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    written: dict[str, object] = {}

    def fake_write(path: Path, _keywords: object, **kwargs: object) -> bool:
        written[path.name] = kwargs["extra"]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {year} {artist}",
        rights="",
        marked=None,
    )
    jobs = [
        SaveJob(path=path, keywords=KeywordSet(), title=None, description=None)
        for path in (old, new)
    ]

    workers.SaveWorker(jobs, options=SaveOptions(extra_fields=fields)).run()

    assert reads == [[old, new]]  # one batched read for the whole save
    assert written["old.jpg"]["EXIF:Copyright"] == "(c) 2011 Ada"  # type: ignore[index]
    assert written["new.jpg"]["EXIF:Copyright"] == "(c) 2025 Ada"  # type: ignore[index]


def test_a_long_save_keeps_a_notice_added_to_a_later_photo_meanwhile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save read the tags of every photo at its start, and wrote over the newer notice."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    photos = [tmp_path / f"{number}.jpg" for number in range(100)]
    held = {path: _taken(2011) for path in photos}
    written: dict[Path, dict[str, object]] = {}

    def fake_sources(paths: list[Path], _tags: object, **_kwargs: object) -> dict[Path, object]:
        return {path: held[path] for path in paths}

    def fake_write(path: Path, _keywords: object, **kwargs: object) -> bool:
        written[path] = kwargs["extra"]  # type: ignore[assignment]
        # Another app gives the last photo a notice while the first ones are written.
        held[photos[-1]] = _taken(2011, EXIF_Copyright="(c) 2011 Grace")
        return True

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {year} {artist}",
        rights="",
        marked=None,
    )
    jobs = [
        SaveJob(path=path, keywords=KeywordSet(), title=None, description=None) for path in photos
    ]

    workers.SaveWorker(jobs, options=SaveOptions(extra_fields=fields)).run()

    assert written[photos[0]]["EXIF:Copyright"] == "(c) 2011 Ada"
    assert "EXIF:Copyright" not in written[photos[-1]]


def test_a_save_stopped_while_it_reads_the_copyright_tags_ends_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel and closing waited until the tags of every photo in the save had been read."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    photos = [tmp_path / f"{number}.jpg" for number in range(1000)]
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {year}",
        rights="",
        marked=None,
    )
    worker = workers.SaveWorker(
        [
            SaveJob(path=path, keywords=KeywordSet(), title=None, description=None)
            for path in photos
        ],
        options=SaveOptions(extra_fields=fields),
    )
    read: list[Path] = []

    def fake_sources(paths: list[Path], _tags: object, **_kwargs: object) -> dict[Path, object]:
        read.extend(paths)
        worker.stop()  # Cancel, pressed during the first read
        return {path: _taken(2011) for path in paths}

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    written: list[Path] = []
    monkeypatch.setattr(
        metadata.photo_write,
        "write_metadata",
        lambda path, *_args, **_kwargs: bool(written.append(path)) or True,
    )

    worker.run()

    assert 0 < len(read) < 100  # noqa: PLR2004 - a small part of the save
    assert written == []


def test_save_worker_skips_only_the_photo_whose_notice_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable notice would be taken for none and written over; the other photo saves."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    good, bad = tmp_path / "good.jpg", tmp_path / "bad.jpg"

    def fake_sources(
        _paths: list[Path],
        _tags: object,
        *,
        unreadable: dict[Path, str],
        **_kwargs: object,
    ) -> dict[Path, object]:
        unreadable[bad] = "bad.xmp: format error"
        return {good: _taken(2011)}

    _patch_gui(monkeypatch, "read_field_sources", fake_sources)
    written: list[str] = []

    def fake_write(path: Path, _keywords: object, **_kwargs: object) -> bool:
        written.append(path.name)
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="(c) {artist}",
        rights="",
        marked=None,
    )
    jobs = [
        SaveJob(path=path, keywords=KeywordSet(), title=None, description=None)
        for path in (good, bad)
    ]
    worker = workers.SaveWorker(jobs, options=SaveOptions(extra_fields=fields))
    results: dict[str, bool] = {}
    worker.file_done.connect(lambda path, ok, *_rest: results.__setitem__(Path(path).name, ok))

    worker.run()

    assert written == ["good.jpg"]
    assert results == {"good.jpg": True, "bad.jpg": False}


def test_save_worker_counts_a_photo_that_keeps_its_notice_as_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copyright-only save of a photo that has one writes nothing, and reports success."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))
    image = tmp_path / "a.jpg"
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2011, EXIF_Copyright="(c) 2011")),
    )

    def _refuse(*_a: object, **_k: object) -> bool:
        message = "nothing to write, so no write"
        raise AssertionError(message)

    monkeypatch.setattr(metadata.photo_write, "write_metadata", _refuse)
    fields, _error = build_copyright_fields(artist="", notice="(c) {year}", rights="", marked=None)
    job = SaveJob(path=image, keywords=KeywordSet(), title=None, description=None)
    worker = workers.SaveWorker([job], options=SaveOptions(extra_fields=fields))
    done: list[tuple[str, bool]] = []
    worker.file_done.connect(lambda path, ok: done.append((path, ok)))

    worker.run()

    assert done == [(str(image), True)]


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not on PATH")
def test_a_save_records_the_title_and_the_notice_that_the_files_hold(tmp_path: Path) -> None:
    """The window showed the user's title and notice, though the sidecar and the RAW kept theirs."""
    raw, jpeg = tmp_path / "IMG.orf", _jpeg(tmp_path / "IMG.jpg")
    with ExifToolHelper() as et:
        et.set_tags([str(jpeg)], {"XMP-dc:Rights": "(c) Grace"}, params=["-overwrite_original"])
        jpeg.rename(raw)
        # Since the JPEG was read, the RAW's save made the sidecar with a title of its own.
        et.execute("-o", str(tmp_path / "IMG.xmp"), "-XMP-dc:Title=Dawn", str(_jpeg(jpeg)))
    item = PhotoItem(
        path=jpeg,
        title="Heron",
        keywords=["Bird"],
        edited_fields={FIELD_TITLE, FIELD_KEYWORDS},
        known_fields=set(),
    )
    fields, _error = build_copyright_fields(artist="", notice="(c) Ada", rights="", marked=None)
    options = SaveOptions(overwrite_title=False, extra_fields=fields)
    worker = workers.SaveWorker(
        [build_save_job(item, options)],
        options=options,
        seed_raws={jpeg: raw},
    )
    worker.file_done.connect(lambda _path, ok, job, _kept: apply_write_result(item, job, ok=ok))

    worker.run()

    assert (item.status, item.disk.title, item.disk.copyright) == (SAVED, "Dawn", None)
    assert item.known_fields == {FIELD_TITLE, FIELD_KEYWORDS}
    # The next save with Overwrite Title on writes the one that was typed.
    assert item.fields_to_save == {FIELD_TITLE}


def test_save_worker_skips_the_capture_read_without_a_copyright(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save that writes no copyright costs exactly what it always did."""
    _patch_gui(monkeypatch, "managed_helper", lambda _et: nullcontext(None))

    def _refuse(*_a: object, **_k: object) -> dict[Path, int]:
        message = "no copyright, no capture-date read"
        raise AssertionError(message)

    _patch_gui(monkeypatch, "read_field_sources", _refuse)
    monkeypatch.setattr(metadata.photo_write, "write_metadata", lambda *_a, **_k: True)
    jobs = [SaveJob(path=tmp_path / "a.jpg", keywords=KeywordSet(), title="T", description=None)]

    workers.SaveWorker(jobs, options=SaveOptions()).run()


def test_saving_settings_persists_the_copyright(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save Settings as Defaults writes the [copyright] table CLI runs read too."""
    config = tmp_path / "config.toml"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    _fill_copyright(window, rights="© {year} {artist}")
    window._copyright_dialog._preserve_copyright_box.setChecked(False)  # noqa: SLF001

    window._config_saver.save()  # noqa: SLF001

    import tomllib  # noqa: PLC0415 - test-local parser.

    saved = tomllib.loads(config.read_text(encoding="utf-8"))["copyright"]
    assert saved["artist"] == "Ada Lovelace"
    assert saved["copyright_notice"] == "Copyright (c) {year} {artist}"
    assert saved["rights"] == "© {year} {artist}"
    assert saved["marked"] is True
    assert saved["preserve_copyright"] is False
    assert window._copyright_dialog.fields is not None  # noqa: SLF001
    assert not window._copyright_dialog.fields.preserve  # noqa: SLF001


def test_copyright_fields_fill_the_dialog(window: gui.MainWindow) -> None:
    """
    The form grows its fields, whatever the platform style says.

    QMacStyle leaves them at their size hint, which cut the notice field down to a couple of hundred
    pixels and hid the example template it carries.
    """
    form = window._copyright_dialog.findChild(QFormLayout)  # noqa: SLF001
    assert form is not None
    assert form.fieldGrowthPolicy() == QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow


def test_insert_buttons_build_a_notice_without_typing_it(window: gui.MainWindow) -> None:
    """The three buttons cover the parts of a notice a keyboard makes awkward."""
    _focus_copyright(window, window._copyright_dialog._notice_field)  # noqa: SLF001

    _copyright_button(window, "©").click()
    _copyright_button(window, "{year}").click()
    _copyright_button(window, "{artist}").click()

    assert window._copyright_dialog._notice_field.text() == "©{year}{artist}"  # noqa: SLF001
    window._copyright_dialog.close()  # noqa: SLF001


def test_insert_falls_back_to_the_notice_field(window: gui.MainWindow) -> None:
    """With the cursor nowhere, the notice is the field a template belongs in."""
    _copyright_button(window, "{year}").click()

    assert window._copyright_dialog._notice_field.text() == "{year}"  # noqa: SLF001


def test_copyright_preview_grows_with_its_content(window: gui.MainWindow) -> None:
    """
    The preview is a box that fits its lines, not a label the dialog squeezes.

    A label grew past the space the dialog gave it as fields were filled in, and its last tag line
    was cut off mid-text.
    """
    preview = window._copyright_dialog._preview  # noqa: SLF001
    _fill_copyright(window, artist="", notice="", marked=None)
    short = preview.height()

    _fill_copyright(window, rights="© {year} {artist}")

    assert preview.height() > short
    assert preview.toPlainText().splitlines()[-1].startswith("XMP-xmpRights:Marked")


def test_copyright_preview_flags_a_notice_exif_cannot_promise(window: gui.MainWindow) -> None:
    """A copyright sign in the EXIF notice is a bet on the reader, and the preview says so."""
    _fill_copyright(window, notice="Copyright © {year} {artist}")

    assert "EXIF:Copyright" in window._copyright_dialog._warning.text()  # noqa: SLF001
    assert "Exif 3.0" in window._copyright_dialog._warning.text()  # noqa: SLF001


def test_copyright_preview_stays_quiet_for_a_plain_notice(window: gui.MainWindow) -> None:
    """The usual ASCII notice gets no warning, so the one above means something."""
    _fill_copyright(window, notice="Copyright (c) {year} {artist}")

    assert window._copyright_dialog._warning.text() == ""  # noqa: SLF001


def test_write_copyright_toggle_skips_the_block(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchecking Write Copyright skips the credit without clearing what the dialog holds."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    captured = _capture_write(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_field_sources",
        lambda paths, _tags, **_k: dict.fromkeys(paths, _taken(2025)),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._detail._title.setText("New Title")  # noqa: SLF001
    _fill_copyright(window)
    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001

    _save_one(window)

    assert captured["extra"] == {}
    # The dialog still holds it, ready for the next save.
    assert window._copyright_dialog._notice_field.text() != ""  # noqa: SLF001


def test_write_copyright_toggle_reaches_the_save_summary(window: gui.MainWindow) -> None:
    """The Save button stops claiming a copyright it is no longer writing."""
    _fill_copyright(window)
    assert "copyright" in window._save_options_summary()  # noqa: SLF001

    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001

    assert "copyright" not in window._save_options_summary()  # noqa: SLF001


def test_write_copyright_is_grayed_out_until_there_is_one(window: gui.MainWindow) -> None:
    """A toggle for something that cannot happen yet says so instead of looking like a choice."""
    _fill_copyright(window, artist="", notice="", marked=None)
    assert not window._save_options_menu.write_copyright.isEnabled()  # noqa: SLF001
    assert "Settings > Copyright" in window._save_options_menu.write_copyright.toolTip()  # noqa: SLF001

    _fill_copyright(window)

    assert window._save_options_menu.write_copyright.isEnabled()  # noqa: SLF001
    assert window._save_options_menu.write_copyright.isChecked()  # noqa: SLF001


def test_a_save_waits_while_the_copyright_has_an_error(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo in the notice left the credit out of every photo, and nothing said so."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    captured = _capture_write(monkeypatch)
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    status, toggle = window._status, window._save_options_menu.write_copyright  # noqa: SLF001
    _fill_copyright(window, notice="(c) {shot_at} Ana")

    for save in (
        lambda: _save_one(window),
        window.runs.saves.save_selected,
        window.runs._continue_after_run,  # noqa: SLF001 - the save a finished run chains
        lambda: window._on_autosave_toggled(enabled=True),  # noqa: SLF001
    ):
        status.setText("")
        save()
        assert "Settings > Copyright has an error" in status.text()
    assert captured == {}
    assert "has an error" in _unwrapped(toggle.toolTip())

    # Unchecking the toggle is the way out for an error in set_tags, which no dialog edits.
    assert toggle.isEnabled()
    toggle.setChecked(False)
    _save_one(window)
    assert captured["path"] == a
    assert captured["extra"] == {}


def test_a_copyright_alone_needs_its_toggle_on(window: gui.MainWindow) -> None:
    """With every field off and the copyright skipped, a save would write nothing and says so."""
    _fill_copyright(window)
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)
    assert window.save_refusal() == ""

    window._save_options_menu.write_copyright.setChecked(False)  # noqa: SLF001

    assert "Pick at least one field" in window.save_refusal()


def test_a_new_copyright_template_rereads_the_tags_it_needs(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A template naming a tag the old one did not kept showing the old read's empty value."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.field_sources_read = True
    window.review._field_tags_read = ("XMP:SomethingElse",)  # noqa: SLF001 - as if read for another one

    window._on_copyright_changed()  # noqa: SLF001

    assert item.field_sources_read is False


def test_a_half_typed_template_reads_nothing_and_a_saved_photo_is_reread(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each keystroke could start a read; and the open photo, saved, was skipped as not loaded."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    window.review.current = item
    item.loaded = False
    reads: list[Path] = []
    # Off the UI thread now: the read goes through the background job a photo opens with.
    monkeypatch.setattr(window.review, "start_open_reads", reads.append)

    real_fields = type(window._copyright_dialog).fields  # noqa: SLF001
    parses = [False]
    monkeypatch.setattr(
        type(window._copyright_dialog),  # noqa: SLF001
        "fields",
        property(lambda self: real_fields.fget(self) if parses[0] else None),
    )
    window._on_copyright_changed()  # noqa: SLF001
    assert reads == []  # a template that does not parse reads nothing

    parses[0] = True
    window.review._field_tags_read = ()  # noqa: SLF001 - nothing read yet, so the template is new
    window._on_copyright_changed()  # noqa: SLF001
    assert reads == [item]
