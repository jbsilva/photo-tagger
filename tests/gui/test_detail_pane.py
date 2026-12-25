# mypy: ignore-errors
"""Headless window tests: the detail pane of the open photo."""

import os
from pathlib import Path

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_helpers import (
    _add_dir,
    _drain_open,
    _jpeg,
    _patch_gui,
    _select,
    _stub_reads,
)
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QApplication,
)

from photo_tagger import gui
from photo_tagger.gui_state.items import FAILED
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    ImageContext,
)
from photo_tagger.models import KeywordSet


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_selecting_a_photo_loads_and_populates(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting a file shows existing metadata and seeds the editable fields."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    window._tree.setCurrentItem(leaf)  # noqa: SLF001 - triggers _on_current_changed

    # The reads run in the background, and nothing can be typed until they land.
    assert not window._detail._title.isEnabled()  # noqa: SLF001
    _drain_open(window)
    assert window._detail._title.isEnabled()  # noqa: SLF001
    assert window._detail._existing_title.text() == "Old Title"  # noqa: SLF001
    assert "Beach" in window._detail._existing_keywords.toPlainText()  # noqa: SLF001
    assert window._detail._title.text() == "Old Title"  # noqa: SLF001
    assert window._detail._keywords.toPlainText() == "Beach"  # noqa: SLF001


def test_hierarchy_preview_updates_from_keywords(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Editing the keywords field refreshes the resulting-hierarchy preview."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window._save_options_menu.overwrite_actions[FIELD_KEYWORDS].setChecked(True)  # noqa: SLF001
    window._detail._keywords.setPlainText("Duck<Bird<Animal")  # noqa: SLF001 - triggers textChanged
    assert window._detail._hierarchy.toPlainText() == "Animal\n└─ Bird\n   └─ Duck"  # noqa: SLF001


def test_detail_columns_line_up_row_by_row(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Each row's Existing and New widget share a top edge, which is the point of the two columns.

    The source notes broke this once by being nested in their field's grid cell: the grid then sized
    the row by the read-only box's sizeHint rather than its minimum, stretching the Description row
    and leaving the New box floating in the middle of it.
    """
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(
        monkeypatch,
        keywords=["Beach"],
        captions={
            FIELD_TITLE: [CaptionValue("A Title", SOURCE_SIDECAR)],
            FIELD_DESCRIPTION: [
                CaptionValue("A real caption.", SOURCE_SIDECAR),
                CaptionValue("default", SOURCE_IMAGE),
            ],
        },
    )
    _add_dir(window, {"a": img})
    window.resize(1200, 900)
    window.show()
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    QApplication.processEvents()

    rows = (
        (window._detail._existing_title, window._detail._title),  # noqa: SLF001
        (window._detail._existing_description, window._detail._description),  # noqa: SLF001
        (window._detail._existing_keywords, window._detail._keywords),  # noqa: SLF001
    )
    assert [existing.y() for existing, _new in rows] == [new.y() for _existing, new in rows]


def test_detail_pane_hides_the_source_note_for_a_field_no_file_carries(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty note would still cost a line of the pane, so it is hidden instead."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(
        monkeypatch,
        keywords=[],
        captions={FIELD_TITLE: [], FIELD_DESCRIPTION: []},
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    # isHidden, not isVisible: nothing is visible in a window the test never shows, but only an
    # explicit hide sets isHidden.
    assert window._detail._title_source.isHidden()  # noqa: SLF001
    assert window._detail._description_source.isHidden()  # noqa: SLF001


def test_opening_a_photo_seeds_the_new_column_like_the_existing_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo opened without generating starts with its own keywords, chains and all."""
    img = _jpeg(tmp_path / "a.jpg")
    _patch_gui(
        monkeypatch,
        "read_caption_values",
        lambda _p, **_k: {FIELD_TITLE: [], FIELD_DESCRIPTION: []},
    )
    _patch_gui(
        monkeypatch,
        "read_image_context",
        lambda _p, **_kwargs: ImageContext(
            existing_keywords=KeywordSet(
                subject=["Animal", "Bird", "Duck", "Sky"],
                hierarchical=["Animal|Bird|Duck"],
            ),
        ),
    )
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    # Both columns render the same way, so they can be read line by line.
    assert window._detail._keywords.toPlainText() == window._detail._existing_keywords.toPlainText()  # noqa: SLF001
    assert window._detail._keywords.toPlainText() == "Duck<Bird<Animal\nSky"  # noqa: SLF001


def test_selecting_shows_metadata_source(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Source field reports where the existing metadata was read from."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _patch_gui(monkeypatch, "read_metadata_sources", lambda _p, **_k: ["XMP sidecar"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    assert window._detail._existing_source.text() == "(from XMP sidecar)"  # noqa: SLF001


def test_file_failure_surfaces_reason_on_the_open_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed photo records its reason, shows the error banner, and tooltips the tree cell."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - open the photo

    window.runs._on_file_failed(str(img), "model unreachable")  # noqa: SLF001

    item = window._items[str(img)]  # noqa: SLF001
    assert item.status == FAILED
    assert item.error == "model unreachable"
    assert not window._detail._error_banner.isHidden()  # noqa: SLF001
    assert "model unreachable" in window._detail._error_banner.text()  # noqa: SLF001
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.toolTip(2) == "model unreachable"  # Status column


def test_opening_a_healthy_photo_hides_the_error_banner(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The banner only shows for the failed photo; opening a healthy one clears it."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    window.runs._on_file_failed(str(a), "boom")  # noqa: SLF001
    assert not window._detail._error_banner.isHidden()  # noqa: SLF001

    _select(window, window._tree.leaf_for(b))  # noqa: SLF001 - healthy photo
    assert window._detail._error_banner.isHidden()  # noqa: SLF001


def test_details_disclosure_expands_and_collapses(window: gui.MainWindow) -> None:
    """The keyword-change details start collapsed and follow the disclosure toggle."""
    assert window._detail._details_panel.isHidden()  # noqa: SLF001
    window._detail._details_toggle.setChecked(True)  # noqa: SLF001
    assert not window._detail._details_panel.isHidden()  # noqa: SLF001
    assert window._detail._details_toggle.arrowType() == Qt.ArrowType.DownArrow  # noqa: SLF001
    window._detail._details_toggle.setChecked(False)  # noqa: SLF001
    assert window._detail._details_panel.isHidden()  # noqa: SLF001
    assert window._detail._details_toggle.arrowType() == Qt.ArrowType.RightArrow  # noqa: SLF001


def test_details_toggle_summarizes_keyword_changes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The collapsed disclosure still shows how many keywords a save would add or remove."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001

    window._detail._keywords.setPlainText("Beach\nEagle")  # noqa: SLF001 - one new keyword
    assert "+1" in window._detail._details_toggle.text()  # noqa: SLF001

    window._detail._keywords.setPlainText("Beach")  # noqa: SLF001 - back to the existing set
    assert "no change" in window._detail._details_toggle.text()  # noqa: SLF001


def test_the_detail_pane_says_when_the_text_mixes_writing_systems(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The note sits over the editable fields and clears for a photo with nothing wrong."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([flagged, clean])
    items = window._items  # noqa: SLF001
    items[str(flagged)].foreign_terms = ["陶笛"]

    window.review.show_item(items[str(flagged)])
    assert "陶笛" in window._detail._review_note.text()  # noqa: SLF001

    window.review.show_item(items[str(clean)])
    assert window._detail._review_note.text() == ""  # noqa: SLF001


def test_the_fields_sit_below_the_preview_not_over_it(window: gui.MainWindow) -> None:
    """With height to spare, the layout gave the preview 0 px and drew the fields over it."""
    from PySide6.QtGui import QPixmap  # noqa: PLC0415

    detail = window._detail  # noqa: SLF001
    detail.preview.setPixmap(QPixmap(1200, 800))
    window.resize(1300, 1000)
    window.show()
    QApplication.processEvents()

    preview = detail.preview
    title_top = detail._title.mapTo(detail.widget(), QPoint(0, 0)).y()  # noqa: SLF001
    assert preview.height() >= preview.minimumHeight()
    assert title_top > preview.geometry().bottom()
