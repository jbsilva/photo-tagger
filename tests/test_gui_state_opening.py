"""Tests for what opening a photo reads from its file, and how the result lands on the photo."""

from pathlib import Path

from photo_tagger.gui_state.items import PhotoItem, mark_for_reread
from photo_tagger.metadata import SOURCE_SIDECAR, CaptionValue, ImageContext
from photo_tagger.models import KeywordSet


def _context(keywords: list[str]) -> ImageContext:
    """Return the existing metadata a strict read finds: these keywords, nothing else."""
    return ImageContext(existing_keywords=KeywordSet(subject=keywords))


def _captions(title: str) -> dict[str, list[CaptionValue]]:
    """Return the caption values of a file whose title is *title* and that has no description."""
    from photo_tagger.metadata import FIELD_DESCRIPTION, FIELD_TITLE  # noqa: PLC0415

    return {FIELD_TITLE: [CaptionValue(title, SOURCE_SIDECAR)], FIELD_DESCRIPTION: []}


def test_open_needs_names_the_reads_a_photo_still_owes() -> None:
    """A new photo owes every read; one read before owes none, until its file changes."""
    from photo_tagger.gui_state.opening import open_needs  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"))
    assert open_needs(item).any
    item.loaded = item.caption_sources_read = item.field_sources_read = item.sources_read = True
    assert not open_needs(item).any

    mark_for_reread(item)

    assert open_needs(item).load
    assert item.reads_epoch == 1


def test_apply_open_reads_seeds_the_working_copy_once() -> None:
    """The first read seeds the fields to edit; a reread after a save leaves edits alone."""
    from photo_tagger.gui_state.opening import OpenReads, apply_open_reads  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"))
    reads = OpenReads(context=_context(["Beach"]), captions=_captions(" Old Title "), sources=["x"])

    apply_open_reads(item, reads)

    assert item.loaded
    assert item.title == "Old Title"
    assert item.keywords == ["Beach"]
    assert item.existing_sources == ["x"]
    item.title = "Mine"
    mark_for_reread(item)
    apply_open_reads(item, OpenReads(context=_context([]), captions=_captions("New")))
    assert item.title == "Mine"
    assert item.disk.title == "New"


def test_apply_open_reads_holds_saving_back_for_an_unreadable_photo() -> None:
    """A strict read that failed, or ExifTool that failed, marks the photo; it stays unloaded."""
    from photo_tagger.gui_state.opening import OpenReads, apply_open_reads  # noqa: PLC0415

    unreadable = PhotoItem(path=Path("/a.jpg"))
    apply_open_reads(unreadable, OpenReads(unreadable="bad file"))
    broken = PhotoItem(path=Path("/b.jpg"))
    apply_open_reads(broken, OpenReads(sources=["y"], failure="no exiftool"))

    assert (unreadable.metadata_unreadable, unreadable.error, unreadable.loaded) == (
        True,
        "bad file",
        False,
    )
    assert (broken.metadata_unreadable, broken.error) == (True, "no exiftool")
    assert broken.existing_sources == ["y"]  # what was read before the failure stands


def test_apply_open_reads_keeps_what_the_photo_already_has() -> None:
    """A late result changes nothing that another path read meanwhile."""
    from photo_tagger.gui_state.opening import OpenReads, apply_open_reads  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), sources_read=True, existing_sources=["kept"])
    item.caption_sources_read = True

    apply_open_reads(item, OpenReads(captions=_captions("late"), sources=["late"]))

    assert item.existing_sources == ["kept"]
    assert item.existing_caption_sources == {}


def test_a_read_that_works_drops_the_reason_of_the_one_before() -> None:
    """The report showed "bad file" for a photo that reads well by now."""
    from photo_tagger.gui_state.opening import OpenReads, apply_open_reads  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"))
    apply_open_reads(item, OpenReads(unreadable="bad file"))
    apply_open_reads(item, OpenReads(context=_context(["Frog"])))

    assert (item.metadata_unreadable, item.error, item.loaded) == (False, "", True)
