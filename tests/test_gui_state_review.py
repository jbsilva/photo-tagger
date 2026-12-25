"""Tests for the detail pane's notes: where a caption came from, and mixed scripts."""

from photo_tagger.gui_state.review import (
    caption_source_note,
    foreign_terms_note,
    mark_mixed_script,
    source_label,
)
from photo_tagger.metadata import SOURCE_IMAGE, SOURCE_SIDECAR, CaptionValue


def test_caption_source_note_names_the_file_a_value_came_from() -> None:
    """With one source there is nothing to compare, so the note is just where it was read."""
    note = caption_source_note([CaptionValue("A caption.", SOURCE_SIDECAR)])
    assert note == "from XMP sidecar"
    assert caption_source_note([]) == ""


def test_caption_source_note_names_the_value_a_sidecar_shadows() -> None:
    """
    A caption left inside the photo is named, not hidden.

    photo-tagger writes the sidecar and reads it back first, so the camera's placeholder is still on
    the photo and still what a plain `exiftool photo.dng` prints.
    """
    note = caption_source_note(
        [
            CaptionValue("A man and a woman sit on a beach.", SOURCE_SIDECAR),
            CaptionValue("default", SOURCE_IMAGE),
        ],
    )
    assert note.splitlines() == [
        "from XMP sidecar",
        'shadows "default" in the image file',
    ]


def test_caption_source_note_stays_quiet_when_both_files_agree() -> None:
    """The same value in both files shadows nothing, so there is nothing to report."""
    note = caption_source_note(
        [CaptionValue("Same.", SOURCE_SIDECAR), CaptionValue("Same.", SOURCE_IMAGE)],
    )
    assert note == "from XMP sidecar"


def test_source_label_passes_an_unknown_source_through() -> None:
    """A source name with no label of its own is shown as it came, not dropped."""
    assert source_label(SOURCE_IMAGE) == "image file"
    assert source_label("something else") == "something else"


def test_mark_mixed_script_marks_only_a_flagged_row() -> None:
    """The Status cell carries the mark so a flagged photo is visible without the filter on."""
    assert mark_mixed_script("ready", ["陶笛"]) == "ready ⚠"
    assert mark_mixed_script("ready", []) == "ready"
    # A photo with no status text yet still has to show the mark rather than a leading space.
    assert mark_mixed_script("", ["陶笛"]) == "⚠"


def test_foreign_terms_note_names_the_words_to_check() -> None:
    """The detail pane points at the exact terms, and says nothing when there are none."""
    assert foreign_terms_note([]) == ""
    note = foreign_terms_note(["陶笛", "居酒屋"])
    assert "陶笛, 居酒屋" in note
