"""Tests for the texts of the Undo Writes dialog."""

from datetime import UTC, datetime
from pathlib import Path

from photo_tagger.gui_state.undo_view import (
    journal_label,
    journal_time,
    photos_beside,
    reverted_images,
    undo_action_label,
    undo_details_text,
    undo_summary,
)
from photo_tagger.metadata.undo import CHANGED, DELETED, RESTORED, UndoResult, WriteRecord


def test_journal_time_parses_the_run_start_from_the_name() -> None:
    """Journals are named after their UTC start time, which is what the list shows."""
    assert journal_time(Path("20260501143005-4242.jsonl")) == datetime(
        2026,
        5,
        1,
        14,
        30,
        5,
        tzinfo=UTC,
    )
    assert journal_time(Path("not-a-journal.jsonl")) is None
    # Right width, impossible date: still not one of ours.
    assert journal_time(Path("99999999999999-1.jsonl")) is None


def test_journal_time_reads_a_microsecond_stamp() -> None:
    """Journals now carry microseconds so two runs in one second stay apart; both widths read."""
    assert journal_time(Path("20260501143005123456-4242.jsonl")) == datetime(
        2026,
        5,
        1,
        14,
        30,
        5,
        123456,
        tzinfo=UTC,
    )


def test_journal_label_names_the_run_and_its_size() -> None:
    """One row per recorded run: when it ran, and how much it wrote."""
    label = journal_label(Path("20260501143005-4242.jsonl"), 128)
    assert "128 files" in label
    assert "2026-05-01" in label


def test_journal_label_falls_back_to_the_file_name() -> None:
    """A journal named by hand still lists, rather than vanishing from the dialog."""
    assert journal_label(Path("mine.jsonl"), 1).startswith("mine")


def test_undo_action_label_translates_the_outcomes() -> None:
    """The dialog reads in words, not in the log's identifiers."""
    assert undo_action_label(RESTORED) == "restored"
    assert undo_action_label(CHANGED) == "changed since the run"
    assert undo_action_label("something-new") == "something-new"


def test_undo_summary_counts_what_was_put_back() -> None:
    """The status line separates what was reverted from what was deliberately left alone."""
    assert "recorded no writes" in undo_summary([])
    all_good = [UndoResult(Path("/a.xmp"), RESTORED), UndoResult(Path("/b.xmp"), DELETED)]
    assert undo_summary(all_good) == "Put back 2 files."
    mixed = [*all_good, UndoResult(Path("/c.xmp"), CHANGED, "changed since the run")]
    assert undo_summary(mixed) == "Put back 2 files; left 1 alone."


def test_reverted_images_names_each_photo_an_undo_put_back_once() -> None:
    """A photo whose sidecar and file were both put back is named once; a refused one is not."""
    records = [
        WriteRecord(image="/p/a.cr3", target="/p/a.xmp", created=True),
        WriteRecord(image="/p/a.cr3", target="/p/a.cr3", created=False),
        WriteRecord(image="/p/b.cr3", target="/p/b.xmp", created=True),
    ]
    results = [
        UndoResult(Path("/p/a.xmp"), DELETED),
        UndoResult(Path("/p/a.cr3"), RESTORED),
        UndoResult(Path("/p/b.xmp"), CHANGED, "edited since"),
    ]
    assert reverted_images(records, results) == ["/p/a.cr3"]


def test_reverted_images_names_every_photo_that_shares_a_sidecar() -> None:
    """A RAW and its JPEG write one sidecar: putting it back refreshes both, not the last one."""
    records = [
        WriteRecord(image="/p/a.cr3", target="/p/a.xmp", created=True),
        WriteRecord(image="/p/a.jpg", target="/p/a.xmp", created=False),
    ]
    results = [UndoResult(Path("/p/a.xmp"), DELETED)]
    assert reverted_images(records, results) == ["/p/a.cr3", "/p/a.jpg"]


def test_reverted_images_knows_the_other_spelling_of_a_sidecar() -> None:
    """The RAW wrote the same file under another name, and kept its saved mark after the undo."""
    records = [
        WriteRecord(image="/p/img.jpg", target="/p/img.xmp", created=True),
        WriteRecord(image="/p/IMG.CR3", target="/p/IMG.xmp", created=False),
    ]
    results = [UndoResult(Path("/p/img.xmp"), DELETED, also=("/p/IMG.xmp",))]
    assert reverted_images(records, results) == ["/p/img.jpg", "/p/IMG.CR3"]


def test_reverted_images_ignores_a_result_no_record_explains() -> None:
    """An outcome for a file the journal never listed names no photo."""
    results = [UndoResult(Path("/elsewhere/c.xmp"), DELETED)]
    assert reverted_images([], results) == []


def test_an_undone_save_concerns_the_photos_of_the_same_name() -> None:
    """The sidecar it deleted was the RAW's too, on macOS also when the names differ in case."""
    photos = ["/p/IMG_1.CR3", "/p/img_1.jpg", "/p/img_1.x.jpg", "/p/img_10.jpg", "/q/img_1.jpg"]
    assert photos_beside(photos, ["/p/img_1.jpg"]) == ["/p/IMG_1.CR3"]


def test_undo_details_text_lists_what_happened_to_each_file() -> None:
    """After an undo, each file gets one line, with the reason when it was left alone."""
    results = [
        UndoResult(Path("/photos/a.xmp"), RESTORED),
        UndoResult(Path("/photos/b.xmp"), CHANGED, "edited on 2 May"),
    ]
    assert undo_details_text(results, dry_run=False).splitlines() == [
        "What was undone:",
        f"  {undo_action_label(RESTORED)}: a.xmp",
        f"  {undo_action_label(CHANGED)}: b.xmp (edited on 2 May)",
    ]


def test_undo_details_text_preview_leaves_out_the_reasons() -> None:
    """A preview says what would happen; the reasons only matter once something was refused."""
    results = [UndoResult(Path("/photos/b.xmp"), CHANGED, "edited on 2 May")]
    assert undo_details_text(results, dry_run=True).splitlines() == [
        "What undoing would do:",
        f"  {undo_action_label(CHANGED)}: b.xmp",
    ]
