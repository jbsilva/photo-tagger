"""Tests for the generate runs and the watch: the photos they take, and the status-bar lines."""

from dataclasses import replace
from pathlib import Path

import pytest

from photo_tagger.gui_state.items import FAILED, READY, SAVED, PhotoItem, ProposalSnapshot
from photo_tagger.gui_state.runs import (
    GUI_GENERATE_RETRIES,
    RERUN_FAILED,
    RERUN_MIXED_SCRIPT,
    GenerateOptions,
    WatchMemory,
    WatchSettings,
    cache_namespace,
    estimate_remaining,
    extra_pass_status,
    failed_generations,
    failure_summary,
    gui_retries,
    photos_for_pass,
    photos_to_write,
    progress_timing_text,
    review_summary,
    save_tally,
    search_summary,
    status_summary,
    watch_kept_text,
    watch_status_text,
)
from photo_tagger.gui_state.saving import SaveOptions, apply_write_result, build_save_job
from photo_tagger.pipeline.pairs import EarlierPhotos


def test_photos_for_pass_skips_permanent_failures() -> None:
    """Automatic retry pass skips photos marked with a permanent failure."""
    transient = PhotoItem(path=Path("/a.jpg"), status=FAILED, permanent_failure=False)
    permanent = PhotoItem(path=Path("/b.jpg"), status=FAILED, permanent_failure=True)
    assert photos_for_pass(RERUN_FAILED, [transient, permanent]) == [transient]


def test_search_summary_counts_what_is_hidden() -> None:
    """A filtered list says so, since the counts beside it are of the whole list."""
    assert search_summary(2, 4) == "Showing 2 of 4 photos"
    assert search_summary(0, 1) == "Showing 0 of 1 photo"


def test_status_summary_counts_states() -> None:
    """The summary reports total, selected, generated, saved, and failed counts."""
    items = [
        PhotoItem(path=Path("/a.jpg"), status=SAVED, proposal=ProposalSnapshot()),
        PhotoItem(path=Path("/b.jpg"), status=READY, proposal=ProposalSnapshot()),
        PhotoItem(path=Path("/c.jpg"), selected=False, status="failed"),
    ]
    summary = status_summary(items)
    assert "3 files" in summary
    assert "2 selected" in summary
    assert "2 generated" in summary
    assert "1 saved" in summary
    assert "1 failed" in summary


def test_status_summary_uses_singular_for_one_file() -> None:
    """A single photo reads '1 file', not '1 files'."""
    assert "1 file ·" in status_summary([PhotoItem(path=Path("/a.jpg"))])


def test_estimate_remaining_extrapolates_from_finished_items() -> None:
    """Three photos in 30s means 10s each, so the seven left are 70s away."""
    assert estimate_remaining(3, 10, 30.0) == pytest.approx(70.0)


def test_estimate_remaining_is_unknown_before_the_first_and_after_the_last() -> None:
    """With nothing finished there is no rate, and a finished batch has nothing left."""
    assert estimate_remaining(0, 10, 5.0) is None
    assert estimate_remaining(10, 10, 100.0) is None


def test_progress_timing_text_omits_the_estimate_until_something_finishes() -> None:
    """The readout starts as bare elapsed time, then gains the remaining estimate."""
    assert progress_timing_text(0, 7, 4.0) == "0:04 elapsed"
    assert progress_timing_text(1, 7, 10.0) == "0:10 elapsed · 1:00 left"


def test_review_summary_is_silent_when_no_photo_is_flagged() -> None:
    """A run where every answer stayed in one script has nothing to say about it."""
    assert review_summary(0) == ""


def test_review_summary_counts_the_photos_to_go_back_to() -> None:
    """With thousands of rows in the list, the count is what says to go click something."""
    assert "1 photo mixes writing systems" in review_summary(1)
    assert "4 photos mix writing systems" in review_summary(4)


def test_review_summary_says_how_to_reach_those_photos() -> None:
    """A count with no route left people scrolling a long list for a row they could not spot."""
    assert "Select > Check Only > Status" in review_summary(3)


def test_watch_kept_text_names_the_photos_and_the_way_out() -> None:
    """The new photo is not tagged until the user clears the old text out of its way."""
    one = watch_kept_text([Path("/in/IMG_1.jpg")])
    two = watch_kept_text([Path("/in/IMG_1.jpg"), Path("/in/IMG_2.jpg")])

    assert one.startswith("IMG_1.jpg is now another photo")
    assert "Remove it from the list, then add it again." in one
    assert two.startswith("IMG_1.jpg, IMG_2.jpg are now other photos")


def test_watch_status_text_names_the_folders(tmp_path: Path) -> None:
    """The status bar says where the watch is looking, then what it has picked up."""
    settings = WatchSettings(folders=(tmp_path / "Inbox",))
    assert watch_status_text(settings, added=0) == "Watching Inbox for new photos..."
    assert watch_status_text(settings, added=3) == "Watching Inbox: 3 photos added so far."


def test_watch_settings_default_to_reviewing_before_writing() -> None:
    """Generating is the point of watching; saving unattended has to be asked for."""
    settings = WatchSettings()
    assert settings.generate is True
    assert settings.save is False


def test_photos_to_write_takes_only_the_unsaved_proposals() -> None:
    """A save nobody reviews writes what was generated, and nothing else on the list."""
    ready = PhotoItem(path=Path("/a.jpg"), status=READY, proposal=ProposalSnapshot())
    saved = PhotoItem(path=Path("/b.jpg"), status=SAVED, proposal=ProposalSnapshot())
    failed = PhotoItem(path=Path("/c.jpg"), status=FAILED, proposal=ProposalSnapshot())
    pending = PhotoItem(path=Path("/d.jpg"))

    assert photos_to_write([ready, saved, failed, pending]) == [ready]


def test_photos_for_pass_picks_what_each_extra_pass_re_runs() -> None:
    """One pass takes the photos with no answer, the other the answers in two scripts."""
    failed = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    mixed = PhotoItem(
        path=Path("/b.jpg"),
        status=READY,
        foreign_terms=["陶笛"],
        proposal=ProposalSnapshot(),
    )
    clean = PhotoItem(path=Path("/c.jpg"), status=READY, proposal=ProposalSnapshot())
    edited = replace(mixed, path=Path("/d.jpg"), edited_fields={"title"})
    batch = [failed, mixed, clean, edited]

    assert photos_for_pass(RERUN_FAILED, batch) == [failed]
    assert photos_for_pass(RERUN_MIXED_SCRIPT, batch) == [mixed]


def test_extra_pass_status_says_which_photos_it_is_asking_about() -> None:
    """The status bar has to explain a run that started itself, plural included."""
    assert extra_pass_status(RERUN_FAILED, 1) == "Retrying 1 photo that failed..."
    assert extra_pass_status(RERUN_FAILED, 4) == "Retrying 4 photos that failed..."
    mixed = extra_pass_status(RERUN_MIXED_SCRIPT, 2)
    assert mixed == "Retrying 2 photos that mixed writing systems..."


def test_failure_summary_names_the_button_that_tries_again() -> None:
    """A batch left alone ends on its save's tally, so the photos it never got have to show."""
    assert failure_summary(0) == ""
    assert failure_summary(1) == "1 photo failed (Retry Failed to try again)."
    assert failure_summary(3) == "3 photos failed (Retry Failed to try again)."


def test_save_tally_counts_what_a_save_wrote_out_of_what_it_set_out_to() -> None:
    """A finished save names the checked photos it was given; the plural follows that total."""
    assert save_tally(1, 1, cancelled=False) == "Saved 1 of 1 checked photo."
    assert save_tally(2, 3, cancelled=False) == "Saved 2 of 3 checked photos."


def test_save_tally_after_cancel_counts_only_what_was_written() -> None:
    """A cancelled save drops the total, which no longer says what it will do."""
    assert save_tally(1, 5, cancelled=True) == "Cancelled after saving 1 photo."
    assert save_tally(0, 5, cancelled=True) == "Cancelled after saving 0 photos."


def test_save_tally_keeps_the_chained_generations_note_after_it() -> None:
    """The note a generation left for its save follows the tally; an empty note adds nothing."""
    note = "1 photo failed (Retry Failed to try again)."
    assert save_tally(2, 2, cancelled=False, note=note) == f"Saved 2 of 2 checked photos. {note}"
    assert not save_tally(2, 2, cancelled=False, note="").endswith(" ")


def test_a_failed_save_is_not_a_failed_generation() -> None:
    """
    A failed save turned the photo FAILED with no reason, like a failed generation.

    Retry Failed then generated it again and replaced the user's edits with a new proposal.
    """
    item = PhotoItem(path=Path("/a.jpg"), status=READY, title="Edited", proposal=ProposalSnapshot())
    job = build_save_job(item, SaveOptions())
    apply_write_result(item, job, ok=False)
    assert item.status == FAILED
    assert item.save_failed is True
    assert item.error
    assert failed_generations([item]) == []
    assert photos_for_pass(RERUN_FAILED, [item]) == []
    apply_write_result(item, job, ok=True)
    assert item.save_failed is False


def test_a_generation_plan_gives_each_pass_its_own_hints_and_cache_rule() -> None:
    """A pass changes only what is its own; the rest is what the batch began with."""
    from photo_tagger.gui_state.connection import Connection  # noqa: PLC0415
    from photo_tagger.gui_state.runs import GenerateOptions, GenerationPlan  # noqa: PLC0415
    from photo_tagger.vocabulary import Vocabulary  # noqa: PLC0415
    from photo_tagger.vocabulary.keyword_file import parse_keyword_lines  # noqa: PLC0415

    vocabulary = Vocabulary.from_entries(parse_keyword_lines("gegenlicht\n"))
    plan = GenerationPlan(
        connection=Connection(provider="openai", model="m"),
        options=GenerateOptions(output_language="German", vocabulary=vocabulary),
    )

    options = plan.options_for({"/a.jpg": "a note"}, refresh=True)

    assert options.output_language == "German"
    assert options.hints == {"/a.jpg": "a note"}
    assert options.refresh is True
    assert options.vocabulary is vocabulary


def test_watch_memory_shares_earlier_photos_and_one_cache() -> None:
    """A watch batch adds to what the ones before it knew, and shares a cache with them."""
    memory = WatchMemory()

    earlier, cache = memory.lend(namespace="m1", in_memory=True)
    assert memory.lend(namespace="m1", in_memory=True) == (earlier, cache)
    assert cache is not None
    memory.close()
    memory.close()
    assert memory.lend(namespace="m1", in_memory=True)[0] is not earlier  # its answers are gone
    memory.close()


@pytest.mark.parametrize("in_memory", [True, False])
@pytest.mark.parametrize(("namespace", "switch"), [("m2", False), ("m1", True)])
def test_watch_memory_starts_over_when_no_answer_can_be_replayed(
    namespace: str,
    *,
    switch: bool,
    in_memory: bool,
) -> None:
    """After a new model, or a cache file turned on or off, a late JPEG is not read from its RAW."""
    memory = WatchMemory()
    earlier, cache = memory.lend(namespace="m1", in_memory=in_memory)

    later, renewed = memory.lend(namespace=namespace, in_memory=in_memory != switch)

    assert later is not earlier
    assert renewed is None or renewed is not cache
    assert (renewed is None) == (in_memory == switch)
    memory.close()


def test_cache_namespace_follows_only_the_settings_that_shape_an_answer() -> None:
    """A refresh or a watch's photos keep the key; a new prompt or model starts another."""
    base = GenerateOptions()
    key = cache_namespace("m", base)

    assert cache_namespace("m", replace(base, refresh=True, earlier=EarlierPhotos())) == key
    assert cache_namespace("m", replace(base, user_prompt="Another prompt.")) != key
    assert cache_namespace("n", base) != key


@pytest.mark.parametrize(
    ("raw_config", "expected"),
    [
        ({}, GUI_GENERATE_RETRIES),
        ({"provider": {"model": "x"}}, GUI_GENERATE_RETRIES),
        ({"provider": "not a table"}, GUI_GENERATE_RETRIES),
        ({"provider": {"retries": 5}}, 5),
    ],
)
def test_gui_retries_follow_the_config_only_when_it_names_them(
    raw_config: dict[str, object],
    expected: int,
) -> None:
    """Unset, [provider] retries loads the CLI's default, which the window must not take over."""
    assert gui_retries(raw_config, 5) == expected
