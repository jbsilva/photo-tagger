"""Tests for the state of one photo in the window, and the proposal a generation hands it."""

from pathlib import Path
from typing import Any

import pytest
from gui_state_helpers import _EMBEDDED, _SIDECAR, _filed

from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
    EditableMetadata,
    MetadataSnapshot,
    PhotoItem,
    Proposal,
    ProposalSnapshot,
    apply_harmonized,
    apply_proposal,
    commit_edits,
    hold_edits_after_undo,
    mark_for_reread,
    mark_working,
    normalized_text,
    note_edits_against_file,
    recheck_foreign_terms,
    release_working,
    unsaved_count,
)
from photo_tagger.gui_state.keyword_view import keyword_lines
from photo_tagger.gui_state.saving import (
    SaveOptions,
    apply_write_result,
    build_save_job,
    photo_item_to_report_row,
    photos_to_save,
    save_options_for,
    with_targets_written,
)
from photo_tagger.metadata import FIELD_KEYWORDS, FIELD_TITLE
from photo_tagger.models import KeywordSet


def test_apply_proposal_seeds_the_editable_copy() -> None:
    """A proposal fills existing metadata and seeds the editable title/desc/keywords."""
    item = PhotoItem(path=Path("/a.jpg"))
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title="Old",
        existing_description="Old caption.",
        existing_keywords=KeywordSet(subject=["Beach"]),
        title="Golden Eagle",
        description="An eagle soars.",
        keywords=["Eagle", "Sky"],
        camera_info={"EXIF:Model": "Canon EOS R5"},
        gps_position="53 N, 9 E",
        input_tokens=10,
        total_tokens=15,
        seconds=0.4,
    )
    apply_proposal(item, proposal)
    assert item.status == READY
    assert item.has_proposal is True
    assert item.loaded is True
    assert item.disk.title == "Old"
    assert item.disk.keywords.subject == ["Beach"]
    assert item.title == "Golden Eagle"
    assert item.keywords == ["Eagle", "Sky"]
    # The read context and usage carried by the proposal land on the item for the CSV export.
    assert item.camera_info == {"EXIF:Model": "Canon EOS R5"}
    assert item.gps_position == "53 N, 9 E"
    assert item.total_tokens == 15  # noqa: PLR2004 - fixture value
    # The editable copy is independent of the proposal's list.
    item.keywords.append("Extra")
    assert proposal.keywords == ["Eagle", "Sky"]


def test_apply_proposal_normalizes_the_keywords_it_seeds() -> None:
    """What the editable field shows after a generation is the set a save would write."""
    item = PhotoItem(path=Path("/photos/a.jpg"))
    proposal = Proposal(
        path=item.path,
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="T",
        description="D",
        keywords=["Duck", "Bird", "Duck<Bird<Animal"],
    )
    apply_proposal(item, proposal)
    assert item.keywords == ["Duck<Bird<Animal"]


def test_apply_proposal_carries_the_cache_flag() -> None:
    """A cached proposal marks the item so the tree can label it 'ready (cached)'."""
    item = PhotoItem(path=Path("/a.jpg"))
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="T",
        description="D",
        keywords=[],
        from_cache=True,
    )
    apply_proposal(item, proposal)
    assert item.from_cache is True


def test_apply_proposal_carries_the_existing_copyright() -> None:
    """A generated photo is never read again, so its notice must come in with the proposal."""
    item = PhotoItem(path=Path("/a.jpg"))
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="T",
        description="D",
        keywords=[],
        existing_copyright="© 2019 Ada",
    )
    apply_proposal(item, proposal)
    assert item.disk.copyright == "© 2019 Ada"


def test_apply_proposal_keeps_fields_edited_during_the_run() -> None:
    """Text typed while the run went on was replaced when the photo's proposal came in."""
    item = PhotoItem(path=Path("/a.jpg"), title="Mine", edited_fields={FIELD_TITLE})
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="Theirs",
        description="D",
        keywords=["Bird"],
    )

    apply_proposal(item, proposal, keep_edits=True)
    assert (item.title, item.description, item.edited_fields) == ("Mine", "D", {FIELD_TITLE})

    apply_proposal(item, proposal)  # an edit made before the click is the one it replaces
    assert (item.title, item.edited_fields) == ("Theirs", set())


def test_a_hierarchy_typed_during_the_run_is_not_taken_for_the_model_s() -> None:
    """The field keeps the typed lines; the proposal still says what the model answered."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        keywords=["Paris<France<Europe"],
        edited_fields={FIELD_KEYWORDS},
    )
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title=None,
        existing_description=None,
        existing_keywords=_filed("Paris<Texas<USA"),
        title="T",
        description="D",
        keywords=["Tower"],
    )

    apply_proposal(item, proposal, keep_edits=True)

    assert item.proposed_keywords == ("Tower",)
    written = build_save_job(item, SaveOptions()).keywords
    assert keyword_lines(written) == ["Paris<France<Europe", "Paris<Texas<USA"]


def test_recheck_foreign_terms_clears_a_flag_the_edit_fixed() -> None:
    """A hand fix of the flagged words takes the photo out of the filter and the re-run pass."""
    item = PhotoItem(path=Path("/a.jpg"), title="Decorated陶笛", foreign_terms=["陶笛"])

    assert recheck_foreign_terms(item) is False  # nothing changed yet
    item.title = "Decorated Ocarina"

    assert recheck_foreign_terms(item) is True
    assert item.foreign_terms == []


def test_recheck_foreign_terms_names_what_is_still_mixed() -> None:
    """A partial fix keeps the flag, naming only the words still left."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        title="Decorated Ocarina",
        keywords=["居酒屋<Restaurant", "Ocarina"],
        foreign_terms=["陶笛", "居酒屋"],
    )

    assert recheck_foreign_terms(item) is True
    assert item.foreign_terms == ["居酒屋"]


def test_recheck_foreign_terms_never_flags_what_a_person_typed() -> None:
    """Only a flag the model's answer raised is checked again: typed text is the person's own."""
    item = PhotoItem(path=Path("/a.jpg"), title="Decorated陶笛 Ocarina in a Garden")

    assert recheck_foreign_terms(item) is False
    assert item.foreign_terms == []


def test_apply_proposal_carries_the_review_flag() -> None:
    """A proposal that mixes writing systems arrives at the detail pane already marked."""
    item = PhotoItem(path=Path("/a.jpg"))
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="Decorated陶笛",
        description="A陶笛 on a table.",
        keywords=[],
        foreign_terms=["陶笛"],
    )
    apply_proposal(item, proposal)
    assert item.foreign_terms == ["陶笛"]
    assert photo_item_to_report_row(item, SaveOptions()).as_dict()["foreign_terms"] == "陶笛"


def test_apply_proposal_records_the_proposal_it_showed(tmp_path: Path) -> None:
    """The first-shown proposal, its time, and its hint are kept to count later edits against."""
    item = PhotoItem(path=tmp_path / "a.jpg")
    proposal = Proposal(
        path=item.path,
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="Heron",
        description="A heron.",
        keywords=["heron"],
        hinted=True,
    )
    apply_proposal(item, proposal, now=12.5)
    assert item.proposal is not None
    assert (item.proposal.title, item.proposal.description) == ("Heron", "A heron.")
    assert list(item.proposal.keywords) == item.keywords
    assert (item.proposal.at, item.hinted) == (12.5, True)
    item.title = "Grey Heron"
    assert item.proposal.title == "Heron", "editing the field leaves the baseline alone"


def test_a_proposal_clears_an_earlier_unreadable_mark() -> None:
    """The strict read behind a proposal proves the photo readable, so Save comes back on."""
    item = PhotoItem(path=Path("/a.jpg"), metadata_unreadable=True, error="NAS dropped")
    proposal = Proposal(
        path=Path("/a.jpg"),
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="T",
        description="D",
        keywords=[],
    )
    apply_proposal(item, proposal)
    assert item.metadata_unreadable is False
    assert item.error == ""


@pytest.mark.parametrize(
    ("before", "has_proposal", "after"),
    [
        (SAVED, True, SAVED),
        (FAILED, False, FAILED),
        (READY, True, READY),
        (PENDING, False, PENDING),
    ],
)
def test_a_cancelled_run_puts_each_photo_back_where_it_was(
    before: str,
    after: str,
    *,
    has_proposal: bool,
) -> None:
    """A saved photo in a cancelled run came back READY and read as unsaved."""
    proposal = ProposalSnapshot() if has_proposal else None
    item = PhotoItem(path=Path("/a.jpg"), status=before, proposal=proposal)
    mark_working(item)
    assert release_working(item) is True
    assert item.status == after
    assert release_working(item) is False  # only WORKING photos are released


def test_a_photo_an_undo_changed_under_a_hand_edit_counts_as_unsaved() -> None:
    """Until it is read again, the window holds the only copy of that edit; close must ask."""
    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand", compare_on_load=True)
    assert unsaved_count([item]) == 1
    note_edits_against_file(item, title="Typed by hand", description="", keywords=[])
    assert unsaved_count([item]) == 0  # read again: the file holds it after all


def test_a_hand_edit_marks_the_photo_and_a_save_clears_it() -> None:
    """Close asked only about proposals; edits on a photo never generated were lost silently."""
    item = PhotoItem(path=Path("/a.jpg"), title="Old")
    assert not commit_edits(item, title="Old", description="", keywords=[], hint="a note")
    assert unsaved_count([item]) == 0
    assert commit_edits(item, title="New", description="", keywords=[], hint="")
    assert unsaved_count([item]) == 1  # the edit alone counts

    job = build_save_job(item, SaveOptions())
    apply_write_result(item, job, ok=True)
    assert not item.edited
    assert unsaved_count([item]) == 0


def test_harmonization_leaves_hand_edits_and_reopens_a_changed_saved_photo() -> None:
    """Harmonized keywords replaced typing, and a SAVED photo kept saying so though it changed."""
    edited = PhotoItem(path=Path("/a.jpg"), keywords=["Mine"], edited_fields={FIELD_KEYWORDS})
    assert not apply_harmonized(edited, ["Shoot"])
    assert edited.keywords == ["Mine"]

    saved = PhotoItem(path=Path("/b.jpg"), status=SAVED, keywords=["Old"])
    assert apply_harmonized(saved, ["Shoot"])
    assert saved.status == READY
    assert saved.keywords == ["Shoot"]

    same = PhotoItem(path=Path("/c.jpg"), status=SAVED, keywords=["Shoot"])
    assert apply_harmonized(same, ["Shoot"])
    assert same.status == SAVED


def test_a_save_without_the_title_leaves_a_title_edit_unsaved() -> None:
    """With Write Title off, the save cleared the flag of a title it never wrote."""
    item = PhotoItem(path=Path("/a.jpg"), keywords=["Bird"])
    commit_edits(item, title="New", description="", keywords=["Bird"], hint="")
    job = build_save_job(item, SaveOptions(write_title=False))

    apply_write_result(item, job, ok=True)

    assert unsaved_count([item]) == 1


def test_a_windows_line_break_is_no_edit_and_an_undo_marks_only_what_differs() -> None:
    """A CRLF caption read as edited once viewed; an undo marked all three fields edited."""
    item = PhotoItem(path=Path("/a.jpg"), description=normalized_text("a\r\nb"))
    assert not commit_edits(item, title="", description="a\nb", keywords=[], hint="")

    item = PhotoItem(path=Path("/a.jpg"), title="Mine", keywords=["Bird"], compare_on_load=True)
    note_edits_against_file(item, title="Theirs", description="", keywords=["Bird"])
    assert item.edited_fields == {FIELD_TITLE}
    assert not item.compare_on_load


def test_a_unicode_line_separator_is_one_more_kind_of_line_break() -> None:
    """The detail pane shows U+2028 as a line break, so a caption is held with a plain one."""
    assert normalized_text("a\u2028b\u2029c\r\nd") == "a\nb\nc\nd"
    assert normalized_text("Paris\u00a0: la tour") == "Paris\u00a0: la tour"


def test_an_undone_hand_edit_counts_as_an_edit_before_the_photo_is_opened() -> None:
    """
    Save Selected, the copyright save, and harmonization all honor it straight away.

    Only flagged for a comparison on the next read, the photo had no edited fields: Save Selected
    passed it over and harmonization rewrote its keywords, while closing warned about it.
    """
    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand", keywords=["Heron"])
    item.working_seeded = True

    hold_edits_after_undo(item)

    assert item.edited
    assert item.edited_fields == {FIELD_TITLE, FIELD_KEYWORDS}
    assert photos_to_save([item], SaveOptions()) == [item]
    assert not apply_harmonized(item, ["Egret"])


def test_the_read_after_an_undo_keeps_only_the_edits_the_file_lacks() -> None:
    """A field the file already holds is no edit to save, held or not."""
    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand", keywords=["Heron"])
    hold_edits_after_undo(item)

    note_edits_against_file(item, title="Typed by hand", description="", keywords=["Old"])

    assert item.edited_fields == {FIELD_KEYWORDS}
    assert not item.compare_on_load


def test_a_proposal_ends_the_comparison_an_undo_asked_for() -> None:
    """The flag outlived the proposal, and the next read marked fields the proposal had filled."""
    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand")
    hold_edits_after_undo(item)

    apply_proposal(
        item,
        Proposal(
            path=Path("/a.jpg"),
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Golden Eagle",
            description="An eagle soars.",
            keywords=["Eagle"],
        ),
    )

    assert not item.compare_on_load


def test_a_photo_answers_its_questions_from_its_parts() -> None:
    """Disk, proposal, draft, and hand edits decide every question; no flag is kept beside them."""
    fresh = PhotoItem(path=Path("/a.jpg"))
    assert not fresh.has_proposal
    assert not fresh.needs_close_prompt
    assert not fresh.is_dirty_vs_disk

    proposed = PhotoItem(path=Path("/a.jpg"), status=READY, proposal=ProposalSnapshot(title="T"))
    assert proposed.has_unapplied_proposal
    assert proposed.needs_close_prompt
    saved = PhotoItem(path=Path("/a.jpg"), status=SAVED, proposal=ProposalSnapshot(title="T"))
    assert not saved.needs_close_prompt

    edited = PhotoItem(path=Path("/a.jpg"), status=SAVED, edited_fields={FIELD_TITLE})
    assert edited.is_dirty_vs_disk
    assert edited.needs_close_prompt

    edited.title, edited.keywords = "Heron", ["Bird"]
    assert edited.draft == EditableMetadata("Heron", "", ("Bird",))


def test_an_undo_under_a_hand_edit_is_dirty_until_the_photo_is_read() -> None:
    """The undo changed the file, so the window cannot know yet which fields differ from it."""
    item = PhotoItem(path=Path("/a.jpg"), compare_on_load=True)
    assert item.is_dirty_vs_disk
    assert unsaved_count([item]) == 1


def _generated(**edits: Any) -> PhotoItem:  # noqa: ANN401 - the fields of commit_edits.
    """Return a photo whose proposal is on the file, then changed by hand with *edits*."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        title="Heron",
        description="A bird.",
        keywords=["Bird", "Heron"],
        proposal=ProposalSnapshot("Heron", "A bird.", ("Bird", "Heron")),
    )
    commit_edits(
        item,
        title=edits.get("title", item.title),
        description=edits.get("description", item.description),
        keywords=edits.get("keywords", item.keywords),
        hint="",
    )
    return item


def test_harmonization_leaves_keywords_picked_by_hand_after_their_save() -> None:
    """A save ends the edit, and Harmonize Shoots Now then put the deleted keyword back."""
    item = _generated(keywords=["Heron"])
    apply_write_result(item, build_save_job(item, SaveOptions()), ok=True)
    assert not item.edited

    assert not apply_harmonized(item, ["Bird", "Heron"])
    assert item.keywords == ["Heron"]


@pytest.mark.parametrize("generated", [True, False])
def test_a_caption_cleared_by_hand_is_cleared_again_after_an_undo(*, generated: bool) -> None:
    """The undo put the title back, and the next save left it there and said Saved."""
    item = _generated(title="")
    if not generated:
        item.proposal = None
    item.disk = MetadataSnapshot(title="IMG_1")
    job = build_save_job(item, SaveOptions())
    apply_write_result(item, with_targets_written(job, [_EMBEDDED, _SIDECAR]), ok=True)
    assert (item.edited, item.disk.title) == (False, "")

    hold_edits_after_undo(item)
    mark_for_reread(item)

    assert build_save_job(item, save_options_for(item, SaveOptions())).title == ""
    # Overwrite Title off keeps what the file has, and the file was not read yet.
    assert build_save_job(item, SaveOptions(overwrite_title=False)).title is None

    apply_write_result(item, build_save_job(item, SaveOptions()), ok=True)
    assert not item.is_dirty_vs_disk


def test_an_undo_makes_no_edit_of_the_model_s_own_text() -> None:
    """Only the typed title is an edit, before the photo is read again and after."""
    item = _generated(title="Typed")
    hold_edits_after_undo(item)
    assert item.edited_fields == {FIELD_TITLE}

    note_edits_against_file(item, title="", description="", keywords=[])
    assert item.edited_fields == {FIELD_TITLE}
