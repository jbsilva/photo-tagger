"""Tests for what a save writes for each photo, and how its result folds back into the list."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from gui_state_helpers import _EMBEDDED, _SIDECAR, _copyright_options, _filed, _taken

from photo_tagger.config import SidecarMode
from photo_tagger.fields import TAG_XMP_RIGHTS, ExtraFields
from photo_tagger.gui_state.files import file_type_label
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
    MetadataSnapshot,
    PhotoItem,
    Proposal,
    ProposalSnapshot,
    apply_proposal,
    commit_edits,
    mark_for_reread,
    mark_working,
)
from photo_tagger.gui_state.keyword_view import keyword_lines
from photo_tagger.gui_state.runs import failed_saves, photos_to_write
from photo_tagger.gui_state.saving import (
    SaveJob,
    SaveOptions,
    apply_write_result,
    build_save_job,
    carry_edits_to_pairs,
    clear_left_in_photo,
    fields_written,
    load_sidecar_overrides,
    note_shared_sidecar,
    photo_item_to_report_row,
    photos_to_save,
    reports_status,
    save_changes,
    save_options_for,
    sidecar_overrides_summary,
    with_changes_landed,
    with_targets_written,
    write_save_job,
)
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    FieldSources,
    PhotoChanges,
)
from photo_tagger.metadata.write_plan import WriteTarget, plan_writes
from photo_tagger.models import KeywordSet
from photo_tagger.vocabulary import Vocabulary


def test_a_hierarchy_of_the_model_adds_no_second_path_to_a_keyword() -> None:
    """The model's parents shift from run to run: the photo keeps its longer chain, as in a run."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        disk=MetadataSnapshot(keywords=_filed("Duck<Bird<Animal")),
        keywords=["Duck<Bird", "Duck<Toy<Bath"],
        proposal=ProposalSnapshot(keywords=("Duck<Bird",)),
    )

    for written in (
        build_save_job(item, SaveOptions()).keywords.hierarchical,
        photo_item_to_report_row(item, SaveOptions()).hierarchical_keywords,
    ):
        assert written == ["Animal|Bird", "Animal|Bird|Duck", "Bath|Toy", "Bath|Toy|Duck"]


def test_the_vocabulary_s_hierarchy_is_written_beside_the_one_on_the_photo() -> None:
    """A photo tagged before the vocabulary gets the catalog's path, as it does from the CLI."""
    vocabulary = Vocabulary.from_entries(["Animal|Bird|Osprey"])
    item = PhotoItem(
        path=Path("/a.jpg"),
        disk=MetadataSnapshot(keywords=_filed("Osprey<Raptor<Wildlife")),
        keywords=["Osprey<Bird<Animal"],
        proposal=ProposalSnapshot(keywords=("Osprey<Bird<Animal",)),
    )

    job = build_save_job(item, SaveOptions(vocabulary=vocabulary))

    assert keyword_lines(job.keywords) == ["Osprey<Bird<Animal", "Osprey<Raptor<Wildlife"]


def test_photo_item_to_report_row_merges_keywords_and_reads_context() -> None:
    """The GUI row reflects a Save (merged keywords) plus existing metadata and EXIF."""
    item = PhotoItem(
        path=Path("/photos/a.jpg"),
        status=READY,
        title="Golden Eagle",
        description="An eagle soars.",
        keywords=["Eagle", "Bird<Animal"],
        camera_info={"EXIF:Model": "Canon EOS R5", "EXIF:LensModel": "RF 100mm"},
        location_tags={"IPTC:City": "Berlin", "IPTC:Country-PrimaryLocationName": "Germany"},
        gps_position="53 N, 9 E",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        seconds=0.4,
        disk=MetadataSnapshot(
            title="Old",
            description="Old caption.",
            keywords=KeywordSet(subject=["Beach"]),
        ),
    )

    row = photo_item_to_report_row(item, SaveOptions()).as_dict()

    assert row["filename"] == "a.jpg"
    assert row["status"] == READY
    assert row["title"] == "Golden Eagle"
    # Merge (not overwrite): the existing "Beach" survives alongside the new flat keyword.
    assert "Beach" in row["keywords"]
    assert "Eagle" in row["keywords"]
    # The "Bird<Animal" entry becomes a Lightroom hierarchy path, not a flat keyword.
    assert "Animal|Bird" in row["hierarchical_keywords"]
    assert row["existing_keywords"] == "Beach"
    assert row["existing_title"] == "Old"
    assert row["camera_model"] == "Canon EOS R5"
    assert row["lens_model"] == "RF 100mm"
    assert row["city"] == "Berlin"
    assert row["country"] == "Germany"
    assert row["total_tokens"] == "15"
    # The GUI has no cache or retry pass, so those columns stay blank.
    assert row["from_cache"] == ""
    assert row["retry"] == ""


def test_photo_item_to_report_row_overwrite_drops_existing_keywords() -> None:
    """With overwrite, the existing keywords are replaced rather than merged in."""
    item = PhotoItem(
        path=Path("/photos/a.jpg"),
        keywords=["Eagle"],
        disk=MetadataSnapshot(keywords=KeywordSet(subject=["Beach"])),
    )
    row = photo_item_to_report_row(item, SaveOptions(overwrite_keywords=True)).as_dict()
    assert row["keywords"] == "Eagle"
    # existing_keywords column still reports what was on the file before the (hypothetical) save.
    assert row["existing_keywords"] == "Beach"


def test_a_save_notes_the_sidecar_it_made(tmp_path: Path) -> None:
    """No scan reads a saved photo again, so the save looks, off the window's thread."""
    photo = tmp_path / "IMG_0001.CR3"
    photo.write_text("x", encoding="utf-8")
    item = PhotoItem(path=photo)
    job = build_save_job(item, SaveOptions())
    sidecar = tmp_path / "IMG_0001.xmp"
    sidecar.write_text("<x/>", encoding="utf-8")

    # No file written: the JPEG of the pair had put the same values in the sidecar they share.
    written = with_targets_written(job, [])
    sidecar.unlink()  # the result is folded in on the UI thread, with no look at the disk
    apply_write_result(item, written, ok=True)

    assert file_type_label(item) == "cr3+xmp"


def test_fields_written_reports_only_nonempty_values() -> None:
    """Empty values write nothing, so only the populated fields count as newly present."""
    written = fields_written("Duck", "", KeywordSet(subject=["Bird"]))
    assert written == {FIELD_TITLE, FIELD_KEYWORDS}
    assert fields_written(None, None, KeywordSet()) == set()


def _proposed_item() -> PhotoItem:
    """Build a photo with existing metadata and an edited proposal, ready to save."""
    return PhotoItem(
        path=Path("/photos/a.jpg"),
        title="New Title",
        description="New caption.",
        keywords=["Duck"],
        disk=MetadataSnapshot(keywords=KeywordSet(subject=["Old"])),
        proposal=ProposalSnapshot(),
    )


def test_build_save_job_writes_every_checked_field() -> None:
    """With all three toggles on, the job carries the title, description, and merged keywords."""
    job = build_save_job(_proposed_item(), SaveOptions())
    assert job.title == "New Title"
    assert job.description == "New caption."
    assert sorted(job.keywords.subject) == ["Duck", "Old"]
    assert job.fields == {FIELD_TITLE, FIELD_DESCRIPTION, FIELD_KEYWORDS}


def test_build_save_job_leaves_unchecked_fields_out() -> None:
    """Switched-off fields become empty, which write_metadata leaves off the file."""
    options = SaveOptions(write_title=False, write_description=False)
    job = build_save_job(_proposed_item(), options)
    assert job.title is None
    assert job.description is None
    assert job.fields == {FIELD_KEYWORDS}


def test_build_save_job_overwrite_drops_the_existing_keywords() -> None:
    """Overwrite replaces the keywords on the file instead of merging with them."""
    job = build_save_job(_proposed_item(), SaveOptions(overwrite_keywords=True))
    assert job.keywords.subject == ["Duck"]


def test_build_save_job_keeps_a_caption_the_photo_already_has() -> None:
    """With its Overwrite entry off, a field the photo already fills is left alone."""
    item = _proposed_item()
    item.disk = replace(item.disk, title="Camera Title")
    item.disk = replace(item.disk, description="default")
    options = SaveOptions(overwrite_title=False, overwrite_description=False)
    job = build_save_job(item, options)
    assert job.title is None
    assert job.description is None
    # The keywords still merge: each field answers for itself.
    assert sorted(job.keywords.subject) == ["Duck", "Old"]


def test_build_save_job_ignores_a_caption_only_in_a_sidecar_it_does_not_write() -> None:
    """A JPEG saved into itself fills its title even when the IMG.xmp of its RAW has one."""
    item = _proposed_item()
    item.disk = replace(item.disk, title="RAW Title")
    item.existing_caption_sources = {
        FIELD_TITLE: [CaptionValue(value="RAW Title", source=SOURCE_SIDECAR)],
    }
    item.caption_sources_read = True
    options = SaveOptions(overwrite_title=False, sidecar_mode="raw")

    assert build_save_job(item, options).title == "New Title"
    # A save into the sidecar finds the title there and keeps it.
    assert build_save_job(item, replace(options, sidecar_mode="all")).title is None


@pytest.mark.parametrize(
    ("captions", "saved"),
    [
        ({FIELD_TITLE: [CaptionValue(value="RAW Title", source=SOURCE_SIDECAR)]}, "New Title"),
        (None, None),  # which file holds the title is not known, so it is kept
    ],
)
def test_a_proposal_says_which_file_holds_the_caption_of_a_photo_never_opened(
    captions: dict[str, list[CaptionValue]] | None,
    saved: str | None,
) -> None:
    """The JPEG of a pair got no title unless the photo had been opened before the save."""
    item = PhotoItem(path=Path("/photos/a.jpg"))
    proposal = Proposal(
        path=item.path,
        existing_title="RAW Title",
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="New Title",
        description="New caption.",
        keywords=[],
        existing_captions=captions,
    )
    apply_proposal(item, proposal)

    options = SaveOptions(overwrite_title=False, sidecar_mode="raw")
    assert build_save_job(item, options).title == saved


def test_build_save_job_trusts_the_disk_value_after_a_save_changed_it() -> None:
    """The per-file read is from before the save, so the value the save left wins."""
    item = _proposed_item()
    item.disk = replace(item.disk, title="Saved Title")
    item.existing_caption_sources = {
        FIELD_TITLE: [CaptionValue(value="Older Title", source=SOURCE_SIDECAR)],
    }
    item.caption_sources_read = True
    options = SaveOptions(overwrite_title=False, sidecar_mode="raw")

    assert build_save_job(item, options).title is None


def test_build_save_job_fills_an_empty_caption_even_when_preserving() -> None:
    """Keeping what a photo has is not the same as writing nothing: an empty field is filled."""
    options = SaveOptions(overwrite_title=False, overwrite_description=False)
    job = build_save_job(_proposed_item(), options)
    assert job.title == "New Title"
    assert job.description == "New caption."


def test_build_save_job_without_keywords_writes_none() -> None:
    """Keywords off means an empty set, so the keyword field is not touched."""
    job = build_save_job(_proposed_item(), SaveOptions(write_keywords=False))
    assert job.keywords.is_empty()


def test_save_options_any_field_needs_one_toggle() -> None:
    """A save with all three fields off would write nothing at all."""
    assert SaveOptions().any_field
    assert SaveOptions(write_title=False, write_keywords=False).any_field
    assert not SaveOptions(
        write_title=False,
        write_description=False,
        write_keywords=False,
    ).any_field


def test_saves_skip_a_photo_whose_metadata_could_not_be_read() -> None:
    """A save would replace what such a file holds with only what the window knows."""
    unreadable = PhotoItem(
        path=Path("/a.jpg"),
        status=READY,
        metadata_unreadable=True,
        proposal=ProposalSnapshot(),
    )
    readable = PhotoItem(path=Path("/b.jpg"), status=READY, proposal=ProposalSnapshot())

    assert photos_to_write([unreadable, readable]) == [readable]
    assert photos_to_save([unreadable, readable], _copyright_options()) == [readable]


def test_build_save_job_writes_the_declared_spelling() -> None:
    """The save toggles carry the vocabulary through to what ExifTool is handed."""
    vocabulary = Vocabulary.from_entries(["gegenlicht"])
    item = PhotoItem(path=Path("/a.jpg"), keywords=["gegenlicht"])

    job = build_save_job(item, SaveOptions(vocabulary=vocabulary))

    assert job.keywords.subject == ["gegenlicht"]


def test_report_row_uses_the_declared_spelling(tmp_path: Path) -> None:
    """The CSV reports what a save writes, so it follows the vocabulary too."""
    vocabulary = Vocabulary.from_entries(["gegenlicht"])
    item = PhotoItem(path=tmp_path / "a.jpg", keywords=["gegenlicht"], proposal=ProposalSnapshot())

    row = photo_item_to_report_row(item, SaveOptions(vocabulary=vocabulary))

    assert row.keywords == ["gegenlicht"]


def test_save_options_writes_anything_covers_a_copyright_only_save() -> None:
    """Every generated field off still writes, when a copyright is configured."""
    bare = SaveOptions(write_title=False, write_description=False, write_keywords=False)
    assert not bare.writes_anything
    assert not bare.writes_copyright

    stamped = replace(bare, extra_fields=_copyright_options().extra_fields)
    assert stamped.writes_copyright
    assert stamped.writes_anything
    # The three field toggles are still off, which is what any_field reports.
    assert not stamped.any_field


def test_save_options_ignores_an_empty_copyright() -> None:
    """A dialog nobody filled in is not a reason to write."""
    options = SaveOptions(extra_fields=ExtraFields())
    assert not options.writes_copyright
    assert not options.writes_notice


def test_save_job_counts_the_notice_among_the_fields_it_writes() -> None:
    """After the save, No copyright lets go of the photo without a rescan."""
    job = build_save_job(_proposed_item(), _copyright_options())
    assert FIELD_COPYRIGHT in job.fields
    assert FIELD_COPYRIGHT not in build_save_job(_proposed_item(), SaveOptions()).fields


def test_save_job_does_not_count_a_name_alone_as_a_notice() -> None:
    """A credit with no notice and no rights leaves the photo without a copyright."""
    options = SaveOptions(extra_fields=ExtraFields(artist="Ada Lovelace", marked=True))
    assert options.writes_copyright
    assert not options.writes_notice
    assert FIELD_COPYRIGHT not in build_save_job(_proposed_item(), options).fields
    rights_only = SaveOptions(extra_fields=ExtraFields(rights="© {year}"))
    assert rights_only.writes_notice


def test_photos_to_save_adds_the_photos_never_generated_only_for_a_copyright() -> None:
    """Without a notice to stamp, a photo that was never generated has nothing to save."""
    generated = PhotoItem(path=Path("/a.jpg"), proposal=ProposalSnapshot())
    tagged = PhotoItem(path=Path("/b.jpg"))
    unchecked = PhotoItem(path=Path("/c.jpg"), selected=False, proposal=ProposalSnapshot())
    photos = [generated, tagged, unchecked]
    assert photos_to_save(photos, SaveOptions()) == [generated]
    assert photos_to_save(photos, _copyright_options()) == [generated, tagged]


def test_save_options_for_keeps_only_the_copyright_on_a_photo_never_generated() -> None:
    """Its text fields are the file's own values, so they are not written back."""
    options = _copyright_options()
    narrowed = save_options_for(PhotoItem(path=Path("/a.jpg")), options)
    assert not narrowed.any_field
    assert narrowed.writes_copyright
    assert (
        save_options_for(PhotoItem(path=Path("/a.jpg"), proposal=ProposalSnapshot()), options)
        is options
    )


def test_a_photo_edited_by_hand_is_saved_with_its_edits() -> None:
    """Used as a plain editor, Save Selected skipped the photo, and a stamp dropped its edits."""
    edited = PhotoItem(path=Path("/a.jpg"), title="Mine", edited_fields={FIELD_TITLE})

    assert photos_to_save([edited], SaveOptions()) == [edited]
    narrowed = save_options_for(edited, _copyright_options())
    assert narrowed.write_title
    assert not narrowed.write_description
    assert not narrowed.write_keywords
    assert build_save_job(edited, narrowed).title == "Mine"


@pytest.mark.parametrize(
    "options",
    [
        SaveOptions(),
        SaveOptions(sidecar_mode="both"),
        SaveOptions(
            write_title=False,
            overwrite_title=False,
            write_description=False,
            overwrite_description=False,
        ),
    ],
    ids=["default", "both", "no captions"],
)
def test_a_save_that_keeps_no_caption_does_not_look_for_sidecars(
    monkeypatch: pytest.MonkeyPatch,
    options: SaveOptions,
) -> None:
    """The jobs are built in the click handler: a look per photo froze it on a network share."""

    def look(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the save looked at the disk")

    monkeypatch.setattr("photo_tagger.gui_state.saving.plan_writes", look)
    item = PhotoItem(
        path=Path("/share/a.cr3"),
        title="Heron",
        description="A heron.",
        edited_fields={FIELD_TITLE},
        proposal=ProposalSnapshot(),
        disk=MetadataSnapshot(title="Old"),
        existing_caption_sources={FIELD_TITLE: [CaptionValue("Old", SOURCE_IMAGE)]},
        caption_sources_read=True,
    )

    job = build_save_job(item, options)

    assert job.title == ("Heron" if options.write_title else None)


def test_a_generated_photo_without_captions_is_not_looked_at_before_its_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With Overwrite off, every photo of a big run is asked, and most of them hold no caption."""

    def look(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the save looked at the disk")

    monkeypatch.setattr("photo_tagger.gui_state.saving.plan_writes", look)
    item = PhotoItem(path=Path("/share/a.cr3"))
    proposal = Proposal(
        path=item.path,
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="Heron",
        description="A heron.",
        keywords=[],
        existing_captions={FIELD_TITLE: [], FIELD_DESCRIPTION: []},
    )
    apply_proposal(item, proposal)

    job = build_save_job(item, SaveOptions(overwrite_title=False, overwrite_description=False))

    assert (job.title, job.description) == ("Heron", "A heron.")


def test_save_selected_finishes_a_clear_that_reached_only_the_sidecar() -> None:
    """The window advised another Write To, and Save Selected then passed the photo over."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        edited_fields={FIELD_TITLE},
        disk=MetadataSnapshot(title="Holiday"),
    )
    options = SaveOptions(sidecar_mode="all")
    job = build_save_job(item, save_options_for(item, options))
    apply_write_result(item, with_targets_written(job, [_SIDECAR]), ok=True)
    assert not item.edited

    options = SaveOptions(sidecar_mode="none")
    assert photos_to_save([item], options) == [item]
    assert build_save_job(item, save_options_for(item, options)).title == ""


@pytest.mark.parametrize("written", [[_SIDECAR], []], ids=["sidecar", "no-sidecar-yet"])
def test_the_save_that_finishes_a_clear_ends_it(written: list[WriteTarget]) -> None:
    """Every Save Selected after it wrote the photo again, and the title still showed as there."""
    item = replace(_titled_in_photo(), proposal=None)
    item.existing_sources, item.sources_read = [SOURCE_IMAGE], True
    item.disk = replace(item.disk, keywords=KeywordSet(subject=["Beach"]))
    item.known_fields = {FIELD_TITLE, FIELD_KEYWORDS}
    item.edited_fields = {FIELD_TITLE, FIELD_KEYWORDS}
    options = SaveOptions(sidecar_mode="all", overwrite_keywords=True)
    job = build_save_job(item, save_options_for(item, options))
    apply_write_result(item, with_targets_written(job, written), ok=True)
    assert item.fields_to_save == {FIELD_TITLE, FIELD_KEYWORDS}

    # Not opened in between, so nothing read the photo again.
    options = replace(options, sidecar_mode="none")
    job = build_save_job(item, save_options_for(item, options))
    job = with_targets_written(job, [_EMBEDDED])
    assert not clear_left_in_photo(item, job)
    apply_write_result(item, job, ok=True)

    assert photos_to_save([item], options) == []
    assert (item.disk.title, item.known_fields) == ("", set())


@pytest.mark.parametrize("existed", [False, True])
def test_a_clear_reckons_with_a_sidecar_that_began_as_a_copy_of_the_raw(*, existed: bool) -> None:
    """
    A new sidecar gets the RAW's title too, so a clear in the RAW alone does not finish.

    One that was there before gets only what the save writes. Taken for a copy as well, it kept a
    finished clear pending, and the title on show, though no file held it any more.
    """
    item = replace(
        _titled_in_photo(),
        path=Path("/a.dng"),
        proposal=None,
        title="Camera title",
        description="A beach.",
        edited_fields={FIELD_DESCRIPTION},
    )
    options = SaveOptions(sidecar_mode="all")
    job = build_save_job(item, save_options_for(item, options))
    job = with_targets_written(job, [replace(_SIDECAR, existed=existed)])
    apply_write_result(item, job, ok=True)

    item.title = ""
    item.edited_fields = {FIELD_TITLE}
    options = replace(options, sidecar_mode="none")
    job = build_save_job(item, save_options_for(item, options))
    apply_write_result(item, with_targets_written(job, [_EMBEDDED]), ok=True)

    assert item.fields_to_save == (set() if existed else {FIELD_TITLE})
    assert item.disk.title == ("" if existed else "Camera title")


@pytest.mark.parametrize("ok", [True, False])
def test_a_notice_in_the_shared_sidecar_counts_for_both_photos(tmp_path: Path, *, ok: bool) -> None:
    """The JPEG's own save has nothing to add then, so it stayed in the No copyright filter."""
    raw, jpeg, unscanned = (
        PhotoItem(path=tmp_path / name, known_fields=known)
        for name, known in (("IMG.cr3", set()), ("IMG.jpg", {FIELD_TITLE}), ("IMG.dng", None))
    )
    sidecar = WriteTarget(path=tmp_path / "IMG.xmp", use_sidecar=True, existed=False)
    job = with_targets_written(_job(raw.path, copyright_notice=True), [sidecar])

    note_shared_sidecar({str(i.path): i for i in (raw, jpeg, unscanned)}, job, ok=ok)

    assert jpeg.known_fields == ({FIELD_TITLE, FIELD_COPYRIGHT} if ok else {FIELD_TITLE})
    assert unscanned.known_fields is None  # the scan still has to read it


def _finish(items: dict[str, PhotoItem], item: PhotoItem, mode: SidecarMode, sidecar: Path) -> None:
    """Save *item*'s hand edits with *mode*, as the window folds the save into its photos."""
    options = SaveOptions(sidecar_mode=mode)
    job = build_save_job(item, save_options_for(item, options))
    targets = plan_writes(item.path, mode)
    if mode == "all":
        sidecar.touch()
    job = with_targets_written(job, targets)
    apply_write_result(item, job, ok=True)
    note_shared_sidecar(items, job, ok=True)


def _pair(folder: Path, *names: str) -> list[PhotoItem]:
    """Return one shot saved as several files, each with the model's answer about it."""
    return [
        PhotoItem(
            path=folder / name,
            title="Heron",
            keywords=["Bird", "Heron"],
            proposal=ProposalSnapshot("Heron", "", ("Bird", "Heron")),
        )
        for name in names
    ]


@pytest.mark.parametrize("names", [("IMG.cr3", "IMG.jpg"), ("IMG.jpg", "IMG.cr3")])
@pytest.mark.parametrize("saved_before", [False, True])
def test_an_edit_on_one_photo_of_a_pair_goes_on_both(
    tmp_path: Path,
    names: tuple[str, str],
    *,
    saved_before: bool,
) -> None:
    """The second write of the shared sidecar put the model's title and a deleted keyword back."""
    edited, other = _pair(tmp_path, *names)
    commit_edits(edited, title="Egret", description="", keywords=["Heron"], hint="")
    if saved_before:
        apply_write_result(edited, build_save_job(edited, SaveOptions()), ok=True)

    changed = carry_edits_to_pairs([edited, other], SaveOptions(sidecar_mode="all"))

    assert changed == [other]
    job = build_save_job(other, SaveOptions(sidecar_mode="all"))
    assert job.title == "Egret"
    assert job.keywords.subject == ["Heron"]


def test_a_cleared_title_is_cleared_for_both_photos_of_a_pair(tmp_path: Path) -> None:
    """An empty field of the other photo would read as "leave it"."""
    edited, other = _pair(tmp_path, "IMG.cr3", "IMG.jpg")
    other.disk = MetadataSnapshot(title="IMG_1")
    commit_edits(edited, title="", description="", keywords=edited.keywords, hint="")

    carry_edits_to_pairs([edited, other], SaveOptions(sidecar_mode="all"))

    assert build_save_job(other, SaveOptions(sidecar_mode="all")).title == ""


@pytest.mark.parametrize(
    ("names", "options"),
    [
        (("IMG.cr3", "IMG.jpg"), SaveOptions(sidecar_mode="raw")),  # the JPEG holds its own
        (("IMG.cr3", "IMG.jpg"), SaveOptions(sidecar_mode="all", write_title=False)),
        (("IMG.jpg", "IMG.mov"), SaveOptions(sidecar_mode="all")),  # a clip has its own sidecar
        (("IMG_1.cr3", "IMG_2.jpg"), SaveOptions(sidecar_mode="all")),
    ],
)
def test_an_edit_stays_on_its_photo_where_no_sidecar_is_shared(
    tmp_path: Path,
    names: tuple[str, str],
    options: SaveOptions,
) -> None:
    """Two files that each hold their own title keep it."""
    edited, other = _pair(tmp_path, *names)
    commit_edits(edited, title="Egret", description="", keywords=edited.keywords, hint="")

    assert carry_edits_to_pairs([edited, other], options) == []
    assert other.title == "Heron"


def test_two_photos_of_a_pair_edited_apart_keep_their_own_text(tmp_path: Path) -> None:
    """Which one the person wants is a guess; a newer edit beats one that is saved."""
    first, second = _pair(tmp_path, "IMG.cr3", "IMG.jpg")
    for item, title in ((first, "Egret"), (second, "Stork")):
        commit_edits(item, title=title, description="", keywords=item.keywords, hint="")
    options = SaveOptions(sidecar_mode="all")
    assert carry_edits_to_pairs([first, second], options) == []

    apply_write_result(first, build_save_job(first, options), ok=True)
    assert carry_edits_to_pairs([first, second], options) == [first]
    assert first.title == "Stork"


@pytest.mark.parametrize("saved_before", [False, True])
def test_an_edit_of_a_clip_does_not_stop_the_pair_beside_it(
    tmp_path: Path,
    *,
    saved_before: bool,
) -> None:
    """The clip has a sidecar of its own, so its title says nothing about the RAW's."""
    raw, jpeg, clip = _pair(tmp_path, "IMG.cr3", "IMG.jpg", "IMG.mov")
    options = SaveOptions(sidecar_mode="all")
    commit_edits(raw, title="Egret", description="", keywords=raw.keywords, hint="")
    if saved_before:
        apply_write_result(raw, build_save_job(raw, options), ok=True)
    commit_edits(clip, title="Egret flying", description="", keywords=clip.keywords, hint="")

    assert carry_edits_to_pairs([raw, jpeg, clip], options) == [jpeg]
    assert (jpeg.title, clip.title) == ("Egret", "Egret flying")


def test_a_shared_sidecar_is_found_as_the_disk_compares_names(tmp_path: Path) -> None:
    """On macOS and Windows, IMG_1.CR3 and img_1.jpg share a sidecar; on Linux they do not."""
    raw, jpeg = PhotoItem(path=tmp_path / "IMG_1.CR3"), PhotoItem(path=tmp_path / "img_1.jpg")
    sidecar = tmp_path / "img_1.xmp"
    sidecar.touch()
    ignores_case = (tmp_path / "IMG_1.xmp").exists()
    target = WriteTarget(path=sidecar, use_sidecar=True, existed=False)
    job = with_targets_written(_job(jpeg.path, title="Heron"), [target])

    note_shared_sidecar({str(item.path): item for item in (raw, jpeg)}, job, ok=True)

    assert raw.has_sidecar is ignores_case


@pytest.mark.parametrize("existed", [False, True])
@pytest.mark.parametrize("mode", ["all", "both"])
def test_a_title_kept_out_of_the_shared_sidecar_is_not_looked_for_there(
    tmp_path: Path,
    mode: SidecarMode,
    *,
    existed: bool,
) -> None:
    """The RAW's IPTC title was cleared in its file, and the window said the sidecar has it yet."""
    raw = replace(_titled_in_photo(), path=tmp_path / "IMG.dng", proposal=None, title="")
    raw.edited_fields = {FIELD_TITLE}
    jpeg = PhotoItem(path=tmp_path / "IMG.jpg", title="Heron", keywords=["Bird"])
    jpeg.edited_fields = {FIELD_TITLE, FIELD_KEYWORDS}
    options = SaveOptions(sidecar_mode=mode, overwrite_title=False)
    job = build_save_job(jpeg, options)
    in_photo = PhotoChanges(keywords=job.keywords, title="Heron") if mode == "both" else None
    landed = with_changes_landed(job, PhotoChanges(keywords=job.keywords, in_photo=in_photo))
    targets = [replace(target, existed=existed) for target in plan_writes(jpeg.path, mode)]
    items = {str(item.path): item for item in (raw, jpeg)}

    note_shared_sidecar(items, with_targets_written(landed, targets), ok=True)
    _finish(items, raw, "none", tmp_path / "IMG.xmp")

    assert (raw.fields_to_save, raw.disk.title) == (set(), "")


@pytest.mark.parametrize("in_raw", [False, True])
def test_a_clear_in_the_shared_sidecar_counts_for_both_photos(
    tmp_path: Path,
    *,
    in_raw: bool,
) -> None:
    """Tagged went on showing the T of the RAW, though no file held a title any more."""
    held = [CaptionValue("Dawn", SOURCE_SIDECAR)]
    raw, jpeg = (
        PhotoItem(
            path=tmp_path / name,
            title="Dawn",
            disk=MetadataSnapshot(title="Dawn"),
            existing_caption_sources={FIELD_TITLE: list(held)},
            caption_sources_read=True,
            known_fields={FIELD_TITLE},
        )
        for name in ("IMG.cr3", "IMG.jpg")
    )
    if in_raw:
        raw.existing_caption_sources[FIELD_TITLE].append(CaptionValue("Dawn", SOURCE_IMAGE))
    jpeg.title, jpeg.edited_fields = "", {FIELD_TITLE}

    _finish({str(item.path): item for item in (raw, jpeg)}, jpeg, "all", tmp_path / "IMG.xmp")

    assert jpeg.known_fields == set()
    assert raw.known_fields == ({FIELD_TITLE} if in_raw else set())


def test_a_save_of_the_jpeg_tells_the_raw_about_the_sidecar_it_made(tmp_path: Path) -> None:
    """
    The new sidecar got the RAW's title, and only the JPEG was read again.

    The title cleared in the RAW alone then counted as gone, though the sidecar still showed it.
    """
    raw = replace(
        _titled_in_photo(),
        path=tmp_path / "IMG.dng",
        proposal=None,
        title="Camera title",
    )
    jpeg = PhotoItem(path=tmp_path / "IMG.jpg", title="Heron", edited_fields={FIELD_TITLE})
    other = replace(raw, path=tmp_path / "IMG_2.dng")
    items = {str(item.path): item for item in (raw, jpeg, other)}
    sidecar = tmp_path / "IMG.xmp"

    _finish(items, jpeg, "all", sidecar)
    assert (raw.has_sidecar, other.has_sidecar) == (True, False)
    assert not raw.caption_sources_read  # so the next opening reads it again
    raw.description, raw.edited_fields = "A beach.", {FIELD_DESCRIPTION}
    _finish(items, raw, "all", sidecar)
    raw.title, raw.edited_fields = "", {FIELD_TITLE}
    _finish(items, raw, "none", sidecar)

    assert raw.fields_to_save == {FIELD_TITLE}
    assert raw.disk.title == "Camera title"


def test_only_a_failed_save_that_may_yet_succeed_is_tried_again() -> None:
    """A refused value is refused again, and a failed generation has nothing to save."""
    options = SaveOptions()
    down, refused, unread = (
        PhotoItem(path=Path(f"/{name}.jpg"), title="Heron", edited_fields={FIELD_TITLE})
        for name in ("down", "refused", "unread")
    )
    for item in (down, refused, unread):
        job = with_targets_written(build_save_job(item, options), [], refused=item is refused)
        apply_write_result(item, job, ok=False)
    unread.metadata_unreadable = True
    never_made = PhotoItem(path=Path("/d.jpg"), status=FAILED)

    assert failed_saves([down, refused, unread, never_made]) == [down]


def test_a_clear_after_an_undo_waits_for_the_read_again() -> None:
    """The undo may put a title back in the sidecar that the earlier clear had emptied."""
    item = _titled_in_photo()
    job = with_targets_written(build_save_job(item, SaveOptions()), [_SIDECAR])
    apply_write_result(item, job, ok=True)
    mark_for_reread(item)  # what an undo does

    job = with_targets_written(build_save_job(item, SaveOptions()), [_EMBEDDED])

    assert clear_left_in_photo(item, job)


def test_a_field_emptied_by_hand_clears_what_the_file_holds() -> None:
    """An empty field read as "leave it", so an old wrong caption could never be taken away."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        edited_fields={FIELD_TITLE},
        disk=MetadataSnapshot(title="IMG_0001"),
        proposal=ProposalSnapshot(),
    )
    assert build_save_job(item, SaveOptions(overwrite_title=True)).title == ""
    # An empty field nobody touched, or one whose file holds nothing, still writes nothing.
    untouched = PhotoItem(
        path=Path("/a.jpg"),
        disk=MetadataSnapshot(title="IMG_0001"),
        proposal=ProposalSnapshot(),
    )
    assert build_save_job(untouched, SaveOptions(overwrite_title=True)).title is None
    blank = PhotoItem(path=Path("/a.jpg"), edited_fields={FIELD_TITLE}, proposal=ProposalSnapshot())
    assert build_save_job(blank, SaveOptions(overwrite_title=True)).title is None


def test_save_changes_dates_the_notice_by_the_photo() -> None:
    """The year comes from the batch read, so one photo's notice is not another's."""
    old, new = Path("/photos/old.jpg"), Path("/photos/new.jpg")
    options = _copyright_options()
    sources = {old: _taken(2011), new: _taken(2025)}

    assert save_changes(_job(old), options, sources).extra["EXIF:Copyright"] == (
        "Copyright (c) 2011 Ada Lovelace"
    )
    assert save_changes(_job(new), options, sources).extra["EXIF:Copyright"] == (
        "Copyright (c) 2025 Ada Lovelace"
    )


def test_save_changes_has_no_extra_tags_without_a_copyright() -> None:
    """The usual save resolves nothing, so it pays no read and writes no extra tag."""
    assert save_changes(_job(Path("/photos/a.jpg")), SaveOptions(), {}).extra == {}


def test_save_changes_leaves_an_undated_photo_undated() -> None:
    """A photo missing from the read gets a notice without a year, never today's."""
    tags = save_changes(_job(Path("/photos/a.jpg")), _copyright_options(), {}).extra
    assert tags["EXIF:Copyright"] == "Copyright (c) Ada Lovelace"


def test_load_sidecar_overrides_parses_the_config_entries() -> None:
    """The window writes a DNG where the CLI would, from the same config key."""
    assert load_sidecar_overrides(["dng=photo"]) == ({".dng": "photo"}, "")


def test_load_sidecar_overrides_reports_a_bad_entry_instead_of_raising() -> None:
    """A config the CLI refuses must not keep the window from opening; the window shows why."""
    overrides, error = load_sidecar_overrides(["dng=embed"])

    assert overrides == {}
    assert "EXT=TARGET" in error


def test_load_sidecar_overrides_keeps_the_good_entries_beside_a_bad_one() -> None:
    """One typo used to discard every override, so a save went into files meant to stay as is."""
    overrides, error = load_sidecar_overrides(["dng=sidecar", "tif=embed", "cr3=side", "nef=both"])

    assert overrides == {".dng": "sidecar", ".nef": "both"}
    assert "tif=embed" in error
    assert "cr3=side" in error


def test_sidecar_overrides_summary_names_each_type() -> None:
    """The Save tooltip says where each overridden type goes, since the menu cannot show it."""
    summary = sidecar_overrides_summary({".tif": "both", ".dng": "photo"})

    assert summary == "DNG into the image file, TIF into the image file and an XMP sidecar"
    assert sidecar_overrides_summary({}) == ""


def test_save_changes_are_empty_only_without_a_field_and_a_copyright() -> None:
    """A photo that keeps its notice and gets no generated field is done, not failed."""
    bare = _job(Path("/a.jpg"))
    assert save_changes(bare, SaveOptions(), {}).is_empty()
    assert not save_changes(bare, _copyright_options(), {}).is_empty()
    assert not save_changes(replace(bare, title="T"), SaveOptions(), {}).is_empty()


def test_a_save_into_both_files_lets_each_keep_only_what_it_holds() -> None:
    """The photo lacks the title and the notice of its sidecar, so it gets the new ones."""
    item = _proposed_item()
    item.disk = replace(item.disk, title="Sidecar Title")
    item.existing_caption_sources = {
        FIELD_TITLE: [CaptionValue(value="Sidecar Title", source=SOURCE_SIDECAR)],
    }
    item.caption_sources_read = True
    options = replace(_copyright_options(), overwrite_title=False, sidecar_mode="both")
    sources = {item.path: FieldSources(sidecar={"XMP:Rights": "(c) 2011 Grace"})}

    job = build_save_job(item, options)
    changes = save_changes(job, options, sources)

    assert (changes.title, changes.extra.get(TAG_XMP_RIGHTS)) == (None, None)
    assert changes.in_photo is not None
    assert changes.in_photo.title == "New Title"
    assert changes.in_photo.extra[TAG_XMP_RIGHTS] == "Copyright (c) Ada Lovelace"
    assert changes.keywords == changes.in_photo.keywords
    # The sidecar's title and notice stay the ones in use, so the window goes on showing them.
    written = with_changes_landed(job, changes)
    assert (written.title, written.copyright, written.notice) == (None, False, None)


def test_a_caption_typed_for_the_photo_alone_is_news_and_stays_to_be_finished() -> None:
    """Save This Photo found nothing to save, and Save Selected wrote it but never said so."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        title="Photo Title",
        edited_fields={FIELD_TITLE},
        disk=MetadataSnapshot(title="Sidecar Title"),
        existing_caption_sources={FIELD_TITLE: [CaptionValue("Sidecar Title", SOURCE_SIDECAR)]},
        caption_sources_read=True,
        existing_sources=[SOURCE_SIDECAR],
        sources_read=True,
    )
    options = SaveOptions(sidecar_mode="both", overwrite_title=False)

    job = build_save_job(item, save_options_for(item, options))
    assert reports_status(item, job)
    apply_write_result(item, with_targets_written(job, [_EMBEDDED]), ok=True)

    assert (item.status, item.edited) == (SAVED, False)
    assert item.existing_sources == [SOURCE_IMAGE, SOURCE_SIDECAR]
    # The sidecar's title is still the one in use, so a save that overwrites has it to replace.
    assert item.disk.title == "Sidecar Title"
    again = build_save_job(item, save_options_for(item, replace(options, overwrite_title=True)))
    assert again.title == "Photo Title"


def test_write_save_job_touches_no_file_when_there_is_nothing_to_write() -> None:
    """A photo that keeps its notice and gets no generated field is a save that worked."""
    with patch("photo_tagger.metadata.photo_write.write_metadata") as write:
        assert write_save_job(Path("/a.jpg"), PhotoChanges(), SaveOptions())[:2] == (True, [])
    write.assert_not_called()


def test_write_save_job_passes_the_raw_a_jpeg_shares_its_sidecar_with() -> None:
    """As in the CLI: a sidecar the JPEG makes starts from its RAW's XMP."""
    jpeg, raw = Path("/IMG.JPG"), Path("/IMG.CR3")
    with patch("photo_tagger.gui_state.saving.write_photo") as write:
        write_save_job(jpeg, PhotoChanges(title="T"), SaveOptions(), seed_raws={jpeg: raw})

    assert write.call_args.args[2].seed_raws == {jpeg: raw}


def test_write_save_job_hands_the_save_options_to_the_writer() -> None:
    """The single save and the batch write a photo the same way: through these options."""
    changes = PhotoChanges(title="T")
    options = SaveOptions(sidecar_mode="both", backup=False)
    with patch(
        "photo_tagger.gui_state.saving.write_photo",
        return_value=(True, [], changes),
    ) as write:
        assert write_save_job(Path("/a.jpg"), changes, options) == (True, [], changes)
    _path, written, policy = write.call_args.args
    assert (policy.sidecar_mode, policy.backup, written) == ("both", False, changes)


@pytest.mark.parametrize(("overwrite", "keep_current"), [(False, True), (True, False)])
def test_write_save_job_keeps_what_the_file_holds_now_unless_overwriting(
    *,
    overwrite: bool,
    keep_current: bool,
) -> None:
    """
    A merge keeps the keywords a RAW+JPEG partner wrote to the shared sidecar after this read.

    The pipeline already did; the window wrote each photo from its own old read, so saving the JPEG
    dropped the keywords the RAW had just saved.
    """
    changes = PhotoChanges(keywords=KeywordSet(subject=["Bird"]))
    with patch(
        "photo_tagger.gui_state.saving.write_photo",
        return_value=(True, [], changes),
    ) as write:
        write_save_job(Path("/a.jpg"), changes, SaveOptions(overwrite_keywords=overwrite))
    assert write.call_args.args[2].keep_current is keep_current


def _job(
    path: Path,
    *,
    title: str | None = None,
    copyright_notice: bool = False,
) -> SaveJob:
    """Build a save job for *path*: copyright only unless a title is given."""
    return SaveJob(
        path=path,
        keywords=KeywordSet(),
        title=title,
        description=None,
        copyright=copyright_notice,
    )


_CREATOR_ONLY = PhotoChanges(extra={"XMP-dc:Creator": "Ada"})


def test_with_changes_landed_follows_what_the_photo_got(tmp_path: Path) -> None:
    """A run writes a notice, but a chain with no literal can find nothing on one photo."""
    job = _job(tmp_path / "a.jpg", copyright_notice=True)

    notice = PhotoChanges(extra={TAG_XMP_RIGHTS: "(c) 2011 Ada"})
    assert with_changes_landed(job, notice).copyright is True
    assert with_changes_landed(job, _CREATOR_ONLY).copyright is False
    # A run that writes no notice never claims one, whatever the tags hold.
    plain = _job(tmp_path / "a.jpg")
    assert with_changes_landed(plain, notice).copyright is False


@pytest.mark.parametrize("held", ["Dawn", None], ids=["in the sidecar", "in the RAW alone"])
def test_a_title_the_sidecar_kept_is_not_shown_as_the_user_s(held: str | None) -> None:
    """The window took the title it asked for as saved, until the photo was opened again."""
    item = PhotoItem(path=Path("/a.jpg"), title="Heron", edited_fields={FIELD_TITLE})
    job = build_save_job(item, SaveOptions(overwrite_title=False))

    apply_write_result(item, with_changes_landed(job, PhotoChanges(title=held)), ok=True)

    assert item.disk.title == held
    assert item.fields_to_save == {FIELD_TITLE}


@pytest.mark.parametrize("ok", [True, False])
def test_a_save_whose_title_no_file_took_still_sets_the_status(*, ok: bool) -> None:
    """The photo stayed at "working", then went back to the failure of an earlier save."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        title="Heron",
        edited_fields={FIELD_TITLE},
        status=FAILED,
        save_failed=True,
    )
    job = build_save_job(item, SaveOptions(overwrite_title=False))
    mark_working(item)

    landed = with_changes_landed(job, PhotoChanges())  # the RAW alone holds a title
    apply_write_result(item, landed, ok=ok)

    assert reports_status(item, landed)
    expected = (SAVED, False) if ok else (FAILED, True)
    assert (item.status, item.save_failed) == expected  # NOSONAR S3415 - the result is first
    assert (item.edited, item.fields_to_save) == (not ok, {FIELD_TITLE})


def test_a_photo_left_without_a_notice_stays_in_the_no_copyright_filter(tmp_path: Path) -> None:
    """The C badge and the filter follow the notice the photo got, not the one the run meant."""
    item = PhotoItem(path=tmp_path / "a.jpg", known_fields=set())
    job = with_changes_landed(_job(item.path, copyright_notice=True), _CREATOR_ONLY)

    apply_write_result(item, job, ok=True)

    assert FIELD_COPYRIGHT not in (item.known_fields or set())


def test_a_sidecar_write_shows_up_in_the_existing_sources(tmp_path: Path) -> None:
    """After a save made a sidecar, the "(from ...)" note names it without a re-read."""
    photo = tmp_path / "a.dng"
    item = PhotoItem(
        path=photo,
        existing_sources=[SOURCE_IMAGE],
        disk=MetadataSnapshot(copyright="(c) Old"),
    )
    sidecar = WriteTarget(path=photo.with_suffix(".xmp"), use_sidecar=True, existed=False)
    job = with_changes_landed(
        _job(photo, title="T", copyright_notice=True),
        PhotoChanges(
            title="T",
            extra={TAG_XMP_RIGHTS: "(c) 2026 Ada", "EXIF:Copyright": "(c) 2026 Ada (EXIF)"},
        ),
    )

    apply_write_result(item, with_targets_written(job, [sidecar]), ok=True)

    assert item.existing_sources == [SOURCE_IMAGE, SOURCE_SIDECAR]
    assert item.disk.copyright == "(c) 2026 Ada"


def test_a_failed_or_stamp_only_write_leaves_the_existing_sources(tmp_path: Path) -> None:
    """Only a text write that worked changes where the photo's text lives."""
    photo = tmp_path / "a.jpg"
    sidecar = WriteTarget(path=photo.with_suffix(".xmp"), use_sidecar=True, existed=False)
    failed = PhotoItem(path=photo)
    apply_write_result(failed, with_targets_written(_job(photo, title="T"), [sidecar]), ok=False)
    assert failed.existing_sources == []

    stamped = PhotoItem(path=photo, disk=MetadataSnapshot(copyright="(c) Kept"))
    stamp = with_changes_landed(_job(photo, copyright_notice=True), _CREATOR_ONLY)
    apply_write_result(stamped, with_targets_written(stamp, [sidecar]), ok=True)
    assert stamped.existing_sources == []
    assert stamped.disk.copyright == "(c) Kept"


def test_a_copyright_only_save_leaves_the_generation_status_alone(tmp_path: Path) -> None:
    """
    A stamp says nothing about generation: a failed stamp is not a failed photo, and vice versa.

    Marking a never-generated photo FAILED would send it to Retry Failed, and the model with it.
    """
    stamp = _job(tmp_path / "a.jpg", copyright_notice=True)
    fresh = PhotoItem(path=tmp_path / "a.jpg")
    apply_write_result(fresh, stamp, ok=False)
    assert fresh.status == PENDING

    failed = PhotoItem(path=tmp_path / "a.jpg", status=FAILED)
    apply_write_result(failed, stamp, ok=True)
    assert failed.status == FAILED


def test_a_text_save_sets_the_status(tmp_path: Path) -> None:
    """Writing the generated text is what a status word reports."""
    item = PhotoItem(path=tmp_path / "a.jpg")
    apply_write_result(item, _job(tmp_path / "a.jpg", title="T"), ok=True)
    assert item.status == SAVED


def test_a_save_keeps_an_unscanned_photo_unknown(tmp_path: Path) -> None:
    """The scan has not read it, so a few written fields must not pass for all it carries."""
    item = PhotoItem(path=tmp_path / "a.jpg")
    apply_write_result(item, _job(tmp_path / "a.jpg", copyright_notice=True), ok=True)
    assert item.known_fields is None

    scanned = PhotoItem(path=tmp_path / "b.jpg", known_fields={FIELD_TITLE})
    apply_write_result(scanned, _job(tmp_path / "b.jpg", copyright_notice=True), ok=True)
    assert scanned.known_fields is not None
    assert FIELD_TITLE in scanned.known_fields
    assert len(scanned.known_fields) > 1


def test_a_hand_edit_on_a_photo_never_generated_is_a_save(tmp_path: Path) -> None:
    """Save This Photo writes a hand edit, which is news for the status word."""
    item = PhotoItem(path=tmp_path / "a.jpg")
    assert reports_status(item, _job(tmp_path / "a.jpg", title="Typed")) is True
    assert reports_status(item, _job(tmp_path / "a.jpg", copyright_notice=True)) is False


def test_clearing_every_keyword_with_overwrite_on_is_a_real_save() -> None:
    """An empty keyword list under Overwrite clears the file's keywords; it is not "nothing"."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        disk=MetadataSnapshot(keywords=KeywordSet(subject=["Old"])),
    )
    job = build_save_job(item, SaveOptions(overwrite_keywords=True))
    assert job.keywords.replace is True
    assert not save_changes(job, SaveOptions(), {}).is_empty()


def test_a_merge_save_with_no_keywords_still_writes_nothing() -> None:
    """Without Overwrite, an empty list keeps the file's keywords, so there is nothing to write."""
    item = PhotoItem(path=Path("/a.jpg"), disk=MetadataSnapshot(keywords=KeywordSet()))
    job = build_save_job(item, SaveOptions(overwrite_keywords=False))
    assert save_changes(job, SaveOptions(), {}).is_empty()


def test_clearing_every_keyword_updates_the_tagged_column_and_the_status() -> None:
    """
    A cleared keyword list is a save: the photo says SAVED, and Tagged stops showing keywords.

    It also writes no text, so it names no new source in the Existing column.
    """
    item = PhotoItem(
        path=Path("/a.jpg"),
        known_fields={FIELD_KEYWORDS},
        existing_sources=[SOURCE_SIDECAR],
        sources_read=True,
        disk=MetadataSnapshot(keywords=KeywordSet(subject=["Old"])),
    )
    job = build_save_job(item, SaveOptions(overwrite_keywords=True))
    sidecar = WriteTarget(path=Path("/a.xmp"), use_sidecar=True, existed=True)
    job = with_targets_written(job, [sidecar])
    assert reports_status(item, job)
    apply_write_result(item, job, ok=True)
    assert item.status == SAVED
    assert FIELD_KEYWORDS not in (item.known_fields or set())
    assert item.disk.keywords.is_empty()
    assert item.existing_sources == [SOURCE_SIDECAR]


@pytest.mark.parametrize("written", [(), ("sidecar",)])
def test_a_clear_that_left_keywords_somewhere_keeps_the_photo_tagged(
    written: tuple[str, ...],
) -> None:
    """
    A clear with no sidecar to write wrote nothing, and one of the sidecar left the photo's own.

    Both dropped the keywords from the Tagged column, though the photo still had them.
    """
    item = PhotoItem(
        path=Path("/a.jpg"),
        known_fields={FIELD_KEYWORDS},
        existing_sources=[SOURCE_IMAGE],
        disk=MetadataSnapshot(keywords=KeywordSet(subject=["Old"])),
    )
    job = build_save_job(item, SaveOptions(overwrite_keywords=True))
    targets = [WriteTarget(path=Path("/a.xmp"), use_sidecar=True, existed=False) for _ in written]
    apply_write_result(item, with_targets_written(job, targets), ok=True)
    assert FIELD_KEYWORDS in (item.known_fields or set())
    assert item.disk.keywords.subject == ["Old"]


def test_a_save_that_finishes_after_a_newer_edit_leaves_it_unsaved() -> None:
    """A batch save wrote the old title, then cleared the flag of the title typed meanwhile."""
    from photo_tagger.gui_state.items import commit_edits, unsaved_count  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), title="Old", status=READY, proposal=ProposalSnapshot())
    job = build_save_job(item, SaveOptions())
    commit_edits(item, title="New", description="", keywords=[], hint="")

    apply_write_result(item, job, ok=True)

    assert unsaved_count([item]) == 1


def test_a_sidecar_clear_on_a_photo_never_read_keeps_it_tagged() -> None:
    """Unread sources looked empty, so a sidecar-only clear dropped the photo's own keywords."""
    item = PhotoItem(path=Path("/a.jpg"), known_fields={FIELD_KEYWORDS})
    job = build_save_job(item, SaveOptions(overwrite_keywords=True))
    sidecar = WriteTarget(path=Path("/a.xmp"), use_sidecar=True, existed=True)
    apply_write_result(item, with_targets_written(job, [sidecar]), ok=True)
    assert FIELD_KEYWORDS in (item.known_fields or set())


def _titled_in_photo() -> PhotoItem:
    """Return a photo whose title lives in the image file, read and on show, with it cleared."""
    item = PhotoItem(
        path=Path("/a.jpg"),
        caption_sources_read=True,
        existing_caption_sources={FIELD_TITLE: [CaptionValue("Camera title", SOURCE_IMAGE)]},
        title="",
        disk=MetadataSnapshot(title="Camera title"),
        proposal=ProposalSnapshot(),
    )
    item.edited_fields.add(FIELD_TITLE)
    return item


def test_a_title_cleared_in_the_sidecar_alone_still_shows_the_photo_s_own() -> None:
    """
    A sidecar without the title lets the photo's own show through: the save must not say it is gone.

    The Existing column read "" until the photo was opened again, and then the title was back.
    """
    item = _titled_in_photo()
    job = with_targets_written(build_save_job(item, SaveOptions()), [_SIDECAR])

    assert clear_left_in_photo(item, job)
    apply_write_result(item, job, ok=True)
    assert item.disk.title == "Camera title"


def test_a_title_cleared_in_the_photo_itself_is_gone() -> None:
    """Written into the image file, the clear reaches the one file that held the title."""
    item = _titled_in_photo()
    job = with_targets_written(build_save_job(item, SaveOptions()), [_EMBEDDED])

    assert not clear_left_in_photo(item, job)
    apply_write_result(item, job, ok=True)
    assert item.disk.title == ""


def _tagged_in_photo(*keywords: str) -> PhotoItem:
    """Return a photo opened but never generated, with "Beach" and "Sunset" in the image file."""
    return PhotoItem(
        path=Path("/a.jpg"),
        sources_read=True,
        caption_sources_read=True,
        existing_sources=[SOURCE_IMAGE],
        disk=MetadataSnapshot(keywords=KeywordSet(subject=["Beach", "Sunset"])),
        keywords=list(keywords),
        edited_fields={FIELD_KEYWORDS},
    )


@pytest.mark.parametrize("targets", [[_SIDECAR], []], ids=["sidecar", "no-sidecar-yet"])
def test_keywords_cleared_in_the_sidecar_alone_can_still_be_cleared_in_the_photo(
    targets: list[WriteTarget],
) -> None:
    """The window says to save again into the image file, and that save left the keywords out."""
    item = _tagged_in_photo()
    options = SaveOptions(overwrite_keywords=True)
    job = with_targets_written(build_save_job(item, save_options_for(item, options)), targets)

    assert clear_left_in_photo(item, job)
    apply_write_result(item, job, ok=True)
    assert not item.edited  # saved as asked: closing the window has nothing to ask about

    again = build_save_job(item, save_options_for(item, options))
    assert again.edits_written == {FIELD_KEYWORDS}
    item.existing_sources, item.sources_read = [SOURCE_IMAGE], True  # as the reread finds it
    apply_write_result(item, with_targets_written(again, [_EMBEDDED]), ok=True)
    assert item.fields_to_save == set()


def test_a_title_cleared_in_the_sidecar_alone_can_still_be_cleared_in_the_photo() -> None:
    """The second save took the empty title for "leave it", so the photo kept its own."""
    item = _titled_in_photo()
    job = with_targets_written(build_save_job(item, SaveOptions()), [_SIDECAR])
    apply_write_result(item, job, ok=True)

    assert not item.edited
    assert build_save_job(item, SaveOptions()).title == ""


def test_a_keyword_a_merge_kept_goes_once_overwrite_is_on() -> None:
    """The pane shows the deleted keyword as a change, yet Save This Photo left it on the file."""
    item = _tagged_in_photo("Beach")
    merge, overwrite = SaveOptions(), SaveOptions(overwrite_keywords=True)
    job = with_targets_written(build_save_job(item, save_options_for(item, merge)), [_EMBEDDED])
    apply_write_result(item, job, ok=True)
    assert not item.edited

    again = build_save_job(item, save_options_for(item, overwrite))
    assert again.keywords.replace
    assert again.keywords.subject == ["Beach"]
    apply_write_result(item, with_targets_written(again, [_EMBEDDED]), ok=True)
    assert item.fields_to_save == set()


def test_a_keyword_a_merge_added_is_done() -> None:
    """Only a keyword the save could not take off is left over, not every merge."""
    item = _tagged_in_photo("Sunset", "Beach", "Heron")
    job = with_targets_written(
        build_save_job(item, save_options_for(item, SaveOptions())),
        [_EMBEDDED],
    )

    apply_write_result(item, job, ok=True)

    assert item.fields_to_save == set()


def test_clearing_a_caption_on_a_never_generated_photo_settles_the_edit(tmp_path: Path) -> None:
    """A cleared Title is text written: the edit stops counting as unsaved, and Tagged follows."""
    photo = tmp_path / "a.jpg"
    item = PhotoItem(
        path=photo,
        disk=MetadataSnapshot(title="Old"),
        known_fields={FIELD_TITLE},
        edited_fields={FIELD_TITLE},
    )
    job = SaveJob(path=photo, keywords=KeywordSet(), title="", description=None)
    both = [
        WriteTarget(path=photo, use_sidecar=False, existed=True),
        WriteTarget(path=photo.with_suffix(".xmp"), use_sidecar=True, existed=False),
    ]

    apply_write_result(item, with_targets_written(job, both), ok=True)

    assert item.status == SAVED
    assert item.edited_fields == set()
    assert item.disk.title == ""
    assert FIELD_TITLE not in (item.known_fields or set())
