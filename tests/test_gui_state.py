"""Tests for the Qt-free GUI helpers (no PySide6, no display required)."""

import os
import tomllib
import unicodedata
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest

from photo_tagger import telemetry
from photo_tagger.config import SidecarMode
from photo_tagger.diagnostics import CheckResult
from photo_tagger.errors import ConfigFileError
from photo_tagger.fields import TAG_XMP_RIGHTS, ExtraFields
from photo_tagger.gui_state.columns import (
    BADGE_COPYRIGHT,
    BADGE_FAILED,
    BADGE_METADATA,
    BADGE_MIXED_SCRIPT,
    BADGE_SAVED,
    BADGE_SIDECAR,
    BADGE_UNSAVED,
    SORT_CHOICES,
    SORT_NAME,
    SORT_STATUS,
    SORT_TAGGED,
    SORT_TYPE,
    STATUS_SORT_ORDER,
    photo_sort_key,
    sort_photos,
    status_label,
    status_sort_rank,
    tagged_legend,
    tagged_summary,
    tagged_tooltip,
    thumb_badges,
    thumb_tooltip,
)
from photo_tagger.gui_state.connection import (
    OUTPUT_LANGUAGE_SUGGESTIONS,
    check_results_html,
    rank_vision_models,
)
from photo_tagger.gui_state.copyright import (
    ascii_warning,
    build_copyright_fields,
    capture_year,
    copyright_summary,
    field_tags_to_read,
    keeps_copyright,
    planned_copyright,
)
from photo_tagger.gui_state.environment import ensure_path_dirs, login_shell_path
from photo_tagger.gui_state.files import (
    DEFAULT_GUI_EXTENSIONS,
    expand_inputs,
    file_dialog_name_filters,
    file_type_label,
    new_paths,
    reveal_command,
    reveal_label,
)
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
    WORKING,
    EditableMetadata,
    MetadataSnapshot,
    PhotoItem,
    Proposal,
    ProposalSnapshot,
    apply_proposal,
    mark_for_reread,
    mark_working,
    normalized_text,
    recheck_foreign_terms,
    release_working,
    unsaved_count,
)
from photo_tagger.gui_state.keyword_view import (
    ADDED,
    REMOVED,
    UNCHANGED,
    chain_to_display,
    format_existing_keywords,
    hierarchy_tree_text,
    keyword_diff,
    keyword_diff_html,
    keyword_lines,
    keywords_to_save,
    keywords_to_text,
    normalize_keyword_lines,
    parse_keyword_lines,
)
from photo_tagger.gui_state.navigation import (
    FolderNode,
    Location,
    NavigationHistory,
    build_tree,
    flat_labels,
    location_crumb,
    navigation_shortcuts,
    paths_under,
    photo_root,
)
from photo_tagger.gui_state.pacing import pacing_status_text, pacing_summary
from photo_tagger.gui_state.review import (
    caption_source_note,
    foreign_terms_note,
    mark_mixed_script,
    source_label,
)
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
    failed_saves,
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
from photo_tagger.gui_state.saving import (
    SaveJob,
    SaveOptions,
    apply_write_result,
    build_save_job,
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
from photo_tagger.gui_state.selection import (
    FILTER_ALL,
    FILTER_CHOICES,
    FILTER_FAILED,
    FILTER_GENERATED,
    FILTER_MIXED_SCRIPT,
    FILTER_NO_COPYRIGHT,
    FILTER_PENDING,
    FILTER_SAVED,
    FILTER_SELECTED,
    FILTER_UNTAGGED,
    SELECT_CHECK,
    SELECT_ONLY,
    SELECT_UNCHECK,
    SelectionChange,
    TaggedCriterion,
    apply_selection,
    deselect_paths,
    extension_counts,
    filter_photos,
    keys_by_check,
    keys_for_rows,
    matches_extension,
    matches_name_pattern,
    paths_matching_fields,
    photo_matches_filter,
)
from photo_tagger.gui_state.settings_file import (
    GuiConfigValues,
    config_text_with_language,
    config_text_with_output_language,
    config_toml_text,
    drops_api_key,
    merged_config_text,
    telemetry_toggle_note,
)
from photo_tagger.gui_state.text import (
    MIXED_SCRIPT_MARK,
    TOOLTIP_WIDTH,
    format_duration,
    tooltip,
    wrap_tooltip,
)
from photo_tagger.gui_state.undo_view import (
    journal_label,
    journal_time,
    photos_beside,
    reverted_images,
    undo_action_label,
    undo_details_text,
    undo_summary,
)
from photo_tagger.gui_state.viewer import (
    MAX_ZOOM,
    MAX_ZOOMED_PIXELS,
    MIN_ZOOM,
    ZOOM_STEP,
    anchored_scroll,
    clamp_zoom,
    fit_zoom,
    step_zoom,
    zoom_label,
)
from photo_tagger.gui_state.vocabulary import (
    _MAX_LISTED_DROPPED,
    HarmonizeResult,
    harmonize_sessions,
    harmonize_summary,
    load_vocabulary_file,
    vocabulary_status,
    vocabulary_summary,
)
from photo_tagger.i18n import activate
from photo_tagger.keywords import merge_keywords
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    FieldSources,
    ImageContext,
    PhotoChanges,
)
from photo_tagger.metadata.undo import CHANGED, DELETED, RESTORED, UndoResult, WriteRecord
from photo_tagger.metadata.write_plan import WriteTarget, plan_writes
from photo_tagger.models import KeywordSet
from photo_tagger.pacing import PacingPlan
from photo_tagger.pipeline.pairs import EarlierPhotos
from photo_tagger.providers import PROVIDER_LABELS, PROVIDER_NAMES
from photo_tagger.settings import load_defaults
from photo_tagger.vocabulary import Vocabulary


def test_expand_inputs_walks_folders_and_keeps_files(tmp_path: Path) -> None:
    """Directories are extension-filtered and recursed; explicit files pass through."""
    (tmp_path / "a.jpg").write_text("x")
    (tmp_path / "b.cr3").write_text("x")
    (tmp_path / "skip.txt").write_text("x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.jpg").write_text("x")

    flat = expand_inputs([tmp_path], "jpg", recursive=False)
    assert flat == [(tmp_path / "a.jpg").resolve()]

    deep = expand_inputs([tmp_path], "jpg,cr3", recursive=True)
    assert set(deep) == {
        (tmp_path / "a.jpg").resolve(),
        (tmp_path / "b.cr3").resolve(),
        (sub / "c.jpg").resolve(),
    }


def test_dropped_files_go_through_the_extension_filter(tmp_path: Path) -> None:
    """A sidecar or a document dropped with the photos joined the list as a photo."""
    names = ["a.JPG", "a.xmp", "notes.txt"]
    for name in names:
        (tmp_path / name).write_text("x")
    dropped = [tmp_path / name for name in names]
    assert expand_inputs(dropped, "jpg,xmp", recursive=False) == [(tmp_path / "a.JPG").resolve()]


def test_files_picked_in_the_dialog_keep_any_type_but_a_sidecar(tmp_path: Path) -> None:
    """The dialog offers every RAW format and All files; filtering its picks dropped them."""
    names = ["a.cr2", "a.xmp"]
    for name in names:
        (tmp_path / name).write_text("x")
    picked = [tmp_path / name for name in names]
    kept = expand_inputs(picked, "jpg", recursive=False, filter_files=False)
    assert kept == [(tmp_path / "a.cr2").resolve()]


@pytest.mark.parametrize("types", ["", "xmp"])
def test_files_picked_in_the_dialog_stay_with_no_file_types(tmp_path: Path, types: str) -> None:
    """
    A blank File types box made Add Photos...

    add nothing; it still walks no folder.
    """
    (tmp_path / "a.cr2").write_text("x")
    (tmp_path / "a.xmp").write_text("x")
    picked = [tmp_path / "a.cr2", tmp_path / "a.xmp", tmp_path]
    kept = expand_inputs(picked, types, recursive=False, filter_files=False)
    assert kept == [(tmp_path / "a.cr2").resolve()]


def test_expand_inputs_empty_extensions_yields_nothing(tmp_path: Path) -> None:
    """A blank extension string returns no files rather than raising."""
    (tmp_path / "a.jpg").write_text("x")
    assert expand_inputs([tmp_path], "  ", recursive=False) == []


def test_new_paths_filters_already_present() -> None:
    """Only paths not already tracked are returned, in order, de-duplicated."""
    existing = [Path("/a.jpg"), Path("/b.jpg")]
    found = [Path("/b.jpg"), Path("/c.jpg"), Path("/c.jpg"), Path("/d.jpg")]
    assert new_paths(existing, found) == [Path("/c.jpg"), Path("/d.jpg")]


def test_parse_keyword_lines_strips_and_drops_blanks() -> None:
    """One keyword per line; whitespace trimmed and empty lines removed."""
    assert parse_keyword_lines("  Bird \n\n Sky\n   \nForest") == ["Bird", "Sky", "Forest"]


def test_keywords_to_text_round_trips() -> None:
    """Rendering then parsing returns the same list."""
    keywords = ["Bird", "Sky", "Forest"]
    assert parse_keyword_lines(keywords_to_text(keywords)) == keywords


def test_keywords_to_save_merges_with_existing() -> None:
    """Without overwrite, edited keywords merge into the existing set."""
    existing = KeywordSet(subject=["Beach"], weighted=["Beach"])
    merged = keywords_to_save(existing, ["Bird"], overwrite=False)
    assert merged.subject == ["Beach", "Bird"]


def _filed(*lines: str) -> KeywordSet:
    """Return the keywords of a photo that was saved with *lines*."""
    return keywords_to_save(KeywordSet(), list(lines), overwrite=False)


@pytest.mark.parametrize("own", ["Paris<Texas<USA", "Paris<Lamar County<Texas<USA"])
def test_a_typed_hierarchy_is_written_beside_the_one_on_the_photo(own: str) -> None:
    """A wrong chain could not be corrected: the typed parents went on flat, with no path."""
    written = keywords_to_save(_filed(own), ["Paris<France<Europe"], overwrite=False)

    assert keyword_lines(written) == sorted([own, "Paris<France<Europe"])


@pytest.mark.parametrize("overwrite", [True, False])
def test_two_typed_hierarchies_of_one_keyword_are_both_written(*, overwrite: bool) -> None:
    """Only the longer of the two reached the photo, though the New column showed both."""
    typed = ["Paris<France<Europe", "Paris<Lamar County<Texas<USA"]

    assert keyword_lines(keywords_to_save(KeywordSet(), typed, overwrite=overwrite)) == typed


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


@pytest.mark.parametrize(
    ("proposed", "written"),
    [
        (["Osprey<Animal"], ["Osprey<Bird<Animal"]),
        ([], ["Osprey<Animal", "Osprey<Bird<Animal"]),
    ],
)
def test_only_a_person_adds_a_cut_copy_of_a_hierarchy_the_photo_has(
    proposed: list[str],
    written: list[str],
) -> None:
    """A depth limit cuts the vocabulary's path, which then stood beside the whole one."""
    merged = keywords_to_save(
        _filed("Osprey<Bird<Animal"),
        ["Osprey<Animal"],
        overwrite=False,
        vocabulary=Vocabulary.from_entries(["Animal|Bird|Osprey"]),
        proposed=proposed,
    )

    assert keyword_lines(merged) == written


def test_an_overwrite_keeps_what_the_lines_still_name_as_the_photo_has_it() -> None:
    """Adding one keyword lost the top level and wrote the lower-case keywords in title case."""
    existing = KeywordSet(
        subject=["Places", "USA", "Georgia", "gegenlicht", "tier", "vogel"],
        hierarchical=[
            *("Places", "Places|USA", "Places|USA|Georgia", "Places|Georgia"),
            *("tier", "tier|vogel"),
        ],
    )

    saved = keywords_to_save(existing, [*keyword_lines(existing), "sunset"], overwrite=True)

    assert saved.subject == [*existing.subject, "Sunset"]
    assert saved.hierarchical == existing.hierarchical
    assert set(saved.weighted) == set(saved.subject)
    assert saved.replace


def test_an_overwrite_still_drops_the_lines_removed_by_hand() -> None:
    """A deleted line takes its own path and levels along, and leaves what another line names."""
    existing = KeywordSet(
        subject=["Places", "USA", "Georgia", "gegenlicht"],
        hierarchical=["Places", "Places|USA", "Places|USA|Georgia", "Places|Georgia"],
        weighted=["Places", "USA", "Georgia", "gegenlicht"],
    )

    saved = keywords_to_save(existing, ["Georgia<Places"], overwrite=True)

    assert saved.subject == saved.weighted == ["Places", "Georgia"]
    assert saved.hierarchical == ["Places", "Places|Georgia"]


def test_an_overwrite_with_the_model_s_lines_writes_what_a_run_writes() -> None:
    """Lines that are not the photo's own replace its keywords whole, in the merge's spelling."""
    existing = KeywordSet(
        subject=["duck", "bird", "sea"],
        hierarchical=["bird|duck"],
        weighted=["duck", "bird", "sea"],
    )
    lines = ["Duck<Bird<Animal", "Sea"]

    saved = keywords_to_save(existing, lines, overwrite=True, proposed=lines)

    assert saved == merge_keywords(KeywordSet(), lines)


def test_keywords_to_save_overwrite_drops_existing() -> None:
    """With overwrite, the existing keywords are discarded before merging."""
    existing = KeywordSet(subject=["Beach"], weighted=["Beach"])
    merged = keywords_to_save(existing, ["Bird"], overwrite=True)
    assert merged.subject == ["Bird"]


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


def test_build_tree_groups_files_under_their_folder() -> None:
    """A single folder of files becomes one top node labelled with its absolute path."""
    forest = build_tree([Path("/photos/a.jpg"), Path("/photos/b.jpg")])
    assert len(forest) == 1
    assert forest[0].path == Path("/photos")
    # str(Path(...)) rather than a literal: Windows renders the same path with backslashes.
    assert forest[0].label == str(Path("/photos"))
    assert forest[0].files == [Path("/photos/a.jpg"), Path("/photos/b.jpg")]
    assert forest[0].folders == []


def test_build_tree_nests_subfolders_under_parent() -> None:
    """Subfolders nest under the parent folder with a relative label."""
    forest = build_tree([Path("/p/a.jpg"), Path("/p/sub/b.jpg")])
    assert len(forest) == 1
    top = forest[0]
    assert top.label == str(Path("/p"))
    assert top.files == [Path("/p/a.jpg")]
    assert [f.label for f in top.folders] == ["sub"]
    assert top.folders[0].files == [Path("/p/sub/b.jpg")]


def test_build_tree_collapses_single_child_chains() -> None:
    """A chain of single, file-less folders collapses into one labelled node."""
    forest = build_tree([Path("/p/x/y/b.jpg")])
    assert len(forest) == 1
    assert forest[0].label == str(Path("/p/x/y"))
    assert forest[0].files == [Path("/p/x/y/b.jpg")]


def test_build_tree_keeps_a_branching_single_root_together() -> None:
    """A folder whose subfolders each hold files stays one top node with both children."""
    forest = build_tree([Path("/p/a/x.jpg"), Path("/p/b/y.jpg")])
    assert len(forest) == 1
    assert forest[0].label == str(Path("/p"))
    assert sorted(f.label for f in forest[0].folders) == ["a", "b"]


def test_build_tree_splits_disjoint_roots() -> None:
    """Files under unrelated roots become separate top-level nodes (no '/' wrapper)."""
    forest = build_tree([Path("/r1/x.jpg"), Path("/r2/y.jpg")])
    assert sorted(node.label for node in forest) == [str(Path("/r1")), str(Path("/r2"))]


def test_build_tree_empty() -> None:
    """No paths yields no nodes."""
    assert build_tree([]) == []


def test_paths_under_filters_by_folder() -> None:
    """paths_under keeps only the paths beneath a folder, preserving order."""
    paths = [Path("/a/1.jpg"), Path("/b/2.jpg"), Path("/a/sub/3.jpg")]
    assert paths_under(paths, Path("/a")) == [Path("/a/1.jpg"), Path("/a/sub/3.jpg")]
    assert paths_under(paths, Path("/b")) == [Path("/b/2.jpg")]


# ---------------------------------------------------------------------------
# Navigation history
# ---------------------------------------------------------------------------


def _photo_at(name: str, folder: str = "/shoot") -> Location:
    """Build a photo location, the thing the detail pane shows."""
    return Location(path=Path(folder) / name, is_dir=False)


def _folder_at(path: str) -> Location:
    """Build a folder location, the thing the thumbnail grid shows."""
    return Location(path=Path(path), is_dir=True)


def test_history_starts_empty() -> None:
    """A fresh history has nowhere to go and nothing open."""
    history = NavigationHistory()
    assert history.current is None
    assert history.peek_back() is None
    assert history.peek_forward() is None
    assert history.back() is None
    assert history.forward() is None


def test_history_back_returns_to_the_grid_a_photo_was_opened_from() -> None:
    """The folder grid -> photo -> Back round trip, which is what the arrows are for."""
    history = NavigationHistory()
    grid = _folder_at("/shoot")
    history.visit(grid)
    history.visit(_photo_at("a.jpg"))

    assert history.peek_back() == grid
    assert history.back() == grid
    assert history.current == grid


def test_history_walks_a_trail_of_photos_both_ways() -> None:
    """Back retraces photo by photo, and Forward replays the steps it undid."""
    history = NavigationHistory()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        history.visit(_photo_at(name))

    assert history.back() == _photo_at("b.jpg")
    assert history.back() == _photo_at("a.jpg")
    assert history.back() is None  # nothing before the first photo
    assert history.forward() == _photo_at("b.jpg")
    assert history.forward() == _photo_at("c.jpg")
    assert history.forward() is None


def test_history_visiting_after_going_back_drops_the_forward_trail() -> None:
    """Browsing on from a place stepped back to ends the forward trail there."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.visit(_photo_at("b.jpg"))
    history.back()

    history.visit(_photo_at("c.jpg"))

    assert history.peek_forward() is None
    assert history.back() == _photo_at("a.jpg")


def test_history_ignores_revisiting_the_open_place() -> None:
    """Re-recording the place already shown is a no-op, so Back never lands on it twice."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.visit(_photo_at("b.jpg"))

    history.visit(_photo_at("b.jpg"))

    assert history.peek_back() == _photo_at("a.jpg")
    assert history.back() == _photo_at("a.jpg")


def test_history_leave_makes_back_return_to_the_place_just_closed() -> None:
    """Emptying the pane keeps the place in the trail, so Back reopens it."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))

    history.leave()

    assert history.current is None
    assert history.back() == _photo_at("a.jpg")


def test_history_leave_on_an_empty_pane_changes_nothing() -> None:
    """Leaving twice must not stack the same place onto the trail."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.leave()
    history.leave()

    assert history.back() == _photo_at("a.jpg")
    assert history.back() is None


def test_history_prune_forgets_places_that_left_the_list() -> None:
    """A removed photo is dropped from both trails, so Back skips over it."""
    history = NavigationHistory()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        history.visit(_photo_at(name))
    history.back()  # b.jpg open, c.jpg ahead

    history.prune(lambda location: location.path.name != "c.jpg")

    assert history.current == _photo_at("b.jpg")
    assert history.peek_forward() is None
    assert history.back() == _photo_at("a.jpg")


def test_history_prune_of_the_open_place_leaves_the_pane_empty() -> None:
    """Removing the open photo empties the pane; Back then lands on the one before it."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.visit(_photo_at("b.jpg"))

    history.prune(lambda location: location.path.name != "b.jpg")

    assert history.current is None
    assert history.back() == _photo_at("a.jpg")


def test_history_forgets_the_oldest_place_past_its_limit() -> None:
    """The trail is capped, so a long session cannot grow it without bound."""
    history = NavigationHistory(limit=2)
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        history.visit(_photo_at(name))

    assert history.back() == _photo_at("c.jpg")
    assert history.back() == _photo_at("b.jpg")
    assert history.back() is None  # a.jpg fell off the end


def test_location_crumb_names_a_photo_with_its_folder() -> None:
    """A photo's crumb carries the folder, since file names alone repeat across shoots."""
    assert location_crumb(_photo_at("DSC_0042.NEF", "/pics/Shoot 1")) == "Shoot 1 / DSC_0042.NEF"


def test_navigation_shortcuts_follow_the_platform() -> None:
    """Each platform gets its own idiom: browser keys on macOS, file manager keys elsewhere."""
    assert navigation_shortcuts("darwin") == ("Ctrl+[", "Ctrl+]", "Ctrl+Up")
    assert navigation_shortcuts("linux") == ("Alt+Left", "Alt+Right", "Alt+Up")
    assert navigation_shortcuts("win32") == ("Alt+Left", "Alt+Right", "Alt+Up")


def test_location_crumb_names_a_folder_by_itself() -> None:
    """A folder's crumb is its own name, and the full path when it has none."""
    assert location_crumb(_folder_at("/pics/Shoot 1")) == "Shoot 1"
    # A filesystem root has no name, so the crumb falls back to the path. Windows renders that
    # root as "\", hence str() rather than a "/" literal.
    root = Path("/")
    assert location_crumb(Location(path=root, is_dir=True)) == str(root)


def test_rank_vision_models_surfaces_likely_first_without_dropping_any() -> None:
    """Likely vision models sort first; every input model is still present."""
    models = ["llama3", "qwen3-vl-30b", "gpt-4o", "llava-7b"]
    ranked = rank_vision_models(models)
    assert ranked[:2] == ["qwen3-vl-30b", "llava-7b"]
    assert set(ranked) == set(models)


def test_check_results_html_marks_each_check_and_escapes_its_text() -> None:
    """A passed and a failed check each get their mark, and an error with markup stays text."""
    rendered = check_results_html(
        [
            CheckResult("ExifTool", ok=True, detail="13.10"),
            CheckResult("Model", ok=False, detail="<none> served"),
        ],
    )
    first, second = rendered.split("<br><br>")
    assert "&#10004;" in first
    assert "<b>ExifTool</b>" in first
    assert "&#10008;" in second
    assert "&lt;none&gt; served" in second


def test_check_results_html_is_empty_without_checks() -> None:
    """No checks render to nothing, rather than a stray separator."""
    assert check_results_html([]) == ""


def test_photos_for_pass_skips_permanent_failures() -> None:
    """Automatic retry pass skips photos marked with a permanent failure."""
    transient = PhotoItem(path=Path("/a.jpg"), status=FAILED, permanent_failure=False)
    permanent = PhotoItem(path=Path("/b.jpg"), status=FAILED, permanent_failure=True)
    assert photos_for_pass(RERUN_FAILED, [transient, permanent]) == [transient]


def test_batch_chain_state_runs_passes_once_and_scopes_save_targets() -> None:
    """BatchChainState drives failed -> mixed-script -> save once per batch without looping."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    a = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    b = PhotoItem(
        path=Path("/b.jpg"),
        status=READY,
        foreign_terms=["陶笛"],
        proposal=ProposalSnapshot(),
    )
    c = PhotoItem(
        path=Path("/c.jpg"),
        status=READY,
        proposal=ProposalSnapshot(),
    )  # outside this batch
    items = {str(p.path): p for p in (a, b, c)}

    chain = BatchChainState()
    chain.begin([a, b], use_cache=False)
    assert chain.batch_uses_cache is False

    # First extra pass: failed photos only.
    claimed = chain.claim_next_pass(items, wants_save=True)
    assert claimed == (RERUN_FAILED, [a])
    taken = chain.take_pending_pass(items, wants_save=True)
    assert taken == (RERUN_FAILED, [a])

    # Even if a still failed, failed pass is spent; next pass is mixed-script.
    claimed2 = chain.claim_next_pass(items, wants_save=True)
    assert claimed2 == (RERUN_MIXED_SCRIPT, [b])
    assert chain.take_pending_pass(items, wants_save=False) == (RERUN_MIXED_SCRIPT, [])

    # Both passes spent: no more extra passes.
    assert chain.next_pass(items, wants_save=True) is None

    # Chained save targets stay strictly scoped to the batch (excludes c).
    assert chain.chained_save_targets(items, wants_save=True, can_save=True) == [b]
    assert chain.chained_save_targets(items, wants_save=True, can_save=False) == []

    # Vocabulary and summary reporting reflect batch state.
    chain.record_vocabulary(mapped=2, dropped=["Tractor"])
    summary = chain.generation_summary(items)
    assert "Generation finished." in summary
    assert "Tractor" in summary


def test_batch_chain_state_skips_photos_removed_since_the_batch_began() -> None:
    """A photo taken off the list mid-chain is not retried, saved, or counted."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    kept = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    removed = PhotoItem(path=Path("/b.jpg"), status=FAILED)
    chain = BatchChainState()
    chain.begin([kept, removed], use_cache=True)
    items = {str(kept.path): kept}

    assert chain.batch_items(items) == [kept]
    assert chain.claim_next_pass(items, wants_save=True) == (RERUN_FAILED, [kept])


def test_batch_chain_state_has_no_pass_to_take_when_none_is_pending() -> None:
    """The pass timer can fire after Cancel ended the chain; there is then nothing to take."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    chain = BatchChainState()
    chain.begin([item], use_cache=True)

    assert chain.take_pending_pass({str(item.path): item}, wants_save=True) is None


def test_batch_chain_state_end_cancelled_chain_clears_the_cancel_and_the_pass() -> None:
    """After Cancel the next run starts clean: no stale flag, no pass still owed."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    items = {str(item.path): item}
    # Cancel pressed in the pause before the retry pass.
    chain = BatchChainState(
        generated_keys=[str(item.path)],
        pending_pass=RERUN_FAILED,
        chain_cancelled=True,
    )

    chain.end_cancelled_chain()

    assert chain.chain_cancelled is False
    assert chain.pending_pass is None
    assert chain.take_pending_pass(items, wants_save=True) is None


def test_provider_labels_cover_every_provider() -> None:
    """Every backend name has a display label and they are distinct."""
    assert set(PROVIDER_LABELS) == set(PROVIDER_NAMES)
    assert len(set(PROVIDER_LABELS.values())) == len(PROVIDER_NAMES)


def test_default_gui_extensions_includes_jpg_and_jpeg() -> None:
    """The broad default lists jpg and jpeg separately (matching is not variant-aware)."""
    exts = DEFAULT_GUI_EXTENSIONS.split(",")
    assert "jpg" in exts
    assert "jpeg" in exts


def test_format_existing_keywords_uses_leaf_first_chains() -> None:
    """Hierarchies render once, leaf-first with '<'; only truly flat keywords are listed apart."""
    kw = KeywordSet(
        subject=["Animal", "Bird", "Sky"],
        hierarchical=["Animal|Bird"],
    )
    text = format_existing_keywords(kw)
    assert "Bird<Animal" in text
    assert "Sky" in text.splitlines()
    # The flat copies of the chain segments are folded into the chain line, not repeated.
    assert "Animal" not in text.splitlines()
    assert format_existing_keywords(KeywordSet()) == ""


def test_format_existing_keywords_keeps_only_deepest_chain() -> None:
    """Cumulative Lightroom paths (A|B plus A|B|C) collapse into the single deepest chain."""
    kw = KeywordSet(
        subject=["Animal", "Bird", "Duck"],
        hierarchical=["Animal|Bird", "Animal|Bird|Duck"],
    )
    assert format_existing_keywords(kw) == "Duck<Bird<Animal"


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


def test_keyword_lines_sort_by_leaf() -> None:
    """Both columns sort on the rendered line, which is leaf-first, so they can be compared."""
    kw = KeywordSet(
        subject=["Zebra", "Animal", "Bird", "Duck", "Apple"],
        hierarchical=["Animal|Bird|Duck"],
    )
    assert keyword_lines(kw) == ["Apple", "Duck<Bird<Animal", "Zebra"]


def test_normalize_keyword_lines_drops_leaves_a_chain_already_covers() -> None:
    """
    A model returns each leaf twice, bare and in its chain; the field shows it once.

    The bare copies never changed what a save writes (merging expands every chain into its levels),
    so they were noise in a column meant to be read against the one beside it.
    """
    raw = [
        "Beach",
        "Ocean",
        "Sand",
        "Sun Hat",
        "Sun Hat<Headwear<Clothing",
        "Beach<Sandy Area<Outdoor Area",
        "Ocean<Water Body<Natural Feature",
    ]
    assert normalize_keyword_lines(raw) == [
        "Beach<Sandy Area<Outdoor Area",
        "Ocean<Water Body<Natural Feature",
        "Sand",
        "Sun Hat<Headwear<Clothing",
    ]


def test_normalize_keyword_lines_writes_what_the_raw_list_would_have() -> None:
    """Normalizing is a display change only: the saved keyword set has to come out the same."""
    raw = ["Beach", "Sand", "Beach<Sandy Area<Outdoor Area", "Man", "Man<Adult<People"]
    before = keywords_to_save(KeywordSet(), raw, overwrite=True)
    after = keywords_to_save(KeywordSet(), normalize_keyword_lines(raw), overwrite=True)
    assert sorted(after.subject) == sorted(before.subject)
    assert sorted(after.hierarchical) == sorted(before.hierarchical)


def test_normalize_keyword_lines_keeps_the_vocabulary_spelling() -> None:
    """The merge it runs through is the save's own, so a catalog's lower-case term is untouched."""
    vocabulary = Vocabulary.from_entries(["gegenlicht"])

    assert normalize_keyword_lines(["gegenlicht"], vocabulary=vocabulary) == ["gegenlicht"]


def test_normalize_keyword_lines_keeps_both_trees_of_the_vocabulary() -> None:
    """The model named the crane in both of its trees, and a run without the window writes both."""
    lines = ["Crane<Bird<Animal", "Crane<Machine"]
    vocabulary = Vocabulary.from_entries(lines)

    assert normalize_keyword_lines(["Crane", *lines], vocabulary=vocabulary) == lines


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


def test_hierarchy_tree_text_renders_a_guided_tree() -> None:
    """The preview folds the cumulative paths a save writes into one tree with branch guides."""
    preview = hierarchy_tree_text(_filed("Duck<Bird<Animal").hierarchical)
    assert preview == "Animal\n└─ Bird\n   └─ Duck"


def test_hierarchy_tree_text_merges_shared_roots() -> None:
    """Two chains under one root share the root line, with tree-style connectors."""
    text = hierarchy_tree_text(["Animal|Bird", "Animal|Bird|Duck", "Animal|Cat"])
    assert text == "Animal\n├─ Bird\n│  └─ Duck\n└─ Cat"


def test_chain_to_display_reverses_to_leaf_first() -> None:
    """A root-first '|' path flips to the editable field's leaf-first '<' form."""
    assert chain_to_display("Animal|Bird|Duck") == "Duck<Bird<Animal"
    assert chain_to_display("Flat") == "Flat"


def test_reveal_command_per_platform(tmp_path: Path) -> None:
    """MacOS and Windows get a reveal argv; Linux falls back to opening the folder (None)."""
    photo = tmp_path / "a.jpg"
    with patch("photo_tagger.programs.shutil.which", lambda name, **_kwargs: f"/bin/{name}"):
        assert reveal_command(photo, "darwin") == ["/bin/open", "-R", "--", str(photo)]
        assert reveal_command(photo, "win32") == ["/bin/explorer", f"/select,{photo}"]
        assert reveal_command(photo, "linux") is None


def test_reveal_command_is_none_when_the_browser_is_not_on_path(tmp_path: Path) -> None:
    """
    The browser is resolved here, so the caller opens the folder instead of failing to spawn.

    Leaving the lookup to the OS is also how the current working directory (whichever folder the
    user last opened photos from) gets searched before PATH on Windows.
    """
    with patch("photo_tagger.programs.shutil.which", return_value=None):
        assert reveal_command(tmp_path / "a.jpg", "darwin") is None


def test_reveal_label_names_the_platform_browser() -> None:
    """The context-menu label matches each platform's file browser name."""
    assert reveal_label("darwin") == "Reveal in Finder"
    assert reveal_label("win32") == "Show in Explorer"
    assert reveal_label("linux") == "Show in File Manager"


def test_file_type_label_flags_a_sidecar_without_a_look_at_the_disk(tmp_path: Path) -> None:
    """The list and the grid ask for each photo on every paint, over a network share too."""
    photo = tmp_path / "IMG_0001.CR3"
    (tmp_path / "IMG_0001.xmp").write_text("<x/>", encoding="utf-8")
    assert file_type_label(PhotoItem(path=photo)) == "cr3"
    assert file_type_label(PhotoItem(path=photo, has_sidecar=True)) == "cr3+xmp"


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


def test_file_dialog_name_filters_puts_configured_types_first() -> None:
    """The default filter is the user's configured types, sorted, deduped, and lowercased."""
    filters = file_dialog_name_filters("jpg, cr3 ,JPG")
    assert filters[0] == "Your file types (*.cr3 *.jpg)"
    assert filters[1].startswith("All known image formats (*.arw ")
    assert "JPEG (*.jpg *.jpeg)" in filters
    assert "Camera Raw (*.arw *.cr2 *.cr3 *.dng *.nef *.orf *.raf *.rw2)" in filters
    assert filters[-1] == "All files (*)"


def test_file_dialog_name_filters_without_configured_types_still_offers_known_formats() -> None:
    """With no parseable extensions, the known-format hints and 'All files' remain."""
    filters = file_dialog_name_filters("  ,, ")
    assert filters[0].startswith("All known image formats (")
    assert "PNG (*.png)" in filters
    assert filters[-1] == "All files (*)"


def test_tagged_summary_letters_and_empty_marker() -> None:
    """Present fields compress to their letters in T/D/K/C order; none becomes a dash."""
    assert tagged_summary({FIELD_KEYWORDS, FIELD_TITLE}) == "TK"
    assert tagged_summary({FIELD_COPYRIGHT, FIELD_DESCRIPTION}) == "DC"
    assert tagged_summary(set()) == "-"


def test_tagged_legend_maps_every_letter() -> None:
    """The header legend pairs each letter with its field name, in display order."""
    assert tagged_legend() == "T = title, D = description, K = keywords, C = copyright"


def test_tagged_tooltip_spells_out_the_present_letters() -> None:
    """The cell tooltip names only the fields on the file; an empty set says nothing."""
    assert tagged_tooltip({FIELD_KEYWORDS, FIELD_TITLE}) == (
        "Already on the file: T = title, K = keywords"
    )
    assert tagged_tooltip(set()) == "Already on the file: nothing"


def test_tagged_tooltip_is_fully_translated() -> None:
    """The pt_BR catalog covers the whole tooltip, field names included (regression test)."""
    activate("pt_BR")
    try:
        assert tagged_tooltip({FIELD_KEYWORDS, FIELD_TITLE}) == (
            "Já no arquivo: T = título, K = palavras-chave"
        )
        assert tagged_tooltip({FIELD_COPYRIGHT}) == "Já no arquivo: C = direitos autorais"
    finally:
        activate("en")


def test_wrap_tooltip_breaks_long_text_into_lines() -> None:
    """A long tooltip becomes several lines, none wider than the tooltip column."""
    text = "Let ExifTool save the untouched file as *_original before writing. " * 3
    wrapped = wrap_tooltip(text)
    lines = wrapped.splitlines()
    assert len(lines) > 1
    assert max(len(line) for line in lines) <= TOOLTIP_WIDTH
    assert wrapped.split() == text.split()  # only whitespace changed


def test_wrap_tooltip_leaves_short_text_and_existing_breaks_alone() -> None:
    """Text that already fits is untouched, and hand-written line breaks survive re-wrapping."""
    assert wrap_tooltip("Short enough.") == "Short enough."

    paragraphs = "First line.\n\nSecond line."
    assert wrap_tooltip(paragraphs) == paragraphs
    # Wrapping is idempotent, so a tooltip built from an already-wrapped one does not re-flow.
    once = wrap_tooltip("Wrap me. " * 20)
    assert wrap_tooltip(once) == once


def test_tooltip_translates_formats_and_wraps() -> None:
    """Tooltip() runs the message through gettext, fills placeholders, then wraps the result."""
    activate("pt_BR")
    try:
        text = tooltip(
            "Language of the app itself (menus, buttons, messages). The language of "
            "the generated metadata is set under Metadata Language.",
        )
    finally:
        activate("en")
    assert text.startswith("Idioma do próprio aplicativo")
    assert max(len(line) for line in text.splitlines()) <= TOOLTIP_WIDTH

    filled = tooltip("Already on the file: {fields}", fields="T = title")
    assert filled == "Already on the file: T = title"


def test_fields_written_reports_only_nonempty_values() -> None:
    """Empty values write nothing, so only the populated fields count as newly present."""
    written = fields_written("Duck", "", KeywordSet(subject=["Bird"]))
    assert written == {FIELD_TITLE, FIELD_KEYWORDS}
    assert fields_written(None, None, KeywordSet()) == set()


def _config_values(**overrides: object) -> GuiConfigValues:
    """Build GuiConfigValues with sensible test defaults, overridable per test."""
    base: dict[str, object] = {
        "provider_name": "lmstudio",
        "model_name": "qwen/qwen3-vl-30b",
        "api_base_url": "http://localhost:1234/v1",
        "extensions": "jpg,cr3",
        "recursive": True,
        "write_title": True,
        "write_description": True,
        "write_keywords": True,
        "preserve_keywords": True,
        "sidecar_mode": "all",
        "backup_xmp": True,
        "telemetry_enabled": True,
    }
    base.update(overrides)
    return GuiConfigValues(**base)  # type: ignore[arg-type, ty:invalid-argument-type]


def test_config_toml_text_round_trips_through_load_defaults() -> None:
    """The GUI-written TOML parses and lands on the right Defaults fields."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    text = config_toml_text(
        _config_values(
            model_name='qwen "vl" model',
            write_description=False,
            sidecar_mode="raw",
            backup_xmp=False,
            telemetry_enabled=False,
        ),
    )
    defaults = load_defaults(tomllib.loads(text))

    assert defaults.provider.model_name == 'qwen "vl" model'  # quotes survive escaping
    assert defaults.provider.api_base_url == "http://localhost:1234/v1"
    assert defaults.extensions == "jpg,cr3"
    assert defaults.recursive is True
    assert defaults.output.write_description is False
    assert defaults.output.sidecar_mode == "raw"
    assert defaults.output.backup_xmp is False
    assert defaults.telemetry.enabled is False


def test_config_writers_persist_the_end_of_run_alert_choices() -> None:
    """A fresh file and a merged one both carry the notification and its sound."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    values = _config_values(notify=True, notify_sound=True)
    for text in (config_toml_text(values), merged_config_text("[display]\n", values)):
        display = load_defaults(tomllib.loads(text)).display
        assert display.notify is True
        assert display.notify_sound is True


def test_config_writers_persist_the_pacing_plan() -> None:
    """A fresh file and a merged one both carry [pacing], which the CLI reads too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults, to_pacing_plan  # noqa: PLC0415

    values = _config_values(duty=70, battery_floor=30, work_minutes=5.0)
    for text in (config_toml_text(values), merged_config_text("[pacing]\n", values)):
        plan = to_pacing_plan(load_defaults(tomllib.loads(text)).pacing)
        assert plan.duty_percent == 70  # noqa: PLR2004 - the value under test.
        assert plan.battery_floor == 30  # noqa: PLR2004 - the value under test.
        assert plan.work_seconds == 300  # noqa: PLR2004 - five minutes, in seconds.


def test_config_writers_persist_save_after_generating() -> None:
    """A fresh file and a merged one both carry it, under the window's own [gui] table."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    values = _config_values(save_after_generating=True)
    for text in (config_toml_text(values), merged_config_text("[gui]\n", values)):
        assert tomllib.loads(text)["gui"]["save_after_generating"] is True


def test_config_writers_persist_the_repair_choice() -> None:
    """A fresh file and a merged one both carry it, into the [inference] table the CLI reads."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    values = _config_values(repair_language=True)
    for text in (config_toml_text(values), merged_config_text("[inference]\n", values)):
        assert load_defaults(tomllib.loads(text)).inference.repair_language is True


def test_config_writers_persist_the_per_field_overwrite_choices() -> None:
    """A fresh file and a merged one both carry all three keep-or-replace answers."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    values = _config_values(preserve_title=True, preserve_description=True)
    for text in (config_toml_text(values), merged_config_text("[output]\n", values)):
        output = tomllib.loads(text)["output"]
        assert output["preserve_title"] is True
        assert output["preserve_description"] is True
        assert output["preserve_keywords"] is True


def test_config_toml_text_omits_blank_url() -> None:
    """A blank base URL is left out so the provider default applies."""
    text = config_toml_text(_config_values(api_base_url=None))
    assert "api_base_url" not in text


def test_merged_config_text_preserves_comments_and_unknown_keys() -> None:
    """Merging updates only the GUI-managed keys; comments and other settings survive."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    existing = (
        "# my hand-written config\n"
        'extensions = "cr3"\n'
        "\n"
        "[provider]\n"
        'provider_name = "ollama"\n'
        '# model_name = "qwen/qwen3-vl-30b"\n'
        "\n"
        "[filter]\n"
        "skip_tagged = true\n"
        "\n"
        "[artifacts]\n"
        'summary_file = "summary.txt"  # keep me\n'
    )
    merged = merged_config_text(existing, _config_values(model_name="llava", backup_xmp=False))

    # Comments and untouched tables survive verbatim.
    assert "# my hand-written config" in merged
    assert "# keep me" in merged
    data = tomllib.loads(merged)
    assert data["filter"]["skip_tagged"] is True
    assert data["artifacts"]["summary_file"] == "summary.txt"
    # GUI-managed keys are updated in place.
    assert data["extensions"] == "jpg,cr3"
    assert data["provider"]["provider_name"] == "lmstudio"
    assert data["provider"]["model_name"] == "llava"
    assert data["output"]["sidecar_mode"] == "all"
    assert data["output"]["backup_xmp"] is False


def test_merged_config_text_drops_blank_url() -> None:
    """Clearing the URL removes the key so the provider default applies again."""
    existing = '[provider]\napi_base_url = "http://old:1234/v1"\n'
    merged = merged_config_text(existing, _config_values(api_base_url=None))
    assert "api_base_url" not in merged


@pytest.mark.parametrize(
    ("file_provider", "saved_provider", "kept"),
    [
        ('provider_name = "openai"\n', "ollama", False),
        ('provider_name = "openai"\n', "openai", True),
        # No provider in the file means the built-in one, LM Studio.
        ("", "lmstudio", True),
        ("", "ollama", False),
    ],
    ids=["changed", "same", "built-in-kept", "built-in-changed"],
)
def test_merged_config_text_keeps_the_api_key_only_for_its_own_provider(
    file_provider: str,
    saved_provider: str,
    *,
    kept: bool,
) -> None:
    """A key saved for one provider never ends up next to another: it would go to that server."""
    existing = f'[provider]\n{file_provider}api_key = "sk-test"  # mine\nretries = 1\n'
    values = _config_values(provider_name=saved_provider, api_base_url="http://nas.lan:11434/v1")

    provider = tomllib.loads(merged_config_text(existing, values))["provider"]

    assert ("api_key" in provider) is kept
    assert drops_api_key(existing, values) is not kept
    assert provider["retries"] == 1


@pytest.mark.parametrize(
    "writer",
    [
        lambda text: merged_config_text(text, _config_values()),
        lambda text: config_text_with_language(text, "pt_BR"),
        lambda text: config_text_with_output_language(text, "German"),
    ],
    ids=["settings", "ui-language", "metadata-language"],
)
def test_config_writers_refuse_a_file_that_is_not_toml(writer: Callable[[str], str]) -> None:
    """
    A hand-edited config with a syntax error is reported, not rewritten from scratch.

    tomlkit raises a ParseError, which used to escape the Qt slot that saves settings and take the
    window down with it. The window catches ConfigFileError and shows it in the usual warning.
    """
    with pytest.raises(ConfigFileError, match="not valid TOML"):
        writer("this is not toml = = =")


@pytest.mark.parametrize(
    ("existing", "writer"),
    [
        ('provider = "lmstudio"\n', lambda text: merged_config_text(text, _config_values())),
        ("inference = 5\n", lambda text: config_text_with_output_language(text, "English")),
    ],
    ids=["provider", "inference"],
)
def test_config_writers_refuse_a_key_that_is_not_a_table(
    existing: str,
    writer: Callable[[str], str],
) -> None:
    """
    A GUI-managed key that holds a scalar is left alone rather than overwritten.

    Assigning into it raised a bare TypeError (or AttributeError) out of the save slot. Refusing
    says what is wrong and keeps whatever the user meant by the key.
    """
    with pytest.raises(ConfigFileError, match="not a"):
        writer(existing)


def test_merged_config_text_saves_into_a_file_with_a_top_level_telemetry_opt_out() -> None:
    """A run honors ``telemetry = false`` as it does the table, so it must not block a save."""
    existing = "telemetry = false\nworkers = 3\n\n[output]\nwrite_title = false\n"

    parsed = tomllib.loads(merged_config_text(existing, _config_values(telemetry_enabled=False)))

    assert parsed["telemetry"] == {"enabled": False}
    assert parsed["workers"] == 3  # noqa: PLR2004 - the value in the file above
    assert parsed["output"]["write_title"] is True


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


def test_status_label_words_each_lifecycle_state() -> None:
    """The Status cell names the state; a photo not generated yet shows nothing."""
    assert status_label(PhotoItem(path=Path("/a.jpg"), status=PENDING)) == ""
    assert status_label(PhotoItem(path=Path("/a.jpg"), status=WORKING)) == "working..."
    assert status_label(PhotoItem(path=Path("/a.jpg"), status=READY)) == "ready"
    assert status_label(PhotoItem(path=Path("/a.jpg"), status=SAVED)) == "saved ✓"
    assert status_label(PhotoItem(path=Path("/a.jpg"), status=FAILED)) == "failed ✗"


def test_status_label_says_cached_and_marks_mixed_script() -> None:
    """A cache replay says so, and mixed-script text adds the mark, even with no word to follow."""
    cached = PhotoItem(path=Path("/a.jpg"), status=READY, from_cache=True)
    assert status_label(cached) == "ready (cached)"
    # Only a READY photo says cached: a saved one was written, wherever the text came from.
    assert status_label(replace(cached, status=SAVED)) == "saved ✓"
    flagged = PhotoItem(path=Path("/a.jpg"), status=READY, foreign_terms=["猫"])
    assert status_label(flagged) == f"ready {MIXED_SCRIPT_MARK}"
    assert status_label(replace(flagged, status=PENDING)) == MIXED_SCRIPT_MARK


def test_thumb_tooltip_names_the_file_then_each_badge() -> None:
    """One line per badge after the name, in badge order; no badges leaves the name alone."""
    item = PhotoItem(path=Path("/d/a.jpg"), status=SAVED)
    assert thumb_tooltip(item, []) == "a.jpg"
    assert thumb_tooltip(item, [BADGE_SAVED, BADGE_SIDECAR]) == "a.jpg\nsaved\nhas an XMP sidecar"


def test_thumb_tooltip_ends_a_failed_photo_on_its_error() -> None:
    """The reason a photo failed is the last line; a stale error on another state is not shown."""
    failed = PhotoItem(path=Path("/d/a.jpg"), status=FAILED, error="model timed out")
    assert thumb_tooltip(failed, [BADGE_FAILED]) == "a.jpg\ngeneration failed\nmodel timed out"
    assert "model timed out" not in thumb_tooltip(replace(failed, status=READY), [])
    unsaved = replace(failed, save_failed=True, error="Could not save")
    assert thumb_tooltip(unsaved, [BADGE_FAILED]) == "a.jpg\nsave failed\nCould not save"


def test_thumb_badges_lifecycle_and_info_markers() -> None:
    """One lifecycle badge at most, plus metadata and sidecar markers when they apply."""
    failed = PhotoItem(path=Path("/a.jpg"), status=FAILED, known_fields={"title"})
    assert thumb_badges(failed, has_sidecar=True) == [BADGE_FAILED, BADGE_METADATA, BADGE_SIDECAR]

    saved = PhotoItem(path=Path("/a.jpg"), status=SAVED)
    assert thumb_badges(saved, has_sidecar=False) == [BADGE_SAVED]

    ready = PhotoItem(path=Path("/a.jpg"), status=READY, proposal=ProposalSnapshot())
    assert thumb_badges(ready, has_sidecar=False) == [BADGE_UNSAVED]

    pending = PhotoItem(path=Path("/a.jpg"), known_fields=set())
    assert thumb_badges(pending, has_sidecar=False) == []

    # A notice alone is not the metadata M means, the same as for the Untagged filter. It has
    # a badge of its own.
    stamped = PhotoItem(path=Path("/a.jpg"), known_fields={FIELD_COPYRIGHT})
    assert thumb_badges(stamped, has_sidecar=False) == [BADGE_COPYRIGHT]
    both = PhotoItem(path=Path("/a.jpg"), known_fields={FIELD_TITLE, FIELD_COPYRIGHT})
    assert thumb_badges(both, has_sidecar=True) == [BADGE_METADATA, BADGE_COPYRIGHT, BADGE_SIDECAR]

    # Mixed script is informational: it marks the generated thumbnail, it does not replace
    # the lifecycle badge that says the proposal is there.
    mixed = PhotoItem(
        path=Path("/a.jpg"),
        status=READY,
        foreign_terms=["陶笛"],
        proposal=ProposalSnapshot(),
    )
    assert thumb_badges(mixed, has_sidecar=False) == [BADGE_UNSAVED, BADGE_MIXED_SCRIPT]


def test_keyword_diff_merge_marks_added_and_unchanged() -> None:
    """Without overwrite, kept keywords are unchanged and new ones are added; none removed."""
    existing = KeywordSet(subject=["Beach", "Bird"])
    written = keywords_to_save(existing, ["Bird", "Eagle"], overwrite=False)
    diff = keyword_diff(existing, written)
    assert ("Beach", UNCHANGED) in diff
    assert ("Bird", UNCHANGED) in diff
    assert ("Eagle", ADDED) in diff
    assert all(state != REMOVED for _, state in diff)


def test_keyword_diff_overwrite_marks_removed() -> None:
    """With overwrite, keywords not in the new set are marked removed."""
    existing = KeywordSet(subject=["Beach", "Bird"])
    written = keywords_to_save(existing, ["Bird", "Eagle"], overwrite=True)
    diff = keyword_diff(existing, written)
    assert ("Eagle", ADDED) in diff
    assert ("Bird", UNCHANGED) in diff
    assert ("Beach", REMOVED) in diff


@pytest.mark.parametrize("overwrite", [True, False])
def test_a_keyword_whose_accent_is_typed_apart_is_unchanged(
    overwrite: bool,  # noqa: FBT001 - a parametrized value and not a switch.
) -> None:
    """The diff says what the save does: it keeps the photo's own keyword and adds no second."""
    apart, flat = "Cafe\u0301", "cre\u0300me"
    words = ["Place", apart, flat]
    existing = KeywordSet(subject=words, hierarchical=[f"Place|{apart}"], weighted=[*words])

    written = keywords_to_save(existing, ["Café<Place", "crème"], overwrite=overwrite)

    assert written == replace(existing, replace=overwrite)
    assert keyword_diff(existing, written) == [(word, UNCHANGED) for word in words]


def test_keyword_lines_folds_a_parent_whose_accent_is_typed_apart() -> None:
    """The photo's own path and the model's longer one name the same parent, so it shows once."""
    existing = KeywordSet(
        subject=["Place", "Cafe\u0301", "Espresso"],
        hierarchical=["Place|Cafe\u0301", "Place|Café|Espresso"],
    )

    assert keyword_lines(existing) == ["Espresso<Café<Place"]


def test_keyword_diff_html_styles_each_state_and_escapes_keywords() -> None:
    """Added, removed, and kept keywords each read differently, and a keyword is never markup."""
    rendered = keyword_diff_html([("Eagle", ADDED), ("Beach", REMOVED), ("<Bird>", UNCHANGED)])
    added, removed, kept = rendered.split("<br>")
    assert added == '<span style="color:#3fb950">+&nbsp;Eagle</span>'
    assert "line-through" in removed
    assert "Beach" in removed
    assert "&lt;Bird&gt;" in kept
    assert "color:#8a8a8a" in kept


def test_keyword_diff_html_says_so_when_nothing_changes() -> None:
    """An empty diff still tells the reader something."""
    assert keyword_diff_html([]) == "(no change)"


def test_folder_node_is_constructible() -> None:
    """FolderNode is a plain dataclass usable directly in tests and rendering."""
    node = FolderNode(path=Path("/x"), label="/x", folders=[], files=[Path("/x/a.jpg")])
    assert node.label == "/x"


def test_deselect_paths_unchecks_matches_and_counts_only_changes() -> None:
    """Only listed, still-selected items flip; the count is the newly-skipped tally."""
    a, b, c = Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")
    items = {str(p): PhotoItem(path=p) for p in (a, b, c)}
    items[str(b)].selected = False  # already off: it must not count again

    changed = deselect_paths(items, [a, b])

    assert changed == 1
    assert items[str(a)].selected is False
    assert items[str(b)].selected is False
    assert items[str(c)].selected is True  # untouched


def test_keys_by_check_splits_the_list_by_checkbox() -> None:
    """Checked and unchecked photos come back as separate key lists, in list order."""
    a, b, c = Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")
    items = [PhotoItem(path=p) for p in (a, b, c)]
    items[1].selected = False

    assert keys_by_check(items, checked=True) == [str(a), str(c)]
    assert keys_by_check(items, checked=False) == [str(b)]


def test_deselect_paths_ignores_unknown_paths() -> None:
    """A path not in the list deselects nothing and counts zero."""
    a = Path("/a.jpg")
    items = {str(a): PhotoItem(path=a)}
    assert deselect_paths(items, [Path("/missing.jpg")]) == 0
    assert items[str(a)].selected is True


def _mixed_folder() -> list[PhotoItem]:
    """Build a folder's worth of photos: two DNG+JPEG pairs, everything checked."""
    names = ("IMG_0001.dng", "IMG_0001.jpg", "IMG_0002.DNG", "sunset_edit.jpg")
    return [PhotoItem(path=Path("/photos") / name) for name in names]


def test_apply_selection_check_leaves_the_rest_alone() -> None:
    """Checking a criterion touches only what it matched, and counts only real changes."""
    items = _mixed_folder()
    for item in items:
        item.selected = False

    result = apply_selection(items, lambda item: matches_extension(item, "dng"), SELECT_CHECK)

    assert result == SelectionChange(matched=2, changed=2)
    assert [item.selected for item in items] == [True, False, True, False]


def test_apply_selection_uncheck_counts_only_what_moved() -> None:
    """A photo already unchecked is matched but not counted: the tally is what changed."""
    items = _mixed_folder()
    items[0].selected = False  # already off

    result = apply_selection(items, lambda item: matches_extension(item, "dng"), SELECT_UNCHECK)

    assert result == SelectionChange(matched=2, changed=1)
    assert [item.selected for item in items] == [False, True, False, True]


def test_apply_selection_only_unchecks_everything_it_missed() -> None:
    """Check Only is the "just these" move: the matches go on, every other photo goes off."""
    items = _mixed_folder()
    # Start on the opposite footing: the RAWs are checked and the JPEGs are not.
    items[1].selected = False
    items[3].selected = False

    result = apply_selection(items, lambda item: matches_extension(item, "jpg"), SELECT_ONLY)

    assert result == SelectionChange(matched=2, changed=4)
    assert [item.selected for item in items] == [False, True, False, True]


def test_check_only_leaves_a_photo_the_scan_could_not_read_alone() -> None:
    """An unreadable photo is not known to be tagged; Check Only Untagged unchecked it anyway."""
    items = _mixed_folder()
    items[0].known_fields = set()  # read: no keywords, title, or description
    items[1].known_fields = {"keywords"}  # read: tagged
    # items[2] and items[3] stay unread (None): the scan failed on them.

    result = apply_selection(
        items,
        lambda item: photo_matches_filter(item, FILTER_UNTAGGED),
        SELECT_ONLY,
        undecided=lambda item: item.known_fields is None,
    )

    assert result == SelectionChange(matched=1, changed=1)
    assert [item.selected for item in items] == [True, False, True, True]


def test_apply_selection_reports_a_criterion_that_matched_nothing() -> None:
    """Nothing matched and nothing changed are different answers the status line tells apart."""
    items = _mixed_folder()

    result = apply_selection(items, lambda item: matches_extension(item, "cr3"), SELECT_CHECK)

    assert result == SelectionChange(matched=0, changed=0)
    assert all(item.selected for item in items)


def test_extension_counts_orders_by_count_then_name() -> None:
    """The file-type menu lists the commonest type first, ties broken alphabetically."""
    items = [*_mixed_folder(), PhotoItem(path=Path("/photos/no_extension"))]

    assert extension_counts(items) == [("dng", 2), ("jpg", 2), ("", 1)]


def test_matches_extension_ignores_case_and_a_leading_dot() -> None:
    """A .DNG is a dng, and the caller may pass the extension either way."""
    item = PhotoItem(path=Path("/photos/IMG_0002.DNG"))
    assert matches_extension(item, "dng") is True
    assert matches_extension(item, ".DNG") is True
    assert matches_extension(item, "jpg") is False


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        # No wildcard reads as "contains", which is what a name box invites.
        ("IMG", True),
        ("img_00", True),
        ("sunset", False),
        # Anything with a wildcard is matched as the glob it looks like.
        ("IMG_*.dng", True),
        ("*.jpg", False),
        ("IMG_000?.dng", True),
        # A separator in the pattern matches the whole path, so it can name a folder.
        ("/photos/*.dng", True),
        ("/other/*.dng", False),
        # Either separator spells the same folder, so a Windows habit still finds the photo.
        ("\\photos\\*.dng", True),
        ("\\other\\*.dng", False),
        # An empty pattern matches nothing, rather than every photo in the list.
        ("", False),
    ],
)
def test_matches_name_pattern(pattern: str, *, expected: bool) -> None:
    """Name patterns are case-insensitive, and plain text means "contains"."""
    item = PhotoItem(path=Path("/photos/IMG_0001.dng"))
    assert matches_name_pattern(item, pattern) is expected


@pytest.mark.parametrize(
    ("windows_path", "pattern"),
    [
        # What the Windows runners build from Path("/photos/IMG_0001.dng"), typed either way.
        (r"\photos\IMG_0001.dng", "/photos/*.dng"),
        (r"\photos\IMG_0001.dng", r"\photos\*.dng"),
        # The same for a real drive-lettered path.
        (r"C:\photos\IMG_0001.dng", "C:/photos/*.dng"),
        (r"C:\photos\IMG_0001.dng", r"C:\photos\*.dng"),
    ],
)
def test_matches_name_pattern_on_a_windows_path(windows_path: str, pattern: str) -> None:
    """
    A Windows path stringifies with backslashes, which must not decide what the pattern finds.

    Pinned with an explicit PureWindowsPath so the POSIX runners catch a regression here too, rather
    than only the Windows job.
    """
    item = PhotoItem(path=cast("Path", PureWindowsPath(windows_path)))
    assert matches_name_pattern(item, pattern) is True


@pytest.mark.parametrize("pattern", ["café", "*zürich*", "/café/"])
def test_matches_name_pattern_in_either_unicode_form(pattern: str) -> None:
    """An accent stored as a character of its own (an old Mac disk) matches the one typed."""
    path = "/photos/Café/Café Zürich 01.jpg"
    for stored, typed in (("NFD", "NFC"), ("NFC", "NFD")):
        item = PhotoItem(path=Path(unicodedata.normalize(stored, path)))
        assert matches_name_pattern(item, unicodedata.normalize(typed, pattern))


def test_search_summary_counts_what_is_hidden() -> None:
    """A filtered list says so, since the counts beside it are of the whole list."""
    assert search_summary(2, 4) == "Showing 2 of 4 photos"
    assert search_summary(0, 1) == "Showing 0 of 1 photo"


def test_photo_root_is_the_deepest_folder_every_photo_shares() -> None:
    """The flat list's top: Up stops there instead of at the drive's root."""
    assert photo_root([Path("/p/a/1.jpg"), Path("/p/b/2.jpg")]) == Path("/p")
    assert photo_root([Path("/p/a/1.jpg")]) == Path("/p/a")
    assert photo_root([]) is None
    # Two Windows drives share no folder, so each drive's photos have a root of their own.
    assert photo_root([PureWindowsPath(r"C:\p\a.jpg"), PureWindowsPath(r"D:\p\b.jpg")]) is None


def test_flat_labels_keep_plain_names_inside_one_folder() -> None:
    """With nothing to disambiguate, the flat list reads exactly like the nested one."""
    paths = [Path("/photos/a.jpg"), Path("/photos/b.jpg")]
    assert flat_labels(paths) == {paths[0]: "a.jpg", paths[1]: "b.jpg"}


def test_flat_labels_show_the_path_below_the_shared_folder() -> None:
    """Two folders holding the same filename stay told apart once the grouping is gone."""
    first, second = Path("/photos/shoot1/DSC_0042.NEF"), Path("/photos/shoot2/DSC_0042.NEF")

    labels = flat_labels([first, second])

    assert labels == {
        first: str(Path("shoot1") / "DSC_0042.NEF"),
        second: str(Path("shoot2") / "DSC_0042.NEF"),
    }


def test_flat_labels_fall_back_to_the_full_path_without_a_shared_root() -> None:
    """Paths with no common root at all (mixed absolute and relative) still label uniquely."""
    absolute, relative = Path("/photos/a.jpg"), Path("shoot/b.jpg")

    labels = flat_labels([absolute, relative])

    assert labels == {absolute: str(absolute), relative: str(relative)}


def test_flat_labels_of_an_empty_list() -> None:
    """An empty list labels nothing, rather than reaching for a common root that is not there."""
    assert flat_labels([]) == {}


def test_paths_matching_fields_all_requires_every_field() -> None:
    """match_all selects only photos that carry every required field."""
    a, b, c = Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")
    presence = {a: {"title", "description"}, b: {"keywords"}, c: {"title"}}
    # A title-and-description criterion skips a, but keeps the keyword-only b and title-only c.
    matched = paths_matching_fields(presence, {"title", "description"}, match_all=True)
    assert matched == {a}


def test_paths_matching_fields_any_requires_one_field() -> None:
    """Without match_all, having any one required field is enough (the 'any metadata' rule)."""
    a, b = Path("/a.jpg"), Path("/b.jpg")
    presence = {a: {"keywords"}, b: set()}
    matched = paths_matching_fields(
        presence,
        {"title", "description", "keywords"},
        match_all=False,
    )
    assert matched == {a}


def test_paths_matching_fields_empty_required_matches_nothing() -> None:
    """An empty required set never matches, so it cannot deselect every photo by accident."""
    presence = {Path("/a.jpg"): {"title"}}
    assert paths_matching_fields(presence, set(), match_all=True) == set()
    assert paths_matching_fields(presence, set(), match_all=False) == set()


def test_tagged_criterion_matches_carries_its_own_rule() -> None:
    """A criterion applies the same AND/OR rule wherever it ends up, menu or parked scan."""
    a, b = Path("/a.jpg"), Path("/b.jpg")
    presence = {a: {"title", "description"}, b: {"title"}}
    both = TaggedCriterion(frozenset({"title", "description"}), match_all=True, phrase="both")
    either = TaggedCriterion(frozenset({"title", "description"}), match_all=False, phrase="either")

    assert both.matches(presence) == {a}
    assert either.matches(presence) == {a, b}


def test_status_sort_rank_follows_lifecycle_order() -> None:
    """Ranks increase along the lifecycle, so a status sort is meaningful, not alphabetical."""
    ranks = [status_sort_rank(s) for s in (PENDING, WORKING, READY, SAVED, FAILED)]
    assert ranks == [0, 1, 2, 3, 4]


def test_status_sort_rank_unknown_status_sorts_last() -> None:
    """An unrecognized status ranks after every known one rather than raising."""
    assert status_sort_rank("bogus") == len(STATUS_SORT_ORDER)
    assert status_sort_rank("bogus") > status_sort_rank(FAILED)


def test_sort_photos_by_name_flips_with_direction() -> None:
    """Sorting by name is case-insensitive ascending, and descending reverses it end to end."""
    items = [PhotoItem(path=Path(f"/d/{n}")) for n in ("c.jpg", "A.jpg", "b.jpg")]
    assert [i.path.name for i in sort_photos(items, SORT_NAME, descending=False)] == [
        "A.jpg",
        "b.jpg",
        "c.jpg",
    ]
    assert [i.path.name for i in sort_photos(items, SORT_NAME, descending=True)] == [
        "c.jpg",
        "b.jpg",
        "A.jpg",
    ]


def test_sort_photos_by_status_uses_lifecycle_rank() -> None:
    """Status sorts by lifecycle rank (pending < ready < failed), not the alphabetical label."""
    a = PhotoItem(path=Path("/d/a.jpg"), status=FAILED)
    b = PhotoItem(path=Path("/d/b.jpg"), status=PENDING)
    c = PhotoItem(path=Path("/d/c.jpg"), status=READY)
    order = sort_photos([a, b, c], SORT_STATUS, descending=False)
    assert [i.path.name for i in order] == ["b.jpg", "c.jpg", "a.jpg"]


def test_sort_photos_by_type_then_name() -> None:
    """Type sorts by extension label, with the filename breaking ties within one type."""
    items = [
        PhotoItem(path=Path("/d/b.png")),
        PhotoItem(path=Path("/d/a.png")),
        PhotoItem(path=Path("/d/c.jpg")),
    ]
    order = sort_photos(items, SORT_TYPE, descending=False)
    assert [i.path.name for i in order] == ["c.jpg", "a.png", "b.png"]


def test_sort_photos_by_tagged_puts_untagged_first() -> None:
    """Tagged sorts by the compressed letters, so the '-' of an untagged photo sorts first."""
    tagged = PhotoItem(path=Path("/d/a.jpg"), known_fields={FIELD_TITLE, FIELD_KEYWORDS})
    untagged = PhotoItem(path=Path("/d/b.jpg"), known_fields=set())
    order = sort_photos([tagged, untagged], SORT_TAGGED, descending=False)
    assert [i.path.name for i in order] == ["b.jpg", "a.jpg"]


def test_photo_sort_key_is_uniformly_shaped_across_criteria() -> None:
    """Every criterion yields a same-shape string tuple, so one criterion sorts a whole list."""
    item = PhotoItem(path=Path("/d/a.jpg"), status=READY, known_fields={FIELD_TITLE})
    for criterion in (SORT_NAME, SORT_TYPE, SORT_STATUS, SORT_TAGGED):
        key = photo_sort_key(item, criterion)
        assert len(key) == 3  # noqa: PLR2004 - primary, name, full-path tiebreaks
        assert all(isinstance(part, str) for part in key)


def test_sort_choices_offer_each_sort_once_name_first() -> None:
    """The Sort by menu lists every sort once, with a label, and opens on the default."""
    criteria = [criterion for _label, criterion in SORT_CHOICES]
    assert criteria == [SORT_NAME, SORT_TYPE, SORT_STATUS, SORT_TAGGED]
    assert all(label for label, _criterion in SORT_CHOICES)


def test_filter_choices_offer_each_filter_once_all_first() -> None:
    """The Show menu lists every filter once, with its own label, and opens on All."""
    criteria = [criterion for _label, criterion in FILTER_CHOICES]
    assert criteria[0] == FILTER_ALL
    assert len(set(criteria)) == len(criteria)
    assert set(criteria) == {
        FILTER_ALL,
        FILTER_SELECTED,
        FILTER_PENDING,
        FILTER_GENERATED,
        FILTER_SAVED,
        FILTER_FAILED,
        FILTER_UNTAGGED,
        FILTER_NO_COPYRIGHT,
        FILTER_MIXED_SCRIPT,
    }
    labels = [label for label, _criterion in FILTER_CHOICES]
    assert all(labels)
    assert len(set(labels)) == len(labels)


def test_filter_photos_all_keeps_everything_in_order() -> None:
    """FILTER_ALL is a pass-through: every photo survives, order preserved."""
    items = [
        PhotoItem(path=Path("/d/a.jpg"), status=PENDING),
        PhotoItem(path=Path("/d/b.jpg"), status=SAVED),
    ]
    assert filter_photos(items, FILTER_ALL) == items


def test_filter_photos_by_status_and_selection() -> None:
    """The status and selection filters each keep only the photos in that state."""
    saved = PhotoItem(path=Path("/d/a.jpg"), status=SAVED, selected=False)
    failed = PhotoItem(path=Path("/d/b.jpg"), status=FAILED, selected=True)
    pending = PhotoItem(path=Path("/d/c.jpg"), status=PENDING, selected=True)
    items = [saved, failed, pending]
    assert filter_photos(items, FILTER_SAVED) == [saved]
    assert filter_photos(items, FILTER_FAILED) == [failed]
    assert filter_photos(items, FILTER_PENDING) == [pending]
    assert filter_photos(items, FILTER_SELECTED) == [failed, pending]


def test_filter_photos_generated_uses_has_proposal() -> None:
    """The Generated filter keys off has_proposal, not the lifecycle status."""
    generated = PhotoItem(path=Path("/d/a.jpg"), proposal=ProposalSnapshot())
    plain = PhotoItem(path=Path("/d/b.jpg"))
    assert filter_photos([generated, plain], FILTER_GENERATED) == [generated]


def test_filter_untagged_matches_only_scanned_empty() -> None:
    """Untagged keeps a scanned-but-empty photo, and never a tagged or still-unscanned one."""
    empty = PhotoItem(path=Path("/d/a.jpg"), known_fields=set())
    tagged = PhotoItem(path=Path("/d/b.jpg"), known_fields={FIELD_TITLE})
    unscanned = PhotoItem(path=Path("/d/c.jpg"), known_fields=None)
    assert filter_photos([empty, tagged, unscanned], FILTER_UNTAGGED) == [empty]


def test_filter_untagged_ignores_a_copyright_alone() -> None:
    """A camera stamps a notice on every frame, and that photo still waits for its tags."""
    stamped = PhotoItem(path=Path("/d/a.jpg"), known_fields={FIELD_COPYRIGHT})
    assert filter_photos([stamped], FILTER_UNTAGGED) == [stamped]


def test_filter_no_copyright_matches_only_scanned_photos_without_one() -> None:
    """Other tags do not count, and a photo the scan has not reached yet is left out."""
    bare = PhotoItem(path=Path("/d/a.jpg"), known_fields=set())
    titled = PhotoItem(path=Path("/d/b.jpg"), known_fields={FIELD_TITLE})
    owned = PhotoItem(path=Path("/d/c.jpg"), known_fields={FIELD_TITLE, FIELD_COPYRIGHT})
    unscanned = PhotoItem(path=Path("/d/d.jpg"), known_fields=None)
    photos = [bare, titled, owned, unscanned]
    assert filter_photos(photos, FILTER_NO_COPYRIGHT) == [bare, titled]


def test_filter_mixed_script_finds_the_photos_the_run_flagged() -> None:
    """The count in the status line has to turn into rows, which is what this filter is."""
    flagged = PhotoItem(path=Path("/d/a.jpg"), foreign_terms=["陶笛"])
    clean = PhotoItem(path=Path("/d/b.jpg"), proposal=ProposalSnapshot())
    assert filter_photos([flagged, clean], FILTER_MIXED_SCRIPT) == [flagged]


def test_photo_matches_filter_unknown_criterion_matches_all() -> None:
    """An unrecognized criterion behaves like FILTER_ALL rather than hiding every photo."""
    assert photo_matches_filter(PhotoItem(path=Path("/d/a.jpg")), "bogus") is True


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


def test_config_text_with_language_sets_and_preserves() -> None:
    """Setting a language keeps every other line (comments included) intact."""
    existing = '# my config\nextensions = "jpg"\n\n[provider]\nmodel_name = "m"\n'
    result = config_text_with_language(existing, "pt_BR")
    assert 'interface_language = "pt_BR"' in result
    assert "# my config" in result
    assert 'model_name = "m"' in result


def test_config_text_with_language_auto_removes_the_key() -> None:
    """Choosing the system default removes the pinned key instead of writing 'auto'."""
    existing = 'interface_language = "pt_BR"\nextensions = "jpg"\n'
    result = config_text_with_language(existing, "auto")
    assert "interface_language" not in result
    assert 'extensions = "jpg"' in result


def test_config_text_with_language_works_on_an_empty_file() -> None:
    """A missing config starts from empty text and still gets the key."""
    assert 'interface_language = "en"' in config_text_with_language("", "en")
    assert config_text_with_language("", "auto") == ""


def test_config_text_with_output_language_sets_and_preserves() -> None:
    """Setting a metadata language keeps comments and unrelated [inference] keys intact."""
    existing = '# my config\nextensions = "jpg"\n\n[inference]\ntemperature = 0.3\n'
    result = config_text_with_output_language(existing, "German")
    assert 'output_language = "German"' in result
    assert "# my config" in result
    assert "temperature = 0.3" in result


def test_config_text_with_output_language_default_removes_the_key() -> None:
    """Choosing English again (any casing) unpins the key but keeps the table's other keys."""
    existing = '[inference]\noutput_language = "German"\ntemperature = 0.3\n'
    result = config_text_with_output_language(existing, "english")
    assert "output_language" not in result
    assert "temperature = 0.3" in result


def test_config_text_with_output_language_drops_an_emptied_table() -> None:
    """Removing the key also removes an [inference] table that held nothing else."""
    existing = 'extensions = "jpg"\n\n[inference]\noutput_language = "German"\n'
    result = config_text_with_output_language(existing, "English")
    assert "inference" not in result
    assert 'extensions = "jpg"' in result


def test_config_text_with_output_language_works_on_an_empty_file() -> None:
    """A missing config starts from empty text; the default writes nothing at all."""
    result = config_text_with_output_language("", "Spanish")
    assert "[inference]" in result
    assert 'output_language = "Spanish"' in result
    assert config_text_with_output_language("", "English") == ""


def test_output_language_suggestions_start_with_the_default() -> None:
    """The menu builder relies on the default language leading the suggestion list."""
    from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE  # noqa: PLC0415

    assert OUTPUT_LANGUAGE_SUGGESTIONS[0] == DEFAULT_OUTPUT_LANGUAGE
    # The values reach the prompt verbatim, so the list must stay in English regardless of the
    # UI language; the GUI translates the labels at display time only.
    assert "Brazilian Portuguese" in OUTPUT_LANGUAGE_SUGGESTIONS


def test_ensure_path_dirs_prepends_missing_and_dedups() -> None:
    """Absent dirs are prepended in order; ones already on PATH are not duplicated."""
    base = os.pathsep.join(["/usr/bin", "/bin"])
    out = ensure_path_dirs(base, ["/opt/homebrew/bin", "/usr/bin"])
    assert out == os.pathsep.join(["/opt/homebrew/bin", "/usr/bin", "/bin"])


def test_ensure_path_dirs_returns_input_unchanged_when_all_present() -> None:
    """When every dir is already present, the original string is returned as-is."""
    base = os.pathsep.join(["/opt/homebrew/bin", "/usr/bin"])
    assert ensure_path_dirs(base, ["/usr/bin"]) is base


def test_ensure_path_dirs_handles_empty_path() -> None:
    """An empty starting PATH yields just the added dirs (no leading separator)."""
    assert ensure_path_dirs("", ["/opt/homebrew/bin"]) == "/opt/homebrew/bin"


def test_login_shell_path_parses_shell_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The login shell's reported PATH is split into entries, blanks dropped."""
    monkeypatch.setattr("photo_tagger.gui_state.environment.sys.platform", "darwin")
    monkeypatch.setenv("SHELL", "/bin/zsh")
    out = "/run/current-system/sw/bin:/usr/bin:"
    monkeypatch.setattr(
        "photo_tagger.gui_state.environment.subprocess.run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=out),
    )
    assert login_shell_path() == ["/run/current-system/sw/bin", "/usr/bin"]


def test_login_shell_path_empty_without_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no $SHELL there is nothing to ask, so it returns []."""
    monkeypatch.delenv("SHELL", raising=False)
    assert login_shell_path() == []


def test_login_shell_path_empty_on_shell_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell that errors or times out degrades to [] rather than raising."""
    monkeypatch.setenv("SHELL", "/bin/zsh")

    def boom(*_a: object, **_k: object) -> object:
        raise OSError

    monkeypatch.setattr("photo_tagger.gui_state.environment.subprocess.run", boom)
    assert login_shell_path() == []


def test_format_duration_switches_to_hours() -> None:
    """Below an hour it reads m:ss; past it, h:mm:ss."""
    assert format_duration(0) == "0:00"
    assert format_duration(9.7) == "0:09"
    assert format_duration(75) == "1:15"
    assert format_duration(3675) == "1:01:15"


def test_format_duration_clamps_negatives() -> None:
    """A negative duration reads 0:00 instead of counting backwards."""
    assert format_duration(-5) == "0:00"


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


def test_pacing_status_text_says_why_the_run_stopped() -> None:
    """A battery rest names the charge it waits for; a duty rest names the share it works."""
    battery = pacing_status_text("battery", 900.0, duty_percent=100, resume_percent=45)
    assert battery == "Resting up to 15:00 so the battery charges back to 45%."
    duty = pacing_status_text("duty", 257.0, duty_percent=70, resume_percent=0)
    assert duty == "Resting 4:17: this run works 70% of the time."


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


# ---------------------------------------------------------------------------
# Controlled vocabulary
# ---------------------------------------------------------------------------


def _vocabulary() -> Vocabulary:
    """Build a small catalog with one hierarchy, like a Lightroom export gives."""
    return Vocabulary.from_entries(["Animal|Bird|Osprey", "Sunset"])


def test_load_vocabulary_file_reports_an_unusable_file(tmp_path: Path) -> None:
    """Choosing the wrong file is a normal mistake, so it is a message, not an exception."""
    empty = tmp_path / "empty.txt"
    empty.write_text("# only a comment\n", encoding="utf-8")

    vocabulary, error = load_vocabulary_file(empty)

    assert vocabulary is None
    assert "no keywords" in error


def test_load_vocabulary_file_reads_a_keyword_list(tmp_path: Path) -> None:
    """A plain list of terms and paths loads the same way the CLI's --vocabulary does."""
    listing = tmp_path / "keywords.txt"
    listing.write_text("Animal|Bird|Osprey\nSunset\n", encoding="utf-8")

    vocabulary, error = load_vocabulary_file(listing)

    assert error == ""
    assert vocabulary is not None
    assert vocabulary.match("ospreys") == "Osprey"


def test_vocabulary_status_describes_each_state(tmp_path: Path) -> None:
    """The label under the picker says what is in force, including why a file was refused."""
    assert "No vocabulary" in vocabulary_status(None, None)
    assert vocabulary_status(tmp_path / "k.txt", None, "broken file") == "broken file"
    loaded = vocabulary_status(tmp_path / "k.txt", _vocabulary())
    assert "4 keywords" in loaded  # Animal, Bird, Osprey, Sunset
    assert "k.txt" in loaded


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


def test_vocabulary_summary_is_silent_when_nothing_changed() -> None:
    """A vocabulary the batch already fits has nothing to report."""
    assert vocabulary_summary(0, {}) == ""


def test_vocabulary_summary_reports_rewrites_and_rejections() -> None:
    """The summary is what tells you whether the vocabulary needs a new keyword."""
    summary = vocabulary_summary(3, {"Tractor": 4, "Barn": 1})
    assert "3 keywords rewritten" in summary
    assert "2 keywords dropped" in summary
    assert "Tractor, Barn" in summary  # most frequent first


def test_vocabulary_summary_caps_the_named_terms() -> None:
    """Naming every rejection would fill the status bar; the log keeps the full list."""
    dropped = {f"Term{index}": 10 - index for index in range(8)}
    summary = vocabulary_summary(0, dropped)
    assert "8 keywords dropped" in summary
    # Five names, then an ellipsis, which is six comma-separated pieces.
    assert summary.count(",") == _MAX_LISTED_DROPPED
    assert "..." in summary


# ---------------------------------------------------------------------------
# Shoot harmonization
# ---------------------------------------------------------------------------


def _photo(path: Path, minutes: int) -> Path:
    """Create a file whose mtime sits *minutes* into a fixed morning, for session grouping."""
    path.write_text("x")
    stamp = datetime(2026, 5, 1, 9, 0, tzinfo=UTC).timestamp() + minutes * 60
    os.utime(path, (stamp, stamp))
    return path


def test_harmonize_sessions_is_off_for_a_zero_gap(tmp_path: Path) -> None:
    """Zero minutes means every photo stands on its own, exactly as before."""
    photo = _photo(tmp_path / "a.jpg", 0)
    assert harmonize_sessions({photo: ["Osprey"]}, gap_minutes=0) == HarmonizeResult()


def test_harmonize_sessions_makes_one_shoot_agree_with_itself(tmp_path: Path) -> None:
    """Two frames of one bird stop landing in the catalog as two keywords."""
    first = _photo(tmp_path / "a.jpg", 0)
    second = _photo(tmp_path / "b.jpg", 3)
    third = _photo(tmp_path / "c.jpg", 6)

    result = harmonize_sessions(
        {first: ["Osprey"], second: ["Osprey"], third: ["Ospreys"]},
        gap_minutes=30,
    )

    assert result.sessions == 1
    # Only the odd one out changed, onto the spelling the shoot used most.
    assert result.keywords == {str(third): ["Osprey"]}


def test_harmonize_sessions_keeps_separate_shoots_apart(tmp_path: Path) -> None:
    """A shoot two hours later is a different shoot, and settles its own wording."""
    morning = _photo(tmp_path / "a.jpg", 0)
    morning_two = _photo(tmp_path / "b.jpg", 4)
    evening = _photo(tmp_path / "c.jpg", 300)

    result = harmonize_sessions(
        {morning: ["Sunrise"], morning_two: ["Sunrise"], evening: ["Sunsets"]},
        gap_minutes=60,
    )

    # The evening frame is alone in its session, so its own spelling is the majority.
    assert (result.sessions, result.keywords) == (2, {})


def test_harmonize_sessions_changes_only_the_photos_asked_for(tmp_path: Path) -> None:
    """The rest of the shoot votes, so a retried photo joins it, but keeps its own keywords."""
    first = _photo(tmp_path / "a.jpg", 0)
    second = _photo(tmp_path / "b.jpg", 3)
    retried = _photo(tmp_path / "c.jpg", 6)
    outlier = _photo(tmp_path / "d.jpg", 9)
    evening = _photo(tmp_path / "e.jpg", 300)
    keywords = {
        first: ["Osprey"],
        second: ["Osprey"],
        retried: ["Ospreys"],
        outlier: ["Ospreys"],
        evening: ["Sunset"],
    }
    keywords[_photo(tmp_path / "f.jpg", 12)] = ["Osprey"]

    result = harmonize_sessions(keywords, gap_minutes=30, only={retried})

    # The outlier would change too in a run of its own, and the evening is another shoot.
    assert (result.sessions, result.keywords) == (1, {str(retried): ["Osprey"]})


def test_harmonize_sessions_leaves_a_term_of_the_vocabulary_where_it_is(tmp_path: Path) -> None:
    """One bird in a shoot of machines went to the machines, against the user's own file."""
    bird, *machines = (_photo(tmp_path / f"{index}.jpg", index) for index in range(3))
    vocabulary = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])
    keywords = {bird: ["Crane<Bird<Animal"]}
    keywords |= {machine: ["Crane<Construction<Machine"] for machine in machines}

    result = harmonize_sessions(keywords, gap_minutes=30, user_vocabulary=vocabulary)

    assert (result.sessions, result.keywords) == (1, {})


def test_harmonize_summary_describes_each_outcome() -> None:
    """The status line has to say something useful whether or not anything moved."""
    assert "generate some photos first" in harmonize_summary(HarmonizeResult())
    assert "already agreed" in harmonize_summary(HarmonizeResult(sessions=2))
    changed = HarmonizeResult(keywords={"/a.jpg": ["Osprey"]}, sessions=3)
    summary = harmonize_summary(changed)
    assert "3 shoots" in summary
    assert "1 photo" in summary


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Watching a folder
# ---------------------------------------------------------------------------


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


def test_config_toml_text_carries_the_keyword_rules(tmp_path: Path) -> None:
    """The vocabulary, the session gap, and undo logging are run settings, so they persist."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    listing = tmp_path / "keywords.txt"
    text = config_toml_text(
        _config_values(
            vocabulary=listing,
            vocabulary_strict=True,
            session_gap_minutes=45.0,
            undo_log=False,
        ),
    )
    defaults = load_defaults(tomllib.loads(text))

    assert (
        defaults.output.vocabulary,
        defaults.output.vocabulary_strict,
        defaults.output.session_gap_minutes,
        defaults.artifacts.undo_log,
    ) == (listing, True, 45.0, False)


def test_config_toml_text_omits_an_unset_vocabulary() -> None:
    """No vocabulary chosen writes no key, so the CLI does not try to open a blank path."""
    assert "vocabulary = " not in config_toml_text(_config_values())


def test_merged_config_text_drops_a_cleared_vocabulary(tmp_path: Path) -> None:
    """Clearing the vocabulary in the window removes it from the config file too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    existing = '[output]\nvocabulary = "old.txt"\nvocabulary_strict = true\n'
    kept = merged_config_text(existing, _config_values(vocabulary=tmp_path / "new.txt"))
    assert tomllib.loads(kept)["output"]["vocabulary"] == str(tmp_path / "new.txt")

    cleared = merged_config_text(existing, _config_values())
    assert "vocabulary" not in tomllib.loads(cleared)["output"]


def test_harmonize_sessions_skips_a_shoot_with_nothing_generated(tmp_path: Path) -> None:
    """A shoot whose photos carry no keywords has nothing to agree on, and is left alone."""
    photo = _photo(tmp_path / "a.jpg", 0)

    result = harmonize_sessions({photo: []}, gap_minutes=30)

    assert (result.sessions, result.keywords) == (1, {})


def test_keywords_to_save_keeps_the_vocabulary_spelling_verbatim() -> None:
    """A catalog that writes its keywords in lower case means it, merge step or not."""
    vocabulary = Vocabulary.from_entries(["gegenlicht"])

    written = keywords_to_save(
        KeywordSet(),
        ["gegenlicht"],
        overwrite=False,
        vocabulary=vocabulary,
    )

    assert written.subject == ["gegenlicht"]
    # Without the vocabulary there is nobody to defer to, so the merge step capitalizes as before.
    assert keywords_to_save(KeywordSet(), ["gegenlicht"], overwrite=False).subject == ["Gegenlicht"]


def test_keywords_to_save_keeps_a_synonym_that_a_person_typed() -> None:
    """The snap maps what the model says; a line typed by hand was saved as another word."""
    vocabulary = Vocabulary.from_entries(["Animal|Bird|Osprey {Sea Hawk}"])

    written = keywords_to_save(KeywordSet(), ["Sea Hawk"], overwrite=False, vocabulary=vocabulary)

    assert written.subject == ["Sea Hawk"]


def test_build_save_job_writes_the_declared_spelling() -> None:
    """The save toggles carry the vocabulary through to what ExifTool is handed."""
    vocabulary = Vocabulary.from_entries(["gegenlicht"])
    item = PhotoItem(path=Path("/a.jpg"), keywords=["gegenlicht"])

    job = build_save_job(item, SaveOptions(vocabulary=vocabulary))

    assert job.keywords.subject == ["gegenlicht"]


def test_keyword_previews_show_what_the_save_will_write() -> None:
    """The diff and the tree must not promise a spelling the save then changes."""
    vocabulary = Vocabulary.from_entries(["landschaft|gegenlicht"])
    edited = ["gegenlicht<landschaft"]

    written = keywords_to_save(KeywordSet(), edited, overwrite=False, vocabulary=vocabulary)

    diff = keyword_diff(KeywordSet(), written)
    assert [keyword for keyword, _state in diff] == ["landschaft", "gegenlicht"]
    assert hierarchy_tree_text(written.hierarchical) == "landschaft\n└─ gegenlicht"


def test_report_row_uses_the_declared_spelling(tmp_path: Path) -> None:
    """The CSV reports what a save writes, so it follows the vocabulary too."""
    vocabulary = Vocabulary.from_entries(["gegenlicht"])
    item = PhotoItem(path=tmp_path / "a.jpg", keywords=["gegenlicht"], proposal=ProposalSnapshot())

    row = photo_item_to_report_row(item, SaveOptions(vocabulary=vocabulary))

    assert row.keywords == ["gegenlicht"]


def test_fit_zoom_scales_a_large_photo_down_to_the_viewport() -> None:
    """The tighter of the two axes decides, so the whole photo lands inside the window."""
    half = 0.5
    assert fit_zoom((4000, 3000), (2000, 2000)) == half
    assert fit_zoom((3000, 4000), (2000, 2000)) == half


def test_fit_zoom_never_upscales_a_small_photo() -> None:
    """A photo smaller than the window shows at its own size rather than blurred up to fill it."""
    assert fit_zoom((320, 240), (2000, 2000)) == 1.0


def test_fit_zoom_falls_back_on_a_degenerate_size() -> None:
    """A failed decode or a window without a layout yet reads as 1:1, not a division by zero."""
    assert fit_zoom((0, 0), (800, 600)) == 1.0
    assert fit_zoom((800, 600), (0, 0)) == 1.0


def test_step_zoom_moves_one_notch_each_way() -> None:
    """A notch in and a notch out are inverses, so the zoom returns to where it started."""
    assert step_zoom(1.0, 1) == ZOOM_STEP
    assert step_zoom(1.0, -1) == pytest.approx(1 / ZOOM_STEP)
    assert step_zoom(step_zoom(1.0, 1), -1) == pytest.approx(1.0)
    assert step_zoom(step_zoom(1.0, 0.5), 0.5) == pytest.approx(ZOOM_STEP)
    assert step_zoom(1.0, 0) == 1.0


def test_clamp_zoom_holds_the_range() -> None:
    """Any factor asked for lands inside the limits, however long a zoom key is held."""
    assert clamp_zoom(0.0, (400, 300)) == MIN_ZOOM
    assert clamp_zoom(1000.0, (400, 300)) == MAX_ZOOM
    assert clamp_zoom(1.0, (400, 300)) == 1.0


def test_clamp_zoom_caps_the_pixels_of_a_large_picture() -> None:
    """At 8:1 the picture of a 3200 px decode took 1.6 GB of memory."""
    width, height = 3200, 2400
    zoom = clamp_zoom(MAX_ZOOM, (width, height))
    assert 1.0 < zoom < MAX_ZOOM
    assert width * zoom * height * zoom == pytest.approx(MAX_ZOOMED_PIXELS)


def test_zoom_label_reads_as_a_percentage() -> None:
    """The toolbar shows whole percent, rounded."""
    assert zoom_label(1.0) == "100%"
    assert zoom_label(0.336) == "34%"
    assert zoom_label(8.0) == "800%"


def test_anchored_scroll_keeps_the_viewport_centered() -> None:
    """Zooming in doubles the offset of what was centered, plus half a viewport of new image."""
    assert anchored_scroll(100, 400, 2.0) == 400  # noqa: PLR2004 - 2*100 + 1*400/2
    # Unchanged zoom must not move the view at all.
    assert anchored_scroll(137, 400, 1.0) == 137  # noqa: PLR2004 - the same scroll position


def test_anchored_scroll_clamps_below_zero() -> None:
    """Zooming out far enough asks for a negative offset; a scrollbar has no such position."""
    assert anchored_scroll(0, 400, 0.25) == 0


# ---------------------------------------------------------------------------
# Copyright and credit
# ---------------------------------------------------------------------------


_NOTICE = "Copyright (c) {year} {artist}"


def _taken(year: int) -> FieldSources:
    """Return what a photo taken in *year* carries in the file itself, with nothing else on it."""
    return FieldSources(image={"EXIF:DateTimeOriginal": f"{year}:05:04 10:00:00"})


_EMBEDDED = WriteTarget(path=Path("/a.jpg"), use_sidecar=False, existed=True)
_SIDECAR = WriteTarget(path=Path("/a.xmp"), use_sidecar=True, existed=False)


def _copyright_options(**kwargs: object) -> SaveOptions:
    """Return a SaveOptions carrying a usable copyright block."""
    fields, error = build_copyright_fields(
        artist="Ada Lovelace",
        notice=_NOTICE,
        rights="",
        marked=True,
        **kwargs,  # type: ignore[arg-type, ty:invalid-argument-type]
    )
    assert error == ""
    return SaveOptions(extra_fields=fields)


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


def test_build_copyright_fields_reports_a_template_it_cannot_fill() -> None:
    """The dialog gets the reason as text, rather than an exception out of a Qt slot."""
    fields, error = build_copyright_fields(
        artist="",
        notice="Copyright (c) {year} {shot_at}",
        rights="",
        marked=None,
    )
    assert fields is None
    assert "{shot_at}" in error


def test_build_copyright_fields_carries_the_preserve_choice() -> None:
    """The dialog's checkbox decides whether a save replaces what a photo has."""
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="",
        rights="",
        marked=None,
        preserve=False,
    )
    assert fields is not None
    assert not fields.preserve


def test_build_copyright_fields_trims_what_was_typed() -> None:
    """Stray spaces around a name are not part of the credit."""
    fields, error = build_copyright_fields(
        artist="  Ada Lovelace  ",
        notice="",
        rights="",
        marked=None,
    )
    assert error == ""
    assert fields is not None
    assert fields.resolve({})["EXIF:Artist"] == "Ada Lovelace"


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


def test_build_copyright_fields_keeps_config_only_assignments() -> None:
    """set_tags has no dialog row, so the window carries it through from the config file."""
    options = _copyright_options(assignments=["XMP-xmpRights:WebStatement=https://x.test/terms"])
    assert options.extra_fields is not None
    resolved = options.extra_fields.resolve({})
    assert resolved["XMP-xmpRights:WebStatement"] == "https://x.test/terms"


def test_copyright_summary_lists_every_tag_for_a_real_year() -> None:
    """The preview is what tells the user their {year} template came out right."""
    options = _copyright_options()
    summary = copyright_summary(options.extra_fields, 2019)
    assert "2019" in summary
    assert "EXIF:Copyright = Copyright (c) 2019 Ada Lovelace" in summary
    assert "XMP-xmpRights:Marked = True" in summary


def test_planned_copyright_shows_the_xmp_wording_for_the_photo() -> None:
    """The detail pane compares this with the file's notice, which is read XMP first."""
    fields = ExtraFields(notice="(c) {year} Ada", rights="© {year} Ada")
    assert planned_copyright(fields, _taken(2019), _EMBEDDED) == "© 2019 Ada"
    assert (
        planned_copyright(ExtraFields(notice="(c) {year} Ada"), _taken(2019), _EMBEDDED)
        == "(c) 2019 Ada"
    )


def test_planned_copyright_is_none_without_a_notice() -> None:
    """No settings, or a name alone, put no notice on the photo."""
    assert planned_copyright(None, _taken(2019), _EMBEDDED) is None
    assert planned_copyright(ExtraFields(), _taken(2019), _EMBEDDED) is None
    assert planned_copyright(ExtraFields(artist="Ada Lovelace"), _taken(2019), _EMBEDDED) is None


def test_keeps_copyright_when_the_photo_has_a_notice_and_preserve_is_on() -> None:
    """The detail pane says the notice stays, instead of showing one that is never written."""
    fields = ExtraFields(notice="(c) {year} Ada")
    has_one = FieldSources(image={"XMP:Rights": "(c) 2011 Grace"})
    assert keeps_copyright(fields, has_one, _EMBEDDED)
    assert planned_copyright(fields, has_one, _EMBEDDED) is None
    assert keeps_copyright(ExtraFields(marked=True), has_one, _EMBEDDED)
    assert not keeps_copyright(fields, FieldSources(), _EMBEDDED)
    assert not keeps_copyright(ExtraFields(notice="(c)", preserve=False), has_one, _EMBEDDED)
    assert not keeps_copyright(ExtraFields(artist="Ada"), has_one, _EMBEDDED)
    assert not keeps_copyright(None, has_one, _EMBEDDED)


def test_keeps_copyright_checks_the_photo_for_a_sidecar_save_unless_opted_out() -> None:
    """By default sidecar saves also preserve embedded photo notices; setting off checks sidecar."""
    fields = ExtraFields(notice="(c) {year} Ada")
    sidecar_only = ExtraFields(notice="(c) {year} Ada", preserve_from_photo=False)
    in_photo = FieldSources(image={"XMP:Rights": "(c) 2011 Grace"})
    in_sidecar = FieldSources(sidecar={"XMP:Rights": "(c) 2011 Grace"})
    assert keeps_copyright(fields, in_photo, _SIDECAR)
    assert not keeps_copyright(sidecar_only, in_photo, _SIDECAR)
    assert not keeps_copyright(fields, in_sidecar, _EMBEDDED)
    assert keeps_copyright(fields, in_sidecar, _SIDECAR)
    assert keeps_copyright(sidecar_only, in_sidecar, _SIDECAR)


def test_capture_year_reads_the_first_usable_date() -> None:
    """The preview year follows the same chain as {year}, and nothing else."""
    shot_in = 2011
    values = {"EXIF:DateTimeOriginal": "0000:00:00", "IPTC:DateCreated": str(shot_in)}
    assert capture_year(FieldSources(sidecar=values)) == shot_in
    assert capture_year(FieldSources(image={"File:FileModifyDate": "2025:01:01"})) is None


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


def test_field_tags_to_read_covers_the_defaults_and_the_templates() -> None:
    """The load reads what the default chains need, and what a custom template names."""
    tags = field_tags_to_read(ExtraFields(notice="{EXIF:Model}"))
    assert "EXIF:DateTimeOriginal" in tags
    assert "XMP:Rights" in tags
    assert "EXIF:Model" in tags
    assert field_tags_to_read(None) == field_tags_to_read(ExtraFields())


def test_copyright_summary_says_when_nothing_is_written() -> None:
    """An empty dialog explains itself instead of showing an empty preview."""
    assert "Nothing is written" in copyright_summary(None, 2025)
    assert "Nothing is written" in copyright_summary(ExtraFields(), 2025)


def test_config_toml_text_writes_the_copyright_table() -> None:
    """Save Settings as Defaults hands the CLI the same [copyright] block it reads."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = config_toml_text(
        _config_values(
            artist="Ada Lovelace",
            copyright_notice=_NOTICE,
            rights="© {year} {artist}",
            marked=True,
        ),
    )
    parsed = tomllib.loads(text)
    assert parsed["copyright"] == {
        "artist": "Ada Lovelace",
        "copyright_notice": _NOTICE,
        "rights": "© {year} {artist}",
        "marked": True,
    }


def test_config_toml_text_leaves_out_a_rights_flag_nobody_picked() -> None:
    """A credit on its own writes no Marked key, so the photo keeps whatever it says."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = config_toml_text(_config_values(artist="Ada Lovelace"))
    assert tomllib.loads(text)["copyright"] == {"artist": "Ada Lovelace"}


def test_config_toml_text_omits_an_unused_copyright_table() -> None:
    """A user who never opened the dialog gets no empty table in their config."""
    assert "[copyright]" not in config_toml_text(_config_values())


def test_merged_config_text_updates_and_clears_copyright_keys() -> None:
    """Emptying a field removes its key, so the CLI stops writing it too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = merged_config_text(
        '[copyright]\nartist = "Old Name"\ncopyright_notice = "(c) old"\nmarked = true\n',
        _config_values(artist="Ada Lovelace", marked=False),
    )
    parsed = tomllib.loads(text)
    assert parsed["copyright"] == {"artist": "Ada Lovelace", "marked": False}


def test_config_text_writes_preserve_copyright_only_when_it_is_off() -> None:
    """Keeping is the default, so only the choice to replace takes a line, and a merge clears it."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = config_toml_text(_config_values(preserve_copyright=False))
    assert tomllib.loads(text)["copyright"] == {"preserve_copyright": False}
    merged = merged_config_text(text, _config_values(artist="Ada"))
    assert tomllib.loads(merged)["copyright"] == {"artist": "Ada"}
    fresh = merged_config_text("", _config_values(preserve_copyright=False))
    assert tomllib.loads(fresh)["copyright"] == {"preserve_copyright": False}


def test_config_text_writes_preserve_copyright_from_photo_only_when_it_is_off() -> None:
    """The GUI saves the opt-out as one line, and turning it back on removes the line."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    off = _config_values(preserve_copyright_from_photo=False)
    text = config_toml_text(off)
    assert tomllib.loads(text)["copyright"] == {"preserve_copyright_from_photo": False}
    fresh = merged_config_text("", off)
    assert tomllib.loads(fresh)["copyright"] == {"preserve_copyright_from_photo": False}
    back_on = merged_config_text(text, _config_values())
    assert "copyright" not in tomllib.loads(back_on)


def test_merged_config_text_drops_a_copyright_table_left_empty() -> None:
    """Clearing every field removes the table rather than leaving a hollow one behind."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = merged_config_text('[copyright]\nartist = "Old Name"\n', _config_values())
    assert "copyright" not in tomllib.loads(text)


def test_merged_config_text_clears_copyright_keys_under_output() -> None:
    """A run reads them from [output] too, so an emptied field must not leave them there."""
    existing = (
        "[output]\n"
        'artist = "Old Name"\n'
        'copyright_notice = "(c) Old"\n'
        'rights = "Old"\n'
        "marked = true\n"
        "preserve_copyright = false\n"
        "preserve_copyright_from_photo = false\n"
        'set_tags = ["XMP-dc:Source=Scan"]\n'
    )

    cleared = load_defaults(tomllib.loads(merged_config_text(existing, _config_values()))).output

    assert (cleared.artist, cleared.copyright_notice, cleared.rights) == (None, None, None)
    assert cleared.marked is None
    assert cleared.preserve_copyright is True
    assert cleared.preserve_copyright_from_photo is True
    # No dialog shows this one, so a save has no say in it.
    assert cleared.set_tags == ["XMP-dc:Source=Scan"]


def test_merged_config_text_moves_copyright_keys_out_of_output() -> None:
    """What the dialog still shows is kept, in the one table that it saves to."""
    existing = '[output]\nartist = "Ada"\npreserve_copyright = false\n'
    values = _config_values(artist="Ada", preserve_copyright=False)

    parsed = tomllib.loads(merged_config_text(existing, values))

    assert parsed["copyright"] == {"artist": "Ada", "preserve_copyright": False}
    assert "artist" not in parsed["output"]


def test_merged_config_text_leaves_a_file_without_copyright_alone() -> None:
    """A config that never mentioned copyright does not grow an empty table on save."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = merged_config_text("[provider]\nmodel_name = 'm'\n", _config_values())
    assert "copyright" not in tomllib.loads(text)


def test_ascii_warning_flags_a_notice_exif_cannot_promise() -> None:
    """A © in the notice rides in a field EXIF types as ASCII, and the preview says so."""
    fields, _error = build_copyright_fields(
        artist="José",
        notice="Copyright © {year} {artist}",
        rights="",
        marked=None,
    )
    warning = ascii_warning(fields, 2025)
    assert "EXIF:Artist, EXIF:Copyright" in warning
    assert "Exif 3.0" in warning
    # The tag list itself stays a plain list of what gets written.
    assert "Exif 3.0" not in copyright_summary(fields, 2025)


def test_ascii_warning_stays_quiet_for_a_plain_notice() -> None:
    """A © in XMP alone is correct there, so nothing is flagged."""
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="Copyright (c) {year} {artist}",
        rights="© {year} {artist}",
        marked=None,
    )
    assert "Exif 3.0" not in copyright_summary(fields, 2025)


def test_config_writers_persist_the_write_copyright_toggle() -> None:
    """Save Settings as Defaults carries the toggle, so CLI runs skip the block too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    values = _config_values(write_copyright=False)
    assert tomllib.loads(config_toml_text(values))["output"]["write_copyright"] is False
    merged = merged_config_text("[output]\nwrite_title = true\n", values)
    assert tomllib.loads(merged)["output"]["write_copyright"] is False


_BOTH_REASONS = 2  # one line for the duty cycle, one for the battery


def test_pacing_summary_describes_a_plan_that_never_rests() -> None:
    """With nothing asked for, the summary says the run does not stop."""
    assert pacing_summary(PacingPlan()) == "Left as it is, a run works flat out."


def test_pacing_summary_turns_a_duty_cycle_into_minutes() -> None:
    """A percentage does not say how long a run stops for, so the summary works it out."""
    summary = pacing_summary(PacingPlan(duty_percent=90, work_seconds=600))
    assert summary == (
        "Works 90% of the time: about 1 minute of rest after every 10 minutes of work."
    )


def test_pacing_summary_reports_a_rest_too_short_to_matter() -> None:
    """A duty cycle set close to 100 earns seconds, and saying so is the point."""
    summary = pacing_summary(PacingPlan(duty_percent=99, work_seconds=600))
    assert "about 6 seconds of rest" in summary


def test_pacing_summary_describes_the_battery_floor() -> None:
    """The battery half names the charge it waits for and the cap on the wait."""
    plan = PacingPlan(battery_floor=30, battery_resume=60, max_pause_seconds=900)
    assert pacing_summary(plan) == (
        "Whenever the battery falls to 30%, rests until it is back to 60%, for at most 15 minutes."
    )


def test_pacing_summary_covers_both_reasons_at_once() -> None:
    """A plan that rests for both reasons describes both, one per line."""
    plan = PacingPlan(duty_percent=70, battery_floor=30, work_seconds=600)
    lines = pacing_summary(plan).split("\n")
    assert len(lines) == _BOTH_REASONS
    assert lines[0].startswith("Works 70% of the time")
    assert lines[1].startswith("Whenever the battery falls to 30%")


def test_pacing_summary_flags_a_floor_near_full() -> None:
    """A floor up in the nineties is kept and flagged, since it rests after nearly every window."""
    summary = pacing_summary(PacingPlan(battery_floor=95))
    assert "falls to 95%" in summary
    assert summary.splitlines()[-1].startswith(MIXED_SCRIPT_MARK)


def test_pacing_summary_leaves_an_ordinary_floor_unflagged() -> None:
    """A floor anyone would use carries no warning at all."""
    assert MIXED_SCRIPT_MARK not in pacing_summary(PacingPlan(battery_floor=30))


# --- telemetry toggle ----------------------------------------------------------------------------


def test_telemetry_toggle_note_explains_what_the_environment_decided() -> None:
    """The toggle only carries a note when an environment variable, not the box, decides."""
    assert "DO_NOT_TRACK" in telemetry_toggle_note(
        telemetry.CONSENT_DO_NOT_TRACK,
        do_not_track=True,
    )
    assert "PHOTO_TAGGER_NO_TELEMETRY" in telemetry_toggle_note(
        telemetry.CONSENT_ENV_OPT_OUT,
        do_not_track=False,
    )
    assert "turned this on here" in telemetry_toggle_note(
        telemetry.CONSENT_GUI_OPT_IN,
        do_not_track=True,
    )
    assert "PHOTO_TAGGER_TELEMETRY=1" in telemetry_toggle_note(
        telemetry.CONSENT_ENV_OPT_IN,
        do_not_track=True,
    )


@pytest.mark.parametrize(
    "reason",
    [
        telemetry.CONSENT_DEFAULT,
        telemetry.CONSENT_SETTING_OFF,
        telemetry.CONSENT_GUI_OPT_IN,
        telemetry.CONSENT_ENV_OPT_IN,
    ],
)
def test_telemetry_toggle_note_stays_quiet_without_do_not_track(reason: str) -> None:
    """With DO_NOT_TRACK unset, an opt-in overrules nothing, so there is nothing to explain."""
    assert telemetry_toggle_note(reason, do_not_track=False) == ""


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
    assert (item.status, item.save_failed) == ((SAVED, False) if ok else (FAILED, True))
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


def test_config_toml_text_escapes_newlines_and_quotes() -> None:
    """Newlines and quotes in artist/notice fields still produce valid TOML."""
    import tomllib  # noqa: PLC0415

    text = config_toml_text(
        _config_values(
            artist='Ada "L"\nSecond line',
            copyright_notice="© {year}\t{artist}",
        ),
    )
    parsed = tomllib.loads(text)
    assert parsed["copyright"]["artist"] == 'Ada "L"\nSecond line'
    assert parsed["copyright"]["copyright_notice"] == "© {year}\t{artist}"


def test_login_shell_path_handles_banners_windows_and_fish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Banner lines are stripped via markers, non-zero exits and win32 return []."""
    monkeypatch.setattr("photo_tagger.gui_state.environment.sys.platform", "darwin")
    monkeypatch.setenv("SHELL", "/opt/homebrew/bin/fish")
    captured: list[list[str]] = []

    def fake_run(argv: list[str], **_k: object) -> SimpleNamespace:
        captured.append(argv)
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "Welcome to fish!\n"
                "__PHOTO_TAGGER_PATH_START__/opt/homebrew/bin:/usr/bin__PHOTO_TAGGER_PATH_END__\n"
                "bye\n"
            ),
        )

    monkeypatch.setattr("photo_tagger.gui_state.environment.subprocess.run", fake_run)
    assert login_shell_path() == ["/opt/homebrew/bin", "/usr/bin"]
    assert "string join" in captured[0][-1]

    monkeypatch.setattr(
        "photo_tagger.gui_state.environment.subprocess.run",
        lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="/usr/bin"),
    )
    assert login_shell_path() == []

    monkeypatch.setattr("photo_tagger.gui_state.environment.sys.platform", "win32")
    assert login_shell_path() == []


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


def _ready(path: str) -> PhotoItem:
    """Return a generated photo that waits to be saved."""
    return PhotoItem(path=Path(path), status=READY, title="T", proposal=ProposalSnapshot())


def test_a_finished_chain_leaves_nothing_for_a_later_save_to_write() -> None:
    """
    The batch is forgotten when its chain ends.

    A manual save ends through the same path. With the old batch kept, turning Save After Generating
    on and then saving a few photos wrote the rest of the batch too, the unchecked ones included.
    """
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    items = {str(item.path): item for item in (_ready("/a.jpg"), _ready("/b.jpg"))}
    chain = BatchChainState()
    chain.begin(items.values(), use_cache=True, autosave=False)
    chain.finish()
    targets = chain.chained_save_targets(items, wants_save=True, can_save=True)
    assert targets == []


def test_a_cancelled_chain_forgets_its_batch_too() -> None:
    """Cancel between the steps ends the batch, so no later save picks its photos up."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    items = {"/a.jpg": _ready("/a.jpg")}
    chain = BatchChainState()
    chain.begin(items.values(), use_cache=True, autosave=True)
    chain.end_cancelled_chain()
    assert chain.batch_items(items) == []
    assert not chain.wants_save(setting_on=True)


@pytest.mark.parametrize(
    ("autosave", "by_watch", "setting_on", "expected"),
    [
        (
            False,
            False,
            True,
            False,
        ),  # a manual run while a saving watch is active, or turned on later
        (True, False, True, True),  # Save After Generating, still on
        (True, False, False, False),  # ... turned off during the chain
        (True, True, False, True),  # a watch batch keeps its save when the watch stops
    ],
)
def test_the_save_a_batch_owes_is_decided_when_it_begins(
    *,
    autosave: bool,
    by_watch: bool,
    setting_on: bool,
    expected: bool,
) -> None:
    """
    Read live, a watch that saves made a manual Generate save without review.

    Stopping the watch mid-batch then dropped the save its own batch was owed.
    """
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    chain = BatchChainState()
    chain.begin([], use_cache=True, autosave=autosave, autosave_by_watch=by_watch)
    assert chain.wants_save(setting_on=setting_on) is expected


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


def test_url_carries_credentials_finds_a_user_or_password() -> None:
    """Saving such a URL puts the password in the config file, so the window says so."""
    from photo_tagger.gui_state.connection import url_carries_credentials  # noqa: PLC0415

    assert url_carries_credentials("https://user:secret@gw.example/v1")
    assert url_carries_credentials("https://user@gw.example/v1")
    assert not url_carries_credentials("https://gw.example/v1")
    assert not url_carries_credentials(None)
    assert not url_carries_credentials("http://[::1")
    # A gateway's key in the query is as much a secret; an ordinary parameter is not.
    assert url_carries_credentials("https://gw.example/v1?api-key=sk-123")
    assert url_carries_credentials("https://gw.example/v1?access_token=abc")
    assert not url_carries_credentials("https://gw.example/v1?api-version=2024-01-01")
    assert not url_carries_credentials("https://gw.example/v1?key=")


def test_a_photo_an_undo_changed_under_a_hand_edit_counts_as_unsaved() -> None:
    """Until it is read again, the window holds the only copy of that edit; close must ask."""
    from photo_tagger.gui_state.items import note_edits_against_file, unsaved_count  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand", compare_on_load=True)
    assert unsaved_count([item]) == 1
    note_edits_against_file(item, title="Typed by hand", description="", keywords=[])
    assert unsaved_count([item]) == 0  # read again: the file holds it after all


def test_a_hand_edit_marks_the_photo_and_a_save_clears_it() -> None:
    """Close asked only about proposals; edits on a photo never generated were lost silently."""
    from photo_tagger.gui_state.items import commit_edits, unsaved_count  # noqa: PLC0415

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
    from photo_tagger.gui_state.items import apply_harmonized  # noqa: PLC0415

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


def test_saving_settings_keeps_a_portable_vocabulary_path(tmp_path: Path) -> None:
    """A saved "~/keywords.txt" was rewritten as this machine's absolute path."""
    from photo_tagger.gui_state.settings_file import merged_config_text  # noqa: PLC0415

    values = _config_values(vocabulary=Path("~/keywords.txt").expanduser())
    existing = '[output]\nvocabulary = "~/keywords.txt"\n'
    text = merged_config_text(existing, values, config_folder=tmp_path)
    assert 'vocabulary = "~/keywords.txt"' in text


def test_a_save_that_finishes_after_a_newer_edit_leaves_it_unsaved() -> None:
    """A batch save wrote the old title, then cleared the flag of the title typed meanwhile."""
    from photo_tagger.gui_state.items import commit_edits, unsaved_count  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), title="Old", status=READY, proposal=ProposalSnapshot())
    job = build_save_job(item, SaveOptions())
    commit_edits(item, title="New", description="", keywords=[], hint="")

    apply_write_result(item, job, ok=True)

    assert unsaved_count([item]) == 1


def test_a_save_without_the_title_leaves_a_title_edit_unsaved() -> None:
    """With Write Title off, the save cleared the flag of a title it never wrote."""
    from photo_tagger.gui_state.items import commit_edits, unsaved_count  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), keywords=["Bird"])
    commit_edits(item, title="New", description="", keywords=["Bird"], hint="")
    job = build_save_job(item, SaveOptions(write_title=False))

    apply_write_result(item, job, ok=True)

    assert unsaved_count([item]) == 1


def test_a_sidecar_clear_on_a_photo_never_read_keeps_it_tagged() -> None:
    """Unread sources looked empty, so a sidecar-only clear dropped the photo's own keywords."""
    item = PhotoItem(path=Path("/a.jpg"), known_fields={FIELD_KEYWORDS})
    job = build_save_job(item, SaveOptions(overwrite_keywords=True))
    sidecar = WriteTarget(path=Path("/a.xmp"), use_sidecar=True, existed=True)
    apply_write_result(item, with_targets_written(job, [sidecar]), ok=True)
    assert FIELD_KEYWORDS in (item.known_fields or set())


def test_returning_to_the_place_left_needs_one_back_not_two() -> None:
    """Leave() then visit() of the same place parked it twice, so Back first went nowhere."""
    history = NavigationHistory()
    first = Location(path=Path("/a.jpg"), is_dir=False)
    second = Location(path=Path("/b.jpg"), is_dir=False)
    history.visit(first)
    history.visit(second)
    history.leave()
    history.visit(second)
    assert history.back() == first


def test_a_windows_line_break_is_no_edit_and_an_undo_marks_only_what_differs() -> None:
    """A CRLF caption read as edited once viewed; an undo marked all three fields edited."""
    from photo_tagger.gui_state.items import commit_edits, normalized_text, note_edits_against_file  # noqa: PLC0415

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


def test_a_finished_chain_forgets_its_plan() -> None:
    """The next batch reads the window afresh rather than reuse the plan of the last one."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415
    from photo_tagger.gui_state.connection import Connection  # noqa: PLC0415
    from photo_tagger.gui_state.runs import GenerateOptions, GenerationPlan  # noqa: PLC0415

    plan = GenerationPlan(Connection("openai", "m"), GenerateOptions())
    chain = BatchChainState()
    chain.begin([], use_cache=True, plan=plan)
    assert chain.plan is plan
    chain.finish()
    assert chain.plan is None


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


def test_an_undone_hand_edit_counts_as_an_edit_before_the_photo_is_opened() -> None:
    """
    Save Selected, the copyright save, and harmonization all honor it straight away.

    Only flagged for a comparison on the next read, the photo had no edited fields: Save Selected
    passed it over and harmonization rewrote its keywords, while closing warned about it.
    """
    from photo_tagger.gui_state.items import hold_edits_after_undo  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand", keywords=["Heron"])
    item.working_seeded = True

    hold_edits_after_undo(item)

    assert item.edited
    assert item.edited_fields == {FIELD_TITLE, FIELD_KEYWORDS}
    assert photos_to_save([item], SaveOptions()) == [item]
    from photo_tagger.gui_state.items import apply_harmonized  # noqa: PLC0415

    assert not apply_harmonized(item, ["Egret"])


def test_the_read_after_an_undo_keeps_only_the_edits_the_file_lacks() -> None:
    """A field the file already holds is no edit to save, held or not."""
    from photo_tagger.gui_state.items import (  # noqa: PLC0415
        hold_edits_after_undo,
        note_edits_against_file,
    )

    item = PhotoItem(path=Path("/a.jpg"), title="Typed by hand", keywords=["Heron"])
    hold_edits_after_undo(item)

    note_edits_against_file(item, title="Typed by hand", description="", keywords=["Old"])

    assert item.edited_fields == {FIELD_KEYWORDS}
    assert not item.compare_on_load


def test_a_proposal_ends_the_comparison_an_undo_asked_for() -> None:
    """The flag outlived the proposal, and the next read marked fields the proposal had filled."""
    from photo_tagger.gui_state.items import hold_edits_after_undo  # noqa: PLC0415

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


def test_keys_for_rows_names_a_photo_once_when_its_folder_is_selected_too() -> None:
    """A folder row plus its child rows must not count one photo twice in the discard prompt."""
    keys = ["/d/a.jpg", "/d/b.jpg", "/e/c.jpg"]
    rows = [("/d", True), ("/d/a.jpg", False), ("/e/c.jpg", False)]

    assert keys_for_rows(rows, keys) == ["/d/a.jpg", "/d/b.jpg", "/e/c.jpg"]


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
