"""Tests for the Select menu, the search box, and the status filters."""

import unicodedata
from pathlib import Path, PureWindowsPath
from typing import cast

import pytest

from photo_tagger.gui_state.items import FAILED, PENDING, SAVED, PhotoItem, ProposalSnapshot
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
from photo_tagger.metadata import FIELD_COPYRIGHT, FIELD_TITLE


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


def test_keys_for_rows_names_a_photo_once_when_its_folder_is_selected_too() -> None:
    """A folder row plus its child rows must not count one photo twice in the discard prompt."""
    keys = ["/d/a.jpg", "/d/b.jpg", "/e/c.jpg"]
    rows = [("/d", True), ("/d/a.jpg", False), ("/e/c.jpg", False)]

    assert keys_for_rows(rows, keys) == ["/d/a.jpg", "/d/b.jpg", "/e/c.jpg"]
