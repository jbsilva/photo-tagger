"""Tests for the Tagged and Status columns, the sort orders, and the thumbnail badges."""

from dataclasses import replace
from pathlib import Path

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
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
    WORKING,
    PhotoItem,
    ProposalSnapshot,
)
from photo_tagger.gui_state.text import MIXED_SCRIPT_MARK
from photo_tagger.i18n import activate
from photo_tagger.metadata import FIELD_COPYRIGHT, FIELD_DESCRIPTION, FIELD_KEYWORDS, FIELD_TITLE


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
