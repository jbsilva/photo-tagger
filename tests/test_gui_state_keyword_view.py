"""Tests for the editable keyword field: parsing it, the hierarchies, and the diff."""

from dataclasses import replace

import pytest
from gui_state_helpers import _filed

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
from photo_tagger.keywords import merge_keywords
from photo_tagger.models import KeywordSet
from photo_tagger.vocabulary import Vocabulary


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


def test_keyword_previews_show_what_the_save_will_write() -> None:
    """The diff and the tree must not promise a spelling the save then changes."""
    vocabulary = Vocabulary.from_entries(["landschaft|gegenlicht"])
    edited = ["gegenlicht<landschaft"]

    written = keywords_to_save(KeywordSet(), edited, overwrite=False, vocabulary=vocabulary)

    diff = keyword_diff(KeywordSet(), written)
    assert [keyword for keyword, _state in diff] == ["landschaft", "gegenlicht"]
    assert hierarchy_tree_text(written.hierarchical) == "landschaft\n└─ gegenlicht"
