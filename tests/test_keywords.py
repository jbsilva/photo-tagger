"""Regression tests for keyword utilities and contextual prompt helpers."""

import pytest

from photo_tagger.keywords import (
    _capitalize_segment,
    _collect_cumulative_entries,
    _FlatKeywords,
    _normalize_chain_parts,
    _process_new_keywords,
    _register_chain,
    cap_keywords,
    dedupe_keywords,
    keep_current_keywords,
    limit_keyword_depth,
    merge_keywords,
    parse_hierarchical_keyword,
)
from photo_tagger.models import KeywordSet
from photo_tagger.prompt_context import build_contextual_prompt, prompt_with_hint


def test_parse_hierarchical_keyword_handles_flat_and_hierarchical() -> None:
    """Flat keywords stay flat; hierarchical chains flip to Lightroom order."""
    flat_hierarchical, flat_parts = parse_hierarchical_keyword("Landscape")
    assert flat_hierarchical == "Landscape"
    assert flat_parts == ["Landscape"]

    nested_hierarchical, nested_parts = parse_hierarchical_keyword("Duck<Bird<Animal")
    assert nested_hierarchical == "Animal|Bird|Duck"
    assert nested_parts == ["Animal", "Bird", "Duck"]


def test_parse_hierarchical_keyword_returns_empty_list_for_blank_input() -> None:
    """Empty or whitespace-only input returns an empty format string and no parts."""
    fmt, parts = parse_hierarchical_keyword("")
    assert fmt == ""
    assert parts == []

    fmt_ws, parts_ws = parse_hierarchical_keyword("   ")
    assert fmt_ws == ""
    assert parts_ws == []


def test_parse_hierarchical_keyword_strips_trailing_gt() -> None:
    """A trailing stray '>' with nothing after it does not add a spurious empty level."""
    hierarchical, parts = parse_hierarchical_keyword("Man<Human<Living Being>")
    assert hierarchical == "Living Being|Human|Man"
    assert parts == ["Living Being", "Human", "Man"]


def test_parse_hierarchical_keyword_reads_gt_only_chains_as_hierarchy() -> None:
    """A chain the model wrote with '>' instead of '<' still parses leaf-first."""
    hierarchical, parts = parse_hierarchical_keyword("Green Foliage>Plant>Living Being")
    assert hierarchical == "Living Being|Plant|Green Foliage"
    assert parts == ["Living Being", "Plant", "Green Foliage"]


def test_parse_hierarchical_keyword_handles_mixed_separators() -> None:
    """A chain mixing '<' and '>' treats both as separators instead of fusing segments."""
    hierarchical, parts = parse_hierarchical_keyword("Duck<Bird>Animal")
    assert hierarchical == "Animal|Bird|Duck"
    assert parts == ["Animal", "Bird", "Duck"]


def test_parse_hierarchical_keyword_reads_a_pipe_path_root_first() -> None:
    """A Lightroom path, alone or as one level of a chain, expands into its levels."""
    assert parse_hierarchical_keyword("Animal|Bird") == ("Animal|Bird", ["Animal", "Bird"])
    assert parse_hierarchical_keyword("Duck<Animal|Bird") == (
        "Animal|Bird|Duck",
        ["Animal", "Bird", "Duck"],
    )


def test_merge_keywords_writes_the_parent_of_a_pipe_inside_a_chain() -> None:
    """
    A "|" inside a generated level adds its parent path, and a re-tag adds nothing.

    Kept whole, "x<a|b" wrote "A|b|X" without "A|b", and the next run added "A|B".
    """
    once = merge_keywords(KeywordSet(), ["x<a|b"])

    assert once.hierarchical == ["A|B", "A|B|X"]
    assert merge_keywords(once, ["x<a|b"]) == once


def test_dedupe_keywords_collapses_case_insensitive_repeats() -> None:
    """Repeats (any case) and blanks are dropped; first spelling and order win."""
    assert dedupe_keywords(["Perch", "Bird", " perch ", "", "PERCH", "Sky"]) == [
        "Perch",
        "Bird",
        "Sky",
    ]


def test_parse_hierarchical_keyword_returns_empty_for_separators_only() -> None:
    """Input that is only chain separators collapses to an empty result."""
    fmt, parts = parse_hierarchical_keyword("<")
    assert fmt == ""
    assert parts == []


def test_register_chain_keeps_existing_chain_of_equal_length() -> None:
    """A new chain no longer than the recorded one for the same leaf does not replace it."""
    registry = {"bird": ["Animal", "Bird"]}
    _register_chain(registry, ["Pet", "Bird"])  # same leaf, equal length
    assert registry["bird"] == ["Animal", "Bird"]


def test_process_new_keywords_skips_empty_and_duplicate_subjects() -> None:
    """Keywords that normalize to nothing are dropped; case-duplicate subjects are not re-added."""
    flat = _FlatKeywords(subject=["Bird"], weighted=["Bird"])
    added = _process_new_keywords(["<", "bird"], flat, {})
    assert added == []
    assert flat.subject == ["Bird"]
    assert flat.weighted == ["Bird"]


def test_normalize_chain_parts_title_cases_and_omits_blanks() -> None:
    """Whitespace and empty segments are ignored while lowercase entries are capitalized."""
    result = _normalize_chain_parts([" duck ", "", "sea-lion", "bird"])
    assert result == ["Duck", "Sea-lion", "Bird"]


def test_normalize_chain_parts_preserves_deliberate_casing() -> None:
    """
    Acronyms and mixed-case names survive; apostrophes do not trigger mid-word uppercase.

    Regression test: ``str.title()`` used to rewrite NYC as Nyc and bird's nest as Bird'S Nest in
    the keywords written to files.
    """
    result = _normalize_chain_parts(["NYC", "iPhone", "bird's nest", "McDonald's"])
    assert result == ["NYC", "iPhone", "Bird's Nest", "McDonald's"]


def test_process_new_keywords_updates_subjects_and_registry() -> None:
    """New keywords extend subjects/weighted lists and record the longest hierarchy per leaf."""
    flat = _FlatKeywords(subject=["Beach"], weighted=["Beach"])
    registry: dict[str, list[str]] = {"eagle": ["Animal", "Bird", "Eagle"]}

    added = _process_new_keywords(["Duck<Bird<Animal", "cloud"], flat, registry)

    assert added == ["Animal", "Bird", "Duck", "Cloud"]
    assert flat.subject == ["Beach", "Animal", "Bird", "Duck", "Cloud"]
    assert flat.weighted == ["Beach", "Animal", "Bird", "Duck", "Cloud"]
    assert registry["duck"] == ["Animal", "Bird", "Duck"]


def test_collect_cumulative_entries_skips_duplicates() -> None:
    """Repeated runs do not add duplicate Lightroom hierarchy paths."""
    chains = {"duck": ["Animal", "Bird", "Duck"]}
    seen: set[str] = set()

    first_pass = _collect_cumulative_entries(chains, seen)
    assert first_pass == ["Animal|Bird", "Animal|Bird|Duck"]

    second_pass = _collect_cumulative_entries(chains, seen)
    assert second_pass == []


def test_merge_keywords_preserves_existing_and_adds_hierarchies() -> None:
    """Existing metadata survives and new hierarchical links are appended once."""
    existing = KeywordSet(
        subject=["Beach"],
        hierarchical=["Duck", "Animal|Bird"],
        weighted=["Beach"],
    )

    merged = merge_keywords(existing, ["Duck<Bird<Animal", "cloud"])

    assert merged.subject == ["Beach", "Animal", "Bird", "Duck", "Cloud"]
    assert merged.weighted == ["Beach", "Animal", "Bird", "Duck", "Cloud"]
    # A root-level entry stays: Lightroom writes its top keywords that way.
    assert merged.hierarchical == ["Duck", "Animal|Bird", "Animal|Bird|Duck"]


def test_merge_keywords_dedupes_hierarchies_case_insensitively() -> None:
    """
    An existing lowercase hierarchy suppresses the same path in canonical casing.

    Guards the casefold in the hierarchical-seen set: without it, files tagged by other tools with
    "animal|bird" would gain a duplicate "Animal|Bird" entry on every run.
    """
    existing = KeywordSet(
        subject=["animal", "bird"],
        hierarchical=["animal|bird"],
        weighted=["animal", "bird"],
    )

    merged = merge_keywords(existing, ["Duck<Bird<Animal"])

    assert merged.hierarchical == ["animal|bird", "Animal|Bird|Duck"]  # no duplicate Animal|Bird


def test_build_contextual_prompt_includes_metadata_and_truncates_keywords() -> None:
    """The contextual prompt surfaces existing metadata and shortens long keyword lists."""
    prompt = build_contextual_prompt(
        "Analyze the scene.",
        ["Beach", "Sunset", "Travel", "Landscape", "Vacation"],
        {
            "XMP:Country": "Portugal",
            "XMP:City": "Lisbon",
        },
        {"position": "38.7 N, 9.1 W"},
        max_prompt_flat_keywords=3,
    )

    assert prompt.startswith("Analyze the scene.")
    assert "- Existing Keywords: Beach, Sunset, Travel, ..." in prompt
    # Both city and country survive; the model gets the full place name.
    assert "- Location: Lisbon, Portugal" in prompt
    assert "- GPS: 38.7 N, 9.1 W" in prompt


@pytest.mark.parametrize(
    ("position", "line"),
    [
        ("38.7 -9.1", "- GPS: latitude 38.7, longitude -9.1"),
        ("-33.85 151.2", "- GPS: latitude -33.85, longitude 151.2"),
        ("38.7 N, 9.1 W", "- GPS: 38.7 N, 9.1 W"),
    ],
)
def test_the_prompt_names_which_gps_number_is_which(position: str, line: str) -> None:
    """
    ExifTool's numeric GPS (``-n``) is two bare numbers: the prompt labels them.

    The model got "38.7 -9.1" with no hint which was the latitude. A value already in another form
    is passed on as it is.
    """
    prompt = build_contextual_prompt("Analyze.", [], {}, {"position": position})

    assert line in prompt.splitlines()


def test_merge_keywords_knows_a_keyword_whose_accent_is_typed_apart() -> None:
    """A keyword made from a macOS folder name has the accent as a mark of its own."""
    apart = "Cafe\u0301"
    photo = KeywordSet(subject=["Place", apart], hierarchical=[f"Place|{apart}"], weighted=[apart])

    merged = merge_keywords(photo, ["Café<Place", "Café"])

    assert merged.subject == photo.subject
    assert merged.hierarchical == photo.hierarchical
    assert merged.weighted == [apart, "Place"]


def test_merge_keywords_keeps_the_longer_chain_the_photo_already_has() -> None:
    """A shorter generated chain for a leaf the photo already files deeper adds no second path."""
    existing = KeywordSet(subject=["Duck"], hierarchical=["Animal|Bird", "Animal|Bird|Duck"])

    merged = merge_keywords(existing, ["Duck<Bird"])

    assert merged.hierarchical == ["Animal|Bird", "Animal|Bird|Duck"]


@pytest.mark.parametrize("own", ["Wildlife|Osprey", "Wildlife|Raptor|Osprey", "A|B|C|Osprey"])
def test_a_fixed_chain_is_written_beside_the_one_the_photo_has(own: str) -> None:
    """The longest chain per leaf won, so a catalog's path was lost and its parents left flat."""
    existing = merge_keywords(KeywordSet(), ["<".join(reversed(own.split("|")))])
    chain = "Osprey<Bird<Animal"

    merged = merge_keywords(existing, [chain], fixed=[chain])

    added = merged.hierarchical[len(existing.hierarchical) :]
    assert added == ["Animal|Bird", "Animal|Bird|Osprey"]
    assert merge_keywords(merged, [chain], fixed=[chain]) == merged


def test_two_fixed_chains_of_one_leaf_are_both_written() -> None:
    """Paris is a city in Texas too, and only the person who typed both chains knows it."""
    chains = ["Paris<France", "Paris<Texas<USA"]

    merged = merge_keywords(KeywordSet(), chains, fixed=chains)

    assert merged.hierarchical == ["France|Paris", "USA|Texas", "USA|Texas|Paris"]


@pytest.mark.parametrize("model", ["Duck<Bird", "Duck<Pet<Animal"])
def test_a_model_chain_next_to_a_fixed_one_gives_way_only_when_shorter(model: str) -> None:
    """The longest-chain rule still holds for the model's own chains, in either order."""
    fixed = "Duck<Bird<Animal"
    expected = {"Animal|Bird", "Animal|Bird|Duck"}
    if model == "Duck<Pet<Animal":
        expected |= {"Animal|Pet", "Animal|Pet|Duck"}

    for lines in ([model, fixed], [fixed, model]):
        merged = merge_keywords(KeywordSet(), lines, fixed=[fixed])
        assert set(merged.hierarchical) == expected


def test_merge_keywords_with_all_empty_inputs() -> None:
    """Merging an empty KeywordSet with no new keywords returns an empty KeywordSet."""
    merged = merge_keywords(KeywordSet(), [])
    assert merged == KeywordSet()
    assert merged.is_empty()


def test_merge_keywords_does_not_mutate_input() -> None:
    """The caller's existing keyword lists remain unmodified after merge."""
    existing = KeywordSet(subject=["A"], weighted=["A"])
    original_subject = list(existing.subject)
    merge_keywords(existing, ["B"])
    assert existing.subject == original_subject


def test_merge_keywords_does_not_duplicate_a_weighted_only_keyword() -> None:
    """
    A term on WeightedFlatSubject but not on Subject is not appended to it a second time.

    The two lists come from different tags (XMP-dc:Subject plus IPTC:Keywords for one, XMP-
    lr:WeightedFlatSubject for the other), so they can legitimately differ. Both were de-duplicated
    against the subject list alone, and the writer replayed the duplicate to disk.
    """
    merged = merge_keywords(
        KeywordSet(subject=["Beach"], weighted=["Beach", "Sunset"]),
        ["Sunset"],
    )
    assert merged.subject == ["Beach", "Sunset"]
    assert merged.weighted == ["Beach", "Sunset"]


def test_merge_keywords_keeps_a_vocabulary_spelling_verbatim() -> None:
    """A catalog that writes its keywords in lower case means it, in any script."""
    verbatim = {"gegenlicht": "gegenlicht", "птица": "птица", "животное": "животное"}

    merged = merge_keywords(
        KeywordSet(),
        ["gegenlicht", "птица<животное"],
        verbatim=verbatim,
    )

    assert merged.subject == ["gegenlicht", "животное", "птица"]
    assert merged.hierarchical == ["животное|птица"]


def test_merge_keywords_still_capitalizes_what_the_vocabulary_does_not_cover() -> None:
    """Only declared terms are left alone; the model's own wording is normalized as before."""
    merged = merge_keywords(
        KeywordSet(),
        ["gegenlicht", "golden hour"],
        verbatim={
            "gegenlicht": "gegenlicht",
        },
    )

    assert merged.subject == ["gegenlicht", "Golden Hour"]


def test_capitalize_segment_prefers_the_declared_spelling() -> None:
    """The verbatim map wins over the lowercase-only capitalization rule."""
    assert _capitalize_segment("b&w", {"b&w": "b&w"}) == "b&w"
    # Without it, the lowercase rule applies and str.capitalize() lowercases the rest.
    assert _capitalize_segment("b&w") == "B&w"


def test_build_contextual_prompt_writes_the_whole_metadata_block() -> None:
    """The model reads the block as written, so its exact layout is part of the prompt."""
    prompt = build_contextual_prompt(
        "Analyze the scene.",
        ["Beach", "Sunset"],
        {"XMP:City": "Lisbon"},
        {"position": "38.7 N, 9.1 W"},
    )

    assert prompt == (
        "Analyze the scene.\n\nExisting Metadata:\n"
        "- Existing Keywords: Beach, Sunset\n- Location: Lisbon\n- GPS: 38.7 N, 9.1 W"
    )


def test_build_contextual_prompt_lists_four_keywords_before_it_cuts() -> None:
    """Four keywords fit in full; a fifth is cut and marked with an ellipsis."""
    four = build_contextual_prompt("P", ["A", "B", "C", "D"], {}, {})
    five = build_contextual_prompt("P", ["A", "B", "C", "D", "E"], {}, {})

    assert four.endswith("- Existing Keywords: A, B, C, D")
    assert five.endswith("- Existing Keywords: A, B, C, D, ...")


def test_prompt_with_hint_tells_the_model_to_trust_the_note() -> None:
    """The note wins over what the model sees, and the prompt says so in these words."""
    assert prompt_with_hint("Describe it.", " a deer ") == (
        "Describe it.\n\nPhotographer's note about this photo: a deer\n"
        "The photographer knows what is in the photo. If this note conflicts with your own "
        "identification, trust the note."
    )


def test_keep_current_keywords_adds_what_another_writer_put_there() -> None:
    """The planned list comes first; terms only the file holds follow, without case duplicates."""
    planned = KeywordSet(subject=["A", "B"], hierarchical=["X|Y"], weighted=["A", "B"])
    current = KeywordSet(
        subject=["a", "C"],
        hierarchical=["X|Y", "X|Z", "Flat"],
        weighted=["C"],
    )

    kept = keep_current_keywords(planned, current)

    assert kept == KeywordSet(
        subject=["A", "B", "C"],
        hierarchical=["X|Y", "X|Z", "Flat"],  # a root-level entry is kept too
        weighted=["A", "B", "C"],
    )
    assert planned.subject == ["A", "B"]


def test_keep_current_keywords_adds_a_term_the_file_spells_twice_only_once() -> None:
    """Another program may have written both "Sky" and "sky"; the photo gets one of them."""
    current = KeywordSet(subject=["Sky", "sky"])

    assert keep_current_keywords(KeywordSet(subject=["A"]), current).subject == ["A", "Sky"]


def test_keep_current_keywords_changes_nothing_when_the_file_holds_no_more() -> None:
    """With no concurrent write the result equals the plan, so an unchanged file stays untouched."""
    planned = KeywordSet(subject=["A", "B"], hierarchical=["X|Y"], weighted=["A"])

    assert keep_current_keywords(planned, KeywordSet(subject=["b"])) == planned


def test_merge_keywords_keeps_verbatim_spelling_in_existing_hierarchies() -> None:
    """A lower-case catalog path stays lower case when the merge rebuilds its parents."""
    existing = KeywordSet(subject=[], hierarchical=["landschaft|gegenlicht|baum"], weighted=[])
    verbatim = {term: term for term in ("landschaft", "gegenlicht", "baum")}

    merged = merge_keywords(existing, ["baum"], verbatim=verbatim)

    assert merged.hierarchical == ["landschaft|gegenlicht|baum", "landschaft|gegenlicht"]


def test_a_level_named_twice_is_one_level() -> None:
    """A chain such as Animal<Animal became Animal|Animal, a keyword that is its own parent."""
    assert parse_hierarchical_keyword("Animal<Animal") == ("Animal", ["Animal"])
    assert parse_hierarchical_keyword("Duck<Bird<Bird<Animal") == (
        "Animal|Bird|Duck",
        ["Animal", "Bird", "Duck"],
    )


def test_a_repeated_level_leaves_the_leaf_last() -> None:
    """Kept from the root, "Osprey<Bird<Osprey" became "Osprey|Bird", a bird filed under osprey."""
    assert parse_hierarchical_keyword("Osprey<Bird<Osprey") == ("Bird|Osprey", ["Bird", "Osprey"])


@pytest.mark.parametrize(
    ("depth", "expected"),
    [
        (None, ["Eagle<Raptor<Bird<Animal", "Sky"]),
        (1, ["Animal", "Bird", "Raptor", "Eagle", "Sky"]),
        (2, ["Eagle<Animal", "Sky"]),
        (3, ["Eagle<Bird<Animal", "Sky"]),
        (4, ["Eagle<Raptor<Bird<Animal", "Sky"]),
        (9, ["Eagle<Raptor<Bird<Animal", "Sky"]),
    ],
)
def test_limit_keyword_depth_keeps_the_root_and_the_leaf(
    depth: int | None,
    expected: list[str],
) -> None:
    """A cut drops the middle levels; depth 1 turns each level into a flat keyword."""
    assert limit_keyword_depth(["Eagle<Raptor<Bird<Animal", "Sky"], depth) == expected


def test_limit_keyword_depth_reads_a_lightroom_path_and_drops_repeats() -> None:
    """A vocabulary hands back root-first paths; a level two chains share is written once."""
    limited = limit_keyword_depth(["Animal|Bird|Duck", "Swan<Bird<Animal", ""], 1)
    assert limited == ["Animal", "Bird", "Duck", "Swan"]


def test_a_depth_limited_chain_merges_into_a_two_level_hierarchy() -> None:
    """At depth 2 the photo gets Animal and Animal|Eagle, and no stray middle keyword."""
    merged = merge_keywords(KeywordSet(), limit_keyword_depth(["Eagle<Raptor<Bird<Animal"], 2))
    assert merged.hierarchical == ["Animal|Eagle"]
    assert merged.subject == ["Animal", "Eagle"]


def test_a_flat_depth_writes_no_hierarchy() -> None:
    """Depth 1 leaves HierarchicalSubject empty and keeps every level searchable."""
    merged = merge_keywords(KeywordSet(), limit_keyword_depth(["Duck<Bird<Animal"], 1))
    assert merged.hierarchical == []
    assert merged.subject == ["Animal", "Bird", "Duck"]


@pytest.mark.parametrize(
    ("keywords", "expected"),
    [
        # A chain with no flat keyword of its own keeps its place after the others.
        (["Sky", "Oak", "Pine", "Rock<Object", "OAK<Tree"], ["Sky", "OAK<Tree", "Pine"]),
        # One leaf, two chains: the first one takes the place of the flat keyword.
        (["Bat", "Bat<Animal", "Bat<Object", "Sky"], ["Bat<Animal", "Bat<Object", "Sky"]),
        # A chain a vocabulary already put in the place of its flat keyword stays there.
        (["Oak<Tree", "Sky", "Oak", "Rock"], ["Oak<Tree", "Sky", "Rock"]),
    ],
)
def test_cap_keywords_counts_a_keyword_and_its_hierarchy_as_one(
    keywords: list[str],
    expected: list[str],
) -> None:
    """The chain stands in for its flat keyword, and the cap counts what is left."""
    assert cap_keywords(keywords, 3) == expected


@pytest.mark.parametrize("cap", [None, 3])
def test_cap_keywords_leaves_a_list_within_the_cap_alone(cap: int | None) -> None:
    """An answer the cap does not trim keeps its order, so a rerun writes the same file."""
    assert cap_keywords(["Oak", "Sky", "Oak<Tree"], cap) == ["Oak", "Sky", "Oak<Tree"]
