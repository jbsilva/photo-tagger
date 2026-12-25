"""Tests for controlled-vocabulary parsing, matching, and snapping."""

import unicodedata
from itertools import permutations
from pathlib import Path

import pytest
from loguru import logger

from photo_tagger.vocabulary import (
    MAX_TRACKED_DROPPED_TERMS,
    Vocabulary,
    VocabularyError,
    folds_plurals,
    fuzzy_key_match,
    load_vocabulary,
    loose_key,
    matcher,
    near_matches,
    parse_keyword_lines,
    record_dropped_terms,
)
from photo_tagger.vocabulary.build import render_vocabulary
from photo_tagger.vocabulary.keys import _singularize
from photo_tagger.vocabulary.keyword_file import (
    _explicit_chain,
    _flag_prefix_len,
    extract_lightroom_csv_keywords,
)
from photo_tagger.vocabulary.sessions import build_session_vocabulary
from photo_tagger.vocabulary.trim import KeywordCensus, TrimRules, trim


LIGHTROOM_EXPORT = """\
Animal
\tBird
\t\tOsprey
\t\t{Sea Hawk}
\t\t{Fish Hawk}
\t\tMallard
\tMammal
\t\t[Pet]
Landscape
"""

# The same keywords as LIGHTROOM_EXPORT, exported the other way: four option columns in front and
# the indentation tucked inside the last field.
LIGHTROOM_CSV_EXPORT = """\
Include On Export,Export Containing Keywords,Export Synonyms,Person Type Keyword,
Y,Y,Y,N,Animal
Y,Y,Y,N,\tBird
Y,Y,Y,N,\t\tOsprey
Y,Y,Y,N,\t\t{Sea Hawk}
Y,Y,Y,N,\t\t{Fish Hawk}
Y,Y,Y,N,\t\tMallard
Y,Y,Y,N,\tMammal
Y,Y,Y,N,\t\t[Pet]
Y,Y,Y,N,Landscape
"""


def test_parse_keyword_lines_reads_an_indented_lightroom_export() -> None:
    """Indentation builds the chain, braces attach synonyms, brackets are stripped."""
    entries = parse_keyword_lines(LIGHTROOM_EXPORT)
    chains = [entry.chain for entry in entries]
    assert chains == [
        ["Animal"],
        ["Animal", "Bird"],
        ["Animal", "Bird", "Osprey"],
        ["Animal", "Bird", "Mallard"],
        ["Animal", "Mammal"],
        ["Animal", "Mammal", "Pet"],
        ["Landscape"],
    ]
    osprey = next(entry for entry in entries if entry.chain[-1] == "Osprey")
    assert osprey.synonyms == ["Sea Hawk", "Fish Hawk"]


def test_parse_keyword_lines_accepts_space_indentation_of_any_width() -> None:
    """Widths are compared, not counted in levels, so four-space indents nest the same."""
    entries = parse_keyword_lines("Animal\n    Bird\n        Osprey\n")
    assert [entry.chain for entry in entries] == [
        ["Animal"],
        ["Animal", "Bird"],
        ["Animal", "Bird", "Osprey"],
    ]


def test_parse_keyword_lines_reads_flat_paths_and_ignores_comments() -> None:
    """Both path spellings work on one line; blanks and '#' lines are skipped."""
    entries = parse_keyword_lines(
        "# my keywords\n\nAnimal|Bird|Osprey\nOak<Tree<Plant\nLandscape\n",
    )
    assert [entry.chain for entry in entries] == [
        ["Animal", "Bird", "Osprey"],
        ["Plant", "Tree", "Oak"],
        ["Landscape"],
    ]


def test_parse_keyword_lines_keeps_hashtag_keywords() -> None:
    """A comment needs a space after the hash, so a hashtag-shaped keyword survives."""
    entries = parse_keyword_lines("# a comment\n#\n#Diversity\n\t#1\nAnimal\n")
    assert [entry.chain for entry in entries] == [
        ["#Diversity"],
        ["#Diversity", "#1"],
        ["Animal"],
    ]


def test_parse_keyword_lines_does_not_let_a_one_line_path_parent_the_next_line() -> None:
    """A full path stands alone; an indented line after it still belongs to the tree above."""
    entries = parse_keyword_lines("Animal\n\tAnimal|Bird|Osprey\n\tMammal\n")
    assert [entry.chain for entry in entries] == [
        ["Animal"],
        ["Animal", "Bird", "Osprey"],
        ["Animal", "Mammal"],
    ]


def test_from_entries_indexes_every_segment_and_keeps_the_first_spelling() -> None:
    """Each level of a path is its own term, and the first casing seen wins."""
    vocab = Vocabulary.from_entries(["Animal|Bird|Osprey", "animal|Mammal"])
    assert vocab.terms == ("Animal", "Bird", "Osprey", "Mammal")
    assert vocab.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]
    assert vocab.match("ANIMAL") == "Animal"


def test_from_entries_keeps_the_longest_chain_for_a_leaf() -> None:
    """A leaf listed twice keeps its deeper hierarchy, whichever order it is listed in."""
    deep_last = Vocabulary.from_entries(["Bird|Osprey", "Animal|Bird|Osprey"])
    assert deep_last.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]

    deep_first = Vocabulary.from_entries(["Animal|Bird|Osprey", "Bird|Osprey"])
    assert deep_first.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]


def test_from_entries_skips_entries_with_no_term() -> None:
    """Blank strings contribute nothing instead of raising."""
    vocab = Vocabulary.from_entries(["", "   ", "[]", "Bird"])
    assert vocab.terms == ("Bird",)


def test_parse_keyword_lines_ignores_a_synonym_with_no_keyword_above_it() -> None:
    """A stray synonym line at the top of the file has nothing to alias."""
    entries = parse_keyword_lines("{Orphan}\nBird\n")
    assert [entry.chain for entry in entries] == [["Bird"]]


def test_empty_vocabulary_is_falsy() -> None:
    """An empty vocabulary reads as False so callers can skip the snap entirely."""
    assert not Vocabulary()
    assert Vocabulary.from_entries(["Bird"])


def test_match_layers_exact_and_loose_lookups() -> None:
    """Case, plurals, punctuation, and spacing resolve to the catalog spelling; a typo does not."""
    vocab = Vocabulary.from_entries(["Bird of Prey", "Osprey", "NYC", "Wildlife"])
    assert vocab.match("bird of prey") == "Bird of Prey"
    assert vocab.match("Ospreys") == "Osprey"
    assert vocab.match("Bird-of-Prey") == "Bird of Prey"
    assert vocab.match("Wild Life") == "Wildlife"
    assert vocab.match("NYC") == "NYC"
    assert vocab.match("Ospray") is None  # no edit distance: see the pairs below
    assert vocab.match("Tractor") is None
    assert vocab.match("   ") is None


@pytest.mark.parametrize(
    ("keyword", "term"),
    [
        ("Bride", "Bridge"),
        ("Painting", "Printing"),
        ("Cattle", "Castle"),
        ("Desert", "Dessert"),
        ("Beagle", "Eagle"),
    ],
)
def test_a_real_word_never_matches_a_different_real_word(keyword: str, term: str) -> None:
    """An edit-distance pass rewrote these into each other; no distance rule tells them apart."""
    assert Vocabulary.from_entries([term]).match(keyword) is None


def test_match_resolves_synonyms_to_the_canonical_term() -> None:
    """A synonym is an alias, not a term of its own."""
    vocab = Vocabulary.from_entries(parse_keyword_lines(LIGHTROOM_EXPORT))
    assert vocab.match("Sea Hawk") == "Osprey"
    assert "Sea Hawk" not in vocab.terms


def test_chain_for_ignores_single_segment_chains() -> None:
    """A root-level term has no hierarchy to contribute."""
    vocab = Vocabulary.from_entries(["Landscape", "Animal|Bird"])
    assert vocab.chain_for("Landscape") is None
    assert vocab.chain_for("Bird") == ["Animal", "Bird"]


def test_snap_rewrites_to_the_catalog_term_and_hierarchy() -> None:
    """The model's own parents are replaced by the vocabulary's chain, leaf-first."""
    vocab = Vocabulary.from_entries(["Animal|Bird|Osprey"])
    result = vocab.snap(["ospreys", "Osprey<Raptor<Wildlife"])
    assert result.keywords == ["Osprey<Bird<Animal"]
    assert result.mapped == {
        "ospreys": "Osprey<Bird<Animal",
        "Osprey<Raptor<Wildlife": "Osprey<Bird<Animal",
    }
    assert result.dropped == []


def test_snap_passes_unknown_keywords_through_unless_strict() -> None:
    """Non-strict mode is additive; strict mode reports what it discarded."""
    vocab = Vocabulary.from_entries(["Osprey"])
    lenient = vocab.snap(["Osprey", "Golden Hour"])
    assert lenient.keywords == ["Osprey", "Golden Hour"]
    assert lenient.dropped == []

    strict = vocab.snap(["Osprey", "Golden Hour"], strict=True)
    assert strict.keywords == ["Osprey"]
    assert strict.dropped == ["Golden Hour"]


def test_snap_deduplicates_and_skips_blanks() -> None:
    """Two spellings of one term collapse to a single output keyword."""
    vocab = Vocabulary.from_entries(["Osprey"])
    result = vocab.snap(["Osprey", "ospreys", "  ", "OSPREY"])
    assert result.keywords == ["Osprey"]


def test_snap_drops_a_keyword_made_only_of_separators() -> None:
    """A chain that parses to no segments is not a keyword at all."""
    vocab = Vocabulary.from_entries(["Osprey"])
    assert vocab.snap(["<<<"], strict=True).dropped == ["<<<"]


def test_snap_matches_on_the_leaf_of_a_generated_chain() -> None:
    """A chain whose leaf is unknown is unknown, whatever its parents say."""
    vocab = Vocabulary.from_entries(["Animal|Bird"])
    assert vocab.snap(["Tractor<Vehicle"], strict=True).dropped == ["Tractor<Vehicle"]
    assert vocab.snap(["Bird<Something"]).keywords == ["Bird<Animal"]


def test_a_leaf_in_two_trees_follows_the_parents_the_model_gave() -> None:
    """Machine|Crane used to land under Animal, the one Crane chain the vocabulary kept."""
    vocab = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])
    assert vocab.snap(["Crane<Machine"]).keywords == ["Crane<Construction<Machine"]
    assert vocab.snap(["Crane<Birds"]).keywords == ["Crane<Bird<Animal"]
    assert vocab.snap(["Crane"]).keywords == ["Crane<Bird<Animal"]  # no clue: the first chain
    section = vocab.prompt_section()
    assert "- Animal | Bird | Crane" in section
    assert "- Machine | Construction | Crane" in section


def test_a_leaf_in_two_trees_with_no_clue_takes_the_deepest_one() -> None:
    """The order of the file decides only between two trees of the same depth."""
    vocab = Vocabulary.from_entries(["Machine|Crane", "Animal|Bird|Crane"])
    assert vocab.snap(["Crane"]).keywords == ["Crane<Bird<Animal"]
    vocab = Vocabulary.from_entries(["Machine|Crane", "Animal|Crane"])
    assert vocab.snap(["Crane"]).keywords == ["Crane<Machine"]


def test_a_parent_in_two_trees_with_no_clue_takes_the_first_path_through_it() -> None:
    """A term with no line of its own goes by the order of the file, not by depth."""
    vocab = Vocabulary.from_entries(["Machine|Crane|Tower Crane", "Animal|Bird|Crane|White Crane"])
    assert vocab.snap(["Crane"]).keywords == ["Crane<Machine"]


@pytest.mark.parametrize(
    "lines",
    [
        ["Animal|Bird|Crane", "Machine|Construction|Crane"],
        ["Machine|Construction|Crane", "Animal|Bird|Crane"],
    ],
)
@pytest.mark.parametrize("chain", ["Crane<Construction<Machine", "Crane<Bird<Animal"])
def test_a_flat_copy_of_a_leaf_in_two_trees_follows_its_chain(lines: list[str], chain: str) -> None:
    """The model names a keyword flat and as a chain; the flat copy took the first tree."""
    vocab = Vocabulary.from_entries(lines)

    for answer in (["Crane", "Sky", chain], [chain, "Sky", "Cranes"]):
        assert sorted(vocab.snap(answer).keywords) == [chain, "Sky"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # The tree is named by a hierarchy that only passes through the term.
        (
            ["Crane", "Tower Crane<Crane<Construction<Machine"],
            ["Crane<Construction<Machine", "Tower Crane<Crane<Construction<Machine"],
        ),
        # Parents that no tree has say nothing, so the next hierarchy is asked.
        (
            ["Crane", "Crane<Outdoors", "Crane<Construction<Machine"],
            ["Crane<Construction<Machine"],
        ),
        # A hierarchy that ends on the term says more than one that passes through it.
        (
            ["Crane", "Common Crane<Crane<Bird", "Crane<Machine"],
            ["Crane<Construction<Machine", "Common Crane<Crane<Bird<Animal"],
        ),
        # Nothing names a tree: the file's first one.
        (["Crane", "Crane<Outdoors"], ["Crane<Bird<Animal"]),
    ],
)
def test_a_leaf_in_two_trees_follows_whatever_on_the_photo_names_its_tree(
    answer: list[str],
    expected: list[str],
) -> None:
    """A construction photo was filed under Animal too, though its answer named the machine."""
    vocab = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])

    assert vocab.snap(answer).keywords == expected


@pytest.mark.parametrize("child", ["Tower Crane", "Tower Crane<Crane", "Tower Crane<Machine"])
def test_a_leaf_in_two_trees_follows_the_file_s_own_hierarchy_of_another_keyword(
    child: str,
) -> None:
    """The file says that a tower crane is a machine, so the crane beside it is no bird."""
    tower = "Machine|Construction|Crane|Tower Crane"
    vocab = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane", tower])

    assert vocab.snap(["Crane", child]).keywords == [
        "Crane<Construction<Machine",
        "Tower Crane<Crane<Construction<Machine",
    ]


def test_strict_places_a_parent_in_two_trees_by_the_chain_of_the_photo() -> None:
    """An unknown leaf leaves its parent alone, which then follows the parent's own chain."""
    vocab = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])
    result = vocab.snap(["Crane|Tower Crane", "Crane<Machine"], strict=True)
    assert result.keywords == ["Crane<Construction<Machine"]


@pytest.mark.parametrize(
    ("lines", "answer", "expected"),
    [
        # The first "Crane" names no tree, so it cannot place "Bird"; the shuttlecock does.
        (
            [
                "Sports|Badminton|Bird",
                "Sports|Badminton|Bird|Shuttlecock",
                "Animal|Bird",
                "Animal|Bird|Crane",
                "Machine|Construction|Crane",
            ],
            ["Crane", "Crane<Machine", "Bird", "Shuttlecock"],
            [
                "Crane<Construction<Machine",
                "Bird<Badminton<Sports",
                "Shuttlecock<Bird<Badminton<Sports",
            ],
        ),
        # Nor can a flat "White Crane" place its parent, which is in two trees too.
        (
            [
                "Animal|Bird|Crane",
                "Machine|Construction|Crane",
                "Animal|Bird|Crane|White Crane",
                "Machine|Construction|Crane|White Crane",
            ],
            ["White Crane", "Crane", "White Crane<Machine"],
            ["White Crane<Crane<Construction<Machine", "Crane<Construction<Machine"],
        ),
    ],
)
def test_a_guessed_tree_says_nothing_about_the_other_keywords(
    lines: list[str],
    answer: list[str],
    expected: list[str],
) -> None:
    """The first tree of a flat keyword is a guess, and it filed the photo under both trees."""
    assert Vocabulary.from_entries(lines).snap(answer).keywords == expected


@pytest.mark.parametrize("crane", [[], ["Animal|Bird|Crane", "Machine|Crane"]])
@pytest.mark.parametrize(
    "answer",
    [
        ["White Crane", "Crane<Machine"],
        ["Crane<Machine", "White Crane<Crane"],
        ["Crane", "White Crane", "Crane<Machine"],
    ],
)
def test_a_keyword_in_two_trees_goes_with_its_parent(answer: list[str], crane: list[str]) -> None:
    """The flat "White Crane" went to the first tree, and the photo was filed under both."""
    vocab = Vocabulary.from_entries(
        [*crane, "Animal|Bird|Crane|White Crane", "Machine|Crane|White Crane"],
    )

    assert sorted(vocab.snap(answer).keywords) == ["Crane<Machine", "White Crane<Crane<Machine"]
    # A parent that is a guess itself says nothing.
    assert vocab.snap(["White Crane", "Crane"]).keywords[0] == "White Crane<Crane<Bird<Animal"


def test_a_keyword_goes_with_its_parent_whatever_the_order_of_the_keywords() -> None:
    """The trees left by the first White Crane decided for its flat copy too."""
    vocab = Vocabulary.from_entries(
        [
            "Nature|Animal|Crane|White Crane",
            "Nature|Machine|Crane|White Crane",
            "Art|Crane|White Crane",
        ],
    )

    for answer in permutations(["White Crane<Nature", "White Crane", "Crane<Art"]):
        assert "White Crane<Crane<Art" in vocab.snap(answer).keywords


def test_a_keyword_goes_with_its_parent_past_a_tree_that_starts_at_the_parent() -> None:
    """Nothing is above the Paris of the first line, so it is no Texan one, nor any other."""
    vocab = Vocabulary.from_entries(
        ["Paris|Center|Museum|Louvre", "USA|Texas|Paris|Louvre", "Place|France|Paris|Cafe"],
    )

    assert vocab.snap(["Louvre", "Paris<Texas"]).keywords[0] == "Louvre<Paris<Texas<USA"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (["Paris", "Paris<USA", "Paris<Illinois<USA"], ["Paris<Illinois<USA"]),
        # Only a tie, so the first of the two trees it names, not the first of the file.
        (["Paris<USA"], ["Paris<Texas<USA"]),
        (["Paris<USA", "Paris<Europe"], ["Paris<Texas<USA", "Paris<France<Europe"]),
    ],
)
def test_a_parent_that_two_trees_share_names_neither(
    answer: list[str],
    expected: list[str],
) -> None:
    """A flat Paris followed "Paris<USA" to Texas, though another keyword said Illinois."""
    vocab = Vocabulary.from_entries(
        ["Europe|France|Paris", "USA|Texas|Paris", "USA|Illinois|Paris"],
    )

    assert vocab.snap(answer).keywords == expected


@pytest.mark.parametrize("strict", [True, False])
def test_a_leaf_in_two_trees_follows_the_known_parent_of_an_unknown_keyword(
    strict: bool,  # noqa: FBT001 - a parametrized value and not a switch.
) -> None:
    """The file knows no yellow tower crane, but it knows that a tower crane is a machine."""
    tower = "Machine|Construction|Crane|Tower Crane"
    vocab = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane", tower])

    result = vocab.snap(["Crane", "Yellow Tower Crane<Tower Crane"], strict=strict)

    assert result.keywords[0] == "Crane<Construction<Machine"


@pytest.mark.parametrize(
    ("keyword", "expected"),
    [
        ("Bird<Sports", "Bird<Sports"),
        ("Bird<Wildlife<Animal", "Bird<Animal"),
        ("Shuttle Bird<Bird<Sports", "Shuttle Bird<Bird<Sports"),
        ("Bird", "Bird<Animal"),
    ],
)
def test_a_parent_in_two_trees_needs_no_line_of_its_own(keyword: str, expected: str) -> None:
    """Only the first path through "Bird" counted, so a sports photo was filed under Animal."""
    paths = ["Animal|Bird|Osprey", "Sports|Bird|Shuttlecock"]
    vocab = Vocabulary.from_entries(paths)

    assert vocab.snap([keyword]).keywords == [expected]
    # The prompt lists what it did, so the answers cached under it still count.
    assert vocab.cache_fingerprint() == "\n".join(paths)
    assert "Bird\n" not in vocab.prompt_section()


@pytest.mark.parametrize("first", [True, False])
def test_the_line_of_a_term_outweighs_a_longer_path_through_it(
    first: bool,  # noqa: FBT001 - a parametrized value and not a switch.
) -> None:
    """A path that came first took the machine's own line away, even from "Crane<Machine"."""
    lines = ["Animal|Bird|Crane|White Crane", "Machine|Crane"]
    vocab = Vocabulary.from_entries(lines if first else lines[::-1])

    assert vocab.snap(["Crane"]).keywords == ["Crane<Machine"]
    assert vocab.snap(["Crane<Machine"]).keywords == ["Crane<Machine"]
    assert "- Machine | Crane\n" in vocab.prompt_section() + "\n"


def test_the_deepest_line_of_a_term_wins_and_the_first_on_a_tie() -> None:
    """A path through the term changes nothing about which of its own lines comes first."""
    lines = ["Bird|Crane", "Machine|Heavy|Crane", "Animal|Bird|Crane"]

    longer = ["Toy|Wood|Crane|Red Crane", "Animal|Bird|Crane|White Crane"]

    for paths in (lines, *([path, *lines] for path in longer)):
        assert Vocabulary.from_entries(paths).snap(["Crane"]).keywords == ["Crane<Heavy<Machine"]


def test_a_longer_path_completes_the_line_of_a_term() -> None:
    """The line names the same place without its top levels, so it is no second tree."""
    path = "Animal|Bird|Crane|White Crane"
    vocab = Vocabulary.from_entries([path, "Bird|Crane", "Machine|Crane"])

    assert vocab.snap(["Crane"]).keywords == ["Crane<Bird<Animal"]
    assert vocab.snap(["Crane<Bird"]).keywords == ["Crane<Bird<Animal"]
    assert vocab.snap(["Crane<Machine"]).keywords == ["Crane<Machine"]
    # A line with no parents names no place at all.
    assert Vocabulary.from_entries([path, "Crane"]).snap(["Crane"]).keywords == [
        "Crane<Bird<Animal",
    ]


@pytest.mark.parametrize("machine", [[], ["Machine|Crane|Tower Crane"]])
def test_a_longer_path_completes_a_line_wherever_it_stands(machine: list[str]) -> None:
    """Only the first path through Crane could, so its place depended on the order of the file."""
    for lines in permutations([*machine, "Animal|Bird|Crane|White Crane", "Bird|Crane"]):
        vocab = Vocabulary.from_entries(lines)

        assert vocab.snap(["Crane", "White Crane"]).keywords == [
            "Crane<Bird<Animal",
            "White Crane<Crane<Bird<Animal",
        ]


@pytest.mark.parametrize(
    ("lines", "fingerprint"),
    [
        (
            ["Animal|Bird|Crane|White Crane", "Machine|Crane"],
            "Animal|Bird|Crane|White Crane\nMachine",
        ),
        (
            ["Animal|Bird|Owl|Snowy", "Animal|Cat|Lion", "Zoo|Cat|Owl"],
            "Animal|Bird|Owl|Snowy\nAnimal|Cat|Lion\nZoo",
        ),
        (
            ["Animal|Bird|Owl|Snowy", "Zoo|Cat|Owl", "Animal|Cat|Lion"],
            "Animal|Bird|Owl|Snowy\nAnimal|Cat|Lion\nZoo|Cat",
        ),
        (
            ["Animal|Bird|Crane|White Crane", "Bird|Crane", "Machine|Crane"],
            "Animal|Bird|Crane|White Crane\nBird|Crane\nMachine|Crane",
        ),
        (
            ["Bird|Crane", "Animal|Bird|Crane|White Crane"],
            "Animal|Bird|Crane|White Crane\nBird|Crane",
        ),
    ],
)
def test_a_better_place_keeps_the_cache_fingerprint(lines: list[str], fingerprint: str) -> None:
    """The key of the user's cache stays what it was when such a line counted for nothing."""
    assert Vocabulary.from_entries(lines).cache_fingerprint() == fingerprint


def test_a_parent_takes_the_first_path_that_names_it() -> None:
    """The line of Owl counts, though a longer path came first, so its Cat does too."""
    lines = ["Animal|Bird|Owl|Snowy", "Zoo|Cat|Owl", "Animal|Cat|Lion"]
    vocab = Vocabulary.from_entries(lines)

    assert vocab.snap(["Cat"]).keywords == ["Cat<Zoo"]
    assert vocab.snap(["Cat<Animal"]).keywords == ["Cat<Animal"]
    # The keywords of one photo that belong together are in one hierarchy.
    assert vocab.snap(["Cat", "Lion"]).keywords == ["Cat<Animal", "Lion<Cat<Animal"]
    assert vocab.snap(["Lion", "Owl"]).keywords == ["Lion<Cat<Animal", "Owl<Cat<Zoo"]


def test_a_parent_in_one_tree_moves_no_other_keyword() -> None:
    """With a first path that was not its place, Bird counted as in two trees and took Crane."""
    birds = ["Sub|Bird|Osprey", "Animal|Sub|Bird|Osprey"]
    cranes = ["Machine|Heavy|Construction|Crane", "Animal|Sub|Bird|Crane"]

    for lines in ([*birds, *cranes], [*reversed(birds), *cranes]):
        snapped = Vocabulary.from_entries(lines).snap(["Crane", "Osprey"]).keywords
        assert snapped == ["Crane<Construction<Heavy<Machine", "Osprey<Bird<Sub<Animal"]

    cats = ["Animal|Cat|Lion", "Brand|Spot|Tiger", "Animal|Cat|Tiger"]
    snapped = Vocabulary.from_entries(cats).snap(["Tiger", "Lion"]).keywords
    assert snapped == ["Tiger<Spot<Brand", "Lion<Cat<Animal"]


def test_a_parent_takes_the_longest_path_to_its_place() -> None:
    """The first path lacked the root, and the photo lost Animal or went to the sports."""
    lines = ["Sub|Bird|Osprey", "Animal|Sub|Bird|Osprey"]
    in_two_trees = Vocabulary.from_entries([*lines, "Sports|Bird|Shuttlecock"])

    for vocab in (Vocabulary.from_entries(lines), in_two_trees):
        assert vocab.snap(["Bird<Animal"]).keywords == ["Bird<Sub<Animal"]
        assert vocab.snap(["Bird"]).keywords == ["Bird<Sub<Animal"]
    answer = ["Bird<Animal", "Shuttlecock"]
    assert in_two_trees.snap(answer).keywords[0] == "Bird<Sub<Animal"
    # The key of the user's cache stays what it was.
    fingerprint = "Animal|Sub|Bird|Osprey\nSports|Bird|Shuttlecock\nSub|Bird"
    assert in_two_trees.cache_fingerprint() == fingerprint


def test_the_lines_of_a_term_outweigh_the_paths_through_it() -> None:
    """A shoot settles on one line per keyword; another's parents must not undo that."""
    vocab = Vocabulary.from_entries(["Animal|Bird", "Sports|Bird|Shuttlecock"])

    assert vocab.snap(["Bird<Sports"]).keywords == ["Bird<Animal"]


def test_a_shorter_path_to_the_same_leaf_is_no_homonym() -> None:
    """Bird|Crane is a tail of Animal|Bird|Crane: one placement, and the cache key stays."""
    vocab = Vocabulary.from_entries(["Bird|Crane", "Animal|Bird|Crane"])
    assert vocab.homonyms == {}
    plain = Vocabulary.from_entries(["Animal|Bird|Crane"])
    assert vocab.cache_fingerprint() == plain.cache_fingerprint()


def test_own_chains_are_those_of_the_file_whole_or_cut() -> None:
    """A depth limit cuts a chain after the snap; the cut chain is still the vocabulary's."""
    vocab = Vocabulary.from_entries(
        ["Animal|Bird|Crane {Grus}", "Machine|Construction|Crane", "Sky"],
    )
    own = ["Crane<Bird<Animal", "crane<machine", "Bird<Animal"]
    other = ["Crane", "Sky", "Crane<Bird<Wildlife", "Crane<Animal<Bird", "Grus<Bird", "Duck<Bird"]

    assert vocab.own_chains([*own, *other]) == set(own)
    # The photo has the whole of the cut chain, so only that one is left out.
    assert vocab.own_chains(own, ["Machine|Construction|Crane"]) == set(own) - {"crane<machine"}
    # Another catalog's tree, which only passes through "Machine", is no longer copy of it.
    assert vocab.own_chains(own, ["Old|Machine|Crane"]) == set(own)


def test_strict_snaps_an_unknown_leaf_to_its_nearest_known_parent() -> None:
    """A model's Bald Eagle under Animal|Bird keeps Bird instead of dropping the whole keyword."""
    vocab = Vocabulary.from_entries(["Animal|Bird"])
    result = vocab.snap(["Animal|Bird|Bald Eagle"], strict=True)
    assert result.keywords == ["Bird<Animal"]
    assert result.dropped == []
    assert result.unmatched == ["Animal|Bird|Bald Eagle"]


@pytest.mark.parametrize(
    ("keyword", "expected"),
    [
        ("Bald Eagle<Bird<Animal", "Bald Eagle<Bird<Animal<Nature"),
        ("Bald Eagle<Birds<Wildlife", "Bald Eagle<Bird<Animal<Nature"),
        # The unknown levels stay, in their order, and a synonym is a known parent.
        ("Animal|Fish Hawk|Nest|Twig", "Twig<Nest<Osprey<Bird<Animal<Nature"),
        ("Bald Eagle<Raptor<Wildlife", "Bald Eagle<Raptor<Wildlife"),
        ("Bald Eagle", "Bald Eagle"),
    ],
)
def test_an_unknown_leaf_is_filed_under_its_nearest_known_parent(
    keyword: str,
    expected: str,
) -> None:
    """Each new species started a second tree beside the catalog's, with "Birds" and "Animals"."""
    vocab = Vocabulary.from_entries(["Nature|Animal|Bird|Osprey {Fish Hawk}"])

    result = vocab.snap([keyword])

    assert result.keywords == [expected]
    # The near-match report still sees it.
    assert result.unmatched == [keyword]


def test_an_unknown_leaf_follows_its_parent_in_two_trees() -> None:
    """The parent goes where the levels above it say, or else where the rest of the photo does."""
    vocab = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])

    assert vocab.snap(["Hook<Crane<Machine"]).keywords == ["Hook<Crane<Construction<Machine"]
    assert vocab.snap(["Hook<Crane", "Crane<Machine"]).keywords == [
        "Hook<Crane<Construction<Machine",
        "Crane<Construction<Machine",
    ]


def test_prompt_section_lists_hierarchies_without_their_prefixes() -> None:
    """Only the deepest path of a branch is listed, parent-first."""
    vocab = Vocabulary.from_entries(parse_keyword_lines(LIGHTROOM_EXPORT))
    section = vocab.prompt_section()
    assert "- Animal | Bird | Osprey" in section
    assert "- Animal | Mammal | Pet" in section
    assert "- Landscape" in section
    assert "- Animal\n" not in section
    assert "- Animal | Bird\n" not in section


def test_prompt_section_truncates_a_large_catalog() -> None:
    """The block is capped and says how much it left out."""
    vocab = Vocabulary.from_entries([f"Term {i}" for i in range(10)])
    section = vocab.prompt_section(max_entries=3)
    assert "- Term 0" in section
    assert "- Term 3" not in section
    assert "... and 7 more" in section


def test_prompt_section_is_empty_for_an_empty_vocabulary() -> None:
    """Nothing to constrain means nothing added to the prompt."""
    assert Vocabulary().prompt_section() == ""


def test_load_vocabulary_reads_a_file(tmp_path: Path) -> None:
    """A real file round-trips into an indexed vocabulary."""
    path = tmp_path / "keywords.txt"
    path.write_text(LIGHTROOM_EXPORT, encoding="utf-8")
    vocab = load_vocabulary(path)
    assert vocab.match("mallard") == "Mallard"
    assert vocab.chain_for("Mallard") == ["Animal", "Bird", "Mallard"]


def test_load_vocabulary_reads_a_lightroom_csv_export(tmp_path: Path) -> None:
    """The CSV export of the same keywords indexes exactly like the txt one."""
    csv_path = tmp_path / "keywords.csv"
    csv_path.write_text(LIGHTROOM_CSV_EXPORT, encoding="utf-8")
    txt_path = tmp_path / "keywords.txt"
    txt_path.write_text(LIGHTROOM_EXPORT, encoding="utf-8")

    from_csv = load_vocabulary(csv_path)
    from_txt = load_vocabulary(txt_path)

    assert from_csv.terms == from_txt.terms
    assert from_csv.chains == from_txt.chains
    assert from_csv.match("sea hawk") == "Osprey"


def test_lightroom_csv_joins_a_keyword_split_by_a_carriage_return() -> None:
    """A quoted field holding a Windows line break is still one keyword, not two."""
    text = 'Y,Y,Y,N,"Sea\r\nHawk"\nY,Y,Y,N,Bird\n'
    assert extract_lightroom_csv_keywords(text) == "Sea  Hawk\nBird"


def test_lightroom_csv_keeps_a_keyword_that_contains_a_comma() -> None:
    """Lightroom leaves such a keyword unquoted, so the row is joined back up, not truncated."""
    text = (
        "Include On Export,Export Containing Keywords,Export Synonyms,Person Type Keyword,\n"
        "Y,Y,Y,N,City\n"
        "Y,Y,Y,N,\tGdansk, Poland\n"
    )
    assert extract_lightroom_csv_keywords(text) == "City\n\tGdansk, Poland"


def test_lightroom_csv_reads_an_export_without_a_header() -> None:
    """Only a row that names its columns is dropped; a headerless export keeps every keyword."""
    assert extract_lightroom_csv_keywords("Y,Y,Y,N,Animal\nY,Y,Y,N,\tBird\n") == "Animal\n\tBird"


def test_lightroom_csv_keeps_a_single_letter_keyword() -> None:
    """The last field is never mistaken for one more option column."""
    assert extract_lightroom_csv_keywords("Y,Y,Y,N,Animal\nY,Y,Y,N,X\n") == "Animal\nX"


@pytest.mark.parametrize(
    "text",
    [
        "Animal\nBird\nOsprey\n",
        "Gdansk, Poland\nLubeck, Germany\n",
        "Animal|Bird|Osprey\n",
        "",
        "Y,Y,Y,N,Animal\n",
        'Y,Y,Y,N,"' + "a" * 200_000,
    ],
    ids=["plain-list", "terms-with-commas", "paths", "empty", "one-row", "unparsable"],
)
def test_lightroom_csv_ignores_anything_that_is_not_one(text: str) -> None:
    """A plain keyword list is left alone, commas in the terms or not, and so is a broken file."""
    assert extract_lightroom_csv_keywords(text) is None


def test_load_vocabulary_warns_when_the_prompt_lists_a_sliver_of_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prompt lists only the first entries of a huge catalog, so say so once at load time."""
    monkeypatch.setattr("photo_tagger.vocabulary.matcher._PROMPT_MAX_ENTRIES", 1)
    monkeypatch.setattr("photo_tagger.vocabulary.matcher._LARGE_FACTOR", 2)
    path = tmp_path / "keywords.txt"
    path.write_text("Animal\nBird\nOsprey\n", encoding="utf-8")

    events: list[str] = []
    handler = logger.add(lambda message: events.append(message.record["message"]), level="WARNING")
    try:
        load_vocabulary(path)
    finally:
        logger.remove(handler)

    assert "vocabulary_very_large" in events


def test_load_vocabulary_rejects_a_missing_file(tmp_path: Path) -> None:
    """An unreadable path is a clean domain error, not an OSError."""
    with pytest.raises(VocabularyError, match="Could not read"):
        load_vocabulary(tmp_path / "nope.txt")


def test_load_vocabulary_rejects_an_empty_file(tmp_path: Path) -> None:
    """An empty vocabulary would drop every keyword in strict mode, so it fails early."""
    path = tmp_path / "empty.txt"
    path.write_text("# only a comment\n", encoding="utf-8")
    with pytest.raises(VocabularyError, match="no keywords"):
        load_vocabulary(path)


def test_load_vocabulary_rejects_non_utf8_bytes(tmp_path: Path) -> None:
    """A binary file pointed at by mistake reports the encoding, not a traceback."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\xff\xfe\x00\x01Animal")
    with pytest.raises(VocabularyError, match="UTF-8"):
        load_vocabulary(path)


def test_load_vocabulary_rejects_an_oversized_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong (huge) file is refused before it is indexed."""
    monkeypatch.setattr("photo_tagger.vocabulary.keyword_file._MAX_FILE_CHARS", 10)
    path = tmp_path / "big.txt"
    path.write_text("Animal\nBird\nOsprey\nMallard\n", encoding="utf-8")
    with pytest.raises(VocabularyError, match="larger than"):
        load_vocabulary(path)


def test_load_vocabulary_refuses_a_huge_file_without_reading_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit exists so the wrong file never reaches memory, so check the size first."""
    monkeypatch.setattr("photo_tagger.vocabulary.keyword_file._MAX_FILE_CHARS", 10)
    path = tmp_path / "disk-image.bin"
    path.write_bytes(b"x" * 500)

    def refuse_read(*_args: object, **_kwargs: object) -> str:
        message = "the file must be rejected on its size, before any read"
        raise AssertionError(message)

    monkeypatch.setattr(Path, "read_text", refuse_read)

    with pytest.raises(VocabularyError, match="larger than"):
        load_vocabulary(path)


@pytest.mark.parametrize(
    ("plural", "expected"),
    [
        ("berries", "berry"),
        ("churches", "church"),
        ("boxes", "box"),
        ("birds", "bird"),
        ("glass", "glass"),
        ("cactus", "cactus"),
        ("iris", "iris"),
        ("bow ties", "bow tie"),
        ("blue pies", "blue pie"),
        ("as", "as"),
        ("bird s", "bird s"),
        ("s", "s"),
        ("ads", "ad"),
        ("ties", "tie"),
        ("flies", "fly"),
        ("dishes", "dish"),
        # Spectacles, not more than one glass: folding it merged two different keywords.
        ("glasses", "glasses"),
        ("drinking glasses", "drinking glasses"),
        ("buzzes", "buzz"),
        ("lenses", "lens"),
        ("camera lenses", "camera lens"),
        ("movies", "movie"),
        ("news", "news"),
        ("buses", "bus"),
        ("autumn leaves", "autumn leaf"),
        ("leaf", "leaf"),
        ("wolves", "wolf"),
        ("knives", "knife"),
        ("children", "child"),
        ("mice", "mouse"),
        ("cacti", "cactus"),
        ("volcanoes", "volcano"),
    ],
)
def test_singularize_handles_common_endings(plural: str, expected: str) -> None:
    """The naive plural rules only ever build comparison keys, never output."""
    assert _singularize(plural) == expected


def test_loose_key_normalizes_punctuation_and_case() -> None:
    """Punctuation, spacing, and case never distinguish two terms."""
    assert loose_key("Bird-of-Prey") == loose_key("bird of prey")
    assert loose_key("Bird's Nest") == "bird s nest"


# ---------------------------------------------------------------------------
# Languages other than English
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("English", True),
        ("english", True),
        ("British English", True),
        ("en", True),
        ("German", False),
        ("Brazilian Portuguese", False),
        ("Русский", False),
        ("", False),
    ],
)
def test_folds_plurals_recognizes_english_only(language: str, *, expected: bool) -> None:
    """The plural rules are English morphology, so only English opts into them."""
    assert folds_plurals(language) is expected


@pytest.mark.parametrize(
    ("generated", "expected"),
    [
        ("Landschaften", "Landschaft"),  # a plural ending on a long stem
        ("Sonnenuntergänge", None),  # an umlaut plural is no added ending
        ("Fotografie", None),  # a different word that shares the stem
        # A real plural, but on a stem as short as Fotografie's: the rule cannot tell the two apart.
        ("Fotografen", None),
        ("Gräser", None),
        ("Alles", None),  # too short for an ending to mean anything
    ],
)
def test_a_vocabulary_in_another_language_matches_an_added_ending(
    generated: str,
    expected: str | None,
) -> None:
    """
    Without the English plural rules, "Landschaften" matched nothing.

    --vocabulary-strict then dropped the keyword, and otherwise it was written beside the term.
    """
    german = Vocabulary.from_entries(
        ["Landschaft", "Fotograf", "Sonnenuntergang", "Gras", "Alle"],
        fold_plurals=False,
    )
    assert german.match(generated) == expected


def test_german_keeps_words_the_english_plural_rules_would_merge() -> None:
    """German "Alles" is not the plural of "Alle", so the two must stay apart."""
    german = Vocabulary.from_entries(["Alle", "Gras"], fold_plurals=False)

    assert german.match("Alles") is None
    assert german.match("ALLE") == "Alle"
    assert german.match("gras") == "Gras"

    # The same catalog read with the English rules folds a different word onto "Alle".
    english = Vocabulary.from_entries(["Alle", "Gras"])
    assert english.match("Alles") == "Alle"


def test_cyrillic_matches_on_case_and_declared_synonyms() -> None:
    """Case folding is script-neutral; inflections come from the file's own synonyms."""
    russian = Vocabulary.from_entries(
        parse_keyword_lines("Животное\n\tПтица\n\t{птицы}\n\t{птиц}\n"),  # noqa: RUF001
        fold_plurals=False,
    )

    assert russian.match("ПТИЦА") == "Птица"
    assert russian.match("птицы") == "Птица"
    assert russian.match("птиц") == "Птица"
    assert russian.snap(["птицы"]).keywords == ["Птица<Животное"]


def test_loose_key_skips_the_plural_fold_when_asked() -> None:
    """Punctuation and case are still normalized; only the English fold is dropped."""
    assert loose_key("Alles", fold_plurals=False) == "alles"
    assert loose_key("Alles") == "alle"
    # casefold() maps ß to ss, which is Unicode's rule and the useful one here: it unifies the
    # two spellings German itself allows.
    assert loose_key("Straße", fold_plurals=False) == loose_key("Strasse", fold_plurals=False)


def test_load_vocabulary_folds_plurals_only_for_english(tmp_path: Path) -> None:
    """The output language decides how the file is indexed, and is recorded on the result."""
    path = tmp_path / "keywords.txt"
    path.write_text("Alle\nAlles\n", encoding="utf-8")

    german = load_vocabulary(path, output_language="German")
    assert german.fold_plurals is False
    assert german.match("Alles") == "Alles"

    english = load_vocabulary(path)
    assert english.fold_plurals is True


def test_fuzzy_match_measures_the_pair_not_the_query() -> None:
    """Which side is looked up cannot change whether two words are variants."""
    assert fuzzy_key_match("закаты", ["закат"]) == "закат"
    assert fuzzy_key_match("закат", ["закаты"]) == "закаты"
    # Both short: no amount of similarity makes that a safe call.
    assert fuzzy_key_match("alles", ["alle"]) is None
    assert fuzzy_key_match("alle", ["alles"]) is None
    # A different first letter is out regardless of length.
    assert fuzzy_key_match("beagle", ["eagle"]) is None


def test_load_vocabulary_strips_a_byte_order_mark(tmp_path: Path) -> None:
    """A file saved by a Windows editor starts with a BOM; it is not part of the first keyword."""
    listing = tmp_path / "keywords.txt"
    listing.write_bytes(b"\xef\xbb\xbfOsprey\nBird\n")

    vocabulary = load_vocabulary(listing)

    assert vocabulary.terms == ("Osprey", "Bird")
    # Without the strip the match still succeeded but handed back an invisible near-duplicate.
    assert vocabulary.match("ospreys") == "Osprey"


def test_record_dropped_terms_counts_and_stops_at_the_cap() -> None:
    """The tally names the busiest rejects; a run against the wrong file cannot grow it forever."""
    tally: dict[str, int] = {}

    record_dropped_terms(tally, ["Tractor", "Barn", "Tractor"])
    assert tally == {"Tractor": 2, "Barn": 1}

    record_dropped_terms(tally, [f"Term{index}" for index in range(MAX_TRACKED_DROPPED_TERMS)])
    assert len(tally) == MAX_TRACKED_DROPPED_TERMS
    # A term already counted still counts, cap or no cap.
    record_dropped_terms(tally, ["Tractor"])
    assert tally["Tractor"] == 3  # noqa: PLR2004 - two, then one more


def test_fuzzy_match_refuses_a_pair_below_the_cutoff() -> None:
    """The pair "sunset" and "sunrise" shares a start and scores 0.77: two different scenes."""
    assert fuzzy_key_match("sunset", ["sunrise"]) is None


def test_folds_plurals_reads_the_three_letter_code_in_any_case() -> None:
    """--output-language is free text, so "ENG" means English too."""
    assert folds_plurals("ENG")


def test_a_lone_bracket_is_part_of_the_term() -> None:
    """Only a matched pair marks a "do not export" keyword."""
    vocabulary = Vocabulary.from_entries(["[Private", "Draft]"])

    assert vocabulary.terms == ("[Private", "Draft]")


def test_a_gt_only_chain_is_a_hierarchy() -> None:
    """The model's flipped bracket reads as a chain in a vocabulary file too."""
    assert _explicit_chain("Osprey>Bird>Animal") == ["Animal", "Bird", "Osprey"]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (["Y", "Y", "A"], 2),  # The last field is the keyword, even with one letter.
        (["Y", "NY", "x"], 1),  # Two letters are a keyword, not a flag.
        (["Y", "Osprey"], 1),
    ],
)
def test_flag_prefix_len_counts_single_letter_columns(row: list[str], expected: int) -> None:
    """Lightroom's option columns are one letter each, and the keyword is always last."""
    assert _flag_prefix_len(row) == expected


def test_a_csv_export_with_one_flag_column_drops_its_header() -> None:
    """A header row names its columns, so it is no keyword, whatever the number of flags."""
    assert extract_lightroom_csv_keywords("Export,Keyword\nY,Osprey\nY,Bird\n") == "Osprey\nBird"


def test_a_csv_keyword_with_a_line_break_stays_one_keyword() -> None:
    """A quoted field can hold a line break; it becomes a space."""
    text = 'Y,Y,"Sea\nHawk"\nY,Y,Osprey\n'

    assert extract_lightroom_csv_keywords(text) == "Sea Hawk\nOsprey"


def test_a_csv_with_no_keyword_text_is_not_a_lightroom_export() -> None:
    """Flags with blank keywords leave nothing to read, so the plain parser gets the file."""
    assert extract_lightroom_csv_keywords("Y,Y, \nY,Y, \n") is None


def test_an_indented_comment_is_skipped() -> None:
    """A comment can sit under a keyword, indented like a child."""
    entries = parse_keyword_lines("Animal\n    # birds go here\n    Bird\n")

    assert [entry.chain for entry in entries] == [["Animal"], ["Animal", "Bird"]]


def test_a_vocabulary_built_without_plural_folding_keeps_the_plural() -> None:
    """For German, "Alles" and "Alle" are two words, as a term and as a synonym."""
    as_term = Vocabulary.from_entries(["Alles"], fold_plurals=False)
    as_synonym = Vocabulary.from_entries(["Everything {Alles}"], fold_plurals=False)

    assert as_term.match("Alle") is None
    assert as_synonym.match("Alle") is None


def test_the_first_chain_of_equal_length_wins() -> None:
    """The first spelling seen is canonical, and so is the first hierarchy of a leaf."""
    vocabulary = Vocabulary.from_entries(["Raptor|Osprey", "Bird|Osprey"])

    assert vocabulary.chain_for("Osprey") == ["Raptor", "Osprey"]


def test_a_synonym_wins_over_a_term_with_the_same_loose_key() -> None:
    """An exact synonym beats a loose match, so "Hawk" is the catalog's Osprey, not "Hawks"."""
    vocabulary = Vocabulary.from_entries(["Hawks", "Osprey {Hawk}"])

    assert vocabulary.match("hawk") == "Osprey"


def test_a_synonym_matches_loosely() -> None:
    """Punctuation and plurals do not hide a synonym."""
    vocabulary = Vocabulary.from_entries(["Animal|Osprey {Sea Hawk}", "Heron {Grey Heron}"])

    assert vocabulary.match("sea-hawks") == "Osprey"
    assert vocabulary.match("Grey Heron") == "Heron"


def test_snap_goes_on_after_a_blank_keyword() -> None:
    """A blank keyword is skipped, not the end of the list."""
    vocabulary = Vocabulary.from_entries(["Osprey"])

    assert vocabulary.snap(["", "osprey"]).keywords == ["Osprey"]


def test_a_file_at_the_size_limit_loads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    The limit counts characters, and a character can take four bytes.

    Ten four-byte characters are 40 bytes and 10 characters: exactly at both limits.
    """
    monkeypatch.setattr("photo_tagger.vocabulary.keyword_file._MAX_FILE_CHARS", 10)
    path = tmp_path / "vocabulary.txt"
    path.write_text("\U0001d11e" * 10, encoding="utf-8")

    assert load_vocabulary(path).terms == ("\U0001d11e" * 10,)


def test_only_the_first_line_decides_a_csv_export() -> None:
    """A plain list with a comma further down is no CSV: a CSV export has one on every line."""
    assert extract_lightroom_csv_keywords("Osprey\nY,Bird\nY,Fish\n") is None


def test_a_csv_export_after_a_blank_line_is_still_read() -> None:
    """Blank lines before the first row do not hide the export."""
    assert extract_lightroom_csv_keywords("\n\nY,Y,Osprey\nY,Y,Bird\n") == "Osprey\nBird"


def test_an_english_vocabulary_folds_the_plural_of_a_term_and_a_synonym() -> None:
    """A plural term or synonym in the file still matches the singular the model writes."""
    vocabulary = Vocabulary.from_entries(["Birds", "Osprey {Hawks}"])

    assert vocabulary.match("bird") == "Birds"
    assert vocabulary.match("hawk") == "Osprey"


def test_real_term_declared_later_beats_earlier_synonym() -> None:
    """Two-pass registration prevents a synonym from shadowing a real canonical term."""
    vocabulary = Vocabulary.from_entries(["Osprey {Hawk}", "Hawk"])
    assert vocabulary.match("Hawk") == "Hawk"
    assert vocabulary.match("Osprey") == "Osprey"


def test_folds_plurals_accepts_bcp47_english_codes_and_underscores() -> None:
    """BCP-47 English locales fold plurals, and underscores act as word separators."""
    assert folds_plurals("en-US") is True
    assert folds_plurals("en_GB") is True
    assert loose_key("bird_of_prey") == "bird of prey"


def test_punctuation_only_term_does_not_collide_via_empty_loose_key() -> None:
    """Terms with an empty loose key never match unrelated punctuation-only queries."""
    vocabulary = Vocabulary.from_entries(["!!!"])
    assert vocabulary.match("???") is None
    assert vocabulary.match("!!!") == "!!!"


def test_explicit_chain_unwinds_indentation_stack() -> None:
    """An explicit root-level chain resets stale parents from earlier indented blocks."""
    entries = parse_keyword_lines("Animal\n\tBird\nPlace|Beach\n\tSand\n")
    assert [entry.chain for entry in entries] == [
        ["Animal"],
        ["Animal", "Bird"],
        ["Place", "Beach"],
        ["Sand"],
    ]


def test_a_repeated_level_keeps_the_line_s_own_leaf() -> None:
    """Kept first, the repeat ended the chain on "Bird", and the synonym went to "Bird"."""
    vocabulary = Vocabulary.from_entries(["Osprey|Bird|Ospreys {Sea Hawk}"])

    assert vocabulary.match("Sea Hawk") == "Ospreys"
    assert vocabulary.chain_for("Ospreys") == ["Bird", "Ospreys"]


def test_a_one_line_path_files_its_parents_under_their_own_chain() -> None:
    """Bird in Animal|Bird|Osprey is Animal|Bird, as it is on an indented line."""
    vocabulary = Vocabulary.from_entries(parse_keyword_lines("Animal|Bird|Osprey"))

    assert vocabulary.snap(["Bird"]).keywords == ["Bird<Animal"]
    # The parents add nothing to the cache key or the prompt: a longer chain already holds them.
    assert vocabulary.cache_fingerprint() == "Animal|Bird|Osprey"


def test_a_decomposed_accent_matches_the_composed_letter() -> None:
    """A keyword typed with a combining accent (e then U+0301) is the same word as one with é."""
    composed = unicodedata.normalize("NFC", "Café")
    vocabulary = Vocabulary.from_entries([composed])

    assert vocabulary.match(unicodedata.normalize("NFD", composed)) == composed


def test_tabs_and_spaces_nest_a_vocabulary_the_same_way() -> None:
    """A tab counted as one space, so a file mixing them put a child under the wrong parent."""
    text = "Animal\n\tBird\n        Osprey\n    Fish\n"

    vocabulary = Vocabulary.from_entries(parse_keyword_lines(text))

    assert vocabulary.chains["osprey"] == ["Animal", "Bird", "Osprey"]
    assert vocabulary.chains["fish"] == ["Animal", "Fish"]


def test_a_word_with_a_fixed_singular_matches_its_plural() -> None:
    """The rules read "lens" as a plural and made it "len", so "Lens" never matched "Lenses"."""
    from photo_tagger.vocabulary.keys import _FIXED_SINGULAR, loose_key  # noqa: PLC0415

    for plural, singular in _FIXED_SINGULAR.items():
        assert loose_key(plural) == loose_key(singular) == singular, plural


def test_a_missing_accent_still_finds_its_term() -> None:
    """A model that writes "Sao Paulo" or "Cafe" means the term the vocabulary spells with one."""
    vocab = Vocabulary.from_entries(["Place|São Paulo", "Food|Café"], fold_plurals=False)
    assert vocab.match("Sao Paulo") == "São Paulo"
    assert vocab.match("cafe") == "Café"
    assert vocab.match("Cafés") is None  # no plural folding outside English


def test_an_accent_that_tells_two_terms_apart_is_kept() -> None:
    """Where the vocabulary holds both spellings, neither may stand for the other."""
    vocab = Vocabulary.from_entries(["Time|Año", "Body|Ano"], fold_plurals=False)
    assert vocab.match("año") == "Año"
    assert vocab.match("ano") == "Ano"
    assert vocab.match("áno") is None


def test_an_accent_folds_in_english_with_its_plural() -> None:
    """Both rules apply together: "Cafes" is the plural of "Café" without the accent."""
    vocab = Vocabulary.from_entries(["Food|Café"])
    assert vocab.match("Cafes") == "Café"


def test_snap_names_every_unmatched_keyword_kept_or_dropped() -> None:
    """The near-match report needs the misses of a run that is not strict as well."""
    vocab = Vocabulary.from_entries(["Animal|Bird"])

    loose = vocab.snap(["Bird", "Ospray<Bird"])
    strict = vocab.snap(["Bird", "Ospray<Bird", "Tractor"], strict=True)

    assert loose.unmatched == ["Ospray<Bird"]
    # Strict mode keeps the parent of "Ospray<Bird", but the leaf still had no term.
    assert strict.unmatched == ["Ospray<Bird", "Tractor"]
    assert strict.dropped == ["Tractor"]


def test_near_matches_takes_the_busiest_keywords_first_and_stops_at_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One lookup per distinct keyword, the most frequent first, and a bounded report."""
    # cspell:ignore Herron Pelikan - the typos the report is for.
    monkeypatch.setattr(matcher, "MAX_REPORTED_NEAR_MATCHES", 2)
    vocab = Vocabulary.from_entries(["Osprey", "Heron", "Pelican"])

    found = near_matches(vocab, {"Ospray": 1, "Herron": 5, "Tractor": 9, "Pelikan": 3})

    assert found == {"Herron": "Heron", "Pelikan": "Pelican"}


def test_near_match_skips_a_keyword_the_vocabulary_matches() -> None:
    """A keyword that snaps is no gap in the catalog."""
    assert Vocabulary.from_entries(["Osprey"]).near_match("ospreys") is None
    assert Vocabulary.from_entries(["Osprey"]).near_match("") is None


# cspell:disable - words of scripts the spell checker has no dictionary for.
def test_loose_key_keeps_the_combining_marks_of_a_script() -> None:
    """Python's word class leaves marks out: they must not turn into spaces."""
    assert loose_key("पक्षी", fold_plurals=False) == "पक्षी"
    assert loose_key("ป่า", fold_plurals=False) == "ป่า"
    assert loose_key("Bird-of-Prey") == "bird of prey"


@pytest.mark.parametrize("other", ["की", "के", "क"])
def test_a_devanagari_vowel_sign_tells_two_words_apart(other: str) -> None:
    """Each of these is another word than "कि", and none may snap to it."""
    vocab = Vocabulary.from_entries(["कि"], fold_plurals=False)
    assert vocab.match("कि") == "कि"
    assert vocab.match(other) is None


def test_a_thai_tone_mark_tells_two_words_apart() -> None:
    """The Thai words for forest and for to throw differ by one tone mark."""
    vocab = Vocabulary.from_entries(["ป่า"], fold_plurals=False)
    assert vocab.match("ปา") is None
    assert vocab.match("ป่า") == "ป่า"


def test_a_plain_arabic_or_hebrew_word_finds_the_pointed_entry() -> None:
    """Harakat and niqqud are often left out; that is the accent tier's job."""
    vocab = Vocabulary.from_entries(["كَلْب", "שָׁלוֹם"], fold_plurals=False)
    assert vocab.match("كلب") == "كَلْب"
    assert vocab.match("שלום") == "שָׁלוֹם"
    assert vocab.match("كَلْب") == "كَلْب"


def test_a_hindi_word_without_its_dot_finds_the_entry() -> None:
    """The dot under a letter is often left out, as an accent is."""
    vocab = Vocabulary.from_entries(["बाज़ार"], fold_plurals=False)
    assert vocab.match("बाजार") == "बाज़ार"


def test_the_selector_in_an_emoji_is_no_part_of_a_word() -> None:
    """Kept as a mark, it was the whole key of each emoji, so a heart matched a sun."""
    vocab = Vocabulary.from_entries(["❤️", "Sunset", "葛城"])
    assert vocab.match("❤️") == "❤️"
    assert vocab.match("☀️") is None
    assert vocab.match("Sunset 🏖️") == "Sunset"
    assert vocab.match("葛\U000e0100城") == "葛城"


def test_a_term_typed_two_ways_is_one_term() -> None:
    """An accent typed as its own mark is the same letter: no second prompt line or fingerprint."""
    split = Vocabulary.from_entries(["Café", "Cafe\u0301"])
    assert split.terms == ("Café",)
    assert split.cache_fingerprint() == Vocabulary.from_entries(["Café"]).cache_fingerprint()
    assert split.match("CAFE\u0301") == "Café"


def test_a_synonym_and_a_chain_are_found_through_either_spelling() -> None:
    """The synonym index and the chain index use the same key as the term index."""
    vocab = Vocabulary.from_entries(["Animal|Café {Bistro\u0301}", "Cafe\u0301|Latte"])
    assert vocab.match("Bistro\u0301") == "Café"
    assert vocab.chain_for("Cafe\u0301") == ["Animal", "Café"]


@pytest.mark.parametrize(
    ("entry", "plural"),
    [
        ("Brownie", "brownies"),
        ("Quiz", "quizzes"),
        ("Axe", "axes"),
        ("Iris", "irises"),
        ("Calorie", "calories"),
        ("Canvas", "canvases"),
        ("Atlas", "atlases"),
        ("Animal|Bird|Cookie", "Cookies"),
    ],
)
def test_a_plural_finds_its_term_whichever_way_the_ending_folds(entry: str, plural: str) -> None:
    """The plural rules pick one singular, which was the wrong one for these words."""
    vocab = Vocabulary.from_entries([entry])
    assert vocab.match(plural) == entry.rsplit("|", 1)[-1]


@pytest.mark.parametrize(
    ("entry", "keyword"),
    [
        ("To", "toes"),
        ("Glass", "glasses"),
        ("Len", "lenses"),
        ("Brown", "brownies"),
        ("Qui", "quizzes"),
        ("US", "uses"),
        ("CA", "cases"),
        ("Corps", "corpses"),
        ("Tens", "tenses"),
        ("Brows", "browses"),
    ],
)
def test_the_other_singulars_never_match_a_different_word(entry: str, keyword: str) -> None:
    """The extra tries only add hits for real singulars of the word."""
    assert Vocabulary.from_entries([entry]).match(keyword) is None


def test_the_other_singulars_stay_off_for_other_languages() -> None:
    """German plurals are not folded, so nothing is tried for them either."""
    assert Vocabulary.from_entries(["Axe"], fold_plurals=False).match("axes") is None
    assert Vocabulary.from_entries(["Axes"], fold_plurals=False).match("axe") is None


# Plurals whose first singular by the rules is no word ("magpy", "octopuse", "hoove").
_HARD_PLURALS = [
    ("Magpie", "Magpies"),
    ("Brownie", "Brownies"),
    ("Avalanche", "Avalanches"),
    ("Axe", "Axes"),
    ("Octopus", "Octopuses"),
    ("Walrus", "Walruses"),
    ("Virus", "Viruses"),
    ("Canvas", "Canvases"),
    ("Iris", "Irises"),
    ("Rhinoceros", "Rhinoceroses"),
    ("Quiz", "Quizzes"),
    ("Mosquito", "Mosquitoes"),
    ("Tornado", "Tornadoes"),
    ("Buffalo", "Buffaloes"),
    ("Flamingo", "Flamingoes"),
    ("Hoof", "Hooves"),
    ("Thief", "Thieves"),
    ("Sea Magpie", "Sea Magpies"),
    ("Man", "Men"),
    ("Woman", "Women"),
    ("Old Man", "Old Men"),
    ("Fisherman", "Fishermen"),
    ("Snowman", "Snowmen"),
    ("Policewoman", "Policewomen"),
]


@pytest.mark.parametrize(("singular", "plural"), _HARD_PLURALS)
def test_a_plural_and_its_singular_are_one_concept_both_ways(singular: str, plural: str) -> None:
    """Whichever form the file, the shoot, or the library uses most, the other one follows it."""
    for kept, other in ((singular, plural), (plural, singular)):
        assert Vocabulary.from_entries([kept]).match(other) == kept
        assert Vocabulary.from_entries([f"Osprey {{{kept}}}"]).match(other) == "Osprey"

        shoot = build_session_vocabulary([[kept], [kept], [other]])
        assert shoot.terms == (kept,)
        assert shoot.match(other) == kept

        # The parent is spelled the losing way under one photo's keyword, and must not vanish.
        census = KeywordCensus()
        census.add([kept], weight=3)
        census.add([other, "Nest"], weight=2)
        result = trim(census)
        assert sorted(result.kept) == sorted([kept, "Nest"])
        rendered = render_vocabulary(result)
        assert rendered == "".join(f"{line}\n" for line in sorted([kept, f"{kept}|Nest"]))
        assert Vocabulary.from_entries(parse_keyword_lines(rendered)).match(other) == kept


@pytest.mark.parametrize(
    ("entry", "keyword"),
    [
        ("Cases", "CA"),
        ("Uses", "US"),
        ("Corpses", "Corps"),
        ("Tenses", "Tens"),
        ("Curses", "Curs"),
        ("Toes", "To"),
        ("Caves", "Cafe"),
        ("Glasses", "Glass"),
        ("Brownies", "Brown"),
        ("Omen", "Oman"),
        ("Ramen", "Raman"),
    ],
)
def test_a_plural_term_is_not_found_by_a_different_word(entry: str, keyword: str) -> None:
    """The reverse lookup takes real singulars only, and the shoot and the trim agree with it."""
    assert Vocabulary.from_entries([entry]).match(keyword) is None
    assert len(build_session_vocabulary([[entry, keyword]]).terms) == 2  # noqa: PLR2004 - both stay
    census = KeywordCensus()
    census.add_photo([[entry], [keyword]])
    assert len(trim(census, TrimRules(min_uses=1)).kept) == 2  # noqa: PLR2004 - both stay


def test_a_chain_of_two_forms_of_a_word_keeps_its_cache_fingerprint() -> None:
    """The fingerprint is part of the cache key, so a new plural must not empty a user's cache."""
    chain = "People|Women|Woman"

    assert Vocabulary.from_entries([chain]).cache_fingerprint() == chain


def test_a_plural_stays_with_the_singular_the_rules_pick_first() -> None:
    """
    "Axes" goes with "Ax" where both are there, so "Axe" stays a keyword of its own.

    One concept of all three would drop a spelling that the written file no longer matches.
    """
    census = KeywordCensus()
    for term, uses in {"Axe": 5, "Ax": 4, "Axes": 3}.items():
        census.add([term], weight=uses)

    assert trim(census).kept == ["Axe", "Ax"]


def test_a_shoot_keeps_two_forms_that_the_user_vocabulary_lists_apart() -> None:
    """A catalog with both "Magpie" and "Magpies" means two keywords."""
    catalog = Vocabulary.from_entries(["Magpie", "Magpies"])

    shoot = build_session_vocabulary([["Magpie"], ["Magpies"]], user_vocabulary=catalog)

    assert set(shoot.terms) == {"Magpie", "Magpies"}
