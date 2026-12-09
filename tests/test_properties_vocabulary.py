"""
Property-based tests for the controlled vocabulary: the file parser, the matcher, and the snap.

A vocabulary file is whatever the user exported or typed, and the keywords to snap are whatever the
model wrote. The rules here hold for both: the parser never raises and never makes a blank level,
the matcher only answers with a term of the vocabulary, and a snap done twice is a snap done once.
"""

from hypothesis import (
    given,
    strategies as st,
)

from photo_tagger.vocabulary import Vocabulary, loose_key, parse_keyword_lines


# Words that collide under the loose key: case, plurals, hyphens, and letters outside ASCII. The
# random words use the letters of the plural endings ("s", "es", "ies", "y").
_WORD = st.sampled_from(
    ["Osprey", "ospreys", "Bird", "birds", "Bird-of-Prey", "bird of prey", "Animal", "Ä", "ä"],
) | st.text(alphabet="abc" + "ies" + "y" + "BCS" + "- ", min_size=1, max_size=8)
# A vocabulary line: a plain term, a Lightroom path, a leaf-first chain, or synonyms in braces.
_LINE = st.one_of(
    _WORD,
    st.lists(_WORD, min_size=2, max_size=3).map("|".join),
    st.lists(_WORD, min_size=2, max_size=3).map("<".join),
    st.tuples(_WORD, _WORD).map(lambda pair: f"{pair[0]} {{{pair[1]}}}"),
)
vocabularies = st.lists(_LINE, min_size=1, max_size=8).map(Vocabulary.from_entries)
generated = st.lists(_WORD | st.lists(_WORD, min_size=2, max_size=3).map("<".join), max_size=6)
# A vocabulary file: indented lines, comments, brackets, braces, and blank lines.
_FILE_LINE = _LINE | st.sampled_from(["# x", "[Private]", "{Alias}", ""])
file_texts = st.lists(
    st.tuples(st.sampled_from(["", "  ", "\t", "    "]), _FILE_LINE),
    max_size=10,
).map(lambda rows: "\n".join(indent + line for indent, line in rows))


@given(st.text())
def test_the_loose_key_is_stable(term: str) -> None:
    """A key made from a key is the same key, or a lookup would depend on how often it ran."""
    key = loose_key(term)

    assert loose_key(key) == key


@given(file_texts)
def test_a_vocabulary_file_parses_without_a_blank_level(text: str) -> None:
    """Every entry has a chain, and no level of it is blank."""
    for entry in parse_keyword_lines(text):
        assert entry.chain
        assert all(level.strip() for level in entry.chain)


@given(st.text())
def test_the_parser_never_raises_on_any_text(text: str) -> None:
    """A file of any content parses into entries, possibly none."""
    assert isinstance(parse_keyword_lines(text), list)


@given(vocabularies)
def test_every_term_matches_itself(vocabulary: Vocabulary) -> None:
    """Each term of the vocabulary is its own canonical spelling, in any case."""
    for term in vocabulary.terms:
        assert vocabulary.match(term) == term
        assert vocabulary.match(term.upper()) is not None


@given(vocabularies, st.text(max_size=12))
def test_a_match_is_always_a_term_of_the_vocabulary(vocabulary: Vocabulary, term: str) -> None:
    """The matcher never invents a spelling: it answers with a term, or with None."""
    assert vocabulary.match(term) in {*vocabulary.terms, None}


@given(vocabularies, generated, st.booleans())
def test_a_snap_done_twice_is_a_snap_done_once(
    vocabulary: Vocabulary,
    keywords: list[str],
    strict: bool,  # noqa: FBT001 - a generated value, not a switch.
) -> None:
    """Snapping the snapped keywords again changes nothing, so a re-run writes the same terms."""
    once = vocabulary.snap(keywords, strict=strict)
    twice = vocabulary.snap(once.keywords, strict=strict)

    assert twice.keywords == once.keywords
    assert not twice.dropped


@given(vocabularies, generated)
def test_a_strict_snap_keeps_only_vocabulary_terms(
    vocabulary: Vocabulary,
    keywords: list[str],
) -> None:
    """In strict mode each keyword left ends in a term; the rest is reported, not lost."""
    result = vocabulary.snap(keywords, strict=True)

    for keyword in result.keywords:
        assert keyword.split("<")[0] in vocabulary.terms
    kept_or_dropped = len(result.keywords) + len(result.dropped)
    assert kept_or_dropped <= len([keyword for keyword in keywords if keyword.strip()])
    assert len({keyword.casefold() for keyword in result.keywords}) == len(result.keywords)
