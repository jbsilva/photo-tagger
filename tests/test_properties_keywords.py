"""
Property-based tests for the keyword merge: what holds for every input, not only the listed ones.

``test_keywords.py`` pins known shapes. These generate keywords from the parts that matter to the
merge (case, spacing, the ``<`` and ``>`` of a chain, the ``|`` of a Lightroom path, letters outside
ASCII) and check the promises a re-tag relies on: the photo keeps what it had, nothing is written
twice, and a second run with the same answer changes nothing.
"""

import copy

from hypothesis import (
    given,
    strategies as st,
)

from photo_tagger.keywords import (
    dedupe_keywords,
    fold_key,
    merge_keywords,
    parse_hierarchical_keyword,
)
from photo_tagger.models import KeywordSet


# Letters in both cases, a few outside ASCII (casefold turns "ß" into "ss"), an accent inside its
# letter and as a mark of its own, spacing, and the "|" of a Lightroom path, which the model
# sometimes writes inside a level.
_LETTERS = [*"abcABCßSsÉé鳥 |", "e\u0301", "E\u0301"]
_WORD = st.lists(st.sampled_from(_LETTERS), max_size=6).map("".join)
# A keyword as the model writes it: flat, or a chain with "<" (sometimes ">") between the levels.
keywords = st.lists(_WORD, min_size=1, max_size=4).flatmap(
    lambda parts: st.sampled_from(["<", ">"]).map(lambda sep: sep.join(parts)),
)
# A Lightroom path, as the photo may already carry it.
paths = st.lists(_WORD, min_size=1, max_size=4).map("|".join)
keyword_sets = st.builds(
    KeywordSet,
    subject=st.lists(_WORD.map(str.strip).filter(bool), max_size=5),
    hierarchical=st.lists(paths, max_size=4),
    weighted=st.lists(_WORD.map(str.strip).filter(bool), max_size=5),
)


def _folded(values: list[str]) -> list[str]:
    return [fold_key(value) for value in values]


def _spaced(value: str) -> str:
    return fold_key(" ".join(value.split()))


@given(st.text())
def test_a_parsed_keyword_has_no_blank_level_and_no_bracket(keyword: str) -> None:
    """The Lightroom path and the flat list agree, and no level is blank or holds a bracket."""
    path, levels = parse_hierarchical_keyword(keyword)

    assert path == "|".join(levels)
    assert all(level.strip() for level in levels)
    assert not any(char in level for char in "<>|" for level in levels)


@given(st.lists(st.text()))
def test_dedupe_keeps_the_first_spelling_of_each_term_once(values: list[str]) -> None:
    """Each non-blank term survives once, in first-seen order; a second pass changes nothing."""
    out = dedupe_keywords(values)

    assert len(set(_folded(out))) == len(out)
    assert {fold_key(v.strip()) for v in values if v.strip()} == set(_folded(out))
    assert dedupe_keywords(out) == out


@given(keyword_sets, st.lists(keywords, max_size=6))
def test_the_merge_never_changes_its_input(existing: KeywordSet, new: list[str]) -> None:
    """The caller's KeywordSet and list are the same after the merge."""
    before = copy.deepcopy((existing, new))

    merge_keywords(existing, new)

    assert (existing, new) == before


@given(keyword_sets, st.lists(keywords, max_size=6))
def test_the_photo_keeps_what_it_had(existing: KeywordSet, new: list[str]) -> None:
    """The merge only appends: the old subject, weighted, and path lists lead the new ones."""
    merged = merge_keywords(existing, new)
    old_paths = list(existing.hierarchical)

    assert merged.subject[: len(existing.subject)] == existing.subject
    assert merged.weighted[: len(existing.weighted)] == existing.weighted
    assert merged.hierarchical[: len(old_paths)] == old_paths


@given(keyword_sets, st.lists(keywords, max_size=6))
def test_the_merge_adds_no_duplicate(existing: KeywordSet, new: list[str]) -> None:
    """What the merge appends to a view is new to that view, and new only once."""
    merged = merge_keywords(existing, new)
    old_paths = list(existing.hierarchical)

    for old, out in [
        (existing.subject, merged.subject),
        (existing.weighted, merged.weighted),
        (old_paths, merged.hierarchical),
    ]:
        added = _folded(out[len(old) :])
        assert len(set(added)) == len(added)
        assert not set(added) & set(_folded(old))


@given(keyword_sets, st.lists(keywords, max_size=6))
def test_every_level_of_a_new_keyword_lands_in_the_subject(
    existing: KeywordSet,
    new: list[str],
) -> None:
    """
    No level of a generated chain is lost: each one is a flat keyword after the merge.

    Spacing is compared collapsed, because a lowercase level is capitalized word by word.
    """
    merged = merge_keywords(existing, new)
    subject = {_spaced(keyword) for keyword in merged.subject}

    for keyword in new:
        _, levels = parse_hierarchical_keyword(keyword)
        assert {_spaced(level) for level in levels} <= subject


@given(st.lists(keywords, max_size=6))
def test_every_new_path_comes_with_its_parents(new: list[str]) -> None:
    """Lightroom needs "A|B" next to "A|B|C", so the merge writes every parent path it implies."""
    merged = merge_keywords(KeywordSet(), new)
    written = set(_folded(merged.hierarchical))

    for path in merged.hierarchical:
        levels = path.split("|")
        assert {fold_key("|".join(levels[:depth])) for depth in range(2, len(levels))} <= written


@given(keyword_sets, st.lists(keywords, max_size=6), st.lists(keywords, max_size=3))
def test_a_second_run_with_the_same_answer_changes_nothing(
    existing: KeywordSet,
    new: list[str],
    fixed: list[str],
) -> None:
    """A re-tag that gets the same keywords back must not grow any list on the photo."""
    answer = [*new, *fixed]
    once = merge_keywords(existing, answer, fixed=fixed)

    assert merge_keywords(once, answer, fixed=fixed) == once
