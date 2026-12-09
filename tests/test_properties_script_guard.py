"""
Property-based tests for the mixed-script check, over any text Unicode can spell.

The check reads the dominant script from the text itself, so its rules hold for every input: it
never raises, a finding always names text in another script, and a clean single-script answer is
never flagged.
"""

import string
from random import Random

from hypothesis import (
    given,
    strategies as st,
)

from photo_tagger.script_guard import _MAX_TERMS, _SCRIPTS, find_foreign_script, script_family


_FAMILIES = (_SCRIPTS - {"HIRAGANA", "KATAKANA", "HANGUL"}) | {"CJK"}

# Text that mixes scripts often: Latin, Cyrillic, Greek, Han, kana, and Hangul, plus the marks,
# digits, spaces, and punctuation that sit between the words.
_MIXED_ALPHABET = "abcXYZ" + "абв" + "αβ" + "陶笛鳥ひらカナ한글" + "́ 1,.-"
mixed_texts = st.lists(st.text(alphabet=_MIXED_ALPHABET, max_size=30), max_size=4)


@given(st.characters())
def test_a_character_has_one_known_family_or_none(char: str) -> None:
    """script_family names a known writing system, or None; it never raises on any code point."""
    assert script_family(char) in {*_FAMILIES, None}


@given(st.lists(st.text(), max_size=4))
def test_the_check_never_raises_on_any_text(texts: list[str]) -> None:
    """Any text Unicode can spell gives a finding or None."""
    finding = find_foreign_script(texts)

    assert finding is None or finding.dominant in _FAMILIES


@given(mixed_texts)
def test_a_finding_names_only_text_in_another_script(texts: list[str]) -> None:
    """Each reported term holds a letter of another script, and no letter of the dominant one."""
    finding = find_foreign_script(texts)
    if finding is None:
        return

    assert 0 < len(finding.terms) <= _MAX_TERMS
    assert len(set(finding.terms)) == len(finding.terms)
    for term in finding.terms:
        families = {script_family(char) for char in term} - {None}
        assert families
        assert finding.dominant not in families


@given(st.lists(st.text(alphabet=string.ascii_letters + string.digits + " ,.-'!?"), max_size=4))
def test_plain_latin_text_is_never_flagged(texts: list[str]) -> None:
    """One script with digits and punctuation around it is one language, whatever the words."""
    assert find_foreign_script(texts) is None


@given(mixed_texts, st.randoms(use_true_random=False))
def test_the_order_of_the_texts_does_not_change_the_dominant_script(
    texts: list[str],
    rng: Random,
) -> None:
    """The texts are weighed as one pool, so their order cannot change which script leads."""
    shuffled = list(texts)
    rng.shuffle(shuffled)

    before, after = find_foreign_script(texts), find_foreign_script(shuffled)

    assert (before and before.dominant) == (after and after.dominant)
