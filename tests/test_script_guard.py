"""Tests for the mixed-writing-system check in photo_tagger.script_guard."""

import pytest

from photo_tagger.models import InferenceResult
from photo_tagger.script_guard import (
    _MAX_TERMS,
    find_foreign_script,
    find_in_result,
    script_family,
    scripts_in,
)


@pytest.mark.parametrize(
    ("char", "expected"),
    [
        ("a", "LATIN"),
        ("é", "LATIN"),  # e with acute
        ("ß", "LATIN"),  # sharp s
        ("Ａ", "LATIN"),  # fullwidth A, same script
        ("Ж", "CYRILLIC"),
        ("ω", "GREEK"),
        ("陶", "CJK"),
        ("あ", "CJK"),  # kana and Han are one writing system here
        ("ア", "CJK"),
        ("ｱ", "CJK"),  # halfwidth katakana
        ("가", "CJK"),  # hangul
        ("ا", "ARABIC"),
        ("ก", "THAI"),
        ("5", None),
        (" ", None),
        ("<", None),
        ("\U0001f986", None),  # emoji
        ("µ", None),  # MICRO SIGN is an Ll with no script
        ("ª", None),  # FEMININE ORDINAL INDICATOR likewise
        ("\x00", None),  # unnamed code point
        ("\uff70", "CJK"),  # halfwidth prolonged sound mark
    ],
)
def test_script_family_reads_the_writing_system_off_the_character(
    char: str,
    expected: str | None,
) -> None:
    """Letters report their script (kana folded into CJK); everything else reports none."""
    assert script_family(char) == expected


def test_a_loanword_left_untranslated_is_found() -> None:
    """The case this module exists for: one CJK word inside otherwise English metadata."""
    finding = find_foreign_script(
        [
            "Decorated陶笛 with Geometric Pattern",
            "A陶笛 with a geometric pattern in red, green, and black on a plain surface.",
            "陶笛<Wind Instrument<Music Instrument",
        ],
    )
    assert finding is not None
    assert finding.dominant == "LATIN"
    assert finding.terms == ["陶笛"]


def test_clean_english_is_not_flagged() -> None:
    """Text in one script has no minority to report."""
    assert (
        find_foreign_script(["Ocarina with Geometric Pattern", "Ocarina<Wind Instrument"]) is None
    )


def test_a_greek_letter_in_a_camera_or_unit_name_is_no_foreign_word() -> None:
    """Sony's alpha 7 and 50 micrometers are English; a Greek word next to them still counts."""
    alpha, beta, mu, logos = "\u03b1", "\u03b2", "\u03bc", "\u03bb\u03cc\u03b3\u03bf\u03c2"
    titles = [f"Sony {alpha}7IV", f"50{mu}m Mesh", f"{beta}-carotene", f"{mu}4/3 Lens"]
    assert find_foreign_script(titles) is None
    finding = find_foreign_script([f"Sony {alpha}7IV with a {logos} Engraving on the Lens Cap"])
    assert finding is not None
    assert finding.terms == [logos]


@pytest.mark.parametrize(
    "title",
    ["7\u03b1 Camera Body", "A Mesh of 50 \u03bcm Steel"],
    ids=["a digit before it", "a Latin letter after it"],
)
def test_one_neighbor_makes_a_greek_letter_a_symbol(title: str) -> None:
    """The letter is part of a name or a unit when one side of it is, at the start of a text too."""
    assert find_foreign_script([title]) is None


@pytest.mark.parametrize(
    ("title", "term"),
    [
        ("Route 7 \u03b1 4 on the Old Map", "\u03b1"),
        ("House \u03b1\u03b27 on the Old Map", "\u03b1\u03b2"),
    ],
    ids=["a letter that stands alone", "a word against a digit"],
)
def test_other_greek_in_an_english_title_is_foreign(title: str, term: str) -> None:
    """Only a single letter that touches a digit or a Latin letter is a symbol."""
    finding = find_foreign_script([title])
    assert finding is not None
    assert finding.terms == [term]


def test_accented_latin_is_not_a_foreign_script() -> None:
    """A language is not another script just because it uses diacritics."""
    assert find_foreign_script(["Café Terrace", "Ausstellung für Straßenfoto"]) is None


def test_japanese_output_is_not_flagged_against_itself() -> None:
    """Japanese mixes Han with kana in ordinary prose; that is one writing system, not a defect."""
    assert find_foreign_script(["白い机の上の陶笛"]) is None


def test_brand_names_in_latin_do_not_outweigh_the_japanese_around_them() -> None:
    """A CJK character carries about a word's worth, so it counts for more than one Latin letter."""
    finding = find_foreign_script(["キヤノン EOS R5 Mark II ボディ"])
    assert finding is not None
    assert finding.dominant == "CJK"


@pytest.mark.parametrize(
    "text",
    [
        "白いTシャツを着た男性",
        "一辆黑色SUV停在路边",
        "N서울타워 야경",
        "Изба и SUV в лесу",
        "キヤノン EOS R5 II ボディ",
    ],
)
def test_a_latin_abbreviation_is_part_of_a_text_in_another_script(text: str) -> None:
    """T-shirt, SUV, and N Seoul Tower are spelled so, and each one paid for a repair call."""
    assert find_foreign_script([text]) is None


def test_an_english_word_in_a_japanese_title_still_flags() -> None:
    """Only the word is named, not the abbreviation beside it."""
    finding = find_foreign_script(["白いTシャツを着た男性とSUV", "海辺のsunsetを眺める人々"])
    assert finding is not None
    assert finding.dominant == "CJK"
    assert finding.terms == ["sunset"]


def test_an_abbreviation_that_ties_a_short_text_does_not_hide_a_word() -> None:
    """Six letters against six read as bilingual, and the word left in English was not named."""
    finding = find_foreign_script(["SUV в лесу и car"])
    assert finding is not None
    assert finding.dominant == "CYRILLIC"
    assert finding.terms == ["car"]


def test_a_long_word_in_capitals_is_no_abbreviation() -> None:
    """A model that shouts an English word still left it untranslated."""
    finding = find_foreign_script(["海辺の美しいSUNSETを眺める人々"])
    assert finding is not None
    assert finding.terms == ["SUNSET"]


def test_the_shortest_word_and_the_longest_abbreviation_are_told_apart() -> None:
    """Two small letters are a word; five capitals are still an abbreviation."""
    finding = find_foreign_script(["Изба of UNHCR в лесу"])
    assert finding is not None
    assert finding.terms == ["of"]


def test_an_accent_typed_apart_does_not_cut_a_letter_off_a_word() -> None:
    """Its first letter stood alone before the accent, and was dropped as an abbreviation."""
    finding = find_foreign_script(["Изба E\u0301cole в лесу"])
    assert finding is not None
    assert finding.terms == ["\u00c9cole"]


def test_abbreviations_still_count_for_an_english_text() -> None:
    """Left out before the weighing, they would hand this title to the one word in Chinese."""
    finding = find_foreign_script(["USB, HDMI, SUV, 4K TV 插座"])
    assert finding is not None
    assert finding.dominant == "LATIN"
    assert finding.terms == ["插座"]


def test_abbreviations_alone_are_text_in_latin() -> None:
    """With no other script beside them they are the text: dropped, it read as one of no letters."""
    result = InferenceResult(title="HDMI", description="", keywords=["USB", "4K"])

    assert scripts_in(result) == {"LATIN": 8}


def test_a_keyword_alone_can_raise_the_flag() -> None:
    """The fields are judged as one pool, so a clean title does not hide a mixed keyword."""
    finding = find_foreign_script(
        [
            "Ocarina with Geometric Pattern",
            "An ocarina rests on a plain white surface.",
            "陶笛<Wind Instrument",
        ],
    )
    assert finding is not None
    assert finding.terms == ["陶笛"]


def test_an_even_split_is_read_as_bilingual_rather_than_broken() -> None:
    """With the top two scripts tied there is no minority; calling one of them wrong is a guess."""
    # Nine Latin letters weigh what three CJK characters do (see _CJK_WEIGHT).
    assert find_foreign_script(["Clay Flute", "陶" * 3]) is None


def test_the_minority_is_decided_by_count_not_by_script() -> None:
    """Nothing here privileges Latin: a stray English keyword in Russian output flags too."""
    finding = find_foreign_script(["Изба в лесу", "Log"])
    assert finding is not None
    assert finding.dominant == "CYRILLIC"
    assert finding.terms == ["Log"]


def test_runs_are_reported_once_in_the_order_they_appear() -> None:
    """A term repeated across fields is one thing to look at, not three."""
    sushi, tempura = "寿司", "天ぷら"
    finding = find_foreign_script(
        [
            f"{sushi} and {tempura}",
            f"A plate of {sushi} on a wooden board beside a bowl.",
            f"{sushi}<Food",
        ],
    )
    assert finding is not None
    assert finding.terms == [sushi, tempura]


def test_a_combining_mark_stays_on_the_letter_it_modifies() -> None:
    """A decomposed accent extends its run instead of cutting the term in two."""
    accented = "р́"  # Cyrillic er plus a combining acute
    finding = find_foreign_script(["Moscow Winter Trip Photo Album", f"Reka {accented}"])
    assert finding is not None
    assert finding.terms == [accented]


def test_the_reported_terms_are_capped() -> None:
    """A thoroughly confused answer cannot fill a CSV cell or a repair prompt."""
    keywords = [f"Keyword {n} {'а' * (n + 1)}" for n in range(_MAX_TERMS + 10)]
    finding = find_foreign_script([*keywords, "A" * 500])
    assert finding is not None
    assert len(finding.terms) == _MAX_TERMS


def test_empty_and_blank_text_is_never_flagged() -> None:
    """Nothing generated means nothing to review."""
    assert find_foreign_script([]) is None
    assert find_foreign_script(["", "   ", "123 456"]) is None


def test_find_in_result_reads_all_three_fields() -> None:
    """The InferenceResult wrapper pools the title, the description, and every keyword."""
    result = InferenceResult(
        title="Ocarina on a Table",
        description="An ocarina rests on a plain white surface.",
        keywords=["Ocarina", "陶笛<Wind Instrument"],
    )
    finding = find_in_result(result)
    assert finding is not None
    assert finding.terms == ["陶笛"]
    clean = InferenceResult(title="Ocarina", description="One ocarina.", keywords=["Ocarina"])
    assert find_in_result(clean) is None


def test_a_halfwidth_kana_word_is_one_term() -> None:
    """The halfwidth prolonged sound mark must not cut コーヒー in half."""
    found = find_foreign_script(["A cup of hot coffee on a wooden table by the window ｺｰﾋｰ"])
    assert found is not None
    assert found.terms == ["ｺｰﾋｰ"]
