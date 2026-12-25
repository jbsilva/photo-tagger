"""Tests for the shared repair of answers that mix writing systems."""

from dataclasses import replace

import pytest

from photo_tagger.language_repair import RepairStatus, repair_mixed_script, repair_replay
from photo_tagger.models import InferenceResult
from photo_tagger.script_guard import find_in_result


_MIXED = InferenceResult(
    title="Decorated陶笛",
    description="A陶笛 on a white surface.",
    keywords=["陶笛<Wind Instrument"],
    total_tokens=100,
)
_CLEAN = InferenceResult(
    title="Decorated Ocarina",
    description="An ocarina on a white surface.",
    keywords=["Ocarina<Wind Instrument"],
    total_tokens=40,
)


def _never(_prompt: str) -> InferenceResult:
    pytest.fail("no call expected")


def _fails(_prompt: str) -> InferenceResult:
    msg = "the model server died"
    raise RuntimeError(msg)


def _repair(inference: InferenceResult, ask: object) -> tuple[InferenceResult, RepairStatus]:
    return repair_mixed_script(inference, ask, output_language="English", file_name="a.jpg")  # type: ignore[arg-type, ty:invalid-argument-type]


def test_an_answer_in_one_script_asks_nothing() -> None:
    """The check is free; only a flagged answer pays for a second call."""
    assert _repair(_CLEAN, _never) == (_CLEAN, RepairStatus.NOT_NEEDED)


def test_a_fixed_answer_replaces_the_original_and_carries_both_costs() -> None:
    """The prompt names the words to replace, and the row counts both calls."""
    prompts: list[str] = []

    def ask(prompt: str) -> InferenceResult:
        prompts.append(prompt)
        return _CLEAN

    result, status = _repair(_MIXED, ask)

    assert status is RepairStatus.FIXED
    assert status.answered
    assert "陶笛" in prompts[0]
    assert result.title == _CLEAN.title
    assert result.total_tokens == _MIXED.total_tokens + _CLEAN.total_tokens


def test_an_answer_mixed_again_keeps_the_original_text() -> None:
    """The original is what the photo was flagged on, so it is what the person reviews."""
    again = replace(_CLEAN, title="Painted陶器")

    result, status = _repair(_MIXED, lambda _p: again)

    assert status is RepairStatus.MIXED_AGAIN
    assert status.answered
    assert result.title == _MIXED.title
    assert result.total_tokens == _MIXED.total_tokens + again.total_tokens


def test_a_failed_call_keeps_the_original_answer() -> None:
    """A dead server on the follow-up costs the fix, never the photo's tags."""
    result, status = _repair(_MIXED, _fails)

    assert (result, status) == (_MIXED, RepairStatus.FAILED)
    assert not status.answered


def test_a_repaired_replay_costs_only_the_repair() -> None:
    """An earlier run paid for the cached call."""
    result, status = repair_replay(
        _MIXED,
        lambda _p: _CLEAN,
        output_language="English",
        file_name="a.jpg",
    )

    assert status is RepairStatus.FIXED
    assert result.total_tokens == _CLEAN.total_tokens


@pytest.mark.parametrize("ask", [_fails, _never])
def test_a_replay_with_no_answer_stays_the_cached_one(ask: object) -> None:
    """A failed call, or none needed, leaves a plain replay at what it cost back then."""
    cached = _CLEAN if ask is _never else _MIXED

    result, _status = repair_replay(cached, ask, output_language="English", file_name="a.jpg")  # type: ignore[arg-type, ty:invalid-argument-type]

    assert result is cached


def test_a_repair_for_english_that_turns_all_chinese_is_not_fixed() -> None:
    """
    The model turned the one English word into Chinese too, so nothing was "mixed" any more.

    The check took the all-Chinese answer as FIXED and cached it.
    """
    original = InferenceResult(title="鸟在湖上", description="一只鸟在湖上飞 Bird", keywords=["鸟"])
    all_chinese = InferenceResult(title="鸟在湖上", description="一只鸟在湖上飞", keywords=["鸟"])
    kept, status = repair_mixed_script(
        original,
        lambda _prompt: all_chinese,
        output_language="English",
        file_name="a.jpg",
    )
    assert status == RepairStatus.MIXED_AGAIN
    assert kept.title == original.title


def test_a_repair_in_two_tied_scripts_is_not_fixed() -> None:
    """A tie has no minority for the mixing check to report, but it is still two scripts."""
    tied = InferenceResult(title="陶", description="Абв", keywords=[])
    kept, status = _repair(_MIXED, lambda _prompt: tied)
    assert status == RepairStatus.MIXED_AGAIN
    assert kept.title == _MIXED.title


def _first_keyword_only(result: InferenceResult) -> InferenceResult:
    """Stand in for --max-keywords 1: only the first keyword reaches the file."""
    return replace(result, keywords=result.keywords[:1])


def test_a_foreign_keyword_that_will_be_dropped_starts_no_repair() -> None:
    """What is written decides, so a keyword the cap drops costs no repair call."""
    clean_but_for_a_dropped = replace(_CLEAN, keywords=["Ocarina", "陶笛"])
    kept, status = repair_mixed_script(
        clean_but_for_a_dropped,
        _never,
        output_language="English",
        file_name="a.jpg",
        as_written=_first_keyword_only,
    )
    assert status == RepairStatus.NOT_NEEDED
    assert kept is clean_but_for_a_dropped


def test_a_repair_clean_where_it_is_written_is_fixed() -> None:
    """A dropped keyword still in another script no longer sinks a repair that is clean."""
    repaired = replace(_CLEAN, keywords=["Ocarina", "陶笛"])
    kept, status = repair_mixed_script(
        _MIXED,
        lambda _prompt: repaired,
        output_language="English",
        file_name="a.jpg",
        as_written=_first_keyword_only,
    )
    assert status == RepairStatus.FIXED
    assert kept.keywords == ["Ocarina", "陶笛"]  # the whole answer is kept, for the cache


def test_a_japanese_word_with_a_long_vowel_is_reported_whole() -> None:
    """The prolonged sound mark in ラーメン had no script, which cut the word into ラ and メン."""
    answer = InferenceResult(
        title="Ramen (ラーメン)",
        description="A bowl of ramen on a wooden counter in a small shop.",
        keywords=["Ramen", "Noodles"],
    )
    finding = find_in_result(answer)
    assert finding is not None
    assert finding.terms == ["ラーメン"]


@pytest.mark.parametrize(
    ("output_language", "expected"),
    [("Chinese", RepairStatus.FIXED), ("English", RepairStatus.MIXED_AGAIN)],
)
def test_a_repair_that_keeps_an_abbreviation_is_fixed(
    output_language: str,
    expected: RepairStatus,
) -> None:
    """
    SUV is Chinese too, so the paid answer is kept.

    It is still no answer in English.
    """
    mixed = InferenceResult(
        title="海边的黑色SUV和sunset",
        description="一辆黑色SUV停在海边的路上。",
        keywords=["汽车"],
    )
    repaired = replace(mixed, title="海边的黑色SUV和日落")

    _, status = repair_mixed_script(
        mixed,
        lambda _p: repaired,
        output_language=output_language,
        file_name="a.jpg",
    )

    assert status is expected


def test_a_repair_with_an_abbreviation_as_long_as_its_text_is_fixed() -> None:
    """HDMI tied the four Russian letters, and the paid answer was thrown away as mixed."""
    mixed = InferenceResult(title="HDMI", description="", keywords=["Изба", "a wall"])
    repaired = replace(mixed, keywords=["Изба"])

    _, status = repair_mixed_script(
        mixed,
        lambda _p: repaired,
        output_language="Russian",
        file_name="a.jpg",
    )

    assert status is RepairStatus.FIXED
