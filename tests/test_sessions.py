"""Tests for grouping a batch into shoots and harmonizing each shoot's keywords."""

import os
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from photo_tagger.vocabulary import Vocabulary
from photo_tagger.vocabulary.keys import is_inflection
from photo_tagger.vocabulary.sessions import (
    SessionPlan,
    _most_common_chain,
    _variant_map,
    build_session_vocabulary,
    harmonize_shoot,
    join_shoot,
    plan_sessions,
)


# EXIF capture times are camera clock readings, so every timestamp here is naive on purpose.
_DAY_START = datetime(2026, 5, 1, 9, 0)  # noqa: DTZ001


def _touch(path: Path, *, mtime: datetime | None = None) -> Path:
    """Create a file, optionally stamping its mtime so the mtime fallback is testable."""
    path.write_text("x")
    if mtime is not None:
        stamp = mtime.timestamp()
        os.utime(path, (stamp, stamp))
    return path


def _at(minute: int) -> datetime:
    """Return a capture time *minute* minutes after a fixed start of day."""
    return _DAY_START + timedelta(minutes=minute)


def test_plan_sessions_is_off_for_a_zero_gap(tmp_path: Path) -> None:
    """A gap of zero means the feature is disabled, so there is no plan at all."""
    photo = _touch(tmp_path / "a.cr3")
    assert plan_sessions([photo], gap_minutes=0) is None
    assert plan_sessions([photo], gap_minutes=-5) is None
    assert plan_sessions([], gap_minutes=30) is None


def test_plan_sessions_splits_on_a_capture_time_gap(tmp_path: Path) -> None:
    """Frames close in time are one shoot; a long pause starts the next."""
    first = _touch(tmp_path / "a.cr3")
    second = _touch(tmp_path / "b.cr3")
    third = _touch(tmp_path / "c.cr3")
    times = {first: _at(0), second: _at(5), third: _at(120)}

    with patch("photo_tagger.vocabulary.sessions.read_capture_times", return_value=times):
        plan = plan_sessions([first, second, third], gap_minutes=30)

    assert plan is not None
    assert plan.sessions == [[first, second], [third]]
    assert plan.index_of == {first: 0, second: 0, third: 1}


def test_plan_sessions_orders_photos_by_capture_time(tmp_path: Path) -> None:
    """The batch is reordered into shooting order, whatever order it arrived in."""
    late = _touch(tmp_path / "late.cr3")
    early = _touch(tmp_path / "early.cr3")
    times = {late: _at(10), early: _at(1)}

    with patch("photo_tagger.vocabulary.sessions.read_capture_times", return_value=times):
        plan = plan_sessions([late, early], gap_minutes=30)

    assert plan is not None
    assert plan.sessions == [[early, late]]


def test_plan_sessions_falls_back_to_file_mtime(tmp_path: Path) -> None:
    """A photo with no EXIF capture time is grouped by when the file was last written."""
    scanned = _touch(tmp_path / "scan.jpg", mtime=_at(0))
    later = _touch(tmp_path / "later.jpg", mtime=_at(180))

    with patch("photo_tagger.vocabulary.sessions.read_capture_times", return_value={}):
        plan = plan_sessions([scanned, later], gap_minutes=30)

    assert plan is not None
    assert plan.sessions == [[scanned], [later]]


def test_plan_sessions_isolates_photos_with_no_readable_timestamp(tmp_path: Path) -> None:
    """A file we cannot stat gets its own group instead of joining a real shoot."""
    real = _touch(tmp_path / "real.cr3", mtime=_at(0))
    missing = tmp_path / "gone.cr3"

    with patch("photo_tagger.vocabulary.sessions.read_capture_times", return_value={}):
        plan = plan_sessions([real, missing], gap_minutes=30)

    assert plan is not None
    assert plan.sessions == [[missing], [real]]


def test_session_plan_returns_a_vocabulary_only_once_remembered(tmp_path: Path) -> None:
    """Before its session is harmonized a photo has no vocabulary to snap onto."""
    photo = tmp_path / "a.cr3"
    plan = SessionPlan(sessions=[[photo]], index_of={photo: 0})

    assert plan.vocabulary_for(photo) is None
    assert plan.vocabulary_for(tmp_path / "other.cr3") is None

    plan.remember(0, Vocabulary.from_entries(["Osprey"]))
    vocabulary = plan.vocabulary_for(photo)
    assert vocabulary is not None
    assert vocabulary.match("ospreys") == "Osprey"


def test_build_session_vocabulary_picks_the_majority_spelling() -> None:
    """Two spellings of one concept collapse onto the one the session used most."""
    vocabulary = build_session_vocabulary(
        [["Osprey"], ["Osprey"], ["ospreys"], ["Golden Hour"]],
    )
    assert vocabulary.match("ospreys") == "Osprey"
    assert vocabulary.match("Golden Hour") == "Golden Hour"


def test_build_session_vocabulary_picks_the_majority_hierarchy() -> None:
    """A leaf filed under two parents ends up under the one most of the shoot used."""
    vocabulary = build_session_vocabulary(
        [
            ["Osprey<Bird<Animal"],
            ["Osprey<Bird<Animal"],
            ["Osprey<Raptor<Wildlife"],
        ],
    )
    assert vocabulary.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]


def test_build_session_vocabulary_harmonizes_a_whole_session() -> None:
    """Snapping each photo back through the result makes the session agree with itself."""
    photos = [
        ["Osprey<Bird<Animal", "Reflection"],
        ["ospreys<Raptor", "Reflections"],
    ]
    vocabulary = build_session_vocabulary(photos)

    assert [vocabulary.snap(keywords).keywords for keywords in photos] == [
        ["Osprey<Bird<Animal", "Reflection"],
        ["Osprey<Bird<Animal", "Reflection"],
    ]


def test_build_session_vocabulary_breaks_spelling_ties_alphabetically() -> None:
    """A tie cannot be left to insertion order, or two runs disagree on the same input."""
    assert build_session_vocabulary([["Sunset"], ["sunset"]]).match("SUNSET") == "Sunset"
    assert build_session_vocabulary([["sunset"], ["Sunset"]]).match("SUNSET") == "Sunset"


def test_build_session_vocabulary_prefers_the_deeper_chain_on_a_tie() -> None:
    """With no majority, the hierarchy that says more wins."""
    vocabulary = build_session_vocabulary([["Osprey<Bird"], ["Osprey<Bird<Animal"]])
    assert vocabulary.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]


def test_build_session_vocabulary_ignores_unusable_keywords() -> None:
    """Blank, punctuation-only, and separator-only keywords contribute nothing."""
    assert not build_session_vocabulary([["", "   ", "<<<", "..."]])


def test_most_common_chain_is_deterministic_for_equal_depth_ties() -> None:
    """Equal count and equal depth fall back to the chain itself, not insertion order."""
    from collections import Counter  # noqa: PLC0415 - only this test needs the type

    counter: Counter[tuple[str, ...]] = Counter(
        {("Wildlife", "Osprey"): 1, ("Animal", "Osprey"): 1},
    )
    assert _most_common_chain(counter) == ("Wildlife", "Osprey")


def test_build_session_vocabulary_folds_plurals_only_for_english() -> None:
    """A session in German must not treat an s-suffixed word as the plural of another."""
    photos = [["Alle"], ["Alles"]]

    german = build_session_vocabulary(photos, output_language="German")
    assert sorted(german.terms) == ["Alle", "Alles"]

    english = build_session_vocabulary(photos)
    assert english.terms == ("Alle",)


def test_build_session_vocabulary_harmonizes_a_cyrillic_session() -> None:
    """Case and hierarchy still converge in a script the plural rules cannot read."""
    photos = [
        ["Птица<Животное"],
        ["птица<Животное"],
        ["Птица<Природа"],
    ]

    vocabulary = build_session_vocabulary(photos, output_language="Русский")

    assert vocabulary.chain_for("Птица") == ["Животное", "Птица"]
    assert [vocabulary.snap(keywords).keywords for keywords in photos] == [
        ["Птица<Животное"],
        ["Птица<Животное"],
        ["Птица<Животное"],
    ]


def test_build_session_vocabulary_counts_hierarchies_by_concept() -> None:
    """Two spellings of one chain are one vote, not two that a rarer parent can outrank."""
    photos = [
        ["Osprey<Bird<Animal"],
        ["osprey<bird<animal"],
        ["Osprey<Raptor<Wildlife"],
    ]

    vocabulary = build_session_vocabulary(photos)

    assert vocabulary.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]


def test_build_session_vocabulary_spells_parents_by_majority_too() -> None:
    """A parent's canonical spelling comes from the whole session, not from one chain."""
    photos = [
        ["Osprey<bird"],
        ["Mallard<Bird"],
        ["Heron<Bird"],
    ]

    vocabulary = build_session_vocabulary(photos)

    assert vocabulary.chain_for("Osprey") == ["Bird", "Osprey"]


def test_build_session_vocabulary_folds_inflected_variants_onto_the_majority() -> None:
    """A shoot converges on the form it used most, in a language nothing here knows."""
    assert build_session_vocabulary(
        [["Закаты"], ["Закаты"], ["Закат"]],
        output_language="Русский",
    ).terms == ("Закаты",)

    assert build_session_vocabulary(
        [["Закат"], ["Закат"], ["Закаты"]],
        output_language="Русский",
    ).terms == ("Закат",)

    assert build_session_vocabulary(
        [["Landschaften"], ["Landschaften"], ["Landschaft"]],
        output_language="German",
    ).terms == ("Landschaften",)

    # With no majority the merged tally is tie-broken by code point, not by which arrived first.
    for photos in ([["Landschaften"], ["Landschaft"]], [["Landschaft"], ["Landschaften"]]):
        assert build_session_vocabulary(photos, output_language="German").terms == ("Landschaft",)


@pytest.mark.parametrize(
    ("first", "second"),
    [("Bride", "Bridge"), ("Lighting", "Lightning"), ("Desert", "Dessert"), ("Plane", "Planet")],
)
def test_two_close_english_words_of_one_shoot_stay_two(first: str, second: str) -> None:
    """A shoot with a bride and a bridge in it wrote "Bridge" on the bride's photos."""
    photos = [[first], [second], [second]]
    assert sorted(build_session_vocabulary(photos).terms) == sorted([first, second])


def test_a_variant_must_extend_the_word_it_folds_into() -> None:
    """Two endings on one stem are close as strings, but neither extends the other."""
    vocabulary = build_session_vocabulary(
        [["Sternbilder"], ["Sternbilder"], ["Sternbildes"]],
        output_language="German",
    )
    assert sorted(vocabulary.terms) == ["Sternbilder", "Sternbildes"]


def test_build_session_vocabulary_leaves_short_words_alone() -> None:
    """Two short words are not variants of each other just because they score well."""
    vocabulary = build_session_vocabulary([["Alle"], ["Alles"]], output_language="German")
    assert sorted(vocabulary.terms) == ["Alle", "Alles"]


def test_build_session_vocabulary_folds_variants_inside_a_hierarchy() -> None:
    """A parent spelled two ways converges too, so the chain does not fork."""
    vocabulary = build_session_vocabulary(
        [["Птица<Животные"], ["Птица<Животные"], ["Птица<Животное"]],
        output_language="Русский",
    )

    assert vocabulary.chain_for("Птица") == ["Животные", "Птица"]


def test_build_session_vocabulary_keeps_leaf_folded_into_parent_and_avoids_self_loops() -> None:
    """A leaf folded into a parent-only variant stays in the vocabulary without self-loops."""
    # "Landschaften" (leaf) and "Landschaft" (parent) are close enough to merge in German.
    vocabulary = build_session_vocabulary(
        [
            ["Wald<Landschaft"],
            ["See<Landschaft"],
            ["Landschaften<Landschaft"],
        ],
        output_language="German",
    )
    assert vocabulary.match("Landschaften") == "Landschaft"
    # No self-referential "Landschaft|Landschaft" chain.
    assert vocabulary.chain_for("Landschaft") is None


def test_build_session_vocabulary_folds_tied_variants_the_same_way_in_any_order() -> None:
    """Two variants used equally often fold onto the same one whichever photo came first."""
    for photos in ([["Landschaften"], ["Landschaft"]], [["Landschaft"], ["Landschaften"]]):
        vocabulary = build_session_vocabulary(photos, output_language="German")
        assert vocabulary.match("Landschaften") == "Landschaft"


def test_build_session_vocabulary_orders_tied_terms_alphabetically() -> None:
    """Worker threads finish in any order, so equal counts cannot keep arrival order."""
    first = build_session_vocabulary([["Zebra"], ["Apple"]])
    second = build_session_vocabulary([["Apple"], ["Zebra"]])
    assert first.terms == second.terms == ("Apple", "Zebra")


def test_a_shoot_chain_that_repeats_its_leaf_still_ends_on_it() -> None:
    """Deduplicated from the root, the chain counted under "Osprey" ended on "Bird"."""
    vocabulary = build_session_vocabulary([["Osprey<Bird<Osprey"], ["Osprey<Bird<Osprey"]])

    assert vocabulary.chain_for("Osprey") == ["Bird", "Osprey"]


def test_a_shoot_snaps_onto_its_majority_and_leaves_out_a_failed_photo() -> None:
    """The CLI's writes and the GUI's Harmonize both run this, so they agree photo for photo."""
    first, second, third, failed = (Path(f"/shoot/{name}.jpg") for name in "abcd")
    keywords = {
        first: ["Seagull", "Beach"],
        second: ["seagull", "Beach"],
        third: ["Seagull", "Sand"],
    }

    vocabulary, snapped = harmonize_shoot(keywords, [first, second, third, failed])

    assert vocabulary
    assert set(snapped) == {first, second, third}
    assert snapped[second] == ["Seagull", "Beach"]
    assert snapped[third] == ["Seagull", "Sand"]


def test_a_raw_jpeg_pair_counts_as_one_vote() -> None:
    """A pair holds one model answer; counted twice, it outvoted the photo next to it."""
    raw, jpeg, other = Path("/shoot/IMG_1.CR3"), Path("/shoot/IMG_1.JPG"), Path("/shoot/IMG_2.JPG")
    keywords = {raw: ["seagull"], jpeg: ["seagull"], other: ["Seagull"]}

    _vocabulary, snapped = harmonize_shoot(keywords, [raw, jpeg, other])

    # One vote each, and a tie goes to the first spelling by code point.
    assert snapped[raw] == snapped[jpeg] == snapped[other] == ["Seagull"]


def test_a_pair_that_got_two_answers_counts_twice() -> None:
    """Two answers (pairing turned off) are two votes, as two photos are."""
    raw, jpeg, other = Path("/shoot/IMG_1.CR3"), Path("/shoot/IMG_1.JPG"), Path("/shoot/IMG_2.JPG")
    keywords = {raw: ["seagull", "Sand"], jpeg: ["seagull"], other: ["Seagull"]}

    _vocabulary, snapped = harmonize_shoot(keywords, [raw, jpeg, other])

    assert snapped[other] == ["seagull"]


@pytest.mark.parametrize(
    ("words", "kept"),
    [
        # Derivations that share a stem are two words, not one word inflected.
        (["Fotografie", "Fotografie", "Fotograf"], {"Fotografie", "Fotograf"}),
        (["Architektur", "Architektur", "Architekt"], {"Architektur", "Architekt"}),
        # An inflection still folds: a plural or a case ending onto a long stem.
        (["Landschaft", "Landschaft", "Landschaften"], {"Landschaft"}),
        (["Закат", "Закат", "Закаты"], {"Закат"}),
    ],
)
def test_a_non_english_shoot_folds_inflections_not_derivations(
    words: list[str],
    kept: set[str],
) -> None:
    """German Fotograf and Fotografie merged at 82% alike, which only inflections should."""
    vocabulary = build_session_vocabulary([[word] for word in words], output_language="German")

    assert {vocabulary.match(word) for word in words} == kept


def test_a_shoot_never_merges_two_terms_the_user_vocabulary_keeps_apart() -> None:
    """Both in --vocabulary, "musica" and "musical" are two terms, close as they are."""
    user = Vocabulary.from_entries(["musica", "musical"], fold_plurals=False)
    words = [["musica"], ["musica"], ["musical"]]

    vocabulary = build_session_vocabulary(
        words,
        output_language="Spanish",
        user_vocabulary=user,
    )

    assert vocabulary.match("musical") == "musical"
    merged = build_session_vocabulary(words, output_language="Spanish")
    assert merged.match("musical") == "musica"


# Words that the loose key folds together, and a term in two trees.
_TWO_TERMS = ["Clothing|Shorts", "Sound|Short", "Nature|Woods", "Material|Wood"]
_TWO_TREES = ["Animal|Bird|Crane", "Machine|Construction|Crane"]


@pytest.mark.parametrize(
    ("lines", "minority", "majority"),
    [
        (_TWO_TERMS, "Shorts<Clothing", "Short<Sound"),
        (_TWO_TERMS, "Woods<Nature", "Wood<Material"),
        (_TWO_TREES, "Crane<Bird<Animal", "Crane<Construction<Machine"),
        # The parents of a keyword that the vocabulary lacks.
        (_TWO_TERMS, "Denim<Shorts<Clothing", "Beep<Short<Sound"),
    ],
)
def test_a_shoot_leaves_the_terms_of_the_user_vocabulary_alone(
    lines: list[str],
    minority: str,
    majority: str,
) -> None:
    """The first snap filed each term where the user has it; the shoot moved it to another."""
    first, second, third = (Path(f"/shoot/{name}.jpg") for name in "abc")
    keywords = {first: ["Sky", minority, "Pond"], second: [majority], third: [majority, "Ponds"]}

    _vocabulary, snapped = harmonize_shoot(
        keywords,
        [first, second, third],
        user_vocabulary=Vocabulary.from_entries(lines),
    )

    # In the order each photo had them, and what the vocabulary lacks still agrees.
    assert snapped == keywords | {third: [majority, "Pond"]}


def test_a_photo_that_joins_late_keeps_a_keyword_the_shoot_does_not_have() -> None:
    """The shoot's machine crane is no parent for the bird of a photo the retry pass recovers."""
    user = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])
    shoot = build_session_vocabulary([["Hook<Crane<Construction<Machine"]], user_vocabulary=user)

    joined = join_shoot(["Chick<Crane<Bird<Animal", "hooks"], shoot, user)

    assert joined == ["Chick<Crane<Bird<Animal", "Hook<Crane<Construction<Machine"]


def test_variant_map_only_compares_concepts_that_start_alike() -> None:
    """A concept can only fold into one that starts like it, so no other pair is compared."""
    # cspell:ignore sonnenaufgang hafen hafens - German words, to tell the buckets apart.
    words = ["landschaft", "landschaften", "sonnenuntergang", "sonnenaufgang", "hafen", "hafens"]
    spellings = {word: Counter({word: 1}) for word in words}
    with patch("photo_tagger.vocabulary.sessions.is_inflection", wraps=is_inflection) as spy:
        canonical = _variant_map(spellings, fold_plurals=False)

    assert canonical["landschaften"] == "landschaft"
    assert canonical["sonnenaufgang"] == "sonnenaufgang"
    assert canonical["sonnenuntergang"] == "sonnenuntergang"
    assert all(call.args[0][:1] == call.args[1][:1] for call in spy.call_args_list)
