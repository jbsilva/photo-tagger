"""Tests for building a vocabulary out of a library's existing keywords."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from hypothesis import (
    example,
    given,
    strategies as st,
)

from photo_tagger.errors import DiscoveryError, ProviderError
from photo_tagger.models import KeywordSet
from photo_tagger.vocabulary import Vocabulary, parse_keyword_lines
from photo_tagger.vocabulary.build import (
    VocabularyBuildRequest,
    build_vocabulary,
    census_from_export,
    census_from_photos,
    render_drop_report,
    render_vocabulary,
    vocabulary_header,
)
from photo_tagger.vocabulary.organize import OrganizeStats
from photo_tagger.vocabulary.trim import (
    DROP_DIGITS,
    DROP_OVER_LIMIT,
    DROP_PUNCTUATION,
    DROP_RARE,
    DROP_TOO_LONG,
    DROP_TOO_MANY_WORDS,
    DROP_VARIANT,
    KeywordCensus,
    TrimResult,
    TrimRules,
    trim,
)


def _census(**uses: int) -> KeywordCensus:
    """Build a flat census straight from term/count pairs."""
    census = KeywordCensus()
    for term, count in uses.items():
        census.add([term.replace("_", " ")], weight=count)
    return census


def test_census_credits_every_level_of_a_hierarchy() -> None:
    """A photo tagged Animal|Bird|Osprey uses all three keywords, not just the leaf."""
    census = KeywordCensus()
    census.add(["Animal", "Bird", "Osprey"])
    census.add(["Animal", "Bird", "Mallard"])
    assert dict(census.uses) == {"Animal": 2, "Bird": 2, "Osprey": 1, "Mallard": 1}
    assert list(census.chains["Osprey"]) == [("Animal", "Bird", "Osprey")]
    assert "Animal" not in census.chains


def test_census_from_photos_counts_one_vote_per_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat and hierarchical spellings of one keyword on one photo count once."""
    photos = {
        Path("a.jpg"): KeywordSet(
            subject=["Osprey", "Golden Hour"],
            hierarchical=["Animal|Bird|Osprey"],
        ),
        Path("b.jpg"): KeywordSet(subject=["Golden Hour"]),
    }

    def fake_read(paths: Any, **_: Any) -> dict[Path, KeywordSet]:  # noqa: ANN401
        return {path: photos[path] for path in paths}

    monkeypatch.setattr("photo_tagger.vocabulary.build.read_keyword_sets", fake_read)
    census = census_from_photos(list(photos), et=MagicMock())

    assert census.photos == len(photos)
    assert dict(census.uses) == {"Animal": 1, "Bird": 1, "Osprey": 1, "Golden Hour": 2}
    assert list(census.chains["Osprey"]) == [("Animal", "Bird", "Osprey")]


def test_census_counts_a_keyword_once_however_its_accent_is_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flat copy of a path is no second use, and no second spelling, of its keyword."""
    keywords = KeywordSet(subject=["Cafe\u0301"], hierarchical=["Place|Café"])
    photo = Path("a.jpg")
    monkeypatch.setattr(
        "photo_tagger.vocabulary.build.read_keyword_sets",
        lambda *_a, **_kw: {photo: keywords},
    )

    census = census_from_photos([photo], et=MagicMock())

    assert dict(census.uses) == {"Place": 1, "Café": 1}


def test_census_counts_a_raw_and_jpeg_pair_as_one_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A RAW+JPEG pair is one shot, so its keywords get one vote, whatever each file carries.

    Both files of a tagged pair carry the same keywords, and the census counted each of them: a
    library shot in RAW+JPEG doubled every term, so min_uses kept terms one shot had used once.
    """
    photos = {
        Path("shoot/IMG_1.CR3"): KeywordSet(subject=["Osprey"]),
        Path("other/IMG_1.CR3"): KeywordSet(subject=["Osprey"]),
        Path("shoot/IMG_1.JPG"): KeywordSet(subject=["Osprey", "Nest"]),
        Path("shoot/IMG_2.JPG"): KeywordSet(subject=["Nest"]),
    }

    def fake_read(paths: Any, **_: Any) -> dict[Path, KeywordSet]:  # noqa: ANN401
        return {path: photos[path] for path in paths}

    monkeypatch.setattr("photo_tagger.vocabulary.build.read_keyword_sets", fake_read)
    monkeypatch.setattr("photo_tagger.vocabulary.build._PHOTO_BATCH", 1)  # a pair split by batches
    census = census_from_photos(list(photos), et=MagicMock())

    # The pair in shoot/ is one photo; the same name in other/ is a different shot.
    assert census.photos == 3  # noqa: PLR2004 - three shots: the pair, other/IMG_1, IMG_2.
    assert dict(census.uses) == {"Osprey": 2, "Nest": 2}


def test_census_pairs_a_shot_by_name_without_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """IMG_1.CR3, img_1.jpg, and IMG_1.heic are one shot; a video and its poster frame are two."""
    photos = {
        Path("a/IMG_1.CR3"): KeywordSet(subject=["Osprey"]),
        Path("a/img_1.jpg"): KeywordSet(subject=["Osprey"]),
        Path("a/IMG_1.heic"): KeywordSet(subject=["Osprey"]),
        Path("a/clip.mp4"): KeywordSet(subject=["Dune"]),
        Path("a/clip.jpg"): KeywordSet(subject=["Dune"]),
    }

    def fake_read(paths: Any, **_: Any) -> dict[Path, KeywordSet]:  # noqa: ANN401
        return {path: photos[path] for path in paths}

    monkeypatch.setattr("photo_tagger.vocabulary.build.read_keyword_sets", fake_read)
    census = census_from_photos(list(photos), et=MagicMock())

    assert census.photos == 3  # noqa: PLR2004 - the shot, the video, and the poster frame.
    assert dict(census.uses) == {"Osprey": 1, "Dune": 2}


def test_census_lets_go_of_a_shot_once_its_last_file_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keywords of a whole library sat in memory until the last photo was read."""
    paths = [Path("IMG_1.CR3"), Path("IMG_2.JPG"), Path("IMG_1.JPG"), Path("IMG_2.JPG")]
    counted: list[int] = []
    events: list[str] = []

    def fake_read(batch: list[Path], **_: Any) -> dict[Path, KeywordSet]:  # noqa: ANN401
        events.append(batch[0].name)
        return {path: KeywordSet(subject=["Osprey"]) for path in batch}

    add_photo = KeywordCensus.add_photo

    def counting(census: KeywordCensus, chains: list[list[str]]) -> None:
        counted.append(len(events))
        add_photo(census, chains)

    monkeypatch.setattr("photo_tagger.vocabulary.build.read_keyword_sets", fake_read)
    monkeypatch.setattr("photo_tagger.vocabulary.build._PHOTO_BATCH", 1)
    monkeypatch.setattr(KeywordCensus, "add_photo", counting)
    census = census_from_photos(paths, et=MagicMock())

    assert counted == [2, 3]  # IMG_2 with its one file, then the pair with its second
    assert dict(census.uses) == {"Osprey": 2}


def test_census_from_photos_reports_a_failed_read_instead_of_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A broken exiftool must not read as "your library has no keywords".

    read_keyword_sets maps every path it is given, so an empty result means the read never ran.
    Counting it as zero sent the user to "No keywords found: nothing to build a vocabulary from",
    with the real cause only in the log.
    """

    def failed_read(_paths: Any, **_: Any) -> dict[Path, KeywordSet]:  # noqa: ANN401
        return {}

    monkeypatch.setattr("photo_tagger.vocabulary.build.read_keyword_sets", failed_read)

    with pytest.raises(DiscoveryError, match="exiftool"):
        census_from_photos([Path("a.jpg")], et=MagicMock())


def test_census_from_export_counts_tree_occurrences() -> None:
    """An export has no usage, so a term filed in several places scores several."""
    census = census_from_export("Animal\n\tBird\nWildlife\n\tBird\n\t\tOsprey {Sea Hawk}\n")
    assert dict(census.uses) == {"Animal": 1, "Wildlife": 1, "Bird": 2, "Osprey": 1}
    # A synonym stays with its term: counted, it became a keyword of its own in the built file.
    assert census.synonyms == {"Osprey": ["Sea Hawk"]}


def test_census_from_export_counts_a_parent_that_has_no_line_of_its_own() -> None:
    """A list of one-line paths lost every parent, without a word in the drop report."""
    lines = ["Animal|Bird|Crane", "Animal|Bird|Osprey", "Sports|Bird|Shuttlecock", "animal"]

    census = census_from_export("\n".join(lines))

    # As in an indented export: Bird is in two places, and a parent with a line counts by its line.
    names = {"animal": 1, "Sports": 1, "Bird": 2, "Crane": 1, "Osprey": 1, "Shuttlecock": 1}
    assert dict(census.uses) == names
    assert render_vocabulary(trim(census, TrimRules(min_uses=1)), max_places=5).splitlines() == [
        "animal",
        "animal|Bird",
        "animal|Bird|Crane",
        "animal|Bird|Osprey",
        "Sports",
        "Sports|Bird",
        "Sports|Bird|Shuttlecock",
    ]


@pytest.mark.parametrize(
    ("lines", "bird"),
    [
        (["magpies", "Magpies|Bird", "Magpie*|Osprey"], "magpies|Bird"),
        (["Magpie", "magpies", "Magpies|Bird", "Magpy*|Osprey"], "Magpie|Bird"),
    ],
)
def test_a_parent_in_another_case_than_its_line_stays(lines: list[str], bird: str) -> None:
    """Beside a parent that is no keyword ("Magpie*"), Bird lost the parent that is one."""
    census = census_from_export("\n".join(lines))

    assert bird in render_vocabulary(trim(census, TrimRules(min_uses=1))).splitlines()


def test_an_export_synonym_is_written_on_the_term_that_won_the_trim() -> None:
    """The built file keeps {Sea Hawk} on Osprey, even when Ospreys was the spelling kept."""
    census = census_from_export("Ospreys\nAnimal\n\tOspreys\nOsprey {Sea Hawk}\n")

    rendered = render_vocabulary(trim(census, TrimRules(min_uses=1)))

    assert "Animal|Ospreys {Sea Hawk}" in rendered.splitlines()
    assert "Sea Hawk" not in rendered.replace("{Sea Hawk}", "")


def test_trim_drops_rare_terms_and_keeps_the_rest() -> None:
    """The core rule: a keyword used once is a one-off, not a vocabulary term."""
    result = trim(_census(Bird=10, Osprey=3, Fluke=1), TrimRules(min_uses=2))
    assert result.kept == ["Bird", "Osprey"]
    assert [(d.term, d.reason) for d in result.dropped] == [("Fluke", DROP_RARE)]


@pytest.mark.parametrize(
    ("term", "reason"),
    [
        ("19.5V", DROP_DIGITS),
        ("50% Off", DROP_DIGITS),
        ("Bird/Raptor", DROP_PUNCTUATION),
        # Braces, brackets, and line breaks are syntax in a rendered vocabulary file, and a
        # leading "# " would be read back as a comment.
        ("Sea {Hawk}", DROP_PUNCTUATION),
        ("Bird [Raptor]", DROP_PUNCTUATION),
        ("Bird\rRaptor", DROP_PUNCTUATION),
        ("Bird\nRaptor", DROP_PUNCTUATION),
        ("# Heading", DROP_PUNCTUATION),
        ("#", DROP_PUNCTUATION),
        ("#\tHidden", DROP_PUNCTUATION),
        ("Bird\x0bRaptor", DROP_PUNCTUATION),
        ("Bird\x85Raptor", DROP_PUNCTUATION),
        ("Bird\u2028Raptor", DROP_PUNCTUATION),
        ("Man Riding A Bicycle", DROP_TOO_MANY_WORDS),
        ("Supercalifragilisticexpialidocious Bird", DROP_TOO_LONG),
    ],
)
def test_trim_drops_terms_that_are_not_keyword_shaped(term: str, reason: str) -> None:
    """Measurements, paths, and whole sentences are not subjects, however often they occur."""
    census = KeywordCensus()
    census.add([term], weight=99)
    census.add(["Bird"], weight=99)
    result = trim(census)
    assert result.kept == ["Bird"]
    assert [(d.term, d.reason) for d in result.dropped] == [(term, reason)]


def test_trim_keeps_digits_when_asked() -> None:
    """A catalog that really uses "35Mm" can say so."""
    census = KeywordCensus()
    census.add(["35Mm"], weight=5)
    assert trim(census, TrimRules(allow_digits=True)).kept == ["35Mm"]


def test_trim_collapses_variants_onto_the_most_used_spelling() -> None:
    """One concept, one spelling: the catalog's own usage picks the winner."""
    result = trim(_census(Animal=20, Animals=5, animal=2))
    assert result.kept == ["Animal"]
    variants = [(d.term, d.reason, d.detail) for d in result.dropped]
    assert variants == [
        ("Animals", DROP_VARIANT, "kept Animal"),
        ("animal", DROP_VARIANT, "kept Animal"),
    ]


def test_trim_variant_losers_still_match_through_the_vocabulary() -> None:
    """Dropping a spelling costs nothing: matching folds case and plurals anyway."""
    result = trim(_census(Animal=20, Animals=5))
    vocab = Vocabulary.from_entries(result.kept)
    assert vocab.match("Animals") == "Animal"


# Words whose plural the rules read in more than one way, and what people and tools write for them.
# cspell:ignore Magp Magpy Magpys Canva
_STEMS = ("Wom", "M", "Magp", "Ax", "Canva", "Ten", "Quiz", "Iris", "Hoo", "Leaf", "Glass", "Bus")
_ENDINGS = ("", "s", "es", "ses", "ie", "ies", "y", "ys", "e", "an", "en", "ens", "ans", "f", "ves")


@given(
    st.lists(
        st.tuples(st.sampled_from(_STEMS), st.sampled_from(_ENDINGS)).map("".join),
        min_size=2,
        max_size=12,
        unique=True,
    ),
)
@example(["Woman", "Women", "Womens"])
@example(["Womens", "Women", "Woman"])
@example(["Magpie", "Magpies", "Magpys"])
@example(["Canvases", "Canvas", "Canva"])
def test_every_spelling_the_trim_folds_away_still_matches(words: list[str]) -> None:
    """The file kept "Woman" for a library's "Womens", and a match then found nothing for it."""
    census = KeywordCensus()
    for rank, word in enumerate(words):
        census.add([word], weight=len(words) - rank)
    result = trim(census, TrimRules(min_uses=1))

    loaded = Vocabulary.from_entries(parse_keyword_lines(render_vocabulary(result)))

    folded = {entry.term: entry.detail.removeprefix("kept ") for entry in result.dropped}
    assert {word: loaded.match(word) for word in folded} == folded


def test_a_folded_spelling_is_a_synonym_only_where_a_match_misses_it() -> None:
    """The file is for a person to read, and most spellings match on their own."""
    # "Womens" as a synonym finds "womens" too.
    census = _census(Woman=9, Women=5, Womens=2, womens=1, Bird=4, Birds=2)
    result = trim(census, TrimRules(min_uses=1))

    assert render_vocabulary(result).splitlines() == ["Bird", "Woman {Womens}"]


def test_a_spelling_of_a_keyword_beyond_the_cap_is_no_synonym_of_another() -> None:
    """The report said that Magpys was one with Magpy, and the file gave it to Magpie."""
    census = _census(Magpie=10, Magpy=5, Magpies=2, Magpys=1)
    result = trim(census, TrimRules(min_uses=1, max_terms=1))

    assert "Magpys,1,variant,kept Magpy" in render_drop_report(result)
    assert render_vocabulary(result) == "Magpie\n"


def test_a_spelling_of_a_rare_keyword_is_no_place_of_another() -> None:
    """The trim says that the one use of Magpies was a Magpy, so Magpie is no Animal through it."""
    census = _census(Magpie=10, Magpy=1, Animal=9)
    census.add(["Animal", "Magpies"], credit_ancestors=False)

    assert render_vocabulary(trim(census, TrimRules(min_uses=3))) == "Animal\nMagpie\n"


def test_a_parent_that_is_no_keyword_takes_no_spelling_from_one() -> None:
    """The trim never compares Magpy*, but the file did, and it left Magpys out as a synonym."""
    census = _census(Magpie=10, Magpies=2, Magpys=1)
    census.add(["Magpy*", "Bird"], weight=2)
    result = trim(census, TrimRules(min_uses=1))

    assert "Magpys,1,variant,kept Magpie" in render_drop_report(result)
    assert render_vocabulary(result).splitlines() == ["Bird", "Magpie {Magpys}"]


def test_trim_caps_the_list_at_max_terms_by_usage() -> None:
    """The cap removes the least-used survivors, and says so in the report."""
    result = trim(_census(Bird=10, Osprey=8, Mallard=6, Heron=4), TrimRules(max_terms=2))
    assert result.kept == ["Bird", "Osprey"]
    assert [(d.term, d.reason) for d in result.dropped] == [
        ("Mallard", DROP_OVER_LIMIT),
        ("Heron", DROP_OVER_LIMIT),
    ]


def test_trim_keeps_non_english_lookalikes_apart() -> None:
    """
    Plural folding is English morphology; applied elsewhere it deletes real keywords.

    _collapse_variants keys every term with loose_key and drops the loser of each collision. With
    folding left on, German "Alles" keys as "alle" and collides with "Alle", so one of two distinct
    catalog keywords never reached the file.
    """
    census = _census(Alle=9, Alles=7)

    assert trim(census, TrimRules(fold_plurals=False)).kept == ["Alle", "Alles"]
    # And the English default still folds, which is the whole point of the flag.
    assert trim(census, TrimRules(fold_plurals=True)).kept == ["Alle"]


def test_trim_is_deterministic_regardless_of_census_order() -> None:
    """Same library, same file: ties break alphabetically rather than by insertion order."""
    forward = trim(_census(Bird=5, Heron=5, Osprey=5))
    backward = trim(_census(Osprey=5, Heron=5, Bird=5))
    assert forward.kept == backward.kept == ["Bird", "Heron", "Osprey"]


def test_render_vocabulary_writes_paths_for_terms_with_a_hierarchy() -> None:
    """A known hierarchy is rendered as a path the vocabulary parser reads straight back."""
    census = KeywordCensus()
    census.add(["Animal", "Bird", "Osprey"], weight=4)
    census.add(["Landscape"], weight=4)
    rendered = render_vocabulary(trim(census))
    assert rendered == "Animal\nAnimal|Bird\nAnimal|Bird|Osprey\nLandscape\n"

    reloaded = Vocabulary.from_entries(parse_keyword_lines(rendered))
    assert reloaded.chain_for("Osprey") == ["Animal", "Bird", "Osprey"]


def test_render_vocabulary_does_not_readmit_a_dropped_parent() -> None:
    """A parent the rules rejected must not sneak back in through its child's path."""
    census = KeywordCensus()
    census.add(["2024 Trip", "Bird"], weight=9)
    rendered = render_vocabulary(trim(census))
    assert rendered == "Bird\n"


def test_render_vocabulary_prefixes_a_header_when_given_one() -> None:
    """The generated file explains itself; comment lines are ignored on read."""
    rendered = render_vocabulary(trim(_census(Bird=5)), header="# built by photo-tagger")
    assert rendered == "# built by photo-tagger\nBird\n"
    assert Vocabulary.from_entries(parse_keyword_lines(rendered)).terms == ("Bird",)


def test_render_drop_report_lists_every_drop_with_its_reason() -> None:
    """The report is what makes --min-uses tunable instead of a guess."""
    report = render_drop_report(trim(_census(Bird=10, Fluke=1)))
    lines = report.splitlines()
    assert lines[0] == "keyword,uses,reason,detail"
    assert lines[1] == "Fluke,1,rare,used 1x"


def test_render_drop_report_neutralizes_a_formula_shaped_keyword() -> None:
    """
    A keyword a spreadsheet would run as a formula is written as text (CWE-1236).

    Keywords come off the photos, so this report can carry whatever the previous tagging tool (or a
    hostile file) wrote there. The per-photo CSV report has always quoted them; this one did not.
    """
    census = KeywordCensus()
    census.add(['=HYPERLINK("http://example.invalid")'])
    report = render_drop_report(trim(census, TrimRules(min_uses=2)))
    assert report.splitlines()[1].startswith("\"'=HYPERLINK")


def test_census_merge_adds_up_two_sources() -> None:
    """An export and the photos themselves are two counts of one library, so they add up."""
    photos = KeywordCensus()
    photos.add(["Animal", "Bird"], weight=3)
    photos.photos = 12
    export = KeywordCensus()
    export.add(["Animal", "Bird"], weight=2)
    export.add(["Sunset"], weight=4)

    export.merge(photos)

    assert dict(export.uses) == {"Animal": 5, "Bird": 5, "Sunset": 4}
    assert list(export.chains["Bird"]) == [("Animal", "Bird")]
    assert export.photos == photos.photos


def test_vocabulary_header_reports_the_source_and_the_rules() -> None:
    """The generated file says where it came from, so its thresholds can be revisited."""
    header = vocabulary_header("410 photo(s)", 120, 8, TrimRules(min_uses=3, max_terms=500))

    assert header.startswith("# photo-tagger vocabulary: 120 keywords kept, 8 dropped.\n")
    assert "# Source: 410 photo(s).\n" in header
    assert "used at least 3x, at most 500 terms, digits dropped" in header
    assert header.endswith("{braces} for a synonym. A line starting with '# ' is a comment.\n")


def test_vocabulary_header_names_an_uncapped_list() -> None:
    """No cap reads as words, not as a stray None."""
    header = vocabulary_header("an export", 3, 0, TrimRules(max_terms=None, allow_digits=True))
    assert "at most no cap terms, digits kept" in header


def test_vocabulary_header_records_what_the_model_organized() -> None:
    """The organize pass invents parent keywords, so the file lists them."""
    stats = OrganizeStats(model_name="qwen-vl", categories=["Animal", "Place"], grouped=4)
    header = vocabulary_header("410 photo(s)", 120, 8, TrimRules(), stats)

    assert "# Organized by qwen-vl: 4 keyword(s) folded into a synonym" in header
    assert "# Categories (written to your photos as parents): Animal, Place." in header


def test_census_from_export_reads_lightroom_csv_exports() -> None:
    """Lightroom CSV keyword exports strip flag columns before parsing."""
    csv_text = (
        "Include On Export,Export Containing,Export Synonyms,Will Export,Keyword\n"
        "Y,Y,Y,Y,Animal\n"
        "Y,Y,Y,Y,\tBird\n"
        "Y,Y,Y,Y,\t\tOsprey\n"
    )
    census = census_from_export(csv_text)
    assert dict(census.uses) == {"Animal": 1, "Bird": 1, "Osprey": 1}
    assert list(census.chains["Osprey"]) == [("Animal", "Bird", "Osprey")]


def test_census_from_photos_counts_shared_ancestors_once_per_photo(tmp_path: Path) -> None:
    """Two sibling hierarchies on one photo credit their shared ancestor once, not twice."""
    from unittest.mock import patch  # noqa: PLC0415

    from photo_tagger.models import KeywordSet  # noqa: PLC0415
    from photo_tagger.vocabulary.build import census_from_photos  # noqa: PLC0415

    photo = tmp_path / "a.jpg"
    photo.write_bytes(b"x")
    kw = KeywordSet(
        subject=["Animal", "Bird", "Eagle", "Hawk"],
        hierarchical=["Animal|Bird|Eagle", "Animal|Bird|Hawk"],
    )
    with (
        patch("photo_tagger.vocabulary.build.managed_helper") as helper_cm,
        patch("photo_tagger.vocabulary.build.read_keyword_sets", return_value={photo: kw}),
    ):
        helper_cm.return_value.__enter__.return_value = None
        census = census_from_photos([photo])

    assert census.uses["Animal"] == 1
    assert census.uses["Bird"] == 1
    assert census.uses["Eagle"] == 1
    assert census.uses["Hawk"] == 1


def test_render_vocabulary_remaps_variant_collapsed_parents() -> None:
    """A parent collapsed as a variant ("Animals" -> "Animal") survives in child chains."""
    census = KeywordCensus()
    census.uses["Animal"] = 10
    census.add(("Animals", "Osprey"), weight=5)
    census.uses["Animals"] = 3

    result = trim(census, TrimRules(min_uses=2))
    rendered = render_vocabulary(result)
    assert "Animal|Osprey" in rendered


def test_build_vocabulary_creates_nested_report_dir_and_forwards_retries(tmp_path: Path) -> None:
    """Shared build_vocabulary writes atomically, creates report parent dirs, and passes retries."""
    from photo_tagger.vocabulary.build import (  # noqa: PLC0415
        VocabularyBuildRequest,
        build_vocabulary,
    )
    from photo_tagger.vocabulary.organize import OrganizeStats  # noqa: PLC0415

    export = tmp_path / "export.txt"
    export.write_text("Osprey\nOsprey\nIMG 0042\n", encoding="utf-8")
    output = tmp_path / "nested" / "vocab.txt"
    report = tmp_path / "reports" / "sub" / "dropped.csv"
    seen: dict[str, object] = {}

    def _fake_organize(result: TrimResult, **kwargs: object) -> tuple[TrimResult, OrganizeStats]:
        seen.update(kwargs)
        return result, OrganizeStats(model_name="m", categories=["Bird"], grouped=0)

    expected_retries = 5
    outcome = build_vocabulary(
        VocabularyBuildRequest(
            output=output,
            export_file=export,
            rules=TrimRules(min_uses=2),
            report_file=report,
            provider_name="lmstudio",
            model_name="m",
            retries=expected_retries,
        ),
        organize_fn=_fake_organize,
    )

    assert not outcome.empty
    assert output.is_file()
    assert report.is_file()
    assert seen["retries"] == expected_retries
    assert "Osprey" in output.read_text(encoding="utf-8")
    assert "IMG 0042,1,digits" in report.read_text(encoding="utf-8")


def test_a_network_error_while_organizing_is_a_provider_error(tmp_path: Path) -> None:
    """A socket error from the model must not read as a failed write of the vocabulary file."""
    export = tmp_path / "export.txt"
    export.write_text("Osprey\nOsprey\n", encoding="utf-8")
    output = tmp_path / "vocab.txt"

    def _unreachable(_result: TrimResult, **_kwargs: object) -> tuple[TrimResult, OrganizeStats]:
        msg = "connection reset by peer"
        raise ConnectionResetError(msg)

    with pytest.raises(ProviderError, match="organize the vocabulary"):
        build_vocabulary(
            VocabularyBuildRequest(
                output=output,
                export_file=export,
                rules=TrimRules(min_uses=1),
                provider_name="lmstudio",
                model_name="m",
            ),
            organize_fn=_unreachable,
        )
    assert not output.exists()


def test_a_build_from_an_export_alone_keeps_every_term_it_names(tmp_path: Path) -> None:
    """An export lists each term once, so "used at least twice" dropped all of a curated tree."""
    from photo_tagger.vocabulary.build import (  # noqa: PLC0415
        VocabularyBuildRequest,
        build_vocabulary,
    )

    export = tmp_path / "export.txt"
    export.write_text("Animal\n\tBird\n\t\tOsprey\n", encoding="utf-8")
    output = tmp_path / "vocab.txt"

    outcome = build_vocabulary(
        VocabularyBuildRequest(output=output, export_file=export, rules=TrimRules()),
    )

    assert outcome.result is not None
    assert "Osprey" in output.read_text(encoding="utf-8")


def test_a_minimum_the_user_set_is_kept_even_for_an_export(tmp_path: Path) -> None:
    """--min-uses 5 on an export was silently replaced by 1; it is kept now, with a warning."""
    from loguru import logger  # noqa: PLC0415

    from photo_tagger.vocabulary.build import (  # noqa: PLC0415
        VocabularyBuildRequest,
        build_vocabulary,
    )

    export = tmp_path / "export.txt"
    export.write_text("Animal\n\tBird\n\t\tOsprey\n", encoding="utf-8")
    warnings: list[str] = []
    handler = logger.add(
        lambda message: warnings.append(message.record["message"]),
        level="WARNING",
    )
    try:
        outcome = build_vocabulary(
            VocabularyBuildRequest(
                output=tmp_path / "vocab.txt",
                export_file=export,
                rules=TrimRules(min_uses=5),
            ),
        )
    finally:
        logger.remove(handler)

    assert outcome.result is not None
    assert outcome.result.kept == []
    assert "min_uses_above_what_an_export_counts" in warnings


def test_an_unset_minimum_is_two_for_a_library_census() -> None:
    """The default that drops the one-offs an AI wrote to a catalog, where nothing was set."""
    from photo_tagger.vocabulary.build import VocabularyBuildRequest, _rules_for  # noqa: PLC0415

    request = VocabularyBuildRequest(output=Path("v.txt"), photo_paths=(Path("a.jpg"),))
    assert _rules_for(request).min_uses == 2  # noqa: PLR2004 - the documented default


def test_a_build_that_keeps_nothing_writes_no_file(tmp_path: Path) -> None:
    """A file of comments alone is one --vocabulary refuses to load, and the build said it wrote."""
    from photo_tagger.vocabulary.build import (  # noqa: PLC0415
        VocabularyBuildRequest,
        build_vocabulary,
    )

    export = tmp_path / "export.txt"
    export.write_text("IMG 0042\n", encoding="utf-8")
    output = tmp_path / "vocab.txt"
    report = tmp_path / "dropped.csv"

    outcome = build_vocabulary(
        VocabularyBuildRequest(output=output, export_file=export, report_file=report),
    )

    assert outcome.result is not None
    assert not outcome.result.kept
    assert not output.exists()
    assert report.is_file()


def test_two_spellings_of_one_keyword_count_together_for_the_minimum() -> None:
    """Judged apart, "Osprey" once and "Ospreys" once both fell below a minimum of two."""
    census = KeywordCensus()
    census.uses.update({"Osprey": 1, "Ospreys": 1, "Fluke": 1})

    result = trim(census, TrimRules(min_uses=2))

    assert result.kept == ["Osprey"]


def test_two_terms_of_symbols_alone_are_not_one_concept() -> None:
    """Their loose keys are both empty, which put every emoji in one bucket."""
    census = KeywordCensus()
    census.uses.update({"🦅": 3, "🌊": 3})

    result = trim(census, TrimRules(min_uses=1, collapse_variants=True))

    assert sorted(result.kept) == ["🌊", "🦅"]


def test_the_winner_of_two_spellings_does_not_depend_on_the_read_order() -> None:
    """Two spellings of Bird tie on uses and fold alike: the same one must win either way."""
    forward = KeywordCensus()
    forward.uses.update({"Bird": 4, "bird": 4})
    backward = KeywordCensus()
    backward.uses.update({"bird": 4, "Bird": 4})

    rules = TrimRules(min_uses=1)

    assert trim(forward, rules).kept == trim(backward, rules).kept == ["Bird"]


def test_a_leaf_that_repeats_as_its_own_ancestor_keeps_its_line() -> None:
    """Dropping the repeated leaf gave Bird's synonym to Osprey's line."""
    census = KeywordCensus()
    census.add(["Bird", "Osprey", "Bird"], credit_ancestors=False)
    census.add_synonyms("Bird", ["Fowl"])
    census.uses.update({"Osprey": 1})

    rendered = render_vocabulary(trim(census, TrimRules(min_uses=1)))

    lines = rendered.splitlines()
    assert "Bird {Fowl}" in lines
    assert not any(line.endswith("Osprey {Fowl}") for line in lines)


@pytest.mark.parametrize("spelling", ["Raptor", "raptors"])
def test_an_export_synonym_follows_a_term_the_organizer_folded(spelling: str) -> None:
    """Raptor folded into Osprey, so the synonym of Raptor belongs on Osprey, not nowhere."""
    census = KeywordCensus()
    census.uses.update({"Osprey": 3, "Raptor": 2, "Bird": 4})
    census.synonyms[spelling] = ["Hawkeye", "bird"]
    result = TrimResult(
        kept=["Osprey", "Bird"],
        census=census,
        synonyms={"Osprey": ["Raptor"]},
    )

    lines = render_vocabulary(result).splitlines()

    assert "Osprey {Raptor} {Hawkeye}" in lines
    assert not any("{bird}" in line for line in lines)


def test_a_shape_rejected_spelling_does_not_lend_its_uses_to_a_keyword() -> None:
    """Bird used once is rare, whatever the shape-rejected "Bird&" was used."""
    census = KeywordCensus()
    census.uses.update({"Bird": 1, "Bird&": 9})

    assert trim(census, TrimRules(min_uses=2)).kept == []


def test_the_cap_counts_every_spelling_of_a_keyword() -> None:
    """Osprey 3 + Ospreys 3 is used six times, more than Heron at five."""
    census = KeywordCensus()
    census.uses.update({"Osprey": 3, "Ospreys": 3, "Heron": 5})

    result = trim(census, TrimRules(min_uses=1, max_terms=1))

    assert result.kept == ["Osprey"]


def test_a_hashtag_shaped_keyword_is_kept() -> None:
    """Only "#" and a space (or any whitespace) is a comment: "#Diversity" is a keyword."""
    census = KeywordCensus()
    census.add(["#Diversity"], weight=5)

    assert trim(census).kept == ["#Diversity"]


def _built(tmp_path: Path, lines: list[str]) -> tuple[str, list[str]]:
    """Build from an export of *lines*; return the export's text and the drop report's rows."""
    export, output, report = (tmp_path / name for name in ("in.txt", "out.txt", "dropped.csv"))
    export.write_text("\n".join(lines), encoding="utf-8")
    build_vocabulary(VocabularyBuildRequest(output=output, export_file=export, report_file=report))
    return output.read_text(encoding="utf-8"), report.read_text(encoding="utf-8").splitlines()[1:]


def test_a_build_from_an_export_keeps_every_place_of_a_term(tmp_path: Path) -> None:
    """A second tree of a curated catalog was lost, and its photos went to the first one."""
    lines = ["Animal", "Animal|Bird", "Machine", "Machine|Construction"]
    lines += ["Animal|Bird|Crane", "Machine|Construction|Crane {Hoist}", "Construction|Crane"]

    text, dropped = _built(tmp_path, lines)

    source, built = (
        Vocabulary.from_entries(parse_keyword_lines(vocabulary))
        for vocabulary in ("\n".join(lines), text)
    )
    for keyword in ("Crane<Bird", "Crane<Machine", "Crane", "Hoist<Machine"):
        assert built.snap([keyword]) == source.snap([keyword])
    # "Construction|Crane" is the end of a longer path, so it is no place of its own.
    assert dropped == []


@pytest.mark.parametrize("other", ["crane", "Cranes"])
def test_a_place_of_another_spelling_is_kept_too(tmp_path: Path, other: str) -> None:
    """The trim keeps one spelling of a keyword, and lost the tree that only the other was in."""
    lines = ["Animal", "Animal|Bird", "Animal|Bird|Crane", "Machine", f"Machine|{other}"]

    text, dropped = _built(tmp_path, lines)

    assert {"Animal|Bird|Crane", "Machine|Crane"} <= set(text.splitlines())
    assert dropped == [f"{other},1,variant,kept Crane"]


def test_a_term_filed_under_many_parents_is_capped_and_reported(tmp_path: Path) -> None:
    """A catalog that a tool filled can file one word under forty parents."""
    parents = [f"{first}{second}" for first in "ABCDE" for second in "abcdefgh"]

    text, dropped = _built(tmp_path, [*parents, *(f"{parent}|Sky" for parent in parents)])

    written = [line for line in text.splitlines() if line.endswith("|Sky")]
    # The cap. All are used once, so the first by name are kept.
    assert written == [f"{parent}|Sky" for parent in parents[:5]]
    unused = [row.split(",")[0] for row in dropped]
    assert sorted(written + unused) == sorted(f"{parent}|Sky" for parent in parents)


def test_the_drop_report_names_the_places_a_library_build_left_out() -> None:
    """Photos drift between parents, so one place is kept; the choice was made without a word."""
    census = KeywordCensus()
    census.add(["Animal", "Bird", "Crane"], weight=5)
    census.add(["Machine", "Crane"], weight=2)
    # The same place as the first, once the parent nobody keeps is out of it.
    census.add(["Animal", "Bird", "2024", "Crane"], weight=3)
    result = trim(census)

    assert "Machine|Crane" not in render_vocabulary(result).splitlines()
    rows = render_drop_report(result).splitlines()
    assert [row for row in rows if "Crane" in row] == [
        "Machine|Crane,2,other-place,kept Animal|Bird|Crane",
    ]
    # Without hierarchies no place was chosen.
    assert "Crane" not in render_drop_report(result, flat=True)


def test_a_dropped_parent_does_not_make_a_place() -> None:
    """Each year filed the crane once, and together they took it out of the tree most photos had."""
    census = KeywordCensus()
    census.add(["Animal", "Bird", "Crane"], weight=3)
    for year in range(2021, 2026):
        census.add([str(year), "Crane"])
    result = trim(census)

    assert "Animal|Bird|Crane" in render_vocabulary(result).splitlines()
    assert "other-place" not in render_drop_report(result)


def test_a_library_build_keeps_the_place_that_most_photos_have() -> None:
    """A place counts for all spellings, and for all chains that a dropped parent told apart."""
    census = KeywordCensus()
    census.add(["Machine", "Crane"], weight=4)
    census.add(["Animal", "2023", "Crane"], weight=3)
    census.add(["Animal", "2024", "Crane"], weight=2)
    census.add(["Animal", "Cranes"], weight=2)
    result = trim(census)

    assert "Animal|Crane" in render_vocabulary(result).splitlines()
    assert "Machine|Crane,4,other-place,kept Animal|Crane" in render_drop_report(result)
