"""Tests for the pure half of the metadata code: payloads, IPTC limits, and what a write changes."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

from photo_tagger.config import TAG_EXIF_IMAGE_DESCRIPTION
from photo_tagger.fields import ExtraFields, FieldSpec
from photo_tagger.metadata import (
    SOFTWARE_AGENT,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    FieldSources,
    format_metadata_value,
    history_event_param,
)
from photo_tagger.metadata.codec import (
    _coerce_to_list,
    _dedup_preserving_first_case,
    _read_key,
    accumulate_keyword_blocks,
    block_has_indicator,
    build_write_payload,
    caption_in_targets,
    dedup_keyword_set,
    escaped_for_arguments,
    field_values,
    fit_iptc,
    iptc_digest_refresh,
    iptc_recoding,
    printable_tags,
    readings_for_field,
    unkept_tags,
    value_is_present,
    with_utf8_iptc,
)
from photo_tagger.metadata.tags import (
    DESCRIPTION_FIELD,
    KEYWORD_VIEWS,
    TAGGED_INDICATOR_TAGS,
    TITLE_FIELD,
    block_damage,
)
from photo_tagger.metadata.write_plan import WriteTarget
from photo_tagger.models import KeywordSet


def test_format_metadata_value_passes_strings_through() -> None:
    """Strings are returned unchanged."""
    assert format_metadata_value("hello") == "hello"


def test_format_metadata_value_joins_iterables_and_drops_blanks() -> None:
    """Lists/tuples/sets render as comma-joined strings, blanks removed."""
    assert format_metadata_value(["a", "", "b"]) == "a, b"
    assert format_metadata_value(("a", "b")) == "a, b"


def test_format_metadata_value_falls_back_to_str() -> None:
    """Non-string scalars fall back to str()."""
    assert format_metadata_value(42) == "42"
    assert format_metadata_value(None) == "None"


def test_coerce_to_list_handles_scalar_and_iterable() -> None:
    """Scalar values become single-element lists; lists are filtered."""
    assert _coerce_to_list("solo") == ["solo"]
    assert _coerce_to_list("") == []
    assert _coerce_to_list(["a", "", " "]) == ["a"]
    assert _coerce_to_list(("a", "b")) == ["a", "b"]


def test_dedup_preserving_first_case_collapses_case_duplicates() -> None:
    """Duplicates that differ only by case are folded into the first-seen casing."""
    out = _dedup_preserving_first_case(["Bird", "bird", "BIRD", "Beach"])
    assert out == ["Bird", "Beach"]


def test_a_keyword_that_two_tags_spell_with_another_accent_is_read_once() -> None:
    """XMP with the accent as a mark of its own beside IPTC without: a save wrote both to each."""
    apart = "Cafe\u0301"
    keywords = KeywordSet(subject=[apart, "Café"], hierarchical=[f"Place|{apart}", "Place|Café"])

    dedup_keyword_set(keywords)

    assert keywords == KeywordSet(subject=[apart], hierarchical=[f"Place|{apart}"])


def test_dedup_preserving_first_case_preserves_order() -> None:
    """Unique entries appear in their original order."""
    assert _dedup_preserving_first_case(["b", "a", "c"]) == ["b", "a", "c"]


def test_dedup_preserving_first_case_handles_empty() -> None:
    """An empty input returns an empty list, not None."""
    assert _dedup_preserving_first_case([]) == []


def test_dedup_drops_the_iptc_cut_of_a_long_keyword_and_keeps_a_short_one() -> None:
    """The 64-byte IPTC copy of a long keyword goes; a short keyword that is no cut stays."""
    long_keyword = "Ж" * 40  # 80 bytes of UTF-8
    cut = "Ж" * 32  # what IPTC keeps of it
    keywords = KeywordSet(subject=[long_keyword, "Beach", cut.lower(), "Ж"])

    dedup_keyword_set(keywords)

    assert keywords.subject == [long_keyword, "Beach", "Ж"]


@pytest.mark.parametrize(
    ("whole", "cut"),
    [
        ("Cafe\u030112345", "Café12"),  # cut with the mark, which later became one letter
        ("Cafe\u030112345", "Café123"),
        ("Café12345", "Cafe\u030112"),
        ("Café12345", "Cafe\u0301123"),  # 64 bytes when it was cut, 65 with the mark of today
    ],
)
def test_dedup_drops_an_iptc_cut_that_types_the_accent_in_another_way(whole: str, cut: str) -> None:
    """A mark of its own takes a byte more than one letter, so the two are cut at other places."""
    start = "A" * 56
    keywords = KeywordSet(subject=[start + whole, start + cut, f"{start}Café1"])

    dedup_keyword_set(keywords)

    assert keywords.subject == [start + whole, f"{start}Café1"]


@pytest.mark.parametrize(
    "keywords",
    [
        ["A" * 56 + "Cafe\u0301123"],  # 65 bytes, and 64 with the accent in its letter
        # The museum, and its children's one: a cut only as Hangul letters, which take more bytes.
        ["국립중앙박물관", "국립중앙박물관어린이"],
    ],
)
def test_dedup_keeps_a_keyword_that_is_no_cut_of_another(keywords: list[str]) -> None:
    """What fits into IPTC in one Unicode form was not cut there, so it is no copy to drop."""
    found = KeywordSet(subject=list(keywords))

    dedup_keyword_set(found)

    assert found.subject == keywords


def test_fit_iptc_folds_two_long_keywords_that_share_their_first_bytes() -> None:
    """Cut to 64 bytes, two different keywords read the same: IPTC holds that entry once."""
    first, second = "a" * 64 + "one", "a" * 64 + "two"

    fitted = fit_iptc({"IPTC:Keywords": [first, "b", second]})

    assert fitted["IPTC:Keywords"] == ["a" * 64, "b"]


def test_build_write_payload_produces_lightroom_compatible_keys() -> None:
    """Embedded writes include IPTC mirrors; sidecar writes stick to XMP-only tags."""
    embedded = build_write_payload(
        KeywordSet(subject=["Beach"], hierarchical=["Animal|Bird"], weighted=["Beach"]),
        description="A short desc.",
        title="A title",
        use_sidecar=False,
    )
    assert embedded["XMP-dc:Subject"] == ["Beach"]
    assert embedded["IPTC:Keywords"] == ["Beach"]
    assert embedded["XMP-lr:HierarchicalSubject"] == ["Animal|Bird"]
    assert embedded["XMP:WeightedFlatSubject"] == ["Beach"]
    assert embedded["XMP-dc:Description-x-default"] == "A short desc."
    assert embedded["EXIF:ImageDescription"] == "A short desc."
    assert embedded["XMP-dc:Title-x-default"] == "A title"
    assert embedded["IPTC:ObjectName"] == "A title"

    sidecar = build_write_payload(
        KeywordSet(subject=["Beach"], hierarchical=["Animal|Bird"], weighted=["Beach"]),
        description="A short desc.",
        title="A title",
        use_sidecar=True,
    )
    assert sidecar["XMP-dc:Subject"] == ["Beach"]
    assert sidecar["XMP-dc:Title-x-default"] == "A title"
    assert "IPTC:Keywords" not in sidecar
    assert "IPTC:ObjectName" not in sidecar
    assert "EXIF:ImageDescription" not in sidecar


def test_every_tag_of_the_field_table_is_written_and_read() -> None:
    """The payload, the presence scan, and the readers take their tags from one table."""
    keywords = KeywordSet(subject=["a"], hierarchical=["b"], weighted=["c"])
    embedded = build_write_payload(keywords, description="d", title="t", use_sidecar=False)
    sidecar = build_write_payload(keywords, description="d", title="t", use_sidecar=True)
    for spec in (TITLE_FIELD, DESCRIPTION_FIELD, *KEYWORD_VIEWS):
        assert set(spec.xmp_tags) <= set(sidecar)
        assert set(spec.xmp_tags) | set(spec.embedded_tags) <= set(embedded)
        assert not set(spec.embedded_tags) & set(sidecar)
        assert set(spec.read_tags) <= set(TAGGED_INDICATOR_TAGS)


def test_build_write_payload_skips_blank_values() -> None:
    """Empty keyword lists / blank title and description produce no entries."""
    payload = build_write_payload(KeywordSet(), description=None, title=None, use_sidecar=True)
    assert payload == {}


def test_history_event_param_names_the_version_and_the_time() -> None:
    """The entry says who saved, when, and that only the metadata changed."""
    param = history_event_param(datetime(2026, 9, 24, 10, 0, tzinfo=UTC))

    assert param == (
        "-XMP-xmpMM:History+={Action=saved,When=2026-09-24T10:00:00+00:00,"
        f"SoftwareAgent={SOFTWARE_AGENT},Changed=/metadata}}"
    )


def test_build_write_payload_sets_the_exif_description_only_when_embedding() -> None:
    """A sidecar holds XMP only; the photo itself also gets the real IFD0 tag replaced."""
    sidecar = build_write_payload(
        KeywordSet(),
        description="A short desc.",
        title=None,
        use_sidecar=True,
    )
    assert TAG_EXIF_IMAGE_DESCRIPTION not in sidecar
    embedded = build_write_payload(
        KeywordSet(),
        description="A short desc.",
        title=None,
        use_sidecar=False,
    )
    assert embedded[TAG_EXIF_IMAGE_DESCRIPTION] == "A short desc."


def test_value_is_present_distinguishes_blanks_from_content() -> None:
    """Blank strings, None, and empty lists count as "no value"."""
    assert value_is_present("hello") is True
    assert value_is_present(["", "x"]) is True
    assert value_is_present(0) is True  # numeric 0 stringifies to "0"
    assert value_is_present(None) is False
    assert value_is_present("") is False
    assert value_is_present("   ") is False
    assert value_is_present([]) is False
    assert value_is_present(["", " "]) is False


def test_block_has_indicator_matches_any_indicator_tag() -> None:
    """Any populated indicator tag flips the indicator True; otherwise False."""
    assert block_has_indicator([{"XMP:Subject": ["Beach"]}]) is True
    assert block_has_indicator([{"XMP:Description": "A scene."}]) is True
    assert block_has_indicator([{"IPTC:ObjectName": "A title"}]) is True
    # Non-indicator tag alone (e.g., file size) should not trigger the indicator.
    assert block_has_indicator([{"File:FileSize": 1234}]) is False
    assert block_has_indicator([{"XMP:Subject": []}]) is False
    assert block_has_indicator([]) is False


def test_field_values_match_the_read_spelling_and_prefer_the_sidecar() -> None:
    """XMP-dc:Creator comes back as XMP:Creator, a blank value is no value, and a sidecar wins."""
    from photo_tagger.metadata import field_values  # noqa: PLC0415

    blocks = [
        {"SourceFile": "a.jpg", "XMP:Creator": "Ada", "EXIF:Artist": " ", "IPTC:By-line": "Ada"},
        {"SourceFile": "a.xmp", "XMP:Creator": ["Grace", "Ada"]},
    ]
    tags = ("XMP-dc:Creator", "EXIF:Artist", "IFD0:Artist", "iptc:by-line", "EXIF:Copyright")
    found = field_values(blocks, tags)
    assert found.values == {"XMP-dc:Creator": "Grace, Ada", "iptc:by-line": "Ada"}
    assert found.image == {"XMP-dc:Creator": "Ada", "iptc:by-line": "Ada"}
    assert found.sidecar == {"XMP-dc:Creator": "Grace, Ada"}


def test_field_values_find_a_family_one_group_by_the_tag_name() -> None:
    """System:, Canon:, and Keys: come back under File:, MakerNotes:, and QuickTime:."""
    from photo_tagger.metadata import field_values  # noqa: PLC0415

    blocks = [
        {
            "SourceFile": "a.mov",
            "File:FileModifyDate": "2019:01:02 03:04:05",
            "MakerNotes:OwnerName": "Ada",
            "QuickTime:CreationDate": "2018:01:01",
        },
    ]
    tags = ("System:FileModifyDate", "Canon:OwnerName", "Keys:CreationDate", "Keys:Missing")
    assert field_values(blocks, tags).image == {
        "System:FileModifyDate": "2019:01:02 03:04:05",
        "Canon:OwnerName": "Ada",
        "Keys:CreationDate": "2018:01:01",
    }


def test_a_sidecar_counts_the_photo_s_tags_as_its_own_unless_opted_out() -> None:
    """A write into the photo checks the photo; one into a sidecar checks both unless opted out."""
    from pathlib import Path  # noqa: PLC0415

    from photo_tagger.metadata import FieldSources  # noqa: PLC0415
    from photo_tagger.metadata.write_plan import WriteTarget  # noqa: PLC0415

    found = FieldSources(image={"EXIF:Copyright": "a"}, sidecar={"XMP:Rights": "b"})
    photo = WriteTarget(path=Path("a.jpg"), use_sidecar=False, existed=True)
    sidecar = WriteTarget(path=Path("a.xmp"), use_sidecar=True, existed=True)
    fields = ExtraFields(notice="(c)")
    assert found.held_by(photo, fields) == {"EXIF:Copyright": "a"}
    assert found.held_by(sidecar, fields) == found.values
    alone = ExtraFields(notice="(c)", preserve_from_photo=False)
    assert found.held_by(sidecar, alone) == {"XMP:Rights": "b"}


def test_fit_bytes_never_cuts_inside_a_character() -> None:
    """A cut that lands inside a multi-byte character drops the whole character."""
    from photo_tagger.metadata.codec import _fit_bytes  # noqa: PLC0415

    assert _fit_bytes("a" * 31 + "Ł", 32) == "a" * 31
    assert _fit_bytes("short", 32) == "short"


def test_fit_iptc_cuts_only_iptc_values_with_a_known_limit() -> None:
    """XMP has no such limit, and an IPTC dataset without a known one is left to ExifTool."""
    from photo_tagger.metadata.codec import fit_iptc  # noqa: PLC0415

    long = "x" * 100
    fitted = fit_iptc(
        {"IPTC:By-line": long, "IPTC:Keywords": [long], "XMP-dc:Creator": long, "IPTC:Foo": long},
    )
    assert fitted == {
        "IPTC:By-line": "x" * 32,
        "IPTC:Keywords": ["x" * 64],
        "XMP-dc:Creator": long,
        "IPTC:Foo": long,
    }


def test_iptc_recoding_only_when_a_new_value_needs_utf8() -> None:
    """ASCII values keep the block as it is; a non-ASCII one re-encodes the values already there."""
    from photo_tagger.metadata.codec import iptc_recoding  # noqa: PLC0415

    current = {"IPTC:City": "Zürich", "IPTC:ApplicationRecordVersion": 4, "XMP:Title": "t"}
    assert iptc_recoding({"IPTC:By-line": "Ada"}, current) == {}
    assert iptc_recoding({"IPTC:By-line": "Łukasz"}, current) == {
        "IPTC:CodedCharacterSet": "UTF8",
        "IPTC:City": "Zürich",
    }
    utf8 = {**current, "IPTC:CodedCharacterSet": "\x1b%G"}
    assert iptc_recoding({"IPTC:By-line": "Łukasz"}, utf8) == {}


def test_writable_in_drops_the_groups_a_file_type_cannot_hold() -> None:
    """IPTC goes nowhere in a WebP or a CR3, so it is not sent there at all."""
    from pathlib import Path  # noqa: PLC0415

    from photo_tagger.metadata.codec import writable_in  # noqa: PLC0415

    tags = {"IPTC:Keywords": ["a"], "XMP-dc:Subject": ["a"], "EXIF:Artist": "Ada"}
    assert writable_in(Path("x.webp"), tags) == {"XMP-dc:Subject": ["a"], "EXIF:Artist": "Ada"}
    assert writable_in(Path("x.CR3"), tags) == {"XMP-dc:Subject": ["a"], "EXIF:Artist": "Ada"}
    assert writable_in(Path("x.jpg"), tags) == tags


def test_changed_payload_matches_tag_names_whatever_their_case() -> None:
    """``xmp-dc:rights`` reads back as XMP:Rights, so the same value is not written again."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload: dict[str, str | list[str]] = {"xmp-dc:rights": "R"}
    assert changed_payload(payload, {"XMP:Rights": "R"}, use_sidecar=False) == {}


# A photo as Lightroom leaves it: the main tags as photo-tagger wrote them, no copies of them.
_LIGHTROOM_SAVED: dict[str, object] = {
    "XMP:Subject": ["Animal", "Duck"],
    "XMP:HierarchicalSubject": "animal|Bird|Duck",
    "XMP:WeightedFlatSubject": ["Animal", "Duck"],
    "XMP:Title": "T" * 70,
    "XMP:Description": "A duck.",
    "EXIF:ImageDescription": "A duck.",
}


def _lightroom_rerun_payload(title: str = "T" * 70) -> dict[str, str | list[str]]:
    """Return what a cached rerun wants on that photo, with *title* as its title."""
    from photo_tagger.metadata.codec import build_write_payload, fit_iptc  # noqa: PLC0415

    keywords = KeywordSet(
        subject=["Animal", "Duck"],
        hierarchical=["animal|Bird|Duck", "Animal|Bird"],
        weighted=["Animal", "Duck"],
    )
    return fit_iptc(build_write_payload(keywords, "A duck.", title, use_sidecar=False))


@pytest.mark.parametrize("use_sidecar", [False, True])
def test_changed_payload_ignores_the_copies_lightroom_drops(*, use_sidecar: bool) -> None:
    """A missing copy of a value the file holds is no change, so the file keeps its mtime."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload = _lightroom_rerun_payload()

    assert changed_payload(payload, _LIGHTROOM_SAVED, use_sidecar=use_sidecar) == {}


def test_changed_payload_restores_the_copies_with_a_real_change() -> None:
    """A new title is written with every copy the file lacks, its own and the others."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload = _lightroom_rerun_payload(title="New")

    assert set(changed_payload(payload, _LIGHTROOM_SAVED, use_sidecar=False)) == {
        "XMP-dc:Title-x-default",
        "IPTC:ObjectName",
        "IPTC:Keywords",
        "IPTC:Caption-Abstract",
        "XMP-tiff:ImageDescription-x-default",
        "XMP-lr:HierarchicalSubject",
    }


@pytest.mark.parametrize(
    ("tag", "value", "written"),
    [
        ("IPTC:ObjectName", "Old title", "IPTC:ObjectName"),
        ("EXIF:ImageDescription", "Camera placeholder", "EXIF:ImageDescription"),
        ("XMP:ImageDescription", "Old text", "XMP-tiff:ImageDescription-x-default"),
        # One entry too many, another case, the short path alone, and no hierarchy at all.
        ("XMP:HierarchicalSubject", ["animal|Bird|Duck", "Plant|A"], "XMP-lr:HierarchicalSubject"),
        ("XMP:HierarchicalSubject", "Animal|Bird|Duck", "XMP-lr:HierarchicalSubject"),
        ("XMP:HierarchicalSubject", "Animal|Bird", "XMP-lr:HierarchicalSubject"),
        ("XMP:HierarchicalSubject", None, "XMP-lr:HierarchicalSubject"),
    ],
)
def test_changed_payload_keeps_a_value_that_really_differs(
    tag: str,
    value: object,
    written: str,
) -> None:
    """A stale copy, and a hierarchy that says something else, are written."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    current = _LIGHTROOM_SAVED | {tag: value}

    assert written in changed_payload(_lightroom_rerun_payload(), current, use_sidecar=False)


@pytest.mark.parametrize(
    ("wanted", "found", "written"),
    [
        # One branch has its short path and the other lacks it.
        (["A|B", "A|B|C", "D|E", "D|E|F"], ["A|B", "A|B|C", "D|E|F"], False),
        # Two levels missing at once.
        (["A|B|C|D", "A|B", "A|B|C"], ["A|B|C|D"], False),
        # A short path taken away on purpose, and one spelled in another case.
        (["A|B|C"], ["A|B", "A|B|C"], True),
        (["a|b", "A|B|C"], ["A|B", "A|B|C"], True),
        # The short path has the accent in its letter, and the file as a mark of its own.
        (["A|Cafe\u0301|C", "A|Café"], ["A|Cafe\u0301|C"], False),
    ],
)
def test_changed_payload_compares_hierarchies_branch_by_branch(
    wanted: list[str],
    found: list[str],
    *,
    written: bool,
) -> None:
    """Only a short path that the file never had is implied by a longer one."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload: dict[str, str | list[str]] = {"XMP-lr:HierarchicalSubject": wanted}
    changed = changed_payload(payload, {"XMP:HierarchicalSubject": found}, use_sidecar=False)

    assert bool(changed) is written


def test_changed_payload_clears_a_copy_whose_main_tag_is_gone() -> None:
    """A cleared description also clears the EXIF text left without its XMP partner."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload: dict[str, str | list[str]] = {
        "XMP-dc:Description-x-default": "",
        "EXIF:ImageDescription": "",
    }
    changed = changed_payload(payload, {"EXIF:ImageDescription": "Old"}, use_sidecar=False)

    assert changed == {"EXIF:ImageDescription": ""}


def test_changed_payload_compares_a_copy_with_one_value_given_as_text() -> None:
    """A --set gives the main tag as text where the copy is a list of one."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload: dict[str, str | list[str]] = {"IPTC:Keywords": ["Duck"], "XMP-dc:Subject": "Duck"}

    assert changed_payload(payload, {"XMP:Subject": "Duck"}, use_sidecar=False) == {}


def test_changed_payload_writes_a_top_level_keyword() -> None:
    """A lone "Animal" is a keyword of its own, not a path that "Animal|Bird" implies."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload: dict[str, str | list[str]] = {"XMP-lr:HierarchicalSubject": ["Animal", "Animal|Bird"]}
    current = {"XMP:HierarchicalSubject": "Animal|Bird"}

    assert changed_payload(payload, current, use_sidecar=False) == payload


def test_changed_payload_ignores_missing_copies_of_long_and_credit_values() -> None:
    """IPTC cuts a long keyword, and the notice may repeat EXIF where XMP has rights of its own."""
    from photo_tagger.metadata.codec import changed_payload, fit_iptc  # noqa: PLC0415

    payload = fit_iptc(
        {
            "XMP-dc:Subject": ["K" * 70],
            "IPTC:Keywords": ["K" * 70],
            "XMP-dc:Description-x-default": "A duck.",
            "EXIF:ImageDescription": "A duck.",
            "XMP-dc:Creator": "Ada",
            "IPTC:By-line": "Ada",
            "EXIF:Copyright": "(c) Ada",
            "IPTC:CopyrightNotice": "(c) Ada",
            "XMP-dc:Rights-x-default": "© Ada",
        },
    )
    current = {
        "XMP:Subject": "K" * 70,
        "XMP:Description": "A duck.",
        "XMP:Creator": "Ada",
        "EXIF:Copyright": "(c) Ada",
        "XMP:Rights": "© Ada",
    }

    assert changed_payload(payload, current, use_sidecar=False) == {}


def test_changed_payload_keeps_a_tag_it_cannot_compare_beside_missing_copies() -> None:
    """A tag with no group always goes through, so the write happens."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload = _lightroom_rerun_payload() | {"Artist": "Ada"}

    assert "Artist" in changed_payload(payload, _LIGHTROOM_SAVED, use_sidecar=False)


def test_changed_payload_writes_a_set_tag_that_is_no_copy() -> None:
    """A --set of a copy's tag to a value of its own is written, though the main tag matches."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload = _lightroom_rerun_payload() | {"IPTC:ObjectName": "Slug"}
    alone: dict[str, str | list[str]] = {"IPTC:ObjectName": "T" * 64}

    changed = changed_payload(payload, _LIGHTROOM_SAVED, use_sidecar=False)
    assert changed["IPTC:ObjectName"] == "Slug"
    assert changed_payload(alone, _LIGHTROOM_SAVED, use_sidecar=False) == alone


def test_tag_family_knows_multi_group_and_family_one_names() -> None:
    """EXIF:IFD0:Copyright and IFD0:Copyright are EXIF, so a GIF drops them before comparing."""
    from photo_tagger.fields import tag_family  # noqa: PLC0415

    assert tag_family("EXIF:IFD0:Copyright") == "EXIF"
    assert tag_family("IFD0:Copyright") == "EXIF"
    assert tag_family("XMP-dc:Title") == "XMP"
    assert tag_family("Artist") == ""


def test_iptc_recoding_fits_special_instructions_to_its_limit() -> None:
    """A 247-byte Latin-1 SpecialInstructions grew past 256 bytes in UTF-8 and was cut mid-word."""
    from photo_tagger.metadata.codec import iptc_recoding  # noqa: PLC0415

    current = {"IPTC:SpecialInstructions": "é" * 247}
    recoded = iptc_recoding({"IPTC:By-line": "Łukasz"}, current)
    text = recoded["IPTC:SpecialInstructions"]
    assert len(text.encode("utf-8")) <= 256  # noqa: PLR2004 - the dataset's limit
    assert text == "é" * 128  # cut on a character, never inside one


def test_iptc_recoding_leaves_a_block_with_an_unknown_non_ascii_dataset() -> None:
    """With no known limit, a re-encoded value could be cut anywhere: the block is left alone."""
    from photo_tagger.metadata.codec import iptc_recoding  # noqa: PLC0415

    current = {"IPTC:SomeNewDataset": "Café"}
    assert iptc_recoding({"IPTC:By-line": "Łukasz"}, current) == {}


def test_iptc_recoding_sees_non_ascii_inside_a_list_of_an_unknown_dataset() -> None:
    """Str() of a list escaped the no-break space into ASCII, and the guard let it through."""
    from photo_tagger.metadata.codec import iptc_recoding  # noqa: PLC0415

    current = {"IPTC:SomeNewList": ["Photo\xa0Paris"]}
    assert iptc_recoding({"IPTC:By-line": "Łukasz"}, current) == {}


def test_iptc_recoding_never_copies_back_a_dataset_set_in_another_spelling() -> None:
    """A --set of IPTC:IPTCApplication:Headline lost to the old Headline copied back."""
    from photo_tagger.metadata.codec import iptc_recoding  # noqa: PLC0415

    current = {"IPTC:Headline": "Old"}
    recoded = iptc_recoding({"IPTC:IPTCApplication:Headline": "Łódź"}, current)
    assert "IPTC:Headline" not in recoded


def test_iptc_recoding_is_case_insensitive_and_skips_an_unread_block() -> None:
    """A --set in lower case replaces the value, and a failed read re-encodes nothing."""
    from photo_tagger.metadata.codec import iptc_recoding  # noqa: PLC0415

    current = {"IPTC:City": "Zürich", "IPTC:Headline": "(Binary data 50 bytes, use -b option)"}
    recoded = iptc_recoding({"iptc:city": "Łódź"}, current)
    assert "IPTC:City" not in recoded
    assert "IPTC:Headline" not in recoded
    assert iptc_recoding({"IPTC:City": "Łódź"}, None) == {}


_CURRENT_DIGEST = {"Photoshop:IPTCDigest": "abc", "File:CurrentIPTCDigest": "abc"}
_KEYWORDS = {"IPTC:Keywords": ["Frog"]}
_MIRRORED = {**_KEYWORDS, "XMP-dc:Subject": ["Frog"], "XMP-dc:Creator": "Ada"}
_REFRESH = {"Photoshop:IPTCDigest": "new"}


@pytest.mark.parametrize(
    ("payload", "pending", "current", "expected"),
    [
        (_MIRRORED, _KEYWORDS, _CURRENT_DIGEST, _REFRESH),
        # Case-insensitive, as ExifTool is, and only the IPTC that changes needs its partner.
        (
            {"iptc:by-line": "Ada", "xmp-dc:creator": "Ada", "IPTC:City": "Bern"},
            {"iptc:by-line": "Ada"},
            _CURRENT_DIGEST,
            _REFRESH,
        ),
        # A --set of IPTC with no XMP partner: Lightroom must still read the new value from IPTC.
        ({**_MIRRORED, "IPTC:City": "Bern"}, {"IPTC:City": "Bern"}, _CURRENT_DIGEST, {}),
        (
            {**_MIRRORED, "IPTC:City": "Bern"},
            {**_KEYWORDS, "IPTC:City": "Bern"},
            _CURRENT_DIGEST,
            {},
        ),
        (_KEYWORDS, _KEYWORDS, _CURRENT_DIGEST, {}),
        # No IPTC changes: the digest still matches.
        (_MIRRORED, {"XMP-dc:Subject": ["Frog"]}, _CURRENT_DIGEST, {}),
        # Stale before the write: another program changed the IPTC, which a refresh would hide.
        (
            _MIRRORED,
            _KEYWORDS,
            {"Photoshop:IPTCDigest": "abc", "File:CurrentIPTCDigest": "def"},
            {},
        ),
        # No digest at all, or a failed read.
        (_MIRRORED, _KEYWORDS, {"File:CurrentIPTCDigest": "abc"}, {}),
        (_MIRRORED, _KEYWORDS, None, {}),
    ],
)
def test_iptc_digest_refresh_only_when_iptc_and_xmp_still_agree(
    payload: dict[str, str | list[str]],
    pending: dict[str, str | list[str]],
    current: dict[str, str] | None,
    expected: dict[str, str],
) -> None:
    """A mirrored IPTC write refreshes a digest that matched, so Lightroom sees no outside edit."""
    from photo_tagger.metadata.codec import iptc_digest_refresh  # noqa: PLC0415

    assert iptc_digest_refresh(payload, pending, current) == expected


def test_a_set_of_the_iptc_digest_wins_over_the_refresh() -> None:
    """A --set of the digest by hand is the user's choice, even when its value is unchanged."""
    from photo_tagger.metadata.codec import iptc_digest_refresh  # noqa: PLC0415

    payload = {**_MIRRORED, "IPTCDigest": "abc"}
    assert iptc_digest_refresh(payload, _KEYWORDS, _CURRENT_DIGEST) == {}


def test_read_list_reads_the_iptc_digests_only_for_an_iptc_write() -> None:
    """The digest check needs both digests, and an XMP-only write costs no extra tags."""
    from photo_tagger.metadata.codec import read_list  # noqa: PLC0415

    assert read_list({"IPTC:Keywords": ["Frog"]})[-2:] == [
        "Photoshop:IPTCDigest",
        "File:CurrentIPTCDigest",
    ]
    assert read_list({"XMP-dc:Title": "Frog"}) == ["XMP-dc:Title"]


def test_a_set_of_processing_software_wins_over_the_stamp_in_any_spelling() -> None:
    """A --set of the tag, with or without a group, is the user's choice and is not overwritten."""
    from photo_tagger.metadata.codec import software_stamp  # noqa: PLC0415

    for tag in ("EXIF:ProcessingSoftware", "IFD0:processingsoftware", "ProcessingSoftware"):
        assert software_stamp({tag: "MyTool"}, use_sidecar=False) == {}
    assert software_stamp({"XMP-dc:Title": "t"}, use_sidecar=False)


def test_sidecar_can_hold_knows_the_exif_family_one_groups() -> None:
    """IFD0 and ExifIFD are EXIF too, so a sidecar can hold none of them."""
    from photo_tagger.metadata import sidecar_can_hold  # noqa: PLC0415

    assert not sidecar_can_hold({"IFD0:Copyright": "c", "ExifIFD:Artist": "a", "IPTC:City": "x"})
    assert not sidecar_can_hold({"IFD2:Copyright": "c", "MakerNotes:OwnerName": "o"})
    assert sidecar_can_hold({"IFD0:Copyright": "c", "XMP-dc:Rights": "r"})


def test_read_list_skips_ungrouped_tags_and_read_key_handles_ifd0() -> None:
    """Ungrouped --set names never reach get_tags as bare -option flags."""
    from photo_tagger.metadata.codec import _read_key, read_list  # noqa: PLC0415

    assert _read_key("IFD0:Copyright") == "EXIF:Copyright"
    assert _read_key("EXIF:IFD0:Copyright") == "EXIF:Copyright"
    assert read_list({"restore_original": "1", "XMP-dc:Title": "Hi"}) == ["XMP-dc:Title"]


def test_changed_payload_compares_an_ifd0_tag_with_its_exif_read() -> None:
    """A --set IFD0:Copyright reads back as EXIF:Copyright, so an equal value is not rewritten."""
    from photo_tagger.metadata.codec import changed_payload  # noqa: PLC0415

    payload: dict[str, str | list[str]] = {"IFD0:Copyright": "(c) Ada"}
    assert changed_payload(payload, {"EXIF:Copyright": "(c) Ada"}, use_sidecar=False) == {}
    changed = changed_payload(payload, {"EXIF:Copyright": "(c) Grace"}, use_sidecar=False)
    assert changed == payload


def test_recovered_restores_utf8_bytes_undefined_in_cp1252() -> None:
    """Unmarked UTF-8 IPTC containing 0x81/0x8D/0x90 bytes (Ł, č, Đ) still recovers cleanly."""
    from photo_tagger.metadata.codec import _recovered  # noqa: PLC0415

    # cspell:disable-next-line - non-English names containing UTF-8 bytes undefined in cp1252.
    for original in ("Łukasz", "český", "Đorđe", "José"):
        garbled = original.encode("utf-8").decode("latin-1")
        assert _recovered(garbled) == original


def test_escaped_for_arguments_catches_whitespace_only_newline() -> None:
    """A bare newline tag value is still escaped with -E instead of splitting stdin."""
    from photo_tagger.metadata.codec import escaped_for_arguments  # noqa: PLC0415

    out = escaped_for_arguments({"tags": {"XMP-dc:Title": "\n"}, "params": []})
    assert "-E" in out["params"]
    assert out["tags"]["XMP-dc:Title"] == "&#xa;"


def test_escaped_for_arguments_leaves_ordinary_values_alone() -> None:
    """Only a value that a plain argument line would change costs the switch to ``-E``."""
    from photo_tagger.metadata.codec import escaped_for_arguments  # noqa: PLC0415

    plain: dict[str, object] = {
        "tags": {"XMP-dc:Title": "a & b ", "XMP-dc:Subject": ["x y"]},
        "params": [],
    }
    assert escaped_for_arguments(plain) is plain


def test_png_drops_iptc_tags_before_write() -> None:
    """Embedded PNG writes skip IPTC so ExifTool does not fail with a minor error and retry."""
    from pathlib import Path  # noqa: PLC0415

    from photo_tagger.metadata.codec import writable_in  # noqa: PLC0415

    kept = writable_in(Path("shot.png"), {"XMP-dc:Title": "Hi", "IPTC:ObjectName": "Hi"})
    assert kept == {"XMP-dc:Title": "Hi"}


@pytest.mark.parametrize("spelling", ["xmp-dc:title", "XMP-dc:Title", "XMP:Title"])
def test_a_set_tag_replaces_the_generated_one_it_reads_back_as(spelling: str) -> None:
    """
    --set xmp-dc:title=Foo beside a generated title kept both keys, and they fought.

    The generated one is written as XMP-dc:Title-x-default, so a match by raw name missed it too.
    """
    payload = build_write_payload(
        KeywordSet(),
        None,
        "Bar",
        use_sidecar=False,
        extra={spelling: "Foo"},
    )
    assert payload[spelling] == "Foo"
    assert "XMP-dc:Title-x-default" not in payload
    assert payload["IPTC:ObjectName"] == "Bar"  # a different tag stays


def test_a_set_rights_replaces_the_copyright_flag_s_rights() -> None:
    """--copyright and --set XMP-dc:Rights=... both landed in extra, and fought on every run."""
    payload = build_write_payload(
        KeywordSet(),
        None,
        None,
        use_sidecar=True,
        extra={"XMP-dc:Rights-x-default": "(c) Ada", "XMP-dc:Rights": "Custom"},
    )
    rights = [tag for tag in payload if tag.casefold().startswith("xmp-dc:rights")]
    assert rights == ["XMP-dc:Rights"]
    assert payload["XMP-dc:Rights"] == "Custom"


def test_the_default_language_suffix_matches_in_any_case() -> None:
    """ExifTool reads -X-Default like -x-default, so a match must too."""
    payload = build_write_payload(
        KeywordSet(),
        None,
        "Bar",
        use_sidecar=True,
        extra={"XMP-dc:Title-X-Default": "Foo"},
    )
    assert payload == {"XMP-dc:Title-X-Default": "Foo"}


def test_one_spelling_each_keeps_the_last_of_one_tag() -> None:
    """The preview listed XMP-dc:Rights twice when --copyright and --set both named it."""
    from photo_tagger.metadata.codec import one_spelling_each  # noqa: PLC0415

    tags = {
        "XMP-dc:Rights-x-default": "(c) Ada",
        "XMP-dc:Rights": "Custom",
        "XMP-other:Rights": "x",
    }
    assert one_spelling_each(tags) == {"XMP-dc:Rights": "Custom", "XMP-other:Rights": "x"}


@pytest.mark.parametrize(
    ("warning", "damaged"),
    [
        ("XMP format error (no closing tag for x:xmpmeta) [x2]", True),
        ("Invalid XMP", True),
        ("Invalid XMP [x3]", True),
        # Harmless warnings that ExifTool 13.60 also prints; the photo reads fine.
        ("Invalid XMP namespace prefix 'x'", False),
        ("Invalid XMP encoding marker", False),
        ("JPEG format error", False),
        ("Microsoft Xtra format error", False),
        ("[minor] Unrecognized MakerNotes", False),
    ],
)
def test_block_damage_counts_only_the_warnings_of_unparsable_xmp(
    warning: str,
    *,
    damaged: bool,
) -> None:
    """A wide match failed strict reads, and so every save, of photos that read fine."""
    assert (block_damage({"ExifTool:Warning": warning}) == warning) is damaged


def test_unkept_tags_counts_only_the_tags_a_read_can_compare() -> None:
    """A tag a read cannot tell apart from another is no evidence that the file lost it."""
    payload: dict[str, str | list[str]] = {
        "XMP-dc:Rights": "X",
        "XMP-other:Rights": "X",
        "Photoshop:Urgency": "1",
        "XMP-dc:Title": "T",
    }

    assert unkept_tags(payload, {}, use_sidecar=False) == (["XMP-dc:Title"], [])
    assert unkept_tags(payload, {"XMP:Title": "T"}, use_sidecar=False) == ([], [])


@pytest.mark.parametrize(
    ("tag", "written", "read_back"),
    [
        ("XMP-xmpRights:Marked", "true", True),
        ("XMP-xmp:Rating", "5.0", 5),
        ("EXIF:Orientation", "Horizontal (normal)", 1),
        ("EXIF:DateTimeOriginal", "2025-01-02 03:04:05", "2025:01:02 03:04:05"),
        ("IPTC:ObjectName", "Title ", "Title"),
        ("IPTC:Keywords", ["a" * 70, "a" * 65], "a" * 64),
    ],
)
def test_a_value_exiftool_normalizes_on_read_is_altered_not_lost(
    tag: str,
    written: str | list[str],
    read_back: object,
) -> None:
    """A REFUSED write fails the photo for good, so only a value that is gone may cause one."""
    payload: dict[str, str | list[str]] = {tag: written}
    key = _read_key(tag)
    assert key is not None

    assert unkept_tags(payload, {key: read_back}, use_sidecar=False) == ([], [tag])


def test_a_cleared_field_that_still_reads_back_is_not_lost() -> None:
    """Clearing x-default leaves a French title, which a read reports under the same key."""
    payload: dict[str, str | list[str]] = {"XMP-dc:Title-x-default": ""}

    lost, _altered = unkept_tags(payload, {"XMP:Title": "Titre"}, use_sidecar=False)
    assert lost == []


def _target(path: Path, *, use_sidecar: bool) -> WriteTarget:
    """Describe one file a save writes, as plan_writes would."""
    return WriteTarget(path=path, use_sidecar=use_sidecar, existed=True)


def test_caption_in_targets_counts_only_the_files_a_save_writes(tmp_path: Path) -> None:
    """A save into the photo ignores a sidecar caption; a save into the sidecar counts both."""
    in_sidecar = [CaptionValue(value="RAW Title", source=SOURCE_SIDECAR)]
    in_photo = [CaptionValue(value="Own Title", source=SOURCE_IMAGE)]
    photo = [_target(tmp_path / "IMG.JPG", use_sidecar=False)]
    sidecar = [_target(tmp_path / "IMG.xmp", use_sidecar=True)]

    assert caption_in_targets(in_sidecar, photo) is None
    assert caption_in_targets(in_sidecar, sidecar) == "RAW Title"
    assert caption_in_targets(in_photo, photo) == "Own Title"
    assert caption_in_targets(in_photo, sidecar) == "Own Title"


def test_caption_in_targets_counts_the_sidecar_wherever_it_stands_in_the_plan(
    tmp_path: Path,
) -> None:
    """The photo as the last target must not hide what the sidecar before it holds."""
    in_sidecar = [CaptionValue(value="RAW Title", source=SOURCE_SIDECAR)]
    targets = [
        _target(tmp_path / "IMG.xmp", use_sidecar=True),
        _target(tmp_path / "IMG.JPG", use_sidecar=False),
    ]

    assert caption_in_targets(in_sidecar, targets) == "RAW Title"


def test_a_template_with_nothing_to_fill_it_names_the_photo() -> None:
    """In a batch, the warning is the only sign of which photo went without a notice."""
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(str(message)), format="{message} {extra}")
    target = _target(Path("a.jpg"), use_sidecar=False)
    try:
        FieldSources().resolve(ExtraFields(notice="(c) {EXIF:Artist}"), target, photo="IMG_7.CR3")
    finally:
        logger.remove(handler)

    assert any("IMG_7.CR3" in message for message in messages)


def test_accumulate_keyword_blocks_counts_the_iptc_keywords_of_every_file() -> None:
    """The count covers IPTC alone, over the photo and its sidecar together."""
    blocks = [
        {"IPTC:Keywords": ["Frog", "Pond"], "XMP:Subject": ["Frog"]},
        {"IPTC:Keywords": "Leaf"},
    ]

    assert accumulate_keyword_blocks(blocks, KeywordSet()) == len(["Frog", "Pond", "Leaf"])


def test_dedup_keeps_a_neighbor_of_a_keyword_that_just_fits_iptc() -> None:
    """A keyword of exactly 64 bytes is never cut, so no shorter one can be its cut."""
    keywords = KeywordSet(subject=["é" + "a" * 62, "é" + "a" * 61])

    dedup_keyword_set(keywords)

    assert keywords.subject == ["é" + "a" * 62, "é" + "a" * 61]


def test_readings_look_past_a_value_already_shown() -> None:
    """The photo's own value still shows when the sidecar repeats an earlier tag."""
    spec = FieldSpec(label="Copyright", tags=("XMP:Rights", "EXIF:Copyright"))
    sidecar = {"SourceFile": "a.xmp", "XMP:Rights": "Ada", "EXIF:Copyright": "Ada"}
    photo = {"SourceFile": "a.jpg", "EXIF:Copyright": "Grace"}

    assert [r.value for r in readings_for_field(spec, [photo, sidecar])] == ["Ada", "Grace"]


def test_printable_tags_leaves_out_the_file_name_and_binary_data() -> None:
    """The file is named above the list, and a preview image has no text to show."""
    block = {
        "SourceFile": "/photos/a.jpg",
        "EXIF:ISO": 100,
        "EXIF:ThumbnailImage": "(Binary data 50 bytes, use -b option to extract)",
    }

    assert printable_tags(block) == {"EXIF:ISO": "100"}


def test_field_values_find_a_tag_named_with_two_groups() -> None:
    """EXIF:IFD0:Artist is read back as EXIF:Artist."""
    found = field_values([{"SourceFile": "a.jpg", "EXIF:Artist": "Ada"}], ["EXIF:IFD0:Artist"])

    assert found.image == {"EXIF:IFD0:Artist": "Ada"}


def test_fit_iptc_keeps_numbers_and_cuts_what_follows_them() -> None:
    """A number carried over from the file stays a number, alone or in a list."""
    payload: dict[str, Any] = {
        "IPTC:Urgency": 5,
        "IPTC:Keywords": [2026, "x" * 100],
        "IPTC:IPTCApplication:By-line": "x" * 100,
        "XMP:Keywords": "x" * 100,
    }

    assert fit_iptc(payload) == {
        "IPTC:Urgency": 5,
        "IPTC:Keywords": [2026, "x" * 64],
        "IPTC:IPTCApplication:By-line": "x" * 32,
        "XMP:Keywords": "x" * 100,
    }


def test_with_utf8_iptc_repairs_only_iptc_text() -> None:
    """A number has nothing to repair, and XMP is UTF-8 by definition."""
    garbled = "JosÃ©"
    block = {"IPTC:By-line": garbled, "IPTC:Urgency": 5, "XMP:Creator": garbled}

    assert with_utf8_iptc(block) == {
        "IPTC:By-line": "José",
        "IPTC:Urgency": 5,
        "XMP:Creator": garbled,
    }


def test_iptc_recoding_sees_a_no_break_space_inside_a_new_list() -> None:
    """Str() of a list spells the space in ASCII, and the block would have stayed Latin-1."""
    assert iptc_recoding({"IPTC:Keywords": ["Duck\xa0Pond"]}, {}) == {
        "IPTC:CodedCharacterSet": "UTF8",
    }


def test_iptc_recoding_is_not_held_back_by_tags_outside_iptc() -> None:
    """Only an unknown IPTC dataset stops the switch to UTF-8, not a name in XMP."""
    current = {"XMP:Creator": "Zoë", "IPTC:City": "Zürich"}

    assert iptc_recoding({"IPTC:By-line": "Łukasz"}, current) == {
        "IPTC:CodedCharacterSet": "UTF8",
        "IPTC:City": "Zürich",
    }


def test_iptc_recoding_names_the_values_it_had_to_cut() -> None:
    """A cut value is lost from the file, so the log says which one, and only then."""
    records: list[dict[str, Any]] = []
    handler = logger.add(lambda message: records.append(message.record["extra"]), level="WARNING")
    new = {"IPTC:By-line": "Łukasz"}
    try:
        iptc_recoding(new, {"IPTC:City": "Zürich"})
        assert records == []
        iptc_recoding(new, {"IPTC:City": "Zürich", "IPTC:Credit": "é" * 32})
    finally:
        logger.remove(handler)

    assert [extra["tags"] for extra in records] == [["IPTC:Credit"]]


def test_iptc_digest_refresh_knows_a_tag_named_with_its_group() -> None:
    """IPTC:IPTCApplication:By-line has a partner, and a --set of the digest by group wins."""
    by_line = {"IPTC:IPTCApplication:By-line": "Ada"}
    payload = {**by_line, "XMP-dc:Creator": "Ada"}

    assert iptc_digest_refresh(payload, by_line, _CURRENT_DIGEST) == _REFRESH
    by_hand = {**payload, "Photoshop:IPTCDigest": "abc"}
    assert iptc_digest_refresh(by_hand, by_line, _CURRENT_DIGEST) == {}


def test_escaped_for_arguments_keeps_the_options_already_there() -> None:
    """-overwrite_original must survive beside -E, or each save would leave a backup copy."""
    tags = {"XMP-dc:Title": "one\ntwo"}

    out = escaped_for_arguments({"tags": tags, "params": ["-overwrite_original"]})
    assert out["params"] == ["-overwrite_original", "-E"]
    assert escaped_for_arguments({"tags": tags})["params"] == ["-E"]


@pytest.mark.parametrize(
    "by_hand",
    ["Title", "XMP:Title", "xmp-dc:title", "XMP-dc:Title-x-default", "XMP:XMP-dc:Title"],
)
def test_a_title_set_by_hand_replaces_the_generated_one(by_hand: str) -> None:
    """With no group, or its family alone, the tag went beside the model's title and lost to it."""
    payload = build_write_payload(
        KeywordSet(),
        None,
        "The model's",
        use_sidecar=True,
        extra={by_hand: "Mine"},
    )
    assert payload == {by_hand: "Mine"}


def test_characters_that_xmp_cannot_hold_are_dropped() -> None:
    """They read back as dots, so each save rewrote the file; a NUL cut the EXIF caption off."""
    payload = build_write_payload(
        KeywordSet(subject=["Her\x01on", "\x02"]),
        "Line one\nline\ttwo\x00 and more",
        "\x07",
        use_sidecar=True,
        extra={"XMP-dc:Source": "a\x1fb", "XMP-dc:Rights": ""},
    )
    assert payload["XMP-dc:Subject"] == ["Heron"]
    assert payload["XMP-dc:Description-x-default"] == "Line one\nline\ttwo and more"
    assert "XMP-dc:Title-x-default" not in payload  # as "" it would delete the title
    assert payload["XMP-dc:Source"] == "ab"
    assert payload["XMP-dc:Rights"] == ""


def test_what_is_left_without_a_control_character_is_judged_again() -> None:
    """A blank rest wiped the title, and two keywords that became one were both written."""
    payload = build_write_payload(
        KeywordSet(subject=["Heron", "Her\x01on", " \x01"]),
        None,
        " \x07",
        use_sidecar=True,
        extra={"XMP-dc:Source": " \x07"},
    )
    assert payload == {"XMP-dc:Subject": ["Heron"]}


def test_a_replacing_set_with_nothing_left_clears_every_view() -> None:
    """The old flat keywords stayed while the other two views were cleared."""
    keywords = KeywordSet(subject=["\x01"], replace=True)
    payload = build_write_payload(keywords, None, None, use_sidecar=True)

    assert payload == build_write_payload(KeywordSet(replace=True), None, None, use_sidecar=True)
    assert payload["XMP-dc:Subject"] == ""


@pytest.mark.parametrize(
    ("by_hand", "generated"),
    [
        ("XMP-pdf:Title", "XMP-dc:Title-x-default"),
        ("IFD1:ImageDescription", "EXIF:ImageDescription"),
        ("EXIF:IFD1:ImageDescription", "EXIF:ImageDescription"),
    ],
)
def test_a_tag_of_the_same_name_elsewhere_keeps_the_generated_one(
    by_hand: str,
    generated: str,
) -> None:
    """A PDF title or a thumbnail's caption is another tag, and it dropped the photo's own."""
    payload = build_write_payload(
        KeywordSet(),
        "A heron",
        "Heron",
        use_sidecar=False,
        extra={by_hand: "Mine"},
    )
    assert payload[by_hand] == "Mine"
    assert generated in payload


@pytest.mark.parametrize(
    "by_hand",
    ["IFD0:ImageDescription", "EXIF:IFD0:ImageDescription", "ImageDescription"],
)
def test_the_main_image_by_its_own_group_replaces_the_generated_one(by_hand: str) -> None:
    """IFD0 is where ExifTool keeps EXIF:ImageDescription, so the two fought."""
    payload = build_write_payload(
        KeywordSet(),
        "A heron",
        None,
        use_sidecar=False,
        extra={by_hand: "Mine"},
    )
    assert "EXIF:ImageDescription" not in payload


def test_one_tag_with_and_without_its_family_is_one_tag() -> None:
    """XMP:XMP-dc:Rights is ExifTool's full name for XMP-dc:Rights."""
    from photo_tagger.metadata.codec import one_spelling_each  # noqa: PLC0415

    tags = {"XMP-dc:Rights-x-default": "(c) Bob", "XMP:XMP-dc:Rights": "Mine"}

    assert one_spelling_each(tags) == {"XMP:XMP-dc:Rights": "Mine"}
