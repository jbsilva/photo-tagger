"""
The metadata readers, fed what the real ExifTool answered for a few fixture photos.

A fake written by hand is shaped like its author expected: lists for every multi-value tag, where
ExifTool gives one value as a plain string. ``scripts/record_exiftool_fixtures.py`` recorded every
read the readers make against real files, with the JSON ExifTool returned; this replays it. A reader
that asks for something new fails here with "no recorded call": record again with ``uv run poe
record-exiftool-fixtures``.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from photo_tagger.metadata import (
    read_caption_values,
    read_capture_times,
    read_field_sources,
    read_image_context,
    read_keyword_sets,
)


_RECORDED = json.loads(
    (Path(__file__).parent / "data" / "exiftool" / "recorded.json").read_text(encoding="utf-8"),
)
# The template tags the recording asked the readers for (FIELD_TAGS in the recording script).
_FIELD_TAGS = ("EXIF:DateTimeOriginal", "XMP-dc:Creator")


class _ReplayHelper:
    """Answer each get_tags call with what the real ExifTool answered to the same call."""

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self._calls = calls

    def get_tags(
        self,
        files: list[str],
        tags: list[str] | None,
        params: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        names = [Path(name).name for name in files]
        asked = (names, list(tags or []), list(params or []))
        for call in self._calls:
            if (call["files"], call["tags"], call["params"]) == asked:
                by_name = dict(zip(names, files, strict=True))
                return [
                    {**block, "SourceFile": by_name[block["SourceFile"]]}
                    for block in call["result"]
                ]
        msg = f"no recorded call for {asked}: run `uv run poe record-exiftool-fixtures`"
        raise AssertionError(msg)


def _scenario(name: str, tmp_path: Path) -> tuple[Path, _ReplayHelper]:
    """Lay out the scenario's files (the readers look for a sidecar on disk) and its replay."""
    scenario = _RECORDED["scenarios"][name]
    for file_name in scenario["files"]:
        (tmp_path / file_name).write_bytes(b"")
    return tmp_path / scenario["photo"], _ReplayHelper(scenario["calls"])


def test_the_recording_comes_from_a_supported_exiftool() -> None:
    """Photo-tagger needs ExifTool 13.00 or later; an older recording would test the wrong tool."""
    assert float(_RECORDED["exiftool_version"]) >= 13.0  # noqa: PLR2004 - the minimum version


def test_a_single_keyword_is_one_keyword_not_a_list_of_letters(tmp_path: Path) -> None:
    """ExifTool gives one value as a plain string; the fakes almost always used a list."""
    photo, et = _scenario("jpeg_single_values", tmp_path)

    keywords = read_image_context(
        photo,
        et=et,  # type: ignore[arg-type]
        include_content_hash=True,
        field_tags=_FIELD_TAGS,
    ).existing_keywords

    assert sorted(keywords.subject) == ["one", "solo"]
    assert keywords.hierarchical == ["Place|City"]
    assert read_keyword_sets([photo], et=et)[photo] == keywords  # type: ignore[arg-type]


def test_a_full_photo_reads_back_as_written(tmp_path: Path) -> None:
    """Lists, a number-like keyword, captions, GPS, the capture time, and template tags."""
    photo, et = _scenario("jpeg_full", tmp_path)

    context = read_image_context(
        photo,
        et=et,  # type: ignore[arg-type]
        include_content_hash=True,
        field_tags=_FIELD_TAGS,
    )

    assert sorted(context.existing_keywords.subject) == ["2024", "Beach", "Sunset"]
    assert context.existing_keywords.hierarchical == ["Animal|Bird|Osprey"]
    assert context.existing_title == "Osprey at sunset"
    assert context.existing_description == "An osprey over the beach."
    # Two bare numbers: the prompt labels them (see prompt_context._labeled_position).
    assert context.gps_position == "38.7 -9.1"
    assert read_capture_times([photo], et=et)[photo].year == 2024  # type: ignore[arg-type]  # noqa: PLR2004
    sources = read_field_sources([photo], _FIELD_TAGS, et=et)[photo]  # type: ignore[arg-type]
    assert sources.image["XMP-dc:Creator"] == "Ada Lovelace"


def test_a_raw_reads_its_sidecar_first(tmp_path: Path) -> None:
    """The sidecar is what Lightroom shows for a RAW, so its keywords and title win."""
    photo, et = _scenario("raw_with_sidecar", tmp_path)

    context = read_image_context(
        photo,
        et=et,  # type: ignore[arg-type]
        include_content_hash=True,
        field_tags=_FIELD_TAGS,
    )
    captions = read_caption_values(photo, et=et)  # type: ignore[arg-type]

    assert sorted(context.existing_keywords.subject) == ["Side1", "Side2"]
    assert context.existing_title == "Sidecar title"
    # Both titles are listed, the one in use first, so the pane can name the shadowed one.
    assert [value.value for value in captions["title"]] == ["Sidecar title", "Raw title"]


@pytest.mark.parametrize("scenario", sorted(_RECORDED["scenarios"]))
def test_every_recorded_scenario_replays_without_a_missing_call(
    scenario: str,
    tmp_path: Path,
) -> None:
    """A reader that changed what it asks for fails here until the recording is made again."""
    photo, et = _scenario(scenario, tmp_path)

    read_image_context(photo, et=et, include_content_hash=True, field_tags=_FIELD_TAGS)  # type: ignore[arg-type]
    read_keyword_sets([photo], et=et)  # type: ignore[arg-type]
    read_caption_values(photo, et=et)  # type: ignore[arg-type]
