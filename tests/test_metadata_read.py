"""Tests for the reads of a photo's metadata: context, captions, sources, and capture times."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from exiftool.exceptions import ExifToolExecuteError, ExifToolJSONInvalidError
from metadata_helpers import (
    _POSIX_NAMES_ONLY,
    _fake_helper,
    _jpeg_file,
    _raise_execute_error_with_payload,
)

from photo_tagger.errors import MetadataReadError
from photo_tagger.fields import SHOWN_FIELDS
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    CaptionValue,
    first_caption,
    metadata_targets,
    read_all_tags,
    read_caption_values,
    read_capture_times,
    read_content_hash,
    read_field_sources,
    read_fields,
    read_image_context,
    read_metadata_sources,
)
from photo_tagger.metadata.exiftool_io import READ_PARAMS
from photo_tagger.metadata.tags import DESCRIPTION_FIELD, KEYWORD_VIEWS, TITLE_FIELD
from photo_tagger.models import KeywordSet


def read_caption(path: Path) -> tuple[str | None, str | None]:
    """Return the title and description in use, as the detail pane's Existing column shows them."""
    found = read_caption_values(path)
    return (first_caption(found[FIELD_TITLE]), first_caption(found[FIELD_DESCRIPTION]))


def test_a_broken_sidecar_does_not_hide_what_the_photo_carries(tmp_path: Path) -> None:
    """
    The photo's own keywords and title survive a sidecar ExifTool cannot parse.

    Without them, the run would tag the photo as if it held nothing, and the write would replace the
    keywords it should have merged with.
    """
    photo = tmp_path / "a.cr3"
    photo.write_text("x")
    sidecar = tmp_path / "a.xmp"
    helper = _fake_helper()
    helper.get_tags.side_effect = _raise_execute_error_with_payload(
        [
            {"SourceFile": str(photo), "XMP:Subject": ["Beach"], "XMP:Title": "Shore"},
            {"SourceFile": str(sidecar)},
        ],
    )
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            side_effect=lambda p: [str(p), str(sidecar)],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        context = read_image_context(photo)

    assert context.existing_keywords.subject == ["Beach"]
    assert context.existing_title == "Shore"


def test_read_image_context_batches_keywords_location_camera_and_gps(tmp_path: Path) -> None:
    """A single exiftool call populates every section of the returned ImageContext."""
    img = tmp_path / "img.cr3"
    img.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    fake_helper.get_tags.return_value = [
        {
            "XMP:Subject": ["Beach", "Sunset"],
            "XMP:HierarchicalSubject": ["Animal|Bird"],
            "XMP:Country": "Portugal",
            "EXIF:Model": "Canon EOS R5",
            "EXIF:LensModel": "RF24-105mm F4 L IS USM",
            "EXIF:DateTimeOriginal": "2024:01:15 14:32:01",
            "Composite:GPSPosition": "38.7 N, 9.1 W",
        },
    ]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img)

    assert context.existing_keywords.subject == ["Beach", "Sunset"]
    assert context.existing_keywords.hierarchical == ["Animal|Bird"]
    assert context.location_tags == {"XMP:Country": "Portugal"}
    assert context.camera_info["EXIF:Model"] == "Canon EOS R5"
    assert context.gps_position == "38.7 N, 9.1 W"
    # The whole point of batching is one IPC call - assert exactly one.
    assert fake_helper.get_tags.call_count == 1


def test_read_image_context_skips_blank_camera_location_and_gps_tags(tmp_path: Path) -> None:
    """
    A tag that is present but blank is treated as absent, so a later block can still fill it in.

    Collecting the blank value instead put an empty string in camera_info, which the prompt then
    rendered as a dangling "- Camera:" line, and blocked the sidecar's real value behind it.
    """
    img = tmp_path / "img.cr3"
    img.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    fake_helper.get_tags.return_value = [
        {"EXIF:Model": "  ", "XMP:City": [], "Composite:GPSPosition": [" "]},
        {"EXIF:Model": "Canon EOS R5", "XMP:City": "Lisbon"},
        {"Composite:GPSPosition": "38.7 N, 9.1 W"},
    ]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img)

    assert context.camera_info == {"EXIF:Model": "Canon EOS R5"}
    assert context.location_tags == {"XMP:City": "Lisbon"}
    assert context.gps_position == "38.7 N, 9.1 W"


def test_read_image_context_includes_content_hash_when_requested(tmp_path: Path) -> None:
    """include_content_hash adds ImageDataHash to the one read and surfaces it on the context."""
    img = tmp_path / "img.cr3"
    img.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    fake_helper.get_tags.return_value = [
        {"SourceFile": str(img), "File:ImageDataHash": "deadbeef"},
    ]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img, include_content_hash=True)

    assert context.content_hash == "deadbeef"
    # The hash tag and api option ride along on the single batched call.
    kwargs = fake_helper.get_tags.call_args.kwargs
    assert "ImageDataHash" in kwargs["tags"]
    assert kwargs["params"] == [*READ_PARAMS, "-api", "ImageHashType=SHA256"]


def test_read_image_context_omits_content_hash_by_default(tmp_path: Path) -> None:
    """Without the flag, no ImageDataHash is requested and content_hash stays None."""
    img = tmp_path / "img.cr3"
    img.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    fake_helper.get_tags.return_value = [{"XMP:Subject": ["Beach"]}]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img)

    assert context.content_hash is None
    kwargs = fake_helper.get_tags.call_args.kwargs
    assert "ImageDataHash" not in kwargs["tags"]
    assert kwargs["params"] == list(READ_PARAMS)


def test_read_content_hash_reads_the_hash_of_one_file(tmp_path: Path) -> None:
    """A stand-in's hash comes from the file alone, with the API option its own read uses."""
    img = tmp_path / "img.jpg"
    img.write_text("x")
    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    fake_helper.get_tags.return_value = [{"SourceFile": str(img), "File:ImageDataHash": "cafe"}]

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper):
        assert read_content_hash(img) == "cafe"

    kwargs = fake_helper.get_tags.call_args.kwargs
    assert kwargs["files"] == [str(img)]
    assert kwargs["params"] == [*READ_PARAMS, "-api", "ImageHashType=SHA256"]


def test_read_content_hash_is_none_when_exiftool_fails(tmp_path: Path) -> None:
    """A failed read leaves the photo to the whole-file hash, not the run to an exception."""
    img = tmp_path / "img.jpg"
    img.write_text("x")
    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    fake_helper.get_tags.side_effect = OSError("exiftool is gone")

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper):
        assert read_content_hash(img) is None


def test_read_image_context_content_hash_none_when_unsupported(tmp_path: Path) -> None:
    """A format exiftool cannot hash returns no ImageDataHash, so content_hash stays None."""
    img = tmp_path / "img.cr3"
    img.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    # The hash was requested, but exiftool returned no ImageDataHash for this format.
    fake_helper.get_tags.return_value = [{"SourceFile": str(img), "XMP:Subject": ["Beach"]}]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img, include_content_hash=True)

    assert context.content_hash is None


def test_read_image_context_collapses_case_duplicates_across_blocks(tmp_path: Path) -> None:
    """A keyword present in both XMP and IPTC with different casing collapses to one."""
    img = tmp_path / "img.cr3"
    img.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    # First block stands in for the image, second for an XMP sidecar that
    # disagrees on case. Both should not survive the dedup at read time.
    fake_helper.get_tags.return_value = [
        {"XMP:Subject": ["Bird"], "IPTC:Keywords": ["bird"]},
        {"XMP:Subject": ["BIRD", "Beach"]},
    ]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img)

    # First-seen casing wins; "Beach" survives once.
    assert context.existing_keywords.subject == ["Bird", "Beach"]


def test_read_image_context_returns_empty_when_no_targets(tmp_path: Path) -> None:
    """A missing file returns an empty ImageContext without invoking exiftool."""
    ghost = tmp_path / "ghost.cr3"

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(ghost)

    assert context.existing_keywords == KeywordSet()
    assert context.gps_position is None
    assert context.camera_info == {}
    fake_helper.get_tags.assert_not_called()


@pytest.mark.parametrize("error", [BrokenPipeError("pipe"), ExifToolExecuteError(1, "", "", [])])
def test_read_image_context_strict_raises_when_the_read_fails(
    tmp_path: Path,
    error: Exception,
) -> None:
    """A writer must not mistake a failed read for a photo that carries nothing."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = error
    with (
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
        pytest.raises(MetadataReadError, match=r"img\.cr3"),
    ):
        read_image_context(img, strict=True)


def test_read_image_context_is_empty_when_a_tolerant_read_fails(tmp_path: Path) -> None:
    """Without strict, a failed read still degrades to an empty context for display."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = BrokenPipeError("pipe")
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        context = read_image_context(img)
    assert context.existing_keywords.is_empty()


def test_read_image_context_returns_empty_on_exiftool_error(tmp_path: Path) -> None:
    """A failure during the batched read yields a blank ImageContext."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ValueError("boom")

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        context = read_image_context(img)

    assert context.existing_keywords == KeywordSet()
    assert context.gps_position is None


def test_read_caption_prefers_xmp_over_the_fallback_tags(tmp_path: Path) -> None:
    """
    With both tag families present (even across blocks), the XMP value wins.

    Guards the read priority: swapping the loop nesting in first_tag_value would let a sidecar's
    IPTC/EXIF values shadow the preferred XMP-dc ones.
    """
    img = tmp_path / "a.cr3"
    img.write_text("x")
    helper = _fake_helper(
        [
            {"IPTC:ObjectName": "Fallback Title", "EXIF:ImageDescription": "Fallback caption."},
            {"XMP:Title": "Preferred Title", "XMP:Description": "Preferred caption."},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_caption(img) == ("Preferred Title", "Preferred caption.")


def test_read_caption_ignores_an_empty_preferred_tag(tmp_path: Path) -> None:
    """
    An empty or blank preferred tag falls through to the fall-back rather than shadowing it.

    exiftool renders an empty ``rdf:Bag`` as ``[]`` and a blank one as ``[" "]``. Comparing the
    value against ``""`` counts both as content, so the photo's real IPTC/EXIF title came back as an
    empty string.
    """
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper(
        [
            {
                "XMP:Title": [],
                "XMP:Description": [" "],
                "IPTC:ObjectName": "Fallback Title",
                "EXIF:ImageDescription": "Fallback caption.",
            },
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_caption(img) == ("Fallback Title", "Fallback caption.")


def test_an_answer_that_is_not_json_is_named_and_not_repeated(tmp_path: Path) -> None:
    """The reason for a failed read held the whole answer, which can be the tags of 200 photos."""
    helper = _fake_helper()
    helper.get_tags.side_effect = ExifToolJSONInvalidError(0, "[{ the tags", "", [])

    with pytest.raises(MetadataReadError, match="invalid JSON") as failed:
        read_image_context(_jpeg_file(tmp_path / "a.jpg"), et=helper, strict=True)

    assert "the tags" not in str(failed.value)


def test_read_caption_reads_title_and_description_with_fallbacks(tmp_path: Path) -> None:
    """The IPTC/EXIF fall-back tags are used when the preferred XMP tags are absent."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper(
        [{"IPTC:ObjectName": "Fallback Title", "EXIF:ImageDescription": "Fallback caption."}],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_caption(img) == ("Fallback Title", "Fallback caption.")


def test_read_caption_prefers_the_sidecar_over_the_image(tmp_path: Path) -> None:
    """
    The sidecar's caption wins, whatever order exiftool returns the blocks in.

    The image block comes first (metadata_targets lists the photo before its sidecar), so reading in
    block order left a camera's placeholder description shadowing the one photo-tagger had just
    written into the sidecar next to it.
    """
    img = tmp_path / "a.dng"
    img.write_text("x")
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("x")
    helper = _fake_helper(
        [
            {"SourceFile": str(img), "XMP:Description": "default", "XMP:Title": "Camera Title"},
            {"SourceFile": str(sidecar), "XMP:Description": "A real caption."},
        ],
    )
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            return_value=[str(img), str(sidecar)],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        title, description = read_caption(img)
    assert description == "A real caption."
    # The sidecar has no title, so the image's is still what the photo carries.
    assert title == "Camera Title"


def test_read_caption_values_reports_what_the_sidecar_shadows(tmp_path: Path) -> None:
    """Both files' captions come back, the one photo-tagger uses first."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("x")
    helper = _fake_helper(
        [
            {"SourceFile": str(img), "XMP:Description": "default"},
            {"SourceFile": str(sidecar), "XMP:Description": "A real caption."},
        ],
    )
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            return_value=[str(img), str(sidecar)],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        found = read_caption_values(img)

    assert [(v.value, v.source) for v in found[FIELD_DESCRIPTION]] == [
        ("A real caption.", SOURCE_SIDECAR),
        ("default", SOURCE_IMAGE),
    ]
    assert found[FIELD_TITLE] == []


def test_read_caption_values_heads_the_list_with_the_winning_tag(tmp_path: Path) -> None:
    """
    Which file answers is decided per tag, so the breakdown has to agree with read_caption.

    A photo's XMP-dc:Title outranks a sidecar carrying only IPTC:ObjectName, and listing the files
    sidecar-first without that rule would report the loser as the value in use.
    """
    img = tmp_path / "a.dng"
    img.write_text("x")
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("x")
    helper = _fake_helper(
        [
            {"SourceFile": str(img), "XMP:Title": "Preferred Title"},
            {"SourceFile": str(sidecar), "IPTC:ObjectName": "Fallback Title"},
        ],
    )
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            return_value=[str(img), str(sidecar)],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        found = read_caption_values(img)

    assert [v.value for v in found[FIELD_TITLE]] == ["Preferred Title", "Fallback Title"]
    assert found[FIELD_TITLE][0].source == SOURCE_IMAGE


def test_read_image_context_reads_the_existing_caption(tmp_path: Path) -> None:
    """The batched read also carries the title and description --preserve-* decides on."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    helper = _fake_helper(
        [{"SourceFile": str(img), "XMP:Title": "A title", "XMP:Description": "A caption."}],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        context = read_image_context(img)
    assert context.existing_title == "A title"
    assert context.existing_description == "A caption."
    assert context.existing_copyright is None


def test_read_image_context_prefers_the_xmp_notice(tmp_path: Path) -> None:
    """XMP carries the UTF-8 wording (a real ©), so it wins over the EXIF one when both exist."""
    img = tmp_path / "a.jpg"
    img.write_text("x")
    helper = _fake_helper(
        [{"SourceFile": str(img), "EXIF:Copyright": "(c) 2019 Ada", "XMP:Rights": "© 2019 Ada"}],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        context = read_image_context(img)
    assert context.existing_copyright == "© 2019 Ada"


def test_read_caption_returns_none_when_absent(tmp_path: Path) -> None:
    """A file with neither title nor description yields (None, None)."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper([{"SourceFile": str(img)}])
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_caption(img) == (None, None)


def test_read_caption_returns_none_when_no_targets(tmp_path: Path) -> None:
    """A missing file (no metadata targets) returns (None, None) without calling exiftool."""
    with patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[]):
        assert read_caption(tmp_path / "ghost.cr3") == (None, None)


def test_read_caption_returns_none_on_exiftool_error(tmp_path: Path) -> None:
    """A failure inside exiftool is logged and yields (None, None)."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ValueError("boom")
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_caption(img) == (None, None)


def test_read_metadata_sources_reports_image_and_sidecar(tmp_path: Path) -> None:
    """Targets carrying indicator tags are reported by source (image vs sidecar)."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    xmp = str(img.with_suffix(".xmp"))
    helper = _fake_helper(
        [
            {"SourceFile": str(img), "XMP:Subject": ["Bird"]},
            {"SourceFile": xmp, "XMP:Title": "A title"},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img), xmp]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_metadata_sources(img) == [SOURCE_IMAGE, SOURCE_SIDECAR]


def test_read_metadata_sources_deduplicates_same_source(tmp_path: Path) -> None:
    """Two blocks from the same source collapse to a single label."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper(
        [
            {"SourceFile": str(img), "XMP:Subject": ["Bird"]},
            {"SourceFile": str(img), "XMP:Title": "A title"},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_metadata_sources(img) == [SOURCE_IMAGE]


def test_read_metadata_sources_skips_targets_without_metadata(tmp_path: Path) -> None:
    """A target present but free of indicator tags is not reported as a source."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper([{"SourceFile": str(img), "EXIF:Make": "Canon"}])
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_metadata_sources(img) == []


def test_read_metadata_sources_empty_when_no_targets(tmp_path: Path) -> None:
    """A missing file yields no sources without calling exiftool."""
    with patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[]):
        assert read_metadata_sources(tmp_path / "ghost.cr3") == []


def test_read_metadata_sources_returns_empty_on_exiftool_error(tmp_path: Path) -> None:
    """An exiftool failure is logged and yields no sources."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ValueError("boom")
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(img)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert read_metadata_sources(img) == []


def test_read_capture_times_parses_exif_timestamps(tmp_path: Path) -> None:
    """DateTimeOriginal comes back as a naive datetime in the camera's own local time."""
    photo = tmp_path / "a.cr3"
    photo.write_text("x")
    helper = _fake_helper(
        [{"SourceFile": str(photo), "EXIF:DateTimeOriginal": "2026:05:01 09:15:30"}],
    )

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        times = read_capture_times([photo])

    # Naive by definition: EXIF records the camera's own clock, with no zone.
    assert times == {photo: datetime(2026, 5, 1, 9, 15, 30)}  # noqa: DTZ001


def test_read_capture_times_skips_missing_and_malformed_values(tmp_path: Path) -> None:
    """A blank or malformed tag leaves the path out, so the caller can fall back to mtime."""
    blank = tmp_path / "blank.cr3"
    broken = tmp_path / "broken.cr3"
    for path in (blank, broken):
        path.write_text("x")
    helper = _fake_helper(
        [
            {"SourceFile": str(blank)},
            {"SourceFile": str(broken), "EXIF:DateTimeOriginal": "0000:00:00 00:00:00"},
            {"EXIF:DateTimeOriginal": "2026:05:01 09:15:30"},
        ],
    )

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        assert read_capture_times([blank, broken]) == {}


@_POSIX_NAMES_ONLY
def test_read_capture_times_skips_an_unsafe_filename_alone(tmp_path: Path) -> None:
    """One filename with a newline must not cost every other photo its capture time."""
    good = tmp_path / "a.cr3"
    bad = tmp_path / "evil\n-if.cr3"
    for path in (good, bad):
        path.write_text("x")
    helper = _fake_helper(
        [{"SourceFile": str(good), "EXIF:DateTimeOriginal": "2026:05:01 09:15:30"}],
    )

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        times = read_capture_times([good, bad])

    assert times == {good: datetime(2026, 5, 1, 9, 15, 30)}  # noqa: DTZ001
    assert helper.get_tags.call_args.kwargs["files"] == [str(good)]


def test_read_capture_times_returns_empty_for_no_existing_files(tmp_path: Path) -> None:
    """Paths that are not files never reach exiftool."""
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper") as ctor:
        assert read_capture_times([tmp_path / "gone.cr3"]) == {}
    ctor.assert_not_called()


def test_read_capture_times_survives_an_exiftool_error(tmp_path: Path) -> None:
    """An exiftool failure degrades to "no timestamps", not an exception."""
    photo = tmp_path / "a.cr3"
    photo.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ValueError("boom")

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        assert read_capture_times([photo]) == {}


def test_read_capture_times_survives_a_missing_exiftool_binary(tmp_path: Path) -> None:
    """No exiftool on PATH degrades to "no timestamps", so --session-gap falls back to mtime."""
    photo = tmp_path / "a.cr3"
    photo.write_text("x")
    helper = _fake_helper()
    # What pyexiftool raises when it cannot find the binary at all.
    helper.get_tags.side_effect = FileNotFoundError('"exiftool" is not found, on path')

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        assert read_capture_times([photo]) == {}


def test_show_reads_the_same_tags_in_the_same_order_as_a_run() -> None:
    """Show answers which value a run keeps, so its first tag must be the run's first tag too."""
    shown = {spec.label: spec.tags for spec in SHOWN_FIELDS}
    fields = (TITLE_FIELD, DESCRIPTION_FIELD, *KEYWORD_VIEWS)
    read = {spec.name: spec.read_tags for spec in fields}

    assert shown["Title"] == read["title"]
    assert shown["Description"] == read["description"]
    assert shown["Keywords"] == read["subject"]
    assert shown["Hierarchy"] == read["hierarchical"]


def test_read_fields_says_why_when_exiftool_cannot_run(tmp_path: Path) -> None:
    """A broken ExifTool is a reason to print, rather than an error raised into the command."""
    image = tmp_path / "img.jpg"
    image.write_bytes(b"\xff\xd8stub")

    with patch(
        "photo_tagger.metadata.read.batched_get_tags",
        side_effect=FileNotFoundError("no exiftool"),
    ):
        assert read_fields(image, SHOWN_FIELDS) == ([], "img.jpg: no exiftool")


def test_read_all_tags_says_why_when_exiftool_cannot_run(tmp_path: Path) -> None:
    """Same for the --all dump: an empty answer, and the reason."""
    image = tmp_path / "img.jpg"
    image.write_bytes(b"\xff\xd8stub")

    with patch(
        "photo_tagger.metadata.read.managed_helper",
        side_effect=FileNotFoundError("no exiftool"),
    ):
        assert read_all_tags(image) == ({}, "img.jpg: no exiftool")


def test_read_field_sources_answers_every_photo_even_when_the_read_fails(tmp_path: Path) -> None:
    """A failed read leaves the photos undated rather than stopping the write."""
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    assert read_field_sources([image], ())[image].values == {}
    with patch(
        "photo_tagger.metadata.read.managed_helper",
        side_effect=FileNotFoundError("no exiftool"),
    ):
        assert read_field_sources([image], ("EXIF:Artist",))[image].values == {}


def test_read_all_tags_salvages_partial_exiftool_failure(tmp_path: Path) -> None:
    """A corrupt sidecar does not erase the healthy photo's tags in read_all_tags."""
    from exiftool.exceptions import ExifToolExecuteError  # noqa: PLC0415

    from photo_tagger.metadata import read_all_tags  # noqa: PLC0415

    img = tmp_path / "a.jpg"
    img.write_bytes(b"x")
    helper = _fake_helper()
    helper.get_metadata.side_effect = ExifToolExecuteError(
        1,
        json.dumps([{"SourceFile": str(img), "EXIF:Model": "R5"}]),
        "Error: Bad XMP",
        [],
    )
    (tmp_path / "a.xmp").write_bytes(b"x")
    tags, problem = read_all_tags(img, et=helper)
    assert tags[str(img)]["EXIF:Model"] == "R5"
    assert problem == "a.xmp: ExifTool returned nothing for it"


def test_read_image_context_prefers_sidecar_over_image(tmp_path: Path) -> None:
    """Sidecar location, GPS, camera, and keyword casing take precedence over embedded values."""
    img = tmp_path / "a.cr3"
    xmp = tmp_path / "a.xmp"
    img.write_bytes(b"x")
    xmp.write_bytes(b"x")
    helper = _fake_helper(
        [
            {
                "SourceFile": str(img),
                "XMP:City": "OldCity",
                "Composite:GPSPosition": "0, 0",
                "XMP:Subject": ["bird"],
            },
            {
                "SourceFile": str(xmp),
                "XMP:City": "NewCity",
                "Composite:GPSPosition": "1, 2",
                "XMP:Subject": ["Bird"],
            },
        ],
    )
    ctx = read_image_context(img, et=helper)
    assert ctx.location_tags["XMP:City"] == "NewCity"
    assert ctx.gps_position == "1, 2"
    assert ctx.existing_keywords.subject == ["Bird"]


@_POSIX_NAMES_ONLY
def test_a_strict_field_read_refuses_a_name_it_cannot_send(tmp_path: Path) -> None:
    """Skipped as unsafe, it read as holding no notice, and the write replaced the real one."""
    photo = tmp_path / "a\nb.jpg"
    photo.write_text("x")

    unreadable: dict[Path, str] = {}
    assert read_field_sources([photo], ["XMP:Rights"], unreadable=unreadable) == {}
    assert "newline" in unreadable[photo]


def test_a_read_that_fails_as_a_whole_asks_for_each_photo_alone(tmp_path: Path) -> None:
    """ExifTool names no photo when the whole call fails, and the good ones must still be read."""
    good, bad = tmp_path / "good.jpg", tmp_path / "bad.jpg"
    for photo in (good, bad):
        photo.write_text("x")

    def get_tags(files: list[str], **_kwargs: object) -> list[dict[str, str]]:
        if str(bad) in files:
            raise ExifToolExecuteError(1, "", "Error: bad name", [])
        return [{"SourceFile": name, "XMP:Rights": "(c) Ada"} for name in files]

    helper = _fake_helper()
    helper.get_tags.side_effect = get_tags
    unreadable: dict[Path, str] = {}

    # Named twice, the bad one must not come back as read and empty the second time.
    found = read_field_sources([bad, good, bad], ["XMP:Rights"], et=helper, unreadable=unreadable)

    assert {path: sources.values for path, sources in found.items()} == {
        good: {"XMP:Rights": "(c) Ada"},
    }
    assert unreadable == {bad: "Error: bad name"}


def test_the_sidecar_of_a_photo_that_is_gone_is_not_read(tmp_path: Path) -> None:
    """Asked for with the rest, a damaged one failed the healthy photo that was left alone."""
    gone, good = tmp_path / "gone.jpg", tmp_path / "good.jpg"
    good.write_text("x")
    (tmp_path / "gone.xmp").write_text("x")

    def get_tags(files: list[str], **_kwargs: object) -> list[dict[str, str]]:
        if files != [str(good)]:
            raise ExifToolExecuteError(1, "", "Error: bad sidecar", [])
        return [{"SourceFile": str(good), "XMP:Rights": "(c) Ada"}]

    helper = _fake_helper()
    helper.get_tags.side_effect = get_tags
    unreadable: dict[Path, str] = {}

    found = read_field_sources([gone, good], ["XMP:Rights"], et=helper, unreadable=unreadable)

    assert [sources.values for sources in found.values()] == [{"XMP:Rights": "(c) Ada"}]
    assert unreadable == {gone: "the file is gone"}


@pytest.mark.parametrize("sidecar", [False, True])
def test_a_photo_that_goes_while_its_files_are_listed_is_not_one_without_tags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sidecar: bool,
) -> None:
    """An empty answer, or the sidecar's alone, would let a save replace the photo's notice."""
    photo = tmp_path / "a.jpg"
    photo.write_text("x")
    if sidecar:
        (tmp_path / "a.xmp").write_text("x")

    def list_then_lose_it(path: Path) -> list[str]:
        targets = metadata_targets(path)
        path.unlink(missing_ok=True)
        return targets

    monkeypatch.setattr("photo_tagger.metadata.exiftool_io.metadata_targets", list_then_lose_it)
    helper = _fake_helper()
    helper.get_tags.side_effect = lambda files, **_kwargs: [
        {"SourceFile": name} for name in files if Path(name).exists()
    ]
    unreadable: dict[Path, str] = {}

    assert read_field_sources([photo], ["XMP:Rights"], et=helper, unreadable=unreadable) == {}
    assert list(unreadable) == [photo]


@pytest.mark.parametrize("sidecar", [False, True])
def test_a_photo_that_comes_back_after_its_files_are_listed_is_not_one_without_tags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sidecar: bool,
) -> None:
    """Another program can delete a photo and write it again: ExifTool was never asked for it."""
    photo = tmp_path / "a.jpg"
    if sidecar:
        (tmp_path / "a.xmp").write_text("x")

    def list_then_bring_it_back(path: Path) -> list[str]:
        targets = metadata_targets(path)
        path.write_text("x")
        return targets

    monkeypatch.setattr(
        "photo_tagger.metadata.exiftool_io.metadata_targets",
        list_then_bring_it_back,
    )
    helper = _fake_helper()
    helper.get_tags.side_effect = lambda files, **_kwargs: [{"SourceFile": name} for name in files]
    unreadable: dict[Path, str] = {}

    assert read_field_sources([photo], ["XMP:Rights"], et=helper, unreadable=unreadable) == {}
    assert unreadable == {photo: "the file is gone"}


def test_read_image_context_keeps_each_files_caption(tmp_path: Path) -> None:
    """The context names the file each caption is in, so a save can tell its own from a RAW's."""
    img = tmp_path / "IMG.jpg"
    img.write_text("x")
    sidecar = tmp_path / "IMG.xmp"
    sidecar.write_text("x")
    fake_helper = _fake_helper(
        [
            {"SourceFile": str(img), "XMP:Title": "Own Title"},
            {"SourceFile": str(sidecar), "XMP:Title": "RAW Title"},
        ],
    )

    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            return_value=[str(img), str(sidecar)],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        context = read_image_context(img)

    assert context.captions[FIELD_TITLE] == [
        CaptionValue(value="RAW Title", source=SOURCE_SIDECAR),
        CaptionValue(value="Own Title", source=SOURCE_IMAGE),
    ]
