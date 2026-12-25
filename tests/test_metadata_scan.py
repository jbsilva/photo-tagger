"""Tests for the scans of many photos: which are tagged, and which fields each one has."""

from pathlib import Path
from unittest.mock import MagicMock, patch
lazy from collections.abc import Iterator

import pytest
from exiftool.exceptions import ExifToolExecuteError
from metadata_helpers import _POSIX_NAMES_ONLY, _fake_helper, _raise_execute_error_with_payload

from photo_tagger.errors import MetadataReadError
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    PresenceBatch,
    find_tagged_images,
    iter_field_presence,
    read_keyword_sets,
)
from photo_tagger.metadata.exiftool_io import ExifToolTooOldError
from photo_tagger.models import KeywordSet


def test_find_tagged_images_returns_paths_with_indicator(tmp_path: Path) -> None:
    """Images whose exiftool block carries an indicator tag are returned."""
    a = tmp_path / "a.cr3"
    b = tmp_path / "b.cr3"
    a.write_text("x")
    b.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    # Batched call returns one block per target file. First image has keywords;
    # second has nothing. SourceFile lets the mapper find the owner.
    fake_helper.get_tags.return_value = [
        {"SourceFile": str(a), "XMP:Subject": ["Beach"]},
        {"SourceFile": str(b), "File:FileSize": 100},
    ]

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        tagged = find_tagged_images([a, b])

    assert tagged == {a}


def test_find_tagged_images_credits_every_image_sharing_a_sidecar(tmp_path: Path) -> None:
    """
    A RAW+JPEG pair with the same stem shares one sidecar; both must be reported as tagged.

    IMG_0001.cr3 and IMG_0001.jpg both resolve to IMG_0001.xmp. When that shared sidecar carries an
    indicator tag, both images count as tagged, not just whichever the target index happened to keep
    last.
    """
    raw = tmp_path / "IMG_0001.cr3"
    jpg = tmp_path / "IMG_0001.jpg"
    sidecar = tmp_path / "IMG_0001.xmp"
    raw.write_text("x")
    jpg.write_text("x")
    sidecar.write_text("x")

    fake_helper = _fake_helper([{"SourceFile": str(sidecar), "XMP:Subject": ["Beach"]}])
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper):
        tagged = find_tagged_images([raw, jpg])

    assert tagged == {raw, jpg}


def test_find_tagged_images_returns_empty_for_empty_input() -> None:
    """An empty input list short-circuits without invoking exiftool."""
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper") as helper:
        assert find_tagged_images([]) == set()
    helper.assert_not_called()


def test_find_tagged_images_raises_when_the_read_fails(tmp_path: Path) -> None:
    """An empty answer read as "nothing is tagged", and the run captioned every photo again."""
    a = tmp_path / "a.cr3"
    a.write_text("x")

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False
    # ValueError is one of the exiftool error types find_tagged_images guards against.
    fake_helper.get_tags.side_effect = ValueError("exiftool unavailable")

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
        pytest.raises(MetadataReadError, match="exiftool unavailable"),
    ):
        find_tagged_images([a])


def test_find_tagged_images_names_an_exiftool_that_is_too_old(tmp_path: Path) -> None:
    """The watch stops on this error by its type: no later batch can do better."""
    photo = tmp_path / "a.cr3"
    photo.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ExifToolTooOldError("ExifTool 12.76 is too old")

    with pytest.raises(ExifToolTooOldError):
        find_tagged_images([photo], et=helper)


def _field_presence(paths: list[Path]) -> dict[Path, set[str]]:
    """Merge the batches of one presence scan."""
    presence: dict[Path, set[str]] = {}
    for batch in iter_field_presence(paths):
        presence |= batch.presence
    return presence


def test_field_presence_classifies_each_field(tmp_path: Path) -> None:
    """Each image reports exactly the fields whose tags are populated, across its targets."""
    a = tmp_path / "a.cr3"  # title + description, no keywords
    b = tmp_path / "b.cr3"  # keywords only
    c = tmp_path / "c.cr3"  # nothing
    for path in (a, b, c):
        path.write_text("x")

    fake_helper = _fake_helper(
        [
            {"SourceFile": str(a), "XMP:Title": "T", "XMP:Description": "D"},
            {"SourceFile": str(b), "IPTC:Keywords": ["Beach"]},
            {"SourceFile": str(c), "File:FileSize": 100},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        presence = _field_presence([a, b, c])

    assert presence[a] == {FIELD_TITLE, FIELD_DESCRIPTION}
    assert presence[b] == {FIELD_KEYWORDS}
    assert presence[c] == set()


def test_field_presence_reads_the_copyright_notice(tmp_path: Path) -> None:
    """A notice in any one of its three tags counts, so one a camera stamped is found too."""
    exif, iptc, xmp, blank = (tmp_path / f"{name}.jpg" for name in ("exif", "iptc", "xmp", "no"))
    for path in (exif, iptc, xmp, blank):
        path.write_text("x")

    fake_helper = _fake_helper(
        [
            {"SourceFile": str(exif), "EXIF:Copyright": "(c) 2019 Ada"},
            {"SourceFile": str(iptc), "IPTC:CopyrightNotice": "(c) 2019 Ada"},
            {"SourceFile": str(xmp), "XMP:Rights": "© 2019 Ada"},
            {"SourceFile": str(blank), "EXIF:Copyright": "  "},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        presence = _field_presence([exif, iptc, xmp, blank])

    assert presence == {
        exif: {FIELD_COPYRIGHT},
        iptc: {FIELD_COPYRIGHT},
        xmp: {FIELD_COPYRIGHT},
        blank: set(),
    }


def test_field_presence_unions_image_and_sidecar(tmp_path: Path) -> None:
    """A field on the image and another on the sidecar both count for the same photo."""
    image = tmp_path / "a.cr3"
    sidecar = tmp_path / "a.xmp"
    image.write_text("x")
    sidecar.write_text("x")

    fake_helper = _fake_helper(
        [
            {"SourceFile": str(image), "XMP:Title": "T"},
            {"SourceFile": str(sidecar), "XMP:Subject": ["Beach"]},
        ],
    )
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            side_effect=lambda _p: [str(image), str(sidecar)],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        presence = _field_presence([image])

    assert presence[image] == {FIELD_TITLE, FIELD_KEYWORDS}


def test_field_presence_credits_every_image_sharing_a_sidecar(tmp_path: Path) -> None:
    """The shared-sidecar fix applies to field presence too, not just the tagged/untagged check."""
    raw = tmp_path / "IMG_0001.cr3"
    jpg = tmp_path / "IMG_0001.jpg"
    sidecar = tmp_path / "IMG_0001.xmp"
    raw.write_text("x")
    jpg.write_text("x")
    sidecar.write_text("x")

    fake_helper = _fake_helper(
        [
            {"SourceFile": str(raw)},
            {"SourceFile": str(jpg)},
            {"SourceFile": str(sidecar), "XMP:Title": "T"},
        ],
    )
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper):
        presence = _field_presence([raw, jpg])

    assert presence[raw] == {FIELD_TITLE}
    assert presence[jpg] == {FIELD_TITLE}


def test_a_photo_with_a_damaged_or_missing_sidecar_block_is_unknown(tmp_path: Path) -> None:
    """A healthy RAW block made the photo untagged though its sidecar could not be read."""
    damaged, missing = tmp_path / "A.cr3", tmp_path / "B.cr3"
    for path in (damaged, missing, tmp_path / "A.xmp", tmp_path / "B.xmp"):
        path.write_text("x")
    fake_helper = _fake_helper(
        [
            {"SourceFile": str(damaged)},
            {"SourceFile": str(tmp_path / "A.xmp"), "ExifTool:Warning": "Invalid XMP"},
            {"SourceFile": str(missing)},  # B.xmp left out, as for a file with no permission
        ],
    )
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper):
        assert _field_presence([damaged, missing]) == {}


def test_field_presence_empty_input_skips_exiftool() -> None:
    """An empty input list returns an empty map without invoking exiftool."""
    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper") as helper:
        assert _field_presence([]) == {}
    helper.assert_not_called()


def test_field_presence_degrades_on_exiftool_error(tmp_path: Path) -> None:
    """
    An exiftool failure yields an empty dict rather than raising.

    Regression test: the failure path used to return empty sets for every path, which callers read
    as "scanned, nothing found" and the GUI then wrongly showed every photo as untagged. An empty
    dict means "could not read", leaving the per-photo state unknown.
    """
    img = tmp_path / "a.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ValueError("boom")
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert _field_presence([img]) == {}


def test_find_tagged_images_salvages_batch_with_one_bad_file(tmp_path: Path) -> None:
    """
    One corrupt file in the batch must not wipe out the whole folder's tagged check.

    Regression test: exiftool exits 1 when any file has a format error, pyexiftool raises, and the
    old code returned set() so every already-tagged photo was reported untagged (and re-run). The
    JSON for the healthy files is still on the error's stdout; use it.
    """
    good = tmp_path / "good.cr3"
    bad = tmp_path / "bad.cr3"
    for path in (good, bad):
        path.write_text("x")

    helper = _fake_helper()
    helper.get_tags.side_effect = _raise_execute_error_with_payload(
        [
            {"SourceFile": str(good), "XMP:Subject": ["Beach"]},
            {"SourceFile": str(bad)},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert find_tagged_images([good, bad]) == {good}


def test_field_presence_salvages_batch_with_one_bad_file(tmp_path: Path) -> None:
    """The field-presence scan also survives a single corrupt file in the batch."""
    good = tmp_path / "good.cr3"
    bad = tmp_path / "bad.cr3"
    for path in (good, bad):
        path.write_text("x")

    helper = _fake_helper()
    helper.get_tags.side_effect = _raise_execute_error_with_payload(
        [
            {"SourceFile": str(good), "XMP:Title": "T"},
            {"SourceFile": str(bad)},
        ],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        presence = _field_presence([good, bad])

    assert presence[good] == {FIELD_TITLE}
    assert presence[bad] == set()


def test_batched_get_tags_falls_back_when_nothing_to_salvage(tmp_path: Path) -> None:
    """An execute error with no JSON payload still degrades via the callers' guard."""
    img = tmp_path / "a.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.get_tags.side_effect = ExifToolExecuteError(1, "", "exiftool blew up", [])
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        with pytest.raises(MetadataReadError, match="exiftool blew up"):
            find_tagged_images([img])
        assert _field_presence([img]) == {}


def test_field_presence_skips_paths_with_no_targets(tmp_path: Path) -> None:
    """A path with no readable file or sidecar is left out (unknown), and exiftool is not called."""
    ghost = tmp_path / "missing.cr3"  # never created
    helper = _fake_helper()
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert _field_presence([ghost]) == {}
    helper.get_tags.assert_not_called()


def test_field_presence_ignores_unrecognized_source_file(tmp_path: Path) -> None:
    """
    A result block whose SourceFile maps to no input path is ignored, not crashed on.

    The input path got no answer of its own, so it is unknown: called untagged, a later save could
    overwrite what it holds.
    """
    img = tmp_path / "a.cr3"
    img.write_text("x")
    helper = _fake_helper([{"SourceFile": "/elsewhere/other.cr3", "XMP:Title": "T"}])
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert _field_presence([img]) == {}


def test_field_presence_counts_a_clean_file_with_no_tags_as_untagged(tmp_path: Path) -> None:
    """A block with only SourceFile is a healthy photo with nothing on it; an Error block is not."""
    clean, broken = tmp_path / "a.cr3", tmp_path / "b.cr3"
    for path in (clean, broken):
        path.write_text("x")
    helper = _fake_helper(
        [{"SourceFile": str(clean)}, {"SourceFile": str(broken), "ExifTool:Error": "bad"}],
    )
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert _field_presence([clean, broken]) == {clean: set()}


def _presence_images(tmp_path: Path, count: int) -> list[Path]:
    """Create *count* stand-in image files for the chunked presence reads."""
    paths = [tmp_path / f"{index:03d}.cr3" for index in range(count)]
    for path in paths:
        path.write_text("x")
    return paths


def test_iter_field_presence_splits_the_read_into_batches(tmp_path: Path) -> None:
    """The chunked read reports a batch at a time, each one counting the images it covered."""
    paths = _presence_images(tmp_path, 5)
    helper = _fake_helper()
    helper.get_tags.side_effect = lambda files, tags: [  # noqa: ARG005 - tags are fixed here
        {"SourceFile": name, "XMP:Title": "T"} for name in files
    ]
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper) as ctor,
    ):
        batches = list(iter_field_presence(paths, batch_size=2))

    assert [batch.scanned for batch in batches] == [2, 2, 1]
    assert all(fields == {FIELD_TITLE} for batch in batches for fields in batch.presence.values())
    # One exiftool process for the whole run, not one per batch: the split must stay cheap.
    ctor.assert_called_once()


def test_iter_field_presence_counts_a_failed_batch_and_keeps_going(tmp_path: Path) -> None:
    """A batch exiftool cannot read reports no photos but still advances the caller's progress."""
    paths = _presence_images(tmp_path, 4)
    helper = _fake_helper()
    # The first batch blows up, the second reads fine: one call per batch, in order.
    helper.get_tags.side_effect = [
        ValueError("boom"),
        [{"SourceFile": str(path), "XMP:Title": "T"} for path in paths[2:]],
    ]
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        batches = list(iter_field_presence(paths, batch_size=2))

    assert [batch.scanned for batch in batches] == [2, 2]
    assert batches[0].presence == {}  # unreadable: unknown, not "carries nothing"
    assert set(batches[1].presence) == set(paths[2:])


def test_iter_field_presence_stops_reading_when_abandoned(tmp_path: Path) -> None:
    """Dropping the iterator early leaves the rest of the library unread; that is the cancel."""
    paths = _presence_images(tmp_path, 6)
    helper = _fake_helper([])
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        batches = iter_field_presence(paths, batch_size=2)
        next(batches)
        batches.close()

    assert helper.get_tags.call_count == 1
    helper.__exit__.assert_called_once()  # the shared process is torn down on the way out


def test_iter_field_presence_ends_when_exiftool_fails_to_close(tmp_path: Path) -> None:
    """The scan that was abandoned reported its last batch again."""
    helper = _fake_helper([])
    helper.__exit__.side_effect = OSError("broken pipe")
    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        batches = iter_field_presence(_presence_images(tmp_path, 4), batch_size=2)
        next(batches)
        batches.close()

    assert list(batches) == []


def test_iter_field_presence_reports_no_batch_twice(tmp_path: Path) -> None:
    """A share that goes away while the photos are listed ends the scan after what was read."""
    paths = _presence_images(tmp_path, 2)

    def feed() -> Iterator[Path]:
        yield from paths
        msg = "share gone"
        raise OSError(msg)

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=_fake_helper([])),
    ):
        batches = list(iter_field_presence(feed(), batch_size=2))

    assert [batch.scanned for batch in batches] == [2]


def test_iter_field_presence_pulls_its_input_one_batch_at_a_time(tmp_path: Path) -> None:
    """
    The generator it is fed is consumed batch by batch, not drained up front.

    That is what lets the GUI's scan skip a folder the user removed while the read was running.
    """
    paths = _presence_images(tmp_path, 6)
    pulled: list[Path] = []
    helper = _fake_helper([])

    def feed() -> Iterator[Path]:
        for path in paths:
            pulled.append(path)
            yield path

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        batches = iter_field_presence(feed(), batch_size=2)
        next(batches)
        assert pulled == paths[:2]  # only the batch that was read, not the whole list
        next(batches)
        assert pulled == paths[:4]
        batches.close()


def test_iter_field_presence_degrades_when_exiftool_cannot_start(tmp_path: Path) -> None:
    """With no exiftool binary every photo stays unknown, and each batch still counts."""
    paths = _presence_images(tmp_path, 3)
    with patch(
        "photo_tagger.metadata.exiftool_io.ExifToolHelper",
        side_effect=FileNotFoundError("exiftool"),
    ):
        batches = list(iter_field_presence(paths, batch_size=2))
        assert batches == [PresenceBatch(2, {}), PresenceBatch(1, {})]
        assert _field_presence(paths) == {}


def test_find_tagged_images_skips_paths_with_no_targets(tmp_path: Path) -> None:
    """Paths that have no readable file or sidecar are silently skipped."""
    ghost = tmp_path / "missing.cr3"  # never created

    fake_helper = MagicMock()
    fake_helper.__enter__.return_value = fake_helper
    fake_helper.__exit__.return_value = False

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        assert find_tagged_images([ghost]) == set()
    fake_helper.get_tags.assert_not_called()


def test_find_tagged_images_returns_empty_when_no_block_is_tagged(tmp_path: Path) -> None:
    """Blocks without any indicator tag leave the tagged set empty."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper([{"SourceFile": str(img), "File:FileSize": 100}])

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
    ):
        assert find_tagged_images([img]) == set()


def test_read_keyword_sets_takes_a_sidecar_s_keywords_over_the_photo_s(tmp_path: Path) -> None:
    """
    Every keyword view of a photo comes back in one batched read, from its sidecar when it has one.

    Merged with the photo's, a set saved to the sidecar to replace them came back with them.
    """
    image = tmp_path / "a.cr3"
    sidecar = tmp_path / "a.xmp"
    bare = tmp_path / "b.cr3"
    for path in (image, sidecar, bare):
        path.write_text("x")

    fake_helper = _fake_helper(
        [
            {"SourceFile": str(image), "IPTC:Keywords": ["Beach"]},
            {
                "SourceFile": str(sidecar),
                "XMP:Subject": ["beach", "Sunset"],
                "XMP:HierarchicalSubject": ["Nature|Sunset"],
            },
            {"SourceFile": str(bare), "File:FileSize": 100},
        ],
    )
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.metadata_targets",
            side_effect=lambda p: [str(p), str(p.with_suffix(".xmp"))],
        ),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=fake_helper),
    ):
        keywords = read_keyword_sets([image, bare])

    assert keywords[image].subject == ["beach", "Sunset"]
    assert keywords[image].hierarchical == ["Nature|Sunset"]
    assert keywords[bare].is_empty()


def test_read_keyword_sets_reports_an_exiftool_failure_as_an_empty_dict(tmp_path: Path) -> None:
    """A read failure must not look like "read and found nothing", or a census would be wrong."""
    image = tmp_path / "a.cr3"
    image.write_text("x")

    with (
        patch("photo_tagger.metadata.exiftool_io.metadata_targets", side_effect=lambda p: [str(p)]),
        patch(
            "photo_tagger.metadata.exiftool_io.ExifToolHelper",
            side_effect=ValueError("no exiftool"),
        ),
    ):
        assert read_keyword_sets([image]) == {}


def test_read_keyword_sets_with_no_paths_reads_nothing(tmp_path: Path) -> None:
    """An empty batch short-circuits before exiftool is opened."""
    assert read_keyword_sets([]) == {}
    with patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[]):
        assert read_keyword_sets([tmp_path / "gone.cr3"]) == {tmp_path / "gone.cr3": KeywordSet()}


@_POSIX_NAMES_ONLY
def test_find_tagged_images_skips_one_unsafe_filename_without_hiding_folder(
    tmp_path: Path,
) -> None:
    """One filename containing a newline is skipped without blinding the scan for sibling photos."""
    good = tmp_path / "good.jpg"
    bad = tmp_path / "bad\nname.jpg"
    good.write_bytes(b"x")
    bad.write_bytes(b"x")
    helper = _fake_helper([{"SourceFile": str(good), "XMP:Subject": ["Sunset"]}])

    tagged = find_tagged_images([bad, good], et=helper)

    assert tagged == {good}
    helper.get_tags.assert_called_once()
    assert helper.get_tags.call_args.kwargs["files"] == [str(good)]


def test_find_tagged_images_skips_a_name_that_is_not_utf8_without_hiding_folder(
    tmp_path: Path,
) -> None:
    """A Latin-1 name on Linux made ExifTool's whole read fail, so no photo counted as tagged."""
    good = tmp_path / "good.jpg"
    good.write_bytes(b"x")
    bad = tmp_path / "IMG_\udce9.jpg"
    helper = _fake_helper([{"SourceFile": str(good), "XMP:Subject": ["Sunset"]}])

    # macOS cannot store such a name, so its existence is faked.
    with patch(
        "photo_tagger.metadata.exiftool_io.metadata_targets",
        side_effect=lambda path: [str(path)],
    ):
        tagged = find_tagged_images([bad, good], et=helper)

    assert tagged == {good}
    assert helper.get_tags.call_args.kwargs["files"] == [str(good)]
