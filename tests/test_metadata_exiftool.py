"""
Integration-ish tests for metadata reads and writes via a real exiftool binary.

The functions here invoke exiftool through pyexiftool, so they need the binary on PATH. They write
to real (small) JPEG files in a tmp directory.
"""

import contextlib
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pillow_heif
import pytest
from exiftool import ExifToolHelper  # type: ignore[attr-defined]
from fakes import fake_agent_factory
from loguru import logger
from PIL import Image

from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
)
from photo_tagger.config import NON_RAW_EXTENSIONS, TAG_EXIF_DATE_TIME_ORIGINAL, SidecarMode
from photo_tagger.errors import MetadataReadError
from photo_tagger.fields import SHOWN_FIELDS, TAG_XMP_RIGHTS, ExtraFields
from photo_tagger.gui_state.items import PhotoItem
from photo_tagger.gui_state.saving import (
    SaveOptions,
    build_save_job,
    save_changes,
    write_save_job,
)
from photo_tagger.keywords import merge_keywords
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOFTWARE_AGENT,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    PhotoChanges,
    WritePolicy,
    WriteResult,
    changes_per_file,
    find_tagged_images,
    first_caption,
    iter_field_presence,
    managed_helper,
    metadata_targets,
    read_all_tags,
    read_caption_values,
    read_capture_times,
    read_field_sources,
    read_fields,
    read_image_context,
    write_photo,
)
from photo_tagger.metadata.exiftool_io import (
    EXIFTOOL_ERRORS,
    ExifToolStoppedError,
    check_exiftool_version,
)
from photo_tagger.metadata.undo import (
    BACKUP_SUFFIX,
    DELETED,
    RESTORED,
    UndoJournal,
    backups_dir_for,
    read_journal,
    settle_journal,
    undo_run,
)
from photo_tagger.metadata.write import write_metadata
from photo_tagger.metadata.write_plan import plan_writes, raws_by_photo
from photo_tagger.models import KeywordSet


_EXIFTOOL_MISSING = shutil.which("exiftool") is None
# CI sets this, so a runner without ExifTool fails instead of skipping every test below: a silent
# skip is how a key-shape bug once passed on all three systems.
if _EXIFTOOL_MISSING and os.environ.get("PHOTO_TAGGER_REQUIRE_EXIFTOOL") == "1":
    msg = "PHOTO_TAGGER_REQUIRE_EXIFTOOL=1 but no exiftool binary is on PATH"
    raise RuntimeError(msg)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(_EXIFTOOL_MISSING, reason="exiftool binary not available on PATH"),
]


def read_caption(path: Path) -> tuple[str | None, str | None]:
    """Return the title and description in use, as the detail pane's Existing column shows them."""
    found = read_caption_values(path)
    return (first_caption(found[FIELD_TITLE]), first_caption(found[FIELD_DESCRIPTION]))


def _write_jpeg(path: Path) -> Path:
    """Save a 4x4 red JPEG so exiftool has a real file to act on."""
    buf = BytesIO()
    Image.new("RGB", (4, 4), color="red").save(buf, format="JPEG")
    path.write_bytes(buf.getvalue())
    return path


def _write_photo_file(path: Path) -> Path:
    """Save a small red photo in the format that the suffix of *path* names."""
    match path.suffix:
        case ".jxl":  # Pillow writes no JPEG XL: the signature and size of a bare 64x64 stream.
            path.write_bytes(b"\xff\x0a\x0f" + bytes(16))
            return path
        case ".psd":  # Nor a PSD: a 1x1 RGB header, three empty sections, and three raw bytes.
            header = b"8BPS" + bytes.fromhex("0001 000000000000 0003 00000001 00000001 0008 0003")
            path.write_bytes(header + bytes(12) + bytes(2) + b"\xff\x00\x00")
            return path
        case ".hifs":  # The one HEIF name that pillow-heif does not register.
            image_format = "HEIF"
        case suffix:
            image_format = Image.registered_extensions()[suffix]
    Image.new("RGB", (64, 64), color="red").save(path, format=image_format)
    return path


@pytest.mark.parametrize("suffix", sorted(NON_RAW_EXTENSIONS))
def test_raw_mode_embeds_in_every_photo_format_on_the_list(tmp_path: Path, suffix: str) -> None:
    """Each listed format must take the write: a BMP failed on every run, after its model call."""
    pillow_heif.register_heif_opener()
    photo = _write_photo_file(tmp_path / f"IMG_0001{suffix}")

    saved, targets, _ = write_photo(
        photo,
        PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
        WritePolicy(backup=False, sidecar_mode="raw"),
    )

    assert saved
    assert [target.path for target in targets] == [photo]
    assert read_image_context(photo).existing_keywords.subject == ["Heron"]


@pytest.mark.parametrize("suffix", [".bmp", ".ico", ".pbm", ".pgm", ".ppm"])
def test_raw_mode_gives_a_format_exiftool_cannot_write_a_sidecar(
    tmp_path: Path,
    suffix: str,
) -> None:
    """ExifTool puts no XMP into these, so the metadata goes beside them, as in the default mode."""
    photo = _write_photo_file(tmp_path / f"scan{suffix}")
    before = photo.read_bytes()

    saved, targets, _ = write_photo(
        photo,
        PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
        WritePolicy(backup=False, sidecar_mode="raw"),
    )

    assert saved
    assert [target.path for target in targets] == [photo.with_suffix(".xmp")]
    assert photo.read_bytes() == before


def test_metadata_targets_lists_jpeg_and_sidecar(tmp_path: Path) -> None:
    """Both the primary file and an existing .xmp sidecar appear in the targets list."""
    img = _write_jpeg(tmp_path / "img.jpg")
    sidecar = tmp_path / "img.xmp"
    sidecar.write_text("<?xml version='1.0'?><x:xmpmeta xmlns:x='adobe:ns:meta/'/>")
    assert metadata_targets(img) == [str(img), str(sidecar)]


@pytest.mark.parametrize("use_sidecar", [True, False])
def test_saving_the_same_values_again_leaves_the_file_alone(
    tmp_path: Path,
    *,
    use_sidecar: bool,
) -> None:
    """A second identical save must not move the mtime, or rsync backs the photo up again."""
    img = _write_jpeg(tmp_path / "img.jpg")
    values = {
        "keywords": KeywordSet(subject=["Frog"], hierarchical=["Animal|Frog"]),
        "title": "A frog",
        "description": "A frog at night.",
        "extra": {
            "EXIF:Copyright": "(c) 2019 Ada",
            "IPTC:CopyrightNotice": "(c) 2019 Ada",
            "XMP-dc:Rights": "© 2019 Ada",
            "XMP-dc:Creator": "Ada",
            "XMP-xmpRights:Marked": "True",
        },
    }
    assert write_metadata(img, **values, backup=False, use_sidecar=use_sidecar)  # type: ignore[arg-type, ty:invalid-argument-type]
    target = img.with_suffix(".xmp") if use_sidecar else img
    before = target.stat().st_mtime_ns

    again = write_metadata(img, **values, backup=False, use_sidecar=use_sidecar)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert again == WriteResult.UNCHANGED
    assert target.stat().st_mtime_ns == before


def test_a_photo_that_lost_only_its_copies_is_left_alone(tmp_path: Path) -> None:
    """Lightroom drops the IPTC block and the tiff description; putting them back is no change."""
    img = _write_jpeg(tmp_path / "img.jpg")
    changes = PhotoChanges(
        KeywordSet(
            subject=["Animal", "Bird", "Duck"],
            hierarchical=["Animal|Bird", "Animal|Bird|Duck"],
            weighted=["Animal", "Bird", "Duck"],
        ),
        title="A duck",
        description="A duck at night.",
    )
    policy = WritePolicy(sidecar_mode="none", backup=False, keep_current=True)
    assert write_photo(img, changes, policy).written
    with ExifToolHelper() as helper:
        helper.execute(
            "-overwrite_original",
            "-IPTC:all=",
            "-XMP-tiff:ImageDescription=",
            "-XMP-lr:HierarchicalSubject=Animal|Bird|Duck",
            str(img),
        )
    before = img.read_bytes(), img.stat().st_mtime_ns

    again = write_photo(img, changes, policy)

    assert again.saved
    assert not again.written
    after = img.read_bytes(), img.stat().st_mtime_ns
    assert after == before  # NOSONAR S3415 - the result is first

    # A real change brings the copies back with it.
    assert write_photo(img, replace(changes, title="A new title"), policy).written
    assert _iptc(img)["IPTC:Keywords"] == ["Animal", "Bird", "Duck"]
    assert _iptc(img)["IPTC:ObjectName"] == "A new title"


def _iptc(path: Path) -> dict[str, object]:
    """Read the whole IPTC block of *path*, the way photo-tagger reads it."""
    # UTF-8, as photo-tagger runs it: the Windows default code page garbles the rest.
    with ExifToolHelper(encoding="utf-8") as helper:
        return dict(helper.get_tags(files=[str(path)], tags=["IPTC:all"])[0])


def _iptc_digests(path: Path) -> tuple[object, object, object]:
    """Return the stored IPTC digest of *path*, the digest of its IPTC block, and the warning."""
    with ExifToolHelper(encoding="utf-8") as helper:
        tags = helper.get_tags(
            files=[str(path)],
            tags=["Photoshop:IPTCDigest", "File:CurrentIPTCDigest", "ExifTool:Warning"],
        )[0]
    return (
        tags.get("Photoshop:IPTCDigest"),
        tags.get("File:CurrentIPTCDigest"),
        tags.get("ExifTool:Warning"),
    )


def _jpeg_with_iptc_digest(path: Path, *, current: bool) -> Path:
    """Write keywords to IPTC and XMP and a digest, as Lightroom saves them (GitHub issue #17)."""
    img = _write_jpeg(path)
    args = ["-IPTC:Keywords=Old", "-XMP-dc:Subject=Old", "-Photoshop:IPTCDigest=new"]
    with ExifToolHelper(encoding="utf-8") as helper:
        helper.execute("-overwrite_original", *args, str(img))
        if not current:
            # Another program changes the IPTC block and leaves the digest as it was.
            helper.execute("-overwrite_original", "-IPTC:City=Bern", str(img))
    return img


def test_a_write_of_iptc_keeps_a_current_digest_current(tmp_path: Path) -> None:
    """Lightroom and ExifTool must not take photo-tagger's IPTC write for an outside edit."""
    img = _jpeg_with_iptc_digest(tmp_path / "img.jpg", current=True)
    keywords = KeywordSet(subject=["Frog"], hierarchical=["Animal|Frog"])

    stored_before, _, _ = _iptc_digests(img)

    assert write_metadata(img, keywords, backup=False, use_sidecar=False)

    stored, actual, warning = _iptc_digests(img)
    assert stored is not None
    assert stored != stored_before
    assert stored == actual
    assert warning is None
    again = write_metadata(img, keywords, backup=False, use_sidecar=False)
    assert again == WriteResult.UNCHANGED


def test_a_write_of_iptc_leaves_a_stale_digest_stale(tmp_path: Path) -> None:
    """A digest another program left stale still tells Lightroom that the IPTC changed."""
    img = _jpeg_with_iptc_digest(tmp_path / "img.jpg", current=False)
    stored_before, _, _ = _iptc_digests(img)

    assert write_metadata(img, KeywordSet(subject=["Frog"]), backup=False, use_sidecar=False)

    stored, actual, _ = _iptc_digests(img)
    assert stored == stored_before
    assert stored != actual


def test_a_set_of_iptc_with_no_xmp_partner_leaves_the_digest_stale(tmp_path: Path) -> None:
    """Lightroom must keep reading a --set IPTC:City from IPTC, not the old XMP city."""
    img = _jpeg_with_iptc_digest(tmp_path / "img.jpg", current=True)
    stored_before, _, _ = _iptc_digests(img)
    extra = {"IPTC:City": "Bern"}

    assert write_metadata(img, KeywordSet(), extra=extra, backup=False, use_sidecar=False)

    stored, actual, _ = _iptc_digests(img)
    assert stored == stored_before
    assert stored != actual


def test_a_non_latin_name_reaches_iptc_intact_and_a_rerun_leaves_it(tmp_path: Path) -> None:
    """
    IPTC gets UTF-8, cut to its byte limit on a character boundary, and a rerun writes nothing.

    Without the charset marker ExifTool writes Latin-1 ("?ukasz"), and its own cut can split a
    character, so the value never read back as sent and every save rewrote the file.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    name = "Łukasz Żółwiński Fotografia Studio"  # 38 bytes: over By-line's 32
    extra = {"IPTC:By-line": name, "IPTC:CopyrightNotice": f"© 2024 {name}"}

    assert write_metadata(img, KeywordSet(), extra=extra, backup=False, use_sidecar=False)
    iptc = _iptc(img)
    assert iptc["IPTC:By-line"] == "Łukasz Żółwiński Fotografia"
    assert iptc["IPTC:CopyrightNotice"] == f"© 2024 {name}"

    again = write_metadata(img, KeywordSet(), extra=extra, backup=False, use_sidecar=False)
    assert again == WriteResult.UNCHANGED


def test_switching_iptc_to_utf8_keeps_the_values_already_there(tmp_path: Path) -> None:
    """A Latin-1 caption written by another program reads the same after the block is re-encoded."""
    img = _write_jpeg(tmp_path / "img.jpg")
    # UTF-8, as photo-tagger runs it: the Windows default code page drops the é.
    with ExifToolHelper(encoding="utf-8") as helper:
        helper.set_tags(
            files=[str(img)],
            tags={"IPTC:Caption-Abstract": "Café crème", "IPTC:City": "Zürich"},
            params=["-overwrite_original"],
        )

    extra = {"IPTC:By-line": "Łukasz"}
    assert write_metadata(img, KeywordSet(), extra=extra, backup=False, use_sidecar=False)

    iptc = _iptc(img)
    assert iptc["IPTC:By-line"] == "Łukasz"
    assert iptc["IPTC:Caption-Abstract"] == "Café crème"
    assert iptc["IPTC:City"] == "Zürich"


def test_a_line_break_in_a_value_is_written_as_text_not_as_arguments(tmp_path: Path) -> None:
    """
    A value that holds a line break stays one value, and nothing after the break is run.

    pyexiftool sends one argument per line, so "ok" then "-EXIF:all=" used to wipe the EXIF block.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    with ExifToolHelper() as helper:
        helper.set_tags(
            files=[str(img)],
            tags={"EXIF:Make": "Canon"},
            params=["-overwrite_original"],
        )
    rights = "ok\n-EXIF:all="
    description = "Line one & more\nLine <two>"

    written = write_metadata(
        img,
        KeywordSet(),
        description=description,
        extra={"XMP-dc:Rights": rights},
        backup=False,
        use_sidecar=False,
    )

    assert written == WriteResult.WRITTEN
    with ExifToolHelper() as helper:
        tags = helper.get_tags(
            files=[str(img)],
            tags=["EXIF:Make", "XMP:Rights", "XMP:Description"],
        )
    assert tags[0]["EXIF:Make"] == "Canon"
    assert tags[0]["XMP:Rights"] == rights
    assert tags[0]["XMP:Description"] == description
    again = write_metadata(
        img,
        KeywordSet(),
        description=description,
        extra={"XMP-dc:Rights": rights},
        backup=False,
        use_sidecar=False,
    )
    assert again == WriteResult.UNCHANGED


def test_a_webp_save_is_left_alone_the_second_time(tmp_path: Path) -> None:
    """WebP holds no IPTC, so the IPTC mirrors are not sent and a rerun finds nothing to change."""
    img = tmp_path / "img.webp"
    Image.new("RGB", (4, 4), color="red").save(img, format="WEBP")
    values = {"keywords": KeywordSet(subject=["Frog"]), "title": "A frog"}

    assert write_metadata(img, **values, backup=False, use_sidecar=False)  # type: ignore[arg-type, ty:invalid-argument-type]
    again = write_metadata(img, **values, backup=False, use_sidecar=False)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert again == WriteResult.UNCHANGED


def test_a_save_stamps_the_software_and_keeps_the_camera_firmware(tmp_path: Path) -> None:
    """
    A write names photo-tagger in ProcessingSoftware and in the history, and leaves Software alone.

    Software holds the camera's firmware. A second identical save writes nothing, so it adds no
    second history entry.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(img)],
            tags={"EXIF:Software": "Ver.1.00"},
            params=["-overwrite_original"],
        )

    for _ in range(2):
        write_metadata(img, KeywordSet(subject=["Frog"]), backup=False, use_sidecar=False)

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(
            files=[str(img)],
            tags=["EXIF:Software", "EXIF:ProcessingSoftware", "XMP:History"],
            params=["-struct"],
        )[0]
    assert block["EXIF:Software"] == "Ver.1.00"
    assert block["EXIF:ProcessingSoftware"] == SOFTWARE_AGENT
    [event] = block["XMP:History"]
    assert event["SoftwareAgent"] == SOFTWARE_AGENT
    assert event["Changed"] == "/metadata"


def test_metadata_targets_returns_empty_for_missing_file(tmp_path: Path) -> None:
    """A missing image returns an empty target list, not a crash."""
    assert metadata_targets(tmp_path / "ghost.jpg") == []


@pytest.mark.skipif(sys.platform == "win32", reason="a named pipe holds ExifTool in a command")
def test_an_exiftool_that_stops_mid_command_ends_the_wait(tmp_path: Path) -> None:
    """Ctrl-C stops ExifTool too, and the worker that waited for its answer never came back."""
    pipe = tmp_path / "photo.jpg"
    os.mkfifo(pipe)
    img = _write_jpeg(tmp_path / "img.jpg")
    errors: list[Exception] = []

    with managed_helper(None) as opened:
        helper = cast("Any", opened)

        def read() -> None:
            try:
                helper.get_tags([str(pipe)], ["XMP:Title"])
            except EXIFTOOL_ERRORS as exc:
                errors.append(exc)

        # On a thread, so an endless wait fails this test and not the whole run.
        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        # Opening the pipe waits until ExifTool reads it, so the command is under way by then.
        with pipe.open("wb"):
            os.kill(helper._process.pid, signal.SIGINT)  # noqa: SLF001 - pyexiftool names it nowhere
        # The pipe is closed by now. Perl handles the signal between two steps, and one that came
        # just before the read of an open, empty pipe left ExifTool waiting there.
        thread.join(timeout=20)

        assert not thread.is_alive()
        assert isinstance(errors[0], ExifToolStoppedError)
        # The same helper starts a new ExifTool for the next photo.
        assert helper.get_tags([str(img)], ["File:MIMEType"])[0]["File:MIMEType"] == "image/jpeg"


def test_warnings_about_every_photo_do_not_block_a_bulk_read(tmp_path: Path) -> None:
    """The warnings of 200 photos filled the stderr pipe, and the read never came back."""
    folder = tmp_path / ("x" * 100)  # each warning names the whole path
    folder.mkdir()
    broken = BytesIO()
    packet = b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF"
    Image.new("RGB", (4, 4)).save(broken, format="JPEG", xmp=packet)
    photos = [folder / f"{index}.jpg" for index in range(200)]
    for photo in photos[1:]:
        photo.write_bytes(broken.getvalue())
    write_metadata(_write_jpeg(photos[0]), KeywordSet(subject=["Beach"]), use_sidecar=False)
    found: list[set[Path]] = []

    with managed_helper(None) as opened:
        helper = cast("Any", opened)
        thread = threading.Thread(
            target=lambda: found.append(find_tagged_images(photos, et=helper)),
            daemon=True,
        )
        thread.start()
        thread.join(timeout=20)
        if thread.is_alive():
            helper._process.kill()  # noqa: SLF001 - ends the wait, so that the test can fail
            thread.join(timeout=20)

    assert found == [{photos[0]}]


def test_iter_field_presence_reads_every_batch_through_one_exiftool(tmp_path: Path) -> None:
    """The chunked read reports each batch against a real exiftool, sharing one process."""
    tagged = _write_jpeg(tmp_path / "tagged.jpg")
    plain = _write_jpeg(tmp_path / "plain.jpg")
    last = _write_jpeg(tmp_path / "last.jpg")
    write_metadata(tagged, KeywordSet(subject=["Beach"]), title="A title", use_sidecar=False)

    batches = list(iter_field_presence([tagged, plain, last], batch_size=2))

    assert [batch.scanned for batch in batches] == [2, 1]
    assert batches[0].presence[tagged] >= {FIELD_TITLE, FIELD_KEYWORDS}
    assert batches[0].presence[plain] == set()
    assert batches[1].presence[last] == set()


def test_write_and_read_round_trip_subject_and_hierarchy(tmp_path: Path) -> None:
    """Write subjects + hierarchy embedded into the JPEG and read them back."""
    img = _write_jpeg(tmp_path / "img.jpg")
    ok = write_metadata(
        img,
        KeywordSet(
            subject=["Beach", "Sunset"],
            hierarchical=["Animal|Bird"],
        ),
        description="A small description.",
        title="A small title",
        backup=False,
        use_sidecar=False,
    )
    assert ok == WriteResult.WRITTEN

    keywords = read_image_context(img).existing_keywords
    assert "Beach" in keywords.subject
    assert "Sunset" in keywords.subject
    assert "Animal|Bird" in keywords.hierarchical


def test_a_keyword_over_the_iptc_limit_reads_back_once_and_a_rerun_leaves_it(
    tmp_path: Path,
) -> None:
    """
    IPTC keeps 64 bytes of a long keyword and XMP the whole: the read must not list both.

    The cut copy read back as a second keyword, and the next save wrote it into XMP for good.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    long_keyword = "山" * 30  # 90 bytes of UTF-8, within the model's 80-character cap
    keywords = merge_keywords(KeywordSet(), [long_keyword, "Beach"])

    assert write_metadata(img, keywords, backup=False, use_sidecar=False) == WriteResult.WRITTEN
    found = read_image_context(img).existing_keywords
    assert found.subject == [long_keyword, "Beach"]

    merged = merge_keywords(found, [long_keyword, "Beach"])
    again = write_metadata(img, merged, backup=False, use_sidecar=False)
    assert again == WriteResult.UNCHANGED
    assert read_image_context(img).existing_keywords.subject == [long_keyword, "Beach"]


def test_sidecar_write_and_read_round_trip(tmp_path: Path) -> None:
    """
    The default (non-destructive) mode writes a sidecar and reads back through it.

    The embedded-mode round-trips elsewhere never touch this path, yet it is what every default run
    uses; the original file must remain byte-identical.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    original_bytes = img.read_bytes()

    ok = write_metadata(
        img,
        KeywordSet(subject=["Beach"], hierarchical=["Animal|Bird"]),
        title="Sidecar Title",
        description="Sidecar description.",
        backup=False,
        use_sidecar=True,
    )
    assert ok == WriteResult.WRITTEN
    assert (tmp_path / "img.xmp").is_file()
    assert img.read_bytes() == original_bytes  # the original was never modified

    keywords = read_image_context(img).existing_keywords
    assert "Beach" in keywords.subject
    assert "Animal|Bird" in keywords.hierarchical
    assert read_caption(img) == ("Sidecar Title", "Sidecar description.")


def test_two_photos_saving_one_sidecar_at_once_keep_each_others_keywords(tmp_path: Path) -> None:
    """
    A RAW and a JPEG share IMG.xmp; with --workers both were analyzed against the same old read.

    Each plans [A, own keyword]. Without keep_current the second write replaces the first one's.
    """
    jpeg = _write_jpeg(tmp_path / "IMG.jpg")
    raw = tmp_path / "IMG.cr3"
    raw.write_bytes(b"raw")
    assert write_metadata(jpeg, KeywordSet(subject=["A"]), backup=False)
    barrier = threading.Barrier(2)
    results: list[WriteResult] = []

    def save(photo: Path, keyword: str) -> None:
        barrier.wait()
        planned = KeywordSet(subject=["A", keyword])
        results.append(write_metadata(photo, planned, backup=False, keep_current=True))

    threads = [
        threading.Thread(target=save, args=(jpeg, "B")),
        threading.Thread(target=save, args=(raw, "C")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == [WriteResult.WRITTEN, WriteResult.WRITTEN]
    assert sorted(read_image_context(jpeg).existing_keywords.subject) == ["A", "B", "C"]


def test_a_value_that_starts_with_a_space_is_written_once(tmp_path: Path) -> None:
    """ExifTool drops one space after the "=", so the photo never matched and was always written."""
    img = _write_jpeg(tmp_path / "img.jpg")
    title = "XMP-dc:Title"

    def save() -> WriteResult:
        return write_metadata(
            img,
            KeywordSet(),
            extra={title: "  Two & more"},
            backup=False,
            use_sidecar=False,
        )

    assert save() == WriteResult.WRITTEN
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(files=[str(img)], tags=[title])[0]
    assert block["XMP:Title"] == "  Two & more"
    assert save() == WriteResult.UNCHANGED


def test_both_mode_writes_the_photo_and_a_sidecar(tmp_path: Path) -> None:
    """Mode "both" leaves the metadata in two places, each readable on its own."""
    from exiftool import ExifToolHelper  # type: ignore[attr-defined]  # noqa: PLC0415

    img = _write_jpeg(tmp_path / "img.jpg")
    sidecar = tmp_path / "img.xmp"

    ok, targets, _ = write_photo(
        img,
        PhotoChanges(
            keywords=KeywordSet(subject=["Beach"], hierarchical=["Animal|Bird"]),
            title="A title",
            description="A description.",
        ),
        WritePolicy(backup=False, sidecar_mode="both"),
    )

    assert ok is True
    assert [t.path for t in targets] == [img, sidecar]
    assert sidecar.is_file()
    # Each file carries the metadata by itself, so neither depends on the other.
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        for target in (img, sidecar):
            block = et.get_tags(files=[str(target)], tags=["XMP:Subject", "XMP:Description"])[0]
            assert block.get("XMP:Description") == "A description."
            assert "Beach" in block.get("XMP:Subject", [])
    # Only the photo gets the EXIF tag; a sidecar holds XMP.
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        embedded = et.get_tags(files=[str(img)], tags=["EXIF:ImageDescription"])[0]
    assert embedded.get("EXIF:ImageDescription") == "A description."


def test_unicode_metadata_round_trips_unmangled(tmp_path: Path) -> None:
    """
    Accented keywords, titles, and descriptions survive a write/read cycle exactly.

    Encoding regressions here are classic silent corruption (UTF-8 text re-read through a Latin-1
    IPTC path turns every accent into mojibake) that ASCII-only fixtures never catch.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    ok = write_metadata(
        img,
        KeywordSet(subject=["Pássaro", "München"]),
        title="Café à noite",
        description="Descrição do pôr do sol.",
        backup=False,
        use_sidecar=False,
    )
    assert ok == WriteResult.WRITTEN

    keywords = read_image_context(img).existing_keywords
    # Exact equality: a garbled IPTC mirror would surface as an extra, mangled entry.
    assert keywords.subject == ["Pássaro", "München"]
    assert read_caption(img) == ("Café à noite", "Descrição do pôr do sol.")


def test_write_metadata_returns_false_for_empty_payload(tmp_path: Path) -> None:
    """Nothing to write -> early False, no exiftool call."""
    img = _write_jpeg(tmp_path / "img.jpg")
    assert write_metadata(img, KeywordSet(), use_sidecar=False) == WriteResult.FAILED


def test_read_image_context_is_empty_for_unset_image(tmp_path: Path) -> None:
    """A freshly-written JPEG has no location tags and no GPS position."""
    img = _write_jpeg(tmp_path / "img.jpg")
    context = read_image_context(img)
    assert context.location_tags == {}
    assert context.gps_position is None


def test_read_image_context_handles_missing_file(tmp_path: Path) -> None:
    """A missing file returns an empty context, not an exception."""
    out = read_image_context(tmp_path / "ghost.jpg")
    assert out.existing_keywords == KeywordSet()


def test_description_mirror_round_trips_as_image_description(tmp_path: Path) -> None:
    """
    The ImageDescription mirror is actually written, not silently rejected.

    Regression test: the payload used XMP-exif:ImageDescription, which exiftool refuses with a
    warning but exit code 0, so the mirror never reached the file and write_metadata still reported
    success.
    """
    from exiftool import ExifToolHelper  # type: ignore[attr-defined]  # noqa: PLC0415

    img = _write_jpeg(tmp_path / "img.jpg")
    ok = write_metadata(
        img,
        KeywordSet(subject=["X"]),
        description="A mirrored description.",
        backup=False,
        use_sidecar=False,
    )
    assert ok == WriteResult.WRITTEN

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        blocks = et.get_tags(files=[str(img)], tags=["XMP:ImageDescription"])
    assert blocks[0].get("XMP:ImageDescription") == "A mirrored description."


def _set_camera_description(path: Path, value: str) -> None:
    """Put *value* on a photo the way a camera does: the EXIF tag and its XMP copy."""
    from exiftool import ExifToolHelper  # type: ignore[attr-defined]  # noqa: PLC0415

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            tags={"EXIF:ImageDescription": value, "XMP-dc:Description": value},
            files=[str(path)],
            params=["-overwrite_original"],
        )


def test_embedded_write_replaces_a_camera_written_exif_description(tmp_path: Path) -> None:
    """
    Embedding a description replaces the EXIF tag, not only its XMP mirror.

    Some cameras write a placeholder into ImageDescription on every photo. Writing the XMP mirror
    alone left that in IFD0, so plain ``exiftool photo.jpg`` and every EXIF-only reader kept
    reporting it after a save the GUI called successful.
    """
    from exiftool import ExifToolHelper  # type: ignore[attr-defined]  # noqa: PLC0415

    img = _write_jpeg(tmp_path / "img.jpg")
    _set_camera_description(img, "default")

    assert write_metadata(
        img,
        KeywordSet(subject=["X"]),
        description="A real description.",
        backup=False,
        use_sidecar=False,
    )

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        blocks = et.get_tags(files=[str(img)], tags=["EXIF:ImageDescription"])
    assert blocks[0].get("EXIF:ImageDescription") == "A real description."


def test_a_sidecar_caption_wins_over_a_stale_one_in_the_photo(tmp_path: Path) -> None:
    """
    The sidecar is what a save wrote, so it is what reading the photo reports.

    In sidecar mode the photo's own bytes are never touched, which leaves a camera's placeholder
    description in place; reading the image first meant the GUI kept showing it.
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    _set_camera_description(img, "default")

    assert write_metadata(
        img,
        KeywordSet(subject=["X"]),
        description="A real description.",
        backup=False,
        use_sidecar=True,
    )

    assert read_caption(img)[1] == "A real description."
    assert read_image_context(img).existing_description == "A real description."


def test_read_caption_round_trip(tmp_path: Path) -> None:
    """A written title and description are read back by read_caption."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(
        img,
        KeywordSet(subject=["X"]),
        description="A small description.",
        title="A small title",
        backup=False,
        use_sidecar=False,
    )
    assert read_caption(img) == ("A small title", "A small description.")


def _set_capture_date(path: Path, when: str) -> None:
    """Stamp EXIF:DateTimeOriginal so the copyright year has something to come from."""
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(path)],
            tags={TAG_EXIF_DATE_TIME_ORIGINAL: when},
            params=["-overwrite_original"],
        )


def test_extra_tags_are_embedded_alongside_the_generated_fields(tmp_path: Path) -> None:
    """A copyright payload rides in the same write as the keywords, in every namespace."""
    img = _write_jpeg(tmp_path / "img.jpg")

    assert write_metadata(
        img,
        KeywordSet(subject=["Beach"]),
        title="A title",
        extra={
            "EXIF:Artist": "Ada Lovelace",
            "XMP-dc:Creator": "Ada Lovelace",
            "IPTC:By-line": "Ada Lovelace",
            "XMP-dc:Rights": "© 2019 Ada Lovelace",
            "XMP-xmpRights:Marked": "True",
        },
        backup=False,
        use_sidecar=False,
    )

    # UTF-8, as photo-tagger runs it: the Windows default code page garbles the ©.
    with ExifToolHelper(encoding="utf-8") as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(
            files=[str(img)],
            tags=["EXIF:Artist", "XMP:Creator", "IPTC:By-line", "XMP:Rights", "XMP:Marked"],
        )[0]
    assert block["EXIF:Artist"] == "Ada Lovelace"
    assert block["XMP:Creator"] == "Ada Lovelace"
    assert block["IPTC:By-line"] == "Ada Lovelace"
    assert block["XMP:Rights"] == "© 2019 Ada Lovelace"
    assert block["XMP:Marked"] is True


def test_sidecar_write_keeps_the_xmp_half_of_an_extra_payload(tmp_path: Path) -> None:
    """
    EXIF and IPTC are dropped for a sidecar rather than failing the write.

    ExifTool answers "Nothing to write" when every tag in a payload belongs to a group an XMP file
    cannot hold, which would fail every photo in a run that only asked for a credit.
    """
    img = _write_jpeg(tmp_path / "img.jpg")

    assert write_metadata(
        img,
        KeywordSet(),
        extra={"EXIF:Artist": "Ada Lovelace", "XMP-dc:Creator": "Ada Lovelace"},
        backup=False,
        use_sidecar=True,
    )

    sidecar = tmp_path / "img.xmp"
    assert sidecar.is_file()
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(files=[str(sidecar)], tags=["XMP:Creator", "EXIF:Artist"])[0]
    assert block["XMP:Creator"] == "Ada Lovelace"
    assert "EXIF:Artist" not in block


def test_extra_tags_alone_are_enough_to_write(tmp_path: Path) -> None:
    """The `set` command writes no keyword, title, or description, and must not be refused."""
    img = _write_jpeg(tmp_path / "img.jpg")

    assert write_metadata(
        img,
        KeywordSet(),
        extra={"EXIF:Artist": "Ada Lovelace"},
        backup=False,
        use_sidecar=False,
    )

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        assert (
            et.get_tags(files=[str(img)], tags=["EXIF:Artist"])[0]["EXIF:Artist"] == "Ada Lovelace"
        )


def test_read_field_sources_reads_the_capture_date_and_the_sidecar(tmp_path: Path) -> None:
    """Each value comes back under the spelling asked for, a sidecar's answer included."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _set_capture_date(img, "2019:07:14 10:32:11")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-o", str(tmp_path / "img.xmp"), "-XMP-dc:Creator=Ada", str(img))
    tags = ("EXIF:DateTimeOriginal", "XMP-dc:Creator", "EXIF:Copyright")

    found = read_field_sources([img], tags)[img]
    assert found.values == {"EXIF:DateTimeOriginal": "2019:07:14 10:32:11", "XMP-dc:Creator": "Ada"}
    assert found.sidecar["XMP-dc:Creator"] == "Ada"
    assert "XMP-dc:Creator" not in found.image


def test_a_capture_time_corrected_in_the_sidecar_wins(tmp_path: Path) -> None:
    """Lightroom's Edit Capture Time writes the new time to a RAW's sidecar, not into the RAW."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _set_capture_date(img, "2019:07:14 10:32:11")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute(
            "-o",
            str(tmp_path / "img.xmp"),
            "-XMP-exif:DateTimeOriginal=2019:07:14 12:00:00",
        )

    assert read_capture_times([img]) == {img: datetime(2019, 7, 14, 12, 0, 0)}  # noqa: DTZ001


def test_a_photo_with_no_capture_time_is_dated_by_its_create_date(tmp_path: Path) -> None:
    """A scan or an export often carries CreateDate alone; shoot mode fell back to the file time."""
    img = _write_jpeg(tmp_path / "img.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(img)],
            tags={"EXIF:CreateDate": "2020:01:02 03:04:05"},
            params=["-overwrite_original"],
        )

    assert read_capture_times([img]) == {img: datetime(2020, 1, 2, 3, 4, 5)}  # noqa: DTZ001


def test_read_field_sources_never_dates_a_photo_by_its_file_time(tmp_path: Path) -> None:
    """A photo with no capture date reads as undated, whatever the file's timestamp says."""
    img = _write_jpeg(tmp_path / "img.jpg")
    os.utime(img, (1_000_000_000, 1_000_000_000))

    tags = ("EXIF:DateTimeOriginal", "EXIF:CreateDate")
    assert read_field_sources([img], tags)[img].values == {}


def test_read_fields_reports_the_tag_behind_every_value(tmp_path: Path) -> None:
    """Two copyright tags that disagree are two lines, each naming where it came from."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(
        img,
        KeywordSet(),
        extra={"EXIF:Copyright": "Copyright (c) 2019 Ada", "XMP-dc:Rights": "© 2019 Ada"},
        backup=False,
        use_sidecar=False,
    )

    readings, problem = read_fields(img, SHOWN_FIELDS)
    assert problem is None
    copyrights = [r for r in readings if r.label == "Copyright"]
    assert [(r.value, r.tag) for r in copyrights] == [
        ("© 2019 Ada", "XMP:Rights"),
        ("Copyright (c) 2019 Ada", "EXIF:Copyright"),
    ]
    assert all(r.source == SOURCE_IMAGE for r in copyrights)


def test_read_fields_collapses_a_value_repeated_across_tags(tmp_path: Path) -> None:
    """One credit written to three namespaces reads back as one line, not three."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(
        img,
        KeywordSet(),
        extra={
            "EXIF:Artist": "Ada Lovelace",
            "XMP-dc:Creator": "Ada Lovelace",
            "IPTC:By-line": "Ada Lovelace",
        },
        backup=False,
        use_sidecar=False,
    )

    creators = [r for r in read_fields(img, SHOWN_FIELDS)[0] if r.label == "Creator"]
    assert [(r.value, r.tag) for r in creators] == [("Ada Lovelace", "XMP:Creator")]


def test_read_fields_marks_a_value_that_lives_in_the_sidecar(tmp_path: Path) -> None:
    """Where a value lives is part of the answer: a catalog reads the sidecar, not the photo."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(img, KeywordSet(), title="From the sidecar", backup=False, use_sidecar=True)

    titles = [r for r in read_fields(img, SHOWN_FIELDS)[0] if r.label == "Title"]
    assert [(r.value, r.source) for r in titles] == [("From the sidecar", SOURCE_SIDECAR)]


def test_a_read_for_show_says_that_a_photo_is_gone(tmp_path: Path) -> None:
    """A path with nothing behind it is not a photo with no metadata, and it raises nothing."""
    ghost = tmp_path / "ghost.jpg"
    assert read_fields(ghost, SHOWN_FIELDS) == ([], "ghost.jpg: the file is gone")
    assert read_all_tags(ghost) == ({}, "ghost.jpg: the file is gone")


def test_a_read_for_show_says_that_a_photo_is_gone_though_its_sidecar_stayed(
    tmp_path: Path,
) -> None:
    """The sidecar answered alone, so a photo deleted since the scan was shown as if still there."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(img, KeywordSet(), title="Osprey", backup=False, use_sidecar=True)
    img.unlink()

    readings, problem = read_fields(img, SHOWN_FIELDS)
    assert [r.value for r in readings if r.label == "Title"] == ["Osprey"]
    assert problem == "img.jpg: the file is gone"
    assert read_all_tags(img)[1] == "img.jpg: the file is gone"


def test_a_damaged_sidecar_is_named_beside_what_the_photo_itself_holds(tmp_path: Path) -> None:
    """The captions in the sidecar cannot be read, and that must not hide the photo's own title."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(img, KeywordSet(), title="In the photo", backup=False, use_sidecar=False)
    (tmp_path / "img.xmp").write_text(
        '<?xpacket begin=""?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF>',
        encoding="utf-8",
    )

    readings, problem = read_fields(img, SHOWN_FIELDS)
    assert [r.value for r in readings if r.label == "Title"] == ["In the photo"]
    assert problem is not None
    assert problem.startswith("img.xmp: XMP format error")

    by_file, problem = read_all_tags(img)
    assert by_file[str(img)]["XMP:Title"] == "In the photo"
    assert problem is not None
    assert problem.startswith("img.xmp: XMP format error")


def test_a_photo_that_exiftool_cannot_parse_is_not_one_without_metadata(tmp_path: Path) -> None:
    """Binary garbage under a photo's name read as a photo that carries nothing."""
    img = tmp_path / "img.jpg"
    img.write_bytes(bytes(range(256)) * 8)
    assert read_fields(img, SHOWN_FIELDS) == ([], "img.jpg: File format error")
    assert read_all_tags(img)[1] == "img.jpg: File format error"


def test_read_all_tags_reports_each_file_and_drops_binary(tmp_path: Path) -> None:
    """--all covers the photo and its sidecar, minus the payloads a terminal cannot show."""
    img = _write_jpeg(tmp_path / "img.jpg")
    write_metadata(img, KeywordSet(subject=["Beach"]), backup=False, use_sidecar=True)

    by_file, problem = read_all_tags(img)
    assert problem is None
    assert set(by_file) == {str(img), str(tmp_path / "img.xmp")}
    assert by_file[str(img)]["File:FileType"] == "JPEG"
    assert by_file[str(tmp_path / "img.xmp")]["XMP:Subject"] == "Beach"
    assert all(not v.startswith("(Binary data") for tags in by_file.values() for v in tags.values())


def test_the_utf8_switch_keeps_numbers_binary_and_marker_less_utf8_intact(tmp_path: Path) -> None:
    """
    A numeric keyword, binary IPTC data, and UTF-8 another tool wrote without the marker survive.

    The number used to crash the -E escaping, the binary data came back as ExifTool's placeholder
    text, and the marker-less UTF-8 was encoded a second time ("JosÃ©").
    """
    img = _write_jpeg(tmp_path / "img.jpg")
    # UTF-8, as photo-tagger runs it: the Windows default code page drops the é.
    with ExifToolHelper(encoding="utf-8") as helper:
        helper.set_tags(
            files=[str(img)],
            tags={"IPTC:Keywords": ["2020", "café"]},
            params=["-overwrite_original"],
        )
        helper.execute(
            "-overwrite_original",
            "-charset",
            "iptc=UTF8",
            "-IPTC:By-line=José",
            str(img),
        )

    written = write_metadata(
        img,
        KeywordSet(),
        title="Łódź",
        description="line one\nline two",
        backup=False,
        use_sidecar=False,
    )

    assert written == WriteResult.WRITTEN
    iptc = _iptc(img)
    assert iptc["IPTC:By-line"] == "José"
    keywords = iptc["IPTC:Keywords"]
    assert isinstance(keywords, list)
    assert [str(k) for k in keywords] == ["2020", "café"]
    assert iptc["IPTC:ObjectName"] == "Łódź"


def _write_iptc(path: Path, charset: str, *assignments: str) -> None:
    """Write IPTC as another tool would: in *charset*, and with no marker that names it."""
    with ExifToolHelper(encoding="utf-8") as helper:
        helper.execute(
            "-overwrite_original",
            "-charset",
            f"iptc={charset}",
            *assignments,
            str(path),
        )


def test_utf8_iptc_without_the_marker_is_read_as_utf8(tmp_path: Path) -> None:
    """A tool that writes UTF-8 IPTC with no marker gave the prompt and the window "JosÃ©"."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "UTF8", "-IPTC:Keywords=José", "-IPTC:Keywords=Łódź", "-IPTC:ObjectName=Café")

    context = read_image_context(img)

    assert context.existing_keywords.subject == ["José", "Łódź"]
    assert context.existing_title == "Café"
    assert read_all_tags(img)[0][str(img)]["IPTC:Keywords"] == "José, Łódź"


@pytest.mark.parametrize("sidecar_mode", ["all", "none"])
def test_keywords_in_utf8_iptc_without_the_marker_are_merged_whole(
    tmp_path: Path,
    sidecar_mode: SidecarMode,
) -> None:
    """The merge wrote "JosÃ©" into XMP, and over the good IPTC bytes in the photo."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "UTF8", "-IPTC:Keywords=José", "-IPTC:Keywords=Łódź")
    keywords = merge_keywords(read_image_context(img).existing_keywords, ["Bird"])
    policy = WritePolicy(sidecar_mode=sidecar_mode, backup=False, keep_current=True)

    written, *_ = write_photo(img, PhotoChanges(keywords), policy)

    assert written
    assert sorted(read_image_context(img).existing_keywords.subject) == ["Bird", "José", "Łódź"]
    if sidecar_mode == "none":
        assert sorted(cast("list[str]", _iptc(img)["IPTC:Keywords"])) == ["Bird", "José", "Łódź"]


@pytest.mark.parametrize("dataset", ["OwnerID", "DocumentNotes", "CatalogSets"])
def test_a_merged_keyword_is_whole_beside_a_dataset_outside_the_iptc_standard(
    tmp_path: Path,
    dataset: str,
) -> None:
    """Such a dataset had no known limit, so the block stayed Latin-1 and "Łódź" lost letters."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "UTF8", "-IPTC:Keywords=Łódź", f"-IPTC:{dataset}=José")
    keywords = merge_keywords(read_image_context(img).existing_keywords, ["Bird"])

    assert write_metadata(img, keywords, backup=False, use_sidecar=False)

    iptc = _iptc(img)
    assert sorted(cast("list[str]", iptc["IPTC:Keywords"])) == ["Bird", "Łódź"]
    assert iptc[f"IPTC:{dataset}"] == "José"


@pytest.mark.parametrize("tag", ["Author:By-line", "All:By-line"])
def test_utf8_iptc_is_read_as_utf8_under_every_name_of_its_group(tmp_path: Path, tag: str) -> None:
    """A copyright template may name a tag by any group of ExifTool, and only IPTC: was repaired."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "UTF8", "-IPTC:By-line=José")

    assert read_field_sources([img], [tag])[img].values == {tag: "José"}


@pytest.mark.parametrize(
    "caption",
    [
        "CAFÉ\u2019S BEST",
        "CAFÉ…",
        "CAFÉ\xa0: BAR",
        "CAFÉ·BAR",
        "MENÜ…",
        "Strauß…",
        "Strauß\u2019 waltz",
        "MALMÖ…",
        "MALMÖ\u2019S",
        "PERÚ…",
        "CAFFÈ…",
        "Café…\u201d",
        "Café\xa0»",
        "Café\xa0\u2013 Paris",
        "Café\xa0\u201d",
        "Café…\xa0!",
        "Café…\u2013 Paris",
        "Café…\u2014 Paris",
        "Là\xa0»",
        "Já…\u201d",
    ],
)
def test_a_latin_letter_before_a_punctuation_mark_is_not_utf8(
    tmp_path: Path,
    caption: str,
) -> None:
    """The bytes of such a pair are valid UTF-8 too, and the two became one foreign letter."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "Latin", f"-IPTC:Caption-Abstract={caption}")

    assert read_image_context(img).existing_description == caption


@pytest.mark.parametrize(
    "caption",
    [
        "HAWAI\u02bbI",
        "BUCURE\u0218TI",
        "CAFE\u0301",
        "MALMÖ…",
        "Café\xa0»",
        "T恤",
        "iPhone项目",
        "USB\u0445",
        "Gin酒",
        "S텔",
        "TV頻",
        "Miso蠔",
        "Sony研",
        "omgㅠ",
        "\u062e\u0628\u0631 BBC\u06d4",
    ],
)
def test_a_foreign_letter_after_a_latin_one_stays_utf8(tmp_path: Path, caption: str) -> None:
    """The guard for Latin-1 text must not keep UTF-8 garbled where a language mixes letters."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "UTF8", f"-IPTC:Caption-Abstract={caption}")

    assert read_image_context(img).existing_description == caption


def test_latin_iptc_is_read_as_it_is(tmp_path: Path) -> None:
    """The repair of marker-less UTF-8 must not touch text that is Latin-1 for real."""
    img = _write_jpeg(tmp_path / "img.jpg")
    _write_iptc(img, "Latin", "-IPTC:Keywords=José", "-IPTC:Keywords=Ærø")

    assert read_image_context(img).existing_keywords.subject == ["José", "Ærø"]


def test_number_like_keywords_and_titles_survive_a_read_and_a_write(tmp_path: Path) -> None:
    """
    ExifTool's JSON writes number-like text as bare numbers unless reads ask for JSONQ.

    Without it, the keyword ``2024.10`` read back as the float ``2024.1``, ``1e3`` as ``1000.0``,
    and the next write stored the damaged text over the user's own.
    """
    img = _write_jpeg(tmp_path / "numbers.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(img)],
            tags={"XMP-dc:Subject": ["2024.10", "1e3", "Beach"], "XMP-dc:Title": "3.10"},
            params=["-overwrite_original"],
        )
    context = read_image_context(img)
    assert context.existing_keywords.subject == ["2024.10", "1e3", "Beach"]
    merged = merge_keywords(context.existing_keywords, ["Ocean"])
    assert write_metadata(img, merged, backup=False, use_sidecar=False) == WriteResult.WRITTEN
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(
            files=[str(img)],
            tags=["XMP:Subject", "XMP:Title"],
            params=["-api", "StructFormat=JSONQ"],
        )[0]
    assert block["XMP:Subject"] == ["2024.10", "1e3", "Beach", "Ocean"]
    assert block["XMP:Title"] == "3.10"


def test_the_installed_exiftool_meets_the_minimum_version() -> None:
    """The real binary passes the check that every helper runs when it starts."""
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        check_exiftool_version(et.version)


def test_window_saves_of_a_raw_and_jpeg_pair_keep_each_others_keywords(tmp_path: Path) -> None:
    """Both photos were generated against the same old read; the second save keeps the first's."""
    jpeg = _write_jpeg(tmp_path / "IMG.jpg")
    raw = tmp_path / "IMG.cr3"
    raw.write_bytes(b"raw")
    assert write_metadata(jpeg, KeywordSet(subject=["A"]), backup=False)
    options = SaveOptions(backup=False)
    for photo, keyword in ((raw, "C"), (jpeg, "B")):
        changes = PhotoChanges(keywords=KeywordSet(subject=["A", keyword]))
        ok, *_ = write_save_job(photo, changes, options)
        assert ok
    assert sorted(read_image_context(jpeg).existing_keywords.subject) == ["A", "B", "C"]


def test_a_save_keeps_the_other_languages_of_a_caption_and_a_notice(tmp_path: Path) -> None:
    """
    Title, description, and rights hold one value per language.

    A write without a language code replaced them all, so a German caption and notice were gone
    after an English save. The x-default spelling replaces only the default.
    """
    img = _write_jpeg(tmp_path / "langs.jpg")
    with ExifToolHelper(encoding="utf-8") as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(img)],
            tags={"XMP-dc:Description-de": "A bird (de)", "XMP-dc:Rights-de": "© Ada (de)"},
            params=["-overwrite_original"],
        )
    ok, *_ = write_photo(
        img,
        PhotoChanges(description="A bird", extra={TAG_XMP_RIGHTS: "© Ada"}),
        WritePolicy(backup=False, sidecar_mode="none"),
    )
    assert ok
    with ExifToolHelper(encoding="utf-8") as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(files=[str(img)], tags=["XMP:Description*", "XMP:Rights*"])[0]
    assert block["XMP:Description"] == "A bird"
    assert block["XMP:Description-de"] == "A bird (de)"
    assert block["XMP:Rights"] == "© Ada"
    assert block["XMP:Rights-de"] == "© Ada (de)"


def test_xmp_city_and_country_reach_the_prompt_context_and_show(tmp_path: Path) -> None:
    """
    ExifTool reports XMP-photoshop:City under the key XMP:City.

    The lookups used the namespace name, so every XMP city and country was silently dropped from the
    prompt, ``show``, the CSV, and the window.
    """
    img = _write_jpeg(tmp_path / "place.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(img)],
            tags={"XMP-photoshop:City": "Lisbon", "XMP-photoshop:Country": "Portugal"},
            params=["-overwrite_original"],
        )
    location = read_image_context(img).location_tags
    assert location == {"XMP:City": "Lisbon", "XMP:Country": "Portugal"}
    shown = {reading.label: reading.value for reading in read_fields(img, SHOWN_FIELDS)[0]}
    assert shown["City"] == "Lisbon"
    assert shown["Country"] == "Portugal"


def test_a_caption_only_in_iptc_counts_and_is_mirrored(tmp_path: Path) -> None:
    """
    Older tools keep the caption only in IPTC:Caption-Abstract.

    It was never read, so --preserve-description and --skip-tagged treated the photo as having no
    caption, and a save left the old IPTC caption beside a new XMP one.
    """
    img = _write_jpeg(tmp_path / "iptc.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            files=[str(img)],
            tags={"IPTC:Caption-Abstract": "Grandma at the lake, 1987"},
            params=["-overwrite_original"],
        )
    assert read_caption(img) == (None, "Grandma at the lake, 1987")
    ok, *_ = write_photo(
        img,
        PhotoChanges(description="A woman by a lake"),
        WritePolicy(backup=False, sidecar_mode="none"),
    )
    assert ok
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(files=[str(img)], tags=["IPTC:Caption-Abstract"])[0]
    assert block["IPTC:Caption-Abstract"] == "A woman by a lake"


def test_overwriting_keywords_clears_the_old_hierarchy(tmp_path: Path) -> None:
    """
    A replacing set with flat keywords only left XMP-lr:HierarchicalSubject as it was.

    Lightroom rebuilds keywords from that list, and the next merge run brought the old ones back.
    """
    img = _write_jpeg(tmp_path / "over.jpg")
    old = KeywordSet(subject=["Old"], hierarchical=["Places|Old"])
    assert write_metadata(img, old, backup=False, use_sidecar=False)
    new = KeywordSet(subject=["Beach", "Sunset"], replace=True)
    assert write_metadata(img, new, backup=False, use_sidecar=False)
    keywords = read_image_context(img).existing_keywords
    assert sorted(keywords.subject) == ["Beach", "Sunset"]
    assert keywords.hierarchical == []


def test_an_emptied_replacing_set_removes_every_keyword(tmp_path: Path) -> None:
    """Clearing all keywords with Overwrite on used to write nothing and report the save done."""
    img = _write_jpeg(tmp_path / "clear.jpg")
    assert write_metadata(img, KeywordSet(subject=["Old"]), backup=False, use_sidecar=False)
    assert write_metadata(img, KeywordSet(replace=True), backup=False, use_sidecar=False)
    assert read_image_context(img).existing_keywords.is_empty()


def test_clearing_keywords_creates_no_empty_sidecar(tmp_path: Path) -> None:
    """With no sidecar yet, a write of deletes only made one holding nothing but its History."""
    img = _write_jpeg(tmp_path / "plain.jpg")
    result = write_metadata(img, KeywordSet(replace=True), backup=False, use_sidecar=True)
    assert result == WriteResult.UNCHANGED
    assert not (tmp_path / "plain.xmp").exists()


def test_a_set_title_in_another_spelling_leaves_the_file_alone_the_second_time(
    tmp_path: Path,
) -> None:
    """Before, the generated title and the --set one fought, and every run rewrote the file."""
    img = _write_jpeg(tmp_path / "set.jpg")
    extra = {"xmp-dc:title": "Foo"}
    first = write_metadata(
        img,
        KeywordSet(),
        title="Bar",
        extra=extra,
        backup=False,
        use_sidecar=False,
    )
    second = write_metadata(
        img,
        KeywordSet(),
        title="Bar",
        extra=extra,
        backup=False,
        use_sidecar=False,
    )
    assert (first, second) == (WriteResult.WRITTEN, WriteResult.UNCHANGED)


def _finder_tag(path: Path) -> str:
    """Read the Finder tag attribute, or "" when the file has none."""
    shown = subprocess.run(  # noqa: S603 - fixed argv, a test file
        ["/usr/bin/xattr", "-p", _FINDER_TAGS, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return shown.stdout.strip()


_FINDER_TAGS = "com.apple.metadata:_kMDItemUserTags"


@pytest.mark.skipif(sys.platform != "darwin", reason="the Finder lock is a macOS file flag")
@pytest.mark.parametrize("backed_up", [False, True])
def test_a_locked_photo_that_refuses_a_write_gets_no_copies_beside_it(
    tmp_path: Path,
    *,
    backed_up: bool,
) -> None:
    """The copies took the lock along, so none could be deleted, and each new try left one more."""
    folder = tmp_path / "photos"
    folder.mkdir()
    photo = _write_jpeg(folder / "IMG.jpg")
    if backed_up:  # by an earlier run, so this one keeps its copy in its own folder
        (folder / ("IMG.jpg" + BACKUP_SUFFIX)).write_bytes(photo.read_bytes())
    before = sorted(folder.iterdir())
    journal = UndoJournal(tmp_path / "run.jsonl")
    os.chflags(photo, stat.UF_IMMUTABLE)
    try:
        for backup in (True, True, False):
            saved, written, _ = write_photo(
                photo,
                PhotoChanges(title="Heron"),
                WritePolicy(sidecar_mode="none", backup=backup),
                journal=journal,
            )
            assert not saved
            assert written == []
        assert photo.stat().st_flags & stat.UF_IMMUTABLE  # the photo's own lock is not ours
        left = sorted(folder.iterdir()), list(journal.run_backups.folder.glob("*"))
    finally:
        for path in tmp_path.rglob("*"):
            os.chflags(path, 0)

    assert left == (before, [])


@pytest.mark.skipif(sys.platform != "darwin", reason="Finder tags are a macOS attribute")
def test_a_save_and_its_undo_keep_finder_tags_symlinks_and_hard_links(tmp_path: Path) -> None:
    """
    ExifTool's own backup renamed the photo away and wrote a new file.

    Finder tags, the symlink, and a hard link were all lost, and undo's rename did the same again.
    Now the write goes in place, the backup is a copy that keeps the tags, and undo copies back.
    (Undo still refuses to follow a symlink, so its round trip runs on the real file.)
    """
    real = _write_jpeg(tmp_path / "real.jpg")
    subprocess.run(  # noqa: S603 - fixed argv, a test file
        ["/usr/bin/xattr", "-w", _FINDER_TAGS, "Red", str(real)],
        check=True,
    )
    link = tmp_path / "link.jpg"
    link.symlink_to(real)
    twin = tmp_path / "twin.jpg"
    os.link(real, twin)

    assert write_metadata(link, KeywordSet(subject=["Frog"]), backup=False, use_sidecar=False)
    assert link.is_symlink()
    assert read_image_context(real).existing_keywords.subject == ["Frog"]

    journal = UndoJournal(tmp_path / "run.jsonl")
    assert write_metadata(real, KeywordSet(subject=["Toad"]), backup=True, use_sidecar=False)
    journal.record(real, real, created=False)

    assert real.samefile(twin)
    assert _finder_tag(real) == "Red"
    backup = tmp_path / ("real.jpg" + BACKUP_SUFFIX)
    assert _finder_tag(backup) == "Red"

    results = undo_run(read_journal(journal.path))

    assert [result.action for result in results] == [RESTORED]
    assert real.samefile(twin)
    assert _finder_tag(real) == "Red"
    assert read_image_context(real).existing_keywords.subject == ["Frog"]
    assert not backup.exists()


def test_each_run_on_a_photo_is_undone_from_a_backup_of_its_own(tmp_path: Path) -> None:
    """
    The *_original keeps the photo as it was before the first run, so the second run had none.

    Its undo said the file had no backup. Now it copies the photo into its own folder, and undoing
    both runs, newest first, walks the photo back through each state.
    """
    photo = _write_jpeg(tmp_path / "IMG.jpg")

    def tag(name: str, keyword: str) -> UndoJournal:
        journal = UndoJournal(tmp_path / "runs" / f"{name}.jsonl")
        saved, *_ = write_photo(
            photo,
            PhotoChanges(keywords=KeywordSet(subject=[keyword])),
            WritePolicy(sidecar_mode="none"),
            journal=journal,
        )
        assert saved
        return journal

    first = tag("1", "Frog")
    second = tag("2", "Toad")
    original = tmp_path / ("IMG.jpg" + BACKUP_SUFFIX)
    assert not backups_dir_for(first.path).exists()

    records = read_journal(second.path)
    results = undo_run(records)
    settle_journal(second.path, records, results)

    assert [result.action for result in results] == [RESTORED]
    assert read_image_context(photo).existing_keywords.subject == ["Frog"]
    assert original.exists(), "the first run's backup is not the second run's to take"
    assert not backups_dir_for(second.path).exists()

    assert [result.action for result in undo_run(read_journal(first.path))] == [RESTORED]
    assert read_image_context(photo).existing_keywords.subject == []
    assert not original.exists()


@pytest.mark.parametrize(("flags", "backed_up"), [([], True), (["--no-backup-xmp"], False)])
@pytest.mark.parametrize("command", [[], ["set", "--artist", "Ada"]])
def test_a_command_keeps_the_original_unless_told_not_to(
    tmp_path: Path,
    command: list[str],
    flags: list[str],
    *,
    backed_up: bool,
) -> None:
    """Undo puts a photo back from its *_original, so the flag must reach the write itself."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    before = photo.read_bytes()

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=fake_agent_factory(keywords=("Frog",))),
        contextlib.suppress(SystemExit),
    ):
        main_module.app([*command, "--input", str(photo), "--embed-in-photo", *flags])

    original = tmp_path / ("IMG.jpg" + BACKUP_SUFFIX)
    assert photo.read_bytes() != before
    assert original.exists() is backed_up
    assert not backed_up or original.read_bytes() == before


def test_a_symlinked_photo_is_backed_up_and_undone_through_its_real_file(tmp_path: Path) -> None:
    """Keyed by the link, the undo entry was refused (undo never follows a symlink) and stuck."""
    from photo_tagger.metadata.write_plan import plan_writes  # noqa: PLC0415

    real = _write_jpeg(tmp_path / "real.jpg")
    link = tmp_path / "link.jpg"
    link.symlink_to(real)
    targets = plan_writes(link, "none")
    assert [target.path for target in targets] == [real]

    journal = UndoJournal(tmp_path / "run.jsonl")
    assert write_metadata(link, KeywordSet(subject=["Toad"]), backup=True, use_sidecar=False)
    journal.record_writes(link, targets, backup=True)
    assert (tmp_path / ("real.jpg" + BACKUP_SUFFIX)).exists()
    assert not (tmp_path / ("link.jpg" + BACKUP_SUFFIX)).exists()

    results = undo_run(read_journal(journal.path))

    assert [result.action for result in results] == [RESTORED]
    assert link.is_symlink()
    assert read_image_context(real).existing_keywords.subject == []


def test_a_darktable_style_sidecar_is_read_and_written(tmp_path: Path) -> None:
    """
    DigiKam and darktable name the sidecar IMG.jpg.xmp.

    It was never looked for: its keywords went unread, and a save made a second sidecar.
    """
    img = _write_jpeg(tmp_path / "IMG_1.jpg")
    theirs = tmp_path / "IMG_1.jpg.xmp"
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-o", str(theirs), "-XMP-dc:Subject=Heron", str(img))
    assert read_image_context(img).existing_keywords.subject == ["Heron"]
    assert write_metadata(img, KeywordSet(subject=["Heron", "Lake"]), backup=False)
    assert not (tmp_path / "IMG_1.xmp").exists()
    assert sorted(read_image_context(img).existing_keywords.subject) == ["Heron", "Lake"]


def test_a_raw_keeps_its_own_sidecar_beside_a_shared_one(tmp_path: Path) -> None:
    """In a RAW+JPEG pair, the JPEG's IMG.xmp must not hide the RAW's own IMG.NEF.xmp."""
    from photo_tagger.metadata.write_plan import existing_sidecar  # noqa: PLC0415

    raw = tmp_path / "IMG_1.NEF"
    raw.write_bytes(b"raw")
    shared = tmp_path / "IMG_1.xmp"
    shared.write_text("jpeg's")
    assert existing_sidecar(raw) == shared
    own = tmp_path / "IMG_1.NEF.xmp"
    own.write_text("darktable's")
    assert existing_sidecar(raw) == own


def test_a_value_exiftool_refuses_is_reported(tmp_path: Path) -> None:
    """ExifTool exits 0 and writes the rest, so a refused value went unnoticed on every run."""
    img = _write_jpeg(tmp_path / "rating.jpg")
    refused: list[str] = []
    handler = logger.add(
        lambda message: refused.append(str(message.record["extra"].get("reason", ""))),
        filter=lambda record: record["message"] == "metadata_value_refused",
    )
    try:
        write_metadata(
            img,
            KeywordSet(),
            title="Ok",
            extra={"XMP-xmp:Rating": "five"},
            backup=False,
            use_sidecar=False,
        )
    finally:
        logger.remove(handler)
    assert any("XMP-xmp:Rating" in reason for reason in refused)


def test_a_refused_write_logs_what_exiftool_said(tmp_path: Path) -> None:
    """The log named only "a non-zero exit status: 1", under a traceback that says no more."""
    photo = tmp_path / "png.jpg"
    Image.new("RGB", (4, 4)).save(photo, format="PNG")
    records: list[Any] = []
    handler = logger.add(
        lambda message: records.append(message.record),
        filter=lambda record: record["message"] == "xmp_write_failed",
    )
    try:
        result = write_metadata(photo, KeywordSet(subject=["Frog"]), use_sidecar=False)
    finally:
        logger.remove(handler)

    assert result == WriteResult.FAILED
    [record] = records
    assert "looks more like a PNG" in record["extra"]["error"]
    assert record["exception"] is None


def test_a_refused_value_fails_the_photo_but_journals_the_write(tmp_path: Path) -> None:
    """Reported as written, the photo was rewritten on every run and never held the value."""
    img = _write_jpeg(tmp_path / "rating.jpg")
    journal = UndoJournal(tmp_path / "run.jsonl")

    ok, written, _ = write_photo(
        img,
        PhotoChanges(title="Ok", extra={"XMP-xmp:Rating": "five"}),
        WritePolicy(backup=True, sidecar_mode="none"),
        journal=journal,
    )

    assert not ok
    assert [target.path for target in written] == [img]  # the title did land, so undo needs it
    assert read_journal(journal.path)


def test_an_empty_title_clears_the_one_on_the_file(tmp_path: Path) -> None:
    """The GUI's way to take an old title away; written once, the file is then unchanged."""
    img = _write_jpeg(tmp_path / "a.jpg")
    assert write_metadata(img, KeywordSet(), title="IMG_0001", backup=False, use_sidecar=False)

    assert write_metadata(img, KeywordSet(), title="", backup=False, use_sidecar=False)

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(img)], ["XMP:Title", "IPTC:ObjectName"])
    assert "XMP:Title" not in tags
    assert "IPTC:ObjectName" not in tags
    again = write_metadata(img, KeywordSet(), title="", backup=False, use_sidecar=False)
    assert again == WriteResult.UNCHANGED


def test_a_minor_warning_is_no_refusal_in_any_case() -> None:
    """ExifTool writes "[Minor]" in some warnings, and the check only knew "[minor]"."""
    from photo_tagger.metadata.exiftool_io import _is_refusal  # noqa: PLC0415 - private helper

    assert not _is_refusal("Warning: [Minor] Bad format for XMP-xmp:Rating")
    assert _is_refusal("Warning: Not a floating point number for XMP-xmp:Rating")


def test_a_strict_read_refuses_a_truncated_sidecar(tmp_path: Path) -> None:
    """
    A damaged sidecar read as a block with no tags, so the photo looked untagged.

    A write in "none" or "both" mode then went ahead as if the sidecar held nothing.
    """
    img = _write_jpeg(tmp_path / "IMG.jpg")
    (tmp_path / "IMG.xmp").write_text(
        '<?xpacket begin=""?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF>',
        encoding="utf-8",
    )
    with pytest.raises(MetadataReadError, match="format error"):
        read_image_context(img, strict=True)


def test_a_strict_read_still_takes_a_healthy_photo_with_no_tags(tmp_path: Path) -> None:
    """A clean photo also comes back as a block with only SourceFile; that is not damage."""
    img = _write_jpeg(tmp_path / "clean.jpg")
    assert read_image_context(img, strict=True).existing_keywords.is_empty()


def _why_unreadable(photo: Path) -> str:
    """Return the reason a read before a write gives for *photo*, which must get no answer."""
    unreadable: dict[Path, str] = {}
    assert read_field_sources([photo], ["XMP:Rights"], unreadable=unreadable) == {}
    return unreadable[photo]


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="mode 0 blocks no read on Windows, nor for root",
)  # cspell:ignore geteuid
def test_a_strict_read_refuses_a_sidecar_it_cannot_open(tmp_path: Path) -> None:
    """ExifTool leaves an unreadable file out of its answer, which looked like no sidecar at all."""
    img = _write_jpeg(tmp_path / "IMG.jpg")
    sidecar = tmp_path / "IMG.xmp"
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-o", str(sidecar), "-XMP-dc:Subject=Heron", str(img))
    sidecar.chmod(0)
    try:
        with pytest.raises(MetadataReadError, match=r"IMG\.xmp"):
            read_image_context(img, strict=True)
        assert "IMG.xmp" in _why_unreadable(img)
    finally:
        sidecar.chmod(0o600)


def test_a_strict_read_refuses_a_sidecar_of_nul_bytes(tmp_path: Path) -> None:
    """ExifTool says only "Invalid XMP" about it, without the words "format error"."""
    img = _write_jpeg(tmp_path / "IMG.jpg")
    (tmp_path / "IMG.xmp").write_bytes(b"\0" * 64)
    with pytest.raises(MetadataReadError, match=r"IMG\.xmp"):
        read_image_context(img, strict=True)
    assert "IMG.xmp" in _why_unreadable(img)


def test_a_strict_field_read_refuses_a_truncated_sidecar(tmp_path: Path) -> None:
    """`set --preserve-copyright` read a damaged sidecar as empty and wrote over the notice."""
    img = _write_jpeg(tmp_path / "IMG.jpg")
    (tmp_path / "IMG.xmp").write_text(
        '<?xpacket begin=""?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF>',
        encoding="utf-8",
    )
    assert "format error" in _why_unreadable(img)


def test_set_writes_the_readable_photos_of_a_batch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One empty file among the photos failed them all, and only the first bad one was named."""
    good = _write_jpeg(tmp_path / "good.jpg")
    for name in ("empty1.jpg", "empty2.jpg"):
        (tmp_path / name).touch()
    command = ["set", "--input", str(tmp_path), "--copyright", "(c) Ada", "--embed-in-photo"]

    untouched = good.read_bytes()
    with pytest.raises(SystemExit) as stopped:
        main_module.app([*command, "--dry-run"])
    assert stopped.value.code == 1
    out = capsys.readouterr()
    assert "(c) Ada" in out.out
    assert good.read_bytes() == untouched
    named = out.err.replace("\n", "")
    assert "empty1.jpg: File is empty" in named
    assert "empty2.jpg: File is empty" in named

    with pytest.raises(SystemExit) as stopped:
        main_module.app(command)
    assert stopped.value.code == 1
    out = capsys.readouterr()
    assert "Wrote 1 of 3 photo(s)" in out.out
    assert "2 failed" in out.err
    preview = out.err.replace("\n", "")
    assert "empty1.jpg: File is empty" in preview
    assert "empty2.jpg: File is empty" in preview
    copyright_specs = [spec for spec in SHOWN_FIELDS if spec.label == "Copyright"]
    [notice], _ = read_fields(good, copyright_specs)
    assert notice.value == "(c) Ada"


def test_a_dry_run_into_both_files_shows_the_notice_that_the_sidecar_gets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The photo's own notice hid it, though catalogs read the sidecar first."""
    img = _write_jpeg(tmp_path / "IMG.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-o", str(tmp_path / "IMG.xmp"), "-XMP-dc:Creator=Grace", str(img))

    main_module.app(
        [
            *("set", "--input", str(img), "--sidecar-mode", "both", "--dry-run"),
            *("--artist", "Ada", "--copyright", "(c) {artist}"),
        ],
        result_action="return_value",
    )

    rows = [" ".join(re.findall(r"[^│\s]+", row)) for row in capsys.readouterr().out.splitlines()]
    assert "XMP-dc:Rights-x-default (c) Grace" in rows
    # Only the photo gets these: a sidecar holds no EXIF, and it keeps its own creator.
    assert "EXIF:Copyright (c) Ada" in rows
    assert "XMP-dc:Creator Ada" in rows


def test_a_strict_read_refuses_a_photo_that_is_gone(tmp_path: Path) -> None:
    """Empty data for a vanished file looked like a photo with nothing on it."""
    with pytest.raises(MetadataReadError, match="gone"):
        read_image_context(tmp_path / "gone.jpg", strict=True)


def test_a_strict_read_refuses_a_gone_photo_whose_sidecar_stayed(tmp_path: Path) -> None:
    """The sidecar alone answered, and its tags passed for the whole photo's context."""
    (tmp_path / "IMG.xmp").write_text("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>", encoding="utf-8")

    with pytest.raises(MetadataReadError, match="gone"):
        read_image_context(tmp_path / "IMG.cr3", strict=True)


def test_a_pair_saved_in_parallel_is_undone_without_a_stray_backup(tmp_path: Path) -> None:
    """
    Two photos sharing one new sidecar, saved by two workers, then undone.

    Planned before the lock, both saw no sidecar and no backup, and the backup the second write made
    was recorded as part of a new file. Undo deleted the sidecar and left the backup behind.
    """
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    for attempt in range(5):
        folder = tmp_path / str(attempt)
        folder.mkdir()
        photos = [_write_jpeg(folder / "IMG.jpg"), _write_jpeg(folder / "IMG.jpeg")]
        journal = UndoJournal(folder / "run.jsonl")

        def save(photo: Path, journal: UndoJournal = journal) -> bool:
            with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
                ok, *_ = write_photo(
                    photo,
                    PhotoChanges(keywords=KeywordSet(subject=[photo.suffix.lstrip(".")])),
                    WritePolicy(backup=True, sidecar_mode="all"),
                    et=et,
                    journal=journal,
                )
            return ok

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert all(pool.map(save, photos))
        undo_run(read_journal(journal.path))

        assert not (folder / "IMG.xmp").exists()
        assert not (folder / ("IMG.xmp" + BACKUP_SUFFIX)).exists()


def _raw_with_xmp(path: Path, **tags: str) -> Path:
    """Make a stand-in RAW (a JPEG under a RAW extension) that carries *tags* in its own XMP."""
    jpeg = _write_jpeg(path.with_suffix(".jpg"))
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags([str(jpeg)], tags, params=["-overwrite_original"])
    jpeg.rename(path)
    return path


def test_a_new_raw_sidecar_starts_with_the_raw_s_own_xmp(tmp_path: Path) -> None:
    """Lightroom reads a RAW's metadata from its sidecar, so a bare one hid the camera's rating."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-xmp:Rating": "4"})

    ok, *_ = write_photo(
        raw,
        PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
        WritePolicy(backup=True, sidecar_mode="all"),
    )

    assert ok
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:Rating", "XMP:Subject"])
    assert tags["XMP:Rating"] == 4  # noqa: PLR2004 - the rating the RAW carried
    assert tags["XMP:Subject"] == "Heron"
    assert not (tmp_path / ("IMG.xmp" + BACKUP_SUFFIX)).exists()


def test_a_failed_write_deletes_the_sidecar_it_started(tmp_path: Path) -> None:
    """Left behind, the copy of the RAW's XMP would pass for a sidecar that somebody made."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-xmp:Rating": "4"})
    sidecar = tmp_path / "IMG.xmp"

    def fail(*_args: object) -> list[str]:
        assert b"Rating" in sidecar.read_bytes()  # the write had started it from the RAW
        raise OSError(28, "No space left on device")

    with patch("photo_tagger.metadata.write.apply_tags", side_effect=fail) as apply:
        saved = write_photo(raw, PhotoChanges(title="Heron"), WritePolicy(sidecar_mode="all"))

    assert saved[:2] == (False, [])
    apply.assert_called_once()
    assert list(tmp_path.iterdir()) == [raw]


@pytest.mark.parametrize("backup", [True, False])
def test_a_failed_write_keeps_the_sidecar_that_was_there(tmp_path: Path, *, backup: bool) -> None:
    """It holds the user's own edits, so only a sidecar that the write itself made may go."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-xmp:Rating": "4"})
    assert write_metadata(raw, KeywordSet(subject=["Heron"]), backup=False)
    sidecar = tmp_path / "IMG.xmp"
    before = sidecar.read_bytes()

    with patch(
        "photo_tagger.metadata.write.apply_tags",
        side_effect=OSError(28, "No space left on device"),
    ) as apply:
        saved = write_photo(
            raw,
            PhotoChanges(title="Heron"),
            WritePolicy(sidecar_mode="all", backup=backup),
        )

    assert saved[:2] == (False, [])
    apply.assert_called_once()
    assert sidecar.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [raw, sidecar]


def test_a_jpeg_that_makes_the_shared_sidecar_starts_it_from_the_raw(tmp_path: Path) -> None:
    """NEF sorts after JPG: the JPEG made IMG.xmp first, and the RAW's rating never got in."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-xmp:Rating": "4"})
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")

    ok, *_ = write_photo(
        jpeg,
        PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
        WritePolicy(backup=False, sidecar_mode="all", seed_raws={jpeg: raw}),
    )

    assert ok
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:Rating", "XMP:Subject"])
    assert tags["XMP:Rating"] == 4  # noqa: PLR2004 - the rating the RAW carried
    assert tags["XMP:Subject"] == "Heron"


@pytest.mark.parametrize("first", ["IMG.JPG", "IMG.orf"])
def test_a_pair_keeps_the_raw_s_keywords_and_title_in_either_order(
    tmp_path: Path,
    first: str,
) -> None:
    """A JPEG written first replaced both in the shared sidecar, which catalogs read first."""
    taken = {"EXIF:DateTimeOriginal": "2024:05:04 03:02:01"}  # what makes the two one shot
    raw = _raw_with_xmp(
        tmp_path / "IMG.orf",
        **taken,
        **{
            "XMP-dc:Subject": "Anna",
            "XMP-lr:HierarchicalSubject": "People|Anna",
            "XMP-dc:Title": "My own title",
        },
    )
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags([str(jpeg)], taken, params=["-overwrite_original"])
    inputs = sorted([raw, jpeg], key=lambda path: path.name != first)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(
            cli_run,
            "create_agent",
            side_effect=fake_agent_factory(
                title="AI title",
                description="AI description",
                keywords=("Bird",),
            ),
        ),
        contextlib.suppress(SystemExit),
    ):
        main_module.app([*(f"--input={path}" for path in inputs), "--preserve-title"])

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:all"])
    assert set(tags["XMP:Subject"]) == {"Anna", "Bird"}
    assert tags["XMP:HierarchicalSubject"] == "People|Anna"
    assert tags["XMP:Title"] == "My own title"
    assert tags["XMP:Description"] == "AI description"


@pytest.mark.parametrize("first", ["IMG.JPG", "IMG.orf"])
def test_a_title_in_the_iptc_of_the_raw_keeps_the_jpeg_s_out_of_their_sidecar(
    tmp_path: Path,
    first: str,
) -> None:
    """The RAW's save leaves its title where it is, so the sidecar looked free to the JPEG."""
    pair = _one_shot(tmp_path, **{"IPTC:ObjectName": "My own title"})
    inputs = sorted(pair, key=lambda path: path.name != first)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=fake_agent_factory(title="AI title")),
        contextlib.suppress(SystemExit),
    ):
        main_module.app([*(f"--input={path}" for path in inputs), "--preserve-title"])

    assert (tmp_path / "IMG.xmp").exists()
    assert read_caption(tmp_path / "IMG.orf")[0] == "My own title"


def _one_shot(folder: Path, **raw_tags: str) -> tuple[Path, Path]:
    """Make a RAW with *raw_tags* and its JPEG, one shot by their capture time."""
    taken = {"EXIF:DateTimeOriginal": "2024:05:04 03:02:01"}
    raw = _raw_with_xmp(folder / "IMG.orf", **taken, **raw_tags)
    jpeg = _write_jpeg(folder / "IMG.JPG")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags([str(jpeg)], taken, params=["-overwrite_original"])
    return raw, jpeg


@pytest.mark.parametrize("command", ["tag", "tag in shoots", "tag with workers", "set", "window"])
@pytest.mark.parametrize("first", ["IMG.JPG", "IMG.orf"])
def test_a_pair_keeps_the_raw_s_notice_and_creator_in_either_order(
    tmp_path: Path,
    first: str,
    command: str,
) -> None:
    """The JPEG knew only its own credit, and put the user's over the RAW's in their sidecar."""
    pair = _one_shot(
        tmp_path,
        **{"XMP-dc:Rights": "(c) Grace", "XMP-dc:Creator": "Grace", "XMP-xmp:Rating": "4"},
    )

    _credit(command, *sorted(pair, key=lambda path: path.name != first))

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:all"])
    assert (tags["XMP:Rights"], tags["XMP:Creator"]) == ("(c) Grace", "Grace")
    assert tags["XMP:Rating"] == 4  # noqa: PLR2004 - the rating the RAW carried
    assert tags["XMP:WebStatement"] == "https://example.com"  # --set is always written


@pytest.mark.parametrize("command", ["tag", "set", "window"])
@pytest.mark.parametrize("name", ["IMG.jpg", "img.jpg", "IMG.webp"])
def test_a_photo_saved_alone_hides_nothing_of_its_raw(
    tmp_path: Path,
    command: str,
    name: str,
) -> None:
    """A run without the RAW made their sidecar with none of the RAW's own metadata."""
    _raw_with_xmp(
        tmp_path / "IMG.orf",
        **{"XMP-dc:Subject": "Anna", "XMP-dc:Rights": "(c) Grace", "XMP-xmp:Rating": "4"},
    )
    photo = _write_photo_file(tmp_path / name)
    if not (tmp_path / name.replace("img", "IMG")).exists():
        pytest.skip("this disk keeps the sidecars of IMG and img apart")

    _credit(command, photo)

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:all"])
    assert "Anna" in tags["XMP:Subject"]
    assert (tags["XMP:Rights"], tags["XMP:Rating"]) == ("(c) Grace", 4)
    assert tags["XMP:WebStatement"] == "https://example.com"


def test_a_dry_run_shows_no_credit_that_the_raw_keeps_out_of_the_shared_sidecar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The preview listed the user's notice for the JPEG, and the real run then wrote none."""
    pair = _one_shot(tmp_path, **{"XMP-dc:Rights": "(c) Grace"})
    inputs = [f"--input={path}" for path in pair]
    command = ["set", *inputs, "--copyright=(c) Ada", "--sidecar-mode=all"]

    main_module.app([*command, "--dry-run"], result_action="return_value")
    assert "(c) Ada" not in capsys.readouterr().out

    main_module.app(command, result_action="return_value")
    out = " ".join(capsys.readouterr().out.split())
    assert "Wrote 0 of 2 photo(s)" in out
    assert "2 photo(s) already carried everything asked for, and kept it" in out


def test_a_tag_dry_run_shows_no_credit_that_the_raw_keeps(tmp_path: Path) -> None:
    """As for ``set``: what the preview lists is what the run writes."""
    pair = _one_shot(tmp_path, **{"XMP-dc:Rights": "(c) Grace"})
    previews: list[object] = []
    sink = logger.add(lambda line: previews.append(line.record["extra"].get("extra_tags")))
    try:
        with (
            patch.object(cli_run, "setup_logging"),
            patch.object(cli_run, "create_agent", side_effect=fake_agent_factory(title="AI title")),
            contextlib.suppress(SystemExit),
        ):
            main_module.app(
                [*(f"--input={path}" for path in pair), "--copyright=(c) Ada", "--dry-run"],
            )
    finally:
        logger.remove(sink)

    assert [tags for tags in previews if tags is not None] == [{}, {}]


@pytest.mark.parametrize("first", ["IMG.JPG", "IMG.orf"])
def test_a_pair_s_new_notice_names_the_creator_of_the_raw_in_either_order(
    tmp_path: Path,
    first: str,
) -> None:
    """The RAW's EXIF names its creator, which no sidecar copies: the JPEG has to look for it."""
    pair = _one_shot(tmp_path, **{"EXIF:Artist": "Grace"})

    _credit("tag", *sorted(pair, key=lambda path: path.name != first))

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:all"])
    assert tags["XMP:Rights"] == "(c) Grace"
    assert "XMP:Creator" not in tags


def test_a_jpeg_whose_raw_keeps_its_whole_credit_is_saved_without_a_write(tmp_path: Path) -> None:
    """Nothing is left to write, which is no failure, and no sidecar that no journal lists."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-dc:Rights": "(c) Grace"})
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")

    saved = write_photo(
        jpeg,
        PhotoChanges(extra={TAG_XMP_RIGHTS: "(c) Ada"}),
        WritePolicy(
            sidecar_mode="all",
            seed_raws={jpeg: raw},
            extra_fields=ExtraFields(notice="(c) Ada"),
        ),
    )

    assert saved[:2] == (True, [])
    assert not (tmp_path / "IMG.xmp").exists()


@pytest.mark.parametrize(
    ("fields", "raw_tags"),
    [
        (
            # The sidecar has a creator already, so it and the JPEG are not asked for the same.
            ExtraFields(artist="Ada", notice="(c) Ada"),
            {"XMP-dc:Creator": "Grace", "XMP-dc:Rights": "(c) Grace"},
        ),
        # What is left for the sidecar is a tag that no sidecar holds.
        (ExtraFields(artist="Ada", tags={"EXIF:UserComment": "x"}), {"XMP-dc:Creator": "Grace"}),
    ],
    ids=["other tags for each file", "an EXIF tag left"],
)
def test_a_jpeg_saves_into_itself_and_leaves_the_sidecar_to_the_credit_of_its_raw(
    tmp_path: Path,
    fields: ExtraFields,
    raw_tags: dict[str, str],
) -> None:
    """Under "both", a sidecar that had nothing to get counted as a failed save of the JPEG."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **raw_tags)
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")
    if fields.notice:
        with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
            et.execute("-XMP-dc:Creator=Grace", str(tmp_path / "IMG.xmp"))
    policy = WritePolicy(sidecar_mode="both", seed_raws={jpeg: raw}, extra_fields=fields)
    sources = read_field_sources([jpeg], fields.source_tags)[jpeg]
    changes = changes_per_file(
        plan_writes(jpeg, "both"),
        lambda target: PhotoChanges(extra=sources.resolve(fields, target)),
    )

    saved, written, _ = write_photo(jpeg, changes, policy)

    assert saved
    assert [target.path for target in written] == [jpeg]


def test_a_jpeg_puts_no_credit_in_the_sidecar_of_a_raw_that_cannot_be_read(tmp_path: Path) -> None:
    """The RAW may hold a notice that the read did not show, so its own save has to decide."""
    raw = tmp_path / "IMG.orf"
    raw.touch()  # an upload that was cut short, say
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")
    fields = ExtraFields(notice="(c) Ada", tags={"XMP-xmpRights:WebStatement": "https://a.example"})

    saved, *_ = write_photo(
        jpeg,
        PhotoChanges(title="Heron", extra=fields.resolve({})),
        WritePolicy(sidecar_mode="all", seed_raws={jpeg: raw}, extra_fields=fields),
    )

    assert saved
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:all"])
    assert "XMP:Rights" not in tags
    assert (tags["XMP:Title"], tags["XMP:WebStatement"]) == ("Heron", "https://a.example")


def _credit(command: str, *photos: Path) -> None:
    """Put a name, a notice, and a ``--set`` tag on *photos*, in this order, with *command*."""
    if command == "window":
        _credit_in_window(*photos)
        return
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=fake_agent_factory(title="AI title")),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(
            [
                *(["set"] if command == "set" else []),
                *(f"--input={path}" for path in photos),
                "--artist=Ada",
                "--copyright=(c) {artist}",
                "--set=XMP-xmpRights:WebStatement=https://example.com",
                *(["--session-gap=30"] if command == "tag in shoots" else []),
                *(["--workers=2"] if command == "tag with workers" else []),
            ],
        )


def _credit_in_window(*photos: Path) -> None:
    """Do as :func:`_credit` through the save of the window, which reads both photos first."""
    fields = ExtraFields(
        artist="Ada",
        notice="(c) {artist}",
        tags={"XMP-xmpRights:WebStatement": "https://example.com"},
    )
    options = SaveOptions(extra_fields=fields)
    sources = read_field_sources(photos, fields.source_tags)
    for photo in photos:
        changes = save_changes(build_save_job(PhotoItem(path=photo), options), options, sources)
        assert write_save_job(photo, changes, options, seed_raws=raws_by_photo(photos)).saved


def _notice_and_title(path: Path) -> tuple[str | None, str | None]:
    """Return the XMP rights and title that *path* itself holds."""
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(path)], ["XMP-dc:Rights", "XMP-dc:Title"])
    return tags.get("XMP:Rights"), tags.get("XMP:Title")


_STAMP_BOTH = ("--sidecar-mode=both", "--artist=Ada", "--copyright=(c) {year} {artist}")


def _tag_both(*photos: Path) -> None:
    """Run ``tag`` on *photos* into the photo and its sidecar, keeping each notice and title."""
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=fake_agent_factory(title="AI title")),
        contextlib.suppress(SystemExit),
    ):
        main_module.app([*(f"--input={path}" for path in photos), *_STAMP_BOTH, "--preserve-title"])


@pytest.mark.parametrize("first", ["IMG.jpg", "IMG.dng"])
def test_both_files_of_a_pair_get_the_notice_and_the_title(tmp_path: Path, first: str) -> None:
    """The first file's notice in the shared sidecar passed for one on the second file."""
    photos = [_write_jpeg(tmp_path / "IMG.jpg"), tmp_path / "IMG.dng"]
    Image.new("RGB", (4, 4)).save(photos[1], format="TIFF")  # as a DNG is, to ExifTool
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            [str(path) for path in photos],
            {"EXIF:DateTimeOriginal": "2024:05:04 03:02:01"},
            params=["-overwrite_original"],
        )

    _tag_both(*sorted(photos, key=lambda path: path.name != first))

    for path in (*photos, tmp_path / "IMG.xmp"):
        assert _notice_and_title(path) == ("(c) 2024 Ada", "AI title"), path.name


@pytest.mark.parametrize("command", ["tag", "set"])
def test_mode_both_stamps_a_photo_whose_notice_is_only_in_its_sidecar(
    tmp_path: Path,
    command: str,
) -> None:
    """The photo is the file people share, and it went out with no credit; the sidecar keeps its."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    assert write_metadata(
        photo,
        KeywordSet(),
        title="My own title",
        extra={TAG_XMP_RIGHTS: "(c) 2011 Grace"},
    )

    if command == "tag":
        _tag_both(photo)
        in_photo = ("(c) Ada", "AI title")
    else:
        with contextlib.suppress(SystemExit):
            main_module.app(["set", f"--input={photo}", *_STAMP_BOTH])
        in_photo = ("(c) Ada", None)

    assert _notice_and_title(photo) == in_photo
    assert _notice_and_title(tmp_path / "IMG.xmp") == ("(c) 2011 Grace", "My own title")


def test_a_photo_keeps_the_title_its_partner_put_in_the_sidecar_since_the_read(
    tmp_path: Path,
) -> None:
    """In shoot mode both photos are read before the first write, so the read shows no title."""
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")
    assert write_metadata(tmp_path / "IMG.orf", KeywordSet(subject=["Bird"]), title="My own title")

    saved, *_ = write_photo(
        jpeg,
        PhotoChanges(title="AI title", description="AI description"),
        WritePolicy(sidecar_mode="all", keep_title=True),
    )

    assert saved
    assert read_caption(jpeg) == ("My own title", "AI description")


def test_a_jpeg_with_nothing_to_add_leaves_no_seeded_sidecar(tmp_path: Path) -> None:
    """No write, no file: a sidecar that no journal lists would stay behind after an undo."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-dc:Title": "My own title"})
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")

    saved = write_photo(
        jpeg,
        PhotoChanges(title="AI title"),
        WritePolicy(
            sidecar_mode="all",
            keep_title=True,
            seed_raws={jpeg: raw},
        ),
    )

    assert saved[:2] == (True, [])
    assert not (tmp_path / "IMG.xmp").exists()


def test_a_title_that_only_the_raw_holds_is_not_reported_as_the_jpeg_s(tmp_path: Path) -> None:
    """No sidecar was made, so the window must not show the RAW's title on the JPEG."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-dc:Title": "My own title"})
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")

    outcome = write_photo(
        jpeg,
        PhotoChanges(title="AI title"),
        WritePolicy(sidecar_mode="all", keep_title=True, seed_raws={jpeg: raw}),
    )

    assert outcome == (True, [], PhotoChanges())
    assert not (tmp_path / "IMG.xmp").exists()


def test_a_jpeg_saves_without_the_raw_that_was_deleted_since_the_scan(tmp_path: Path) -> None:
    """Nobody is left whose keywords the new sidecar could hide, so the save must go on."""
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")

    saved, *_ = write_photo(
        jpeg,
        PhotoChanges(title="AI title"),
        WritePolicy(sidecar_mode="all", keep_title=True, seed_raws={jpeg: tmp_path / "IMG.orf"}),
    )

    assert saved
    assert read_caption(jpeg)[0] == "AI title"


def test_a_jpeg_does_not_seed_from_a_raw_with_a_sidecar_of_its_own(tmp_path: Path) -> None:
    """A RAW with IMG.orf.xmp (digiKam's name) does not read IMG.xmp, so it is not its sidecar."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-xmp:Rating": "4"})
    (tmp_path / "IMG.orf.xmp").write_bytes(b"")
    jpeg = _write_jpeg(tmp_path / "IMG.JPG")

    ok, *_ = write_photo(
        jpeg,
        PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
        WritePolicy(backup=False, sidecar_mode="all", seed_raws={jpeg: raw}),
    )

    assert ok
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:Rating"])
    assert "XMP:Rating" not in tags


def test_a_seeded_sidecar_brings_no_old_keyword_back_under_an_overwrite(tmp_path: Path) -> None:
    """The RAW's own keywords are copied in first; an overwrite must still replace them."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-dc:Subject": "Old"})

    ok, *_ = write_photo(
        raw,
        PhotoChanges(keywords=KeywordSet(subject=["New"], replace=True)),
        WritePolicy(backup=False, sidecar_mode="all"),
    )

    assert ok
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:Subject"])
    assert tags["XMP:Subject"] == "New"


def test_a_replaced_set_in_the_sidecar_stays_replaced_on_the_next_read(tmp_path: Path) -> None:
    """The photo's own keywords came back beside the set saved to its sidecar to replace them."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-dc:Subject": "Old"})
    ok, *_ = write_photo(
        raw,
        PhotoChanges(keywords=KeywordSet(subject=["New"], replace=True)),
        WritePolicy(backup=False, sidecar_mode="all"),
    )
    assert ok

    assert read_image_context(raw).existing_keywords.subject == ["New"]


def test_a_seeded_sidecar_leaves_other_programs_keyword_lists_behind(tmp_path: Path) -> None:
    """Copied over, digiKam's list kept the old keywords beside the set the write put there."""
    raw = _raw_with_xmp(
        tmp_path / "IMG.orf",
        **{"XMP-digiKam:TagsList": "Old", "XMP-xmp:Rating": "4"},
    )

    ok, *_ = write_photo(
        raw,
        PhotoChanges(keywords=KeywordSet(subject=["New"], replace=True)),
        WritePolicy(backup=False, sidecar_mode="all"),
    )

    assert ok
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "IMG.xmp")], ["XMP:TagsList", "XMP:Rating"])
    assert "XMP:TagsList" not in tags
    assert tags["XMP:Rating"] == 4  # noqa: PLR2004 - the rest of the RAW's XMP still comes along


def test_a_percent_in_a_raw_s_name_seeds_its_own_sidecar(tmp_path: Path) -> None:
    """ExifTool read %o in an output name as a code, and wrote the copy to another file."""
    raw = _raw_with_xmp(tmp_path / "sale_50%off.orf", **{"XMP-xmp:Rating": "4"})

    ok, *_ = write_photo(
        raw,
        PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
        WritePolicy(sidecar_mode="all"),
    )

    assert ok
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "sale_50%off.orf",
        "sale_50%off.xmp",
    ]
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_tags([str(tmp_path / "sale_50%off.xmp")], ["XMP:Rating"])
    assert tags["XMP:Rating"] == 4  # noqa: PLR2004 - the rating the RAW carried


def test_a_raw_without_xmp_starts_a_plain_sidecar_without_a_warning(tmp_path: Path) -> None:
    """Most RAWs carry no XMP; that logged a warning for every one of them."""
    raw = _write_jpeg(tmp_path / "IMG.jpg").rename(tmp_path / "IMG.orf")
    warnings: list[str] = []
    handler = logger.add(
        lambda message: warnings.append(message.record["message"]),
        level="WARNING",
    )
    try:
        ok, *_ = write_photo(
            raw,
            PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
            WritePolicy(sidecar_mode="all"),
        )
    finally:
        logger.remove(handler)

    assert ok
    assert "raw_xmp_not_copied" not in warnings
    assert (tmp_path / "IMG.xmp").exists()


def test_a_sidecar_seed_that_fails_halfway_leaves_no_partial_file(tmp_path: Path) -> None:
    """A full disk left a truncated sidecar that the write then took for a good start."""
    from photo_tagger.metadata import write as write_module  # noqa: PLC0415 - private helper

    class _Helper:
        def execute(self, *_params: str, raw_bytes: bool = False) -> bytes:
            assert raw_bytes
            return b"<x:xmpmeta/>"

    class _FullDiskPath(Path):
        """A path whose file takes three bytes and then runs out of space."""

        def open(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors Path.open
            handle = super().open(*args, **kwargs)
            real_write = handle.write

            def write(data: bytes) -> int:
                real_write(data[:3])
                raise OSError(28, "No space left on device")

            handle.write = write
            return handle

    sidecar = _FullDiskPath(tmp_path / "IMG.xmp")

    seeded = write_module._seed_sidecar_from_raw(_Helper(), tmp_path / "IMG.orf", sidecar)  # type: ignore[arg-type, ty:invalid-argument-type]  # noqa: SLF001

    assert not seeded
    assert not sidecar.exists()


def test_a_video_sidecar_is_seeded_from_the_video(tmp_path: Path) -> None:
    """A video is no RAW, but its new sidecar starts from its embedded XMP all the same."""
    from photo_tagger.metadata import write as write_module  # noqa: PLC0415 - private helper

    clip = tmp_path / "clip.MOV"

    seed = write_module.seed_source(clip, tmp_path / "clip.xmp", None)

    assert seed == clip


def _save_and_undo(photos: list[Path], journal_path: Path, *, sidecar_mode: SidecarMode) -> None:
    """Write a keyword to each of *photos* with a backup, as a run does, then undo that run."""
    journal = UndoJournal(journal_path)
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        for photo in photos:
            ok, *_ = write_photo(
                photo,
                PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
                WritePolicy(backup=True, sidecar_mode=sidecar_mode),
                et=et,
                journal=journal,
            )
            assert ok
    results = undo_run(read_journal(journal.path))
    assert results
    assert all(result.action in {RESTORED, DELETED} for result in results)


def test_an_undone_embedded_write_gives_back_the_photo_byte_for_byte(tmp_path: Path) -> None:
    """The fakes only checked which files undo touched, never what it put back."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    original = photo.read_bytes()

    _save_and_undo([photo], tmp_path / "run.jsonl", sidecar_mode="none")

    assert photo.read_bytes() == original
    assert not (tmp_path / ("IMG.jpg" + BACKUP_SUFFIX)).exists()


def test_an_undone_new_sidecar_is_gone_and_the_photo_untouched(tmp_path: Path) -> None:
    """A sidecar the run made did not exist before it, so undo deletes it."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    original = photo.read_bytes()

    _save_and_undo([photo], tmp_path / "run.jsonl", sidecar_mode="all")

    assert not (tmp_path / "IMG.xmp").exists()
    assert photo.read_bytes() == original


def test_an_undone_write_into_a_sidecar_gives_back_its_old_bytes(tmp_path: Path) -> None:
    """A sidecar that was there before the run comes back exactly as it was."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    sidecar = tmp_path / "IMG.xmp"
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-tagsFromFile", str(photo), "-XMP-dc:Title=Kept", "-o", str(sidecar))
    before = sidecar.read_bytes()

    _save_and_undo([photo], tmp_path / "run.jsonl", sidecar_mode="all")

    assert sidecar.read_bytes() == before


def test_an_undone_pair_gives_back_the_sidecar_they_share(tmp_path: Path) -> None:
    """A RAW and its JPEG write one sidecar twice; undo puts back what was there before both."""
    raw = _raw_with_xmp(tmp_path / "IMG.orf", **{"XMP-xmp:Rating": "3"})
    jpeg = _write_jpeg(tmp_path / "IMG.jpg")
    sidecar = tmp_path / "IMG.xmp"
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-tagsFromFile", str(raw), "-XMP-dc:Title=Kept", "-o", str(sidecar))
    before = sidecar.read_bytes()
    jpeg_before = jpeg.read_bytes()

    _save_and_undo([raw, jpeg], tmp_path / "run.jsonl", sidecar_mode="all")

    assert sidecar.read_bytes() == before
    assert jpeg.read_bytes() == jpeg_before


def _flat_tags(path: Path) -> dict[str, object]:
    """Every tag ExifTool reads from *path* alone, keyed group:name."""
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        [tags] = et.get_metadata([str(path)])
    return dict(tags)


def test_a_set_tag_without_its_namespace_wins_over_the_credit(tmp_path: Path) -> None:
    """--copyright won over XMP:Rights, and Creator ended up with both names."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    fields = ExtraFields(
        artist="Bob",
        notice="(c) Bob",
        tags={"XMP:Rights": "Mine", "Creator": "Ada"},
    )
    extra = fields.resolve({})
    results = [
        write_metadata(photo, KeywordSet(), extra=extra, backup=False, use_sidecar=False)
        for _ in range(2)
    ]

    found = _flat_tags(photo)
    assert (found["XMP:Rights"], found["XMP:Creator"]) == ("Mine", "Ada")
    # A tag with no group cannot be looked up in a read, so each save writes it.
    assert results == [WriteResult.WRITTEN, WriteResult.WRITTEN]


@pytest.mark.parametrize("tag", ["XMP:Rights", "XMP:XMP-dc:Rights"])
def test_a_set_tag_that_won_over_the_credit_is_written_once(tmp_path: Path, tag: str) -> None:
    """With both values sent, they fought and each save wrote the file again."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    extra = ExtraFields(notice="(c) Bob", tags={tag: "Mine"}).resolve({})
    results = [
        write_metadata(photo, KeywordSet(), extra=extra, backup=False, use_sidecar=False)
        for _ in range(2)
    ]

    assert results == [WriteResult.WRITTEN, WriteResult.UNCHANGED]
    assert _flat_tags(photo)["XMP:Rights"] == "Mine"


def test_a_control_character_does_not_rewrite_the_file_on_every_save(tmp_path: Path) -> None:
    """ExifTool stores a dot for it, so the value never read back as it was sent."""
    photo = _write_jpeg(tmp_path / "IMG.jpg")
    results = [
        write_metadata(
            photo,
            KeywordSet(subject=["Her\x01on"]),
            title="Grey\x0b heron",
            description="One\x00 two",
            backup=False,
            use_sidecar=False,
        )
        for _ in range(2)
    ]

    assert results == [WriteResult.WRITTEN, WriteResult.UNCHANGED]
    found = _flat_tags(photo)
    assert (found["XMP:Title"], found["XMP:Subject"]) == ("Grey heron", "Heron")
    assert found["EXIF:ImageDescription"] == "One two"


def test_set_writes_the_tags_it_names_and_leaves_every_other_alone(tmp_path: Path) -> None:
    """`photo-tagger set` with the real tool: only the named tags and the save's own stamp move."""
    from photo_tagger.cli import app as cli_app  # noqa: PLC0415 - the CLI only for this test

    photo = _write_jpeg(tmp_path / "IMG.jpg")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.set_tags(
            [str(photo)],
            # A camera's EXIF block too: made from nothing, ExifTool adds its required tags.
            {
                "EXIF:Make": "Camera",
                "XMP-dc:Title": "Kept",
                "XMP-xmp:Rating": "2",
                "XMP-dc:Subject": "Heron",
            },
            params=["-overwrite_original"],
        )
    before = _flat_tags(photo)

    with contextlib.suppress(SystemExit):
        cli_app.app(
            [
                "set",
                "--input",
                str(photo),
                "--embed-in-photo",
                "--no-undo-log",
                "--set",
                "XMP-xmpRights:WebStatement=https://example.com/terms",
            ],
        )

    after = _flat_tags(photo)
    assert after["XMP:WebStatement"] == "https://example.com/terms"
    moved = {
        key
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key) and not key.startswith(("File:", "SourceFile"))
    }
    # The save names photo-tagger in the file (ProcessingSoftware, an xmpMM:History event), as
    # every save does; nothing else may change.
    assert moved <= {
        "XMP:WebStatement",
        "EXIF:ProcessingSoftware",
        "XMP:HistoryAction",
        "XMP:HistorySoftwareAgent",
        "XMP:HistoryWhen",
        "XMP:HistoryChanged",
        "XMP:XMPToolkit",
        "EXIF:ModifyDate",
    }, moved


_VIDEO_DATA = Path(__file__).parent / "data" / "video"
# The rating make_video_fixtures.py embeds in embedded_xmp.mp4.
_EMBEDDED_RATING = 3


def _write_video(source: str, folder: Path) -> tuple[Path, bytes]:
    """Copy a fixture clip to *folder*, write a keyword to it, and give back its old bytes."""
    clip = Path(shutil.copy2(_VIDEO_DATA / source, folder / source))
    original = clip.read_bytes()
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        ok, *_ = write_photo(
            clip,
            PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
            WritePolicy(sidecar_mode="none"),
            et=et,
        )
    assert ok
    return clip, original


def test_a_video_is_tagged_through_a_sidecar_and_never_written_into(tmp_path: Path) -> None:
    """Even under "none", the clip keeps its bytes; its sidecar starts from its embedded XMP."""
    clip, original = _write_video("embedded_xmp.mp4", tmp_path)

    sidecar = tmp_path / "embedded_xmp.mp4.xmp"
    assert clip.read_bytes() == original
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(files=[str(sidecar)], tags=["XMP:Subject", "XMP:Rating"])[0]
    assert block["XMP:Rating"] == _EMBEDDED_RATING
    assert "Heron" in block["XMP:Subject"]


def test_a_video_sidecar_carries_no_tags_converted_from_quicktime(tmp_path: Path) -> None:
    """Only the clip's own XMP seeds the sidecar, so its QuickTime tags stay where they are."""
    _write_video("context.mp4", tmp_path)

    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        block = et.get_tags(files=[str(tmp_path / "context.mp4.xmp")], tags=["XMP:all"])[0]
    names = [name.lower() for name in block]
    assert not [name for name in names if "gps" in name or "tiff" in name or "xmpdm" in name]


def test_an_undone_video_write_deletes_the_sidecar_it_made(tmp_path: Path) -> None:
    """The run made the sidecar, and undo takes it away again; the clip was never touched."""
    clip = Path(shutil.copy2(_VIDEO_DATA / "landscape.mp4", tmp_path / "landscape.mp4"))
    original = clip.read_bytes()

    _save_and_undo([clip], tmp_path / "run.jsonl", sidecar_mode="none")

    assert clip.read_bytes() == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["landscape.mp4", "run.jsonl"]


def test_an_undone_write_into_a_lone_stem_sidecar_gives_back_its_old_bytes(tmp_path: Path) -> None:
    """clip.xmp from another program is the clip's; undo restores it, and its backup is no media."""
    clip = Path(shutil.copy2(_VIDEO_DATA / "landscape.mp4", tmp_path / "clip.mp4"))
    sidecar = tmp_path / "clip.xmp"
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        et.execute("-o", str(sidecar), "-XMP-dc:Subject=Pier", str(clip))
    before = sidecar.read_bytes()
    journal = UndoJournal(tmp_path / "run.jsonl")
    with ExifToolHelper() as et:  # type: ignore[no-untyped-call]
        for _ in range(2):
            ok, *_ = write_photo(
                clip,
                PhotoChanges(keywords=KeywordSet(subject=["Heron"])),
                WritePolicy(backup=True, sidecar_mode="all"),
                et=et,
                journal=journal,
            )
            assert ok
    assert not (tmp_path / "clip.mp4.xmp").exists()

    undo_run(read_journal(journal.path))

    assert sidecar.read_bytes() == before
