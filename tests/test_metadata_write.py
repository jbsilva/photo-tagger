"""Tests for the write of one photo: what changes, the backups, and the errors."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from exiftool.exceptions import ExifToolExecuteError
from metadata_helpers import _POSIX_NAMES_ONLY, _fake_helper, _jpeg_file

from photo_tagger.config import TAG_EXIF_IMAGE_DESCRIPTION
from photo_tagger.metadata import (
    SOFTWARE_AGENT,
    TAG_EXIF_PROCESSING_SOFTWARE,
    PhotoChanges,
    WritePolicy,
    WriteResult,
    plan_photo_write,
    write_photo,
)
from photo_tagger.metadata.exiftool_io import ExifToolStoppedError
from photo_tagger.metadata.undo import NO_BACKUP, UndoJournal, read_journal, undo_run
from photo_tagger.metadata.write import write_metadata
from photo_tagger.models import KeywordSet


def test_write_photo_follows_an_override(tmp_path: Path) -> None:
    """The override reaches the writer: an embedded DNG gets the real EXIF tags, not XMP only."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        ok, written, _ = write_photo(
            img,
            PhotoChanges(keywords=KeywordSet(subject=["Bird"]), description="A caption."),
            WritePolicy(sidecar_mode="all", sidecar_overrides={".dng": "photo"}),
        )

    assert ok is True
    assert [t.path.name for t in written] == ["a.dng"]
    assert TAG_EXIF_IMAGE_DESCRIPTION in helper.set_tags.call_args.kwargs["tags"]


def test_write_photo_writes_both_targets(tmp_path: Path) -> None:
    """A "both" save calls the writer once per target and reports what landed, for undo."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        ok, written, _ = write_photo(
            img,
            PhotoChanges(keywords=KeywordSet(subject=["Bird"]), description="A caption."),
            WritePolicy(sidecar_mode="both"),
        )

    assert ok is True
    assert [t.path.name for t in written] == ["a.dng", "a.xmp"]
    # The photo gets the real EXIF tag; the sidecar holds XMP only.
    payloads = [call.kwargs["tags"] for call in helper.set_tags.call_args_list]
    assert TAG_EXIF_IMAGE_DESCRIPTION in payloads[0]
    assert TAG_EXIF_IMAGE_DESCRIPTION not in payloads[1]


def test_write_photo_saves_exif_tags_under_both_without_the_sidecar(
    tmp_path: Path,
) -> None:
    """Under "both", a sidecar with nothing it can hold is skipped, not counted as a failure."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        ok, written, _ = write_photo(
            img,
            PhotoChanges(extra={"EXIF:Copyright": "(c) Ana"}),
            WritePolicy(sidecar_mode="both"),
        )

    assert ok is True
    assert [t.path.name for t in written] == ["a.dng"]
    assert helper.set_tags.call_count == 1


def test_write_photo_reports_a_half_written_photo(tmp_path: Path) -> None:
    """One target failing is not a clean save, but what did land still has to reach the journal."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    helper = _fake_helper()
    helper.set_tags.side_effect = [None, ValueError("boom")]

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        ok, written, _ = write_photo(
            img,
            PhotoChanges(keywords=KeywordSet(subject=["Bird"])),
            WritePolicy(sidecar_mode="both"),
        )

    assert ok is False
    assert [t.path.name for t in written] == ["a.dng"]


def test_write_metadata_skips_a_target_that_already_carries_every_value(tmp_path: Path) -> None:
    """ExifTool rewrites a file even for identical values, which makes rsync copy it again."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    (tmp_path / "a.xmp").write_text("x")
    # A read reports a one-item list as a string and the Marked flag as a boolean.
    helper = _fake_helper([{"XMP:Subject": "Bird", "XMP:Rights": "© 2019 Ada", "XMP:Marked": True}])
    extra = {"XMP-dc:Rights": "© 2019 Ada", "XMP-xmpRights:Marked": "True"}

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(img, KeywordSet(subject=["Bird"]), extra=extra)

    assert result == WriteResult.UNCHANGED
    helper.set_tags.assert_not_called()


def test_write_metadata_writes_only_the_tags_that_changed(tmp_path: Path) -> None:
    """A new notice goes on; the keywords the file already has are not written again."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    (tmp_path / "a.xmp").write_text("x")
    helper = _fake_helper([{"XMP:Subject": ["Bird"], "XMP:Rights": "© 2018 Ada"}])

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(
            img,
            KeywordSet(subject=["Bird"]),
            extra={"XMP-dc:Rights": "© 2019 Ada"},
        )

    assert result == WriteResult.WRITTEN
    assert helper.set_tags.call_args.kwargs["tags"] == {"XMP-dc:Rights": "© 2019 Ada"}


def test_write_metadata_always_writes_a_tag_it_cannot_compare(tmp_path: Path) -> None:
    """A group a read does not report, or two tags that read back as one, is written anyway."""
    img = _jpeg_file(tmp_path / "a.jpg")
    helper = _fake_helper([{"EXIF:Copyright": "X", "XMP:Rights": "X"}])
    extra = {"Photoshop:Urgency": "1", "XMP-dc:Rights": "X", "XMP-other:Rights": "X"}

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_metadata(img, KeywordSet(), extra=extra, use_sidecar=False)

    assert set(helper.set_tags.call_args.kwargs["tags"]) == {*extra, TAG_EXIF_PROCESSING_SOFTWARE}


def test_an_embedded_write_names_photo_tagger_as_its_software(tmp_path: Path) -> None:
    """The photo gets ProcessingSoftware and a history entry, as digiKam and Lightroom write."""
    img = _jpeg_file(tmp_path / "a.jpg")
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_metadata(img, KeywordSet(subject=["Bird"]), use_sidecar=False)

    kwargs = helper.set_tags.call_args.kwargs
    assert kwargs["tags"][TAG_EXIF_PROCESSING_SOFTWARE] == SOFTWARE_AGENT
    assert "EXIF:Software" not in kwargs["tags"]
    assert kwargs["params"][-1].startswith("-XMP-xmpMM:History+={Action=saved,")


def test_a_sidecar_write_logs_the_save_in_xmp_only(tmp_path: Path) -> None:
    """A sidecar holds XMP only, so the history entry is its whole stamp."""
    img = tmp_path / "a.dng"
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_metadata(img, KeywordSet(subject=["Bird"]), use_sidecar=True)

    kwargs = helper.set_tags.call_args.kwargs
    assert TAG_EXIF_PROCESSING_SOFTWARE not in kwargs["tags"]
    assert kwargs["params"][-1].startswith("-XMP-xmpMM:History+=")


def test_a_new_sidecar_is_never_created_through_a_dangling_symlink(tmp_path: Path) -> None:
    """A link at the sidecar's name that points nowhere would place the new file anywhere."""
    img = tmp_path / "a.dng"
    elsewhere = tmp_path / "outside" / "planted.xmp"
    (tmp_path / "a.xmp").symlink_to(elsewhere)
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(img, KeywordSet(subject=["Bird"]), use_sidecar=True)

    assert result is WriteResult.FAILED
    helper.set_tags.assert_not_called()
    assert not elsewhere.exists()


def test_a_set_processing_software_wins_over_the_stamp(tmp_path: Path) -> None:
    """A value the user named by hand stays, even when the file already carries it."""
    img = _jpeg_file(tmp_path / "a.jpg")
    helper = _fake_helper([{"EXIF:ProcessingSoftware": "Mine"}])

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_metadata(
            img,
            KeywordSet(subject=["Bird"]),
            extra={TAG_EXIF_PROCESSING_SOFTWARE: "Mine"},
            use_sidecar=False,
        )

    assert TAG_EXIF_PROCESSING_SOFTWARE not in helper.set_tags.call_args.kwargs["tags"]


def test_write_photo_leaves_an_untouched_target_out_of_the_journal(
    tmp_path: Path,
) -> None:
    """Undo would restore an older backup over a file this save never changed."""
    img = tmp_path / "a.dng"
    img.write_text("x")
    (tmp_path / "a.xmp").write_text("x")
    helper = _fake_helper([{"XMP:Subject": "Bird"}])

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        ok, written, _ = write_photo(
            img,
            PhotoChanges(keywords=KeywordSet(subject=["Bird"])),
            WritePolicy(sidecar_mode="all"),
        )

    assert ok is True
    assert written == []


@pytest.mark.parametrize("backup", [True, False])
def test_write_metadata_always_writes_in_place(tmp_path: Path, *, backup: bool) -> None:
    """
    ExifTool writes into the file that is there, whether or not a backup is kept.

    Its own backup renamed the photo away and wrote a new file, which lost Finder tags and the
    creation date, turned a symlinked photo into a copy, and broke hard links. No _original pile-up
    either: ExifTool makes none in place.
    """
    img = tmp_path / "img.cr3"
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        ok = write_metadata(img, KeywordSet(subject=["Bird"]), backup=backup)

    assert ok == WriteResult.WRITTEN
    assert helper.set_tags.call_args.kwargs["params"][0] == "-overwrite_original_in_place"


def test_a_failed_write_leaves_no_backup_behind(tmp_path: Path) -> None:
    """
    The file is unchanged, so a backup of it is no backup of a write.

    Left behind, it made the next run's write look backed up already, and undo of that run found no
    backup of its own to restore.
    """
    from exiftool.exceptions import ExifToolExecuteError  # noqa: PLC0415

    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    helper = _fake_helper()
    helper.set_tags.side_effect = ExifToolExecuteError(1, "cmd", "", "Error: boom")

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(img, KeywordSet(subject=["Bird"]), backup=True, use_sidecar=False)

    assert result == WriteResult.FAILED
    assert not (tmp_path / "img.jpg_original").exists()


def _cut_off_write(img: Path) -> object:
    """Return a set_tags stand-in that cuts *img* short and fails, as a full disk does."""
    from exiftool.exceptions import ExifToolExecuteError  # noqa: PLC0415

    def fail(**_kwargs: object) -> None:
        img.write_bytes(b"ph")
        raise ExifToolExecuteError(1, "cmd", "", "Error: No space left on device")

    return fail


def test_a_write_that_fails_after_changing_the_file_keeps_its_backup(tmp_path: Path) -> None:
    """The backup is the only good copy left, so it stays, and the log names it."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    helper = _fake_helper()
    helper.set_tags.side_effect = _cut_off_write(img)

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(img, KeywordSet(subject=["Bird"]), backup=True, use_sidecar=False)

    assert result == WriteResult.FAILED
    assert (tmp_path / "img.jpg_original").read_bytes() == b"photo"


@pytest.mark.parametrize("cut_off", [True, False])
def test_a_write_without_backup_keeps_a_safety_copy_only_when_it_damaged_the_file(
    tmp_path: Path,
    *,
    cut_off: bool,
) -> None:
    """With backups off, a failed write that changed the photo still leaves a good copy of it."""
    from exiftool.exceptions import ExifToolExecuteError  # noqa: PLC0415

    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    helper = _fake_helper()
    helper.set_tags.side_effect = (
        _cut_off_write(img) if cut_off else ExifToolExecuteError(1, "cmd", "", "Error: boom")
    )

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(img, KeywordSet(subject=["Bird"]), backup=False, use_sidecar=False)

    assert result == WriteResult.FAILED
    copies = list(tmp_path.glob("img.jpg.photo-tagger-*.tmp"))
    assert [c.read_bytes() for c in copies] == ([b"photo"] if cut_off else [])
    assert not (tmp_path / "img.jpg_original").exists()


def test_undo_names_the_safety_copy_of_a_photo_that_a_failed_write_damaged(tmp_path: Path) -> None:
    """With backups off, that copy is all there is to restore from, and only the log named it."""
    img = tmp_path / "img [1].jpg"
    img.write_bytes(b"photo")
    helper = _fake_helper()
    helper.set_tags.side_effect = _cut_off_write(img)
    journal = UndoJournal(tmp_path / "run.jsonl")

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_photo(
            img,
            PhotoChanges(keywords=KeywordSet(subject=["Bird"])),
            WritePolicy(sidecar_mode="none", backup=False),
            journal=journal,
        )

    (copy,) = tmp_path.glob("*.tmp")
    (result,) = undo_run(read_journal(journal.path))
    assert result.action == NO_BACKUP
    assert copy.name in result.detail


def test_an_interrupted_write_keeps_its_backup_though_the_file_looks_unchanged(
    tmp_path: Path,
) -> None:
    """Ctrl-C stops the wait, not ExifTool, which may still copy its temp file over the photo."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    helper = _fake_helper()
    helper.set_tags.side_effect = KeyboardInterrupt

    with (
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
        pytest.raises(KeyboardInterrupt),
    ):
        write_metadata(img, KeywordSet(subject=["Bird"]), use_sidecar=False)

    assert (tmp_path / "img.jpg_original").read_bytes() == b"photo"


@pytest.mark.parametrize("old_backup", [True, False])
def test_a_write_that_works_leaves_no_safety_copy(tmp_path: Path, *, old_backup: bool) -> None:
    """The safety copy lives for one write: with backups off, or behind an older backup."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    if old_backup:
        (tmp_path / "img.jpg_original").write_bytes(b"older")
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(
            img,
            KeywordSet(subject=["Bird"]),
            backup=old_backup,
            use_sidecar=False,
        )

    assert result == WriteResult.WRITTEN
    assert not list(tmp_path.glob("*.tmp"))
    assert helper.set_tags.call_count == 1


def test_a_folder_that_refuses_the_safety_copy_still_gets_the_write(tmp_path: Path) -> None:
    """The copy only guards the write, so a refused copy costs the guard, not the write."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    helper = _fake_helper()
    refused = PermissionError(13, "Permission denied")

    with (
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
        patch("photo_tagger.metadata.write.copy_with_metadata", side_effect=refused),
    ):
        result = write_metadata(img, KeywordSet(subject=["Bird"]), backup=False, use_sidecar=False)

    assert result == WriteResult.WRITTEN


def test_a_dangling_link_at_the_backup_name_is_left_alone(tmp_path: Path) -> None:
    """Anything at the backup's name counts as a backup: the copy never writes through a link."""
    img = tmp_path / "img.jpg"
    img.write_bytes(b"photo")
    elsewhere = tmp_path / "elsewhere"
    (tmp_path / "img.jpg_original").symlink_to(elsewhere)
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_metadata(img, KeywordSet(subject=["Bird"]), backup=True, use_sidecar=False)

    assert not elsewhere.exists()


def test_write_metadata_targets_the_sidecar_by_default(tmp_path: Path) -> None:
    """
    use_sidecar=True (the production default) writes to img.xmp, never the original.

    This is the non-destructive promise the whole tool is built on: a regression that targeted the
    image would modify originals on every default run.
    """
    img = tmp_path / "img.cr3"
    helper = _fake_helper()

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        write_metadata(img, KeywordSet(subject=["Bird"]), use_sidecar=True)
        write_metadata(img, KeywordSet(subject=["Bird"]), use_sidecar=False)

    sidecar_call, embed_call = helper.set_tags.call_args_list
    assert sidecar_call.kwargs["files"] == [str(img.with_suffix(".xmp"))]
    assert embed_call.kwargs["files"] == [str(img)]


def test_write_metadata_returns_false_on_exiftool_error(tmp_path: Path) -> None:
    """A write failure is logged and reported as False rather than raising."""
    img = tmp_path / "img.cr3"
    helper = _fake_helper()
    helper.set_tags.side_effect = ValueError("boom")

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        assert write_metadata(img, KeywordSet(subject=["Bird"])) == WriteResult.FAILED


def test_an_exiftool_that_stops_before_a_write_fails_the_write(tmp_path: Path) -> None:
    """Written with no look at the sidecar, another photo's keywords in it would be replaced."""
    img = tmp_path / "img.cr3"
    img.with_suffix(".xmp").write_text("<x/>")
    helper = _fake_helper()
    helper.get_tags.side_effect = ExifToolStoppedError("gone")

    result = write_metadata(img, KeywordSet(subject=["Bird"]), keep_current=True, et=helper)

    assert result == WriteResult.FAILED
    helper.set_tags.assert_not_called()


def test_an_exiftool_that_stops_while_it_copies_the_raw_s_xmp_fails_the_write(
    tmp_path: Path,
) -> None:
    """A sidecar without the RAW's own XMP hides its rating and rights from Lightroom."""
    img = tmp_path / "img.cr3"
    img.write_text("x")
    helper = _fake_helper()
    helper.execute.side_effect = ExifToolStoppedError("gone")

    assert write_metadata(img, KeywordSet(subject=["Bird"]), et=helper) == WriteResult.FAILED
    helper.set_tags.assert_not_called()


def _execute_error(stderr: str) -> ExifToolExecuteError:
    """Build the error pyexiftool raises when exiftool exits non-zero, carrying *stderr*."""
    return ExifToolExecuteError(1, "", stderr, [])


def test_write_metadata_retries_a_minor_error_ignoring_it(tmp_path: Path) -> None:
    """
    A write exiftool refuses over a minor error is tried once more with -m.

    Some cameras write maker notes exiftool cannot parse (their offsets already wrong on the file
    straight out of the camera), and it refuses the whole write rather than move a block whose
    offsets it cannot fix. Without the retry, embedding metadata in those photos is impossible.
    """
    img = tmp_path / "img.dng"
    helper = _fake_helper()
    helper.set_tags.side_effect = [
        _execute_error("Error: [minor] Maker notes could not be parsed - img.dng\n"),
        None,
    ]

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        written = write_metadata(
            img,
            KeywordSet(subject=["Bird"]),
            backup=False,
            use_sidecar=False,
        )

    assert written == WriteResult.WRITTEN
    assert helper.set_tags.call_count == 2  # noqa: PLR2004 - the refused write plus its one retry.
    retry_params = helper.set_tags.call_args.kwargs["params"]
    # The retry keeps whatever the first attempt asked for and only adds the waiver.
    assert retry_params == [*helper.set_tags.call_args_list[0].kwargs["params"], "-m"]


def test_write_metadata_does_not_retry_an_error_m_would_not_waive(tmp_path: Path) -> None:
    """Only exiftool's own "[minor]" marker waives a failure; anything else fails once and stays."""
    img = tmp_path / "img.dng"
    helper = _fake_helper()
    helper.set_tags.side_effect = _execute_error("Error: File format error - img.dng\n")

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        assert write_metadata(img, KeywordSet(subject=["Bird"])) == WriteResult.FAILED

    assert helper.set_tags.call_count == 1


def test_write_metadata_reports_a_missing_exiftool_binary(tmp_path: Path) -> None:
    """A write with no exiftool on PATH returns False instead of raising into the caller."""
    photo = tmp_path / "a.cr3"
    photo.write_text("x")
    helper = _fake_helper()
    helper.set_tags.side_effect = FileNotFoundError('"exiftool" is not found, on path')

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        written = write_metadata(photo, title="T", description="D", keywords=KeywordSet())

    assert written == WriteResult.FAILED


@_POSIX_NAMES_ONLY
def test_a_write_to_a_name_exiftool_cannot_take_leaves_no_backup(tmp_path: Path) -> None:
    """The backup came before the name was refused, and passed for the backup of a write."""
    photo = tmp_path / "bad\nname.jpg"
    photo.write_bytes(b"x")

    result = write_metadata(
        photo,
        KeywordSet(subject=["Bird"]),
        use_sidecar=False,
        et=_fake_helper(),
    )

    assert result == WriteResult.FAILED
    assert list(tmp_path.iterdir()) == [photo]


def test_writes_to_one_shared_sidecar_never_overlap(tmp_path: Path) -> None:
    """A RAW and a JPEG saving IMG.xmp at once must take turns, or ExifTool's writes collide."""
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415

    raw, jpeg = tmp_path / "IMG.cr3", tmp_path / "IMG.jpg"
    for photo in (raw, jpeg):
        photo.write_text("x")
    active: list[int] = []
    overlaps: list[int] = []
    guard = threading.Lock()

    def slow_set(*_args: object) -> None:
        with guard:
            active.append(1)
            overlaps.append(len(active))
        time.sleep(0.05)
        with guard:
            active.pop()

    def save(photo: Path) -> None:
        helper = _fake_helper([])
        write_metadata(photo, KeywordSet(subject=["A"]), use_sidecar=True, et=helper)

    with patch("photo_tagger.metadata.write.apply_tags", side_effect=slow_set):
        threads = [threading.Thread(target=save, args=(photo,)) for photo in (raw, jpeg)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert overlaps == [1, 1]


def test_an_empty_change_saves_without_touching_a_file(tmp_path: Path) -> None:
    """Every field kept as the photo has it: the save worked, and no file is planned or written."""
    img = tmp_path / "a.jpg"
    img.write_text("x")
    policy = WritePolicy(sidecar_mode="both")

    assert plan_photo_write(img, PhotoChanges(), policy) == []
    with patch("photo_tagger.metadata.photo_write.write_metadata") as write:
        assert write_photo(img, PhotoChanges(), policy)[:2] == (True, [])
    write.assert_not_called()


def test_a_cleared_caption_is_a_change_and_a_kept_one_is_not() -> None:
    """None keeps a caption, "" clears it: only the clear is something to write."""
    assert PhotoChanges(title=None, description=None).is_empty()
    assert not PhotoChanges(title="").is_empty()
    assert not PhotoChanges(keywords=KeywordSet(replace=True)).is_empty()


def test_the_plan_leaves_out_a_sidecar_with_nothing_to_hold(tmp_path: Path) -> None:
    """Under "both", EXIF-only tags go to the photo, and the sidecar is not written at all."""
    img = tmp_path / "a.jpg"
    img.write_text("x")
    exif_only = PhotoChanges(extra={"EXIF:Copyright": "(c) Ana"})
    both = WritePolicy(sidecar_mode="both")

    assert [t.path.name for t in plan_photo_write(img, exif_only, both)] == ["a.jpg"]
    titled = PhotoChanges(title="T")
    assert [t.path.name for t in plan_photo_write(img, titled, both)] == ["a.jpg", "a.xmp"]


def test_a_tag_the_file_did_not_keep_makes_the_write_refused(tmp_path: Path) -> None:
    """ExifTool drops some values without a warning; the read-back catches what it dropped."""
    img = _jpeg_file(tmp_path / "a.jpg")
    helper = _fake_helper([{}])
    helper.set_tags.side_effect = None  # The file keeps nothing.

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(
            img,
            KeywordSet(),
            extra={"XMP-dc:Rights": "© Ada"},
            use_sidecar=False,
        )

    assert result == WriteResult.REFUSED


def test_a_value_read_back_normalized_leaves_the_write_written(tmp_path: Path) -> None:
    """ExifTool reads "true" back as True: a changed spelling is no lost tag."""
    img = _jpeg_file(tmp_path / "a.jpg")
    helper = _fake_helper([{}])
    helper.get_tags.side_effect = [[{}], [{"XMP:Marked": True}]]

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(
            img,
            KeywordSet(),
            extra={"XMP-xmpRights:Marked": "true"},
            use_sidecar=False,
        )

    assert result == WriteResult.WRITTEN


@pytest.mark.parametrize(
    "failure",
    [ExifToolExecuteError(1, "", "boom", []), ExifToolStoppedError("gone")],
)
def test_a_failed_read_back_leaves_the_write_written(tmp_path: Path, failure: Exception) -> None:
    """The write went through; a read that fails afterwards is no evidence that a tag was lost."""
    img = _jpeg_file(tmp_path / "a.jpg")
    helper = _fake_helper([{}])
    reads: list[object] = [[{}], failure]
    helper.get_tags.side_effect = reads

    with patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper):
        result = write_metadata(
            img,
            KeywordSet(),
            extra={"XMP-dc:Rights": "© Ada"},
            use_sidecar=False,
        )

    assert result == WriteResult.WRITTEN


def test_a_run_copy_no_write_needed_goes_back_to_the_run(tmp_path: Path) -> None:
    """The run's own copy returns its bytes to the budget; any other guard is just deleted."""
    from photo_tagger.metadata.undo import RunBackups  # noqa: PLC0415
    from photo_tagger.metadata.write import _drop_guard  # noqa: PLC0415 - private helper

    backups = MagicMock(spec=RunBackups, folder=tmp_path / "run.backups")
    run_copy = tmp_path / "run.backups" / "copy.jpg"
    _drop_guard(run_copy, backups)
    backups.discard.assert_called_once_with(run_copy)

    safety = tmp_path / "a.jpg.photo-tagger-0000.tmp"
    safety.write_bytes(b"x")
    _drop_guard(safety, backups)
    assert not safety.exists()
    assert backups.discard.call_count == 1
