"""Tests for the window's note on where a save writes: the photo file, a sidecar, or both."""

from pathlib import Path

import pytest

from photo_tagger.config import FileTypeTarget, SidecarMode
from photo_tagger.gui_state.destination import (
    SaveMark,
    mark_tooltip,
    photo_destination,
    row_mark,
    save_mark,
    writes_into_photos,
)
from photo_tagger.gui_state.saving import SaveOptions, save_targets
from photo_tagger.metadata.write_plan import WriteTarget, writes_into_photo


def _targets(path: Path, mode: SidecarMode, **overrides: FileTypeTarget) -> list[WriteTarget]:
    options = SaveOptions(
        sidecar_mode=mode,
        sidecar_overrides={f".{ext}": target for ext, target in overrides.items()},
    )
    return save_targets(options, path)


def test_a_sidecar_save_names_the_sidecar_and_is_no_warning(tmp_path: Path) -> None:
    """The default mode leaves the photo alone, so the note is a plain hint."""
    note = photo_destination(_targets(tmp_path / "IMG_1.HEIC", "all"), backup=True)

    assert note.text == "(saves to a sidecar)"
    assert note.files == "IMG_1.xmp"
    assert note.mark is SaveMark.SIDECAR


def test_the_mixed_mode_writes_into_a_heic(tmp_path: Path) -> None:
    """The case that prompted the note: "raw" mode leaves a RAW alone but writes a HEIC."""
    heic = photo_destination(_targets(tmp_path / "IMG_1.HEIC", "raw"), backup=True)
    raw = photo_destination(_targets(tmp_path / "IMG_1.CR3", "raw"), backup=True)

    assert heic.text == "(saves into the photo)"
    assert heic.files == "IMG_1.HEIC"
    assert heic.mark is SaveMark.INTO_PHOTO
    assert raw.files == "IMG_1.xmp"
    assert raw.mark is SaveMark.SIDECAR


def test_the_mixed_mode_counts_a_dng_as_raw(tmp_path: Path) -> None:
    """A DNG is a RAW, so it gets a sidecar, unless the config file sends it into the photo."""
    plain = photo_destination(_targets(tmp_path / "a.dng", "raw"), backup=True)
    overridden = photo_destination(_targets(tmp_path / "a.dng", "raw", dng="photo"), backup=True)

    assert plain.files == "a.xmp"
    assert plain.mark is SaveMark.SIDECAR
    assert overridden.files == "a.dng"
    assert overridden.mark is SaveMark.INTO_PHOTO


def test_both_names_the_photo_then_the_sidecar(tmp_path: Path) -> None:
    """The photo comes first, as plan_writes lists it."""
    note = photo_destination(_targets(tmp_path / "a.jpg", "both"), backup=True)

    assert note.text == "(saves into the photo and a sidecar)"
    assert note.files == "a.jpg, a.xmp"
    assert note.mark is SaveMark.INTO_PHOTO


def test_a_write_into_the_photo_with_no_backup_gets_its_own_mark(tmp_path: Path) -> None:
    """Nothing puts the old file back then, so it is marked apart from a backed-up write."""
    note = photo_destination(_targets(tmp_path / "a.jpg", "none"), backup=False)

    assert note.text == "(saves into the photo)"
    assert note.mark is SaveMark.NO_BACKUP


def test_a_sidecar_save_with_no_backup_is_still_only_a_sidecar(tmp_path: Path) -> None:
    """A backup only matters for a photo the save changes in place."""
    note = photo_destination(_targets(tmp_path / "a.jpg", "all"), backup=False)

    assert note.text == "(saves to a sidecar)"
    assert note.mark is SaveMark.SIDECAR


@pytest.mark.parametrize(
    ("into_photo", "backup", "expected"),
    [
        (False, True, SaveMark.SIDECAR),
        (False, False, SaveMark.SIDECAR),
        (True, True, SaveMark.INTO_PHOTO),
        (True, False, SaveMark.NO_BACKUP),
    ],
)
def test_save_mark_grades_a_save(*, into_photo: bool, backup: bool, expected: SaveMark) -> None:
    """The backup changes the mark only for a write into the photo."""
    assert save_mark(into_photo=into_photo, backup=backup) is expected


def test_row_marks_follow_the_type_in_a_mixed_folder() -> None:
    """The Lightroom setup: sidecars by default, DNG written into, judged with no disk access."""
    overrides: dict[str, FileTypeTarget] = {".dng": "photo"}
    marks = {
        name: row_mark(Path("/shoot") / name, "all", overrides, backup=False)
        for name in ("a.dng", "a.cr3", "a.jpg", "a.heic", "a.mov")
    }

    assert marks == {
        "a.dng": SaveMark.NO_BACKUP,
        "a.cr3": SaveMark.SIDECAR,
        "a.jpg": SaveMark.SIDECAR,
        "a.heic": SaveMark.SIDECAR,
        "a.mov": SaveMark.SIDECAR,
    }


def test_every_mark_has_words() -> None:
    """The hover says what the icon means, and the no-backup words name the toggle."""
    texts = {mark: mark_tooltip(mark) for mark in SaveMark}

    assert "XMP sidecar" in texts[SaveMark.SIDECAR]
    assert "*_original" in texts[SaveMark.INTO_PHOTO]
    assert "Keep ExifTool Backup" in texts[SaveMark.NO_BACKUP]


def test_an_existing_sidecar_is_named_as_it_is_on_disk(tmp_path: Path) -> None:
    """A save writes the sidecar that is there, capitals included."""
    (tmp_path / "a.XMP").write_text("")

    note = photo_destination(_targets(tmp_path / "a.jpg", "all"), backup=True)

    assert note.files in {"a.XMP", "a.xmp"}  # case-insensitive file systems


def test_an_override_wins_over_the_mode(tmp_path: Path) -> None:
    """A dng = photo override writes into a DNG under the default sidecar mode."""
    note = photo_destination(_targets(tmp_path / "a.dng", "all", dng="photo"), backup=True)

    assert note.files == "a.dng"
    assert note.mark is SaveMark.INTO_PHOTO


def test_a_video_always_gets_a_sidecar(tmp_path: Path) -> None:
    """Photo-tagger never writes into a video file, whatever the mode."""
    note = photo_destination(_targets(tmp_path / "IMG_1.MOV", "none"), backup=True)

    assert note.files == "IMG_1.MOV.xmp"
    assert note.mark is SaveMark.SIDECAR


@pytest.mark.parametrize(
    ("mode", "overrides", "expected"),
    [
        ("all", {}, False),
        ("all", {".dng": "sidecar"}, False),
        ("all", {".dng": "photo"}, True),
        ("all", {".tif": "both"}, True),
        ("none", {}, True),
        ("raw", {}, True),
        ("both", {}, True),
        ("none", {".jpg": "sidecar"}, True),
    ],
)
def test_writes_into_photos_is_false_only_when_every_type_gets_a_sidecar(
    mode: SidecarMode,
    overrides: dict[str, FileTypeTarget],
    *,
    expected: bool,
) -> None:
    """Only "all" with no override to the photo leaves every photo file alone."""
    assert writes_into_photos(mode, overrides) is expected


@pytest.mark.parametrize(
    ("name", "mode", "overrides", "expected"),
    [
        ("a.DNG", "raw", {}, False),
        ("a.JPG", "raw", {}, True),
        ("a.CR3", "none", {}, True),
        ("a.CR3", "both", {}, True),
        ("a.jpg", "all", {}, False),
        ("a.xyz", "raw", {}, False),  # an unknown type counts as RAW, the cautious answer
        ("a.jpg", "none", {".jpg": "sidecar"}, False),
        ("a.jpg", "raw", {".jpg": "sidecar"}, False),
        ("a.DNG", "all", {".dng": "photo"}, True),
        ("a.MOV", "none", {}, False),
        ("a.mp4", "both", {}, False),
    ],
)
def test_writes_into_photo_agrees_with_the_planned_writes(
    tmp_path: Path,
    name: str,
    mode: SidecarMode,
    overrides: dict[str, FileTypeTarget],
    *,
    expected: bool,
) -> None:
    """Judged by extension alone, it gives the answer plan_writes gives after its disk checks."""
    path = tmp_path / name
    planned = any(not target.use_sidecar for target in _plan(path, mode, overrides))

    assert writes_into_photo(path, mode, overrides) is expected
    assert planned is expected


def _plan(path: Path, mode: SidecarMode, overrides: dict[str, FileTypeTarget]) -> list[WriteTarget]:
    return save_targets(SaveOptions(sidecar_mode=mode, sidecar_overrides=overrides), path)
