"""Tests for which files hold the metadata of a photo, and which of them a save writes."""

import pathlib
from pathlib import Path
from unittest.mock import patch

import pytest

from photo_tagger.config import VIDEO_EXTENSIONS, FileTypeTarget, SidecarMode, is_video
from photo_tagger.metadata import metadata_targets
from photo_tagger.metadata.write_plan import (
    existing_sidecar,
    is_raw_file,
    mode_skips_videos,
    pairs_by_name,
    parse_sidecar_overrides,
    plan_writes,
    use_sidecar_for,
    write_target,
)


def test_plan_writes_lists_one_target_per_mode(tmp_path: Path) -> None:
    """Every mode but "both" writes one file; "both" writes the photo and a sidecar beside it."""
    img = tmp_path / "a.dng"
    img.write_text("x")

    assert [t.path.name for t in plan_writes(img, "all")] == ["a.xmp"]
    assert [t.path.name for t in plan_writes(img, "none")] == ["a.dng"]
    assert [t.path.name for t in plan_writes(img, "raw")] == ["a.xmp"]
    both = plan_writes(img, "both")
    assert [t.path.name for t in both] == ["a.dng", "a.xmp"]
    # The payload differs per target, so each one has to say which it is.
    assert [t.use_sidecar for t in both] == [False, True]
    # Sampled before the write: the photo is there, the sidecar is not.
    assert [t.existed for t in both] == [True, False]


@pytest.fixture
def case_sensitive_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Path.exists match names exactly, as on Linux, even on a case-insensitive disk."""

    def exists(self: Path, *, follow_symlinks: bool = True) -> bool:
        del follow_symlinks  # Kept for the signature only.
        return self.parent.is_dir() and self.name in {p.name for p in self.parent.iterdir()}

    monkeypatch.setattr(pathlib.Path, "exists", exists)


@pytest.mark.usefixtures("case_sensitive_names")
def test_metadata_targets_find_an_uppercase_sidecar(tmp_path: Path) -> None:
    """Cameras and Windows tools write IMG.XMP: the reads must see it."""
    img = tmp_path / "IMG.CR3"
    img.write_text("x")
    (tmp_path / "IMG.XMP").write_text("<x/>")

    assert metadata_targets(img) == [str(img), str(tmp_path / "IMG.XMP")]


@pytest.mark.usefixtures("case_sensitive_names")
def test_plan_writes_reuses_an_existing_uppercase_sidecar(tmp_path: Path) -> None:
    """Writing IMG.xmp beside IMG.XMP would leave two sidecars, and the reads find the old one."""
    img = tmp_path / "IMG.CR3"
    img.write_text("x")
    (tmp_path / "IMG.XMP").write_text("<x/>")

    [target] = plan_writes(img, "all")

    assert target.path.name == "IMG.XMP"
    assert target.existed
    assert write_target(tmp_path / "NEW.CR3", use_sidecar=True).name == "NEW.xmp"


@pytest.mark.parametrize(
    ("mode", "target", "expected"),
    [
        # The Lightroom Classic case: a DNG keeps its metadata inside, the rest gets sidecars.
        ("all", "photo", ["a.dng"]),
        ("none", "sidecar", ["a.xmp"]),
        ("raw", "both", ["a.dng", "a.xmp"]),
        ("both", "photo", ["a.dng"]),
    ],
)
def test_plan_writes_lets_an_override_win_over_the_mode(
    tmp_path: Path,
    mode: SidecarMode,
    target: FileTypeTarget,
    expected: list[str],
) -> None:
    """An override for the photo's extension decides alone, whatever the mode says."""
    img = tmp_path / "a.dng"

    assert [t.path.name for t in plan_writes(img, mode, {".dng": target})] == expected


def test_plan_writes_leaves_other_file_types_to_the_mode(tmp_path: Path) -> None:
    """A DNG override must not move the JPEG beside it, and the suffix match ignores case."""
    overrides: dict[str, FileTypeTarget] = {".dng": "photo"}

    assert [t.path.name for t in plan_writes(tmp_path / "b.jpg", "all", overrides)] == ["b.xmp"]
    assert [t.path.name for t in plan_writes(tmp_path / "C.DNG", "all", overrides)] == ["C.DNG"]


def test_parse_sidecar_overrides_normalizes_the_extension() -> None:
    """
    Case, a leading dot, and spaces do not matter.

    A later entry wins, like a repeated flag.
    """
    entries = ["DNG=photo", " .tif = Both ", "dng=sidecar"]

    assert parse_sidecar_overrides(entries) == {".dng": "sidecar", ".tif": "both"}
    assert parse_sidecar_overrides(None) == {}


def test_parse_sidecar_overrides_keeps_an_extension_that_starts_with_x() -> None:
    """Only dots are stripped from the front: Sigma's X3F keeps its X."""
    assert parse_sidecar_overrides(["X3F=sidecar"]) == {".x3f": "sidecar"}


@pytest.mark.parametrize(
    "entry",
    ["dng", "dng=embed", "=photo", ".=photo", "dng=", "dng=both=photo"],
)
def test_parse_sidecar_overrides_refuses_a_malformed_entry(entry: str) -> None:
    """A typo must stop the run: the default would silently write sidecars the catalog ignores."""
    with pytest.raises(ValueError, match="EXT=TARGET"):
        parse_sidecar_overrides([entry])


def test_parse_sidecar_overrides_refuses_the_sidecar_extension() -> None:
    """An .xmp is the sidecar itself, so an override for it can only be a mistake."""
    with pytest.raises(ValueError, match="sidecar of its own"):
        parse_sidecar_overrides(["xmp=photo"])


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("shot.dng", True),
        ("shot.CR3", True),
        ("shot.nef", True),
        # A RAW format on no list here (Phase One) still counts as RAW, so its bytes are left
        # alone. Unknown means cautious, not embedded.
        ("shot.iiq", True),
        ("shot.jpg", False),
        ("shot.JPEG", False),
        ("shot.tif", False),
        ("shot.heic", False),
        # The HEIF name of a Canon, Sony, Fujifilm, or Nikon camera.
        ("IMG_0001.HIF", False),
        ("shot.jfif", False),
        # A video is no RAW, but it keeps its bytes as one does: it is never written into.
        ("clip.MOV", True),
        ("clip.mp4", True),
    ],
)
def test_use_sidecar_for_raw_mode_splits_by_file_type(
    tmp_path: Path,
    name: str,
    *,
    expected: bool,
) -> None:
    """The 'raw' mode is the mixed-folder answer: sidecars for RAW, embedded for the rest."""
    assert use_sidecar_for(tmp_path / name, "raw") is expected


@pytest.mark.parametrize("name", ["shot.dng", "shot.jpg"])
def test_use_sidecar_for_all_and_none_ignore_the_file_type(tmp_path: Path, name: str) -> None:
    """Outside 'raw' the mode alone decides, so both modes answer the same for any photo."""
    assert use_sidecar_for(tmp_path / name, "all") is True
    assert use_sidecar_for(tmp_path / name, "none") is False


@pytest.mark.parametrize("ext", sorted(VIDEO_EXTENSIONS))
def test_every_video_extension_is_a_video_and_never_a_raw(ext: str) -> None:
    """An unknown suffix counts as a RAW, so a video missing here would be written into."""
    assert ext == ext.lower()
    assert ext.startswith(".")
    for spelling in (ext, ext.upper()):
        clip = pathlib.Path(f"clip{spelling}")
        assert is_video(clip)
        assert not is_raw_file(clip)


def test_a_raw_is_no_video() -> None:
    """The guard must not swallow the RAW formats it sits next to."""
    assert is_raw_file(pathlib.Path("IMG.CR3"))
    assert not is_video(pathlib.Path("IMG.CR3"))


@pytest.mark.parametrize("mode", ["all", "none", "raw", "both"])
def test_a_video_gets_one_sidecar_of_its_own_name_under_every_mode(
    tmp_path: Path,
    mode: SidecarMode,
) -> None:
    """A video is never written into, and its new sidecar is NAME.EXT.xmp."""
    clip = tmp_path / "clip.MP4"

    targets = plan_writes(clip, mode, {".mp4": "both"})

    assert [(target.path.name, target.use_sidecar) for target in targets] == [
        ("clip.MP4.xmp", True),
    ]


def test_a_live_photo_pair_gets_two_sidecars(tmp_path: Path) -> None:
    """IMG_1.xmp is the HEIC's; the MOV of the pair writes IMG_1.MOV.xmp beside it."""
    heic, mov = tmp_path / "IMG_1.HEIC", tmp_path / "IMG_1.MOV"
    heic.write_bytes(b"heic")
    mov.write_bytes(b"mov")

    assert write_target(heic, use_sidecar=True).name == "IMG_1.xmp"
    assert write_target(mov, use_sidecar=True).name == "IMG_1.MOV.xmp"
    (tmp_path / "IMG_1.xmp").write_text("<x/>")
    assert existing_sidecar(mov) is None
    assert existing_sidecar(heic) == tmp_path / "IMG_1.xmp"


def test_a_video_alone_takes_the_stem_sidecar_another_program_made(tmp_path: Path) -> None:
    """Companions, backups, and sidecars beside it are no other media file, so clip.xmp is its."""
    clip = tmp_path / "clip.mp4"
    for name in ("clip.mp4", "clip.xmp", "clip.xmp_original", "clip.srt", "clip.lrv", "clip.THM"):
        (tmp_path / name).write_text("x")

    assert existing_sidecar(clip) == tmp_path / "clip.xmp"
    assert write_target(clip, use_sidecar=True) == tmp_path / "clip.xmp"


def test_a_video_prefers_its_full_name_sidecar(tmp_path: Path) -> None:
    """NAME.EXT.xmp belongs to the video alone, so it wins over NAME.xmp."""
    clip = tmp_path / "clip.mp4"
    for name in ("clip.mp4", "clip.xmp", "clip.mp4.xmp"):
        (tmp_path / name).write_text("x")

    assert existing_sidecar(clip) == tmp_path / "clip.mp4.xmp"


def test_a_video_lists_its_folder_only_when_a_stem_sidecar_exists(tmp_path: Path) -> None:
    """The lookup runs on every read and write; a listing each time would be slow on a share."""
    clip = tmp_path / "clip.mp4"
    clip.write_text("x")

    with patch.object(pathlib.Path, "iterdir", side_effect=AssertionError("listed")):
        assert existing_sidecar(clip) is None
        (tmp_path / "clip.mp4.xmp").write_text("x")
        assert existing_sidecar(clip) == tmp_path / "clip.mp4.xmp"


def test_a_video_whose_folder_cannot_be_listed_keeps_off_the_stem_sidecar(tmp_path: Path) -> None:
    """Unsure whether clip.xmp is another file's, the video gets a sidecar of its own."""
    clip = tmp_path / "clip.mp4"
    clip.write_text("x")
    (tmp_path / "clip.xmp").write_text("x")

    with patch.object(pathlib.Path, "iterdir", side_effect=PermissionError("denied")):
        assert existing_sidecar(clip) is None


@pytest.mark.parametrize(
    "neighbor",
    ["clip.mov", "CLIP.JPG", "Clip.heic"],
)
def test_a_video_keeps_off_a_stem_sidecar_another_media_file_shares(
    tmp_path: Path,
    neighbor: str,
) -> None:
    """Another video, or a photo spelled in another case, has as much claim to clip.xmp."""
    clip = tmp_path / "clip.mp4"
    for name in ("clip.mp4", "clip.XMP", neighbor):
        (tmp_path / name).write_text("x")

    assert existing_sidecar(clip) is None
    assert write_target(clip, use_sidecar=True) == tmp_path / "clip.mp4.xmp"


def test_a_video_finds_its_full_name_sidecar_in_upper_case(tmp_path: Path) -> None:
    """Some programs write .XMP; it is the same sidecar."""
    clip = tmp_path / "clip.mp4"
    for name in ("clip.mp4", "clip.mp4.XMP"):
        (tmp_path / name).write_text("x")

    found = existing_sidecar(clip)
    assert found is not None
    assert found.samefile(tmp_path / "clip.mp4.XMP")


@pytest.mark.parametrize(
    ("media", "sidecar"),
    [("clip.mp4", "clip.XMP"), ("IMG.CR3", "IMG.CR3.XMP"), ("IMG.CR3", "IMG.XMP")],
)
@pytest.mark.usefixtures("case_sensitive_names")
def test_a_sidecar_with_an_upper_case_extension_is_found(
    tmp_path: Path,
    media: str,
    sidecar: str,
) -> None:
    """On Linux the two spellings are two names, and the program that wrote it chose one."""
    for name in (media, sidecar):
        (tmp_path / name).write_text("x")

    assert existing_sidecar(tmp_path / media) == tmp_path / sidecar


def test_a_video_that_is_gone_still_leaves_the_stem_sidecar_to_its_neighbor(tmp_path: Path) -> None:
    """With no file to compare, the names tell the video from the photo beside it."""
    for name in ("clip.heic", "clip.xmp"):
        (tmp_path / name).write_text("x")

    assert existing_sidecar(tmp_path / "clip.mp4") is None


def test_a_folder_named_like_the_video_is_no_media_file(tmp_path: Path) -> None:
    """An export folder called holiday/ does not take holiday.xmp from holiday.mp4."""
    clip = tmp_path / "holiday.mp4"
    clip.write_text("x")
    (tmp_path / "holiday.xmp").write_text("x")
    (tmp_path / "holiday").mkdir()

    assert existing_sidecar(clip) == tmp_path / "holiday.xmp"


def test_a_video_typed_in_another_case_is_not_its_own_neighbor(tmp_path: Path) -> None:
    """On macOS and Windows, clip.mp4 names CLIP.MP4, and the listing spells it the disk's way."""
    (tmp_path / "CLIP.MP4").write_text("x")
    (tmp_path / "CLIP.xmp").write_text("x")
    typed = tmp_path / "clip.mp4"
    if not typed.exists():
        pytest.skip("the file system tells names apart by case")

    assert existing_sidecar(typed) is not None


def test_a_video_is_never_a_write_target_of_its_own(tmp_path: Path) -> None:
    """Asked to write into a video, the plan refuses rather than touch the file."""
    with pytest.raises(ValueError, match="never writes into a video"):
        write_target(tmp_path / "clip.mov", use_sidecar=False)


@pytest.mark.parametrize("entry", ["mp4=photo", "MOV=both", ".m4v=photo"])
def test_an_override_cannot_send_a_video_into_its_file(entry: str) -> None:
    """Only "sidecar" is a target a video can have."""
    with pytest.raises(ValueError, match="only ever gets a sidecar"):
        parse_sidecar_overrides([entry])


def test_an_override_may_name_the_sidecar_for_a_video() -> None:
    """It changes nothing, but it is not wrong."""
    assert parse_sidecar_overrides(["mp4=sidecar"]) == {".mp4": "sidecar"}


def test_only_the_modes_that_write_into_files_skip_videos() -> None:
    """Those are the modes under which a caller says that videos still get sidecars."""
    modes: tuple[SidecarMode, ...] = ("all", "none", "raw", "both")
    assert [mode_skips_videos(mode) for mode in modes] == [
        False,
        True,
        False,
        True,
    ]


def test_plan_writes_notes_a_backup_that_predates_the_write(tmp_path: Path) -> None:
    """
    A *_original already there is an older state, not what this write replaces.

    ExifTool keeps it and writes the file anyway, so undo must not restore it: that would drop every
    run in between.
    """
    from photo_tagger.metadata.write_plan import plan_writes  # noqa: PLC0415

    photo = tmp_path / "img.jpg"
    photo.write_bytes(b"x")
    (tmp_path / "img.jpg_original").write_bytes(b"old")

    (target,) = plan_writes(photo, "none")

    assert target.had_backup is True
    assert target.made_backup(backup=True) is False
    other = tmp_path / "other.jpg"
    other.write_bytes(b"x")
    (fresh,) = plan_writes(other, "none")
    assert fresh.made_backup(backup=True) is True
    assert fresh.made_backup(backup=False) is False
    # A file the write creates has nothing to back up, so no backup is its own.
    (new,) = plan_writes(tmp_path / "new.jpg", "none")
    assert new.made_backup(backup=True) is False


def test_plan_writes_drops_a_target_planned_twice(tmp_path: Path) -> None:
    """An .xmp photo under "both" is its own sidecar: one target, not the same file twice."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("<x/>")

    assert [t.path for t in plan_writes(sidecar, "both")] == [sidecar]


def test_pairs_by_name_looks_past_a_photo_with_no_partner() -> None:
    """A lone RAW early in the folder does not end the search for the pairs after it."""
    raw, jpeg = Path("a/IMG_2.CR3"), Path("a/IMG_2.JPG")

    assert pairs_by_name([Path("a/IMG_1.CR3"), raw, jpeg]) == {raw: jpeg}
