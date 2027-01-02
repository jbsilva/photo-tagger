"""
Which files a save writes for a photo: the photo itself, its XMP sidecar, or both.

The rules behind ``--sidecar-mode`` and ``--sidecar-override``, with what undo needs to know about
each file before the write. Kept apart from the ExifTool reads and writes in
:mod:`photo_tagger.metadata`: callers that only plan (undo, the GUI's save options, the CLI's
checks) need no ExifTool at all.
"""

import os
from collections import defaultdict
from dataclasses import dataclass
lazy from collections.abc import Iterable
lazy from pathlib import Path

from photo_tagger.config import (
    NON_RAW_EXTENSIONS,
    RAW_EXTENSIONS,
    VIDEO_EXTENSIONS,
    FileTypeTarget,
    SidecarMode,
    SidecarOverrides,
    is_video,
)


def is_raw_file(image_path: Path) -> bool:
    """
    Report whether *image_path* looks like a camera RAW file, by extension alone.

    Decided by exclusion: a known photo suffix is not RAW, nor is a video; anything else is.
    An unknown extension counting as RAW is the cautious answer for the caller that matters here,
    the "raw" sidecar mode, which then leaves the file's own bytes alone.

    Examples:
        >>> [is_raw_file(Path(name)) for name in ("IMG_1.CR3", "IMG_1.jpg", "IMG_1.MOV")]
        [True, False, False]
    """
    return image_path.suffix.lower() not in NON_RAW_EXTENSIONS and not is_video(image_path)


# The JPEG of a RAW+JPEG pair, the camera's own rendering of the shot.
JPEG_SUFFIXES = frozenset({".jpg", ".jpeg", ".jpe"})


def pairs_by_name(image_files: Iterable[Path]) -> dict[Path, Path]:
    """
    Map each RAW to the JPEG in its folder with the same name, compared without case.

    A name with two JPEGs (``IMG.jpg`` and ``IMG.jpeg``) pairs with neither: which one belongs to
    the RAW is a guess. Two RAWs of one name (``IMG.CR3`` and ``IMG.DNG``) both take the JPEG.

    Examples:
        >>> pairs = pairs_by_name([Path("a/IMG_1.NEF"), Path("a/img_1.jpg"), Path("b/IMG_1.CR3")])
        >>> {raw.name: jpeg.name for raw, jpeg in pairs.items()}
        {'IMG_1.NEF': 'img_1.jpg'}
    """
    groups: defaultdict[tuple[Path, str], list[Path]] = defaultdict(list)
    for path in image_files:
        groups[path.parent, path.stem.casefold()].append(path)
    pairs: dict[Path, Path] = {}
    for members in groups.values():
        jpegs = [path for path in members if path.suffix.lower() in JPEG_SUFFIXES]
        if len(jpegs) != 1:
            continue
        pairs.update((path, jpegs[0]) for path in members if is_raw_file(path))
    return pairs


def _raws_in(folder: Path) -> list[Path]:
    """List the RAW files in *folder*, none when it cannot be listed."""
    try:
        return [entry for entry in folder.iterdir() if entry.suffix.lower() in RAW_EXTENSIONS]
    except OSError:
        return []


def raws_by_photo(
    image_files: Iterable[Path],
    mode: SidecarMode = "all",
    overrides: SidecarOverrides | None = None,
) -> dict[Path, Path]:
    """
    Map each photo to the RAW of the same name, whose sidecar the photo's own sidecar save shares.

    A JPEG that writes IMG.xmp first must start it from the RAW's XMP, as the RAW would have (see
    write_metadata), and so must a HEIF. The RAW need not be one of *image_files*: the default file
    types leave a NEF out, and --skip-tagged a RAW that has keywords. So each folder is listed once,
    unless no photo in it gets a sidecar under *mode* and *overrides*. With two RAWs of one name,
    the one spelled as the photo serves, else the first by name.
    """
    raws: list[Path] = []
    photos: list[Path] = []
    for path in image_files:
        if is_raw_file(path):
            raws.append(path)
        elif not is_video(path) and any(_sidecar_choices(path, mode, overrides)):
            photos.append(path)
    for folder in {photo.parent for photo in photos}:
        raws += _raws_in(folder)
    exact: dict[tuple[Path, str], Path] = {}
    any_case: dict[tuple[Path, str], Path] = {}
    for raw in sorted(raws):
        exact.setdefault((raw.parent, raw.stem), raw)
        any_case.setdefault((raw.parent, raw.stem.casefold()), raw)
    found = {
        photo: exact.get((photo.parent, photo.stem))
        or any_case.get((photo.parent, photo.stem.casefold()))
        for photo in photos
    }
    return {photo: raw for photo, raw in found.items() if raw is not None}


def same_stem(photo: Path, other: Path) -> bool:
    """
    Say whether the disk takes the stems of two photos in one folder, equal but for case, for one.

    The disk is asked, by the first photo under the stem of the second: "straße" is "STRASSE" on
    macOS and not on Windows, and Linux tells all of them apart.
    """
    if photo.stem == other.stem:
        return True
    try:
        return photo.with_name(other.stem + photo.suffix).samefile(photo)
    except OSError:
        return False


def use_sidecar_for(image_path: Path, mode: SidecarMode) -> bool:
    """
    Report whether *image_path* gets an XMP sidecar under *mode*.

    True for "both", which also writes the photo: ask :func:`plan_writes` for the full answer.
    True for a video under every mode: a video file is never written into.

    Examples:
        >>> use_sidecar_for(Path("/photos/image.dng"), "raw")
        True
        >>> use_sidecar_for(Path("/photos/image.jpg"), "raw")
        False
        >>> use_sidecar_for(Path("/photos/clip.mp4"), "none")
        True
    """
    if is_video(image_path):
        return True
    match mode:
        case "none":
            return False
        case "raw":
            return is_raw_file(image_path)
        case _:
            return True


def mode_skips_videos(mode: SidecarMode) -> bool:
    """
    Say whether *mode* asks for a write into the file, which a video never gets.

    For the callers' one log line a run: a video still gets its sidecar under these modes.
    """
    return mode in {"none", "both"}


# Files beside a video that share its stem but are not media: a camera's subtitles (.srt), clip
# details (.xml), proxies and thumbnails (.lrv, .lrf, .thm), and Apple's edit files (.aae).
_COMPANION_SUFFIXES = frozenset({".aae", ".lrf", ".lrv", ".srt", ".thm", ".xml", ".xmp"})


def _shares_stem_with_media(video: Path) -> bool:
    """
    Say whether another media file in *video*'s folder has its stem, compared without case.

    Then ``NAME.xmp`` belongs to that file, as with the HEIC of an iPhone Live Photo. Companion
    files and photo-tagger's own backups (``clip.xmp_original``, whose stem is ``clip``) do not
    count. A folder that cannot be listed counts as shared: the video then gets a sidecar of its own
    rather than one that may be another file's.
    """
    stem = video.stem.casefold()
    try:
        entries = list(video.parent.iterdir())
    except OSError:
        return True
    return any(
        entry.stem.casefold() == stem
        and entry.suffix.lower() not in _COMPANION_SUFFIXES
        and not entry.name.endswith("_original")
        and _is_another_file(entry, video)
        for entry in entries
    )


def _is_another_file(entry: Path, video: Path) -> bool:
    """
    Say whether *entry*, from a listing of *video*'s folder, is a file other than *video*.

    The listing spells a name as the disk does, and *video* as the user typed it: on macOS and
    Windows, ``CLIP.MP4`` and ``clip.mp4`` are the same file, so the names alone cannot tell. A
    folder named like the video is no media file either.
    """
    try:
        return entry.is_file() and not entry.samefile(video)
    except OSError:
        return entry.name != video.name


def _existing_video_sidecar(video: Path) -> Path | None:
    """
    Return the existing sidecar of *video*: ``NAME.EXT.xmp``, else a ``NAME.xmp`` no other has.

    The folder is listed only when ``NAME.xmp`` exists: this runs on every read and write, and a
    listing per video on a network share would cost a pass over the folder each time.
    """
    for own in (video.with_name(video.name + ".xmp"), video.with_name(video.name + ".XMP")):
        if own.exists():
            return own
    for stem_sidecar in (video.with_suffix(".xmp"), video.with_suffix(".XMP")):
        if stem_sidecar.exists():
            return None if _shares_stem_with_media(video) else stem_sidecar
    return None


def existing_sidecar(image_path: Path) -> Path | None:
    """
    Return an existing XMP sidecar for *image_path*, or None.

    Lightroom and Capture One name it ``IMG.xmp``; digiKam and darktable ``IMG.CR3.xmp``. The second
    name was never looked for, so their keywords went unread and a save made a second sidecar beside
    theirs. The full name wins when both exist: it belongs to this file alone, where ``IMG.xmp`` is
    shared by a RAW+JPEG pair, and the JPEG's write would otherwise hide the RAW's own sidecar.

    A video takes ``IMG.xmp`` only when no other media file has its stem (see
    :func:`_existing_video_sidecar`): an iPhone Live Photo's ``IMG.MOV`` must not read or write the
    sidecar of ``IMG.HEIC``.
    """
    if image_path.suffix.casefold() == ".xmp":
        return None
    if is_video(image_path):
        return _existing_video_sidecar(image_path)
    candidates = (
        image_path.with_name(image_path.name + ".xmp"),
        image_path.with_name(image_path.name + ".XMP"),
        image_path.with_suffix(".xmp"),
        image_path.with_suffix(".XMP"),
    )
    return next((candidate for candidate in candidates if candidate.exists()), None)


def write_target(image_path: Path, *, use_sidecar: bool) -> Path:
    """
    Return the file :func:`write_metadata` will modify for *image_path*.

    Shared so callers that need to inspect the target before the write (the undo journal, which
    must know whether the sidecar already existed) cannot drift from the writer's own choice.

    A sidecar that already exists is written under its own name, ``.XMP`` included. A new
    ``.xmp`` next to it would be a second sidecar on a case-sensitive file system, and the reads
    would go on finding the old one.

    A target that is a symlink is followed: the write lands in the real file, so its backup and
    its undo entry belong there too. Keyed by the link, undo refused the entry, as it never
    reverts through a symlink.

    A new sidecar of a video is ``NAME.EXT.xmp``, the name digiKam writes and Immich reads first:
    ``NAME.xmp`` may belong to a photo of the same name. A video itself is never a target, and
    asking for it raises :class:`ValueError`.

    Examples:
        >>> write_target(Path("/photos/image.cr3"), use_sidecar=True).name
        'image.xmp'
        >>> write_target(Path("/photos/image.cr3"), use_sidecar=False).name
        'image.cr3'
        >>> write_target(Path("/photos/IMG_1.MOV"), use_sidecar=True).name
        'IMG_1.MOV.xmp'
    """
    video = is_video(image_path)
    if video and not use_sidecar:
        msg = f"{image_path.name} is a video, and photo-tagger never writes into a video file"
        raise ValueError(msg)
    target = image_path
    if use_sidecar:
        sidecar = existing_sidecar(image_path)
        if sidecar is None:
            # A video's sidecar keeps its extension, so IMG_1.MOV never takes IMG_1.HEIC's.
            if video:
                return image_path.with_name(image_path.name + ".xmp")
            return image_path.with_suffix(".xmp")
        target = sidecar
    return target.resolve() if target.is_symlink() else target


@dataclass(slots=True, frozen=True)
class WriteTarget:
    """One file a save writes for a photo."""

    path: Path
    # Whether this target is the sidecar, which decides the payload: a sidecar holds XMP only.
    use_sidecar: bool
    # Whether the file was there before the write. Undo needs it to tell "restore the backup" from
    # "delete what the run created", and it can only be known beforehand.
    existed: bool
    # Whether a *_original backup was there before the write. ExifTool keeps an existing backup and
    # writes the file anyway, so that backup holds an older state, not what this write replaced.
    had_backup: bool = False

    @classmethod
    def now(cls, path: Path, *, use_sidecar: bool) -> WriteTarget:
        """Describe *path* as it is on disk at this moment, before a write."""
        return cls(
            path=path,
            use_sidecar=use_sidecar,
            existed=path.exists(),
            # lexists: a dangling link at the backup's name still blocks a backup of our own.
            had_backup=os.path.lexists(path.with_name(path.name + "_original")),
        )

    def made_backup(self, *, backup: bool) -> bool:
        """
        Say whether a write with backups set to *backup* left a backup of its own behind.

        A file the write created had nothing to back up, so no backup is its own.
        """
        return backup and self.existed and not self.had_backup


# What each --sidecar-override target writes, as use_sidecar values: photo before sidecar, the
# order metadata_targets reads them in.
_TARGET_SIDECARS: frozendict[FileTypeTarget, tuple[bool, ...]] = frozendict(
    {
        "photo": (False,),
        "sidecar": (True,),
        "both": (False, True),
    },
)
# The same keys by their spelling, so a parsed string comes out typed without a cast.
_TARGET_NAMES: frozendict[str, FileTypeTarget] = frozendict(
    {name: name for name in _TARGET_SIDECARS},
)


def parse_sidecar_overrides(entries: Iterable[str] | None) -> dict[str, FileTypeTarget]:
    """
    Parse ``EXT=TARGET`` entries into overrides keyed by lowercase suffix.

    The extension takes any case and an optional dot, so ``DNG=photo`` and ``.dng=photo`` agree. A
    later entry for the same extension wins, like a repeated flag. Raises :class:`ValueError` on an
    entry that is not ``EXT=TARGET``, or that names the sidecar extension itself.

    Examples:
        >>> parse_sidecar_overrides(["DNG=photo", "tif=both"])
        {'.dng': 'photo', '.tif': 'both'}
    """
    overrides: dict[str, FileTypeTarget] = {}
    for entry in entries or ():
        extension, _, name = entry.partition("=")
        suffix = "." + extension.strip().lstrip(".").lower()
        target = _TARGET_NAMES.get(name.strip().lower())
        if target is None or suffix == ".":
            msg = (
                f"--sidecar-override {entry!r} must be EXT=TARGET, where TARGET is sidecar, "
                f"photo, or both. For example: dng=photo"
            )
            raise ValueError(msg)
        if suffix == ".xmp":
            msg = f"--sidecar-override {entry!r}: an XMP sidecar cannot get a sidecar of its own"
            raise ValueError(msg)
        if suffix in VIDEO_EXTENSIONS and target != "sidecar":
            msg = (
                f"--sidecar-override {entry!r}: a video only ever gets a sidecar; photo-tagger "
                "never writes into a video file"
            )
            raise ValueError(msg)
        overrides[suffix] = target
    return overrides


def _sidecar_choices(
    image_path: Path,
    mode: SidecarMode,
    overrides: SidecarOverrides | None,
) -> tuple[bool, ...]:
    """Return the use_sidecar value of each file a save writes, photo first."""
    if is_video(image_path):
        return (True,)
    if overrides and (target := overrides.get(image_path.suffix.lower())) is not None:
        return _TARGET_SIDECARS[target]
    return (False, True) if mode == "both" else (use_sidecar_for(image_path, mode),)


def writes_into_photo(
    image_path: Path,
    mode: SidecarMode,
    overrides: SidecarOverrides | None = None,
) -> bool:
    """
    Report whether a save under *mode* writes into *image_path* itself, by its extension alone.

    The answer :func:`plan_writes` gives, with no look at the disk, so the window can mark every row
    of a long list each time the Write To choice changes.

    Examples:
        >>> writes_into_photo(Path("/photos/image.dng"), "raw")
        False
        >>> writes_into_photo(Path("/photos/image.dng"), "all", {".dng": "photo"})
        True
    """
    return not all(_sidecar_choices(image_path, mode, overrides))


def plan_writes(
    image_path: Path,
    mode: SidecarMode,
    overrides: SidecarOverrides | None = None,
) -> list[WriteTarget]:
    """
    List the files a save under *mode* writes for *image_path*, as they are before the write.

    One target for every mode but "both", which writes the photo *and* a sidecar beside it: the
    photo travels with its metadata, and the sidecar is what a catalog edits without touching the
    photo again. An entry in *overrides* for the photo's extension wins over *mode*, so a DNG can
    carry its own metadata (as Lightroom Classic expects) while every other file gets a sidecar.

    Examples:
        >>> [t.path.name for t in plan_writes(Path("/photos/image.cr3"), "both")]
        ['image.cr3', 'image.xmp']
        >>> [t.path.name for t in plan_writes(Path("/photos/image.dng"), "all", {".dng": "photo"})]
        ['image.dng']
    """
    targets: list[WriteTarget] = []
    seen: set[Path] = set()
    for use_sidecar in _sidecar_choices(image_path, mode, overrides):
        path = write_target(image_path, use_sidecar=use_sidecar)
        if path in seen:
            continue
        seen.add(path)
        targets.append(WriteTarget.now(path, use_sidecar=use_sidecar))
    return targets
