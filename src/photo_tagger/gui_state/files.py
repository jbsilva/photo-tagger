"""The files the window lists: dropped paths, file types, and the file manager's reveal command."""

from typing import TYPE_CHECKING

from photo_tagger.config import VIDEO_EXTENSIONS
from photo_tagger.discovery import parse_extensions, resolve_image_files
from photo_tagger.i18n import _
from photo_tagger.metadata.write_plan import existing_sidecar
from photo_tagger.programs import find_program
from photo_tagger.settings import VideoScanSettings, scan_extensions


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from photo_tagger.gui_state.items import PhotoItem


# A broad, common default for the GUI's folder-scan extensions. Each distinct extension is listed
# because matching is case-insensitive but not variant-aware (jpg does not cover jpeg).
DEFAULT_GUI_EXTENSIONS = "jpg,jpeg,png,dng,cr3,nef,arw,heic,heif,tif,tiff,webp"


def expand_inputs(
    paths: Iterable[Path],
    image_extensions: str,
    *,
    recursive: bool,
    filter_files: bool = True,
) -> list[Path]:
    """
    Expand dropped files and folders into a de-duplicated list of image files.

    Reuses the CLI's discovery: directories are walked and extension-filtered, and order is
    preserved. Dropped files go through the same filter: a sidecar or a document dropped along with
    the photos would otherwise join the list, and a sidecar is never a photo. An empty extension
    string yields no files rather than raising.

    *filter_files* False keeps files picked one by one whatever their type: the file dialog offers
    every RAW format and "All files", and its choice is deliberate. A sidecar is never kept.
    """
    ext_set = parse_extensions(image_extensions)
    wanted = {ext.casefold() for ext in ext_set} - {".xmp"}
    if not wanted:
        # A blank File types box (or one of only "xmp") walks no folder, but files picked by hand
        # stay picked: Add Photos... used to add nothing at all.
        if filter_files:
            return []
        picked = [p.resolve() for p in paths if p.is_file() and p.suffix.casefold() != ".xmp"]
        return list(dict.fromkeys(picked))
    return [
        path
        for path in resolve_image_files(list(paths), ext_set, recursive=recursive)
        if path.suffix.casefold() != ".xmp"
        and (path.suffix.casefold() in wanted or (not filter_files and path.is_file()))
    ]


def with_videos(image_extensions: str, video_ext: str, *, videos: bool) -> str:
    """
    Return the folder-scan types: the File types box, plus *video_ext* when *videos* is on.

    The same rule as the CLI's --videos (see :func:`photo_tagger.settings.scan_extensions`).
    """
    return scan_extensions(image_extensions, VideoScanSettings(videos=videos, video_ext=video_ext))


def live_photo_candidates(added: Iterable[Path], named: Iterable[Path]) -> list[Path]:
    """
    Return the videos among *added* that a folder scan found, the ones to check for Live Photos.

    A file the user *named* (dropped or picked one by one) stays, whatever it is: the CLI keeps a
    clip named with --input too.
    """
    kept = {_resolved(path) for path in named}
    return [
        path
        for path in added
        if path.suffix.casefold() in VIDEO_EXTENSIONS and _resolved(path) not in kept
    ]


def _resolved(path: Path) -> Path:
    """Return *path* resolved, or as it is when it cannot be (a broken link, a gone share)."""
    try:
        return path.resolve()
    except OSError:
        return path


def takes_videos(image_extensions: str) -> bool:
    """Say whether a scan of *image_extensions* finds videos, which a watch must let finish."""
    return any(ext.casefold() in VIDEO_EXTENSIONS for ext in parse_extensions(image_extensions))


def new_paths(existing: Iterable[Path], found: Iterable[Path]) -> list[Path]:
    """Return entries of *found* not already present in *existing* (order preserved)."""
    seen = set(existing)
    out: list[Path] = []
    for path in found:
        if path not in seen:
            seen.add(path)
            out.append(path)
    return out


def _extension(path: Path) -> str:
    """Return a path's extension, lowercased and without the dot ("" when it has none)."""
    return path.suffix.lstrip(".").lower()


def reveal_label(platform_name: str) -> str:
    """Name the OS file browser for the context-menu action ("Reveal in Finder" on macOS)."""
    if platform_name == "darwin":
        return _("Reveal in Finder")
    if platform_name.startswith("win"):
        return _("Show in Explorer")
    return _("Show in File Manager")


def reveal_command(path: Path, platform_name: str) -> list[str] | None:
    """
    Return the argv that reveals *path* selected in the OS file browser, or None.

    None means the caller should fall back to opening the containing folder instead: the platform
    has no standard "reveal" command (Linux file managers vary), or the one it does have is not on
    PATH. The program is resolved here rather than left to the OS, which on Windows searches the
    current working directory (whichever folder the user last opened photos from) before PATH.
    """
    if platform_name == "darwin":
        # '--' stops filenames starting with '-' from being parsed as options by `open`.
        argv = ["open", "-R", "--", str(path)]
    elif platform_name.startswith("win"):
        # Explorer's /select switch takes the path in the same argument, comma-separated.
        argv = ["explorer", f"/select,{path}"]
    else:
        return None
    program = find_program(argv[0])
    return [program, *argv[1:]] if program is not None else None


def file_type_label(item: PhotoItem) -> str:
    """Label a photo's Type column: its extension, and "+xmp" when an XMP sidecar sits beside it."""
    suffix = _extension(item.path)
    return f"{suffix}+xmp" if sidecar_present(item) else suffix


def sidecar_present(item: PhotoItem) -> bool:
    """Say whether an XMP sidecar sits beside *item*, looking only the first time it is asked."""
    if item.has_sidecar is None:
        item.has_sidecar = existing_sidecar(item.path) is not None
    return item.has_sidecar


# Image formats the picker always offers as hints, regardless of the user's configured file types.
# Format names are proper nouns, so they are not translated.
KNOWN_IMAGE_FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("JPEG", ("jpg", "jpeg")),
    ("PNG", ("png",)),
    ("Camera Raw", ("arw", "cr2", "cr3", "dng", "nef", "orf", "raf", "rw2")),
    ("HEIF", ("heic", "heif")),
    ("TIFF", ("tif", "tiff")),
    ("WebP", ("webp",)),
)


def _glob_patterns(extensions_without_dot: Iterable[str]) -> str:
    return " ".join(f"*.{ext}" for ext in extensions_without_dot)


def file_dialog_name_filters(extensions: str) -> list[str]:
    """
    Build Qt open-dialog name filters for the Add Photos picker.

    The first entry (the dialog's default) covers the user's configured file types, so the picker
    highlights what the pipeline will actually accept. The known image formats follow as hints,
    Photoshop-style, and an "All files" escape hatch keeps unusual formats openable.
    """
    filters: list[str] = []
    configured = sorted({ext.lstrip(".").lower() for ext in parse_extensions(extensions)})
    if configured:
        label = _("Your file types ({patterns})")
        filters.append(label.format(patterns=_glob_patterns(configured)))
    known = sorted({ext for _name, exts in KNOWN_IMAGE_FORMATS for ext in exts})
    filters.append(_("All known image formats ({patterns})").format(patterns=_glob_patterns(known)))
    filters.extend(f"{name} ({_glob_patterns(exts)})" for name, exts in KNOWN_IMAGE_FORMATS)
    filters.append(_("All files (*)"))
    return filters
