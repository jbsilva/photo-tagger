"""
Where a save writes, shown by the window at all times, not only in a tooltip.

A save into the photo file changes the photo itself, and a sidecar leaves it alone. Which one a save
makes depends on the Write To choice, the overrides in the config file, and the type of each photo
(the mixed mode writes a HEIC but not a DNG), so the window says it before the click. With Keep
ExifTool Backup off, nothing puts a changed photo back, so that case gets a mark of its own.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from photo_tagger.i18n import _
from photo_tagger.metadata.write_plan import writes_into_photo


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from photo_tagger.config import SidecarMode, SidecarOverrides
    from photo_tagger.metadata.write_plan import WriteTarget


class SaveMark(StrEnum):
    """How much a save changes the photo files: the icon the window shows for it."""

    SIDECAR = "sidecar"
    INTO_PHOTO = "into_photo"
    # Into the photo, and no *_original copy is kept.
    NO_BACKUP = "no_backup"


def save_mark(*, into_photo: bool, backup: bool) -> SaveMark:
    """Grade a save: sidecars only, into a photo file, or into one with no backup."""
    if not into_photo:
        return SaveMark.SIDECAR
    return SaveMark.INTO_PHOTO if backup else SaveMark.NO_BACKUP


@dataclass(frozen=True, slots=True)
class Destination:
    """The note over the New column: where a save of this photo writes, and its mark."""

    # Short, with no file name in it: a long name pushed the pane wider than the window.
    text: str
    mark: SaveMark
    # The files themselves, for the note's tooltip.
    files: str


def photo_destination(targets: Sequence[WriteTarget], *, backup: bool) -> Destination:
    """
    Say where a save writes for one photo, from its planned *targets*.

    The file names are the real ones: an existing ``IMG_1.XMP`` keeps its capitals, and a video's
    new sidecar is ``IMG_1.MOV.xmp``.
    """
    into_photo = any(not target.use_sidecar for target in targets)
    sidecar = any(target.use_sidecar for target in targets)
    # Three whole phrases, not one with a slot: a language that puts the verb last cannot fill one.
    if into_photo and sidecar:
        text = _("(saves into the photo and a sidecar)")
    elif into_photo:
        text = _("(saves into the photo)")
    else:
        text = _("(saves to a sidecar)")
    return Destination(
        text=text,
        mark=save_mark(into_photo=into_photo, backup=backup),
        files=", ".join(target.path.name for target in targets),
    )


def row_mark(
    path: Path,
    mode: SidecarMode,
    overrides: SidecarOverrides,
    *,
    backup: bool,
) -> SaveMark:
    """Grade a save of the photo at *path*, by its extension alone, for its row in the list."""
    return save_mark(into_photo=writes_into_photo(path, mode, overrides), backup=backup)


def writes_into_photos(mode: SidecarMode, overrides: SidecarOverrides) -> bool:
    """
    Say whether a save under *mode* and *overrides* can write into a photo file.

    Only "all" with no override to the photo leaves every photo file alone. The others write into at
    least one type of photo, so a batch save then may change photo files.
    """
    return mode != "all" or any(target != "sidecar" for target in overrides.values())


def mark_tooltip(mark: SaveMark) -> str:
    """Say in words what a mark means, for the hover of a row or of the detail pane's note."""
    match mark:
        case SaveMark.SIDECAR:
            return _("A save writes an XMP sidecar and leaves this file untouched.")
        case SaveMark.INTO_PHOTO:
            return _("A save writes into this file and keeps an *_original backup.")
        case SaveMark.NO_BACKUP:
            return _(
                "A save writes into this file and keeps no backup: Keep ExifTool Backup is off.",
            )
