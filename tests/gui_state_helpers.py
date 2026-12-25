"""Helpers the gui_state test files share: keywords, a copyright, and the files a save writes."""

from pathlib import Path

from photo_tagger.gui_state.copyright import build_copyright_fields
from photo_tagger.gui_state.keyword_view import keywords_to_save
from photo_tagger.gui_state.saving import SaveOptions
from photo_tagger.metadata import FieldSources
from photo_tagger.metadata.write_plan import WriteTarget
from photo_tagger.models import KeywordSet


def _filed(*lines: str) -> KeywordSet:
    """Return the keywords of a photo that was saved with *lines*."""
    return keywords_to_save(KeywordSet(), list(lines), overwrite=False)


_NOTICE = "Copyright (c) {year} {artist}"


def _taken(year: int) -> FieldSources:
    """Return what a photo taken in *year* carries in the file itself, with nothing else on it."""
    return FieldSources(image={"EXIF:DateTimeOriginal": f"{year}:05:04 10:00:00"})


_EMBEDDED = WriteTarget(path=Path("/a.jpg"), use_sidecar=False, existed=True)
_SIDECAR = WriteTarget(path=Path("/a.xmp"), use_sidecar=True, existed=False)


def _copyright_options(**kwargs: object) -> SaveOptions:
    """Return a SaveOptions carrying a usable copyright block."""
    fields, error = build_copyright_fields(
        artist="Ada Lovelace",
        notice=_NOTICE,
        rights="",
        marked=True,
        **kwargs,  # type: ignore[arg-type, ty:invalid-argument-type]
    )
    assert error == ""
    return SaveOptions(extra_fields=fields)
