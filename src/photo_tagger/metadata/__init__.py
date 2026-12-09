"""Read, scan, plan, undo, and write XMP/IPTC/EXIF metadata via ExifTool."""

import importlib
from typing import TYPE_CHECKING, Any

from photo_tagger.metadata.codec import (
    CaptionValue,
    FieldReading,
    FieldSources,
    ImageContext,
    PresenceBatch,
    field_values,
    first_caption,
    format_metadata_value,
    history_event_param,
    sidecar_can_hold,
)
from photo_tagger.metadata.tags import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    PRESENCE_BATCH_SIZE,
    SOFTWARE_AGENT,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    TAG_EXIF_PROCESSING_SOFTWARE,
    TAGGED_FIELDS,
    WriteResult,
)


if TYPE_CHECKING:
    from photo_tagger.metadata.exiftool_io import managed_helper, metadata_targets
    from photo_tagger.metadata.photo_write import (
        PhotoChanges,
        PhotoWrite,
        WritePolicy,
        plan_photo_write,
        write_photo,
    )
    from photo_tagger.metadata.read import (
        read_all_tags,
        read_caption_values,
        read_capture_times,
        read_field_sources,
        read_fields,
        read_image_context,
        read_metadata_sources,
    )
    from photo_tagger.metadata.scan import (
        find_field_presence,
        find_tagged_images,
        iter_field_presence,
        read_keyword_sets,
    )
    from photo_tagger.metadata.write import write_metadata


# I/O re-exports are loaded lazily so importing pure submodules (metadata.codec,
# metadata.write_plan, metadata.tags) never imports pyexiftool or subprocess helpers.
_LAZY_MODULES: dict[str, tuple[str, ...]] = {
    "photo_tagger.metadata.exiftool_io": ("managed_helper", "metadata_targets"),
    "photo_tagger.metadata.read": (
        "read_all_tags",
        "read_caption_values",
        "read_capture_times",
        "read_field_sources",
        "read_fields",
        "read_image_context",
        "read_metadata_sources",
    ),
    "photo_tagger.metadata.scan": (
        "find_field_presence",
        "find_tagged_images",
        "iter_field_presence",
        "read_keyword_sets",
    ),
    "photo_tagger.metadata.photo_write": (
        "PhotoChanges",
        "PhotoWrite",
        "WritePolicy",
        "plan_photo_write",
        "write_photo",
    ),
}
_LAZY_EXPORTS: dict[str, str] = {
    "managed_helper": "photo_tagger.metadata.exiftool_io",
    "metadata_targets": "photo_tagger.metadata.exiftool_io",
    "read_all_tags": "photo_tagger.metadata.read",
    "read_caption_values": "photo_tagger.metadata.read",
    "read_capture_times": "photo_tagger.metadata.read",
    "read_field_sources": "photo_tagger.metadata.read",
    "read_fields": "photo_tagger.metadata.read",
    "read_image_context": "photo_tagger.metadata.read",
    "read_metadata_sources": "photo_tagger.metadata.read",
    "find_field_presence": "photo_tagger.metadata.scan",
    "find_tagged_images": "photo_tagger.metadata.scan",
    "iter_field_presence": "photo_tagger.metadata.scan",
    "read_keyword_sets": "photo_tagger.metadata.scan",
    "write_metadata": "photo_tagger.metadata.write",
    "PhotoChanges": "photo_tagger.metadata.photo_write",
    "PhotoWrite": "photo_tagger.metadata.photo_write",
    "WritePolicy": "photo_tagger.metadata.photo_write",
    "plan_photo_write": "photo_tagger.metadata.photo_write",
    "write_photo": "photo_tagger.metadata.photo_write",
}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 lazy re-export returns any symbol.
    """Resolve I/O re-exports on demand so pure submodules stay I/O-free at import time."""
    if module_name := _LAZY_EXPORTS.get(name):
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "FIELD_COPYRIGHT",
    "FIELD_DESCRIPTION",
    "FIELD_KEYWORDS",
    "FIELD_TITLE",
    "PRESENCE_BATCH_SIZE",
    "SOFTWARE_AGENT",
    "SOURCE_IMAGE",
    "SOURCE_SIDECAR",
    "TAGGED_FIELDS",
    "TAG_EXIF_PROCESSING_SOFTWARE",
    "CaptionValue",
    "FieldReading",
    "FieldSources",
    "ImageContext",
    "PhotoChanges",
    "PhotoWrite",
    "PresenceBatch",
    "WritePolicy",
    "WriteResult",
    "field_values",
    "find_field_presence",
    "find_tagged_images",
    "first_caption",
    "format_metadata_value",
    "history_event_param",
    "iter_field_presence",
    "managed_helper",
    "metadata_targets",
    "plan_photo_write",
    "read_all_tags",
    "read_caption_values",
    "read_capture_times",
    "read_field_sources",
    "read_fields",
    "read_image_context",
    "read_keyword_sets",
    "read_metadata_sources",
    "sidecar_can_hold",
    "write_metadata",
    "write_photo",
]
