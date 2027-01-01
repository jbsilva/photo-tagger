"""
Read, scan, plan, undo, and write XMP/IPTC/EXIF metadata via ExifTool.

The modules that do I/O are lazy imports, so a pure submodule (codec, write_plan, tags) never loads
pyexiftool or the subprocess helpers through this package.
"""

from photo_tagger.metadata.codec import (
    CaptionValue,
    FieldReading,
    FieldSources,
    ImageContext,
    PresenceBatch,
    caption_in_targets,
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
lazy from photo_tagger.metadata.exiftool_io import managed_helper, metadata_targets
lazy from photo_tagger.metadata.photo_write import (
    PhotoChanges,
    PhotoWrite,
    WritePolicy,
    changes_per_file,
    plan_photo_write,
    without_raw_credit,
    write_photo,
)
lazy from photo_tagger.metadata.read import (
    read_all_tags,
    read_caption_values,
    read_capture_times,
    read_content_hash,
    read_field_sources,
    read_fields,
    read_image_context,
    read_metadata_sources,
)
lazy from photo_tagger.metadata.scan import (
    find_live_photo_videos,
    find_tagged_images,
    iter_field_presence,
    read_keyword_sets,
)
lazy from photo_tagger.metadata.scan_cache import ScanCache, open_scan_cache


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
    "ScanCache",
    "WritePolicy",
    "WriteResult",
    "caption_in_targets",
    "changes_per_file",
    "field_values",
    "find_live_photo_videos",
    "find_tagged_images",
    "first_caption",
    "format_metadata_value",
    "history_event_param",
    "iter_field_presence",
    "managed_helper",
    "metadata_targets",
    "open_scan_cache",
    "plan_photo_write",
    "read_all_tags",
    "read_caption_values",
    "read_capture_times",
    "read_content_hash",
    "read_field_sources",
    "read_fields",
    "read_image_context",
    "read_keyword_sets",
    "read_metadata_sources",
    "sidecar_can_hold",
    "without_raw_credit",
    "write_photo",
]
