"""Tag constants, group tables, IPTC byte limits, and write result codes for metadata."""

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Any
lazy from collections.abc import Mapping

from photo_tagger import __version__
from photo_tagger.config import (
    LANG_DEFAULT,
    TAG_EXIF_IMAGE_DESCRIPTION,
    TAG_IPTC_CAPTION,
    TAG_IPTC_KEYWORDS,
    TAG_IPTC_OBJECT_NAME,
    TAG_QUICKTIME_KEYWORDS,
    TAG_XMP_DESCRIPTION,
    TAG_XMP_HIERARCHICAL_SUBJECT,
    TAG_XMP_IMAGE_DESCRIPTION,
    TAG_XMP_SUBJECT,
    TAG_XMP_TITLE,
    TAG_XMP_WEIGHTED_FLAT_SUBJECT,
)
from photo_tagger.fields import (
    COPYRIGHT_READ_TAGS,
    READ_XMP_CREATOR,
    READ_XMP_RIGHTS,
    TAG_EXIF_COPYRIGHT,
    TAG_IPTC_BY_LINE,
    TAG_IPTC_COPYRIGHT_NOTICE,
)


# Tag and api option that make exiftool hash the image data only, skipping metadata. The result
# comes back under the "File:" group, hence the separate key constant.
IMAGE_DATA_HASH_TAG = "ImageDataHash"
IMAGE_DATA_HASH_KEY = "File:ImageDataHash"
IMAGE_HASH_API = ["-api", "ImageHashType=SHA256"]


@dataclass(frozen=True, slots=True)
class MetadataField:
    """
    One field photo-tagger reads and writes, and every tag that holds it.

    The one table of these (:data:`CAPTION_FIELDS`, :data:`KEYWORD_VIEWS`) is what the readers, the
    presence scan, and the write payload all take their tag names from, so a tag added here is read
    and written alike.
    """

    name: str
    # The tags a read looks at, in priority order: the first non-empty one wins.
    read_tags: tuple[str, ...]
    # The tags a write sets in any target. A lang-alt tag carries LANG_DEFAULT, so a write replaces
    # the default entry and a "" clears it.
    xmp_tags: tuple[str, ...]
    # The tags a write also sets when it embeds into the photo itself: the EXIF and IPTC mirrors
    # that a sidecar cannot hold and that other readers prefer.
    embedded_tags: tuple[str, ...] = ()


TITLE_FIELD = MetadataField(
    name="title",
    read_tags=(TAG_XMP_TITLE, TAG_IPTC_OBJECT_NAME),
    xmp_tags=(f"XMP-dc:Title{LANG_DEFAULT}",),
    embedded_tags=(TAG_IPTC_OBJECT_NAME,),
)
DESCRIPTION_FIELD = MetadataField(
    name="description",
    # TAG_XMP_IMAGE_DESCRIPTION is the read spelling of XMP-tiff:ImageDescription, the mirror the
    # write itself produces, so our own sidecars (and other tools' tiff namespace descriptions)
    # count on re-read. IPTC comes last: older tools and many news and stock workflows keep the
    # caption only there.
    read_tags=(
        TAG_XMP_DESCRIPTION,
        TAG_XMP_IMAGE_DESCRIPTION,
        TAG_EXIF_IMAGE_DESCRIPTION,
        TAG_IPTC_CAPTION,
    ),
    # ImageDescription lives in the XMP *tiff* namespace (exiftool rejects XMP-exif for it,
    # silently: a warning plus exit 0). exiftool maps it back to IFD0 when a sidecar is folded in.
    xmp_tags=(f"XMP-dc:Description{LANG_DEFAULT}", f"XMP-tiff:ImageDescription{LANG_DEFAULT}"),
    # The real IFD0 tag, so a camera-written placeholder does not survive every save; and the IPTC
    # caption, so IPTC readers do not show an old caption beside the new one.
    embedded_tags=(TAG_EXIF_IMAGE_DESCRIPTION, TAG_IPTC_CAPTION),
)
# The caption fields, title first, as the readers and the payload take them.
CAPTION_FIELDS: tuple[MetadataField, ...] = (TITLE_FIELD, DESCRIPTION_FIELD)

# The three keyword views of a KeywordSet, each named by its attribute. Only the flat subject list
# has an IPTC mirror: Lightroom prioritizes IPTC:Keywords for JPEGs, and reads it as a fallback.
KEYWORD_VIEWS: tuple[MetadataField, ...] = (
    MetadataField(
        name="subject",
        # A video's own keywords count too, so --skip-tagged and the census see them.
        read_tags=(TAG_XMP_SUBJECT, TAG_IPTC_KEYWORDS, TAG_QUICKTIME_KEYWORDS),
        xmp_tags=("XMP-dc:Subject",),
        embedded_tags=(TAG_IPTC_KEYWORDS,),
    ),
    MetadataField(
        name="hierarchical",
        read_tags=(TAG_XMP_HIERARCHICAL_SUBJECT,),
        xmp_tags=("XMP-lr:HierarchicalSubject",),
    ),
    MetadataField(
        name="weighted",
        read_tags=(TAG_XMP_WEIGHTED_FLAT_SUBJECT,),
        xmp_tags=(TAG_XMP_WEIGHTED_FLAT_SUBJECT,),
    ),
)

# Keyword lists other catalogs keep in XMP beside dc:subject (Windows, digiKam, ACDSee, MediaPro).
# photo-tagger never updates them, so a sidecar seeded from a RAW leaves them out: they would hold
# the old keywords beside the set the write puts there.
FOREIGN_KEYWORD_TAGS: tuple[str, ...] = (
    "XMP-microsoft:LastKeywordXMP",
    "XMP-digiKam:TagsList",
    "XMP-acdsee:Categories",
    "XMP-mediapro:CatalogSets",
)

# Existing title/description tags, in read priority order (first non-empty wins). The GUI
# surfaces these so a user can see and edit what is already on the photo before saving.
TITLE_TAGS: tuple[str, ...] = TITLE_FIELD.read_tags
DESCRIPTION_TAGS: tuple[str, ...] = DESCRIPTION_FIELD.read_tags

# Tags read from a photo when collecting "existing" keywords, paired with the KeywordSet field they
# feed. Every view's own XMP tag comes first, so XMP entries arrive before the IPTC fall-back.
KEYWORD_TAG_TO_FIELD: tuple[tuple[str, str], ...] = (
    *((view.read_tags[0], view.name) for view in KEYWORD_VIEWS),
    *((tag, view.name) for view in KEYWORD_VIEWS for tag in view.read_tags[1:]),
)
_KEYWORD_READ_TAGS: tuple[str, ...] = tuple(tag for tag, _ in KEYWORD_TAG_TO_FIELD)

# Any of these tags being non-empty marks an image as already tagged. Covers the cases
# where another tool (Lightroom, exiftool by hand, a previous photo-tagger run) wrote
# keywords, a description, or a title to either the image or its XMP sidecar.
TAGGED_INDICATOR_TAGS: tuple[str, ...] = (
    *_KEYWORD_READ_TAGS,
    *DESCRIPTION_TAGS,
    *TITLE_TAGS,
)

# Names of the metadata fields a caller can ask about individually (vs the coarse "any
# indicator" check above). Stable identifiers the GUI's field-aware deselect uses.
FIELD_TITLE = TITLE_FIELD.name
FIELD_DESCRIPTION = DESCRIPTION_FIELD.name
FIELD_KEYWORDS = "keywords"
FIELD_COPYRIGHT = "copyright"

# The fields that make a photo "tagged". Copyright is not one of them: many cameras stamp a notice
# on every frame, and that photo still waits for its title, description, and keywords.
TAGGED_FIELDS = frozenset({FIELD_TITLE, FIELD_DESCRIPTION, FIELD_KEYWORDS})

# The exiftool tags that mark each field as populated. A field counts as present when any of
# its tags carries content, on either the image or its XMP sidecar.
FIELD_PRESENCE_TAGS: frozendict[str, tuple[str, ...]] = frozendict(
    {
        FIELD_TITLE: TITLE_TAGS,
        FIELD_DESCRIPTION: DESCRIPTION_TAGS,
        FIELD_KEYWORDS: _KEYWORD_READ_TAGS,
        FIELD_COPYRIGHT: COPYRIGHT_READ_TAGS,
    },
)

# How many images one presence read covers. A batch is the smallest unit a caller can report
# progress for or stop at, so a small one keeps the GUI's scan bar moving and its Stop button
# prompt. Splitting costs about a millisecond per extra call (the exiftool process is shared and
# stays open), which is nothing against a network share where a single file costs a round trip and
# reading a few thousand of them runs for minutes.
PRESENCE_BATCH_SIZE = 25

# Human-readable labels for where existing metadata lives.
SOURCE_IMAGE = "image file"
SOURCE_SIDECAR = "XMP sidecar"

# How exiftool renders a value it will not print: a thumbnail, an ICC profile, a maker note blob.
BINARY_MARKER = "(Binary data"

# The family 0 groups a read reports. A tag named with any other group (IFD0, Canon, Keys, System)
# is looked up by its name alone, since the read reports it under a family 0 group of its own.
# cspell:disable - ExifTool group names in lower case, not words.
READ_FAMILIES = frozenset(
    {
        "composite",
        "exif",
        "file",
        "icc_profile",
        "iptc",
        "jfif",
        "makernotes",
        "photoshop",
        "png",
        "quicktime",
        "riff",
        "xmp",
    },
)
# cspell:enable - back to checking.

# The tag families an XMP sidecar can hold: XMP, and a tag with no group, which ExifTool places
# itself. It drops any other group without complaint, but a payload left with nothing in it fails
# the write outright ("Nothing to write"), which is what a --set of EXIF tags under the default
# sidecar mode would otherwise do to every photo in the run.
SIDECAR_FAMILIES = frozenset({"XMP", ""})

# Tag groups a file type cannot hold, by suffix. ExifTool drops such a tag without complaint, so it
# never reads back, the unchanged check sees it as missing on every run, and the file is rewritten
# (and its history grows) each time. WebP was measured; the others follow ExifTool's list of the
# groups each format can write (HEIF and AVIF, CR3, and JPEG XL hold EXIF and XMP; GIF holds XMP).
UNWRITABLE_GROUPS: frozendict[str, frozenset[str]] = frozendict(
    {
        ".png": frozenset({"IPTC"}),
        ".webp": frozenset({"IPTC"}),
        ".heic": frozenset({"IPTC"}),
        ".heif": frozenset({"IPTC"}),
        ".avif": frozenset({"IPTC"}),
        ".cr3": frozenset({"IPTC"}),
        ".jxl": frozenset({"IPTC"}),
        ".gif": frozenset({"IPTC", "EXIF"}),
    },
)

# EXIF's family-1 group names, which a --set may use instead of EXIF itself.
EXIF_FAMILY_ONE = frozenset({"IFD0", "IFD1", "EXIFIFD", "GPS", "INTEROPIFD", "SUBIFD"})

# IPTC's byte limit per text dataset of the application record (IIM 4.2), by ExifTool's name.
# ExifTool cuts a longer value itself, but not on a character boundary, so what it writes never
# reads back as what was sent and the file would be rewritten on every save. photo-tagger cuts
# first instead. Re-encoding a block to UTF-8 makes Latin-1 text longer, so every dataset that can
# be re-encoded needs its limit here.
_IPTC_MAX_BYTES: frozendict[str, int] = frozendict(
    {
        "ActionAdvised": 2,
        "By-line": 32,
        "By-lineTitle": 32,
        "Caption-Abstract": 2000,
        "Category": 3,
        "City": 32,
        "Contact": 128,
        "ContentLocationCode": 3,
        "ContentLocationName": 64,
        "CopyrightNotice": 128,
        "Country-PrimaryLocationCode": 3,
        "Country-PrimaryLocationName": 64,
        "Credit": 32,
        "EditStatus": 64,
        "FixtureIdentifier": 32,
        "Headline": 256,
        "ImageType": 2,
        "Keywords": 64,
        "LanguageIdentifier": 3,
        "LocalCaption": 256,
        "ObjectAttributeReference": 68,
        "ObjectName": 64,
        "ObjectTypeReference": 67,
        "OriginalTransmissionReference": 32,
        "OriginatingProgram": 32,
        "ProgramVersion": 10,
        "Province-State": 32,
        "ReferenceService": 10,
        "Source": 32,
        "SpecialInstructions": 256,
        "Sub-location": 32,
        "SubjectReference": 236,
        "SupplementalCategories": 32,
        "Writer-Editor": 32,
        # Datasets of other programs, with the limits that ExifTool writes them by.
        "CatalogSets": 256,
        "ClassifyState": 64,
        "DocumentHistory": 256,
        "DocumentNotes": 1024,
        "ExifCameraInfo": 4096,
        "JobID": 64,
        "MasterDocumentID": 256,
        "OwnerID": 128,
        "ShortDocumentID": 64,
        "SimilarityIndex": 32,
        "UniqueDocumentID": 128,
    },
)
# What ExifTool reports about a file it read, as tags of their own: a file it could not parse
# carries an Error, and a damaged sidecar often only a Warning.
TAG_EXIFTOOL_ERROR = "ExifTool:Error"
TAG_EXIFTOOL_WARNING = "ExifTool:Warning"
# Warnings that mean ExifTool could not parse the XMP, matched in lowercase from the start: a
# truncated sidecar shows up as "XMP format error (...)", a sidecar of NUL bytes as a bare "Invalid
# XMP" (with " [x2]" when repeated). Wider matches caught harmless warnings: "Invalid XMP namespace
# prefix", "Invalid XMP encoding marker", "JPEG format error".
_FORMAT_ERROR = "xmp format error"
_BARE_INVALID = re.compile(r"invalid xmp(?: \[x\d+\])?")


def block_damage(block: Mapping[str, Any]) -> str | None:
    """
    Return what ExifTool said about a file it could not read, or None for a clean block.

    An error always counts. Of the warnings, only the ones that say the XMP could not be parsed do:
    ExifTool warns about many harmless things (maker notes it skips).
    """
    if error := block.get(TAG_EXIFTOOL_ERROR):
        return str(error)
    warning = str(block.get(TAG_EXIFTOOL_WARNING, ""))
    text = warning.strip().casefold()
    if text.startswith(_FORMAT_ERROR) or _BARE_INVALID.fullmatch(text):
        return warning
    return None


IPTC_CHARSET_TAG = "IPTC:CodedCharacterSet"
# The escape sequence that marks IPTC text as UTF-8, as a read under -n returns it, and its name.
IPTC_UTF8_VALUES = frozenset({"\x1b%G", "UTF8"})
# Datasets that describe the IPTC block itself and are not copied when it is re-encoded.
IPTC_STRUCTURAL = frozenset(
    {"CodedCharacterSet", "EnvelopeRecordVersion", "ApplicationRecordVersion"},
)
IPTC_LIMITS_BY_NAME: frozendict[str, int] = frozendict(
    {name.casefold(): limit for name, limit in _IPTC_MAX_BYTES.items()},
)
# The MD5 of the IPTC block that the last XMP-aware editor (Lightroom, Photoshop) saw. When it no
# longer matches the block, those editors take the IPTC as changed by another program, and ExifTool
# warns that the XMP may be out of sync. ExifTool reports the block's real digest as File:Current.
TAG_IPTC_DIGEST = "Photoshop:IPTCDigest"
TAG_CURRENT_IPTC_DIGEST = "File:CurrentIPTCDigest"
# ExifTool's special value that stores the digest of the IPTC block as the write leaves it.
IPTC_DIGEST_NEW = "new"
# Each IPTC tag that photo-tagger writes with an XMP partner, by the keys a read reports, casefolded
# as ExifTool matches names. Only a write whose IPTC changes all have their partner beside them
# leaves IPTC and XMP in step.
IPTC_XMP_MIRRORS: frozendict[str, str] = frozendict(
    {
        iptc.casefold(): xmp.casefold()
        for iptc, xmp in (
            (TAG_IPTC_KEYWORDS, TAG_XMP_SUBJECT),
            (TAG_IPTC_OBJECT_NAME, TAG_XMP_TITLE),
            (TAG_IPTC_CAPTION, TAG_XMP_DESCRIPTION),
            (TAG_IPTC_BY_LINE, READ_XMP_CREATOR),
            (TAG_IPTC_COPYRIGHT_NOTICE, READ_XMP_RIGHTS),
        )
    },
)
# Each tag that only repeats another one, with the main tags that say the same, by the same keys.
# The notice repeats either of two: --rights gives the XMP tag a text of its own.
MAIN_TAGS_OF_COPY: frozendict[str, tuple[str, ...]] = frozendict(
    {
        **{iptc: (xmp,) for iptc, xmp in IPTC_XMP_MIRRORS.items()},
        TAG_IPTC_COPYRIGHT_NOTICE.casefold(): (
            READ_XMP_RIGHTS.casefold(),
            TAG_EXIF_COPYRIGHT.casefold(),
        ),
        TAG_XMP_IMAGE_DESCRIPTION.casefold(): (TAG_XMP_DESCRIPTION.casefold(),),
        TAG_EXIF_IMAGE_DESCRIPTION.casefold(): (TAG_XMP_DESCRIPTION.casefold(),),
    },
)

# The name every save stamps into the files it changes, as digiKam and Lightroom do.
SOFTWARE_AGENT = f"photo-tagger {__version__}"
# IFD0 ProcessingSoftware (0x000b) names the program that edited the photo after the camera, which
# is what digiKam writes. IFD0 Software (0x0131) is not touched: it holds the camera's firmware,
# and a metadata edit is no reason to lose it. xmp:CreatorTool names the tool that made the image,
# so it is left alone too.
TAG_EXIF_PROCESSING_SOFTWARE = "EXIF:ProcessingSoftware"

# What exiftool puts in front of an error it would downgrade to a warning under -m. Matched
# case-insensitively: exiftool spells it "[minor]" in errors and "[Minor]" in some warnings.
MINOR_ERROR_MARKER = "[minor]"
# exiftool's "ignore minor errors and warnings" flag.
IGNORE_MINOR_ERRORS = "-m"

# The family-0 group ExifTool reports a written group under (its default -G read spelling).
# Groups not listed here cannot be matched to what a read returns, so their tags always count as
# changed and are written.
READ_GROUPS: frozendict[str, str] = frozendict({"EXIF": "EXIF", "IPTC": "IPTC", "XMP": "XMP"})


class WriteResult(IntEnum):
    """
    What ``write_metadata`` did to its target.

    An IntEnum so FAILED is falsy and a caller can test the result as a bool (``if not result``).
    UNCHANGED is the case a bool cannot say: the file already carried every value, so it was not
    touched, and the undo journal must not claim it.
    """

    FAILED = 0
    WRITTEN = 1
    UNCHANGED = 2
    # Written, but ExifTool refused a value (``--set XMP-xmp:Rating=five``). The file changed, so
    # undo must know it; yet the photo does not hold what was asked, so it is no success either.
    REFUSED = 3
