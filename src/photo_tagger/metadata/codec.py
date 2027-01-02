"""Pure metadata value models, payload builders, IPTC recoding, and diff logic (no I/O)."""

import html
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
lazy from collections.abc import Iterable, Mapping, Sequence
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import (
    TAG_GPS_POSITION,
    TAG_IPTC_KEYWORDS,
    TAG_XMP_HIERARCHICAL_SUBJECT,
)
from photo_tagger.fields import names_tag, tag_family, tag_spelling, without_lang_default
from photo_tagger.keywords import fold_key
from photo_tagger.metadata.tags import (
    BINARY_MARKER,
    DESCRIPTION_FIELD,
    IMAGE_DATA_HASH_KEY,
    IPTC_CHARSET_TAG,
    IPTC_DIGEST_NEW,
    IPTC_LIMITS_BY_NAME,
    IPTC_STRUCTURAL,
    IPTC_UTF8_VALUES,
    IPTC_XMP_MIRRORS,
    KEYWORD_TAG_TO_FIELD,
    KEYWORD_VIEWS,
    MAIN_TAGS_OF_COPY,
    READ_FAMILIES,
    READ_GROUPS,
    SIDECAR_FAMILIES,
    SOFTWARE_AGENT,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    TAG_CURRENT_IPTC_DIGEST,
    TAG_EXIF_PROCESSING_SOFTWARE,
    TAG_IPTC_DIGEST,
    TAGGED_INDICATOR_TAGS,
    TITLE_FIELD,
    UNWRITABLE_GROUPS,
    MetadataField,
)
from photo_tagger.models import KeywordSet
lazy from photo_tagger.fields import ExtraFields, FieldSpec
lazy from photo_tagger.metadata.write_plan import WriteTarget


_IPTC_PREFIX = "IPTC:"


@dataclass(frozen=True, slots=True)
class PresenceBatch:
    """
    One batch of a chunked field-presence read.

    *scanned* counts the images the batch covered whether or not they could be read, so a caller
    driving a progress bar can advance by it. *presence* is empty when exiftool could not read the
    batch at all: those images stay out of the results rather than being reported as carrying no
    metadata.
    """

    scanned: int
    presence: dict[Path, set[str]]


@dataclass(slots=True, frozen=True)
class FieldReading:
    """One value a photo carries for a shown field: what it says, and which tag holds it."""

    label: str
    value: str
    tag: str
    # SOURCE_IMAGE or SOURCE_SIDECAR.
    source: str


@dataclass(slots=True, frozen=True)
class CaptionValue:
    """One title or description found on a photo, and which file it came from."""

    value: str
    # SOURCE_IMAGE or SOURCE_SIDECAR.
    source: str


@dataclass(frozen=True, slots=True)
class FieldSources:
    """
    What a photo and its sidecar say for the tags a copyright template reads, each file apart.

    A template fills from both, the sidecar first, as every other read does. --preserve-copyright
    checks the files a save writes, and a sidecar save checks the photo too: XMP-aware catalogs read
    the sidecar first, so a new notice there would hide the one in the photo. A notice in a sidecar
    that an embedded save leaves alone is no reason to leave the photo without one.
    """

    image: Mapping[str, str] = field(default_factory=dict)
    sidecar: Mapping[str, str] = field(default_factory=dict)

    @property
    def values(self) -> dict[str, str]:
        """Both files together, the sidecar's answer first."""
        return {**self.image, **self.sidecar}

    def held_by(self, target: WriteTarget, fields: ExtraFields) -> Mapping[str, str]:
        """
        Return what counts as already present for a write of *fields* to *target*.

        A sidecar target checks the photo too, so writing a sidecar cannot shadow an embedded credit
        or copyright in XMP-aware catalogs, unless ``preserve_from_photo`` is off.
        """
        if not target.use_sidecar:
            return self.image
        return self.values if fields.preserve_from_photo else self.sidecar

    def resolve(
        self,
        fields: ExtraFields,
        target: WriteTarget,
        *,
        photo: str = "",
        skipped: list[str] | None = None,
    ) -> dict[str, str]:
        """
        Render the tags *fields* puts on *target*, which keeps only what itself counts as holding.

        Asked once per file: under "both", the notice in a sidecar is no reason to leave the photo
        without one. See :meth:`ExtraFields.resolve` for *photo* and *skipped*.
        """
        return fields.resolve(
            self.values,
            existing=self.held_by(target, fields),
            photo=photo,
            skipped=skipped,
        )


@dataclass(slots=True, frozen=True)
class ImageContext:
    """
    Bundle of metadata read off a photo before the AI call.

    Replaces the older sequence of separate single-purpose reads the pipeline used to issue, which
    cost three exiftool IPC round-trips per image. The batched read fetches everything we need in
    one call.
    """

    existing_keywords: KeywordSet = field(default_factory=KeywordSet)
    # The title and description already on the photo, the ones read_caption_values puts first.
    # The pipeline needs them to honor --preserve-title / --preserve-description.
    existing_title: str | None = None
    existing_description: str | None = None
    # Every title and description, one per file that carries it (see read_caption_values). A save
    # decides what it keeps from the files it writes (see caption_in_targets).
    captions: Mapping[str, list[CaptionValue]] = field(default_factory=dict)
    # The copyright notice already on the photo. The GUI shows it next to the one a save writes.
    existing_copyright: str | None = None
    # What the copyright templates read (see ExtraFields.source_tags), keyed by the spelling asked
    # for. Read here so a notice dated by the photo's capture date costs no second call.
    field_sources: FieldSources = field(default_factory=FieldSources)
    location_tags: dict[str, str] = field(default_factory=dict)
    gps_position: str | None = None
    camera_info: dict[str, str] = field(default_factory=dict)
    # SHA256 of the image data only (exiftool's ImageDataHash), ignoring metadata. None when not
    # requested or when exiftool cannot hash the format. Used as a metadata-independent cache key.
    content_hash: str | None = None


def format_metadata_value(value: Any) -> str:  # noqa: ANN401
    """
    Coerce metadata values (lists, numbers) into a readable string.

    Examples:
        >>> format_metadata_value(["sky", "", None])
        'sky'
        >>> format_metadata_value(42)
        '42'
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(v) for v in value if str(v).strip())
    return str(value)


def _coerce_to_list(raw_value: Any) -> list[str]:  # noqa: ANN401
    """Return a clean list of strings from a possibly-scalar exiftool field."""
    if isinstance(raw_value, (list, tuple, set)):
        return [str(item) for item in raw_value if str(item).strip()]
    return [str(raw_value)] if str(raw_value).strip() else []


def _dedup_preserving_first_case(values: list[str]) -> list[str]:
    """
    Return *values* without duplicates (see :func:`fold_key`), the first-seen spelling kept.

    Photos often carry the same keyword in both XMP-dc:Subject and IPTC:Keywords with different
    casing (``Bird`` vs ``bird``). Exact-match dedup leaves both, and the writer faithfully replays
    the duplicate back to disk. Compared by :func:`fold_key` instead, the list holds what Lightroom
    would consider distinct.
    """
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = fold_key(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def accumulate_keyword_blocks(
    blocks: list[dict[str, Any]],
    result: KeywordSet,
) -> int:
    """Fill *result* from exiftool *blocks*; returns the count of IPTC entries seen."""
    iptc_count = 0
    for block in blocks:
        for tag, field_name in KEYWORD_TAG_TO_FIELD:
            if tag not in block:
                continue
            values = _coerce_to_list(block[tag])
            getattr(result, field_name).extend(values)
            if tag == TAG_IPTC_KEYWORDS:
                iptc_count += len(values)
    return iptc_count


def _drop_iptc_cuts(values: list[str]) -> list[str]:
    """
    Drop each value that is only the IPTC cut of a longer keyword in *values*.

    A write keeps a long keyword whole in XMP-dc:Subject but cuts it to 64 bytes in IPTC:Keywords,
    and a read gathers both tags into one list. The cut copy is not a case duplicate of the whole,
    so it stayed as a second keyword, and the next save wrote it into XMP for good. Such a copy is
    dropped wherever it sits, which repairs the photos that older versions wrote it into. The price
    is a real keyword that happens to be exactly the cut of another one.
    """
    limit = IPTC_LIMITS_BY_NAME["keywords"]
    # In each way to type an accent: as a mark of its own it takes more bytes than in its letter, so
    # the cut leaves less of the keyword. A form that fits is no cut, but the keyword itself.
    cuts = {
        fold_key(_fit_bytes(form, limit))
        for value in values
        if len(value.encode("utf-8")) > limit
        for form in (value, *(unicodedata.normalize(way, value) for way in ("NFC", "NFD")))
        if len(form.encode("utf-8")) > limit
    }
    return [value for value in values if fold_key(value) not in cuts] if cuts else values


def dedup_keyword_set(keywords: KeywordSet) -> None:
    """Collapse the duplicates in every view of *keywords* in place, as the merge compares them."""
    keywords.subject = _drop_iptc_cuts(_dedup_preserving_first_case(keywords.subject))
    keywords.hierarchical = _dedup_preserving_first_case(keywords.hierarchical)
    keywords.weighted = _dedup_preserving_first_case(keywords.weighted)


def value_is_present(value: Any) -> bool:  # noqa: ANN401
    """Return True if an exiftool tag value carries any non-blank content."""
    if value is None:
        return False
    if isinstance(value, (list, tuple, set)):
        return any(str(item).strip() for item in value)
    return bool(str(value).strip())


def block_has_indicator(blocks: list[dict[str, Any]]) -> bool:
    """Return True if any indicator tag in the exiftool result blocks is populated."""
    for block in blocks:
        for tag in TAGGED_INDICATOR_TAGS:
            if value_is_present(block.get(tag)):
                return True
    return False


def is_sidecar_block(block: dict[str, Any]) -> bool:
    """Report whether an exiftool result block came from an XMP sidecar rather than the photo."""
    return str(block.get("SourceFile", "")).casefold().endswith(".xmp")


def sidecar_first(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Order exiftool result blocks so an XMP sidecar's answer wins over the image file's.

    The sidecar is the later copy: it is what every XMP-aware catalog reads, and the only thing a
    sidecar-mode run writes. Reading the image first let a stale caption in it shadow the one just
    written beside it. ``sorted`` is stable, so blocks on the same side keep exiftool's order.
    """
    return sorted(blocks, key=lambda block: not is_sidecar_block(block))


def keyword_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Pick the blocks one photo's keywords come from: its sidecar's alone, when it holds any.

    As Lightroom reads a RAW: the sidecar's keywords are the photo's. Taken from both, a set saved
    to the sidecar to replace the photo's own came back with them on the next read. A sidecar with
    no keyword tag at all is not trusted to say "none": a damaged one reads just the same, and must
    not hide what the photo carries.
    """
    sidecars = [
        block
        for block in blocks
        if is_sidecar_block(block) and any(tag in block for tag, _ in KEYWORD_TAG_TO_FIELD)
    ]
    return sidecars or blocks


def first_tag_value(blocks: list[dict[str, Any]], tags: tuple[str, ...]) -> str | None:
    """
    Return the first non-blank value across *blocks* for the first matching *tags* entry.

    Sidecar blocks are consulted before the image's own (see :func:`sidecar_first`).

    Emptiness is judged by :func:`value_is_present`, not by comparing against ``""``: an empty
    ``rdf:Bag`` comes back from exiftool as ``[]`` and a blank one as ``[" "]``, and either would
    otherwise count as content and shadow the fall-back tag that holds the real value.
    """
    ordered = sidecar_first(blocks)
    for tag in tags:
        for block in ordered:
            value = block.get(tag)
            if value_is_present(value):
                return format_metadata_value(value)
    return None


def readings_for_field(spec: FieldSpec, blocks: list[dict[str, Any]]) -> list[FieldReading]:
    """
    Collect one field's distinct values across the photo and its sidecar, best first.

    Distinct is the point: a photo credited the same way in XMP, EXIF, and IPTC is one line, while
    one whose EXIF copyright disagrees with its XMP rights is two, which is exactly the disagreement
    somebody runs ``show`` to find.
    """
    readings: list[FieldReading] = []
    seen: set[str] = set()
    for tag in spec.tags:
        for block in sidecar_first(blocks):
            value = block.get(tag)
            if not value_is_present(value):
                continue
            text = format_metadata_value(value)
            if text in seen:
                continue
            seen.add(text)
            readings.append(
                FieldReading(
                    label=spec.label,
                    value=text,
                    tag=tag,
                    source=SOURCE_SIDECAR if is_sidecar_block(block) else SOURCE_IMAGE,
                ),
            )
    return readings


def printable_tags(block: dict[str, Any]) -> dict[str, str]:
    """Flatten one exiftool result block to text, dropping its own key and any binary payload."""
    printable: dict[str, str] = {}
    for tag, value in block.items():
        if tag == "SourceFile":
            continue
        text = format_metadata_value(value)
        if not text.startswith(BINARY_MARKER):
            printable[tag] = text
    return printable


def winner_first(values: list[CaptionValue], winner: str | None) -> list[CaptionValue]:
    """
    Put the value :func:`first_tag_value` picked at the head of the per-file list.

    Which file answers is decided per tag, not per file: a photo's XMP-dc:Title outranks a sidecar
    carrying only IPTC:ObjectName, and ordering by file alone would invert that.
    """
    if winner is None:
        return values
    return sorted(values, key=lambda entry: entry.value != winner)


def first_caption(values: list[CaptionValue]) -> str | None:
    """Return the value in use for a caption field, or None when no file carries it."""
    return values[0].value if values else None


def caption_values(blocks: list[dict[str, Any]], tags: tuple[str, ...]) -> list[CaptionValue]:
    """Return one caption per file of *blocks* that carries one of *tags*, the one in use first."""
    ordered = sidecar_first(blocks)
    # One block is one file, so what is left inside it is the tag priority.
    per_file = [
        CaptionValue(
            value=value,
            source=SOURCE_SIDECAR if is_sidecar_block(block) else SOURCE_IMAGE,
        )
        for block in ordered
        if (value := first_tag_value([block], tags)) is not None
    ]
    return winner_first(per_file, first_tag_value(ordered, tags))


def caption_in_targets(
    values: Sequence[CaptionValue],
    targets: Iterable[WriteTarget],
) -> str | None:
    """
    Return the caption a save to *targets* finds already there, or None.

    A save into a sidecar counts the photo too, as --preserve-copyright does (see
    :meth:`FieldSources.held_by`). A save into the photo counts the photo alone: a JPEG of a
    RAW+JPEG pair shares IMG.xmp with its RAW, and the RAW's caption there is not on the JPEG.
    """
    sources: set[str] = set()
    for target in targets:
        sources |= {SOURCE_SIDECAR, SOURCE_IMAGE} if target.use_sidecar else {SOURCE_IMAGE}
    return next((entry.value for entry in values if entry.source in sources), None)


def extract_gps(blocks: list[dict[str, Any]]) -> str | None:
    """Return the first non-empty GPS position string from *blocks*, else None."""
    for block in blocks:
        value = block.get(TAG_GPS_POSITION)
        if value_is_present(value):
            return format_metadata_value(value)
    return None


def extract_named_tags(
    blocks: list[dict[str, Any]],
    tags: tuple[str, ...],
) -> dict[str, str]:
    """
    Collect non-blank string values for *tags* across all *blocks*.

    A tag present but blank (``""``, ``[]``, ``[" "]``) is skipped rather than collected as an empty
    string, so the image block and its sidecar can fill in for each other and the prompt never grows
    a dangling ``- Camera:`` line.
    """
    collected: dict[str, str] = {}
    for block in blocks:
        for tag in tags:
            value = block.get(tag)
            if value_is_present(value) and tag not in collected:
                collected[tag] = format_metadata_value(value)
    return collected


def extract_content_hash(blocks: list[dict[str, Any]]) -> str | None:
    """
    Return the image-data SHA256 from whichever block carries it, else None.

    Only the image file yields ImageDataHash; XMP sidecars have no image data, so a first-present
    scan across the blocks safely picks the image's hash.
    """
    for block in blocks:
        value = block.get(IMAGE_DATA_HASH_KEY)
        if value:
            return str(value)
    return None


def parse_exif_datetime(raw: str) -> datetime | None:
    """
    Parse EXIF's ``YYYY:MM:DD HH:MM:SS`` into a naive datetime, or None when it is unusable.

    Sub-second and offset suffixes are cut off rather than parsed: grouping photos into shoots only
    needs whole seconds, and a camera's clock is its own local time either way.
    """
    try:
        return datetime.strptime(raw.strip()[:19], "%Y:%m:%d %H:%M:%S")  # noqa: DTZ007 - camera local time
    except ValueError:
        return None


def _lookup(lowered: Mapping[str, Any], tag: str) -> Any:  # noqa: ANN401 - a JSON value.
    """
    Find *tag* in a block whose keys are lower case, as a read reports it.

    A read reports the family 0 group, so ``XMP-dc:Creator`` comes back as ``XMP:Creator`` and
    ``IFD0:Artist`` as ``EXIF:Artist``. A family 1 group with no simple mapping (``Canon:OwnerName``
    is ``MakerNotes:OwnerName``) matches the first non-blank tag of that name.
    """
    group, _sep, name = tag.rpartition(":")
    family = tag_family(tag).lower()
    if group and family in READ_FAMILIES:
        return lowered.get(f"{family}:{name.lower()}")
    suffix = f":{name.lower()}"
    return next(
        (
            value
            for key, value in lowered.items()
            if key.endswith(suffix) and value_is_present(value)
        ),
        None,
    )


def _block_values(block: dict[str, Any], tags: Sequence[str]) -> dict[str, str]:
    """Collect the non-blank value of each of *tags* in one block, keyed as asked for."""
    lowered = {str(key).lower(): value for key, value in block.items()}
    return {
        tag: format_metadata_value(value)
        for tag in tags
        if value_is_present(value := _lookup(lowered, tag))
    }


def field_values(blocks: list[dict[str, Any]], tags: Sequence[str]) -> FieldSources:
    """
    Collect what the image and its sidecar say for *tags*, keyed by the spelling asked for.

    This is what :meth:`~photo_tagger.fields.ExtraFields.resolve` fills a notice from.
    """
    image: dict[str, str] = {}
    sidecar: dict[str, str] = {}
    for block in blocks:
        found = _block_values(block, tags)
        target = sidecar if is_sidecar_block(block) else image
        target |= {tag: value for tag, value in found.items() if tag not in target}
    return FieldSources(image=image, sidecar=sidecar)


def sidecar_writable[V](tags: Mapping[str, V]) -> dict[str, V]:
    """Keep the extra tags an XMP sidecar can actually carry."""
    return {tag: value for tag, value in tags.items() if tag_family(tag) in SIDECAR_FAMILIES}


def sidecar_can_hold(tags: Mapping[str, str]) -> bool:
    """Say whether an XMP sidecar can carry any of *tags* (EXIF and IPTC it cannot)."""
    return bool(sidecar_writable(tags))


def _set_field(
    payload: dict[str, str | list[str]],
    spec: MetadataField,
    value: str | list[str],
    *,
    use_sidecar: bool,
) -> None:
    """Put *value* in each tag of *spec* the target holds: XMP always, mirrors when embedded."""
    for tag in spec.xmp_tags if use_sidecar else (*spec.xmp_tags, *spec.embedded_tags):
        payload[tag] = value


# What XML 1.0 cannot hold, so neither can XMP: ExifTool writes "." or "?" in its place.
# cspell:ignore ufffe uffff - two characters, not words
_NOT_IN_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _storable(text: str | None) -> str | None:
    """
    Drop the characters XMP cannot hold from *text*; None when they were all it had.

    A value with one never read back as it was sent, so each save wrote the file again. In EXIF, a
    NUL cut off the rest of the description. Nothing but such characters is no value, and not "",
    which would delete what the file holds.
    """
    if text is None:
        return None
    kept = _NOT_IN_XML.sub("", text)
    return kept if kept == text or kept.strip() else None


def _storable_keywords(keywords: KeywordSet) -> KeywordSet:
    """Return *keywords* as XMP can hold them: two that differ in a dropped character are one."""
    views = {view.name: getattr(keywords, view.name) for view in KEYWORD_VIEWS}
    kept = {
        name: [text for value in values if (text := _storable(value)) is not None]
        for name, values in views.items()
    }
    if kept == views:
        return keywords
    clean = KeywordSet(**kept, replace=keywords.replace)
    dedup_keyword_set(clean)
    return clean


def build_write_payload(
    keywords: KeywordSet,
    description: str | None,
    title: str | None,
    *,
    use_sidecar: bool,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str | list[str]]:
    """
    Build the exiftool tag map that write_metadata will apply.

    *use_sidecar* decides whether EXIF tags belong in the payload: a sidecar holds XMP and nothing
    else, so they are only written when the target is the photo itself.

    *extra* is the resolved copyright and ``--set`` tags (see :mod:`photo_tagger.fields`). It is
    applied last, so a user who names a tag by hand overrides what the generated fields put there.
    """
    keywords = _storable_keywords(keywords)
    payload: dict[str, str | list[str]] = {}
    # A replacing set writes every view, an empty one as "" (ExifTool's delete), so nothing of the
    # file's old keywords survives beside the new ones. A merging set writes only what it holds.
    clear: str | list[str] | None = "" if keywords.replace else None
    for view in KEYWORD_VIEWS:
        if (values := getattr(keywords, view.name) or clear) is not None:
            _set_field(payload, view, values, use_sidecar=use_sidecar)
    # "" clears the field, as ExifTool deletes a tag set to ""; None leaves it alone.
    for spec, caption in ((DESCRIPTION_FIELD, description), (TITLE_FIELD, title)):
        if (value := _storable(caption)) is not None:
            _set_field(payload, spec, value, use_sidecar=use_sidecar)
    if extra:
        held = sidecar_writable(extra) if use_sidecar else extra
        named = {tag: kept for tag, text in held.items() if (kept := _storable(text)) is not None}
        # A hand-named tag replaces the generated one it names, whatever its spelling:
        # "xmp-dc:title" or "Title" against "XMP-dc:Title-x-default". With both kept, the two values
        # fought and the file was rewritten on every run.
        payload = {
            tag: value
            for tag, value in payload.items()
            if not any(names_tag(by_hand, tag) for by_hand in named)
        }
        payload.update(one_spelling_each(named))
    return payload


def one_spelling_each[V](tags: Mapping[str, V]) -> dict[str, V]:
    """
    Keep one entry per tag of *tags*, the last given, as a repeated flag would.

    --copyright writes XMP-dc:Rights-x-default, and a --set of XMP-dc:Rights names the same tag:
    both kept, the two values fought and the file was rewritten on every run. Only the spelling
    is compared: two namespaces that read back as one key (XMP-dc:Rights, XMP-other:Rights) are
    two tags.
    """
    unique = {tag_spelling(tag): (tag, value) for tag, value in tags.items()}
    return dict(unique.values())


def writable_in(target: Path, tags: Mapping[str, str | list[str]]) -> dict[str, str | list[str]]:
    """Keep the tags *target*'s file type can hold."""
    unwritable = UNWRITABLE_GROUPS.get(target.suffix.lower(), frozenset())
    return {tag: value for tag, value in tags.items() if tag_family(tag) not in unwritable}


def _fit_bytes(text: str, limit: int) -> str:
    """Cut *text* to at most *limit* bytes of UTF-8, never inside a character."""
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def fit_iptc(payload: Mapping[str, str | list[str]]) -> dict[str, str | list[str]]:
    """Cut every IPTC value in *payload* to its dataset's limit."""
    fitted: dict[str, str | list[str]] = {}
    for tag, value in payload.items():
        if not isinstance(value, str | list):
            fitted[tag] = value  # a number carried over from the file, never too long
            continue
        name = tag.rpartition(":")[2].casefold()
        limit = IPTC_LIMITS_BY_NAME.get(name) if tag_family(tag) == "IPTC" else None
        if limit is None:
            fitted[tag] = value
        elif isinstance(value, list):
            # Two long values that share their first bytes become one entry, not a duplicate.
            fitted[tag] = list(
                dict.fromkeys(
                    _fit_bytes(item, limit) if isinstance(item, str) else item for item in value
                ),
            )
        else:
            fitted[tag] = _fit_bytes(value, limit)
    return fitted


def _is_binary_placeholder(value: Any) -> bool:  # noqa: ANN401 - an exiftool value of any JSON type.
    """Say whether *value* is ExifTool's placeholder for binary data, never written back."""
    return isinstance(value, str) and value.startswith("(Binary data ")


def _to_latin_bytes(text: str) -> bytes:
    """
    Re-encode *text* back to raw bytes using cp1252 with latin-1 fallback for 0x80..0x9F.

    UTF-8 byte sequences for characters like ``Ł`` (``0xC5 0x81``), ``č`` (``0xC4 0x8D``), or ``Đ``
    (``0xC4 0x90``) contain bytes undefined in cp1252, which ExifTool passes through as U+0081 etc.
    """
    out = bytearray()
    for char in text:
        try:
            out.extend(char.encode("cp1252"))
        except UnicodeEncodeError:
            out.extend(char.encode("latin-1"))
    return out.take_bytes()


# In Latin-1, the bytes of an accented letter and the marks after it can be one letter in UTF-8. The
# word shows that the text is Latin-1: "MALMÖ…" would end in an Armenian letter, "Café »" in a lone
# Chinese one, and none is written there. Only the marks that follow a word count. Left out are the
# pairs that UTF-8 text does have: the leads of Greek, Cyrillic, and Hebrew letters ("Î" to "Ñ", the
# times sign), "⅓" ("â"), a "»" before a capital (the apostrophe that Hawaiian writes), and "…" with
# a single quote after a small letter ("Gin酒"). A small letter counts only after another one, as a
# capital does stand right before such letters ("S텔", "TV頻").
_LATIN_READ_AS_UTF8 = re.compile(
    # A phonetic letter never comes after two plain capitals, whatever the mark was.
    "[A-Z]{2}(?:É[^\x00-\x7f]|Ê[^\x00-\x7f°-¿]"
    "|[È-ÍÒ-ÖØ-Û](?:[«®\xb4\u2018\u2019“”•\u2013\u2014™…\xa0]|»(?![A-Z])))"
    "|[a-z][ã-ï](?:…[”»]|\xa0[«»“\u2013\u2014…])"
    # Not after "ã", "ç", or "è": "omgㅠ", "Sony研", and "Miso蠔" are real Korean, Japanese, and
    # Chinese text.
    "|[a-z][ä-æé-ï](?:…[\xa0\u2013\u2014]|\xa0”)"
    # A Syriac, Thaana, or N'Ko letter never comes right after a Latin one, and neither does a
    # Samaritan or Mongolian one or a Korean vowel part ("Là »", "Já…”").
    "|[A-Za-z](?:[Ü-ß]|[àá][…\xa0])[^\x00-\x7f]",
)


def _recovered(value: Any) -> Any:  # noqa: ANN401 - an exiftool value of any JSON type.
    """
    Undo a UTF-8 value read as Latin-1, as some tools write UTF-8 IPTC without the marker.

    ExifTool then reads "José" as "JosÃ©". Re-encoding that as UTF-8 would keep the garbled text for
    good, so a value that decodes cleanly as UTF-8 once taken back to bytes is taken as UTF-8. Real
    Latin-1 rarely decodes: an accented letter must come right before a punctuation mark, or a
    small one before two (see :data:`_LATIN_READ_AS_UTF8`). Any other foreign letter in the value
    shows that it is UTF-8 after all, as in an Urdu caption that ends in "BBC" and a full stop.
    """
    if isinstance(value, list):
        return [_recovered(item) for item in value]
    if not isinstance(value, str) or value.isascii():
        return value
    try:
        text = _to_latin_bytes(value).decode("utf-8")
    except UnicodeError:
        return value
    return value if _LATIN_READ_AS_UTF8.sub("", value).isascii() else text


def with_utf8_iptc(block: dict[str, Any]) -> dict[str, Any]:
    """
    Return *block* with the IPTC text that another tool wrote as UTF-8 without the marker repaired.

    Each read that enters the program passes here, so the keywords a save merges, the caption in the
    prompt, and the fields of the window agree. *block* must come from a read that asked for the
    marker (:data:`IPTC_CHARSET_TAG`): a block that names a character set is read as it says.
    """
    if IPTC_CHARSET_TAG in block:
        return block
    return {
        tag: _recovered(value) if tag.startswith(_IPTC_PREFIX) else value
        for tag, value in block.items()
    }


def iptc_recoding(
    pending: Mapping[str, str | list[str]],
    current: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """
    Return the tags that switch *current*'s IPTC block to UTF-8, or nothing when none is needed.

    Without the CodedCharacterSet marker ExifTool writes IPTC as Latin-1, where a name like "Łukasz"
    becomes "?ukasz". The marker alone would make the values already in the file read wrong, so each
    of them is written again with it, in the same call: the block is re-encoded whole. Needed only
    when a new IPTC value is not plain ASCII and the block is not UTF-8 yet. Nothing is re-encoded
    when the block could not be read, since the marker alone would garble what is there. *current*
    has its marker-less UTF-8 repaired already (see :func:`with_utf8_iptc`).
    """
    if current is None or current.get(IPTC_CHARSET_TAG) in IPTC_UTF8_VALUES:
        return {}
    iptc_values = [
        *(value if isinstance(value, list) else [value])
        for tag, value in pending.items()
        if tag_family(tag) == "IPTC"
    ]
    if all(str(item).isascii() for item in iptc_values):
        return {}
    # By the key a read reports, so a --set in another spelling (IPTC:IPTCApplication:Headline)
    # still counts as the Headline written: copied back from the old block, it would win over it.
    written = {(_read_key(tag) or tag).casefold() for tag in pending}
    candidates = {
        tag: value
        for tag, value in current.items()
        if tag.startswith(_IPTC_PREFIX) and tag.casefold() not in written
    }
    if unknown := sorted(
        tag
        for tag, value in candidates.items()
        if tag.partition(":")[2].casefold() not in IPTC_LIMITS_BY_NAME
        and tag.partition(":")[2] not in IPTC_STRUCTURAL
        # Each item of a list: str() of a list escapes a non-ASCII character into ASCII.
        and not all(str(item).isascii() for item in (value if isinstance(value, list) else [value]))
    ):
        # Re-encoded, a Latin-1 value grows, and with no known limit it could be cut mid-word or
        # refused. The block stays as it is; only a non-ASCII value of this write may lose a
        # character there. A keyword or caption is whole in its XMP tag all the same.
        logger.warning("iptc_block_not_recoded", tags=unknown)
        return {}
    kept = {
        tag: value
        for tag, value in current.items()
        if tag.startswith(_IPTC_PREFIX)
        and tag.partition(":")[2] not in IPTC_STRUCTURAL
        and tag.casefold() not in written
        and not _is_binary_placeholder(value)
    }
    fitted = fit_iptc(kept)
    if fitted != kept:
        logger.warning(
            "iptc_values_cut_to_fit_utf8",
            tags=sorted(t for t in kept if fitted[t] != kept[t]),
        )
    return {IPTC_CHARSET_TAG: "UTF8", **fitted}


def _mirrored(tag: str, written: set[str]) -> bool:
    """Say whether IPTC *tag* has its XMP partner among the *written* read keys (casefolded)."""
    partner = IPTC_XMP_MIRRORS.get((_read_key(tag) or tag).casefold())
    return partner is not None and partner in written


def iptc_digest_refresh(
    payload: Mapping[str, str | list[str]],
    pending: Mapping[str, str | list[str]],
    current: Mapping[str, Any] | None,
) -> dict[str, str]:
    """
    Return the tag that keeps *current*'s IPTC digest current, or nothing when it must stay.

    ExifTool leaves the stored digest as it is, so a write that changed IPTC made Lightroom take the
    block as edited by another program. A refresh tells Lightroom that IPTC and XMP agree, so it is
    done only when that holds: the digest matched before the write, and each IPTC tag the write
    changes has its XMP partner in *payload*. A ``--set IPTC:City`` alone keeps the digest stale,
    so Lightroom still reads the new city from IPTC. A stale digest also stays stale: it says that
    another program changed the IPTC. A file with no digest gets none, and a digest that *payload*
    names (a ``--set`` by hand) wins.
    """
    if current is None:
        return {}
    iptc = [tag for tag in pending if tag_family(tag) == "IPTC"]
    written = {key.casefold() for tag in payload if (key := _read_key(tag))}
    name = TAG_IPTC_DIGEST.rpartition(":")[2].casefold()
    if (
        not iptc
        or not all(_mirrored(tag, written) for tag in iptc)
        or any(tag.casefold().rpartition(":")[2] == name for tag in payload)
    ):
        return {}
    stored = current.get(TAG_IPTC_DIGEST)
    if not stored or stored != current.get(TAG_CURRENT_IPTC_DIGEST):
        return {}
    return {TAG_IPTC_DIGEST: IPTC_DIGEST_NEW}


def software_stamp(
    payload: Mapping[str, str | list[str]],
    *,
    use_sidecar: bool,
) -> dict[str, str]:
    """
    Return the tag that names photo-tagger as the program behind a save.

    Empty for a sidecar, which holds XMP only, and when *payload* already names the tag (a ``--set``
    by hand wins).
    """
    if use_sidecar or any(
        tag.casefold().rpartition(":")[2] == "processingsoftware" for tag in payload
    ):
        return {}
    return {TAG_EXIF_PROCESSING_SOFTWARE: SOFTWARE_AGENT}


def history_event_param(when: datetime) -> str:
    """
    Return the ExifTool argument that appends one save to the file's ``xmpMM:History``.

    The event reads the way Lightroom logs a metadata save. The history is a list, so it goes in
    as a parameter with ``+=``: pyexiftool's tag map can only replace a tag.

    Examples:
        >>> history_event_param(datetime(2026, 9, 24, 10, 0, tzinfo=UTC)).startswith(
        ...     "-XMP-xmpMM:History+={Action=saved,When=2026-09-24T10:00:00+00:00,"
        ... )
        True
    """
    return (
        f"-XMP-xmpMM:History+={{Action=saved,When={when.isoformat(timespec='seconds')},"
        f"SoftwareAgent={SOFTWARE_AGENT},Changed=/metadata}}"
    )


def _read_key(tag: str) -> str | None:
    """
    Return the key a read reports *tag* under (``XMP-dc:Title`` is ``XMP:Title``), or None.

    The default-language spelling reads back without its suffix: ``XMP-dc:Title-x-default`` is
    ``XMP:Title``.
    """
    _group, _sep, name = without_lang_default(tag).rpartition(":")
    family = READ_GROUPS.get(tag_family(tag))
    return f"{family}:{name}" if family and name else None


def _as_values(value: Any) -> list[str]:  # noqa: ANN401 - an exiftool value of any JSON type.
    """
    Normalize a tag value for comparison: a list of strings, blanks dropped.

    A read returns a one-item list as a plain string and a boolean as ``True``, while the payload
    spells them ``["Duck"]`` and ``"True"``. An empty result also stands for a blank write, which is
    how ExifTool deletes a tag, so "delete" matches a tag that is not there.
    """
    if value is None:
        return []
    return _coerce_to_list(value)


def changed_payload(
    payload: dict[str, str | list[str]],
    current: Mapping[str, Any],
    *,
    use_sidecar: bool,
) -> dict[str, str | list[str]]:
    """
    Keep the entries of *payload* that differ from *current*, the target's own values.

    A tag the read cannot compare (see :func:`_comparable_keys`) stays in the payload. A sidecar
    drops the IPTC mirrors of the keywords and the title (it holds XMP only), so they never read
    back and cannot change it.

    Nothing is left when *current* lacks only what its other tags already say (see
    :func:`_already_said`). Lightroom drops those copies on each save, and a write that only put
    them back moved the mtime of a photo with no new value.
    """
    if use_sidecar:
        payload = dict(sidecar_writable(payload))
    keys = _comparable_keys(payload)
    known = {key.casefold(): value for key, value in current.items()}
    changed = {
        tag: value
        for tag, value in payload.items()
        if (key := keys[tag]) is None or _as_values(known.get(key)) != _as_values(value)
    }
    held = {key: payload[tag] for tag, key in keys.items() if key and tag not in changed}
    if all(
        (key := keys[tag]) and _already_said(tag, value, _as_values(known.get(key)), key, held)
        for tag, value in changed.items()
    ):
        return {}
    return changed


def _already_said(
    tag: str,
    value: str | list[str],
    found: list[str],
    key: str,
    held: Mapping[str, str | list[str]],
) -> bool:
    """
    Say whether the file lacks *value* only as a copy of what its other values already say.

    True for a missing copy of a main tag in *held*, the values the file has as asked, by read key.
    A copy that is there with another value is stale, so it is no such case. Also true for a keyword
    hierarchy that lacks only the shorter paths of its own entries: "Animal|Bird" beside
    "Animal|Bird|Duck". A lone "Animal" is no path but a keyword of its own, so it is never implied.
    """
    if key == TAG_XMP_HIERARCHICAL_SUBJECT.casefold():
        present = {fold_key(entry) for entry in found}
        implied = {
            entry[:end]
            for entry in present
            for end, character in enumerate(entry)
            if character == "|" and "|" in entry[:end]
        } - present
        return [entry for entry in _as_values(value) if fold_key(entry) not in implied] == found
    return not found and any(
        fit_iptc({tag: _as_values(held[main])}) == fit_iptc({tag: _as_values(value)})
        for main in MAIN_TAGS_OF_COPY.get(key, ())
        if main in held
    )


def unkept_tags(
    payload: dict[str, str | list[str]],
    current: Mapping[str, Any],
    *,
    use_sidecar: bool,
) -> tuple[list[str], list[str]]:
    """
    Compare *payload* with *current*, read back after the write: the tags lost, then the altered.

    ExifTool drops some values without a warning (an EXIF tag in a PNG, say), and the next run then
    writes them again, forever. A lost tag is one with a value that reads back empty. A value that
    reads back different is no loss: ExifTool normalizes on read ("true" is "True", a date's dashes
    turn to colons), strips trailing blanks, and cuts IPTC keywords to 64 bytes. Only a tag the
    read can tell apart counts: a tag that :func:`changed_payload` keeps because it cannot compare
    it is no evidence either way.
    """
    if use_sidecar:
        payload = dict(sidecar_writable(payload))
    keys = _comparable_keys(payload)
    known = {key.casefold(): value for key, value in current.items()}
    lost: list[str] = []
    altered: list[str] = []
    for tag, value in sorted(payload.items()):
        if (key := keys[tag]) is None:
            continue
        wanted, found = _as_values(value), _as_values(known.get(key))
        if wanted and not found:
            lost.append(tag)
        elif found != wanted:
            altered.append(tag)
    return lost, altered


def _comparable_keys(payload: Mapping[str, str | list[str]]) -> dict[str, str | None]:
    """
    Map each tag of *payload* to the key it reads back under, or None when a read cannot tell.

    Tag names are case-insensitive to ExifTool, so ``xmp-dc:rights`` reads back as XMP:Rights. Two
    tags that read back under one key (two XMP namespaces with the same tag name) cannot be told
    apart, so neither gets a key.
    """
    keys = {tag: key.casefold() if (key := _read_key(tag)) else None for tag in payload}
    counts: dict[str | None, int] = {}
    for key in keys.values():
        counts[key] = counts.get(key, 0) + 1
    return {tag: key if key is not None and counts[key] == 1 else None for tag, key in keys.items()}


def read_list(payload: Mapping[str, str | list[str]]) -> list[str]:
    """
    Name what to read before a write: the payload's comparable tags, plus IPTC:all if writing IPTC.

    A write of IPTC also reads the stored and the real digest (see :func:`iptc_digest_refresh`).

    Only tags with a recognized metadata family are queried (see :func:`_read_key`). Passing an
    ungrouped ``--set`` name directly to ``get_tags`` as ``-<name>`` would let ExifTool interpret an
    option name (such as ``restore_original``) as a CLI flag during the read pass.
    """
    # A read names a lang-alt tag without its language: "XMP-dc:Title-x-default" finds nothing.
    tags = [without_lang_default(tag) for tag in payload if _read_key(tag) is not None]
    if any(tag_family(tag) == "IPTC" for tag in tags):
        tags.extend(("IPTC:all", TAG_IPTC_DIGEST, TAG_CURRENT_IPTC_DIGEST))
    return tags


def _escape_value(value: object) -> str:
    """Spell *value* as HTML entities, the form ExifTool's ``-E`` option decodes."""
    text = html.escape(str(value), quote=False).replace("\n", "&#xa;").replace("\r", "&#xd;")
    return f"&#x20;{text[1:]}" if text.startswith(" ") else text


def _needs_escape(value: object) -> bool:
    """Report whether *value* (or any item of a list) holds CR or LF, or starts with a space."""
    if isinstance(value, (list, tuple, set)):
        return any(_needs_escape(item) for item in value)
    text = str(value)
    return "\n" in text or "\r" in text or text.startswith(" ")


def escaped_for_arguments(set_kwargs: dict[str, Any]) -> dict[str, Any]:
    """
    Return *set_kwargs* safe to send when a value holds a line break or starts with a space.

    pyexiftool hands ExifTool one argument per line, so a line break inside a value ends it and
    turns the rest into arguments of their own: ``ok`` then ``-EXIF:all=`` wipes the EXIF block.
    With ``-E`` every value is read as HTML, so each one is escaped and a break is ``&#xa;``.

    ExifTool also drops one space after the ``=`` of such a line. The file then never held the value
    asked for, and each later run wrote it again.
    """
    tags: Mapping[str, Any] = set_kwargs["tags"]
    if not any(_needs_escape(value) for value in tags.values()):
        return set_kwargs
    escaped = {
        tag: [_escape_value(item) for item in value]
        if isinstance(value, list)
        else _escape_value(str(value))
        for tag, value in tags.items()
    }
    return {**set_kwargs, "tags": escaped, "params": [*set_kwargs.get("params", []), "-E"]}
