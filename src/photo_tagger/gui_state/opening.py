"""What opening a photo reads from its file, and how the result lands on the photo."""

from dataclasses import dataclass

from photo_tagger.gui_state.items import (
    FAILED,
    MetadataSnapshot,
    PhotoItem,
    normalized_text,
    note_edits_against_file,
)
from photo_tagger.gui_state.keyword_view import (
    keyword_lines,
    keywords_to_text,
    parse_keyword_lines,
)
from photo_tagger.metadata.codec import CaptionValue, FieldSources, ImageContext, first_caption
from photo_tagger.metadata.tags import FIELD_DESCRIPTION, FIELD_TITLE


@dataclass(frozen=True, slots=True)
class OpenNeeds:
    """Which reads opening a photo still owes; a photo opened before owes none."""

    load: bool = False
    captions: bool = False
    fields: bool = False
    sources: bool = False

    @property
    def any(self) -> bool:
        """Say whether there is anything to read at all."""
        return self.load or self.captions or self.fields or self.sources


def open_needs(item: PhotoItem) -> OpenNeeds:
    """Name the reads *item* still needs before the detail pane can show it."""
    return OpenNeeds(
        load=not item.loaded,
        captions=not item.caption_sources_read,
        fields=not item.field_sources_read,
        sources=not item.sources_read,
    )


@dataclass(frozen=True, slots=True)
class OpenReads:
    """
    What a background read found in a photo's file, for :func:`apply_open_reads`.

    A part is None when it was not read. The worker hands this to the UI thread, so it never touches
    a PhotoItem itself.
    """

    # The existing metadata, from the strict read. None when it failed.
    context: ImageContext | None = None
    # Why the strict read failed: a photo not read before then opens with saving held back.
    unreadable: str | None = None
    captions: dict[str, list[CaptionValue]] | None = None
    field_sources: FieldSources | None = None
    sources: list[str] | None = None
    # Why ExifTool itself failed (missing, too old, not starting). The parts read before stand.
    failure: str | None = None


def apply_open_reads(item: PhotoItem, reads: OpenReads) -> None:
    """
    Fold *reads* into *item*, part by part, leaving alone what the photo already has.

    Each part lands only when the photo still needs it, so a result that arrives after another path
    read the same thing changes nothing.
    """
    if not item.loaded:
        if reads.context is not None:
            _apply_context(item, reads.context, reads.captions or {})
        elif reads.unreadable is not None:
            item.metadata_unreadable = True
            item.error = reads.unreadable
    if reads.captions is not None and not item.caption_sources_read:
        item.existing_caption_sources = reads.captions
        item.caption_sources_read = True
    if reads.field_sources is not None and not item.field_sources_read:
        item.field_sources = reads.field_sources
        item.field_sources_read = True
    if reads.sources is not None and not item.sources_read:
        item.existing_sources = reads.sources
        item.sources_read = True
    if reads.failure is not None and not item.loaded:
        # The photo still opens, with saving held back, as for one whose metadata is unreadable.
        item.metadata_unreadable = True
        item.error = reads.failure


def _apply_context(
    item: PhotoItem,
    context: ImageContext,
    captions: dict[str, list[CaptionValue]],
) -> None:
    """Take the existing metadata of a photo read for the first time (or again after a save)."""
    if item.metadata_unreadable and item.status != FAILED:
        item.error = ""  # why the last read failed
    item.metadata_unreadable = False
    # Every caption value, not just the winning one: the pane names what a sidecar shadows.
    item.existing_caption_sources = captions
    item.caption_sources_read = True
    title = first_caption(captions.get(FIELD_TITLE, []))
    description = first_caption(captions.get(FIELD_DESCRIPTION, []))
    item.disk = MetadataSnapshot(
        title=title,
        description=description,
        keywords=context.existing_keywords,
        copyright=context.existing_copyright,
    )
    item.field_sources = context.field_sources
    item.field_sources_read = True
    item.loaded = True
    file_keywords = parse_keyword_lines(keywords_to_text(keyword_lines(context.existing_keywords)))
    if item.compare_on_load:
        note_edits_against_file(
            item,
            title=title or "",
            description=description or "",
            keywords=file_keywords,
        )
    if not item.has_proposal and not item.working_seeded and not item.edited:
        # Seed the editable copy from the existing values so a file can be edited and saved
        # without generating first. Same rendering as the Existing column, so the two match.
        # Once only: a save marks the photo for a reread, and that reread must not put the
        # file's values over edits made since.
        item.working_seeded = True
        # Normalized as the pane's commit normalizes, or merely viewing a photo whose camera
        # padded its caption with spaces would count as an edit.
        item.title = normalized_text(title)
        item.description = normalized_text(description)
        item.keywords = file_keywords
