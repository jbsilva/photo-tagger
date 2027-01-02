"""The state of one photo in the window, and the proposal a generation hands it."""

import re
from dataclasses import dataclass, field, replace
lazy from collections.abc import Iterable
lazy from pathlib import Path

from photo_tagger.gui_state.keyword_view import (
    normalize_keyword_lines,
)
from photo_tagger.metadata import (
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    CaptionValue,
    FieldSources,
)
from photo_tagger.models import KeywordSet
from photo_tagger.script_guard import find_foreign_script
lazy from photo_tagger.vocabulary import Vocabulary


# Per-photo status values, shown as an icon/word in the tree.
PENDING = "pending"  # added, not yet generated


WORKING = "working"  # generation in flight


READY = "ready"  # a proposal is available to review


SAVED = "saved"  # written to the file


FAILED = "failed"  # generation or save failed


# Every line break a caption can hold. str.splitlines() knows more, but Qt keeps those as they are.
_LINE_BREAK = re.compile("\r\n|[\r\u2028\u2029]")


@dataclass(frozen=True, slots=True)
class MetadataSnapshot:
    """
    What the photo's files hold, as last read or written: the disk side of a photo's state.

    None means the field is not on the file (or was not read yet); "" is a field read as empty.
    """

    title: str | None = None
    description: str | None = None
    keywords: KeywordSet = field(default_factory=KeywordSet)
    copyright: str | None = None


@dataclass(frozen=True, slots=True)
class ProposalSnapshot:
    """
    What the model proposed, as the window first showed it.

    A save tells the keyword lines typed by hand from the model's by it, and telemetry counts what
    was changed by hand before a save against it (the counts leave the machine, never the text).
    *at* is a monotonic clock reading, None when it was not stamped.
    """

    title: str = ""
    description: str = ""
    keywords: tuple[str, ...] = ()
    at: float | None = None


@dataclass(frozen=True, slots=True)
class EditableMetadata:
    """The editable working copy of a photo, the draft a save writes."""

    title: str
    description: str
    keywords: tuple[str, ...]


@dataclass(slots=True)
class PhotoItem:
    """
    Mutable per-photo state shared between the file tree and the detail pane.

    Its state has four parts. ``disk`` is what the file holds, as last read or written. ``proposal``
    is what the model proposed, None until the photo is generated. ``title``, ``description``, and
    ``keywords`` are the draft, the editable working copy a save writes (``draft`` snapshots it);
    it is seeded from a :class:`Proposal`, or from the file when the user opens a photo without
    generating. ``edited_fields`` names the draft's fields changed by hand. The questions the window
    asks of a photo (:attr:`needs_close_prompt` and the rest) are answered from these parts alone.

    The trailing read-context fields (``camera_info``/``location_tags``/``gps_position``) and the
    token/timing counters are captured when a proposal is generated and feed the CSV export; they
    stay empty for photos that were never generated.

    ``hint`` is the photographer's note for the model, typed in the detail pane. It is a generation
    input, not metadata: it rides along in the prompt whenever this photo is generated and is never
    written to the file.
    """

    path: Path
    selected: bool = True
    status: str = PENDING
    error: str = ""
    permanent_failure: bool = False
    # The photo's save failed, not its generation: the proposal (and any hand edits) are still
    # there to save again. Retry Failed regenerates, so it leaves these photos alone; asking the
    # model again would replace the user's edits.
    save_failed: bool = False
    # The status a run found the photo in, put back if the run is cancelled before reaching it.
    status_before_run: str = ""
    hint: str = ""
    loaded: bool = False
    # Which of the editable title, description, and keywords were changed by hand since the last
    # proposal, or since a save that wrote them. Close asks about these too, and a reload from disk
    # must not overwrite them.
    edited_fields: set[str] = field(default_factory=set)
    # Hand edits a save wrote but the file did not fully take: a clear that reached only the
    # sidecar, or a deleted keyword that a merge kept. Other save options can still finish them, so
    # the next save writes these fields too. Close does not ask about them: they count as saved.
    unfinished_fields: set[str] = field(default_factory=set)
    # Counts hand edits, so a save that finishes after a newer edit knows it did not write it.
    edit_revision: int = 0
    # An undo changed the file under a hand-edited photo: on the next read, every field whose
    # editable text differs from the file's counts as edited again (and no other).
    compare_on_load: bool = False
    # The editable copy was filled from the file once. A save marks the photo for a reread of its
    # existing metadata, and that reread must not fill the editable copy a second time.
    working_seeded: bool = False
    # The photo's own metadata could not be read. A save would then replace what the file holds
    # (keywords, captions, notice) with only what the window knows, so the photo is not saved.
    metadata_unreadable: bool = False
    # Which indicator fields (title/description/keywords) the file already carries. None means
    # the background metadata scan has not reported yet; a set (possibly empty) means it has.
    known_fields: set[str] | None = None
    disk: MetadataSnapshot = field(default_factory=MetadataSnapshot)
    # The tags a copyright template reads (the capture date, the name and notice already there),
    # read with the existing metadata. They fill the notice the detail pane says a save writes,
    # before the photo is ever generated.
    field_sources: FieldSources = field(default_factory=FieldSources)
    # Apart from ``loaded``: a proposal fills the existing metadata but not these tags, so a photo
    # generated before it was opened still needs them read.
    field_sources_read: bool = False
    existing_sources: list[str] = field(default_factory=list)
    # Every title and description found, per field, the one in use first. What it adds over the two
    # fields above is the value a sidecar shadows, which the detail pane names rather than hide.
    existing_caption_sources: dict[str, list[CaptionValue]] = field(default_factory=dict)
    caption_sources_read: bool = False
    sources_read: bool = False
    # Which files hold each field after the saves since the last read, as far as a save can tell. A
    # clear is over once it reached them all, also when the photo was not opened again in between.
    holders_after_save: dict[str, set[str]] = field(default_factory=dict)
    # Counts the times what was read of the file stopped being current (a save, an undo, new
    # template tags). A read still in flight from before then must not land on the photo.
    reads_epoch: int = 0
    # Whether an XMP sidecar sits beside the photo, as far as the metadata scan or a save has seen.
    # The Type column, its sort, and the grid's badge only read it: a look at the disk on a paint
    # is thousands of calls over a network share, on the UI thread.
    has_sidecar: bool = False
    proposal: ProposalSnapshot | None = None
    from_cache: bool = False
    title: str = ""
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    camera_info: dict[str, str] = field(default_factory=dict)
    location_tags: dict[str, str] = field(default_factory=dict)
    gps_position: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    seconds: float = 0.0
    # Mixed-script bits of the generated text, carried over from the proposal so the detail pane
    # can point at them. Cleared when the photo is generated again.
    foreign_terms: list[str] = field(default_factory=list)
    hinted: bool = False

    @property
    def edited(self) -> bool:
        """Whether a hand edit is not on the file yet: close asks, a reload leaves it."""
        return bool(self.edited_fields)

    @property
    def fields_to_save(self) -> set[str]:
        """Name the fields a save has a hand edit to write for, one it could not finish included."""
        return self.edited_fields | self.unfinished_fields

    @property
    def has_proposal(self) -> bool:
        """Whether the model proposed metadata for the photo in this session."""
        return self.proposal is not None

    @property
    def proposed_keywords(self) -> tuple[str, ...]:
        """The keyword lines the model proposed; any other line was read or typed by hand."""
        return self.proposal.keywords if self.proposal is not None else ()

    @property
    def draft(self) -> EditableMetadata:
        """Snapshot the editable working copy: the title, description, and keywords to save."""
        return EditableMetadata(self.title, self.description, tuple(self.keywords))

    @property
    def fields_changed_by_hand(self) -> set[str]:
        """
        Name the fields whose text is not the proposal's, also once a save wrote them.

        Empty for a photo with no proposal: ``edited_fields`` alone knows what was typed there.
        """
        if self.proposal is None:
            return set()
        return {
            name
            for name, text, proposed in (
                (FIELD_TITLE, self.title, self.proposal.title),
                (FIELD_DESCRIPTION, self.description, self.proposal.description),
                (FIELD_KEYWORDS, tuple(self.keywords), self.proposal.keywords),
            )
            if text != proposed
        }

    @property
    def is_dirty_vs_disk(self) -> bool:
        """
        Whether the draft holds a hand edit the file may not hold.

        A photo an undo changed under a hand edit counts too, until it is read again: only then does
        it learn which fields differ from the file (see :func:`note_edits_against_file`).
        """
        return self.edited or self.compare_on_load

    @property
    def has_unapplied_proposal(self) -> bool:
        """Whether the model's proposal is still only in the window: proposed, and not saved."""
        return self.has_proposal and self.status != SAVED

    @property
    def needs_close_prompt(self) -> bool:
        """Whether dropping the photo loses work: a proposal not saved, or hand edits."""
        return self.is_dirty_vs_disk or self.has_unapplied_proposal


@dataclass(frozen=True, slots=True)
class Proposal:
    """
    One file's AI proposal plus the existing metadata and read context alongside it.

    ``keywords`` is what a save would write, so a controlled vocabulary has already had its say by
    the time a proposal reaches the window; the two ``vocabulary_*`` fields report what it did, for
    the run's summary line.

    ``foreign_terms`` is non-empty when the generated text mixes writing systems (see
    :mod:`photo_tagger.script_guard`), which the detail pane says out loud before a save.
    """

    path: Path
    existing_title: str | None
    existing_description: str | None
    existing_keywords: KeywordSet
    title: str
    description: str
    keywords: list[str]
    camera_info: dict[str, str] = field(default_factory=dict)
    location_tags: dict[str, str] = field(default_factory=dict)
    gps_position: str | None = None
    existing_copyright: str | None = None
    # Which file holds each title and description, or None when that was not read. An empty dict
    # would say that no file holds one, and a save would then write over a caption it must keep.
    existing_captions: dict[str, list[CaptionValue]] | None = None
    from_cache: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    seconds: float = 0.0
    vocabulary_mapped: int = 0
    vocabulary_dropped: list[str] = field(default_factory=list)
    foreign_terms: list[str] = field(default_factory=list)
    # Whether a hint went into the prompt, and whether a second call rewrote mixed-script text.
    hinted: bool = False
    repaired: bool = False
    # The first answer came from the cache, even when a repair then made a call of its own.
    replayed: bool = False


def mark_working(item: PhotoItem) -> None:
    """Mark *item* as taken by a run, remembering the status to go back to if it is cancelled."""
    if item.status != WORKING:
        item.status_before_run = item.status
    item.status = WORKING


def release_working(item: PhotoItem) -> bool:
    """
    Put a photo a cancelled run never reached back where it was; return whether it was WORKING.

    A SAVED photo in the run used to come back READY, so it read as unsaved and closing the window
    warned about work that was already on disk. Without a remembered status, a photo with a proposal
    goes back to READY and any other to PENDING.
    """
    if item.status != WORKING:
        return False
    fallback = READY if item.has_proposal else PENDING
    item.status = item.status_before_run or fallback
    item.status_before_run = ""
    return True


def apply_proposal(
    item: PhotoItem,
    proposal: Proposal,
    *,
    vocabulary: Vocabulary | None = None,
    now: float | None = None,
    keep_edits: bool = False,
) -> None:
    """
    Fill *item*'s existing metadata and seed its editable copy from *proposal*.

    *keep_edits* leaves every field edited by hand as it is, and edited: the person typed in it
    while the run was going, after the click that asked for the proposal.

    The keywords are normalized on the way in (see :func:`normalize_keyword_lines`), so the field
    shows the set a save would write rather than the model's two raw lists. *vocabulary* is the one
    the run asked with, whose spelling and hierarchies that merge must not touch. *now* stamps when
    the proposal arrived, for the time a review takes.
    """
    item.disk = MetadataSnapshot(
        title=proposal.existing_title,
        description=proposal.existing_description,
        keywords=proposal.existing_keywords,
        copyright=proposal.existing_copyright,
    )
    item.loaded = True
    if proposal.existing_captions is not None:
        item.existing_caption_sources = proposal.existing_captions
        item.caption_sources_read = True
    # Generation reads the photo strictly, so a proposal proves the metadata is readable now. A
    # failed read when the photo was first opened (a NAS that dropped for a moment) left Save off
    # for good, and a chained save skipped the photo without a word.
    item.metadata_unreadable = False
    item.error = ""
    item.save_failed = False
    kept = set(item.edited_fields) if keep_edits else set()
    # As the pane will hold them, so viewing a proposal is never an edit of it.
    if FIELD_TITLE not in kept:
        item.title = normalized_text(proposal.title)
    if FIELD_DESCRIPTION not in kept:
        item.description = normalized_text(proposal.description)
    proposed = normalize_keyword_lines(list(proposal.keywords), vocabulary=vocabulary)
    if FIELD_KEYWORDS not in kept:
        item.keywords = list(proposed)
    item.edited_fields = kept
    item.unfinished_fields = set()
    # The proposal settles what the fields hold; a comparison left over from an undo would only
    # mark them again on the next read.
    item.compare_on_load = False
    item.camera_info = proposal.camera_info
    item.location_tags = proposal.location_tags
    item.gps_position = proposal.gps_position
    item.input_tokens = proposal.input_tokens
    item.output_tokens = proposal.output_tokens
    item.total_tokens = proposal.total_tokens
    item.seconds = proposal.seconds
    item.from_cache = proposal.from_cache
    item.foreign_terms = list(proposal.foreign_terms)
    item.status = READY
    item.error = ""
    item.permanent_failure = False
    item.proposal = ProposalSnapshot(
        title=item.title,
        description=item.description,
        # The model's lines also where the typed ones stay: a save must tell the two apart.
        keywords=tuple(proposed),
        at=now,
    )
    item.hinted = proposal.hinted


def recheck_foreign_terms(item: PhotoItem) -> bool:
    """
    Run the script check again on a flagged photo's text as it stands now, and say if that changed.

    The flag comes with the proposal, but a hand edit or harmonization can fix the words it named.
    Left on, it would keep the photo in the Mixed writing systems filter and in the pass that asks
    the model again, which would throw the fix away. Only a flag is checked again: text a person
    typed is theirs, so the check never raises a new flag on it.
    """
    if not item.foreign_terms:
        return False
    finding = find_foreign_script([item.title, item.description, *item.keywords])
    terms = list(finding.terms) if finding is not None else []
    if terms == item.foreign_terms:
        return False
    item.foreign_terms = terms
    return True


def commit_edits(
    item: PhotoItem,
    *,
    title: str,
    description: str,
    keywords: list[str],
    hint: str,
) -> bool:
    """
    Copy the edited fields onto *item*; report whether the title, description, or keywords changed.

    A change marks that field edited, which close asks about and a reload leaves alone, and counts a
    new revision. The hint is not metadata a save writes, so it marks nothing.
    """
    changed = {
        name
        for name, old, new in (
            (FIELD_TITLE, item.title, title),
            (FIELD_DESCRIPTION, item.description, description),
            (FIELD_KEYWORDS, item.keywords, keywords),
        )
        if old != new
    }
    item.title, item.description, item.keywords, item.hint = title, description, keywords, hint
    if changed:
        item.edited_fields |= changed
        item.edit_revision += 1
    return bool(changed)


def unsaved_count(items: Iterable[PhotoItem]) -> int:
    """
    Count the photos that would lose work on close: a proposal not saved, or hand edits.

    A photo an undo changed under a hand edit counts too, until it is read again: only then does it
    learn which fields differ from the file (see :func:`note_edits_against_file`). Not opened before
    the close, it held the window's only copy of that edit and was dropped unasked.
    """
    return sum(1 for item in items if item.needs_close_prompt)


def apply_harmonized(item: PhotoItem, keywords: list[str]) -> bool:
    """
    Give *item* the keywords its shoot agreed on; report whether they were applied.

    A photo edited by hand keeps its keywords, also after a save: the user's choice beats the
    shoot's. A SAVED photo whose keywords change goes back to READY, since the file no longer holds
    what the window shows.
    """
    if item.edited or FIELD_KEYWORDS in item.fields_changed_by_hand:
        return False
    if item.status == SAVED and keywords != item.keywords:
        item.status = READY
    item.keywords = list(keywords)
    # The shoot's own agreement, not a change made by hand.
    if item.proposal is not None:
        item.proposal = replace(item.proposal, keywords=tuple(keywords))
    return True


def normalized_text(text: str | None) -> str:
    """
    Return *text* as the detail pane holds it: one kind of line break, outer space stripped.

    The line breaks include U+2028, which Shift+Enter types in a Qt text box, and U+2029.
    """
    return _LINE_BREAK.sub("\n", text or "").strip()


def mark_for_reread(item: PhotoItem) -> None:
    """Have the next opening of *item* read its file again: the file changed since the last read."""
    item.loaded = False
    item.caption_sources_read = False
    item.field_sources_read = False
    item.sources_read = False
    item.holders_after_save = {}
    item.reads_epoch += 1


def forget_field_sources(item: PhotoItem) -> None:
    """Have the next opening of *item* read its template tags again: a template needs new ones."""
    item.field_sources_read = False
    item.reads_epoch += 1


def note_edits_against_file(
    item: PhotoItem,
    *,
    title: str,
    description: str,
    keywords: list[str],
) -> None:
    """
    After an undo, mark the fields whose editable text differs from what the file now holds.

    *title*, *description*, and *keywords* are the file's, read again. Only a field that differs is
    an edit still to save; marking all three made a photo viewed, stamped, and undone ask about
    unsaved changes, and left fields marked that no later save would clear. The model's own text is
    no edit, though the file does not hold it.
    """
    may_be_edited = (
        set(item.edited_fields)
        if item.has_proposal
        else {FIELD_TITLE, FIELD_DESCRIPTION, FIELD_KEYWORDS}
    )
    for name, working, on_file in (
        (FIELD_TITLE, item.title, normalized_text(title)),
        (FIELD_DESCRIPTION, item.description, normalized_text(description)),
        (FIELD_KEYWORDS, item.keywords, keywords),
    ):
        if working != on_file:
            item.edited_fields |= {name} & may_be_edited
        else:
            # Held as an edit since the undo (see hold_edits_after_undo): the file has it already.
            item.edited_fields.discard(name)
    item.compare_on_load = False


def hold_edits_after_undo(item: PhotoItem) -> None:
    """
    Keep a hand edit an undo took off the file as an edit, until the photo is read and compared.

    Only flagged for a comparison on the next read, a photo not on show had no edited fields: Save
    Selected passed it over, a save with a copyright wrote the notice alone, and harmonization
    rewrote its keywords, all while closing the window warned about it. Every field holding text
    counts as an edit now, and so does one that a save had cleared; the read then keeps only the
    ones the file does not hold. With a proposal, the text that is not the model's counts.
    """
    if item.has_proposal:
        item.edited_fields |= item.fields_changed_by_hand
    else:
        keywords = item.disk.keywords
        item.edited_fields |= {
            name
            for name, working, cleared in (
                (FIELD_TITLE, item.title, item.disk.title == ""),
                (FIELD_DESCRIPTION, item.description, item.disk.description == ""),
                (FIELD_KEYWORDS, item.keywords, keywords.replace and keywords.is_empty()),
            )
            if working or cleared
        }
    item.compare_on_load = True
