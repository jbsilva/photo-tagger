"""What a save writes for each photo, and how its result folds back into the list."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
lazy from collections.abc import Callable, Iterable, Mapping
lazy from pathlib import Path

from photo_tagger.config import (
    DEFAULT_SIDECAR_MODE,
    FileTypeTarget,
    SidecarMode,
    SidecarOverrides,
    media_kind,
)
from photo_tagger.csv_report import ReportRow
from photo_tagger.fields import (
    TAG_EXIF_COPYRIGHT,
    TAG_IPTC_COPYRIGHT_NOTICE,
    TAG_XMP_RIGHTS,
    ExtraFields,
)
from photo_tagger.gui_state.items import (
    FAILED,
    SAVED,
    PhotoItem,
    mark_for_reread,
)
from photo_tagger.gui_state.keyword_view import (
    keyword_lines,
    keywords_to_save,
    keywords_to_text,
    parse_keyword_lines,
)
from photo_tagger.i18n import _, gettext_noop
from photo_tagger.metadata import (
    FIELD_COPYRIGHT,
    FIELD_DESCRIPTION,
    FIELD_KEYWORDS,
    FIELD_TITLE,
    SOURCE_IMAGE,
    SOURCE_SIDECAR,
    FieldSources,
    PhotoChanges,
    PhotoWrite,
    WritePolicy,
    caption_in_targets,
    changes_per_file,
    first_caption,
    write_photo,
)
from photo_tagger.metadata.write_plan import (
    WriteTarget,
    existing_sidecar,
    parse_sidecar_overrides,
    plan_writes,
    same_stem,
    write_target,
)
from photo_tagger.models import KeywordSet
from photo_tagger.prompt_context import select_camera_fields, select_location
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike
lazy from photo_tagger.metadata.undo import UndoJournal
lazy from photo_tagger.vocabulary import Vocabulary


@dataclass(frozen=True, slots=True)
class SaveOptions:
    """
    The state of the save toggles as one value object.

    Bundling them keeps the write rules (which fields, merge or overwrite, sidecar or embedded) out
    of the Qt shell, so :func:`build_save_job` is testable without a window.
    """

    write_title: bool = True
    write_description: bool = True
    write_keywords: bool = True
    # One "replace or keep" answer per field. Keywords merge, so keeping them is the default; a
    # title and a description hold one value each, so the generated one replaces it.
    overwrite_title: bool = True
    overwrite_description: bool = True
    overwrite_keywords: bool = False
    backup: bool = True
    # Sidecar, embedded, or one per file type: resolved per photo by metadata.plan_writes.
    sidecar_mode: SidecarMode = DEFAULT_SIDECAR_MODE
    # The config file's sidecar_overrides (dng = photo), which win over the mode per extension.
    # The window has no control for them: they are set once, for a catalog's rules.
    sidecar_overrides: SidecarOverrides = field(default_factory=dict)
    # The vocabulary in force: its spelling of a term and its hierarchies go on the photo as they
    # are. None is the only time the merge step may capitalize freely.
    vocabulary: Vocabulary | None = None
    # Copyright and credit (Settings > Copyright). Written on every save, like the CLI's own
    # [copyright] table, and dated per photo, so it is resolved at write time rather than here.
    extra_fields: ExtraFields | None = None

    @property
    def any_field(self) -> bool:
        """Whether at least one field is picked; a save with none of them would write nothing."""
        return self.write_title or self.write_description or self.write_keywords

    @property
    def writes_copyright(self) -> bool:
        """Whether a save also stamps the copyright block."""
        return self.extra_fields is not None and not self.extra_fields.is_empty

    @property
    def writes_notice(self) -> bool:
        """Whether a save puts a copyright notice on the file, not only a name or a flag."""
        fields = self.extra_fields
        return fields is not None and bool(fields.notice or fields.rights)

    @property
    def writes_anything(self) -> bool:
        """
        Whether a save would put anything on the file at all.

        Wider than :attr:`any_field`: with a copyright configured, a save with every generated field
        switched off still writes, and stopping it would be wrong.
        """
        return self.any_field or self.writes_copyright


@dataclass(frozen=True, slots=True)
class SaveJob:
    """
    One photo's resolved write: exactly the values ExifTool should put on the file.

    Resolved on the UI thread (it reads the toggles and the edited fields) so the background writer
    only needs these plain values, never a widget.
    """

    path: Path
    keywords: KeywordSet
    title: str | None
    description: str | None
    # What the photo itself gets under "both" where the title or description above is None because
    # only the sidecar holds one to keep. That one stays in use, so the window goes on showing it.
    photo_title: str | None = None
    photo_description: str | None = None
    # The notice itself is resolved at write time (it needs the capture year). This only says
    # that one goes on, so the No copyright filter lets go of the photo without a rescan.
    copyright: bool = False
    # Filled in after the write: whether the photo itself got a notice under "both".
    photo_copyright: bool = False
    # Filled in after the write: the captions asked for that no file took, as the RAW holds others.
    not_taken: frozenset[str] = frozenset()
    # Filled in as the write runs: the notice it put on, and the files it wrote. With them the
    # Existing column follows a save without reading the photo again.
    notice: str | None = None
    written: tuple[WriteTarget, ...] = ()
    # Whether an XMP sidecar was beside the photo after the write.
    has_sidecar: bool = False
    # ExifTool refused a value of it, and would again: no unattended save may try it another time.
    refused: bool = False
    # The photo's edit revision when the job was built: a save finishing after a newer edit did
    # not write that edit, so it must not clear it.
    edit_revision: int = 0

    @property
    def only_in_photo(self) -> set[str]:
        """The captions that go into the photo alone, beside another one that its sidecar keeps."""
        return {
            name
            for name, value, photo in (
                (FIELD_TITLE, self.title, self.photo_title),
                (FIELD_DESCRIPTION, self.description, self.photo_description),
            )
            if value is None and photo is not None
        }

    @property
    def edits_written(self) -> set[str]:
        """The editable fields this job puts on a file as they were edited."""
        written = self.only_in_photo | {
            name
            for name, value in ((FIELD_TITLE, self.title), (FIELD_DESCRIPTION, self.description))
            if value is not None
        }
        if self.keywords.writes_something():
            written.add(FIELD_KEYWORDS)
        return written

    @property
    def fields_cleared(self) -> set[str]:
        """The editable fields this job empties."""
        cleared = {
            name
            for name, value in ((FIELD_TITLE, self.title), (FIELD_DESCRIPTION, self.description))
            if value == ""
        }
        if self.keywords.replace and self.keywords.is_empty():
            cleared.add(FIELD_KEYWORDS)
        return cleared

    @property
    def sources_written(self) -> set[str]:
        """The files the write touched, as the sources a read names them by."""
        return {SOURCE_SIDECAR if target.use_sidecar else SOURCE_IMAGE for target in self.written}

    @property
    def fields(self) -> set[str]:
        """Which scanned fields this job puts on the file, for the Tagged column and its filters."""
        written = fields_written(self.title, self.description, self.keywords)
        if self.copyright:
            written.add(FIELD_COPYRIGHT)
        return written

    @property
    def fields_in_photo(self) -> set[str]:
        """The scanned fields that the photo itself took under "both"; its sidecar may lack them."""
        written = fields_written(self.photo_title, self.photo_description, KeywordSet())
        if self.photo_copyright:
            written.add(FIELD_COPYRIGHT)
        return written


def _caption_to_save(  # noqa: PLR0913 - every kwarg is one rule of the field.
    edited: str,
    existing: str | None,
    *,
    write: bool,
    overwrite: bool,
    cleared: bool = False,
    unread: bool = False,
) -> str | None:
    """
    Resolve one text field's saved value, None meaning "leave what the photo has".

    A field switched off is left alone, and so is one the photo already fills when its Overwrite
    toggle is off; only then does the edited text go on. Mirrors the CLI's own rule.

    *cleared* says the person emptied the field by hand: then "" goes on, which deletes what the
    file holds. Read as "leave it", an empty field could never take an old caption away. *unread*
    says that an undo changed the file since *existing* was read, so it may hold one again.
    """
    if not write:
        return None
    if not overwrite and existing:
        return None
    if edited:
        return edited
    return "" if cleared and (existing or (unread and overwrite)) else None


def _caption_on_target(
    item: PhotoItem,
    field_name: str,
    on_disk: str | None,
    target: WriteTarget | None,
) -> str | None:
    """
    Return the caption an Overwrite toggle that is off keeps, as the CLI decides it.

    Only a caption that counts as held by *target* does (see caption_in_targets): a JPEG saved into
    itself does not keep the title its RAW put in the IMG.xmp the two share. The per-file read is
    only used while it still says what *on_disk* says; a save since then changed the file. *target*
    is None where the files do not matter (see _files_decide_captions).
    """
    values = item.existing_caption_sources.get(field_name, [])
    if target is None or first_caption(values) != on_disk:
        return on_disk
    return caption_in_targets(values, [target])


def _captions_to_save(
    item: PhotoItem,
    options: SaveOptions,
    target: WriteTarget | None,
) -> tuple[str | None, str | None]:
    """Resolve the title and the description that a save of *item* puts on *target*."""
    return (
        _caption_to_save(
            item.title,
            _caption_on_target(item, FIELD_TITLE, item.disk.title, target),
            write=options.write_title,
            overwrite=options.overwrite_title,
            cleared=FIELD_TITLE in item.fields_to_save,
            unread=item.compare_on_load,
        ),
        _caption_to_save(
            item.description,
            _caption_on_target(item, FIELD_DESCRIPTION, item.disk.description, target),
            write=options.write_description,
            overwrite=options.overwrite_description,
            cleared=FIELD_DESCRIPTION in item.fields_to_save,
            unread=item.compare_on_load,
        ),
    )


def _files_decide_captions(item: PhotoItem, options: SaveOptions) -> bool:
    """
    Say whether the captions a save puts on *item* depend on which files it writes.

    Only a caption the photo already has does: one kept with Overwrite off, or cleared by hand, and
    only once it is known which file holds it. Any other save skips the look for a sidecar: the
    window builds the jobs in the click handler, and on a network share a few disk calls for each of
    thousands of photos froze it.
    """
    return item.caption_sources_read and any(
        on_disk and write and (not overwrite or (not text and name in item.fields_to_save))
        for name, on_disk, text, write, overwrite in (
            (
                FIELD_TITLE,
                item.disk.title,
                item.title,
                options.write_title,
                options.overwrite_title,
            ),
            (
                FIELD_DESCRIPTION,
                item.disk.description,
                item.description,
                options.write_description,
                options.overwrite_description,
            ),
        )
    )


def planned_keywords(
    item: PhotoItem,
    options: SaveOptions,
    lines: list[str] | None = None,
) -> KeywordSet:
    """
    Resolve the keywords a save puts on *item*: its working lines, or *lines* still being typed.

    One place, so the save, the CSV report, and the detail pane's preview cannot disagree.
    """
    return keywords_to_save(
        item.disk.keywords,
        item.keywords if lines is None else lines,
        overwrite=options.overwrite_keywords,
        vocabulary=options.vocabulary,
        proposed=item.proposed_keywords,
    )


def build_save_job(item: PhotoItem, options: SaveOptions) -> SaveJob:
    """
    Resolve what saving *item* writes: only the checked fields, the unchecked ones left untouched.

    A field that is switched off becomes None (or an empty keyword set), which write_metadata leaves
    out of its payload. So does a field whose Overwrite toggle is off on a photo that already
    carries one.
    """
    keywords = planned_keywords(item, options) if options.write_keywords else KeywordSet()
    # Under "both", the photo and its sidecar.
    *photo, last = (
        save_targets(options, item.path) if _files_decide_captions(item, options) else [None]
    )
    title, description = _captions_to_save(item, options, last)
    photo_title, photo_description = (
        _captions_to_save(item, options, photo[0]) if photo else (None, None)
    )
    return SaveJob(
        path=item.path,
        edit_revision=item.edit_revision,
        keywords=keywords,
        title=title,
        description=description,
        photo_title=photo_title,
        photo_description=photo_description,
        copyright=options.writes_notice,
    )


def reports_status(item: PhotoItem, job: SaveJob) -> bool:
    """
    Say whether saving *item* with *job* is news for its status word.

    It is for a photo with a proposal, and for text written by hand (Save This Photo on a photo that
    was never generated). A copyright stamp alone is not: see :func:`apply_write_result`.
    """
    return (
        item.has_proposal
        # Clearing a caption or every keyword by hand is text written too, though it leaves no
        # field behind: the "" of a cleared caption is falsy, so it is counted by edits_written.
        # Text that the writer left out was still asked for, so the photo's save has an outcome.
        or bool(job.edits_written | job.not_taken)
    )


def with_changes_landed(job: SaveJob, changes: PhotoChanges) -> SaveJob:
    """
    Return *job* with the captions and the notice as its files hold them, from what *changes* says.

    The sidecar may have gained a title since the photo was read, from its RAW partner's save for
    one, and Overwrite Title off then keeps that one (see :attr:`PhotoWrite.landed`).

    The run decides that a notice goes on, but a template chain with no literal finds nothing on
    some photos and writes none there. Such a photo keeps its place in the No copyright filter. A
    notice the photo kept was already known, and the Tagged state only ever grows. Under "both", the
    sidecar's notice is the one in use, so it decides what the Existing column shows.
    """
    extra, photo = changes.extra, changes.in_photo or PhotoChanges()
    notices = (TAG_EXIF_COPYRIGHT, TAG_XMP_RIGHTS, TAG_IPTC_COPYRIGHT_NOTICE)
    written = job.copyright and any(extra.get(tag) for tag in notices)
    landed = replace(
        job,
        title=changes.title,
        description=changes.description,
        photo_title=photo.title,
        photo_description=photo.description,
        copyright=written,
        photo_copyright=job.copyright and any(photo.extra.get(tag) for tag in notices),
        # The XMP wording first, the order the Existing column reads the photo in.
        notice=(extra.get(TAG_XMP_RIGHTS) or extra.get(TAG_EXIF_COPYRIGHT)) if written else None,
    )
    not_taken = frozenset(job.edits_written - landed.edits_written)
    return replace(landed, not_taken=not_taken)  # NOSONAR S5886 - replace() returns its type


def with_targets_written(
    job: SaveJob,
    targets: Iterable[WriteTarget],
    *,
    refused: bool = False,
) -> SaveJob:
    """
    Return *job* with what its write left on the disk, for :func:`apply_write_result`.

    That is the files it touched, and whether the photo has a sidecar now. *targets* cannot tell the
    second: a sidecar that held every value already is not among them. This looks at the disk, so it
    runs on the save's own thread, never on the UI thread.

    *refused* says that ExifTool refused a value in one of them.
    """
    return replace(  # NOSONAR S5886 - replace() returns the type of job
        job,
        written=tuple(targets),
        has_sidecar=existing_sidecar(job.path) is not None,
        refused=refused,
    )


def apply_write_result(item: PhotoItem, job: SaveJob, *, ok: bool) -> None:
    """
    Fold one finished write into *item*: its status, and what the Tagged column knows.

    A write that put only a copyright on the file says nothing about the photo's generation, so its
    status stays: a stamped photo that was never generated is not FAILED (Retry Failed would then
    run the model on it), and a failed generation is not hidden behind SAVED. Its outcome still
    counts in the save's tally. A photo the scan has not read yet keeps its unknown fields, so the
    scan still reads it rather than trusting the few fields this write happened to touch.
    """
    if reports_status(item, job):
        item.status = SAVED if ok else FAILED
        item.save_failed = not ok
        item.permanent_failure = job.refused and not ok
        # The edits this job wrote are on the file now. One made since the job was built is not,
        # and neither is a field the job left out (Write Title off): those stay pending.
        if ok and job.edit_revision == item.edit_revision:
            item.edited_fields -= job.edits_written | job.not_taken
            item.unfinished_fields -= job.edits_written
            item.unfinished_fields |= _unfinished_edits(item, job)
            # Every edit an undo had taken off is on the file again: nothing is left to compare.
            item.compare_on_load = item.compare_on_load and item.edited
        item.error = ""
        if not ok:
            # Shown in the pane and the row, as a failed generation's reason is. Without it the
            # photo read as a failed generation, and Retry Failed regenerated it over the edits.
            item.error = _("Could not save this photo. The log says why. Save it again to retry.")
    if ok:
        # The write may have made a sidecar, and no scan reads this photo again.
        item.has_sidecar = job.has_sidecar
        _note_what_the_file_holds(item, job)


def note_shared_sidecar(
    items: Mapping[str, PhotoItem],
    job: SaveJob,
    *,
    ok: bool,
) -> list[PhotoItem]:
    """
    Tell the other photos of *items* whose sidecar *job* wrote about it, and return them.

    A RAW and its JPEG share one sidecar. Known to the saved photo alone, a sidecar that the JPEG
    made kept the RAW's title in use, while a clear in the RAW itself counted as finished. And the
    JPEG of a RAW that got a notice stayed in the No copyright filter: its own save adds none.
    """
    sidecars = tuple(target for target in job.written if target.use_sidecar)
    if not sidecars:
        return []
    # By name first: a look at the disk for each photo of a big list would freeze the window. In any
    # case, as pairs_by_name does it: macOS and Windows give IMG_1.CR3 and img_1.jpg one sidecar.
    stem = f"{job.path.with_suffix('')}.".casefold()
    partners = [
        item
        for key, item in items.items()
        if key.casefold().startswith(stem)
        and item.path != job.path
        and _is_same_file(write_target(item.path, use_sidecar=True), sidecars[0].path)
    ]
    in_sidecar = replace(job, written=sidecars)
    for partner in partners:
        holders = _holders_after(partner, in_sidecar)  # NOSONAR S5655 - replace() preserves SaveJob
        mark_for_reread(partner)
        partner.holders_after_save = holders
        partner.has_sidecar = True
        if ok and partner.known_fields is not None:
            gone = {name for name in job.fields_cleared if not holders[name]}
            partner.known_fields = (partner.known_fields | job.fields) - gone
    return partners


def _is_same_file(path: Path, written: Path) -> bool:
    """Say whether *path* names the file *written*; the disk knows whether it goes by the case."""
    try:
        return path == written or path.samefile(written)
    except OSError:
        return False


def _unfinished_edits(item: PhotoItem, job: SaveJob) -> set[str]:
    """
    Name the fields *job* wrote whose edit is still not what the photo reads back as.

    Read before the write is folded into *item*, as :func:`clear_left_in_photo` is.
    """
    unfinished = (
        job.only_in_photo
        | job.not_taken
        | {
            name
            for name, value in ((FIELD_TITLE, job.title), (FIELD_DESCRIPTION, job.description))
            if value == "" and not _clear_reached_every_holder(item, job, name)
        }
    )
    unfinished |= {
        name
        for name, value, edited in (
            (FIELD_TITLE, job.title, item.title),
            (FIELD_DESCRIPTION, job.description, item.description),
        )
        if value and value != edited  # the sidecar kept its own
    }
    if not job.keywords.writes_something():
        return unfinished
    if job.keywords.is_empty():
        finished = _cleared_every_keyword_source(item, job)
    else:
        # A merge puts back what the photo had, so a keyword deleted by hand is still there.
        finished = job.keywords.replace or set(
            parse_keyword_lines(keywords_to_text(keyword_lines(job.keywords))),
        ) == set(item.keywords)
    return unfinished if finished else unfinished | {FIELD_KEYWORDS}


def _note_what_the_file_holds(item: PhotoItem, job: SaveJob) -> None:
    """Update the Existing column and the Tagged fields after *job* wrote, without a reread."""
    holders = _holders_after(item, job)
    gone: set[str] = set()
    # With no caption in use before, the sidecar has none that hides the one only the photo took.
    item.disk = replace(
        item.disk,
        title=item.disk.title or job.photo_title,
        description=item.disk.description or job.photo_description,
    )
    if job.title is not None and (job.title or _clear_reached_every_holder(item, job, FIELD_TITLE)):
        item.disk = replace(item.disk, title=job.title)
        if not job.title:
            gone.add(FIELD_TITLE)
    if job.description is not None and (
        job.description or _clear_reached_every_holder(item, job, FIELD_DESCRIPTION)
    ):
        item.disk = replace(item.disk, description=job.description)
        if not job.description:
            gone.add(FIELD_DESCRIPTION)
    clears_everywhere = _cleared_every_keyword_source(item, job)
    if job.keywords.writes_something() and (not job.keywords.is_empty() or clears_everywhere):
        item.disk = replace(item.disk, keywords=job.keywords)
    _note_written_sources(item, job)
    if job.notice is not None:
        item.disk = replace(item.disk, copyright=job.notice)
    if item.known_fields is not None:
        item.known_fields = item.known_fields | job.fields | job.fields_in_photo
        if clears_everywhere:
            # The save cleared every keyword, so the Tagged column must stop showing them.
            item.known_fields = item.known_fields - {FIELD_KEYWORDS}
        # Likewise for a caption cleared from every file that held it.
        item.known_fields = item.known_fields - gone
    # On-disk sources and caption provenance changed (e.g. a new sidecar was written), so
    # re-read them the next time this photo is opened.
    mark_for_reread(item)
    item.holders_after_save = holders


def _holders(item: PhotoItem, field: str) -> set[str]:
    """Return the files that may hold *field*: as last read, or as the saves since then left it."""
    if field == FIELD_KEYWORDS:
        if item.sources_read:
            return set(item.existing_sources)
    elif item.caption_sources_read:
        return {
            value.source for value in item.existing_caption_sources.get(field, []) if value.value
        }
    # Sources never read are no sources: a file may hold a value that nobody has seen.
    return set(item.holders_after_save.get(field, (SOURCE_IMAGE, SOURCE_SIDECAR)))


def _holders_after(item: PhotoItem, job: SaveJob) -> dict[str, set[str]]:
    """Work out which files hold each field once *job* is written."""
    holders = {
        name: _holders(item, name) for name in (FIELD_TITLE, FIELD_DESCRIPTION, FIELD_KEYWORDS)
    }
    made_sidecar = any(target.use_sidecar and not target.existed for target in job.written)
    for name, held in holders.items():
        if name in job.fields_cleared:
            held.difference_update(job.sources_written)
        elif name in job.only_in_photo | job.not_taken:
            # The sidecar did not take it, and a new one did not get it from the RAW either.
            held.update(job.sources_written - {SOURCE_SIDECAR})
        elif name in job.edits_written:
            held.update(job.sources_written)
        elif made_sidecar:
            # A new sidecar starts as a copy of the RAW's XMP, so it may hold this field too.
            held.add(SOURCE_SIDECAR)
    return holders


def _clear_reached_every_holder(item: PhotoItem, job: SaveJob, field: str) -> bool:
    """
    Say whether clearing caption *field* reached every file that held it.

    XMP has no mark for "deleted": a sidecar without the title lets the photo's own title show
    through, to photo-tagger's reads and to Lightroom alike. So a clear written only to the sidecar
    leaves the photo titled, and the Existing column must not say otherwise.
    """
    return job.sources_written >= _holders(item, field)


def clear_left_in_photo(item: PhotoItem, job: SaveJob) -> bool:
    """
    Say whether *job* clears a field that the photo itself still holds once it is written.

    Read before the write lands (see :func:`apply_write_result`). Only a write to the photo removes
    what it carries, so the window says so rather than let the field reappear on the next read.
    """
    captions = (
        (FIELD_TITLE, job.title),
        (FIELD_DESCRIPTION, job.description),
    )
    left = any(
        value == "" and not _clear_reached_every_holder(item, job, field)
        for field, value in captions
    )
    # With no file written, only keywords the photo is known to hold can be left in it: a clear in
    # sidecar mode writes nothing when there is no sidecar.
    clears_keywords = (
        job.keywords.replace
        and job.keywords.is_empty()
        and (job.written or not item.disk.keywords.is_empty())
    )
    return left or bool(clears_keywords and not _cleared_every_keyword_source(item, job))


def _cleared_every_keyword_source(item: PhotoItem, job: SaveJob) -> bool:
    """
    Say whether *job* cleared the keywords in every file that held them.

    A clear in sidecar mode with no sidecar writes nothing, and one that writes the sidecar leaves
    the photo's own keywords: in both, the photo is still tagged.
    """
    if FIELD_KEYWORDS not in job.fields_cleared or not job.written:
        return False
    return job.sources_written >= _holders(item, FIELD_KEYWORDS)


def _note_written_sources(item: PhotoItem, job: SaveJob) -> None:
    """
    Add the files a text write went to onto the sources the Existing column names.

    The note reads "(from image file)" until the photo is read again, so a save that made a sidecar
    would otherwise go unmentioned. Only a title, a description, or keywords count, the same tags
    the read looks for; a copyright stamp alone does not.
    """
    # A cleared keyword list puts no text on the file, so it names no new source.
    if job.edits_written <= {FIELD_KEYWORDS} and job.keywords.is_empty():
        return
    found = {*item.existing_sources, *job.sources_written}
    # Photo before sidecar, the order the read reports them in.
    item.existing_sources = [source for source in (SOURCE_IMAGE, SOURCE_SIDECAR) if source in found]


def photos_to_save(items: Iterable[PhotoItem], options: SaveOptions) -> list[PhotoItem]:
    """
    Pick the photos Save Selected writes: the checked ones that have a proposal or a hand edit.

    With a copyright set, the checked photos that were never generated come too, so the window can
    stamp a notice on photos that are already tagged without generating them again. A photo edited
    by hand and never generated came only then, so the window used as a plain editor saved nothing.
    One whose edit an earlier save could not finish comes again, as other save options may do it.
    """
    return [
        item
        for item in items
        if item.selected
        and not item.metadata_unreadable
        and (item.has_proposal or item.fields_to_save or options.writes_copyright)
    ]


def save_options_for(item: PhotoItem, options: SaveOptions) -> SaveOptions:
    """
    Narrow *options*, for a photo that was never generated, to the fields edited by hand.

    Its other fields hold at most what the file already carries, so writing them back would only
    rewrite the file's own values. A hand edit is written: narrowed to the copyright block alone,
    the stamp dropped it.
    """
    if item.has_proposal:
        return options
    edited = item.fields_to_save
    return replace(  # NOSONAR S5886 - replace() returns the type of options
        options,
        write_title=options.write_title and FIELD_TITLE in edited,
        write_description=options.write_description and FIELD_DESCRIPTION in edited,
        write_keywords=options.write_keywords and FIELD_KEYWORDS in edited,
    )


def carry_edits_to_pairs(items: Iterable[PhotoItem], options: SaveOptions) -> list[PhotoItem]:
    """
    Give what was edited by hand on one photo to the others of *items* that write its sidecar.

    A RAW and its JPEG write one IMG.xmp, one after the other. The model's title for the second then
    replaced the one typed on the first, and a keyword deleted there came back. Return the photos
    that took an edit.
    """
    by_name: defaultdict[tuple[Path, str], list[PhotoItem]] = defaultdict(list)
    for item in items:
        by_name[item.path.parent, item.path.stem.casefold()].append(item)
    wanted = {
        name
        for name, write in (
            (FIELD_TITLE, options.write_title),
            (FIELD_DESCRIPTION, options.write_description),
            (FIELD_KEYWORDS, options.write_keywords),
        )
        if write
    }
    changed: list[PhotoItem] = []
    for group in by_name.values():
        # The disk is asked last: the window waits for this, and a network share is slow.
        if len(group) > 1 and any(_has_edit_to_carry(group, name) for name in wanted):
            for sharing in _by_sidecar(group, options):
                changed += _carry_edits_within(sharing, wanted)
    return changed


def _has_edit_to_carry(group: list[PhotoItem], name: str) -> bool:
    """Say whether a photo of *group* was edited in the field *name*, and another differs."""
    return len({_text_of(item, name) for item in group}) > 1 and any(
        name in item.edited_fields | item.fields_changed_by_hand for item in group
    )


def _by_sidecar(group: list[PhotoItem], options: SaveOptions) -> list[list[PhotoItem]]:
    """Split the photos of one name by the sidecar a save with *options* writes, if it does."""
    found: list[tuple[Path, list[PhotoItem]]] = []
    for item in group:
        target = next((t.path for t in save_targets(options, item.path) if t.use_sidecar), None)
        if target is None:
            continue
        for sidecar, sharing in found:
            if target == sidecar or (
                target.name.casefold() == sidecar.name.casefold()
                and same_stem(item.path, sharing[0].path)
            ):
                sharing.append(item)
                break
        else:
            found.append((target, [item]))
    return [sharing for _sidecar, sharing in found]


def _carry_edits_within(group: list[PhotoItem], wanted: set[str]) -> list[PhotoItem]:
    """Do :func:`carry_edits_to_pairs` for the photos of one sidecar."""
    changed: list[PhotoItem] = []
    for name in sorted(wanted):
        # An edit that no save wrote yet is the newest. Without one, a save wrote it before.
        edited = [item for item in group if name in item.edited_fields] or [
            item for item in group if name in item.fields_changed_by_hand
        ]
        if not edited or any(_text_of(item, name) != _text_of(edited[0], name) for item in edited):
            continue  # Both were edited, each its own way: neither may replace the other.
        for item in group:
            if item.has_proposal and _text_of(item, name) != _text_of(edited[0], name):
                _take_edit(item, name, edited[0])
                if not any(item is taken for taken in changed):
                    changed.append(item)
    return changed


def _text_of(item: PhotoItem, name: str) -> str | tuple[str, ...]:
    """Return what *item*'s draft holds in the field *name*."""
    texts = {FIELD_TITLE: item.title, FIELD_DESCRIPTION: item.description}
    return texts[name] if name in texts else tuple(item.keywords)


def _take_edit(item: PhotoItem, name: str, source: PhotoItem) -> None:
    """Put the text that *source* holds in the field *name* on *item*, as an edit of its own."""
    if name == FIELD_TITLE:
        item.title = source.title
    elif name == FIELD_DESCRIPTION:
        item.description = source.description
    else:
        item.keywords = list(source.keywords)
    item.edited_fields.add(name)
    item.edit_revision += 1


def save_changes(
    job: SaveJob,
    options: SaveOptions,
    sources: Mapping[Path, FieldSources],
) -> PhotoChanges:
    """
    Return everything *job* puts on its photo, with the copyright tags rendered.

    *sources* holds the tags the templates need (see
    :func:`~photo_tagger.metadata.read_field_sources`), read in batches rather than per photo. A
    photo missing from it reads as one with nothing on it. Under "both", each file keeps only the
    notice that counts as its own.

    An empty change is no failure: the copyright was the only thing to write, and the photo already
    has it.
    """
    fields = options.extra_fields
    found = sources.get(job.path, FieldSources())

    def changes_for(target: WriteTarget) -> PhotoChanges:
        title, description = job.title, job.description
        if not target.use_sidecar:
            title = job.photo_title if title is None else title
            description = job.photo_description if description is None else description
        return PhotoChanges(
            keywords=job.keywords,
            title=title,
            description=description,
            extra=(
                {}
                if fields is None or fields.is_empty
                else found.resolve(fields, target, photo=str(job.path))
            ),
        )

    return changes_per_file(save_targets(options, job.path), changes_for)


def save_targets(options: SaveOptions, path: Path) -> list[WriteTarget]:
    """List the files a save with *options* writes for *path*."""
    return plan_writes(path, options.sidecar_mode, options.sidecar_overrides)


def write_save_job(  # noqa: PLR0913 - the change and its options plus three optional run helpers.
    path: Path,
    changes: PhotoChanges,
    options: SaveOptions,
    *,
    et: ExifToolLike | None = None,
    journal: UndoJournal | None = None,
    seed_raws: Mapping[Path, Path] | None = None,
    on_refused: Callable[[Path], None] | None = None,
) -> PhotoWrite:
    """
    Write one job's changes through :func:`~photo_tagger.metadata.write_photo`, for any save.

    *seed_raws* maps each JPEG of the save to the RAW of the same name, as the CLI's batch does: a
    sidecar the JPEG makes then starts from the RAW's XMP.

    Each file written is recorded in *journal* as it is written, under its lock. An empty change
    succeeds and touches no file. *on_refused* is that of write_photo. ExifTool failing to start
    raises, and each caller logs that in its own words.
    """
    policy = WritePolicy(
        sidecar_mode=options.sidecar_mode,
        sidecar_overrides=options.sidecar_overrides,
        backup=options.backup,
        # A merge keeps what the file holds now, not only what it held when the photo was read: a
        # RAW+JPEG pair shares one sidecar, so saving the second photo must not drop the keywords
        # the first just wrote. Edits made in another app since the read are kept the same way.
        keep_current=not options.overwrite_keywords,
        keep_title=not options.overwrite_title,
        keep_description=not options.overwrite_description,
        seed_raws=seed_raws or {},
        extra_fields=options.extra_fields,
    )
    return write_photo(path, changes, policy, et=et, journal=journal, on_refused=on_refused)


def load_sidecar_overrides(
    entries: Iterable[str] | None,
) -> tuple[dict[str, FileTypeTarget], str]:
    """
    Parse the config file's ``sidecar_overrides``: the entries that parse, and what is wrong.

    The CLI refuses a malformed entry at parse time, but the window reads the config file without
    that step and must still open. It shows the message, one line per bad entry, and the good
    entries hold: dropping them too would send more files where nobody wanted them.
    """
    overrides: dict[str, FileTypeTarget] = {}
    problems: list[str] = []
    for entry in entries or ():
        try:
            overrides |= parse_sidecar_overrides([entry])
        except ValueError as exc:
            problems.append(str(exc))
    return overrides, "\n".join(problems)


# How the Save tooltip names each override target. The same words as the Write To summaries in the
# Qt shell, so they share one translation.
_OVERRIDE_SUMMARIES: frozendict[FileTypeTarget, str] = frozendict(
    {
        "photo": gettext_noop("into the image file"),
        "sidecar": gettext_noop("to an XMP sidecar"),
        "both": gettext_noop("into the image file and an XMP sidecar"),
    },
)


def sidecar_overrides_summary(overrides: SidecarOverrides) -> str:
    """
    Describe the per-type overrides, or "" when there are none.

    A save writes somewhere else for these types than the Write To menu says, so the Save tooltip
    and that menu both name them.
    """
    if not overrides:
        return ""
    parts = [
        _("{type} {target}").format(
            type=suffix.lstrip(".").upper(),
            target=_(_OVERRIDE_SUMMARIES[target]),
        )
        for suffix, target in sorted(overrides.items())
    ]
    return ", ".join(parts)


def photo_item_to_report_row(item: PhotoItem, options: SaveOptions) -> ReportRow:
    """
    Flatten a GUI :class:`PhotoItem` into a CSV :class:`ReportRow`.

    The keyword columns reflect what a save with *options* would write: the working keywords merged
    with (or, on an overwrite, replacing) the existing ones. The EXIF and token columns are whatever
    was captured at generation time, and stay blank for a photo that was added but never generated.
    """
    to_write = planned_keywords(item, options)
    model, lens, captured = select_camera_fields(item.camera_info)
    city, country = select_location(item.location_tags)
    return ReportRow(
        file=str(item.path),
        filename=item.path.name,
        status=item.status,
        error=item.error,
        title=item.title,
        description=item.description,
        keywords=list(to_write.subject),
        hierarchical_keywords=list(to_write.hierarchical),
        existing_keywords=list(item.disk.keywords.subject),
        existing_title=item.disk.title or "",
        existing_description=item.disk.description or "",
        camera_model=model or "",
        lens_model=lens or "",
        capture_date=captured or "",
        gps_position=item.gps_position or "",
        city=city or "",
        country=country or "",
        input_tokens=item.input_tokens,
        output_tokens=item.output_tokens,
        total_tokens=item.total_tokens,
        seconds=item.seconds,
        from_cache=item.from_cache if item.has_proposal else None,
        foreign_terms=list(item.foreign_terms),
        media=media_kind(item.path),
    )


def fields_written(title: str | None, description: str | None, keywords: KeywordSet) -> set[str]:
    """
    Name the indicator fields a metadata write put on the file.

    Mirrors write_metadata's payload rules (empty values write nothing), so a successful save can
    update the Tagged column without re-running the exiftool presence scan.
    """
    written: set[str] = set()
    if title:
        written.add(FIELD_TITLE)
    if description:
        written.add(FIELD_DESCRIPTION)
    if not keywords.is_empty():
        written.add(FIELD_KEYWORDS)
    return written
