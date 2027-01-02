"""
The ``show`` and ``set`` commands: read a photo's fields, and write them without the model.

``show`` reports the title, description, keywords, and authorship fields a photo carries, and where
each one comes from. ``set`` writes the copyright and credit fields, or any ``--set`` tag.
"""

import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NoReturn

from cyclopts import Parameter
from loguru import logger
from rich import box
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table
from rich.text import Text

from photo_tagger import telemetry
from photo_tagger.cli.options import (
    DEFAULT_COPYRIGHT_OPTIONS,
    DEFAULT_EXTENSIONS,
    DEFAULT_RECURSIVE,
    DEFAULT_VIDEO_SCAN_OPTIONS,
    CopyrightConfig,
    InputsFlag,
    OutputConfig,
    ScanExtensionsFlag,
    ScanRecursiveFlag,
    SetBackupXmpFlag,
    SetDryRunFlag,
    SetSidecarModeFlag,
    SetSidecarOverridesFlag,
    SetUndoLogFlag,
    SetUseSidecarFlag,
    ShowAllTagsFlag,
    ShowAsJsonFlag,
    VideoScanConfig,
    resolve_sidecar_mode,
    resolve_sidecar_overrides,
    scan_extensions,
    to_extra_fields,
)
from photo_tagger.cli.reports import json_line, note_videos_get_sidecars
from photo_tagger.cli.telemetry import INTERRUPTED_EXIT

# Runtime import: cyclopts evaluates the Annotated[SidecarMode, ...] flag of the set command.
from photo_tagger.config import exiftool_executable, is_video
from photo_tagger.config_file import export_exiftool_path
from photo_tagger.discovery import discover_batch
from photo_tagger.errors import (
    DiscoveryError,
    FieldError,
    PhotoTaggerError,
)
from photo_tagger.fields import SHOWN_FIELDS, ExtraFields
from photo_tagger.logging_setup import quiet_console_logging
from photo_tagger.metadata import (
    SOURCE_SIDECAR,
    FieldReading,
    FieldSources,
    PhotoChanges,
    PhotoWrite,
    WritePolicy,
    changes_per_file,
    managed_helper,
    read_all_tags,
    read_field_sources,
    read_fields,
    sidecar_can_hold,
    without_raw_credit,
    write_photo,
)
from photo_tagger.metadata.codec import one_spelling_each, sidecar_writable
from photo_tagger.metadata.undo import UndoJournal, open_journal
from photo_tagger.metadata.write_plan import plan_writes, raws_by_photo, writes_into_photo
lazy from photo_tagger.config import SidecarOverrides
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


def _quiet_logging() -> None:
    """
    Leave only warnings and errors on stderr, for the commands whose output is the report.

    ``show`` and ``set`` print what they found or wrote; the usual INFO stream would bury it. Going
    quiet is not the same as going silent, though: a failed ExifTool read must not come out as a
    photo with no metadata, so warnings still reach the terminal.
    """
    quiet_console_logging()


def _names_exiftool(exc: FileNotFoundError) -> bool:
    """
    Say whether *exc* is about the ExifTool program rather than a photo.

    The helper raises it with no file name when ExifTool is on no PATH, and starting a configured
    binary that is not there names that binary. A photo that vanished mid-run names the photo, and
    calling that a missing ExifTool would send the user reinstalling a tool that works.
    """
    if exc.filename is None:
        return True
    if not isinstance(exc.filename, str | bytes):
        return False
    named = Path(os.fsdecode(exc.filename))
    configured = exiftool_executable()
    return named.stem.casefold() == "exiftool" or (
        configured is not None and named == Path(configured)
    )


def _stop_on_missing_file(console: Console, exc: FileNotFoundError) -> NoReturn:
    """End the command with exit 1, naming what was missing: ExifTool, or a photo."""
    if _names_exiftool(exc):
        console.print(f"[red]ExifTool not found: {escape_markup(str(exc))}[/red]")
    else:
        console.print(f"[red]File not found: {escape_markup(os.fsdecode(exc.filename))}[/red]")
    raise SystemExit(1) from exc


def _stop_on_error(console: Console, exc: PhotoTaggerError) -> NoReturn:
    """End the command with exit 1 and the error's own message."""
    console.print(f"[red]{escape_markup(str(exc))}[/red]")
    raise SystemExit(1) from exc


def _two_column_table(first: str, second: str) -> Table:
    """Build the borderless two-column table both ``show`` layouts print."""
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column(first, style="cyan", no_wrap=True)
    table.add_column(second, overflow="fold")
    return table


def _render_readings(console: Console, readings: list[FieldReading]) -> None:
    """Print one photo's fields, naming a label once and the tag behind every value."""
    table = _two_column_table("Field", "Value")
    table.add_column("Tag", style="dim", no_wrap=True)
    previous = ""
    for reading in readings:
        label = "" if reading.label == previous else reading.label
        previous = reading.label
        tag = f"{reading.tag} (sidecar)" if reading.source == SOURCE_SIDECAR else reading.tag
        # Values come off the file, so they are printed as text: a keyword like "[b]" is a
        # keyword, not rich markup.
        table.add_row(Text(label), Text(reading.value), Text(tag))
    console.print(table)


def _render_tag_dump(console: Console, by_file: dict[str, dict[str, str]]) -> None:
    """
    Print every tag ExifTool reported, one table per file it came from.

    Each file is its own heading here, unlike the curated view: a sidecar and its photo can hold
    different values for the same tag, and ``--all`` is where somebody goes to see which is which.
    """
    for source, tags in by_file.items():
        console.print(source, style="bold", markup=False)
        table = _two_column_table("Tag", "Value")
        for tag, value in sorted(tags.items()):
            table.add_row(Text(tag), Text(value))
        console.print(table)


def _emit_json_line(payload: dict[str, object]) -> None:
    """Write one JSON object to stdout, unwrapped, so a pipe gets exactly one line per photo."""
    sys.stdout.write(json_line(payload))


def _show_one(
    console: Console,
    image_file: Path,
    *,
    all_tags: bool,
    as_json: bool,
    et: ExifToolLike | None = None,
) -> str | None:
    """
    Report a single photo, as a table or as one JSON line.

    Returns why one of its files could not be read, or None. What the other file holds is shown all
    the same.
    """
    if all_tags:
        by_file, problem = read_all_tags(image_file, et=et)
        if as_json:
            _emit_json_line(_json_report(image_file, problem, tags=by_file))
        else:
            _render_tag_dump(console, by_file)
        return problem

    readings, problem = read_fields(image_file, SHOWN_FIELDS, et=et)
    if as_json:
        fields = [asdict(reading) for reading in readings]
        _emit_json_line(_json_report(image_file, problem, fields=fields))
        return problem
    console.print(str(image_file), style="bold", markup=False)
    if readings:
        _render_readings(console, readings)
    elif problem is None:
        console.print("  no metadata", style="dim")
    return problem


def _json_report(image_file: Path, problem: str | None, **found: object) -> dict[str, object]:
    """Build the JSON line of one photo: ``error`` is there only when a file could not be read."""
    report: dict[str, object] = {"file": str(image_file), **found}
    if problem is not None:
        report["error"] = problem
    return report


def show(  # noqa: PLR0913 - cyclopts entry point; each arg is a CLI flag.
    inputs: InputsFlag = None,
    *,
    image_extensions: ScanExtensionsFlag = DEFAULT_EXTENSIONS,
    recursive: ScanRecursiveFlag = DEFAULT_RECURSIVE,
    all_tags: ShowAllTagsFlag = False,
    as_json: ShowAsJsonFlag = False,
    video: Annotated[VideoScanConfig, Parameter(name="*")] = DEFAULT_VIDEO_SCAN_OPTIONS,
) -> None:
    """
    Print the metadata a photo already carries, without changing anything.

    The read side of ``set``: title, description, keywords, creator, copyright, camera, and place,
    each with the ExifTool tag it came from and a note when the value lives in the XMP sidecar
    rather than the photo. A field two tags disagree about is listed twice, which is the whole point
    of showing the tag: it is how a stale caption in the photo, shadowed by its sidecar, becomes
    visible.

    Add ``--all`` for every tag ExifTool can read, and ``--json`` to pipe any of it elsewhere.

    Exit status: returns 1 if a photo or its sidecar could not be read (damaged, or no permission).
    The rest of the photos are still shown.

    Examples:
        photo-tagger show -i IMG_0001.CR3

        photo-tagger show -i ~/Pictures/Shoot -r --json | jq '.fields[] | select(.label)'
    """
    export_exiftool_path()
    _quiet_logging()
    # Unwrapped: a line break inside a path makes it useless to a script, or to copy.
    console = Console(soft_wrap=True)
    # Errors go to stderr, so `show --json | jq` never reads one as a line of the report.
    errors = Console(stderr=True, soft_wrap=True)
    image_files = _discover(errors, inputs, image_extensions, recursive=recursive, video=video)
    telemetry.note(photos=len(image_files))
    failed = False
    # One ExifTool process for the whole report: a folder of five thousand photos must not pay a
    # process spawn each.
    try:
        with managed_helper(None) as helper:
            for image_file in image_files:
                problem = _show_one(
                    console,
                    image_file,
                    all_tags=all_tags,
                    as_json=as_json,
                    et=helper,
                )
                if problem is not None:
                    failed = True
                    errors.print(
                        f"Could not read {image_file}: {problem}",
                        style="red",
                        markup=False,
                    )
    except FileNotFoundError as exc:
        _stop_on_missing_file(errors, exc)
    except PhotoTaggerError as exc:
        _stop_on_error(errors, exc)
    if failed:
        raise SystemExit(1)


@dataclass(slots=True)
class _FieldsTally:
    """What a ``set`` run did to each photo."""

    written: int = 0
    failed: list[Path] = field(default_factory=list)
    # A template found nothing on the photo, so that field was left unwritten.
    skipped: int = 0
    # Everything asked for was already on the photo, and --preserve-copyright kept it.
    kept: int = 0
    # The photo already held the very values asked for, so no file was touched.
    unchanged: int = 0


def _write_fields(
    image_files: list[Path],
    fields: ExtraFields,
    *,
    output: OutputConfig,
    journal: UndoJournal | None,
    tally: _FieldsTally,
) -> None:
    """
    Stamp every photo with *fields*, filled from its own tags, where *output* says to write.

    One ExifTool process for the batch, and one batched read of the tags the templates need before
    it, so a thousand photos cost two round trips plus one write each. Counts go into *tally* as
    they happen, so a Ctrl-C still leaves the count of what was written.
    """
    policy = _policy_for(image_files, fields, output)
    with managed_helper(None) as helper:
        unreadable: dict[Path, str] = {}
        sources = read_field_sources(
            image_files,
            fields.source_tags,
            et=helper,
            unreadable=unreadable,
        )
        for image_file in image_files:
            if image_file in unreadable:
                # Written blind, --preserve-copyright would replace the notice it must protect.
                logger.error(
                    "field_sources_read_failed",
                    file=str(image_file),
                    error=unreadable[image_file],
                )
                tally.failed.append(image_file)
                continue
            missing: list[str] = []
            changes = _resolve_for(fields, image_file, sources[image_file], output, skipped=missing)
            tally.skipped += bool(missing)
            if changes.is_empty():
                # Nothing to write because the photo keeps what it has, not because a template
                # found nothing: that one is counted as skipped.
                tally.kept += not missing
            else:
                _count_write(
                    tally,
                    image_file,
                    write_photo(image_file, changes, policy, et=helper, journal=journal),
                )


def _policy_for(image_files: list[Path], fields: ExtraFields, output: OutputConfig) -> WritePolicy:
    """Return where and how *output* says to write *fields*, for the write and its preview."""
    mode, overrides = resolve_sidecar_mode(output), resolve_sidecar_overrides(output)
    return WritePolicy(
        sidecar_mode=mode,
        sidecar_overrides=overrides,
        backup=output.backup_xmp,
        seed_raws=raws_by_photo(image_files, mode, overrides),
        extra_fields=fields,
    )


def _count_write(tally: _FieldsTally, image_file: Path, outcome: PhotoWrite) -> None:
    """Count one photo's write: failed, written, or why the photo was left alone."""
    if not outcome.saved:
        tally.failed.append(image_file)
    elif outcome.written:
        tally.written += 1
    elif outcome.landed.is_empty():
        tally.kept += 1  # the RAW of the same name keeps its own in the sidecar the two share
    else:
        tally.unchanged += 1


def _resolve_for(
    fields: ExtraFields,
    image_file: Path,
    sources: FieldSources,
    output: OutputConfig,
    *,
    skipped: list[str] | None = None,
) -> PhotoChanges:
    """Render one photo's fields, each file of the save preserving only what it carries."""
    targets = plan_writes(
        image_file,
        resolve_sidecar_mode(output),
        resolve_sidecar_overrides(output),
    )
    return changes_per_file(
        targets,
        lambda target: PhotoChanges(
            extra=sources.resolve(fields, target, photo=str(image_file), skipped=skipped),
        ),
    )


def set_fields(  # noqa: PLR0913 - cyclopts entry point; each arg is a CLI flag.
    inputs: InputsFlag = None,
    *,
    image_extensions: ScanExtensionsFlag = DEFAULT_EXTENSIONS,
    recursive: ScanRecursiveFlag = DEFAULT_RECURSIVE,
    sidecar_mode: SetSidecarModeFlag = None,
    use_sidecar: SetUseSidecarFlag = None,
    sidecar_overrides: SetSidecarOverridesFlag = None,
    backup_xmp: SetBackupXmpFlag = True,
    undo_log: SetUndoLogFlag = True,
    dry_run: SetDryRunFlag = False,
    copyright_config: Annotated[CopyrightConfig, Parameter(name="*")] = DEFAULT_COPYRIGHT_OPTIONS,
    video: Annotated[VideoScanConfig, Parameter(name="*")] = DEFAULT_VIDEO_SCAN_OPTIONS,
) -> None:
    """
    Write copyright, creator, and any other tag, without calling a model.

    The fields no model can guess. ``tag`` writes them too, in the same pass as the generated
    metadata; this is for the photos that are already tagged, or for a library you want credited
    without paying for inference.

    The year comes from each photo, not from today: ``{year}`` in a notice becomes the year that
    photo was taken (its capture date in EXIF, XMP, or IPTC), so one command stamps a decade of
    shoots correctly. A photo that already has a name or a notice keeps it, unless you pass
    ``--no-preserve-copyright``.

    No keyword, title, or description is read or rewritten. Like every save, a write also names
    photo-tagger in the file (ProcessingSoftware, and an xmpMM:History event). Writes are recorded,
    so ``photo-tagger undo`` puts back a run that went to the wrong folder.

    Exit status: 1 when nothing was asked for, no photo matched, or any write failed.

    Examples:
        photo-tagger set -i ~/Pictures/2025 -r --embed-in-photo \
            --artist "Ada Lovelace" \
            --copyright "Copyright (c) {year} {artist}, All rights reserved" \
            --marked

        photo-tagger set -i photo.jpg --set "XMP-xmpRights:WebStatement=https://example.com/terms"
    """
    export_exiftool_path()
    _quiet_logging()
    # Unwrapped, as in show.
    console = Console(soft_wrap=True)
    errors = Console(stderr=True, soft_wrap=True)
    try:
        fields = to_extra_fields(copyright_config)
    except FieldError as exc:
        errors.print(f"[red]{escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from exc
    if fields.is_empty:
        errors.print(
            "[yellow]Nothing to set. Pass --artist, --copyright, --rights, --marked, or "
            "--set TAG=VALUE.[/yellow]",
        )
        raise SystemExit(1)

    image_files = _discover(errors, inputs, image_extensions, recursive=recursive, video=video)
    output = OutputConfig(
        backup_xmp=backup_xmp,
        sidecar_mode=sidecar_mode,
        use_sidecar=use_sidecar,
        sidecar_overrides=sidecar_overrides,
    )
    telemetry.note(photos=len(image_files))
    _refuse_fields_no_target_can_hold(errors, image_files, fields, output)
    note_videos_get_sidecars(errors, image_files, resolve_sidecar_mode(output))
    _note_what_a_sidecar_leaves_out(errors, image_files, fields, output)
    if dry_run:
        try:
            _preview_fields(console, errors, image_files, fields, output)
        except FileNotFoundError as exc:
            _stop_on_missing_file(errors, exc)
        except PhotoTaggerError as exc:
            _stop_on_error(errors, exc)
        return

    journal = open_journal(datetime.now(tz=UTC), enabled=undo_log)
    tally = _FieldsTally()
    try:
        _write_fields(image_files, fields, output=output, journal=journal, tally=tally)
    except FileNotFoundError as exc:
        _stop_on_missing_file(errors, exc)
    except PhotoTaggerError as exc:
        _stop_on_error(errors, exc)
    except KeyboardInterrupt as exc:
        # The photos written so far stay written: say how many, and where undo finds them.
        telemetry.note(written=tally.written, failed=len(tally.failed))
        errors.print("[yellow]Stopped.[/yellow]")
        _report_fields(console, errors, tally, len(image_files), journal=journal, stopped=True)
        raise SystemExit(INTERRUPTED_EXIT) from exc
    telemetry.note(written=tally.written, failed=len(tally.failed))
    _report_fields(console, errors, tally, len(image_files), journal=journal)


def _report_fields(  # noqa: PLR0913 - two consoles and the counts and how the run ended.
    console: Console,
    errors: Console,
    tally: _FieldsTally,
    total: int,
    *,
    journal: UndoJournal | None = None,
    stopped: bool = False,
) -> None:
    """Print what a ``set`` run did, and exit 1 when any write failed (unless it was stopped)."""
    console.print(f"[green]Wrote {tally.written} of {total} photo(s).[/green]")
    if journal is not None and journal.entries:
        console.print(f"Undo journal: {escape_markup(str(journal.path))}")
    if tally.unchanged:
        console.print(f"{tally.unchanged} photo(s) already held these values; nothing was written.")
    if tally.kept:
        console.print(
            f"{tally.kept} photo(s) already carried everything asked for, and kept it. Pass "
            "--no-preserve-copyright to replace it.",
        )
    if tally.skipped:
        console.print(
            f"[yellow]{tally.skipped} photo(s) got no notice: the template found nothing on "
            'them. End the placeholder with a fallback, such as {year|""}, to write one '
            "anyway.[/yellow]",
        )
    if tally.failed:
        errors.print(
            f"[red]{len(tally.failed)} failed; see the warnings above for what ExifTool said."
            "[/red]",
        )
        if not stopped:
            raise SystemExit(1)


def _discover(
    errors: Console,
    inputs: list[Path] | None,
    image_extensions: str,
    *,
    recursive: bool,
    video: VideoScanConfig,
) -> list[Path]:
    """
    Resolve the files to read or write, or end the command with a clean message.

    "Nothing matched" and "that path is unusable" end with exit 1. A scan that found only the clips
    of Live Photos ends with exit 0, as tag does: the clips were left out on purpose.
    """
    try:
        batch = discover_batch(
            inputs,
            scan_extensions(image_extensions, video),
            recursive=recursive,
            live_photos=video.video_live_photos,
        )
    except DiscoveryError as exc:
        errors.print(f"[red]{escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from exc
    if not batch.files:
        errors.print(
            "[yellow]Every file found is the clip of a Live Photo, so there is nothing to do. "
            "Pass --video-live-photos to take them.[/yellow]",
        )
        raise SystemExit(0)
    return batch.files


def _refuse_fields_no_target_can_hold(
    console: Console,
    image_files: list[Path],
    fields: ExtraFields,
    output: OutputConfig,
) -> None:
    """
    Stop before the first photo when every write goes to a sidecar and no tag fits in one.

    A sidecar holds XMP only, so a --set of EXIF or IPTC tags would fail on every photo, one log
    line at a time, and end in a count of failures that does not say why.
    """
    mode = resolve_sidecar_mode(output)
    overrides = resolve_sidecar_overrides(output)
    only_sidecars = all(
        target.use_sidecar
        for image_file in image_files
        for target in plan_writes(image_file, mode, overrides)
    )
    if only_sidecars and not sidecar_can_hold(fields.preview(datetime.now(tz=UTC).year)):
        console.print(
            "[red]Every tag asked for is EXIF or IPTC, and an XMP sidecar holds neither. "
            f"{_how_to_reach_the_photos(image_files, overrides)}[/red]",
        )
        raise SystemExit(1)


def _how_to_reach_the_photos(only_sidecar: list[Path], overrides: SidecarOverrides | None) -> str:
    """Name the flag that writes into the files of *only_sidecar*, which get no more than that."""
    photos = [path for path in only_sidecar if not is_video(path)]
    if not photos:
        return "A video only ever gets a sidecar, so set XMP tags for it."
    suffixes = {path.suffix.lower() for path in photos}
    # An override wins over the other two flags, so they would not help there.
    if suffixes & set(overrides or ()):
        flags = " ".join(f"--sidecar-override {suffix[1:]}=photo" for suffix in sorted(suffixes))
        return f"Write into the photos with {flags}."
    return "Write into the photos with --embed-in-photo or --sidecar-mode both."


def _note_what_a_sidecar_leaves_out(
    console: Console,
    image_files: list[Path],
    fields: ExtraFields,
    output: OutputConfig,
) -> None:
    """
    Name the --set tags that do nothing in the files that get only a sidecar.

    An EXIF or IPTC tag was dropped there while the run said that it wrote the photo. And a deleted
    tag stayed in the file itself: somebody who removes a private place must know that.
    """
    mode = resolve_sidecar_mode(output)
    overrides = resolve_sidecar_overrides(output)
    only_sidecar = [path for path in image_files if not writes_into_photo(path, mode, overrides)]
    if not only_sidecar:
        return
    fix = _how_to_reach_the_photos(only_sidecar, overrides)
    held = sidecar_writable(fields.tags)
    if left_out := sorted(fields.tags.keys() - held.keys()):
        console.print(
            f"[yellow]An XMP sidecar cannot hold {escape_markup(', '.join(left_out))}, so a file "
            f"that gets only a sidecar does not get it. {fix}[/yellow]",
        )
    if deleted := sorted(tag for tag, value in held.items() if not value):
        console.print(
            f"[yellow]A delete in a sidecar leaves the photo or video alone: if that file holds "
            f"{escape_markup(', '.join(deleted))}, it is still there. {fix}[/yellow]",
        )


def _preview_fields(
    console: Console,
    errors: Console,
    image_files: list[Path],
    fields: ExtraFields,
    output: OutputConfig,
) -> None:
    """
    Print the tags each photo would get under ``--dry-run``, without opening it for writing.

    A photo that the real run would refuse to touch is named as an error, and exits 1 as there.
    """
    policy = _policy_for(image_files, fields, output)
    unreadable: dict[Path, str] = {}
    with managed_helper(None) as helper:
        sources = read_field_sources(
            image_files,
            fields.source_tags,
            et=helper,
            unreadable=unreadable,
        )
        for image_file in image_files:
            if image_file in unreadable:
                reason = escape_markup(f"{image_file}: {unreadable[image_file]}")
                errors.print(f"[red]Could not read the tags already on {reason}[/red]")
                continue
            console.print(str(image_file), style="bold", markup=False)
            table = _two_column_table("Tag", "Value")
            changes = without_raw_credit(
                image_file,
                _resolve_for(fields, image_file, sources[image_file], output),
                policy,
                et=helper,
            )
            # One row per tag, as the write sends them: two spellings of one tag are one write.
            tags = changes.in_any_file().extra
            if not writes_into_photo(image_file, policy.sidecar_mode, policy.sidecar_overrides):
                tags = sidecar_writable(tags)
            for tag, value in one_spelling_each(tags).items():
                table.add_row(Text(tag), Text(value))
            console.print(table)
    if unreadable:
        raise SystemExit(1)
