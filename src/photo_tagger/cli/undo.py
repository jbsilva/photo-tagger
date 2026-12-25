"""The ``undo`` command: put back what a run wrote, from its journal."""

import os
import shlex
lazy from pathlib import Path

from rich.console import Console
from rich.markup import escape as escape_markup

from photo_tagger import telemetry
from photo_tagger.cli.options import (
    UndoDryRunFlag,  # noqa: TC001 - cyclopts reads flag annotations at runtime.
    UndoForceFlag,  # noqa: TC001 - cyclopts reads flag annotations at runtime.
    UndoRunFlag,  # noqa: TC001 - cyclopts reads flag annotations at runtime.
    UndoShowListFlag,  # noqa: TC001 - cyclopts reads flag annotations at runtime.
)
from photo_tagger.logging_setup import quiet_console_logging
from photo_tagger.metadata.undo import (
    DELETED,
    RESTORED,
    UndoError,
    UndoResult,
    count_targets,
    latest_journal,
    list_journals,
    read_journal,
    settle_journal,
    undo_run,
)


def _render_journal_list(console: Console) -> None:
    """Print the recorded runs, newest first, with how many files each one wrote."""
    journals = list_journals()
    if not journals:
        console.print("No recorded runs to undo.")
        return
    console.print("Recorded runs (newest first):\n")
    for path in journals:
        try:
            entries = count_targets(read_journal(path))
        except UndoError:  # pragma: no cover - listing must survive one unreadable journal
            entries = 0
        console.print(
            f"  {escape_markup(path.name)}  {entries} file(s)  {escape_markup(str(path))}",
        )


# Undo outcomes that mean the file is back as it was. Anything else needs the user's attention,
# so it decides the exit code.
_UNDO_OK_ACTIONS = frozenset({RESTORED, DELETED})


def _render_undo_results(results: list[UndoResult], console: Console, *, dry_run: bool) -> bool:
    """Print one line per entry and return True when every one of them was put back."""
    verb = "Would undo" if dry_run else "Undoing"
    console.print(f"{verb} {len(results)} write(s)\n")
    for result in results:
        ok = result.action in _UNDO_OK_ACTIONS
        colour = "green" if ok else "yellow"
        mark = f"[{colour}]{result.action:<9}[/{colour}]"
        detail = f"  ({escape_markup(result.detail)})" if result.detail else ""
        console.print(f"  {mark}  {escape_markup(str(result.target))}{detail}")
    skipped = [result for result in results if result.action not in _UNDO_OK_ACTIONS]
    if skipped:
        console.print(f"\n[yellow]{len(skipped)} entry/entries left alone.[/yellow]")
    elif dry_run:
        console.print("\n[green]Every recorded write would be put back.[/green]")
    else:
        console.print("\n[green]Every recorded write was put back.[/green]")
    return not skipped


def _render_older_run(journal_path: Path, console: Console, *, dry_run: bool) -> None:
    """
    Name the command for the run before *journal_path*, after an undo that put nothing back.

    An entry that cannot be undone stays in its journal, since the file may be on a drive that is
    not connected, and a damaged journal stays too. Without this line, each plain ``undo`` would
    pick the same run and stop there.
    """
    journals = list_journals()
    # Resolved: --run can name the journal by a relative path, or through a symlink.
    names = [path.resolve() for path in journals]
    here = journal_path.resolve()
    if here not in names:
        return
    older = journals[names.index(here) + 1 :]
    if older:
        path = str(older[0])
        # cmd.exe takes the single quotes of a POSIX shell as part of the path.
        quoted = f'"{path}"' if os.name == "nt" else shlex.quote(path)
        command = f"photo-tagger undo --run {quoted}{' --dry-run' if dry_run else ''}"
        console.print(f"To undo the run before this one: {escape_markup(command)}")


def undo(
    *,
    run: UndoRunFlag = None,
    show_list: UndoShowListFlag = False,
    dry_run: UndoDryRunFlag = False,
    force: UndoForceFlag = False,
) -> None:
    """
    Put back what the last tagging run wrote.

    Every run records the files it writes (unless ``--no-undo-log`` was passed), so a batch tagged
    with the wrong prompt or the wrong vocabulary can be reverted in one command: sidecars the run
    created are deleted, and files it overwrote are restored from ExifTool's ``*_original`` backup.

    A file that changed since the run is left alone unless ``--force`` says otherwise, and a file
    written with ``--no-backup-xmp`` cannot be restored at all: there is no copy of what it held.
    Saves from the desktop GUI land in the same journal folder, unless its undo recording is off.

    Exit status: 1 when there is nothing to undo or when any entry was left alone; 0 when every
    recorded write was put back.
    """
    quiet_console_logging()
    # Unwrapped: a line break inside a path makes it useless to a script, or to copy.
    console = Console(soft_wrap=True)
    if show_list:
        _render_journal_list(console)
        return

    journal_path = run or latest_journal()
    if journal_path is None:
        console.print("No recorded runs to undo.")
        raise SystemExit(1)

    try:
        records = read_journal(journal_path)
    except UndoError as exc:
        console.print(f"[red]{escape_markup(str(exc))}[/red]")
        _render_older_run(journal_path, console, dry_run=dry_run)
        raise SystemExit(1) from exc
    if not records:
        console.print(f"{escape_markup(str(journal_path))} records no writes.")
        _render_older_run(journal_path, console, dry_run=dry_run)
        raise SystemExit(1)

    verb = "Would undo" if dry_run else "Undoing"
    console.print(f"{verb} run {escape_markup(journal_path.name)}")
    results: list[UndoResult] = []
    try:
        undo_run(records, force=force, dry_run=dry_run, results=results)
    finally:
        # Also on Ctrl-C: the files already put back leave the journal, or the next undo
        # would find them changed and refuse them.
        if not dry_run:
            settle_journal(journal_path, records, results)
    put_back = sum(result.action in _UNDO_OK_ACTIONS for result in results)
    telemetry.note(entries=len(results), put_back=put_back, left_alone=len(results) - put_back)
    if not _render_undo_results(results, console, dry_run=dry_run):
        if not put_back:
            _render_older_run(journal_path, console, dry_run=dry_run)
        raise SystemExit(1)
