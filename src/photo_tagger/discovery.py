"""Resolve user-supplied inputs (files, directories, skip lists) into a final image batch."""

import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
lazy from collections.abc import Callable, Collection, Iterator
lazy from pathlib import Path

from filelock import FileLock, Timeout
from loguru import logger

from photo_tagger.config import VIDEO_EXTENSIONS
from photo_tagger.errors import DiscoveryError
from photo_tagger.keywords import fold_key
from photo_tagger.metadata import find_live_photo_videos, find_tagged_images
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


def parse_extensions(image_extensions: str) -> set[str]:
    """
    Normalize comma-separated extensions into a set like {".cr3", ".jpg"}.

    Examples:
        >>> sorted(parse_extensions("cr3, jpg ,PNG"))
        ['.PNG', '.cr3', '.jpg']
    """
    return {
        f".{ext.strip().lstrip('.')}"
        for ext in image_extensions.split(",")
        if ext.strip().lstrip(".")
    }


def _iter_directory_matches(
    directory: Path,
    casefolded_exts: set[str],
    *,
    recursive: bool,
) -> Iterator[Path]:
    """
    Yield every file under *directory* whose suffix (casefolded) is in *casefolded_exts*.

    pathlib.Path.glob is case-sensitive on Linux and APFS-case-sensitive volumes, so matching
    ``--ext cr3`` against ``IMG_0001.CR3`` used to silently return nothing on those filesystems.
    Walking the directory once and comparing ``suffix.casefold()`` gives us the case-insensitive
    behavior the ``--ext`` help text has always advertised. The suffix is checked first: it costs no
    system call, where ``is_file`` is a stat per entry, slow on a network share.
    """
    for path in _directory_entries(directory, recursive=recursive):
        if path.suffix.casefold() not in casefolded_exts:
            continue
        try:
            is_file = path.is_file()
        except OSError as exc:
            logger.warning("directory_entry_stat_failed", path=str(path), error=str(exc))
            continue
        if is_file:
            yield path


def _log_scan_error(exc: OSError) -> None:
    """Report a folder that could not be listed; the walk goes on with the rest of the tree."""
    logger.warning("directory_scan_failed", directory=str(exc.filename), error=str(exc))


# Folders that NAS systems and operating systems fill with copies and thumbnails of the photos
# beside them. Synology keeps about five JPEG thumbnails per photo in @eaDir, so a recursive run
# tagged each photo six times over and wrote sidecars into the thumbnail folders.
_SYSTEM_FOLDERS = frozenset(
    name.casefold()
    for name in (
        "@eaDir",
        "#recycle",
        "#snapshot",
        "@Recycle",
        "@Recently-Snapshot",
        "$RECYCLE.BIN",
        "System Volume Information",
    )
)

# Folders that another app manages as one document: the libraries of Apple Photos, iPhoto, and
# Aperture, Lightroom's previews and cloud library, Capture One catalogs, and video projects. Beside
# the originals they hold smaller copies of each photo, so a scan of ~/Pictures paid for a photo up
# to three times, and wrote where only that app should.
_LIBRARY_SUFFIXES = frozenset(
    {
        ".photoslibrary",
        ".photolibrary",
        ".migratedphotolibrary",
        ".aplibrary",
        ".migratedaplibrary",
        ".lrdata",
        ".lrlibrary",
        ".cocatalog",
        ".imovielibrary",
        ".tvlibrary",
        ".fcpbundle",
    },
)


def _is_hidden_or_system(name: str) -> bool:
    """
    Say whether a folder scan must skip *name*: dot names and NAS or OS system folders.

    Dot names cover macOS's ``._IMG_0001.JPG`` resource forks (they carry the photo's extension but
    no image, so they failed the run), ``.Trashes``, and ``.Spotlight-V100``.
    """
    return name.startswith(".") or name.casefold() in _SYSTEM_FOLDERS


def _directory_entries(directory: Path, *, recursive: bool) -> Iterator[Path]:
    """
    Yield the entries under *directory*, skipping any folder that cannot be listed.

    An error raised inside ``rglob`` ends the whole generator, so one unreadable subfolder (or a NAS
    share that drops for a moment) used to cut the scan short. The walk reports each folder's error
    on its own and carries on. Hidden and system entries are left out (see
    :func:`_is_hidden_or_system`); a file the user names on the command line is not.

    The walk does not follow a symlinked folder, which could lead out of the library or back into
    it, and does not enter the library of another app (:data:`_LIBRARY_SUFFIXES`) unless *directory*
    is one. Each one it passes is logged once, so a photo that is missing from a run can be traced.
    """
    if recursive:
        yield from _walk(directory)
        return
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        _log_scan_error(exc)
        return
    yield from (entry for entry in entries if not _is_hidden_or_system(entry.name))


def _walk(directory: Path) -> Iterator[Path]:
    """
    Yield the files under *directory*, top-down and in listing order, as ``Path.walk`` would.

    A walk of its own because ``Path.walk`` files a symlinked folder among the file names, where
    telling it apart costs a stat per name. ``os.scandir`` already knows each entry's type.
    """
    folders = [directory]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError as exc:
            _log_scan_error(exc)
            continue
        subfolders: list[Path] = []
        for entry in entries:
            if _is_hidden_or_system(entry.name):
                continue
            path = folder / entry.name
            if not _is_folder(entry):
                yield path
            elif entry.is_symlink():
                _log_left_out("directory_symlink_not_followed", path)
            elif path.suffix.casefold() in _LIBRARY_SUFFIXES:
                _log_left_out("photo_library_not_scanned", path)
            else:
                subfolders.append(path)
        # Reversed onto the stack, so the first subfolder listed is the next one walked.
        folders.extend(reversed(subfolders))


# The folders already reported as left out. A watch walks the tree again every few seconds, and one
# line per folder at each poll would bury the lines about photos.
_reported_folders: set[Path] = set()


def _log_left_out(event: str, folder: Path) -> None:
    """Log that a scan left *folder* out, once per process."""
    if folder not in _reported_folders:
        _reported_folders.add(folder)
        logger.info(event, path=str(folder))


def _is_folder(entry: os.DirEntry[str]) -> bool:
    """
    Say whether *entry* is a folder or a symlink to one.

    An unreadable entry counts as a file.
    """
    try:
        return entry.is_dir()
    except OSError:
        return False


def resolve_image_files(
    inputs: list[Path],
    ext_set: set[str],
    *,
    recursive: bool,
) -> list[Path]:
    """
    Resolve provided inputs into a list of files.

    - Directories are expanded by extension (honouring --recursive).
    - Explicit files are accepted as is (the extension filter does not apply).
    - Extension matching is case-insensitive: ``--ext cr3`` accepts ``.cr3``,
      ``.CR3``, ``.Cr3`` etc. so a Canon-style naming convention works on
      Linux and case-sensitive APFS volumes too.
    - Order is preserved and duplicates are removed.

    It is a walk of the file system only: the watcher calls it on each poll, and the GUI on its UI
    thread, so it never starts ExifTool.
    """
    explicit, scanned = _split_inputs(inputs, ext_set, recursive=recursive)
    return [*explicit, *scanned]


def _split_inputs(
    inputs: list[Path],
    ext_set: set[str],
    *,
    recursive: bool,
) -> tuple[list[Path], list[Path]]:
    """Return the files named on the command line and the files a folder scan found, deduped."""
    casefolded_exts = {ext.casefold() for ext in ext_set}
    files_from_dirs: list[Path] = []
    files_explicit: list[Path] = []

    for path in inputs:
        try:
            path_resolved = path.resolve()
        except OSError:
            path_resolved = path
        if path_resolved.is_dir():
            files_from_dirs.extend(
                _iter_directory_matches(path_resolved, casefolded_exts, recursive=recursive),
            )
        elif path_resolved.is_file():
            files_explicit.append(path_resolved)
        else:
            logger.warning("input_not_file_or_dir", path=str(path))

    # Explicit files were resolved above and directory entries come from an already-resolved root,
    # so the string itself is a stable dedup key; re-resolving here would re-stat every file (and,
    # unguarded, let a flaky network mount raise where the guarded resolve() above would not).
    seen: set[str] = set()
    explicit = _first_of_each(files_explicit, seen)
    return explicit, _first_of_each(files_from_dirs, seen)


def _first_of_each(files: list[Path], seen: set[str]) -> list[Path]:
    """Keep the files not in *seen*, in order, and add each to it."""
    kept: list[Path] = []
    for path in files:
        key = str(path)
        if key not in seen:
            kept.append(path)
            seen.add(key)
    return kept


@dataclass(frozen=True, slots=True)
class DiscoveredBatch:
    """The files a run found, and how many Live Photo clips it left out of them."""

    files: list[Path]
    live_photos_skipped: int = 0


def skip_live_photos(
    files: list[Path],
    *,
    keep: Collection[Path] = (),
    et: ExifToolLike | None = None,
) -> tuple[list[Path], int]:
    """
    Leave out the motion clips of iPhone Live Photos; return the rest and how many went.

    A Live Photo is a still and a short MOV. The clip adds nothing the still does not show, so
    tagging it costs a model call for nothing. The still need not be in the batch: the clip carries
    the mark itself, so the rule holds in whatever order a watch sees the two. The files in *keep*
    (named on the command line) stay, as the user asked for them by name.
    """
    candidates = [
        path for path in files if path.suffix.casefold() in VIDEO_EXTENSIONS and path not in keep
    ]
    if not candidates:
        return files, 0
    live = find_live_photo_videos(candidates, et=et)
    if not live:
        return files, 0
    for path in live:
        logger.info("live_photo_video_skipped", file=str(path))
    return [path for path in files if path not in live], len(live)


def discover_batch(
    inputs: list[Path] | None,
    image_extensions: str,
    *,
    recursive: bool,
    live_photos: bool,
) -> DiscoveredBatch:
    """
    Resolve and validate a batch, exiting if the inputs are unusable.

    Unless *live_photos* is set, the clips of Live Photos that a folder scan found are left out.
    Only a scan that matched nothing raises: a folder of Live Photos alone is an empty batch.
    """
    ext_set = parse_extensions(image_extensions)
    if not ext_set:
        msg = f"No valid extensions in {image_extensions!r}"
        logger.error("no_valid_extensions_provided", raw_input=image_extensions)
        raise DiscoveryError(msg)
    logger.debug("parsed_extensions", extensions=sorted(ext_set))

    if not inputs:
        msg = "No inputs provided. Pass one or more --input/-i paths (files or directories)"
        logger.error(
            "no_inputs_provided",
            hint="Pass one or more --input/-i paths (files or directories)",
        )
        raise DiscoveryError(msg)

    explicit, scanned = _split_inputs(inputs, ext_set, recursive=recursive)
    if not explicit and not scanned:
        msg = f"No image files found in {', '.join(map(str, inputs))}"
        logger.error(
            "no_image_files_found",
            inputs=[str(p) for p in inputs],
            recursive=recursive,
            extensions=sorted(ext_set),
        )
        raise DiscoveryError(msg)

    if live_photos:
        # The clips stay, or a later step (tag's video triage) sorts them: no count to report yet.
        image_files = [*explicit, *scanned]
        logger.info("image_files_discovered", count=len(image_files))
        return DiscoveredBatch(image_files, 0)
    scanned, skipped = skip_live_photos(scanned)
    image_files = [*explicit, *scanned]
    logger.info("image_files_discovered", count=len(image_files), live_photos_skipped=skipped)
    return DiscoveredBatch(image_files, skipped)


def resolve_image_batch(
    inputs: list[Path] | None,
    image_extensions: str,
    *,
    recursive: bool,
    live_photos: bool = True,
) -> list[Path]:
    """Resolve and validate a batch of files; see :func:`discover_batch`."""
    return discover_batch(
        inputs,
        image_extensions,
        recursive=recursive,
        live_photos=live_photos,
    ).files


def _parse_skip_file(skip_file: Path) -> set[str]:
    """Return the entries of *skip_file*: its lines, less the blank ones and the ``#`` comments."""
    # utf-8-sig: a BOM would be read as part of the first name, which would then match no photo.
    content = skip_file.read_text(encoding="utf-8-sig")
    return {
        stripped
        for line in content.splitlines()
        if (stripped := line.strip()) and not stripped.startswith("#")
    }


def load_skip_list(
    skip_file: Path,
    *,
    appended_to: Path | None = None,
    must_exist: bool = False,
) -> set[str]:
    """
    Read a newline-delimited list of names or paths to skip.

    A missing file is an empty list: the resume recipe passes the same path to ``--skip-from`` and
    ``--append-to-skip-file`` (*appended_to*) from the very first run, before the run has created
    it. Any other missing file is most likely a typo, which would tag the whole library again, so
    it gets a warning. With *must_exist*, for a list that was there before, a missing file raises
    :class:`DiscoveryError`, as one that cannot be read does.
    """
    try:
        entries = _parse_skip_file(skip_file)
    except FileNotFoundError:
        # Not a check with exists() first: that is False for a read error of the share as well.
        if must_exist:
            msg = f"The skip list {skip_file} is gone"
            raise DiscoveryError(msg) from None
        if appended_to is not None and skip_file.absolute() == appended_to.absolute():
            logger.info("skip_file_missing_treated_as_empty", file=str(skip_file))
        else:
            logger.warning("skip_file_missing_nothing_skipped", file=str(skip_file))
        return set()
    except (OSError, UnicodeDecodeError) as exc:
        logger.error("skip_file_read_failed", file=str(skip_file), error=str(exc))
        raise DiscoveryError(str(exc)) from exc

    if entries:
        logger.info("skip_entries_loaded", count=len(entries), file=str(skip_file))
    else:
        logger.warning("skip_file_has_no_entries", file=str(skip_file))
    return entries


def _path_key(path: str) -> str:
    """
    Return the form a full-path skip entry is compared in.

    On Windows, normpath turns forward slashes into backslashes, so a list written either way
    matches the paths the scan finds there. Elsewhere it only folds ``./`` and doubled separators.
    """
    return fold_key(os.path.normpath(path))


def _split_skip_keys(skip_entries: set[str]) -> tuple[set[str], set[str]]:
    """Split skip entries into name-only keys and full-path keys (both folded)."""
    names = {entry for entry in skip_entries if os.sep not in entry and "/" not in entry}
    name_keys = {fold_key(entry) for entry in names}
    path_keys = {_path_key(entry) for entry in skip_entries - names}
    return name_keys, path_keys


def skip_list_matches(image_files: list[Path], skip_entries: set[str]) -> set[Path]:
    """
    Return the images in *image_files* named by *skip_entries*.

    An entry matches either by bare filename or by full path, both compared case-insensitively (the
    rule the CLI's ``--skip-from`` uses) and in either Unicode form: an old Mac disk stores é as e
    plus an accent, and a keyboard types one character. Shared by the CLI's list-filtering and the
    GUI's "deselect from a file" action, and by the appender, so that all honour one rule.
    """
    if not skip_entries:
        return set()
    name_keys, path_keys = _split_skip_keys(skip_entries)
    return {
        path
        for path in image_files
        if fold_key(path.name) in name_keys or _path_key(str(path)) in path_keys
    }


def filter_skipped_files(
    image_files: list[Path],
    skip_entries: set[str],
) -> tuple[list[Path], int]:
    """Return (kept, skipped_count) after applying the skip list."""
    matched = skip_list_matches(image_files, skip_entries)
    if not matched:
        return image_files, 0

    kept: list[Path] = []
    for path in image_files:
        if path in matched:
            logger.debug("skipping_file_from_list", file=str(path))
        else:
            kept.append(path)
    return kept, len(matched)


def apply_skip_file(
    image_files: list[Path],
    skip_file: Path | None,
    *,
    appended_to: Path | None = None,
    must_exist: bool = False,
) -> list[Path]:
    """Apply a skip-list file to a batch of resolved image paths (see :func:`load_skip_list`)."""
    if not skip_file:
        return image_files

    skip_entries = load_skip_list(skip_file, appended_to=appended_to, must_exist=must_exist)
    filtered, skipped = filter_skipped_files(image_files, skip_entries)
    if skipped:
        logger.info(
            "skip_list_applied",
            skipped=skipped,
            remaining=len(filtered),
            file=str(skip_file),
        )
    elif skip_entries:
        logger.warning("skip_list_matched_no_files", file=str(skip_file))
    return filtered


def _file_mtime_utc(path: Path) -> datetime:
    """Return the file's mtime as a UTC datetime."""
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _mtime_within_window(
    mtime: datetime,
    *,
    newer_than: datetime | None,
    older_than: datetime | None,
) -> bool:
    """Return True when *mtime* sits strictly inside the (newer_than, older_than) bounds."""
    if newer_than is not None and mtime <= newer_than:
        return False
    return not (older_than is not None and mtime >= older_than)


def apply_date_filter(
    image_files: list[Path],
    *,
    newer_than: datetime | None = None,
    older_than: datetime | None = None,
) -> list[Path]:
    """
    Keep only files whose mtime falls within the (newer_than, older_than) window.

    Both bounds are optional; either, both, or neither may be set. The comparison uses file mtime
    (which most cameras preserve through copy) because reading EXIF DateTimeOriginal off every image
    would mean another exiftool pass.

    Args:
        image_files: Files resolved by ``resolve_image_files``.
        newer_than: Drop files whose mtime is on or before this instant.
        older_than: Drop files whose mtime is on or after this instant.

    Returns:
        Filtered list preserving input order.
    """
    if newer_than is None and older_than is None:
        return image_files

    kept: list[Path] = []
    for path in image_files:
        try:
            mtime = _file_mtime_utc(path)
        except OSError as exc:
            logger.warning("date_filter_stat_failed", file=str(path), error=str(exc))
            continue
        if _mtime_within_window(mtime, newer_than=newer_than, older_than=older_than):
            kept.append(path)

    skipped = len(image_files) - len(kept)
    if skipped:
        logger.info(
            "date_filter_applied",
            skipped=skipped,
            remaining=len(kept),
            newer_than=newer_than.isoformat() if newer_than else None,
            older_than=older_than.isoformat() if older_than else None,
        )
    return kept


def apply_skip_tagged(
    image_files: list[Path],
    *,
    skip_tagged: bool,
    et: ExifToolLike | None = None,
) -> list[Path]:
    """
    Drop images that already have keywords, a description, or a title.

    Useful when a folder mixes new shots with photos that were already processed (by this tool, by
    Lightroom, or by hand) and the user does not want to redo the work. Pass *et* to reuse an
    already-open ExifTool helper across the batch.
    """
    if not skip_tagged or not image_files:
        return image_files

    tagged = find_tagged_images(image_files, et=et)
    if not tagged:
        logger.info("skip_tagged_no_matches", checked=len(image_files))
        return image_files

    kept: list[Path] = []
    for path in image_files:
        if path in tagged:
            logger.debug("skipping_already_tagged_file", file=str(path))
        else:
            kept.append(path)
    logger.info("skip_tagged_applied", skipped=len(tagged), remaining=len(kept))
    return kept


def _read_skip_entries(skip_file: Path) -> set[str]:
    """Read the entries of *skip_file* for an append, where a missing file is no warning."""
    try:
        return _parse_skip_file(skip_file)
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "append_skip_file_unreadable_starting_fresh",
            file=str(skip_file),
            error=str(exc),
        )
        return set()


# How long a second process may wait for another one's hold on the skip-file lock before giving up
# on this particular append. Bounded, not indefinite: filelock silently falls back to a lock by
# marker file on filesystems without native flock support (some network mounts), and that fallback
# cannot reclaim a marker left by a peer that crashed on a *different* host. An unbounded wait there
# would hang every future run forever instead of just losing one skip-file entry.
_SKIP_FILE_LOCK_TIMEOUT_SECONDS = 30.0


def _ends_a_line(path: Path) -> bool:
    """Say whether *path* is missing, empty, or ends with a newline: an append starts a line."""
    try:
        with path.open("rb") as handle:
            if handle.seek(0, os.SEEK_END) == 0:
                return True
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) in {b"\n", b"\r"}
    except FileNotFoundError:
        return True


def make_skip_list_appender(skip_file: Path | None) -> Callable[[Path], None] | None:
    """
    Build a callback that appends a file's full path to *skip_file* on each successful process.

    Existing entries are preserved; duplicates are not appended a second time. The file is created
    if it does not exist yet, so the same path can also be passed to ``--skip-from`` on later runs
    to short-circuit work that already completed.

    The returned callback is safe to invoke from worker threads (a per-callback lock serializes the
    membership check, the file write, and the seen-set update) and from concurrent processes sharing
    the same *skip_file* (an OS-level file lock guards the same critical section). Membership is
    re-read from disk on every call rather than cached: appends happen once per processed photo, not
    in a hot loop, so re-reading a small text file is cheap, and it is the only way to see another
    process's writes without relying on filesystem mtime resolution or client-side attribute
    caching.
    """
    if skip_file is None:
        return None

    if not skip_file.exists():
        # The cross-process lock file lives next to skip_file, so its parent must exist before
        # the first lock acquisition, not just before the first write. Non-fatal: if this fails
        # (e.g. permission denied), the later open("a") raises its own OSError, already handled.
        try:
            skip_file.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(
                "append_skip_file_parent_mkdir_failed",
                file=str(skip_file),
                error=str(exc),
            )
        logger.info("append_skip_file_will_be_created", file=str(skip_file))

    thread_lock = threading.Lock()
    # A blocking (but bounded) cross-process lock: unlike the top-level run lock in locking.py,
    # two processes legitimately appending to the same skip file should wait for each other, not
    # fail on first contention.
    process_lock = FileLock(str(skip_file) + ".lock", timeout=_SKIP_FILE_LOCK_TIMEOUT_SECONDS)

    def append(image_path: Path) -> None:
        # Record the full path, not the bare name: duplicate camera filenames across folders
        # (A/IMG_0001.CR3, B/IMG_0001.CR3) are the norm, and a name-only entry would make a
        # resumed recursive run silently skip photos that were never processed.
        # skip_list_matches accepts both forms, so older name-only files keep working.
        entry = str(image_path)
        try:
            with thread_lock, process_lock:
                # The rule of the run's own skip: a photo that the list already leaves out, by path
                # or by the bare name that older versions wrote, is not added again.
                if skip_list_matches([image_path], _read_skip_entries(skip_file)):
                    return
                try:
                    # A list edited by hand may end without a newline; the entry gets its own line.
                    lead = "" if _ends_a_line(skip_file) else "\n"
                    with skip_file.open("a", encoding="utf-8") as handle:
                        handle.write(lead + entry + "\n")
                except OSError as exc:
                    logger.warning(
                        "append_skip_file_write_failed",
                        file=str(skip_file),
                        entry=entry,
                        error=str(exc),
                    )
                    return
        except Timeout as exc:
            # Another process is holding the lock (or, on a filesystem without native flock
            # support, a stale marker from a peer that crashed on a different host and can never
            # be reclaimed). Either way, skip this one entry rather than hang the run.
            logger.warning(
                "append_skip_file_lock_timeout",
                file=str(skip_file),
                entry=entry,
                error=str(exc),
            )
            return
        except OSError as exc:
            # The lock file cannot be made (a folder that is missing or read-only): the photo is
            # tagged, and a list that cannot be kept must not turn that into a failure.
            logger.warning(
                "append_skip_file_write_failed",
                file=str(skip_file),
                entry=entry,
                error=str(exc),
            )
            return
        logger.debug("appended_to_skip_file", file=str(skip_file), entry=entry)

    return append
