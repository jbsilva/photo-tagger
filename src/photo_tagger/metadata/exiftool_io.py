"""ExifTool subprocess lifecycle, path safety, target indexing, and batched IPC."""

import contextlib
import json
import os
import threading
import weakref
from itertools import batched
from pathlib import Path
from typing import Any, Protocol
lazy import _thread
lazy from collections.abc import Callable, Generator, Sequence

from exiftool import (
    ExifToolHelper as PyExifToolHelper,  # type: ignore[attr-defined]
    exiftool as pyexiftool_process,
)
from exiftool.exceptions import (
    ExifToolException,
    ExifToolExecuteError,
    ExifToolNotRunning,
    ExifToolVersionError,
)
from loguru import logger

from photo_tagger.config import exiftool_executable
from photo_tagger.errors import PhotoTaggerError
from photo_tagger.metadata.codec import escaped_for_arguments, with_utf8_iptc
from photo_tagger.metadata.tags import (
    IGNORE_MINOR_ERRORS,
    IPTC_CHARSET_TAG,
    MINOR_ERROR_MARKER,
    TAG_EXIFTOOL_ERROR,
    TAG_EXIFTOOL_WARNING,
    block_damage,
)
from photo_tagger.metadata.write_plan import existing_sidecar
from photo_tagger.programs import find_program


def _no_death_signal(sig: object) -> Callable[..., Any] | None:  # noqa: ARG001 - pyexiftool's name
    """Give pyexiftool no preexec_fn to start ExifTool with (see the assignment below)."""
    return None


# On Linux, pyexiftool starts ExifTool with a preexec_fn that sets PR_SET_PDEATHSIG through ctypes.
# Python code between fork and exec can block for good when other threads run: two workers that
# started ExifTool at once hung, and so did their parents. ExifTool needs no signal to stop. It
# exits when its stdin closes, and the death of this process closes it.
# ty takes a module function for a constant; the hook has no public API either.
pyexiftool_process._set_pdeathsig = _no_death_signal  # ty: ignore[invalid-assignment]  # noqa: SLF001


def _read_answer(fd: int, end: bytes, block_size: int) -> bytes:
    """Read *fd* up to the marker *end*, and raise OSError when ExifTool closes it before that."""
    answer = bytearray()
    # The line break after the marker is two bytes on Windows.
    while not answer[-len(end) - 2 :].rstrip().endswith(end):
        block = os.read(fd, block_size)
        if not block:
            msg = "ExifTool closed its output in the middle of an answer"
            raise OSError(msg)
        answer += block
    return bytes(answer)


# pyexiftool's own reader does not look for the end of the pipe. When ExifTool stopped in the middle
# of a command, the thread that waited for the answer read nothing in a loop, for ever.
pyexiftool_process._read_fd_endswith = _read_answer  # ty: ignore[invalid-assignment]  # noqa: SLF001


class ExifToolStoppedError(PhotoTaggerError, OSError):
    """
    ExifTool ended before it answered: a crash, no memory, or the Ctrl-C the terminal sends it too.

    A plain OSError on purpose. A BrokenPipeError would read as a closed stdout, a ConnectionError
    as a lost model server, and a FileNotFoundError as a failure that no retry can fix.
    """


class ExifToolMissingError(PhotoTaggerError, FileNotFoundError):
    """
    No ExifTool to run: none on PATH, or a configured one that is not a program.

    A domain error, so ``tag`` and ``watch`` end with exit 1 and this message instead of a traceback
    and a crash report, and still a FileNotFoundError for the callers that ask what is missing.
    """


class ExifToolHelper(PyExifToolHelper):
    """The helper of pyexiftool, for an ExifTool that can stop at any time."""

    def run(self) -> None:
        """Start ExifTool, and name the program when it stops at once (a broken Perl, say)."""
        # The start asks for the version, and that command must not start a stopped ExifTool again.
        auto_start, self._auto_start = self._auto_start, False
        try:
            super().run()
        except (ExifToolStoppedError, ExifToolNotRunning, RuntimeError) as exc:
            msg = f"ExifTool does not run ({exc}); check it with: {self.executable} -ver"
            raise ExifToolStoppedError(msg) from exc
        finally:
            self._auto_start = auto_start

    def execute(self, *params: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as pyexiftool's own.
        """Run one command; end a process that stopped, so that no later call writes to it."""
        try:
            return super().execute(*params, **kwargs)
        except OSError as exc:
            if not self._running:
                raise  # it never started, or the call that starts it has ended it already
            process: Any = self._process  # its annotation says text, but the pipes carry bytes
            process.kill()
            _, errors = process.communicate()
            self._flag_running_false()
            said = " ".join(errors.decode(errors="replace").split())
            msg = f"ExifTool stopped before it answered{f': {said}' if said else ''}"
            raise ExifToolStoppedError(msg) from exc


class ExifToolLike(Protocol):
    """
    The part of pyexiftool's ExifToolHelper photo-tagger uses: the seam for a fake ExifTool.

    Every reader and writer takes one, so a test can pass one that replays what the real tool
    answered (``tests/fakes.py``) instead of starting it.
    """

    def get_tags(
        self,
        files: list[str],
        tags: list[str] | None,
        params: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Read *tags* of *files*, one block of tag values per file."""
        ...

    def get_metadata(self, files: list[str], params: list[str] | None = None) -> list[Any]:
        """Read every tag of *files*."""
        ...

    def set_tags(
        self,
        files: list[str],
        tags: dict[str, Any],
        params: list[str] | None = None,
    ) -> Any:  # noqa: ANN401 - pyexiftool returns the tool's raw output.
        """Write *tags* to *files*."""
        ...

    def execute(self, *params: str | bytes, raw_bytes: bool = False) -> Any:  # noqa: ANN401
        """Run ExifTool with *params*, and return what it printed."""
        ...


# Exception types that pyexiftool raises on bad inputs or subprocess failures.
# Centralized here to avoid a copy at every call site. ExifToolException covers every pyexiftool
# subclass, and OSError covers missing binaries, permission errors, and broken pipes.
EXIFTOOL_ERRORS = (OSError, ValueError, TypeError, ExifToolException)


def exiftool_reason(exc: Exception) -> str:
    """
    Return what ExifTool said about a command it failed, or the text of any other error.

    pyexiftool's own text names only the exit status, which tells nobody why a photo was refused.
    """
    if isinstance(exc, ExifToolExecuteError):
        for stream in (exc.stderr, exc.stdout):
            # A command that answers in bytes (the copy of a RAW's XMP) has bytes on both.
            text = stream.decode(errors="replace") if isinstance(stream, bytes) else stream
            if said := " ".join((text or "").split()):
                return said
    return str(exc)


# The oldest ExifTool photo-tagger runs with. 12.88 made the JSONQ setting quote every value, and
# 13.00 fixed it inside structures. Without it, JSON turns the keyword "2024.10" into a number.
MINIMUM_EXIFTOOL_VERSION = "13.00"
# Arguments every ExifTool call gets. -G -n are pyexiftool's own defaults (family-0 group names,
# raw values). filename=utf8 makes the Windows build read the file names pyexiftool sends as UTF-8.
EXIFTOOL_COMMON_ARGS = ("-G", "-n", "-charset", "filename=utf8")
# Arguments every read gets. JSONQ returns each value as a JSON string, so text that looks like a
# number ("2024.10", "1e3", a title "3.10") comes back exactly as written instead of as a float.
# Reads only: the same option makes a write parse structure values ({Action=saved}) as JSON.
READ_PARAMS = ("-api", "StructFormat=JSONQ")

# Bulk reads are chunked to bound the size of one answer, and what a chunk can still print on stderr
# (a line per file that was deleted since it was listed; see batched_get_tags for the rest).
_BULK_READ_BATCH_SIZE = 200

# Per-target write locks serialize concurrent writes to the same file (for example, a RAW+JPEG pair
# sharing one .xmp sidecar under workers > 1). Weak values let unused locks evaporate automatically.
_TARGET_LOCKS_GUARD = threading.Lock()
_TARGET_LOCKS: weakref.WeakValueDictionary[str, _thread.RLock] = weakref.WeakValueDictionary()


def target_lock(path: Path) -> _thread.RLock:
    """
    Return the per-path lock serializing writes to *path* across worker threads.

    Re-entrant: a save holds it across the plan, the write, and the undo record of one file, and
    the write takes it again inside. Keyed by the real path in one case: macOS and Windows volumes
    ignore case, so IMG.xmp and img.XMP are one file there (``os.path.normcase`` folds nothing on
    macOS). On a volume that keeps case, two such names only share a lock, which costs a wait.
    """
    key = os.path.realpath(path).casefold()
    with _TARGET_LOCKS_GUARD:
        lock = _TARGET_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _TARGET_LOCKS[key] = lock
        return lock


def safe_exiftool_path(path: str | Path) -> str:
    """
    Validate and normalize a file path before handing it to pyexiftool's ``-stay_open`` stdin pipe.

    pyexiftool sends one argument per line, so an embedded newline or carriage return splits the
    path into extra ExifTool options (including ``-if`` Perl evaluation). Relative paths starting
    with ``-``, Unicode minus, ``#``, or whitespace are also misread as options or comments unless
    prefixed with ``./``. The pipe takes UTF-8 only, so one old Latin-1 name on Linux would fail the
    whole command, for every file in it.
    """
    text = str(path)
    if "\n" in text or "\r" in text or "\x00" in text:
        msg = f"Unsafe path for ExifTool (contains newline or NUL): {text!r}"
        raise ValueError(msg)
    if not text:
        msg = "Empty path for ExifTool"
        raise ValueError(msg)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = f"Unsafe path for ExifTool (not UTF-8): {text!r}"
        raise ValueError(msg) from exc
    if not Path(text).is_absolute() and (text[0] in ("-", "\u2212", "#") or text[0].isspace()):
        return f".{os.sep}{text}"
    return text


def safe_exiftool_paths(paths: Sequence[str | Path]) -> list[str]:
    """Validate every path in *paths* for safe ExifTool ``-stay_open`` transport."""
    return [safe_exiftool_path(path) for path in paths]


def find_exiftool() -> str:
    """
    Return the absolute path of the ExifTool to run, or raise :class:`ExifToolMissingError`.

    Honors an explicit binary (``PHOTO_TAGGER_EXIFTOOL`` / config ``exiftool_path``); with none
    configured, ``exiftool`` is looked up on PATH. A bare name is never handed on: Windows would
    look for it in the current directory first (see :mod:`photo_tagger.programs`).
    """
    configured = exiftool_executable()
    executable = find_program(configured or "exiftool")
    if executable is not None:
        return executable
    if configured is not None:
        msg = f"exiftool_path {configured!r} is not a program that can run"
    else:
        msg = "exiftool is not on PATH: install it, or set exiftool_path in the config file"
    raise ExifToolMissingError(msg)


@contextlib.contextmanager
def managed_helper(et: ExifToolLike | None) -> Generator[ExifToolLike]:
    """
    Yield *et* if supplied, otherwise spin up and tear down a one-shot helper.

    Raises what :func:`find_exiftool` raises when there is no ExifTool to start.
    """
    if et is not None:
        yield et
        return
    # UTF-8 both ways, whatever the locale: a non-ASCII filename or keyword must not be mangled.
    with ExifToolHelper(
        executable=find_exiftool(),
        encoding="utf-8",
        common_args=list(EXIFTOOL_COMMON_ARGS),
    ) as own:
        check_exiftool_version(own.version)
        yield own


def parse_exiftool_version(text: str) -> tuple[int, int]:
    """Read ``major.minor`` from ExifTool's version string; ``(0, 0)`` if it cannot be read."""
    major, _, minor = text.strip().partition(".")
    try:
        return int(major), int(minor[:2] or 0)
    except ValueError:
        return (0, 0)


class ExifToolTooOldError(PhotoTaggerError, ExifToolVersionError):
    """
    The ExifTool found is older than :data:`MINIMUM_EXIFTOOL_VERSION`.

    A domain error, so each command ends with exit 1 and this message: as pyexiftool's own error, it
    ended them with a traceback and a crash report. Ubuntu 24.04 ships such an ExifTool (12.76).
    """


def check_exiftool_version(text: str) -> None:
    """
    Refuse an ExifTool older than :data:`MINIMUM_EXIFTOOL_VERSION`.

    An older one returns number-like text as JSON numbers, and a write would store the damaged
    value back: ``2024.10`` would become ``2024.1``.
    """
    if parse_exiftool_version(text) < parse_exiftool_version(MINIMUM_EXIFTOOL_VERSION):
        msg = (
            f"ExifTool {text.strip()} is too old: photo-tagger needs {MINIMUM_EXIFTOOL_VERSION} "
            "or later (https://exiftool.org)"
        )
        raise ExifToolTooOldError(msg)


def metadata_targets(image_path: Path) -> list[str]:
    """
    Return the file paths that may contain metadata for an image.

    Examples:
        >>> metadata_targets(Path("/photos/image.cr3"))  # doctest: +SKIP
        ['/photos/image.cr3', '/photos/image.xmp']
    """
    targets: list[str] = []
    if image_path.exists():
        targets.append(str(image_path))
    if (xmp_path := existing_sidecar(image_path)) is not None:
        targets.append(str(xmp_path))
    return targets


def build_target_index(paths: list[Path]) -> tuple[list[str], dict[Path, list[Path]]]:
    """
    Flatten every image's metadata targets and map each target back to its image(s).

    The map is keyed by ``Path``, not the string sent to exiftool: exiftool echoes ``SourceFile``
    with forward slashes, so string keys would miss every entry on Windows, where ``str(Path)`` uses
    backslashes. Path equality normalizes the separator.

    A target maps to a *list* because RAW+JPEG pairs sharing a stem (``IMG_0001.CR3`` and
    ``IMG_0001.JPG``) both resolve to the same ``IMG_0001.xmp`` sidecar; a single ``Path`` value
    here would silently drop all but the last image sharing that sidecar.

    Unsafe paths (a filename with a newline or a NUL, or one that is not UTF-8) are skipped
    individually and logged, so one bad filename in a folder never blinds the bulk scan for the
    remaining photos.
    """
    all_targets: list[str] = []
    seen_targets: set[str] = set()
    target_to_images: dict[Path, list[Path]] = {}
    for image_path in paths:
        for target in metadata_targets(image_path):
            try:
                safe = safe_exiftool_path(target)
            except ValueError as exc:
                logger.warning("unsafe_exiftool_path_skipped", path=target, error=str(exc))
                continue
            if safe not in seen_targets:
                seen_targets.add(safe)
                all_targets.append(safe)
            target_to_images.setdefault(Path(target), []).append(image_path)
            # "./-photo.jpg" and "-photo.jpg" differ as text but are one Path: map it once.
            if Path(safe) != Path(target):
                target_to_images.setdefault(Path(safe), []).append(image_path)
    return all_targets, target_to_images


def images_for_block(
    block: dict[str, Any],
    target_to_images: dict[Path, list[Path]],
) -> list[Path]:
    """Map one exiftool result block back to its source image(s) via the target index."""
    source_file = block.get("SourceFile")
    if not source_file:
        return []
    return target_to_images.get(Path(str(source_file)), [])


def unread_images(
    blocks: list[dict[str, Any]],
    target_to_images: dict[Path, list[Path]],
) -> dict[Path, str]:
    """
    Return each image whose files did not all answer cleanly, with the reason.

    One missing or damaged block, of the photo or its sidecar, makes what the image holds unknown.
    ExifTool can leave a file out of its answer (gone in the middle of the read), and a damaged
    sidecar reads as a block with no tags. Taken for "nothing there", both would let a write replace
    what the file holds.
    """
    problems = {Path(str(block.get("SourceFile", ""))): block_damage(block) for block in blocks}
    unread: dict[Path, str] = {}
    for target, images in target_to_images.items():
        problem = problems.get(target, "ExifTool returned nothing for it")
        if problem is not None:
            for image in images:
                unread.setdefault(image, f"{target.name}: {problem}")
    return unread


def salvage_partial_json(
    exc: ExifToolExecuteError,
    *,
    file_count: int,
) -> list[dict[str, Any]]:
    """Parse stdout JSON out of a partial ExifTool failure, or re-raise *exc*."""
    try:
        blocks = json.loads(exc.stdout or "")
    except ValueError:
        raise exc from None
    if not isinstance(blocks, list):
        raise exc
    # A read that asks for the errors as tags has them in the blocks, and nothing on stderr.
    errors = [
        f"{block[TAG_EXIFTOOL_ERROR]} - {block.get('SourceFile')}"
        for block in blocks
        if TAG_EXIFTOOL_ERROR in block
    ]
    logger.warning(
        "exiftool_batch_partial_failure",
        files=file_count,
        error="\n".join([*errors, str(exc.stderr).strip()]).strip(),
    )
    return blocks


def batched_get_tags(
    et: ExifToolLike | None,
    *,
    files: list[str],
    tags: list[str],
    params: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run ``get_tags`` over *files* in bounded chunks, salvaging healthy files on partial failures.

    exiftool exits non-zero when any file in the batch has a format error, and pyexiftool then
    raises even though the JSON for every file (including the healthy ones) is already on stdout.
    Without the salvage, one corrupt or zero-byte photo would wipe out the whole folder's read, and
    a broken sidecar would hide what the photo itself carries.

    Every read also asks for ExifTool's complaints as tags (see
    :func:`~photo_tagger.metadata.tags.block_damage`), which keeps them off stderr. pyexiftool reads
    stderr only after the whole answer, so the warnings of one chunk could fill the pipe, and
    ExifTool and this process then waited for each other for ever. Every read asks for the character
    set of IPTC too, which :func:`~photo_tagger.metadata.codec.with_utf8_iptc` needs: a tag can come
    from the IPTC block without the group in its name (``Author:By-line``).
    """
    safe_files = safe_exiftool_paths(files)
    read_tags = [*tags, IPTC_CHARSET_TAG, TAG_EXIFTOOL_WARNING, TAG_EXIFTOOL_ERROR]
    all_blocks: list[dict[str, Any]] = []
    with managed_helper(et) as helper:
        for chunk in batched(safe_files, _BULK_READ_BATCH_SIZE, strict=False):
            chunk_files = list(chunk)
            try:
                blocks: list[dict[str, Any]] = helper.get_tags(
                    files=chunk_files,
                    tags=read_tags,
                    params=[*READ_PARAMS, *(params or [])],
                )
            except ExifToolExecuteError as exc:
                blocks = salvage_partial_json(exc, file_count=len(chunk_files))
            all_blocks.extend(map(with_utf8_iptc, blocks))
    return all_blocks


def _is_minor_error(exc: ExifToolExecuteError) -> bool:
    """Report whether exiftool refused the write over something ``-m`` would let through."""
    streams = f"{exc.stderr or ''}\n{exc.stdout or ''}"
    return MINOR_ERROR_MARKER in streams.casefold()


def apply_tags(helper: ExifToolLike, set_kwargs: dict[str, Any], target: Path) -> list[str]:
    """
    Apply the payload, retrying once with ``-m`` when exiftool refuses over a minor error.

    Some cameras write maker notes exiftool cannot parse, and it refuses the whole write rather than
    move a block whose offsets it cannot fix. The retry is the only way to embed metadata in those
    files. Not passed up front: the check is worth having for every other photo, and each waiver is
    logged.
    """
    set_kwargs = escaped_for_arguments(set_kwargs)
    try:
        helper.set_tags(**set_kwargs)
    except ExifToolExecuteError as exc:
        if not _is_minor_error(exc):
            raise
        logger.warning(
            "retrying_write_ignoring_minor_errors",
            target=str(target),
            reason=exiftool_reason(exc),
        )
        retry_kwargs: dict[str, Any] = dict(set_kwargs)
        retry_kwargs["params"] = [*set_kwargs.get("params", []), IGNORE_MINOR_ERRORS]
        helper.set_tags(**retry_kwargs)
    return _report_refused_values(helper, target)


# How ExifTool words a value or a tag it will not set (its SetNewValue warnings): a bad value
# ("Not a floating point number for XMP-xmp:Rating"), a tag it does not know, one it cannot write.
_REFUSALS = (
    " for ",
    " is not defined",
    " not writable",
    " isn't writable",
    "can't convert ",
    "invalid tag name",
)


def _is_refusal(line: str) -> bool:
    """
    Say whether one stderr line is ExifTool refusing a value or a tag it was asked to set.

    A warning about the file itself is not one: ExifTool ends those with " - " and the file's path
    (a path such as "Photos for Mom" would otherwise match " for "), and marks some "[minor]".
    """
    text = line.casefold()
    # Casefolded first: ExifTool writes "[Minor]" in some warnings.
    if not line.startswith("Warning:") or " - " in line or MINOR_ERROR_MARKER in text:
        return False
    return any(marker in text for marker in _REFUSALS)


def _report_refused_values(helper: ExifToolLike, target: Path) -> list[str]:
    """
    Log, and return, each value ExifTool refused while it wrote the rest.

    A value it cannot store (``--set XMP-xmp:Rating=five``: "Not a floating point number") costs a
    warning on stderr and nothing else: the exit status says success, so the run reported the
    value written, and every later run tried again.
    """
    stderr = getattr(helper, "last_stderr", "")
    if not isinstance(stderr, str):
        return []
    refused: list[str] = []
    for line in stderr.splitlines():
        if _is_refusal(line):
            reason = line.removeprefix("Warning:").strip()
            refused.append(reason)
            logger.warning("metadata_value_refused", target=str(target), reason=reason)
    return refused
