"""ExifTool subprocess lifecycle, path safety, target indexing, and batched IPC."""

import contextlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from exiftool import ExifToolHelper  # type: ignore[attr-defined]
from exiftool.exceptions import ExifToolExecuteError
from loguru import logger

from photo_tagger.config import exiftool_executable
from photo_tagger.metadata.codec import _escaped_line_breaks
from photo_tagger.metadata.tags import _IGNORE_MINOR_ERRORS, _MINOR_ERROR_MARKER
from photo_tagger.programs import find_program


if TYPE_CHECKING:
    from collections.abc import Generator


# Exception types that pyexiftool raises on bad inputs or subprocess failures.
# Centralized here to avoid a copy at every call site. FileNotFoundError belongs with them:
# it is what pyexiftool raises when the binary itself is missing, which is the most basic way for
# an exiftool call to fail. Without it every read here raised a bare traceback instead of logging
# and degrading, and every write raised instead of reporting the photo as failed.
_EXIFTOOL_ERRORS = (FileNotFoundError, ValueError, TypeError, ExifToolExecuteError)


@contextlib.contextmanager
def managed_helper(et: ExifToolHelper | None) -> Generator[ExifToolHelper]:
    """
    Yield *et* if supplied, otherwise spin up and tear down a one-shot helper.

    Honors an explicit ExifTool binary (``PHOTO_TAGGER_EXIFTOOL`` / config ``exiftool_path``); with
    none configured, ``exiftool`` is looked up on PATH and run by its absolute path. A bare name
    would be looked up in the current directory first on Windows (see :mod:`photo_tagger.programs`),
    so an ExifTool found nowhere else raises FileNotFoundError instead.
    """
    if et is not None:
        yield et
        return
    # A configured path with a folder is used as given. A bare name, configured or not, goes through
    # the search: pyexiftool would look in the current directory for it first.
    configured = exiftool_executable()
    has_folder = configured is not None and Path(configured).name != configured
    executable = configured if has_folder else find_program(configured or "exiftool")
    if executable is None:
        msg = "exiftool is not on PATH: install it, or set exiftool_path in the config file"
        raise FileNotFoundError(msg)
    with ExifToolHelper(executable=executable) as own:  # type: ignore[no-untyped-call]
        yield own


def metadata_targets(image_path: Path) -> list[str]:
    """
    Return the file paths that may contain metadata for an image.

    Examples:
        >>> metadata_targets(Path("/photos/image.cr3"))  # doctest: +SKIP
        ['/photos/image.cr3', '/photos/image.xmp']
    """
    targets: list[str] = []
    xmp_path = image_path.with_suffix(".xmp")
    if image_path.exists():
        targets.append(str(image_path))
    if xmp_path.exists():
        targets.append(str(xmp_path))
    return targets


def _build_target_index(paths: list[Path]) -> tuple[list[str], dict[Path, list[Path]]]:
    """
    Flatten every image's metadata targets and map each target back to its image(s).

    The map is keyed by ``Path``, not the string sent to exiftool: exiftool echoes ``SourceFile``
    with forward slashes, so string keys would miss every entry on Windows, where ``str(Path)`` uses
    backslashes. Path equality normalizes the separator.

    A target maps to a *list* because RAW+JPEG pairs sharing a stem (``IMG_0001.CR3`` and
    ``IMG_0001.JPG``) both resolve to the same ``IMG_0001.xmp`` sidecar; a single ``Path`` value
    here would silently drop all but the last image sharing that sidecar.
    """
    all_targets: list[str] = []
    target_to_images: dict[Path, list[Path]] = {}
    for image_path in paths:
        for target in metadata_targets(image_path):
            all_targets.append(target)
            target_to_images.setdefault(Path(target), []).append(image_path)
    return all_targets, target_to_images


def _images_for_block(
    block: dict[str, Any],
    target_to_images: dict[Path, list[Path]],
) -> list[Path]:
    """Map one exiftool result block back to its source image(s) via the target index."""
    source_file = block.get("SourceFile")
    if not source_file:
        return []
    return target_to_images.get(Path(str(source_file)), [])


def _batched_get_tags(
    et: ExifToolHelper | None,
    *,
    files: list[str],
    tags: list[str],
    params: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run one ``get_tags`` over *files*, salvaging the payload when a single file is unreadable.

    exiftool exits non-zero when any file in the batch has a format error, and pyexiftool then
    raises even though the JSON for every file (including the healthy ones) is already on stdout.
    Without the salvage, one corrupt or zero-byte photo would wipe out the whole folder's read and
    every image would report "no metadata". The same holds for one photo and its sidecar: a broken
    sidecar must not hide what the photo itself carries. Re-raises when there is nothing to salvage.
    """
    with managed_helper(et) as helper:
        try:
            blocks: list[dict[str, Any]] = helper.get_tags(files=files, tags=tags, params=params)
        except ExifToolExecuteError as exc:
            try:
                blocks = json.loads(exc.stdout or "")
            except ValueError:
                raise exc from None
            if not isinstance(blocks, list):
                raise
            logger.warning(
                "exiftool_batch_partial_failure",
                files=len(files),
                error=str(exc.stderr).strip(),
            )
        return blocks


def _is_minor_error(exc: ExifToolExecuteError) -> bool:
    """Report whether exiftool refused the write over something ``-m`` would let through."""
    streams = f"{exc.stderr or ''}\n{exc.stdout or ''}"
    return _MINOR_ERROR_MARKER in streams.casefold()


def _set_tags(helper: ExifToolHelper, set_kwargs: dict[str, Any], target: Path) -> None:
    """
    Apply the payload, retrying once with ``-m`` when exiftool refuses over a minor error.

    Some cameras write maker notes exiftool cannot parse, and it refuses the whole write rather than
    move a block whose offsets it cannot fix. The retry is the only way to embed metadata in those
    files. Not passed up front: the check is worth having for every other photo, and each waiver is
    logged.
    """
    set_kwargs = _escaped_line_breaks(set_kwargs)
    try:
        helper.set_tags(**set_kwargs)
    except ExifToolExecuteError as exc:
        if not _is_minor_error(exc):
            raise
        logger.warning(
            "retrying_write_ignoring_minor_errors",
            target=str(target),
            # The parens bind .strip() to the whole or-chain, not to the "" literal.
            reason=(exc.stderr or exc.stdout or "").strip(),  # NOSONAR S1110
        )
        retry_kwargs: dict[str, Any] = dict(set_kwargs)
        retry_kwargs["params"] = [*set_kwargs.get("params", []), _IGNORE_MINOR_ERRORS]
        helper.set_tags(**retry_kwargs)
