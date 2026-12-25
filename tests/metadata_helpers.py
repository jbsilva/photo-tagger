"""Helpers the metadata test files share: a stand-in for ExifTool, and placeholder photos."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from exiftool.exceptions import ExifToolExecuteError

from photo_tagger.metadata.codec import _read_key


# Windows refuses a line break in a file name, so no such photo can exist there.
_POSIX_NAMES_ONLY = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows refuses a line break in a file name",
)


def _fake_helper(get_tags_result: object = None) -> MagicMock:
    """
    Build a MagicMock standing in for an open ExifToolHelper context manager.

    It holds what a read returns, and a write updates that, as a file would: the write reads its
    tags back to see that the file kept them.
    """
    helper = MagicMock()
    helper.__enter__.return_value = helper
    helper.__exit__.return_value = False
    blocks = [{}] if get_tags_result is None else get_tags_result
    helper.get_tags.return_value = blocks

    def _set_tags(*, tags: dict[str, object], **_kwargs: object) -> None:
        if isinstance(blocks, list) and blocks and isinstance(blocks[0], dict):
            for tag, value in tags.items():
                blocks[0][_read_key(tag) or tag] = value

    helper.set_tags.side_effect = _set_tags
    return helper


def _jpeg_file(path: Path) -> Path:
    """Create a placeholder photo; the fake helper never reads its bytes."""
    path.write_text("x")
    return path


def _raise_execute_error_with_payload(blocks: list[dict[str, object]]) -> ExifToolExecuteError:
    """Build the error pyexiftool raises when exiftool exits 1 but still produced JSON."""
    return ExifToolExecuteError(1, json.dumps(blocks), "Error: File format error - bad.jpg\n", [])
