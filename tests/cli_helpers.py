"""Helpers the CLI test files share: running the app, and stand-ins for what a run calls."""

import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
)
from photo_tagger.metadata import FieldSources
from photo_tagger.metadata.exiftool_io import ExifToolMissingError
from photo_tagger.pipeline import ImageOutcome


def _make_jpeg(path: Path) -> Path:
    """Write a small placeholder file so cyclopts' --input validator accepts the path."""
    path.write_bytes(b"\xff\xd8stub")
    return path


def _run_app(args: list[str]) -> object:
    """
    Invoke the cyclopts app, and return the exit code of the SystemExit it always raises.

    A test that only checks what did not happen must check the code too: a refused command line
    also starts nothing.
    """
    with pytest.raises(SystemExit) as stopped:
        main_module.app(args)
    return stopped.value.code


def _patches(captured: dict[str, Any]) -> Any:  # noqa: ANN401 - context manager juggling.
    """Patch every IO collaborator main.tag invokes; capture the values for assertions."""

    def fake_run_batch(
        image_files: list[Path],
        agent: object,
        options: object,
        **kwargs: object,
    ) -> object:
        captured["image_files"] = list(image_files)
        captured["options"] = options
        captured["on_success"] = kwargs.get("on_success")
        captured["on_complete"] = kwargs.get("on_complete")
        captured["user_prompt"] = kwargs.get("user_prompt")
        captured["workers"] = kwargs.get("workers")
        captured["on_image_result"] = kwargs.get("on_image_result")
        captured["cache"] = kwargs.get("cache")
        captured["progress"] = kwargs.get("progress")
        captured["session_plan"] = kwargs.get("session_plan")
        captured["journal"] = kwargs.get("journal")
        captured["pacer"] = kwargs.get("pacer")
        return None

    return (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
    )


def _rich_outcome(file: Path) -> ImageOutcome:
    """Build an ImageOutcome with the EXIF/merged-keyword fields the CSV report reads."""
    return ImageOutcome(
        file=file,
        success=True,
        from_cache=False,
        retry=False,
        title="A Title",
        description="A description.",
        keywords=["Beach", "Sunset"],
        input_tokens=42,
        output_tokens=7,
        total_tokens=49,
        seconds=1.5,
        written_keywords=["Beach", "Sunset"],
        hierarchical_keywords=["Nature|Beach"],
        existing_keywords=["Old"],
        existing_title="Old Title",
        existing_description="Old description.",
        camera_info={"EXIF:Model": "Canon EOS R5", "EXIF:LensModel": "RF 100mm"},
        location_tags={"XMP:City": "Hamburg", "XMP:Country": "Germany"},
        gps_position="53 N, 9 E",
    )


def _point_config_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Write *text* to a TOML file and point PHOTO_TAGGER_CONFIG at it for this test."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(cfg))


def _settled_photo(path: Path) -> Path:
    """Create a photo old enough for the watcher to consider it finished."""
    _make_jpeg(path)
    stamp = time.time() - 60
    os.utime(path, (stamp, stamp))
    return path


def _bounded_watch(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough shim
    """
    Run the real watcher, bounded so the test terminates.

    Four polls: every file needs two (one to record it, one to confirm it has not changed), and a
    photo that lands while the first batch is being tagged only starts that clock on poll three.
    """
    from photo_tagger.watch import watch_batches as real_watch  # noqa: PLC0415

    kwargs["interval_seconds"] = 0
    # A photo that lands during the watch must hold still for settle_seconds of real time.
    kwargs["settle_seconds"] = 0
    return real_watch(*args, max_polls=4, **kwargs)


def _taken(year: int, **more: str) -> FieldSources:
    """
    Return what a photo taken in *year* carries in its sidecar, plus *more* tags there.

    The sidecar, because `set` writes a RAW's sidecar by default, and preserve reads that file.
    """
    extra = {tag.replace("_", ":", 1): value for tag, value in more.items()}
    return FieldSources(sidecar={"EXIF:DateTimeOriginal": f"{year}:05:04 10:00:00", **extra})


def _missing_exiftool(_et: object) -> Any:  # noqa: ANN401 - stands in for managed_helper.
    """Fail the way managed_helper does when ExifTool is on no PATH."""
    msg = "exiftool is not on PATH: install it, or set exiftool_path in the config file"
    raise ExifToolMissingError(msg)
