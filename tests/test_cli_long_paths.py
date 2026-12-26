"""A path longer than the terminal is wide stays on one line, so a script can read and reuse it."""

import contextlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from photo_tagger import diagnostics
from photo_tagger.cli import (
    app as main_module,
    fields as cli_fields,
)
from photo_tagger.config import state_dir
from photo_tagger.metadata import FieldSources, PhotoChanges, PhotoWrite
from photo_tagger.metadata.undo import UndoJournal, list_journals
from photo_tagger.metadata.write_plan import WriteTarget


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a folder whose path is wider than the terminal, yet short enough for Windows."""
    monkeypatch.setenv("COLUMNS", "80")
    folder = tmp_path / ("shoot-" + "x" * 80)
    folder.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(folder))
    return folder


def _lines(capsys: pytest.CaptureFixture[str], *args: str) -> list[str]:
    """Run the CLI with *args*, and return the lines it printed."""
    with contextlib.suppress(SystemExit):
        main_module.main(list(args))
    captured = capsys.readouterr()
    return [*captured.out.splitlines(), *captured.err.splitlines()]


def _holds(lines: list[str], path: Path) -> bool:
    return any(str(path) in line for line in lines)


def _journal(folder: Path) -> tuple[Path, Path]:
    """Record one created sidecar, and return its journal and the sidecar."""
    sidecar = folder / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    stat = sidecar.stat()
    journal = state_dir() / "runs" / "20260501090000-1.jsonl"
    journal.parent.mkdir(parents=True)
    record = {
        "image": str(folder / "a.cr3"),
        "target": str(sidecar),
        "created": True,
        "backup": None,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }
    journal.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return journal, sidecar


def test_undo_keeps_the_paths_whole(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The journal of `undo --list` is what `undo --run` takes."""
    journal, sidecar = _journal(folder)

    assert _holds(_lines(capsys, "undo", "--list"), journal)
    assert _holds(_lines(capsys, "undo", "--dry-run"), sidecar)

    journal.write_text("", encoding="utf-8")
    assert _holds(_lines(capsys, "undo", "--run", str(journal)), journal)


@pytest.mark.parametrize("flags", [[], ["--all"]])
def test_show_keeps_the_heading_whole(
    folder: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    """`show | grep` finds the photo by its path."""
    photo = folder / "a.jpg"
    photo.touch()
    with (
        patch.object(cli_fields, "managed_helper"),
        patch.object(cli_fields, "read_fields", return_value=([], None)),
        patch.object(cli_fields, "read_all_tags", return_value=({str(photo): {"A": "b"}}, None)),
    ):
        assert _holds(_lines(capsys, "show", "-i", str(photo), *flags), photo)


def test_set_keeps_the_paths_whole(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The journal it names is what `undo --run` takes; a preview and an error name the photo."""
    photo = (folder / "a.jpg").resolve()
    photo.touch()
    command = ["set", "-i", str(photo), "--artist", "Ada"]

    def write(
        image: Path,
        *_args: object,
        journal: UndoJournal,
        **_run: object,
    ) -> PhotoWrite:
        # What a real write leaves in the journal, without ExifTool.
        targets = [WriteTarget(path=image, use_sidecar=False, existed=True)]
        journal.record_writes(image, targets, backup=False)
        return PhotoWrite(saved=True, written=targets, landed=PhotoChanges())

    with (
        patch.object(cli_fields, "managed_helper"),
        patch.object(cli_fields, "read_field_sources", return_value={photo: FieldSources()}),
        patch.object(cli_fields, "write_photo", side_effect=write),
    ):
        assert _holds(_lines(capsys, *command, "--dry-run"), photo)
        lines = _lines(capsys, *command)

    [journal] = list_journals()
    assert f"Undo journal: {journal}" in lines

    empty = folder / "empty"
    empty.mkdir()
    lines = _lines(capsys, "set", "-i", str(empty), "--artist", "Ada")
    assert f"No image files found in {empty}" in lines


def test_doctor_keeps_the_paths_whole(
    folder: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configuration file, and the paths it holds."""
    config = folder / "config.toml"
    config.write_text('[artifacts]\ncache_file = "cache.sqlite"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    checks = [diagnostics.check_config()]
    monkeypatch.setattr(diagnostics, "run_checks", lambda *_args, **_kwargs: checks)

    lines = _lines(capsys, "doctor")

    assert _holds(lines, config)
    assert _holds(lines, folder / "cache.sqlite")


def test_vocabulary_keeps_the_paths_whole(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command it suggests can be copied, and an error names the file."""
    export = folder / "keywords.txt"
    export.write_text("Animal\n\tBird\n", encoding="utf-8")
    output = folder / "vocabulary.txt"
    command = ["vocabulary", "--from-export", str(export), "--output"]

    lines = _lines(capsys, *command, str(output))

    assert f"  photo-tagger -i PHOTOS --vocabulary {output} --vocabulary-strict" in lines
    # The operating system's error quotes the name, which doubles each backslash on Windows.
    quoted = repr(str(export))[1:-1]
    assert any(quoted in line for line in _lines(capsys, *command, str(export / "v.txt")))


def test_a_usage_error_keeps_the_path_whole(
    folder: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The box around it broke the path in two, also in a log file or a pipe."""
    monkeypatch.delenv("FORCE_COLOR", raising=False)  # Rich takes it for a terminal
    missing = folder / "missing.jpg"

    assert _holds(_lines(capsys, "-i", str(missing)), missing)
    assert _holds(_lines(capsys, "show", "-i", str(missing)), missing)


def test_a_usage_error_has_its_box_in_a_terminal(
    folder: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a pipe or a file gets the bare message, and one before it does not cut the box."""
    command = ["-i", str(folder / "missing.jpg")]
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    _lines(capsys, *command)
    monkeypatch.setenv("FORCE_COLOR", "1")

    lines = _lines(capsys, *command)

    assert any("Error" in line for line in lines)
    assert any("missing.jpg" in line for line in lines)
