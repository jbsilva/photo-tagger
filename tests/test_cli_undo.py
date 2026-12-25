"""Tests for the undo command, and for the journal a run leaves for it."""

import contextlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from cli_helpers import _make_jpeg, _patches, _run_app

from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
)
from photo_tagger.metadata.undo import UndoError, runs_dir


def _journal_with(tmp_path: Path, target: Path, *, created: bool) -> Path:
    """Write a one-entry journal describing *target* as it currently is on disk."""
    stat = target.stat()
    journal = tmp_path / "runs" / "20260501090000-1.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(
        json.dumps(
            {
                "image": str(target.with_suffix(".cr3")),
                "target": str(target),
                "created": created,
                "backup": None,
                "size": stat.st_size,
                "mtime": stat.st_mtime,
            },
        )
        + "\n",
        encoding="utf-8",
    )
    return journal


def test_undo_exits_when_there_is_nothing_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine that never tagged anything gets a message and exit 1, not a traceback."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo"])
    assert exit_info.value.code == 1


def test_undo_puts_back_the_last_run(tmp_path: Path) -> None:
    """A created sidecar is deleted, and the journal is retired so the next undo steps back."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal)])

    assert not sidecar.exists()
    assert not journal.exists()
    assert journal.with_name(journal.name + ".undone").exists()


def test_undo_dry_run_leaves_the_files_alone(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run reports the same plan without carrying it out, and keeps the journal."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal), "--dry-run"])

    assert sidecar.exists()
    assert journal.exists()
    assert "would be put back" in capsys.readouterr().out


def test_undo_exits_1_when_an_entry_is_left_alone(tmp_path: Path) -> None:
    """A file changed since the run blocks a clean exit, so scripts notice."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)
    sidecar.write_text("edited since the run", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo", "--run", str(journal)])

    assert exit_info.value.code == 1
    assert sidecar.exists()
    assert journal.exists()


@pytest.fixture
def two_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Record two runs, and delete by hand the sidecar that the newer one wrote."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = runs_dir()
    folder.mkdir(parents=True)
    journals = []
    for name, day in (("old", "01"), ("new", "02")):
        sidecar = tmp_path / f"{name}.xmp"
        sidecar.write_text("generated", encoding="utf-8")
        journal = _journal_with(tmp_path, sidecar, created=True)
        journals.append(journal.rename(folder / f"202605{day}090000-1.jsonl"))
    (tmp_path / "new.xmp").unlink()
    return journals[0], journals[1]


def _undo_output(capsys: pytest.CaptureFixture[str], *flags: str) -> str:
    """Run an undo that leaves something alone, and return what it printed."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo", *flags])
    assert exit_info.value.code == 1
    return capsys.readouterr().out


def test_undo_that_puts_nothing_back_names_the_run_before_it(
    two_runs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A sidecar deleted by hand kept its run the newest one, so a plain undo never got past it."""
    older, newer = two_runs

    assert f"undo --run {older}" in _undo_output(capsys).replace("'", "").replace('"', "")
    assert newer.exists()
    # Copied after a preview, the command must still be one.
    assert "--dry-run" in _undo_output(capsys, "--dry-run")

    # The same run named by a relative path.
    monkeypatch.chdir(newer.parent)
    assert older.name in _undo_output(capsys, "--run", newer.name)

    # The oldest run has none before it.
    (tmp_path / "old.xmp").unlink()
    assert "--run" not in _undo_output(capsys, "--run", str(older))


@pytest.mark.parametrize("content", [b"", b"{cut sho", b"\xff\xfe"])
def test_undo_names_the_run_before_a_damaged_journal(
    two_runs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    content: bytes,
) -> None:
    """A journal with nothing to read stays the newest one, and must not end the way back."""
    older, newer = two_runs
    newer.write_bytes(content)

    assert older.name in _undo_output(capsys)


def test_undo_that_puts_a_part_back_does_not_point_to_an_older_run(
    two_runs: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The rest of this run is what to look at next, not the run before it."""
    _, newer = two_runs
    written = tmp_path / "written.xmp"
    written.write_text("generated", encoding="utf-8")
    entry = _journal_with(tmp_path / "scratch", written, created=True).read_text(encoding="utf-8")
    newer.write_text(newer.read_text(encoding="utf-8") + entry, encoding="utf-8")

    assert "--run" not in _undo_output(capsys)
    assert not written.exists()


def test_undo_force_finishes_a_run_that_a_first_undo_left_half_done(tmp_path: Path) -> None:
    """The entry put back the first time leaves the journal, so --force can retire the run."""
    kept, edited = tmp_path / "a.xmp", tmp_path / "b.xmp"
    kept.write_text("generated", encoding="utf-8")
    edited.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, kept, created=True)
    second = _journal_with(tmp_path / "other", edited, created=True)
    journal.write_text(
        journal.read_text(encoding="utf-8") + second.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    edited.write_text("edited since the run", encoding="utf-8")

    with pytest.raises(SystemExit):
        main_module.app(["undo", "--run", str(journal)])
    assert not kept.exists()
    assert journal.exists()

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal), "--force"])
    assert not edited.exists()
    assert not journal.exists()
    assert journal.with_name(journal.name + ".undone").exists()


def test_undo_stopped_halfway_keeps_only_what_is_left_in_the_journal(tmp_path: Path) -> None:
    """After Ctrl-C, the next undo finds only the file not yet put back, and finishes the run."""
    first, second = tmp_path / "a.xmp", tmp_path / "b.xmp"
    first.write_text("generated", encoding="utf-8")
    second.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, first, created=True)
    other = _journal_with(tmp_path / "other", second, created=True)
    journal.write_text(
        journal.read_text(encoding="utf-8") + other.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    real_unlink = Path.unlink
    calls: list[Path] = []

    def interrupted(self: Path, *, missing_ok: bool = False) -> None:
        calls.append(self)
        if len(calls) > 1:
            raise KeyboardInterrupt
        real_unlink(self, missing_ok=missing_ok)

    with (
        patch.object(Path, "unlink", interrupted),
        pytest.raises(SystemExit),  # Ctrl-C ends the CLI with exit 130
    ):
        main_module.app(["undo", "--run", str(journal)])

    assert not second.exists()  # newest first
    assert [json.loads(line)["target"] for line in journal.read_text().splitlines()] == [
        str(first),
    ]
    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal)])
    assert not first.exists()
    assert journal.with_name(journal.name + ".undone").exists()


def test_undo_list_reports_recorded_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list names each journal and how many files it covers."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path / "state" / "photo-tagger", sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--list"])

    out = capsys.readouterr().out
    assert journal.name in out
    assert "1 file(s)" in out


def test_undo_rejects_an_empty_journal(tmp_path: Path) -> None:
    """A journal with no entries is nothing to undo, and says so with exit 1."""
    journal = tmp_path / "empty.jsonl"
    journal.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo", "--run", str(journal)])

    assert exit_info.value.code == 1


def test_cli_opens_an_undo_journal_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal run records what it writes; --no-undo-log turns that off."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
    assert captured["journal"] is not None

    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--no-undo-log"])
    assert captured["journal"] is None


def test_cli_records_no_undo_journal_for_a_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dry run writes nothing, so there is nothing to put back."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--dry-run"])

    assert captured["journal"] is None


def test_undo_list_says_when_there_is_nothing_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list on a machine that never tagged anything exits 0 with a plain message."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--list"])
    assert "No recorded runs to undo." in capsys.readouterr().out


def test_undo_reports_an_unreadable_journal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A journal that cannot be read is a message and exit 1, not a traceback."""
    journal = tmp_path / "run.jsonl"
    journal.write_text("{}", encoding="utf-8")

    with (
        patch("photo_tagger.cli.undo.read_journal", side_effect=UndoError("boom")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["undo", "--run", str(journal)])

    assert exit_info.value.code == 1
    assert "boom" in capsys.readouterr().out


def test_cli_reports_the_journal_it_wrote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that recorded writes names its journal in the log, so undo is discoverable."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    image = _make_jpeg(tmp_path / "img.cr3")
    sidecar = tmp_path / "img.xmp"
    sidecar.write_text("written", encoding="utf-8")
    captured: dict[str, Any] = {}

    def recording_run_batch(*_args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        captured["journal"] = kwargs["journal"]
        kwargs["journal"].record(image, sidecar, created=True)

    setup, create_agent, _ = _patches(captured)
    with (
        setup,
        create_agent,
        patch.object(cli_run, "run_batch", side_effect=recording_run_batch),
    ):
        _run_app(["--input", str(image)])

    assert captured["journal"].entries == 1
    assert captured["journal"].path.exists()


def test_undo_dry_run_prints_would_undo_heading(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Undo --dry-run says 'Would undo run ...' rather than 'Undoing run ...'."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal), "--dry-run"])

    out = capsys.readouterr().out
    assert f"Would undo run {journal.name}" in out
    assert f"Undoing run {journal.name}" not in out
