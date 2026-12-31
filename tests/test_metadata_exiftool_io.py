"""Tests for how ExifTool is found, started, and read from, without a real binary."""

import pathlib
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from exiftool.exceptions import ExifToolVersionError
from metadata_helpers import _fake_helper

from photo_tagger.metadata import managed_helper
from photo_tagger.metadata.exiftool_io import (
    EXIFTOOL_COMMON_ARGS,
    ExifToolStoppedError,
    ExifToolTooOldError,
    check_exiftool_version,
    parse_exiftool_version,
)


def test_managed_helper_uses_configured_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    """With PHOTO_TAGGER_EXIFTOOL set, the helper is built with that explicit binary."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/opt/et/exiftool")
    monkeypatch.setattr("photo_tagger.programs.shutil.which", lambda name, **_kwargs: name)
    helper = _fake_helper()
    with (
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper) as ctor,
        managed_helper(None) as opened,
    ):
        assert opened is helper
    ctor.assert_called_once_with(
        executable=str(pathlib.Path("/opt/et/exiftool").absolute()),
        encoding="utf-8",
        common_args=list(EXIFTOOL_COMMON_ARGS),
    )


def test_managed_helper_runs_a_relative_exiftool_path_from_the_current_folder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """PHOTO_TAGGER_EXIFTOOL=tools/exiftool worked in 0.10.1, and is the user's own choice."""
    program = tmp_path / "tools" / "exiftool"
    program.parent.mkdir()
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "tools/exiftool")
    monkeypatch.setattr("photo_tagger.programs.shutil.which", lambda name, **_kwargs: name)
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.ExifToolHelper",
            return_value=_fake_helper(),
        ) as ctor,
        managed_helper(None),
    ):
        pass
    assert ctor.call_args.kwargs["executable"] == str(program)


def test_managed_helper_runs_exiftool_by_its_absolute_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    With no override, the helper gets ExifTool's absolute path from PATH, never the bare name.

    A bare name would be looked up in the current directory first on Windows.
    """
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    helper = _fake_helper()
    with (
        patch("photo_tagger.metadata.exiftool_io.find_program", return_value="/usr/bin/exiftool"),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper) as ctor,
        managed_helper(None),
    ):
        pass
    ctor.assert_called_once_with(
        executable="/usr/bin/exiftool",
        encoding="utf-8",
        common_args=list(EXIFTOOL_COMMON_ARGS),
    )


def test_managed_helper_refuses_an_exiftool_that_is_too_old(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The suite skips the check for its fakes, so nothing else says that a new helper runs it."""
    monkeypatch.setattr(
        "photo_tagger.metadata.exiftool_io.check_exiftool_version",
        check_exiftool_version,  # the real one: this module imported it before the suite's fixture
    )
    helper = _fake_helper()
    helper.version = "12.76"  # Ubuntu 24.04's, which reads the keyword 2024.10 as a number
    with (
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper),
        pytest.raises(ExifToolTooOldError, match=r"12\.76"),
        managed_helper(None),
    ):
        pass


def test_exiftool_starts_with_no_python_between_fork_and_exec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    On Linux pyexiftool passed a preexec_fn, and two threads starting ExifTool at once hung.

    The forked child ran Python before exec and blocked for good, and so did its parent.
    """
    import exiftool.constants  # noqa: PLC0415 - patched for this test only.
    from exiftool import ExifToolHelper  # type: ignore[attr-defined]  # noqa: PLC0415

    monkeypatch.setattr(exiftool.constants, "PLATFORM_LINUX", True)
    monkeypatch.setattr(exiftool.constants, "PLATFORM_WINDOWS", False)
    popen = MagicMock(side_effect=OSError("stop before a process starts"))
    monkeypatch.setattr(subprocess, "Popen", popen)

    helper = ExifToolHelper(executable=sys.executable)
    with pytest.raises(OSError, match="stop before"):
        helper.run()

    assert popen.call_args.kwargs.get("preexec_fn") is None


def test_managed_helper_refuses_an_exiftool_found_nowhere_on_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falling back to the bare name would let Windows run an exiftool.exe from the photo folder."""
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    with (
        patch("photo_tagger.metadata.exiftool_io.find_program", return_value=None),
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper") as ctor,
        pytest.raises(FileNotFoundError, match="exiftool is not on PATH"),
        managed_helper(None),
    ):
        pass
    ctor.assert_not_called()


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for ExifTool is a shell script")
def test_an_exiftool_that_stops_at_its_start_is_a_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken Perl install left every command waiting for ever for the version, with no word."""
    program = tmp_path / "exiftool"
    # It waits for the first command: when it ends before pyexiftool's first look at it, pyexiftool
    # leaves its pipes open, and Python warns about them (the test below takes care of that case).
    program.write_text("#!/bin/sh\nread -r _\necho 'no Image/ExifTool.pm' >&2\nexit 2\n")
    program.chmod(0o755)
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", str(program))
    errors: list[Exception] = []

    def start() -> None:
        try:
            with managed_helper(None):
                pass
        except ExifToolStoppedError as exc:
            errors.append(exc)

    # On a thread, so an endless wait fails this test and not the whole run.
    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    thread.join(timeout=20)

    assert not thread.is_alive()
    assert "does not run" in str(errors[0])
    assert f"{program} -ver" in str(errors[0])


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for ExifTool is a shell script")
@pytest.mark.parametrize("checks_passed", range(4))
def test_an_exiftool_that_stops_between_two_checks_of_its_start_is_the_same_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checks_passed: int,
) -> None:
    """Pyexiftool asks more than once if the process runs; a later "no" escaped as its own error."""
    program = tmp_path / "exiftool"
    program.write_text("#!/bin/sh\nexit 2\n")
    program.chmod(0o755)
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", str(program))
    started: list[subprocess.Popen[bytes]] = []

    class DiesAfterSomeChecks(subprocess.Popen[bytes]):
        """A process that has ended, and is seen to have ended after *checks_passed* checks."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - as Popen's own.
            super().__init__(*args, **kwargs)
            started.append(self)
            self.wait()
            self.answers = [None] * checks_passed

        def poll(self) -> int | None:
            return self.answers.pop() if self.answers else super().poll()

    monkeypatch.setattr(subprocess, "Popen", DiesAfterSomeChecks)

    with (
        warnings.catch_warnings(action="ignore"),  # pyexiftool's own word on a process that died
        pytest.raises(ExifToolStoppedError, match=r"^ExifTool does not run \(") as stopped,
        managed_helper(None),
    ):
        pass

    for process in started:
        with process:  # pyexiftool drops a process that has ended with its pipes still open
            pass
    assert str(stopped.value).count("does not run") == 1
    assert len(started) == 1


def test_managed_helper_yields_supplied_helper_without_opening() -> None:
    """A caller-supplied helper is reused as-is; no new ExifToolHelper is constructed."""
    supplied = MagicMock()
    with (
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper") as ctor,
        managed_helper(supplied) as opened,
    ):
        assert opened is supplied
    ctor.assert_not_called()


def test_managed_helper_searches_path_for_a_configured_bare_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exiftool_path = "exiftool" must not pick up a copy in the current folder either."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "exiftool")
    helper = _fake_helper()
    with (
        patch(
            "photo_tagger.metadata.exiftool_io.find_program",
            return_value="/usr/bin/exiftool",
        ) as found,
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", return_value=helper) as ctor,
        managed_helper(None),
    ):
        pass
    found.assert_called_once_with("exiftool")
    ctor.assert_called_once_with(
        executable="/usr/bin/exiftool",
        encoding="utf-8",
        common_args=list(EXIFTOOL_COMMON_ARGS),
    )


@pytest.mark.parametrize(
    "bad_path",
    ["a\n-if\nsystem(1).jpg", "a\r-o.jpg", "a\x00.jpg", "IMG_\udce9.jpg", ""],
)
def test_safe_exiftool_path_rejects_what_the_pipe_cannot_carry(bad_path: str) -> None:
    """A newline or NUL would split the arguments on the -stay_open pipe, which is UTF-8 text."""
    from photo_tagger.metadata.exiftool_io import safe_exiftool_path  # noqa: PLC0415

    with pytest.raises(ValueError, match=r"Unsafe path|Empty path"):
        safe_exiftool_path(bad_path)


@pytest.mark.parametrize("relative", ["-evil.jpg", "\u2212evil.jpg", "#comment.jpg", " lead.jpg"])
def test_safe_exiftool_path_prefixes_ambiguous_relative_paths(relative: str) -> None:
    """Relative paths starting with option or comment markers get a ./ prefix."""
    import os  # noqa: PLC0415

    from photo_tagger.metadata.exiftool_io import safe_exiftool_path  # noqa: PLC0415

    assert safe_exiftool_path(relative) == f".{os.sep}{relative}"


def test_metadata_targets_deduplicates_xmp_and_shared_sidecar(tmp_path: Path) -> None:
    """Passing an .xmp directly is not duplicated, and RAW+JPEG pairs read a shared .xmp once."""
    from photo_tagger.metadata.exiftool_io import build_target_index, metadata_targets  # noqa: PLC0415

    raw = tmp_path / "IMG_0001.CR3"
    jpg = tmp_path / "IMG_0001.JPG"
    xmp = tmp_path / "IMG_0001.xmp"
    for p in (raw, jpg, xmp):
        p.write_bytes(b"x")

    assert metadata_targets(xmp) == [str(xmp)]
    all_targets, index = build_target_index([raw, jpg])
    assert all_targets.count(str(xmp)) == 1
    assert index[xmp] == [raw, jpg]


def test_bulk_reads_go_to_exiftool_in_chunks_of_200(tmp_path: Path) -> None:
    """Thousands of files in one call can fill the stderr pipe and hang; chunks keep it bounded."""
    from photo_tagger.metadata.exiftool_io import batched_get_tags  # noqa: PLC0415

    files = [str(tmp_path / f"{index}.jpg") for index in range(450)]
    helper = _fake_helper()
    helper.get_tags.side_effect = lambda files, **_: [{"SourceFile": name} for name in files]

    blocks = batched_get_tags(helper, files=files, tags=["XMP:Subject"])

    sizes = [len(call.kwargs["files"]) for call in helper.get_tags.call_args_list]
    assert sizes == [200, 200, 50]
    assert [block["SourceFile"] for block in blocks] == files


def test_target_lock_is_one_lock_per_file(tmp_path: Path) -> None:
    """Two spellings of one file share a lock; another file gets its own."""
    from photo_tagger.metadata.exiftool_io import target_lock  # noqa: PLC0415

    sidecar = tmp_path / "IMG.xmp"
    lock = target_lock(sidecar)

    assert target_lock(tmp_path / "sub" / ".." / "IMG.xmp") is lock
    assert target_lock(tmp_path / "other.xmp") is not lock


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("13.64", (13, 64)),
        ("13.00", (13, 0)),
        ("12.76\n", (12, 76)),
        ("13.1", (13, 1)),
        ("x", (0, 0)),
    ],
)
def test_parse_exiftool_version_reads_major_and_minor(text: str, parsed: tuple[int, int]) -> None:
    """ExifTool prints ``major.minor``; anything else reads as too old rather than crashing."""
    assert parse_exiftool_version(text) == parsed


def test_check_exiftool_version_refuses_an_exiftool_older_than_13() -> None:
    """Before 13.00, JSON output turned a keyword like 2024.10 into a number, and writes kept it."""
    check_exiftool_version("13.00")
    check_exiftool_version("13.64")
    with pytest.raises(ExifToolVersionError, match=r"12\.76 is too old"):
        check_exiftool_version("12.76")


@pytest.mark.parametrize(
    ("line", "refused"),
    [
        ("Warning: Not a floating point number for XMP-xmp:Rating", True),
        ("Warning: Tag 'XMP-dc:Heading' is not defined", True),
        ("Warning: Sorry, EXIF:FileSize doesn't exist or isn't writable", True),
        ("Warning: Can't convert XMP-xmpRights:Marked (not in PrintConv)", True),
        ("Warning: Invalid tag name 'XMP-dc:Ti tle'", True),
        # About the file, not a value: ExifTool ends those with the path.
        ("Warning: Invalid EXIF text encoding for UserComment - /Photos for Mom/a.jpg", False),
        ("Warning: [minor] Ignored empty rational value", False),
        ("    1 image files updated", False),
    ],
)
def test_only_a_refused_value_or_tag_is_reported(line: str, *, refused: bool) -> None:
    """A path with " for " in it flagged every photo, and an unknown tag was never reported."""
    from photo_tagger.metadata.exiftool_io import _is_refusal  # noqa: PLC0415

    assert _is_refusal(line) is refused


def test_a_dash_named_photo_maps_to_its_target_once() -> None:
    """The safe spelling of -photo.jpg is the same Path, so the image was listed twice."""
    from pathlib import Path  # noqa: PLC0415

    from photo_tagger.metadata.exiftool_io import build_target_index  # noqa: PLC0415

    image = Path("-photo.jpg")
    with patch("photo_tagger.metadata.exiftool_io.metadata_targets", return_value=[str(image)]):
        _targets, index = build_target_index([image])
    assert index == {image: [image]}
