"""Tests for the watcher's readiness check: a video waits until its copy can be opened."""

import contextlib
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from photo_tagger import watch
from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
    watch as cli_watch,
)
from photo_tagger.watch import UNREADY_GIVE_UP_SECONDS, _PollState, _settled_files


_DATA = Path(__file__).parent / "data" / "video"
_SETTLE = 2.0


def _poll(paths: list[Path], state: _PollState, clock: float, ready: set[Path]) -> list[Path]:
    """Run one poll at *clock*, with a check that accepts the files in *ready*."""
    return _settled_files(
        paths,
        state,
        settle_seconds=_SETTLE,
        now=clock,
        clock=clock,
        is_ready=lambda path: path in ready,
    )


def test_a_settled_file_waits_until_it_is_ready(tmp_path: Path) -> None:
    """Turned down, it stays tracked and unseen; the next poll that accepts it yields it."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"half a copy")
    state = _PollState()
    ready: set[Path] = set()
    start = clip.stat().st_mtime + 100

    assert _poll([clip], state, start, ready) == []
    assert _poll([clip], state, start + _SETTLE, ready) == []
    assert clip in state.fingerprints
    assert clip not in state.seen

    ready.add(clip)

    assert _poll([clip], state, start + 2 * _SETTLE, ready) == [clip]
    assert clip in state.seen
    assert state.unready == {}


def test_a_file_never_ready_is_yielded_in_the_end(tmp_path: Path) -> None:
    """A broken file must fail where the reports name it, not wait unseen all week."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"broken")
    state = _PollState()
    start = clip.stat().st_mtime + 100
    _poll([clip], state, start, set())
    _poll([clip], state, start + _SETTLE, set())

    assert _poll([clip], state, start + _SETTLE + UNREADY_GIVE_UP_SECONDS / 2, set()) == []
    assert _poll([clip], state, start + _SETTLE + UNREADY_GIVE_UP_SECONDS, set()) == [clip]


def test_a_copy_that_goes_on_starts_its_wait_over(tmp_path: Path) -> None:
    """A long copy that stalls twice must not be given up on at its second stall."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"half")
    state = _PollState()
    start = clip.stat().st_mtime + 100
    _poll([clip], state, start, set())
    _poll([clip], state, start + _SETTLE, set())

    clip.write_bytes(b"half and more")
    later = start + UNREADY_GIVE_UP_SECONDS
    _poll([clip], state, later, set())

    assert _poll([clip], state, later + _SETTLE, set()) == []
    assert clip in state.unready


def test_a_file_that_goes_away_is_forgotten(tmp_path: Path) -> None:
    """The unready record goes with the file, so a new copy of that name starts over."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"half")
    state = _PollState()
    start = clip.stat().st_mtime + 100
    _poll([clip], state, start, set())
    _poll([clip], state, start + _SETTLE, set())

    _poll([], state, start + 2 * _SETTLE, set())

    assert state.unready == {}


def test_without_a_check_every_settled_file_goes(tmp_path: Path) -> None:
    """A photo-only watch passes no check, as before."""
    photo = tmp_path / "IMG.jpg"
    photo.write_bytes(b"x")
    state = _PollState()
    start = photo.stat().st_mtime + 100
    _settled_files([photo], state, settle_seconds=_SETTLE, now=start, clock=start)

    assert _settled_files(
        [photo],
        state,
        settle_seconds=_SETTLE,
        now=start + _SETTLE,
        clock=start + _SETTLE,
    ) == [photo]


def test_the_watcher_imports_no_video_library() -> None:
    """watch.py is core: it must run on an install without the video extra."""
    code = "import sys, photo_tagger.watch; sys.exit('av' in sys.modules)"

    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0  # noqa: S603


def test_the_watcher_passes_the_check_through(tmp_path: Path) -> None:
    """watch_batches hands its check to each poll."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    asked: list[Path] = []

    def check(path: Path) -> bool:
        asked.append(path)
        return False

    batches = list(
        watch.watch_batches(
            [tmp_path],
            "mp4",
            settle_seconds=0,
            max_polls=3,
            interval_seconds=0,
            is_ready=check,
        ),
    )

    assert batches == []
    assert asked == [clip, clip]


class TestReadyForWatch:
    """The check the CLI passes: it opens the video's header with PyAV."""

    @pytest.fixture(autouse=True)
    def _needs_pyav(self) -> None:
        pytest.importorskip("av")

    def test_a_whole_video_and_a_photo_are_ready(self, tmp_path: Path) -> None:
        """A photo needs no check at all."""
        from photo_tagger.video import ready_for_watch  # noqa: PLC0415 - after importorskip.

        assert ready_for_watch(_DATA / "landscape.mp4")
        assert ready_for_watch(tmp_path / "IMG.jpg")

    def test_a_half_copied_video_is_not(self, tmp_path: Path) -> None:
        """The truncated clip lacks its index, as an MP4 does until its copy ends."""
        from photo_tagger.video import ready_for_watch  # noqa: PLC0415 - after importorskip.

        clip = tmp_path / "clip.mp4"
        shutil.copy(_DATA / "truncated.mp4", clip)

        assert not ready_for_watch(clip)

        shutil.copy(_DATA / "landscape.mp4", clip)

        assert ready_for_watch(clip)

    def test_a_gone_file_is_not(self, tmp_path: Path) -> None:
        """Deleted between the listing and the check: the next poll sorts it out."""
        from photo_tagger.video import ready_for_watch  # noqa: PLC0415 - after importorskip.

        assert not ready_for_watch(tmp_path / "gone.mp4")

    def test_without_pyav_every_file_is(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The batch says once what is missing; the watcher does not hide the file."""
        from photo_tagger.video import ready_for_watch  # noqa: PLC0415 - after importorskip.

        monkeypatch.setitem(sys.modules, "av", None)

        assert ready_for_watch(tmp_path / "clip.mp4")


@pytest.mark.parametrize(
    ("flags", "checks"),
    [(["--no-videos"], False), ([], True), (["--input", str(_DATA / "landscape.mp4")], True)],
)
def test_the_cli_watch_checks_only_when_it_takes_videos(
    tmp_path: Path,
    flags: list[str],
    *,
    checks: bool,
) -> None:
    """A photo-only watch loads nothing of the video package."""
    seen: dict[str, object] = {}

    def no_batches(*_args: object, **kwargs: object) -> list[list[Path]]:
        seen.update(kwargs)
        return []

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "video_support_for", return_value=True),
        patch.object(cli_run, "build_run_setup", return_value=contextlib.nullcontext(MagicMock())),
        patch.object(cli_run, "log_startup"),
        patch.object(cli_watch, "watch_batches", side_effect=no_batches),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(["watch", "--input", str(tmp_path), *flags])

    assert (seen["is_ready"] is not None) is checks


@pytest.mark.parametrize(("mode", "noted"), [("both", True), ("all", False)])
def test_a_video_watch_says_up_front_that_videos_get_sidecars(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    *,
    noted: bool,
) -> None:
    """Watch never sees the whole batch, so it says it once at the start, as tag does."""
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "video_support_for", return_value=True),
        patch.object(cli_run, "build_run_setup", return_value=contextlib.nullcontext(MagicMock())),
        patch.object(cli_run, "log_startup"),
        patch.object(cli_watch, "watch_batches", return_value=[]),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(["watch", "--input", str(tmp_path), "--videos", "--sidecar-mode", mode])

    err = " ".join(capsys.readouterr().err.split())
    assert ("never writes into a video file" in err) is noted
