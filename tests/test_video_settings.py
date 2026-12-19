"""Tests for the video settings: the flags, the config table, the scan, and the PyAV checks."""

import contextlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from photo_tagger.cli import (
    app as main_module,
    fields as cli_fields,
    run as cli_run,
    watch as cli_watch,
)
from photo_tagger.cli.config_source import cli_config_overrides
from photo_tagger.config import LEGACY_SETTING_ENV_VARS, env_config_overrides
from photo_tagger.discovery import resolve_image_batch
from photo_tagger.settings import VideoScanSettings, VideoSettings, load_defaults, scan_extensions


# MODEL_NAME and the twelve numeric settings that had bare names before 0.11.
_PRE_0_11_VARIABLES = 13
_USAGE_ERROR = 2


@pytest.fixture
def mixed_folder(tmp_path: Path) -> Path:
    """Return a folder with a photo, two videos, and a text file."""
    folder = tmp_path / "card"
    folder.mkdir()
    for name in ("IMG_1.jpg", "CLIP_1.MP4", "CLIP_2.mov", "notes.txt"):
        (folder / name).write_bytes(b"x")
    return folder


@pytest.fixture
def without_pyav(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import av`` fail, as on an install without the video extra."""
    monkeypatch.setitem(sys.modules, "av", None)


def _run_app(args: list[str]) -> int:
    """Run the app and return its exit code; cyclopts always raises SystemExit."""
    try:
        main_module.app(args)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _names(paths: list[Path]) -> list[str]:
    return sorted(path.name for path in paths)


def test_a_folder_scan_takes_videos_unless_turned_off(mixed_folder: Path) -> None:
    """The video extensions join the photo ones, case and all, unless --no-videos."""
    off = scan_extensions("jpg", VideoScanSettings(videos=False))
    on = scan_extensions("jpg", VideoScanSettings())

    assert _names(resolve_image_batch([mixed_folder], off, recursive=False)) == ["IMG_1.jpg"]
    assert _names(resolve_image_batch([mixed_folder], on, recursive=False)) == [
        "CLIP_1.MP4",
        "CLIP_2.mov",
        "IMG_1.jpg",
    ]


def test_an_empty_video_ext_adds_nothing() -> None:
    """--video-ext "" with --videos takes no video, rather than a stray comma."""
    assert scan_extensions("jpg", VideoScanSettings(videos=True, video_ext=" ")) == "jpg"


def test_a_video_named_on_the_command_line_is_taken_without_the_flag(mixed_folder: Path) -> None:
    """An explicit file skips the extension filter, as for photos."""
    clip = mixed_folder / "CLIP_1.MP4"

    assert resolve_image_batch([clip], "jpg", recursive=False) == [clip.resolve()]


def _tag_patches() -> contextlib.ExitStack:
    """Patch tag so that building the run fails the test and every file passes the filters."""
    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(cli_run, "setup_logging"))
    stack.enter_context(
        patch.object(cli_run, "build_run_setup", side_effect=AssertionError("built the run")),
    )
    stack.enter_context(
        patch.object(cli_run, "filter_batch", side_effect=lambda files, *_a, **_k: files),
    )
    return stack


@pytest.mark.usefixtures("without_pyav")
def test_tag_stops_on_a_video_without_the_extra_before_building_the_run(tmp_path: Path) -> None:
    """No GET /models, no truncated CSV report: the run stops before it is built."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    report = tmp_path / "report.csv"
    report.write_text("last run\n")

    with _tag_patches():
        code = _run_app(["--input", str(clip), "--csv-file", str(report)])

    assert code == 1
    assert report.read_text() == "last run\n"


def _tag_names(
    args: list[str],
    counts: dict[str, object] | None = None,
) -> tuple[int, list[str]]:
    """Run tag with *args* up to its batch; return its exit code and the names it would tag."""
    tagged: list[Path] = []

    def process(files: list[Path], *_args: object, **kwargs: object) -> None:
        tagged.extend(files)
        if counts is not None:
            counts.update(kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "filter_batch", side_effect=lambda files, *_a, **_k: files),
        patch.object(cli_run, "build_run_setup", return_value=contextlib.nullcontext(MagicMock())),
        patch.object(cli_run, "log_startup"),
        patch.object(cli_run, "process_batch", side_effect=process),
    ):
        code = _run_app(args)
    return code, _names(tagged)


@pytest.mark.usefixtures("without_pyav")
def test_tag_skips_a_folders_videos_without_the_extra(
    mixed_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A photo-only install still tags the folder's photos, and says once why the videos wait."""
    code, names = _tag_names(["--input", str(mixed_folder), "--ext", "jpg", "--videos"])

    assert (code, names) == (0, ["IMG_1.jpg"])
    err = " ".join(capsys.readouterr().err.split())
    assert "Skipping the videos. Video tagging needs the video extra" in err
    assert "photo-tagger[video]" in err


@pytest.mark.usefixtures("without_pyav")
def test_without_the_extra_no_live_photo_read_is_paid_and_the_videos_are_counted(
    mixed_folder: Path,
) -> None:
    """Every video goes anyway, so ExifTool never reads them; the summary says how many went."""
    counts: dict[str, object] = {}
    with patch.object(cli_run, "skip_live_photos", side_effect=AssertionError("read the clips")):
        code, names = _tag_names(
            ["--input", str(mixed_folder), "--ext", "jpg", "--videos"],
            counts,
        )

    assert (code, names) == (0, ["IMG_1.jpg"])
    assert counts == {"live_photos_skipped": 0, "videos_without_extra": 2}


@pytest.mark.usefixtures("without_pyav")
def test_a_folder_of_videos_alone_writes_their_count_to_the_summary(tmp_path: Path) -> None:
    """Nothing is left to tag, and the empty summary still says why."""
    folder = tmp_path / "clips"
    folder.mkdir()
    (folder / "CLIP.MP4").write_bytes(b"x")
    summary = tmp_path / "summary.json"

    code, names = _tag_names(
        ["--input", str(folder), "--videos", "--summary-file", str(summary)],
    )

    assert (code, names) == (0, [])
    assert json.loads(summary.read_text())["videos_without_extra"] == 1


@pytest.mark.usefixtures("without_pyav")
def test_a_batch_of_photos_needs_no_extra(mixed_folder: Path) -> None:
    """The check looks at the batch: no video, no PyAV needed, and no note."""
    with patch.object(cli_run, "video_support_for", side_effect=AssertionError("checked")):
        code, names = _tag_names(["--input", str(mixed_folder), "--ext", "jpg", "--no-videos"])

    assert (code, names) == (0, ["IMG_1.jpg"])


def _watch_extensions(args: list[str]) -> tuple[int, str | None]:
    """Run watch with *args*; return its exit code and the extensions it watched, if any."""
    seen: dict[str, object] = {}

    def no_batches(_inputs: object, extensions: str, **_kwargs: object) -> list[list[Path]]:
        seen["extensions"] = extensions
        return []

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "build_run_setup", return_value=contextlib.nullcontext(MagicMock())),
        patch.object(cli_run, "log_startup"),
        patch.object(cli_watch, "watch_batches", side_effect=no_batches),
    ):
        code = _run_app(["watch", *args])
    extensions = seen.get("extensions")
    return code, extensions if isinstance(extensions, str) else None


@pytest.mark.usefixtures("without_pyav")
@pytest.mark.parametrize("flags", [["--ext", "jpg", "--videos"], ["--ext", "MOV,jpg"]])
def test_watch_without_the_extra_watches_the_photos_alone(tmp_path: Path, flags: list[str]) -> None:
    """A watch must not stop for an extra it can do without: the photos still get tagged."""
    code, extensions = _watch_extensions(["--input", str(tmp_path), *flags])

    assert code == 0
    assert extensions == "jpg"


@pytest.mark.usefixtures("without_pyav")
def test_watch_of_videos_alone_stops_without_the_extra(tmp_path: Path) -> None:
    """With the videos gone, nothing is left to watch."""
    code, extensions = _watch_extensions(["--input", str(tmp_path), "--ext", "mp4"])

    assert code == 1
    assert extensions is None


@pytest.mark.usefixtures("without_pyav")
def test_watch_of_a_named_video_stops_too(tmp_path: Path) -> None:
    """A video named with --input asks for PyAV even without --videos."""
    clip = tmp_path / "CLIP.MP4"
    clip.write_bytes(b"")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "build_run_setup", side_effect=AssertionError("built the run")),
    ):
        code = _run_app(["watch", "--input", str(clip)])

    assert code == 1


@pytest.mark.usefixtures("without_pyav")
def test_show_scans_videos_without_the_extra(
    mixed_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Show only calls ExifTool, so --videos needs no decoder."""
    seen: list[Path] = []

    def show_one(_console: object, image_file: Path, **_kwargs: object) -> None:
        seen.append(image_file)

    with (
        patch.object(
            cli_fields,
            "managed_helper",
            return_value=contextlib.nullcontext(MagicMock()),
        ),
        patch.object(cli_fields, "_show_one", side_effect=show_one),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(["show", "--input", str(mixed_folder), "--ext", "jpg", "--videos"])

    capsys.readouterr()
    assert _names(seen) == ["CLIP_1.MP4", "CLIP_2.mov", "IMG_1.jpg"]


def test_the_config_file_sets_each_video_key(tmp_path: Path) -> None:
    """The [video] table reaches the settings the GUI loads and the flags the CLI parses."""
    table = {
        "videos": True,
        "video_ext": "mp4",
        "video_live_photos": True,
        "video_frames": 4,
        "video_sheet_size": 1024,
        "video_layout": "frames",
    }

    defaults = load_defaults({"video": table})
    flags = cli_config_overrides({"video": table})

    assert defaults.video == VideoSettings(
        videos=True,
        video_ext="mp4",
        video_live_photos=True,
        video_frames=4,
        video_sheet_size=1024,
        video_layout="frames",
    )
    assert flags == {
        "videos": True,
        "video-ext": "mp4",
        "video-live-photos": True,
        "video-frames": 4,
        "video-sheet-size": 1024,
        "video-layout": "frames",
    }


@pytest.mark.parametrize("command", ["show", "set", "vocabulary"])
def test_the_scan_only_commands_take_the_video_scan_keys(command: str) -> None:
    """They scan with videos too, but the sheet settings are not theirs."""
    table = {"videos": True, "video_ext": "mov", "video_live_photos": True, "video_frames": 4}

    flags = cli_config_overrides({"video": table}, command=command)

    assert flags == {"videos": True, "video-ext": "mov", "video-live-photos": True}


def test_the_config_file_reaches_a_tag_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[video] video_frames ends up in the options the batch analyzes with."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[video]\nvideo_frames = 4\nvideo_sheet_size = 768\nvideo_layout = "frames"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(cfg))
    photo = tmp_path / "IMG.jpg"
    photo.write_bytes(b"\xff\xd8stub")
    captured: dict[str, Any] = {}

    def fake_run_batch(_files: object, _agent: object, options: object, **_kw: object) -> None:
        captured["options"] = options

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
    ):
        _run_app(["--input", str(photo)])

    options = captured["options"]
    assert (options.video_frames, options.video_sheet_size, options.video_layout) == (
        4,
        768,
        "frames",
    )


@pytest.mark.parametrize(
    "flag",
    [
        ["--video-frames", "0"],
        ["--video-frames", "17"],
        ["--video-sheet-size", "100"],
        ["--video-layout", "grid"],
    ],
)
def test_the_sheet_settings_are_bounded(tmp_path: Path, flag: list[str]) -> None:
    """A frame count or sheet size out of bounds is refused."""
    photo = tmp_path / "IMG.jpg"
    photo.write_bytes(b"x")
    with patch.object(cli_run, "build_run_setup", side_effect=AssertionError("built the run")):
        # Cyclopts refuses the value before the command runs, with its usage exit code.
        assert _run_app(["--input", str(photo), *flag]) == _USAGE_ERROR


def test_the_video_env_vars_are_read_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """In range, they set the [video] table; out of range, they are ignored with a warning."""
    monkeypatch.setenv("PHOTO_TAGGER_VIDEO_FRAMES", "6")
    monkeypatch.setenv("PHOTO_TAGGER_VIDEO_SHEET_SIZE", "99999")

    with pytest.warns(RuntimeWarning, match="PHOTO_TAGGER_VIDEO_SHEET_SIZE"):
        tables = env_config_overrides()

    assert tables["video"] == {"video_frames": 6}


def test_a_new_variable_is_no_leftover_of_an_old_release() -> None:
    """VIDEO_FRAMES never was a photo-tagger name: doctor must not call it one."""
    assert "VIDEO_FRAMES" not in LEGACY_SETTING_ENV_VARS
    assert LEGACY_SETTING_ENV_VARS["TEMPERATURE"] == "PHOTO_TAGGER_TEMPERATURE"
    assert len(LEGACY_SETTING_ENV_VARS) == _PRE_0_11_VARIABLES
