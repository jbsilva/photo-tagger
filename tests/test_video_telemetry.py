"""Tests for what telemetry reports about videos: counts, coarse buckets, and the settings."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from photo_tagger import telemetry
from photo_tagger.cli.options import RunOptions, to_telemetry_settings
from photo_tagger.cli.telemetry import PhotoStats, environment_baseline, run_from_totals
from photo_tagger.pipeline import BatchTotals, ImageOutcome
from photo_tagger.settings import VideoSettings, load_defaults
from photo_tagger.telemetry.facts import CRASH_LIBRARIES, clip_length_bucket, decode_time_bucket


_CLIP_SECONDS = 42.0
_DECODE_SECONDS = 2.5


def _outcome(name: str, *, media: str, success: bool = True) -> ImageOutcome:
    return ImageOutcome(
        file=Path(name),
        success=success,
        from_cache=False,
        retry=False,
        title="T",
        description="D",
        keywords=["a"],
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        seconds=1.0,
        media=media,
        video_seconds=_CLIP_SECONDS if media == "video" else 0.0,
        decode_seconds=_DECODE_SECONDS if media == "video" else 0.0,
    )


def _beacons() -> MagicMock:
    beacons = MagicMock()
    beacons.base_run.return_value = telemetry.RunInfo(
        interface="cli",
        provider="p",
        model="m",
        batch_size=0,
        duration_seconds=0.0,
        output_language="English",
        ui_language="en",
        file_types="",
    )
    return beacons


def _run(totals: BatchTotals, stats: PhotoStats) -> telemetry.RunInfo:
    files = [Path(name) for name in (*totals.successful_files, *totals.failed_files)]
    return run_from_totals(
        totals,
        files,
        beacons=_beacons(),
        started_at=datetime.now(tz=UTC),
        stats=stats,
        plan=None,
    )


def test_a_run_with_videos_counts_them_and_buckets_their_length() -> None:
    """Counts by kind, and the length and decode time only as ranges."""
    stats = PhotoStats()
    stats(_outcome("CLIP.mp4", media="video"))
    stats(_outcome("IMG.jpg", media="photo"))
    stats(_outcome("BAD.mov", media="video", success=False))
    totals = BatchTotals(
        total_files=3,
        videos=2,
        success=2,
        successful_files=["CLIP.mp4", "IMG.jpg"],
        failed_files=["BAD.mov"],
        live_photos_skipped=1,
    )

    run = _run(totals, stats)

    assert run.video == telemetry.VideoStats(
        videos=2,
        tagged=1,
        failed=1,
        live_photos_skipped=1,
        duration="10s-1m",
        decode="1-5s",
    )


def test_a_stopped_run_reports_only_the_files_it_tried_as_failed() -> None:
    """One Ctrl-C after 2 of 1000 photos read as 998 failures."""
    stats = PhotoStats()
    stats(_outcome("CLIP.mp4", media="video"))
    stats(_outcome("BAD.mov", media="video", success=False))
    totals = BatchTotals(
        total_files=4,
        videos=3,
        success=1,
        initial_failures=3,
        successful_files=["CLIP.mp4"],
        failed_files=["BAD.mov", "LATER.mov", "LATER.jpg"],
        not_reached=2,
        interrupted=True,
    )

    run = _run(totals, stats)

    assert (run.outcome, run.success_count) == ("interrupted", 1)
    assert (run.failure_count, run.initial_failures) == (1, 1)
    assert run.video is not None
    assert (run.video.videos, run.video.tagged, run.video.failed) == (3, 1, 1)


def test_a_run_of_photos_sends_no_video_group() -> None:
    """The group stays out of the beacon altogether."""
    totals = BatchTotals(total_files=1, success=1, successful_files=["IMG.jpg"])

    run = _run(totals, PhotoStats())

    assert run.video is None
    assert "video" not in telemetry.build_payload(run, probe_hardware=False)


def test_a_skipped_live_photo_alone_still_reports() -> None:
    """A folder of Live Photos that tagged nothing says why."""
    run = _run(BatchTotals(live_photos_skipped=3), PhotoStats())

    assert run.video == telemetry.VideoStats(live_photos_skipped=3)


def test_videos_left_out_for_a_missing_extra_still_report() -> None:
    """A photo-only install that met videos says how many it could not tag."""
    run = _run(BatchTotals(videos_without_extra=2), PhotoStats())

    assert run.video == telemetry.VideoStats(without_extra=2)


@pytest.mark.parametrize(
    ("seconds", "label"),
    [([], ""), ([9.9], "<10s"), ([10.0], "10s-1m"), ([299.0], "1-5m"), ([1800.0], "30m+")],
)
def test_clip_lengths_fall_into_ranges(seconds: list[float], label: str) -> None:
    """A range at each edge; no video, no label."""
    assert clip_length_bucket(seconds) == label


def test_decode_times_fall_into_ranges() -> None:
    """The top range is open."""
    assert decode_time_bucket([0.2]) == "<1s"
    assert decode_time_bucket([25.0]) == "20s+"


def test_the_settings_report_the_video_options() -> None:
    """--videos and the sheet settings reach the beacon's settings group."""
    defaults = load_defaults({})
    options = RunOptions(
        provider=defaults.provider,
        inference=defaults.inference,
        output=defaults.output,
        artifacts=defaults.artifacts,
        display=defaults.display,
        filter_=defaults.filter,
        log=defaults.log,
        pacing=defaults.pacing,
        telemetry_enabled=False,
        workers=1,
        extensions="jpg",
        recursive=False,
    )
    video = VideoSettings(
        videos=True,
        video_live_photos=True,
        video_frames=4,
        video_sheet_size=1024,
    )

    settings = to_telemetry_settings(replace(options, video=video))

    assert (settings.videos, settings.video_live_photos) == (True, True)
    assert (settings.video_frames, settings.video_sheet_size) == (4, 1024)
    # On by default, and a default is no change to report.
    assert to_telemetry_settings(options).videos is telemetry.Settings().videos is True


def test_a_crash_inside_pyav_names_its_version() -> None:
    """The video decoder is where a crash on a strange file most likely comes from."""
    assert "av" in CRASH_LIBRARIES


def test_a_clip_found_by_its_fingerprint_leaves_the_decode_median_alone() -> None:
    """A rerun decodes nothing; its 0 s must not drag the median under a second."""
    figures = telemetry.PhotoFigures()
    figures.add_video(length=30.0, decode=12.0)
    figures.add_video(length=30.0, decode=0.0)
    figures.add_video(length=30.0, decode=0.0)

    assert figures.decode_times == [12.0]
    assert len(figures.video_lengths) == 3  # noqa: PLR2004 - every clip counts for length.


def test_a_video_env_var_is_no_changed_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment's baseline carries the video values, so only env_vars names them."""
    monkeypatch.setenv("PHOTO_TAGGER_VIDEO_FRAMES", "5")

    assert environment_baseline().video_frames == 5  # noqa: PLR2004 - the value just set
