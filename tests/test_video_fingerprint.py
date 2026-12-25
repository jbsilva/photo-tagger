"""Tests for the fast video cache lookup: a file fingerprint before the sheet hash."""

import shutil
import sqlite3
import subprocess
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image
from test_video_analysis import _NAMESPACE_INPUTS, VIDEOS, _Recorder

from photo_tagger.cache import (
    CACHE_RETENTION_DAYS,
    InferenceCache,
    KnownSheet,
    build_video_cache_namespace,
)
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.types import AnalysisConfig
from photo_tagger.video import (
    fingerprint as fingerprint_module,
    prepare as prepare_module,
)
from photo_tagger.video.decode import probe
from photo_tagger.video.fingerprint import video_fingerprint
from photo_tagger.video.prepare import SHEET_VERSION, SheetSettings


pytest.importorskip("av")

pytestmark = pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool not on PATH")

_KNOWN = KnownSheet(sheet_key="video-sheet:abc", times=(0.5, 1.5), duration=2.0)


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    """Copy a short landscape clip."""
    return Path(shutil.copy2(VIDEOS / "landscape.mp4", tmp_path / "clip.mp4"))


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[InferenceCache]:
    """Open a cache file for the photos, as a run opens it."""
    with InferenceCache(tmp_path / "cache.sqlite", model_name="photos") as opened:
        yield opened


@pytest.fixture
def decodes() -> Iterator[list[Path]]:
    """Record each sheet the analysis builds."""
    built: list[Path] = []
    real = prepare_module.prepare_video_for_agent

    def counting(path: Path, settings: SheetSettings | None = None) -> prepare_module.PreparedVideo:
        built.append(path)
        return real(path, settings)

    with patch("photo_tagger.pipeline.analysis.prepare_video_for_agent", counting):
        yield built


def _run(
    recorder: _Recorder,
    cache: InferenceCache,
    path: Path,
    config: AnalysisConfig | None = None,
    model: str = "m",
) -> None:
    namespace = build_video_cache_namespace(model, **_NAMESPACE_INPUTS)  # type: ignore[arg-type, ty:invalid-argument-type]
    with Analyzer(
        recorder.agent("photo"),
        config or AnalysisConfig(),
        video_agent_factory=lambda: recorder.agent("video"),
        cache=cache,
        video_cache=cache.in_namespace(namespace),
    ) as analyzer:
        analyzer.analyze(path)


def _sheets(cache: InferenceCache) -> int:
    with closing(sqlite3.connect(cache._path)) as conn:  # noqa: SLF001 - the test reads the file itself.
        return int(conn.execute("SELECT count(*) FROM video_sheet").fetchone()[0])


def test_a_rerun_replays_with_no_decode(
    clip: Path,
    cache: InferenceCache,
    decodes: list[Path],
) -> None:
    """The second run finds the answer by the fingerprint: no decode, no call."""
    recorder = _Recorder()
    _run(recorder, cache, clip)
    _run(recorder, cache, clip)

    assert decodes == [clip]
    assert len(recorder.calls) == 1


def test_a_rerun_with_no_decode_still_reports_the_frames(clip: Path, cache: InferenceCache) -> None:
    """The prompt's preface and the report's frame times come from the remembered sheet."""
    recorder = _Recorder()
    namespace = build_video_cache_namespace("m", **_NAMESPACE_INPUTS)  # type: ignore[arg-type, ty:invalid-argument-type]
    with Analyzer(
        recorder.agent("photo"),
        AnalysisConfig(),
        video_agent_factory=lambda: recorder.agent("video"),
        cache=cache,
        video_cache=cache.in_namespace(namespace),
    ) as analyzer:
        first = analyzer.analyze(clip)
        second = analyzer.analyze(clip)

    assert second.frame_timestamps == first.frame_timestamps
    assert second.video_seconds == first.video_seconds
    assert (first.decode_seconds > 0, second.decode_seconds) == (True, 0.0)


def test_a_rewritten_index_misses_the_fingerprint_but_not_the_answer(
    clip: Path,
    cache: InferenceCache,
    decodes: list[Path],
) -> None:
    """A tool that rewrites the moov atom changes the file, not the frames: one decode, no call."""
    recorder = _Recorder()
    _run(recorder, cache, clip)
    before = video_fingerprint(clip, SheetSettings())
    subprocess.run(  # noqa: S603 - a fixed command on a test file.
        [shutil.which("exiftool") or "exiftool", "-q", "-overwrite_original", "-Title=x", clip],
        check=True,
    )

    _run(recorder, cache, clip)
    _run(recorder, cache, clip)

    assert video_fingerprint(clip, SheetSettings()) != before
    assert decodes == [clip, clip]
    assert len(recorder.calls) == 1
    assert _sheets(cache) == 2  # noqa: PLR2004 - the old fingerprint and the new one.


def test_more_frames_miss_both_tiers(
    clip: Path,
    cache: InferenceCache,
    decodes: list[Path],
) -> None:
    """A new frame count is a new sheet: it decodes and asks the model again."""
    recorder = _Recorder()
    config = AnalysisConfig()
    _run(recorder, cache, clip, config)

    _run(recorder, cache, clip, replace(config, video_frames=config.video_frames - 5))

    assert len(decodes) == 2  # noqa: PLR2004 - one decode for each setting.
    assert len(recorder.calls) == 2  # noqa: PLR2004 - one call for each sheet.


def test_a_cache_bypass_decodes_and_still_records(
    clip: Path,
    cache: InferenceCache,
    decodes: list[Path],
) -> None:
    """--no-cache-read skips the fingerprint lookup too, and the next run can use it."""
    recorder = _Recorder()
    _run(recorder, cache, clip)

    _run(recorder, cache, clip, AnalysisConfig(bypass_cache_read=True))

    assert len(decodes) == 2  # noqa: PLR2004 - the bypass decoded again.
    assert _sheets(cache) == 1


def test_a_photo_leaves_the_video_table_alone(tmp_path: Path, cache: InferenceCache) -> None:
    """Photos keep their keys: their rows are as before, and no fingerprint is recorded."""
    photo = tmp_path / "IMG.jpg"
    Image.new("RGB", (64, 48), "teal").save(photo)

    _run(_Recorder(), cache, photo)

    assert _sheets(cache) == 0
    with closing(sqlite3.connect(cache._path)) as conn:  # noqa: SLF001 - the test reads the file itself.
        keys = [row[0] for row in conn.execute("SELECT image_hash FROM inference")]
    assert len(keys) == 1
    assert not keys[0].startswith(("video", "video-file"))


def test_the_fingerprint_reads_the_ends_and_the_settings(clip: Path) -> None:
    """The same file and settings give the same print; a byte at the end or a setting does not."""
    first = video_fingerprint(clip, SheetSettings())

    assert video_fingerprint(clip, SheetSettings()) == first
    assert video_fingerprint(clip, SheetSettings(sheet_size=1024)) != first
    assert video_fingerprint(clip, SheetSettings(jpeg_quality=70)) != first
    data = bytearray(clip.read_bytes())
    data[-1] ^= 0xFF
    clip.write_bytes(data)
    assert video_fingerprint(clip, SheetSettings()) != first


def test_a_known_sheet_round_trips_and_ages_out(tmp_path: Path) -> None:
    """The table keeps the key, the times, and the length, under the cache's retention."""
    path = tmp_path / "cache.sqlite"
    with InferenceCache(path, model_name="m") as cache:
        cache.remember_sheet("video-file:1", _KNOWN)
        assert cache.known_sheet("video-file:1") == _KNOWN
        assert cache.known_sheet("video-file:2") is None
    old = (datetime.now(tz=UTC) - timedelta(days=CACHE_RETENTION_DAYS + 1)).isoformat()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE video_sheet SET created_at = ?", (old,))

    with InferenceCache(path, model_name="m") as cache:
        assert cache.known_sheet("video-file:1") is None


def test_a_broken_table_falls_back_to_the_decode(
    clip: Path,
    cache: InferenceCache,
    decodes: list[Path],
) -> None:
    """A lookup or record error costs a decode, never the video."""
    recorder = _Recorder()
    with (
        patch.object(InferenceCache, "known_sheet", side_effect=sqlite3.OperationalError("x")),
        patch.object(InferenceCache, "remember_sheet", side_effect=sqlite3.OperationalError("x")),
    ):
        _run(recorder, cache, clip)
        _run(recorder, cache, clip)

    assert len(decodes) == 2  # noqa: PLR2004 - no fingerprint helped.
    assert len(recorder.calls) == 1


def test_another_model_decodes_though_the_fingerprint_is_known(
    clip: Path,
    cache: InferenceCache,
    decodes: list[Path],
) -> None:
    """A known sheet with no answer in this namespace is no shortcut: the model needs the sheet."""
    recorder = _Recorder()
    _run(recorder, cache, clip, model="first")

    _run(recorder, cache, clip, model="second")
    _run(recorder, cache, clip, model="second")

    assert decodes == [clip, clip]
    assert len(recorder.calls) == 2  # noqa: PLR2004 - one answer for each model.


def test_a_mirrored_clip_has_a_fingerprint_of_its_own(clip: Path) -> None:
    """An answer about the upside-down sheet of an older version must not be replayed for it."""
    plain = video_fingerprint(clip, SheetSettings())
    mirrored = replace(probe(clip), mirrored=True)

    with patch.object(fingerprint_module, "probe", return_value=mirrored):
        assert video_fingerprint(clip, SheetSettings()) != plain


def test_a_new_sheet_version_misses_the_fingerprint(clip: Path) -> None:
    """A release that changes how sheets are made must not replay answers about the old ones."""
    before = video_fingerprint(clip, SheetSettings())

    with patch.object(fingerprint_module, "SHEET_VERSION", SHEET_VERSION + 1):
        assert video_fingerprint(clip, SheetSettings()) != before
