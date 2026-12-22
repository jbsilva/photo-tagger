"""Tests for sending a video's frames as separate images in one request (--video-layout frames)."""

import shutil
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from loguru import logger
from PIL import Image
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_video_analysis import _NAMESPACE_INPUTS, VIDEOS, _Recorder

from photo_tagger.ai import _images
from photo_tagger.cache import InferenceCache, build_video_cache_namespace
from photo_tagger.models import GeneratedMetadata
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.types import AnalysisConfig
from photo_tagger.prompt_context import video_preface
from photo_tagger.video.prepare import SheetSettings, prepare_video_for_agent


pytest.importorskip("av")

pytestmark = pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool not on PATH")

_FRAMES = AnalysisConfig(video_layout="frames")


def _analyze(
    recorder: _Recorder,
    clip: Path,
    config: AnalysisConfig,
    cache: InferenceCache,
) -> None:
    namespace = build_video_cache_namespace("m", **_NAMESPACE_INPUTS)  # type: ignore[arg-type, ty:invalid-argument-type]
    with Analyzer(
        recorder.agent("photo"),
        config,
        video_agent_factory=lambda: recorder.agent("video"),
        cache=cache,
        video_cache=cache.in_namespace(namespace),
    ) as analyzer:
        analyzer.analyze(clip)


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    """Copy a 2 s portrait clip whose frames differ, so it keeps several."""
    return Path(shutil.copy2(VIDEOS / "portrait.mov", tmp_path / "clip.mov"))


def test_frames_mode_sends_each_frame_as_its_own_image(clip: Path) -> None:
    """N frames, N JPEGs in one request, and a preface that numbers them."""
    recorder = _Recorder()
    with Analyzer(
        recorder.agent("photo"),
        _FRAMES,
        video_agent_factory=lambda: recorder.agent("video"),
    ) as analyzer:
        analysis = analyzer.analyze(clip)

    _, text, images = recorder.parts()
    assert len(images) == len(analysis.frame_timestamps) > 1
    assert all(image.media_type == "image/jpeg" for image in images)
    assert f"The {len(images)} images are frames from one video" in text
    assert "image 1 first" in text
    assert len(recorder.calls) == 1


def test_frames_mode_caches_by_the_frames_together(clip: Path, tmp_path: Path) -> None:
    """A rerun replays; the sheet layout of the same clip is another answer."""
    recorder = _Recorder()
    with InferenceCache(tmp_path / "cache.sqlite", model_name="photos") as cache:
        _analyze(recorder, clip, _FRAMES, cache)
        _analyze(recorder, clip, _FRAMES, cache)
        assert len(recorder.calls) == 1

        _analyze(recorder, clip, AnalysisConfig(), cache)

    assert len(recorder.calls) == 2  # noqa: PLR2004 - one answer per layout.
    _, _, sheet_images = recorder.parts(1)
    assert len(sheet_images) == 1


# Smaller than twice the clip's 160 px long side, so each frame is scaled down to half of it.
_SMALL_SHEET = 128


@pytest.mark.parametrize("max_frames", [1, 2, 9])
def test_each_frame_is_half_the_sheet_size(clip: Path, max_frames: int) -> None:
    """A frame sent alone gets more pixels than a tile, but not a whole sheet's worth."""
    frames = prepare_video_for_agent(
        clip,
        SheetSettings(max_frames=max_frames, sheet_size=_SMALL_SHEET, layout="frames"),
    )
    sheet = prepare_video_for_agent(
        clip,
        SheetSettings(max_frames=max_frames, sheet_size=_SMALL_SHEET),
    )

    sizes = {Image.open(BytesIO(image.data)).size for image in frames.images}
    assert sizes == {(36, 64)}
    assert frames.sheet_hash != sheet.sheet_hash
    assert frames.times == sheet.times
    assert frames.content is frames.images[0]
    assert len(sheet.images) == 1


def test_one_image_or_several_reach_the_request() -> None:
    """A photo's one image and a video's frames both go after the prompt, in order."""
    first = BinaryContent(data=b"1", media_type="image/jpeg")
    second = BinaryContent(data=b"2", media_type="image/jpeg")

    assert _images(first) == [first]
    assert _images((first, second)) == [first, second]


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        ("sheet", "contact sheet of 4 frames"),
        ("frames", "The 4 images are frames from one video 9 seconds long"),
    ],
)
def test_the_preface_names_the_layout(layout: str, expected: str) -> None:
    """The sheet is a grid read left to right; the frames are numbered images."""
    assert expected in video_preface(4, 9.0, layout)  # type: ignore[arg-type, ty:invalid-argument-type]


def test_one_frame_reads_the_same_in_both_layouts() -> None:
    """With one frame there is nothing to order."""
    assert video_preface(1, 3.0, "frames") == video_preface(1, 3.0, "sheet")


def test_a_failed_frames_request_says_how_to_fall_back(clip: Path) -> None:
    """A backend that takes one image fails in its own words; the log names the way out."""

    def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        msg = "only one image per request"
        raise ValueError(msg)

    agent = Agent(FunctionModel(refuse), output_type=GeneratedMetadata)  # type: ignore[arg-type]
    records: list[Any] = []
    handler = logger.add(lambda message: records.append(message.record), level="WARNING")
    try:
        with (
            Analyzer(agent, _FRAMES, video_agent_factory=lambda: agent) as analyzer,  # type: ignore[arg-type]
            pytest.raises(ValueError, match="one image"),
        ):
            analyzer.analyze(clip)
    finally:
        logger.remove(handler)

    [warning] = [r for r in records if r["message"] == "video_frames_request_failed"]
    assert "--video-layout sheet" in warning["extra"]["hint"]
