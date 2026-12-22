"""Tests for analyzing a video through the shared path: its agent, prompt, cache, and context."""

import os
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from photo_tagger.cache import (
    InferenceCache,
    build_cache_namespace,
    build_video_cache_namespace,
    video_cache_key,
)
from photo_tagger.config import (
    TAG_QUICKTIME_CREATE_DATE,
    TAG_QUICKTIME_CREATION_DATE,
    TAG_QUICKTIME_MODEL,
    build_repair_prompt,
    build_system_prompt,
)
from photo_tagger.errors import VideoDecodeError, VideoSupportError
from photo_tagger.failures import classify_failure
from photo_tagger.metadata import read_image_context
from photo_tagger.models import GeneratedMetadata
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.types import AnalysisConfig
from photo_tagger.prompt_context import select_camera_fields, video_preface


pytest.importorskip("av")

_EXIFTOOL_MISSING = shutil.which("exiftool") is None
if _EXIFTOOL_MISSING and os.environ.get("PHOTO_TAGGER_REQUIRE_EXIFTOOL") == "1":
    msg = "PHOTO_TAGGER_REQUIRE_EXIFTOOL=1 but no exiftool binary is on PATH"
    raise RuntimeError(msg)
_needs_exiftool = pytest.mark.skipif(_EXIFTOOL_MISSING, reason="exiftool binary not on PATH")

VIDEOS = Path(__file__).parent / "data" / "video"
_NAMESPACE_INPUTS = {
    "base_prompt": "Describe.",
    "temperature": 0.2,
    "frequency_penalty": 0.0,
    "output_language": "English",
}


class _Recorder:
    """A model that answers every call alike and keeps what each call sent it."""

    def __init__(self) -> None:
        self.calls: list[list[ModelMessage]] = []

    def agent(self, media: str) -> Agent[None, GeneratedMetadata]:
        """Return an agent over this model, with the system prompt for *media*."""
        return Agent(  # type: ignore[return-value]
            FunctionModel(self._respond),
            output_type=GeneratedMetadata,  # type: ignore[arg-type]
            system_prompt=build_system_prompt("English", media),  # type: ignore[arg-type, ty:invalid-argument-type]
        )

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(messages)
        answer = {"title": "Harbor", "description": "Boats move.", "keywords": ["Boat"]}
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, answer)],
            usage=RequestUsage(input_tokens=100, output_tokens=20),
        )

    def parts(self, call: int = 0) -> tuple[str, str, list[BinaryContent]]:
        """Return the system prompt, the text of the user prompt, and its images, of one call."""
        request = self.calls[call][0]
        assert isinstance(request, ModelRequest)
        system = next(p.content for p in request.parts if isinstance(p, SystemPromptPart))
        user = next(p for p in request.parts if isinstance(p, UserPromptPart))
        assert isinstance(user.content, list)
        text = "".join(item for item in user.content if isinstance(item, str))
        images = [item for item in user.content if isinstance(item, BinaryContent)]
        return system, text, images


def _analyzer(recorder: _Recorder, **kwargs: object) -> Analyzer:
    return Analyzer(
        recorder.agent("photo"),
        AnalysisConfig(),
        video_agent_factory=lambda: recorder.agent("video"),
        **kwargs,  # type: ignore[arg-type, ty:invalid-argument-type]
    )


def _copy(name: str, folder: Path) -> Path:
    return Path(shutil.copy2(VIDEOS / name, folder / Path(name).name))


@_needs_exiftool
def test_a_video_reaches_its_agent_as_one_sheet_with_its_prompt(tmp_path: Path) -> None:
    """One image, the video system prompt, the preface, and the clip's camera, date, and GPS."""
    recorder = _Recorder()
    clip = _copy("context.mp4", tmp_path)

    with _analyzer(recorder) as analyzer:
        analysis = analyzer.analyze(clip)

    system, text, images = recorder.parts()
    assert len(images) == 1
    assert images[0].media_type == "image/jpeg"
    assert "single video" in system
    assert "single photograph" not in system
    assert text.startswith("The image is ")
    assert "iPhone 15 Pro" in text
    assert "2026:05:01 10:30:00+02:00" in text
    assert "52" in text
    assert "harbor" in text
    assert analysis.keywords == ["Boat"]
    assert analysis.frame_timestamps


@_needs_exiftool
def test_a_batch_of_photos_builds_no_video_agent(tmp_path: Path) -> None:
    """The second agent costs a client; a run with no video never makes it."""
    photo = tmp_path / "IMG.jpg"
    Image.new("RGB", (64, 48), "teal").save(photo)
    recorder = _Recorder()
    factory = Mock(side_effect=lambda: recorder.agent("video"))

    with Analyzer(recorder.agent("photo"), AnalysisConfig(), video_agent_factory=factory) as an:
        an.analyze(photo)

    factory.assert_not_called()
    system, _, _ = recorder.parts()
    assert "single photograph" in system


@_needs_exiftool
def test_a_video_answer_replays_from_the_cache_without_a_call(tmp_path: Path) -> None:
    """The sheet's hash keys the answer, in the video namespace of the same cache file."""
    recorder = _Recorder()
    clip = _copy("landscape.mp4", tmp_path)
    namespace = build_video_cache_namespace("m", **_NAMESPACE_INPUTS)  # type: ignore[arg-type, ty:invalid-argument-type]
    with InferenceCache(tmp_path / "cache.sqlite", model_name="photos") as cache:
        video_cache = cache.in_namespace(namespace)
        with _analyzer(recorder, cache=cache, video_cache=video_cache) as analyzer:
            first = analyzer.analyze(clip)
            second = analyzer.analyze(clip)

        assert len(recorder.calls) == 1
        assert (first.from_cache, second.from_cache) == (False, True)
        assert second.frame_timestamps == first.frame_timestamps
        assert cache.get(video_cache_key("x")) is None


@_needs_exiftool
def test_a_video_that_will_not_decode_fails_as_a_video_read(tmp_path: Path) -> None:
    """A half-copied clip fails in its own bucket, which the retry pass skips."""
    recorder = _Recorder()
    clip = _copy("truncated.mp4", tmp_path)

    with _analyzer(recorder) as analyzer, pytest.raises(VideoDecodeError) as raised:
        analyzer.analyze(clip)

    assert classify_failure(raised.value) == "video-read"
    assert recorder.calls == []


def test_an_analyzer_without_a_video_agent_refuses_a_video(tmp_path: Path) -> None:
    """A frontend that does not take videos yet says so rather than use the photo prompt."""
    recorder = _Recorder()
    with Analyzer(recorder.agent("photo"), AnalysisConfig()) as analyzer:
        with pytest.raises(VideoSupportError):
            analyzer.analyze(tmp_path / "clip.mp4")
        assert recorder.calls == []


@_needs_exiftool
def test_a_videos_own_keywords_count_as_existing_ones() -> None:
    """QuickTime:Keywords is read with the other keyword tags, so --skip-tagged sees it."""
    context = read_image_context(VIDEOS / "context.mp4")

    assert "harbor" in context.existing_keywords.subject
    assert context.gps_position is not None
    assert context.content_hash is None


def test_the_video_prompts_name_a_video_and_the_photo_ones_do_not_change() -> None:
    """The photo wording is what every cached photo answer was made with."""
    photo = build_system_prompt("English")
    video = build_system_prompt("English", "video")

    assert photo.startswith("You generate structured metadata for a single photograph. Output")
    assert "contact sheet" not in photo
    assert "contact sheet" in video
    assert photo.split("\n", 1)[1] == video.split("\n", 1)[1]
    repair = build_repair_prompt(
        title="T",
        description="D",
        keywords=["K"],
        terms=["X"],
        media="video",
    )
    assert "this video" in repair
    assert "photo" not in repair


def test_the_video_namespace_ignores_the_photo_size_settings() -> None:
    """--jpeg-dimensions shapes a photo, not a sheet, so video answers outlive a change to it."""
    video = build_video_cache_namespace("m", **_NAMESPACE_INPUTS)  # type: ignore[arg-type, ty:invalid-argument-type]
    photo = build_cache_namespace(
        "m",
        jpeg_dimensions=640,
        jpeg_quality=80,
        **_NAMESPACE_INPUTS,  # type: ignore[arg-type, ty:invalid-argument-type]
    )

    assert video != photo
    assert video.startswith("m#")
    other_prompt = {**_NAMESPACE_INPUTS, "base_prompt": "Other."}
    assert build_video_cache_namespace("m", **other_prompt) != video  # type: ignore[arg-type, ty:invalid-argument-type]


def test_a_cache_view_shares_the_file_and_leaves_it_open(tmp_path: Path) -> None:
    """Answers in the view stay in its namespace, and closing the view keeps the file usable."""
    recorder = _Recorder()
    answer = recorder.agent("photo").run_sync("x").output
    with InferenceCache(tmp_path / "c.sqlite", model_name="photos") as cache:
        view = cache.in_namespace("videos")
        from photo_tagger.models import InferenceResult  # noqa: PLC0415 - one test needs it.

        result = InferenceResult(title=answer.title, description=answer.description, keywords=[])
        view.put("key", result)
        view.close()

        assert cache.get("key") is None
        assert cache.in_namespace("videos").get("key") is not None


@pytest.mark.parametrize(
    ("count", "seconds", "expected"),
    [
        (1, 2.4, "one frame from a video 2 seconds long"),
        (9, 125.0, "contact sheet of 9 frames from one video 2 min 05 s long"),
        (4, 3725.0, "1 h 02 min long"),
        (2, 0.2, "1 second long"),
    ],
)
def test_the_preface_says_what_the_sheet_shows(count: int, seconds: float, expected: str) -> None:
    """The order and the length are said in words, since the tiles carry no timestamps."""
    assert expected in video_preface(count, seconds)


def test_a_videos_camera_and_date_come_from_quicktime() -> None:
    """CreationDate keeps the local offset, so it wins over the UTC CreateDate."""
    camera = {
        TAG_QUICKTIME_MODEL: "iPhone 15 Pro",
        TAG_QUICKTIME_CREATE_DATE: "2026:05:01 08:30:00",
        TAG_QUICKTIME_CREATION_DATE: "2026:05:01 10:30:00+02:00",
    }

    assert select_camera_fields(camera) == ("iPhone 15 Pro", None, "2026:05:01 10:30:00+02:00")
    del camera[TAG_QUICKTIME_CREATION_DATE]
    assert select_camera_fields(camera)[2] == "2026:05:01 08:30:00"


def test_a_zero_date_is_no_capture_date() -> None:
    """FFmpeg writes 0000:00:00 into CreateDate; the prompt must not say the year 0."""
    unset = {TAG_QUICKTIME_CREATE_DATE: "0000:00:00 00:00:00"}
    later = {**unset, TAG_QUICKTIME_CREATION_DATE: "2024:05:01 10:00:00+02:00"}

    assert select_camera_fields(unset)[2] is None
    assert select_camera_fields(later)[2] == "2024:05:01 10:00:00+02:00"
