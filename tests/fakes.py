"""
Fakes for the seams the code offers, shared by the test files.

:func:`fake_agent` is a real pydantic-ai agent over a FunctionModel, for the agent factories the
pipeline and the window take. :class:`FakeExifTool` stands in for ExifTool behind the
:class:`~photo_tagger.metadata.exiftool_io.ExifToolLike` protocol. It answers each read with what
the real tool answered to the same read, as ``scripts/record_exiftool_fixtures.py`` recorded it, so
its values have the real shapes: a single keyword as a plain string, not a list.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from photo_tagger.models import GeneratedMetadata
from photo_tagger.vocabulary import Vocabulary


RECORDING = Path(__file__).parent / "data" / "exiftool" / "recorded.json"

# Every setting of AnalysisConfig that a user picks for a whole run, each at another value than its
# default. The settings pass through several bundles that all have defaults, so a bundle that
# forgets one runs on the built-in value and says nothing. Only a value that is not the default
# shows it. A test keeps this table complete.
ANALYSIS_SETTINGS: frozendict[str, Any] = frozendict(
    {
        "output_language": "German",
        "temperature": 0.25,
        "max_tokens": 1024,
        "timeout_seconds": 45.0,
        "frequency_penalty": 0.25,
        "jpeg_dimensions": 1000,
        "jpeg_quality": 71,
        "video_frames": 7,
        "video_sheet_size": 900,
        "video_layout": "frames",
        "retries": 4,
        "repair_language": True,
        "thinking": False,
        # Plurals stay apart, as they do in a German vocabulary.
        "vocabulary": Vocabulary.from_entries(["Osprey"], fold_plurals=False),
        "vocabulary_strict": True,
        "max_new_keywords": 9,
        "max_keyword_depth": 2,
    },
)


def recorded() -> dict[str, Any]:
    """Return the whole recording: the ExifTool version, and every scenario's calls."""
    data: dict[str, Any] = json.loads(RECORDING.read_text(encoding="utf-8"))
    return data


class FakeExifTool:
    """
    Replay the recorded answers of one scenario; refuse a read the recording does not hold.

    Writes are refused too: a test that writes uses the real tool or stubs the writer.
    """

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        """Answer from *calls*, each with the files, tags, and params it was asked."""
        self._calls = calls

    @classmethod
    def for_scenario(cls, name: str, folder: Path) -> tuple[Path, FakeExifTool]:
        """Lay out the scenario's files in *folder* (readers look for a sidecar on disk)."""
        scenario = recorded()["scenarios"][name]
        for file_name in scenario["files"]:
            (folder / file_name).write_bytes(b"")
        return folder / scenario["photo"], cls(scenario["calls"])

    def get_tags(
        self,
        files: list[str],
        tags: list[str] | None,
        params: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return what the real ExifTool answered to the same read, with these files' paths."""
        names = [Path(name).name for name in files]
        asked = (names, list(tags or []), list(params or []))
        for call in self._calls:
            if (call["files"], call["tags"], call["params"]) == asked:
                by_name = dict(zip(names, files, strict=True))
                return [
                    {**block, "SourceFile": by_name[block["SourceFile"]]}
                    for block in call["result"]
                ]
        msg = f"no recorded call for {asked}: run `uv run poe record-exiftool-fixtures`"
        raise AssertionError(msg)

    def get_metadata(self, files: list[str], params: list[str] | None = None) -> list[Any]:
        """Refuse: no reader asks for every tag, so nothing of the kind was recorded."""
        msg = f"FakeExifTool records no full read ({files}, {params})"
        raise AssertionError(msg)

    def set_tags(
        self,
        files: list[str],
        tags: dict[str, Any],
        params: list[str] | None = None,
    ) -> Any:  # noqa: ANN401 - mirrors pyexiftool's raw output.
        """Refuse: the fake replays reads only."""
        msg = f"FakeExifTool does not write ({files}, {tags}, {params})"
        raise AssertionError(msg)

    def execute(self, *params: str | bytes, raw_bytes: bool = False) -> Any:  # noqa: ANN401
        """Refuse: the fake replays reads only."""
        msg = f"FakeExifTool runs no command ({params}, raw_bytes={raw_bytes})"
        raise AssertionError(msg)


def fake_agent(
    title: str = "T",
    description: str = "D",
    keywords: tuple[str, ...] = ("Eagle",),
) -> Agent[None, GeneratedMetadata]:
    """
    Return a real pydantic-ai agent over a FunctionModel that always gives this answer.

    The whole call path runs (the prompt, the image part, the structured output, the usage), as it
    does against a server; only the model is replaced.
    """

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name
        answer = {"title": title, "description": description, "keywords": list(keywords)}
        return ModelResponse(
            parts=[ToolCallPart(tool, answer)],
            usage=RequestUsage(input_tokens=100, output_tokens=20),
        )

    return Agent(FunctionModel(respond), output_type=GeneratedMetadata)  # type: ignore[arg-type]


def fake_agent_factory(**answer: Any) -> Callable[..., Agent[None, GeneratedMetadata]]:  # noqa: ANN401
    """Return an agent factory, shaped like create_agent, that builds :func:`fake_agent`."""

    def build(*_args: object, **_kwargs: object) -> Agent[None, GeneratedMetadata]:
        return fake_agent(**answer)

    return build
