"""Helpers the pipeline test files share: a minimal batch context, and stand-ins for its parts."""

import contextlib
from typing import Any, cast
from unittest.mock import patch
lazy from collections.abc import Generator
lazy from pathlib import Path

from pydantic_ai import Agent

from photo_tagger.errors import BatchError
from photo_tagger.models import GeneratedMetadata, InferenceResult
from photo_tagger.pipeline import ImageOutcome, ProcessingOptions, run_batch
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.context import BatchContext, UsageAccumulator
from photo_tagger.pipeline.photo import _process_photo
from photo_tagger.vocabulary.sessions import SessionPlan


# Pipeline tests patch every IO call, so the agent value never gets touched.
_FAKE_AGENT = cast("Agent[None, GeneratedMetadata]", object())


def _ctx(
    *,
    options: ProcessingOptions | None = None,
    cache: object | None = None,
    usage: UsageAccumulator | None = None,
) -> BatchContext:
    """Build a minimal BatchContext for unit tests."""
    options = options or ProcessingOptions()
    return BatchContext(
        analyzer=Analyzer(_FAKE_AGENT, options.analysis_config(""), cache=cache),  # type: ignore[arg-type, ty:invalid-argument-type]
        options=options,
        usage=usage or UsageAccumulator(),
    )


# The batch modules that open an ExifTool helper of their own.
_HELPER_MODULES = ("batch", "passes", "photo", "sessions")


@contextlib.contextmanager
def _patch_helpers(fake: object) -> Generator[None]:
    """Stand *fake* in for managed_helper in every batch module that opens a helper."""
    with contextlib.ExitStack() as stack:
        for name in _HELPER_MODULES:
            stack.enter_context(patch(f"photo_tagger.pipeline.{name}.managed_helper", fake))
        yield


def _outcomes_of_a_batch(images: list[Path], process: Any, **kwargs: Any) -> list[ImageOutcome]:  # noqa: ANN401
    """Run a batch over *images*, whatever it comes to, and return the outcomes it reported."""
    for image in images:
        image.write_text("x")
    outcomes: list[ImageOutcome] = []
    with (
        patch("photo_tagger.pipeline.photo._process_photo", side_effect=process),
        contextlib.suppress(BatchError),
    ):
        run_batch(
            images,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(),
            on_image_result=outcomes.append,
            **kwargs,
        )
    return outcomes


class _DictCache:
    """A dict-backed stand-in for InferenceCache used by the stampede tests."""

    def __init__(self) -> None:
        self.store: dict[str, InferenceResult] = {}

    def get(self, key: str) -> InferenceResult | None:
        return self.store.get(key)

    def put(self, key: str, result: InferenceResult, **_kw: object) -> None:
        self.store[key] = result


# The pipeline's own _process_photo, kept aside so tests can patch the name while still running
# the real thing underneath (session tests need the analyze/write split, not a stub).
_real_process_photo = _process_photo


def _session_plan(files: list[Path]) -> SessionPlan:
    """Put every file in one session, as plan_sessions would for a single shoot."""
    return SessionPlan(sessions=[list(files)], index_of=dict.fromkeys(files, 0))


_MIXED_SCRIPT_RESULT = InferenceResult(
    title="Decorated陶笛 with Geometric Pattern",
    description="A陶笛 with a geometric pattern rests on a plain white surface.",
    keywords=["陶笛<Wind Instrument", "Geometric Pattern"],
)


# One first answer plus one repair: the whole point of the option is that it is exactly two.
_WITH_REPAIR = 2


_REPAIRED_RESULT = InferenceResult(
    title="Decorated Ocarina with Geometric Pattern",
    description="An ocarina with a geometric pattern rests on a plain white surface.",
    keywords=["Ocarina<Wind Instrument", "Geometric Pattern"],
    input_tokens=7,
    output_tokens=3,
    total_tokens=10,
    seconds=0.2,
)


def _pair(tmp_path: Path) -> tuple[Path, Path]:
    """Make a RAW and a JPEG of one name, of different sizes so they are no copies."""
    raw, jpeg = tmp_path / "IMG_1.NEF", tmp_path / "IMG_1.JPG"
    raw.write_text("raw bytes")
    jpeg.write_text("jpeg")
    return raw, jpeg
