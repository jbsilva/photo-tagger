"""Tests for analyze_photo and the Analyzer: what reaches the model, and with which settings."""

from dataclasses import fields, replace
from typing import Any, cast
from unittest.mock import MagicMock, patch
lazy from pathlib import Path

import pytest
from fakes import ANALYSIS_SETTINGS
from pipeline_helpers import _FAKE_AGENT, _DictCache

from photo_tagger.cache import content_cache_key, open_memory_cache
from photo_tagger.metadata import ImageContext
from photo_tagger.models import InferenceResult
from photo_tagger.pipeline import (
    AnalysisCallbacks,
    AnalysisConfig,
    ProcessingOptions,
    analyze_photo,
)
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.settings import (
    InferenceSettings,
    OutputSettings,
    VideoScanSettings,
    VideoSettings,
    to_processing_options,
)
from photo_tagger.vocabulary import Vocabulary


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


def test_analyzer_answers_a_raw_from_its_stand_in(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The RAW is shown the JPEG's pixels and keyed by them, so it replays the JPEG's answer."""
    raw, jpeg = tmp_path / "IMG_1.NEF", tmp_path / "IMG_1.JPG"
    raw.write_text("raw bytes")
    jpeg.write_text("jpeg")
    analyzer = Analyzer(
        _FAKE_AGENT,
        ProcessingOptions().analysis_config(""),
        cache=open_memory_cache(),
        stand_ins={raw: jpeg},
        owned=True,
    )

    with (
        patch("photo_tagger.pipeline.pixels.read_content_hash", return_value=None),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent") as prepare,
        analyzer,
    ):
        analyzer.analyze(jpeg)
        replayed = analyzer.analyze(raw)

    assert patched_pipeline["analyze"].call_count == 1
    assert replayed.from_cache is True
    assert [call.args[0] for call in prepare.call_args_list] == [jpeg]


_HASHED = ImageContext(content_hash="pixels")
_FRESH = InferenceResult(title="Fresh", description="D.", keywords=["New"])
_STALE = InferenceResult(title="Stale", description="D.", keywords=["Old"])


def _analyze(
    tmp_path: Path,
    config: AnalysisConfig,
    *,
    cache: _DictCache | None = None,
    callbacks: AnalysisCallbacks | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run analyze_photo with every I/O stubbed; return the analysis and the model's arguments."""
    seen: dict[str, Any] = {}

    def fake_model(**kwargs: Any) -> InferenceResult:  # noqa: ANN401
        seen.update(kwargs)
        return _FRESH

    with (
        patch("photo_tagger.pipeline.analysis.read_image_context", return_value=_HASHED) as read,
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=fake_model),
    ):
        analysis = analyze_photo(
            tmp_path / "a.jpg",
            _FAKE_AGENT,
            config,
            cache=cast("Any", cache),
            callbacks=callbacks,
        )
    seen["include_content_hash"] = read.call_args.kwargs["include_content_hash"]
    return analysis, seen


def test_analyze_photo_refresh_skips_the_cached_answer_but_stores_the_new_one(
    tmp_path: Path,
) -> None:
    """The GUI's refresh replaces a bad cached answer instead of replaying it."""
    cache = _DictCache()
    key = content_cache_key(tmp_path / "a.jpg", "pixels")
    assert key is not None
    cache.store[key] = _STALE

    analysis, seen = _analyze(tmp_path, AnalysisConfig(bypass_cache_read=True), cache=cache)

    assert seen["user_prompt"]
    assert analysis.inference == _FRESH
    assert not analysis.from_cache
    assert cache.store[key] == _FRESH


def test_analyze_photo_with_a_one_off_hint_leaves_the_cache_alone(tmp_path: Path) -> None:
    """A per-photo hint neither replays nor overwrites the answer cached without it."""
    cache = _DictCache()
    key = content_cache_key(tmp_path / "a.jpg", "pixels")
    assert key is not None
    cache.store[key] = _STALE

    analysis, seen = _analyze(tmp_path, AnalysisConfig(bypass_cache_all=True), cache=cache)

    assert analysis.inference == _FRESH
    assert cache.store == {key: _STALE}
    # No cache key is needed, so the read skips the content hash.
    assert seen["include_content_hash"] is False


def test_analyze_photo_puts_the_hint_before_the_vocabulary(tmp_path: Path) -> None:
    """A hint rebuilds the prompt from the raw one, so the hint comes before the vocabulary."""
    vocabulary = Vocabulary.from_entries(["Osprey"])
    config = AnalysisConfig(
        user_prompt="Already built.",
        raw_user_prompt="Describe.",
        hint="Shot at dawn",
        vocabulary=vocabulary,
    )

    _analysis, seen = _analyze(tmp_path, config)

    prompt = seen["user_prompt"]
    assert "Already built." not in prompt
    assert prompt.index("Describe.") < prompt.index("Shot at dawn") < prompt.index("Osprey")


def test_analyze_photo_without_a_hint_uses_the_built_prompt(tmp_path: Path) -> None:
    """The raw prompt only matters when a hint has to be slotted in."""
    config = AnalysisConfig(user_prompt="Already built.", raw_user_prompt="Describe.")

    _analysis, seen = _analyze(tmp_path, config)

    assert "Already built." in seen["user_prompt"]
    assert "Describe." not in seen["user_prompt"]


def test_analyze_photo_hands_over_the_context_before_the_model_runs(tmp_path: Path) -> None:
    """The caller gets the read context even when the model call fails afterwards."""
    received: list[ImageContext] = []

    with (
        patch("photo_tagger.pipeline.analysis.read_image_context", return_value=_HASHED),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        patch(
            "photo_tagger.pipeline.answers.analyze_image_with_ai",
            side_effect=TimeoutError("slow"),
        ),
        pytest.raises(TimeoutError),
    ):
        analyze_photo(
            tmp_path / "a.jpg",
            _FAKE_AGENT,
            AnalysisConfig(),
            callbacks=AnalysisCallbacks(on_context=received.append),
        )

    assert received == [_HASHED]


def test_the_table_of_analysis_settings_is_complete() -> None:
    """The tests that follow each setting through the bundles are as good as this table."""
    # The prompt, which each frontend builds itself, what follows from the copyright templates,
    # and what one photo asks for.
    not_settings = {
        "user_prompt",
        "raw_user_prompt",
        "field_tags",
        "hint",
        "bypass_cache_read",
        "bypass_cache_all",
    }
    defaults = {spec.name: spec.default for spec in fields(AnalysisConfig)}

    assert ANALYSIS_SETTINGS.keys() == defaults.keys() - not_settings
    assert [name for name, value in ANALYSIS_SETTINGS.items() if value == defaults[name]] == []


def test_every_analysis_setting_of_a_cli_run_reaches_the_analysis() -> None:
    """Every analysis setting comes from the settings groups, and the prompt from the caller."""
    sheet = {spec.name for spec in fields(VideoSettings)} - {
        spec.name for spec in fields(VideoScanSettings)
    }
    options = to_processing_options(
        OutputSettings(
            vocabulary_strict=ANALYSIS_SETTINGS["vocabulary_strict"],
            max_keywords=ANALYSIS_SETTINGS["max_new_keywords"],
            max_keyword_depth=ANALYSIS_SETTINGS["max_keyword_depth"],
        ),
        # By the names of the groups, so a new one fails here until the options take it. The hint
        # is part of the prompt, and what a scan takes is no analysis setting.
        InferenceSettings(
            **{
                spec.name: ANALYSIS_SETTINGS[spec.name]
                for spec in fields(InferenceSettings)
                if spec.name != "hint"
            },
        ),
        vocabulary=ANALYSIS_SETTINGS["vocabulary"],
        retries=ANALYSIS_SETTINGS["retries"],
        video=VideoSettings(
            **{name: ANALYSIS_SETTINGS[name] for name in sheet},
        ),
    )

    config = options.analysis_config("Describe it.")

    assert config == AnalysisConfig(user_prompt="Describe it.", **ANALYSIS_SETTINGS)


def test_an_owned_analyzer_closes_its_cache_once() -> None:
    """The GUI's run owns its cache: the analyzer closes it, and a second close does nothing."""
    cache = MagicMock()
    with (
        patch("photo_tagger.pipeline.analyzer.close_on_current_loop") as close_client,
        patch("photo_tagger.pipeline.analyzer.close_thread_loop") as close_loop,
    ):
        with Analyzer(_FAKE_AGENT, ProcessingOptions().analysis_config(""), owned=True) as analyzer:
            analyzer.cache = cache
        analyzer.close()
    cache.close.assert_called_once_with()
    close_client.assert_called_once()
    close_loop.assert_called_once_with()


def test_a_shared_analyzer_leaves_the_cache_and_agent_open() -> None:
    """The CLI keeps both across a watch's batches, so a batch's analyzer must not close them."""
    cache = MagicMock()
    with patch("photo_tagger.pipeline.analyzer.close_thread_loop") as close_loop:
        Analyzer(_FAKE_AGENT, ProcessingOptions().analysis_config(""), cache=cache).close()
    cache.close.assert_not_called()
    close_loop.assert_not_called()


def test_a_photo_s_own_config_replaces_the_run_s_for_that_photo(tmp_path: Path) -> None:
    """The GUI sends a hinted photo's settings this way; the next photo gets the run's again."""
    run_config = ProcessingOptions().analysis_config("run")
    hinted = replace(run_config, hint="a heron")
    analyzer = Analyzer(_FAKE_AGENT, run_config)
    with patch("photo_tagger.pipeline.analyzer.analyze_photo") as analyze:
        analyzer.analyze(tmp_path / "a.jpg", config=hinted)
        analyzer.analyze(tmp_path / "b.jpg")
    assert [call.args[2] for call in analyze.call_args_list] == [hinted, run_config]
