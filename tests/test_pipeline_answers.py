"""Tests for how a photo gets its answer: the cache, the wait for a copy, and the repair."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch
lazy from pathlib import Path

import pytest
from pipeline_helpers import (
    _FAKE_AGENT,
    _MIXED_SCRIPT_RESULT,
    _REPAIRED_RESULT,
    _WITH_REPAIR,
    _ctx,
    _DictCache,
    _pair,
)
from pydantic_ai import BinaryContent

from photo_tagger.ai import _attach_partial_usage
from photo_tagger.cache import open_memory_cache
from photo_tagger.metadata import ImageContext
from photo_tagger.models import InferenceResult
from photo_tagger.pipeline import AnalysisCallbacks, ProcessingOptions, run_batch
from photo_tagger.pipeline.analyzer import Analyzer
from photo_tagger.pipeline.answers import AnswerRequest, CacheSlot, resolve_answer
from photo_tagger.pipeline.context import BatchContext, PhotoRecord, UsageAccumulator
from photo_tagger.pipeline.pairs import EarlierPhotos
from photo_tagger.pipeline.photo import _process_photo, execute_process
from photo_tagger.pipeline.pixels import PhotoPixels
from photo_tagger.vocabulary import Vocabulary


pytestmark = pytest.mark.usefixtures("_no_real_exiftool")


def test_run_model_folds_partial_usage_when_the_call_fails(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Tokens burned by attempts that ultimately failed still land in the batch's usage totals.

    Regression test: _run_model only called ctx.usage.add() on success, so a run that raised after
    billing several internally-retried attempts silently lost that cost from the summary.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    usage = UsageAccumulator()

    def boom(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        exc = ValueError("model returned invalid structured output")
        _attach_partial_usage(
            exc,
            SimpleNamespace(input_tokens=50, output_tokens=10, total_tokens=60),  # type: ignore[arg-type, ty:invalid-argument-type]
        )
        raise exc

    patched_pipeline["analyze"].side_effect = boom
    ok = execute_process(image, _ctx(usage=usage), index="1/1")

    expected_input = 50
    expected_output = 10
    expected_total = 60
    assert ok is False
    assert usage.input_tokens == expected_input
    assert usage.output_tokens == expected_output
    assert usage.total_tokens == expected_total
    assert usage.inference_calls == 0  # not a completed, usable call


class _InflightTable(dict[str, threading.Event]):
    """An in-flight table that says when *followers* workers each found a leader to wait for."""

    def __init__(self, followers: int) -> None:
        super().__init__()
        self._followers = followers
        self.all_wait = threading.Event()

    def get(self, key: object, default: Any = None, /) -> Any:  # noqa: ANN401 - as dict.get
        leader = super().get(key, default)
        if leader is not None:
            self._followers -= 1
            if self._followers == 0:
                self.all_wait.set()
        return leader


def _resolve_for_ctx(
    path: Path,
    ctx: BatchContext,
    *,
    contextual_prompt: str,
    content_key: str,
) -> tuple[InferenceResult, bool]:
    assert ctx.analyzer.cache is not None
    request = AnswerRequest(
        source=PhotoPixels(path, None, ctx.analyzer.config),
        agent=ctx.analyzer.agent,
        config=ctx.analyzer.config,
        prompt=contextual_prompt,
        callbacks=AnalysisCallbacks(
            on_inference=ctx.usage.add,
            on_failed_usage=ctx.usage.add_failed_usage,
            on_cache_hit=ctx.usage.add_cache_hit,
            on_repair=ctx.usage.add_repair,
        ),
    )
    resolution = resolve_answer(
        request,
        CacheSlot(ctx.analyzer.cache, content_key),
        (ctx.analyzer.inflight, ctx.analyzer.inflight_lock),
    )
    return resolution.inference, resolution.from_cache


def test_resolve_inference_coordinates_duplicate_content(tmp_path: Path) -> None:
    """
    Concurrent misses on the same content key share one model call.

    Regression test: two workers with identical pixels (burst duplicates, one image in two folders)
    used to both miss the cache and each pay a full inference; only the last put mattered. The first
    worker now leads, the second waits and replays the cache. The leader is held until the follower
    waits for it, so this exercises the real wait-then-replay path rather than a lucky plain cache
    hit.
    """
    calls = {"n": 0}
    leader_started = threading.Event()
    release_leader = threading.Event()

    def slow_analyze(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls["n"] += 1
        leader_started.set()
        release_leader.wait(timeout=5.0)
        return InferenceResult(title="T", description="D", keywords=["K"])

    ctx = _ctx(cache=_DictCache())
    ctx.analyzer.inflight = inflight = _InflightTable(followers=1)
    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=slow_analyze),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        leader = pool.submit(
            _resolve_for_ctx,
            tmp_path / "a.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        assert leader_started.wait(timeout=5.0)
        follower = pool.submit(
            _resolve_for_ctx,
            tmp_path / "b.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        assert inflight.all_wait.wait(timeout=5.0)
        release_leader.set()
        leader_result, leader_from_cache = leader.result(timeout=10.0)
        follower_result, follower_from_cache = follower.result(timeout=10.0)

    assert calls["n"] == 1  # one model call for two photos
    assert leader_from_cache is False
    assert follower_from_cache is True
    assert follower_result.title == leader_result.title == "T"
    assert ctx.usage.cache_hits == 1
    assert ctx.analyzer.inflight == {}  # the coordination entry was cleaned up


def test_resolve_inference_follower_falls_back_when_leader_fails(tmp_path: Path) -> None:
    """A waiting follower takes the lead and pays the call when the leader's inference raises."""
    calls = {"n": 0}
    leader_started = threading.Event()
    release_leader = threading.Event()

    def flaky_analyze(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls["n"] += 1
        if calls["n"] == 1:
            leader_started.set()
            release_leader.wait(timeout=5.0)
            msg = "model exploded"
            raise RuntimeError(msg)
        return InferenceResult(title="Recovered", description="D", keywords=[])

    cache = _DictCache()
    ctx = _ctx(cache=cache)
    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=flaky_analyze),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        leader = pool.submit(
            _resolve_for_ctx,
            tmp_path / "a.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        assert leader_started.wait(timeout=5.0)
        follower = pool.submit(
            _resolve_for_ctx,
            tmp_path / "b.cr3",
            ctx,
            contextual_prompt="p",
            content_key="same-pixels",
        )
        release_leader.set()
        assert isinstance(leader.exception(timeout=10.0), RuntimeError)
        follower_result, follower_from_cache = follower.result(timeout=10.0)

    assert calls["n"] == 2  # noqa: PLR2004 - leader failed, follower paid its own call
    assert follower_from_cache is False
    assert follower_result.title == "Recovered"
    assert ctx.analyzer.inflight == {}
    # Cached like a leader's answer, so the next photo with these pixels does not pay again.
    assert cache.store["same-pixels"].title == "Recovered"


def test_one_waiter_takes_over_from_a_failed_leader(tmp_path: Path) -> None:
    """When the leader fails, one waiter calls the model and the others replay its answer."""
    calls = {"n": 0}
    calls_lock = threading.Lock()
    leader_started = threading.Event()
    release_leader = threading.Event()

    def flaky_analyze(**_kwargs: Any) -> InferenceResult:  # noqa: ANN401
        with calls_lock:
            calls["n"] += 1
            first = calls["n"] == 1
        if first:
            leader_started.set()
            release_leader.wait(timeout=5.0)
            msg = "rate limited"
            raise RuntimeError(msg)
        time.sleep(0.2)  # a real call is slow: the other waiters wake while this one runs
        return InferenceResult(title="Recovered", description="D", keywords=[])

    ctx = _ctx(cache=_DictCache())
    ctx.analyzer.inflight = inflight = _InflightTable(followers=3)
    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=flaky_analyze),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        leader = pool.submit(
            _resolve_for_ctx,
            tmp_path / "a.cr3",
            ctx,
            contextual_prompt="p",
            content_key="px",
        )
        assert leader_started.wait(timeout=5.0)
        waiters = [
            pool.submit(
                _resolve_for_ctx,
                tmp_path / f"{n}.cr3",
                ctx,
                contextual_prompt="p",
                content_key="px",
            )
            for n in range(3)
        ]
        assert inflight.all_wait.wait(timeout=5.0)
        release_leader.set()
        assert isinstance(leader.exception(timeout=10.0), RuntimeError)
        results = [waiter.result(timeout=10.0) for waiter in waiters]

    assert calls["n"] == 2  # noqa: PLR2004 - the failed leader and one new leader
    assert sorted(from_cache for _, from_cache in results) == [False, True, True]
    assert {result.title for result, _ in results} == {"Recovered"}
    assert ctx.analyzer.inflight == {}


def test_a_waiter_pays_its_own_call_when_the_leader_hangs(tmp_path: Path) -> None:
    """A leader still busy past the wait bound does not hold its waiters forever."""
    cache = _DictCache()
    ctx = _ctx(cache=cache)
    hung = threading.Event()
    ctx.analyzer.inflight["px"] = hung  # a leader that never finishes
    answer = InferenceResult(title="Own", description="D", keywords=[])
    with (
        patch("photo_tagger.pipeline.answers._leader_wait_seconds", return_value=0.01),
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", return_value=answer),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
    ):
        result, from_cache = _resolve_for_ctx(
            tmp_path / "b.cr3",
            ctx,
            contextual_prompt="p",
            content_key="px",
        )

    assert (result.title, from_cache) == ("Own", False)
    assert cache.store["px"].title == "Own"
    assert ctx.analyzer.inflight == {"px": hung}  # the leader's entry is still its own


def test_process_photo_skips_ai_call_on_cache_hit(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A cache hit reuses the stored InferenceResult and never calls analyze_image_with_ai."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    cached = InferenceResult(
        title="Cached Title",
        description="Cached description.",
        keywords=["Cached"],
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        seconds=2.5,
    )

    class _StubCache:
        def __init__(self) -> None:
            self.put_calls = 0

        def get(self, _key: str) -> InferenceResult:
            return cached

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            self.put_calls += 1

    cache = _StubCache()
    options = ProcessingOptions()

    assert _process_photo(image, _ctx(options=options, cache=cache)) is True

    # The AI call must have been skipped entirely.
    patched_pipeline["analyze"].assert_not_called()
    # And the write call must have used the cached title.
    write_kwargs = patched_pipeline["write"].call_args.kwargs
    assert write_kwargs["title"] == "Cached Title"
    # Cache hits do not re-store the entry.
    assert cache.put_calls == 0


def test_process_photo_writes_to_cache_on_miss(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A cache miss runs the AI call and persists the result via cache.put."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _StubCache:
        def __init__(self) -> None:
            self.put_calls: list[Any] = []

        def get(self, _key: str) -> None:
            return None

        def put(self, key: str, result: InferenceResult, **_kw: object) -> None:
            self.put_calls.append((key, result))

    cache = _StubCache()
    _process_photo(image, _ctx(cache=cache))

    patched_pipeline["analyze"].assert_called_once()
    assert len(cache.put_calls) == 1
    _, stored = cache.put_calls[0]
    assert stored.title == "Title"


def test_process_photo_keys_cache_on_content_hash(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """When exiftool supplies an image-data hash, that is the cache key, not the file hash."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _StubCache:
        def __init__(self) -> None:
            self.put_keys: list[str] = []

        def get(self, _key: str) -> None:
            return None

        def put(self, key: str, _result: InferenceResult, **_kw: object) -> None:
            self.put_keys.append(key)

    cache = _StubCache()
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(content_hash="img-data-hash"),
    ):
        assert _process_photo(image, _ctx(cache=cache)) is True

    assert cache.put_keys == ["img-data-hash"]


def test_process_photo_cache_hit_survives_metadata_write(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A stable image-data hash lets a second embed run hit the cache and skip the model."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    store: dict[str, InferenceResult] = {}

    class _DictCache:
        def get(self, key: str) -> InferenceResult | None:
            return store.get(key)

        def put(self, key: str, result: InferenceResult, **_kw: object) -> None:
            store[key] = result

    options = ProcessingOptions(sidecar_mode="none")
    # Both runs see the same image-data hash even though embedding changed the file bytes.
    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(content_hash="stable-hash"),
    ):
        assert _process_photo(image, _ctx(options=options, cache=_DictCache())) is True
        assert _process_photo(image, _ctx(options=options, cache=_DictCache())) is True

    # The model ran only on the first pass; the second was a cache hit on the same content hash.
    patched_pipeline["analyze"].assert_called_once()


def test_process_photo_reads_content_hash_only_when_caching(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """ImageDataHash is requested only when a cache is configured, to avoid wasted hashing."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _StubCache:
        def get(self, _key: str) -> None:
            return None

        def put(self, *_a: Any, **_kw: Any) -> None:  # noqa: ANN401
            return None

    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(),
    ) as read_ctx:
        _process_photo(image, _ctx(cache=_StubCache()))
        assert read_ctx.call_args.kwargs["include_content_hash"] is True

    with patch(
        "photo_tagger.pipeline.analysis.read_image_context",
        return_value=ImageContext(),
    ) as read_ctx:
        _process_photo(image, _ctx())
        assert read_ctx.call_args.kwargs["include_content_hash"] is False


def test_process_photo_survives_cache_get_raising(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A broken cache.get is treated as a miss; the photo still gets written."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _ExplodingCache:
        def __init__(self) -> None:
            self.put_calls = 0

        def get(self, _key: str) -> None:
            msg = "database is locked"
            raise RuntimeError(msg)

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            self.put_calls += 1

    cache = _ExplodingCache()
    ok = _process_photo(image, _ctx(cache=cache))

    assert ok is True
    patched_pipeline["analyze"].assert_called_once()
    # The hash succeeded, get raised, put is still attempted with the fresh result.
    assert cache.put_calls == 1


def test_process_photo_survives_cache_put_raising(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A broken cache.put is logged and swallowed; the photo still succeeds."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _PutExploder:
        def get(self, _key: str) -> None:
            return None

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            msg = "disk full"
            raise OSError(msg)

    ok = _process_photo(image, _ctx(cache=_PutExploder()))

    assert ok is True
    patched_pipeline["write"].assert_called_once()


@pytest.mark.usefixtures("patched_pipeline")
def test_process_photo_survives_hash_failure(tmp_path: Path) -> None:
    """A broken hash_image_file is treated as a cache miss with no put attempt."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    class _HashFailCache:
        def __init__(self) -> None:
            self.put_calls = 0

        def get(self, _key: str) -> None:
            return None

        def put(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            self.put_calls += 1

    cache = _HashFailCache()
    with patch("photo_tagger.cache.hash_image_file", side_effect=OSError("broken")):
        ok = _process_photo(image, _ctx(cache=cache))

    assert ok is True
    # hash failed -> cache_key is None -> put must be skipped.
    assert cache.put_calls == 0


def test_repair_is_off_by_default(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A mixed-script answer costs one call and is written as it came unless repair is asked for."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = _MIXED_SCRIPT_RESULT

    assert _process_photo(image, _ctx()) is True

    assert patched_pipeline["analyze"].call_count == 1


def test_repair_costs_nothing_on_a_clean_answer(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """Turning the option on must not put a second call on every photo in the batch."""
    image = tmp_path / "img.cr3"
    image.write_text("x")

    assert _process_photo(image, _ctx(options=ProcessingOptions(repair_language=True))) is True

    assert patched_pipeline["analyze"].call_count == 1


def test_repair_asks_the_model_again_with_the_same_image(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
    stub_image_bytes: BinaryContent,
) -> None:
    """The follow-up quotes the previous answer, names the terms, and carries the photo."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _REPAIRED_RESULT]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    assert _process_photo(image, ctx, record=scratch) is True

    repair_call = patched_pipeline["analyze"].call_args_list[1].kwargs
    assert repair_call["image_bytes"] is stub_image_bytes
    assert "陶笛" in repair_call["user_prompt"]
    assert _MIXED_SCRIPT_RESULT.title in repair_call["user_prompt"]
    assert "English" in repair_call["user_prompt"]
    # The repaired text is what lands on the file, and the flag is gone with it.
    assert patched_pipeline["write"].call_args.kwargs["title"] == _REPAIRED_RESULT.title
    assert scratch.foreign_terms == []
    assert ctx.usage.flagged_for_review == set()


def test_repair_rewrites_the_prompt_in_the_chosen_language(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """The follow-up asks for --output-language, not for English."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _REPAIRED_RESULT]
    options = ProcessingOptions(repair_language=True, output_language="Brazilian Portuguese")

    _process_photo(image, _ctx(options=options))

    assert "Brazilian Portuguese" in patched_pipeline["analyze"].call_args.kwargs["user_prompt"]


def test_repair_reports_what_both_calls_cost(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A repaired photo's row must not understate its spend by hiding the first call."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    first = InferenceResult(
        title=_MIXED_SCRIPT_RESULT.title,
        description=_MIXED_SCRIPT_RESULT.description,
        keywords=list(_MIXED_SCRIPT_RESULT.keywords),
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        seconds=0.1,
    )
    patched_pipeline["analyze"].side_effect = [first, _REPAIRED_RESULT]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    _process_photo(image, ctx, record=scratch)

    merged = scratch.inference
    assert merged is not None
    assert merged.total_tokens == first.total_tokens + _REPAIRED_RESULT.total_tokens
    assert merged.seconds == pytest.approx(0.3)
    # Both calls were counted once each on the batch, not folded into one.
    assert ctx.usage.inference_calls == _WITH_REPAIR
    assert ctx.usage.language_repairs == 1


def test_a_repair_that_fails_keeps_the_original_answer(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A photo tagged imperfectly beats a photo not tagged, so the follow-up may fail quietly."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, RuntimeError("boom")]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    assert _process_photo(image, ctx, record=scratch) is True

    assert patched_pipeline["write"].call_args.kwargs["title"] == _MIXED_SCRIPT_RESULT.title
    # Still flagged: nothing was fixed, so the photo is still one to go back to.
    assert scratch.foreign_terms == ["陶笛"]
    assert ctx.usage.language_repairs == 0


def test_a_repair_that_does_not_help_leaves_the_photo_flagged(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A model that answers in two scripts twice gets no third try; the flag does the rest."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _MIXED_SCRIPT_RESULT]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    _process_photo(image, ctx, record=scratch)

    assert patched_pipeline["analyze"].call_count == _WITH_REPAIR
    assert scratch.foreign_terms == ["陶笛"]


def test_a_repair_that_mixes_scripts_again_keeps_the_original_text(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    The photo keeps the answer it was flagged on, and its row counts both calls.

    A second answer that mixes scripts too is no better, and replacing the flagged text with a
    different, also flagged one would leave the person reviewing something the check never saw.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    mixed_again = replace(
        _REPAIRED_RESULT,
        title="Painted陶器 Ocarina",
        description="A painted ocarina.",
    )
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, mixed_again]
    ctx = _ctx(options=ProcessingOptions(repair_language=True))
    scratch = PhotoRecord()

    _process_photo(image, ctx, record=scratch)

    inference = scratch.inference
    assert inference is not None
    assert inference.title == _MIXED_SCRIPT_RESULT.title
    assert inference.total_tokens == _MIXED_SCRIPT_RESULT.total_tokens + mixed_again.total_tokens


def test_a_repair_that_came_back_mixed_is_not_paid_for_again_on_a_rerun(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    A photo that shows foreign text (a sign) comes back mixed every time it is asked again.

    The original stays cached, so each rerun with --repair-language paid the repair once more.
    """
    from photo_tagger.cache import InferenceCache  # noqa: PLC0415

    image = tmp_path / "img.cr3"
    image.write_text("x")
    mixed_again = replace(_REPAIRED_RESULT, title="Painted陶器 Ocarina")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, mixed_again]
    options = ProcessingOptions(repair_language=True)
    with (
        InferenceCache(tmp_path / "cache.sqlite", model_name="m") as cache,
        patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"),
    ):
        _process_photo(image, _ctx(options=options, cache=cache))
        assert cache.repair_tried("key") is True
        rerun = PhotoRecord()
        _process_photo(image, _ctx(options=options, cache=cache), record=rerun)

    # The model call and its one repair; the rerun replays the cache with no call at all.
    assert patched_pipeline["analyze"].call_count == _WITH_REPAIR
    assert rerun.from_cache is True
    assert rerun.inference is not None
    assert rerun.inference.title == _MIXED_SCRIPT_RESULT.title


def _mixed_cache() -> tuple[Any, dict[str, InferenceResult]]:
    """Return a cache already holding a mixed-script answer under "key", and its store."""
    stored: dict[str, InferenceResult] = {"key": _MIXED_SCRIPT_RESULT}
    cache = cast(
        "Any",
        SimpleNamespace(
            get=stored.get,
            put=lambda key, result, **_kw: stored.__setitem__(key, result),
        ),
    )
    return cache, stored


def test_a_cached_mixed_answer_is_repaired_when_the_setting_is_on(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """An answer cached before --repair-language was turned on is fixed, and the fix is stored."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_REPAIRED_RESULT]
    cache, stored = _mixed_cache()
    ctx = _ctx(options=ProcessingOptions(repair_language=True), cache=cache)
    scratch = PhotoRecord()

    with patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"):
        _process_photo(image, ctx, record=scratch)

    assert patched_pipeline["analyze"].call_count == 1
    assert stored["key"].title == _REPAIRED_RESULT.title
    assert scratch.inference is not None
    assert scratch.inference.total_tokens == _REPAIRED_RESULT.total_tokens
    assert scratch.from_cache is False
    # A repaired answer paid for a call, so it is no cache hit as well.
    assert ctx.usage.cache_hits == 0


def test_a_cached_mixed_answer_of_one_shot_is_repaired_once(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Two workers that replay one cached answer (a RAW+JPEG pair) pay for one repair of it.

    Each repaired it for itself: the shot cost two calls, and could get two different answers.
    """
    from photo_tagger.cache import InferenceCache  # noqa: PLC0415

    files = [tmp_path / "a.cr3", tmp_path / "b.cr3"]
    for path in files:
        path.write_text("x")
    calls: list[str] = []
    second_call = threading.Event()

    def repair(**kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls.append(kwargs["user_prompt"])
        if len(calls) > 1:
            second_call.set()
        second_call.wait(timeout=0.3)  # long enough for the other worker to ask as well
        return _REPAIRED_RESULT

    patched_pipeline["analyze"].side_effect = repair
    with (
        InferenceCache(tmp_path / "cache.sqlite", model_name="m") as cache,
        patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"),
    ):
        cache.put("key", _MIXED_SCRIPT_RESULT)
        totals = run_batch(
            files,
            agent=_FAKE_AGENT,
            options=ProcessingOptions(repair_language=True),
            cache=cache,
            workers=2,
        )

    assert len(calls) == 1
    assert (totals.language_repairs, totals.cache_hits) == (1, 1)
    titles = [call.kwargs["title"] for call in patched_pipeline["write"].call_args_list]
    assert titles == [_REPAIRED_RESULT.title] * 2


def test_a_cached_mixed_answer_is_replayed_as_is_without_the_setting(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """With repair off, a cache hit costs nothing, mixed or not."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    cache, stored = _mixed_cache()
    ctx = _ctx(options=ProcessingOptions(), cache=cache)

    with patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"):
        _process_photo(image, ctx)

    patched_pipeline["analyze"].assert_not_called()
    assert stored["key"] is _MIXED_SCRIPT_RESULT


def test_the_cache_stores_the_repaired_answer(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A rerun replays the fixed text and never pays for the second call again."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].side_effect = [_MIXED_SCRIPT_RESULT, _REPAIRED_RESULT]
    stored: dict[str, InferenceResult] = {}
    cache = cast(
        "Any",
        SimpleNamespace(
            get=stored.get,
            put=lambda key, result, **_kw: stored.__setitem__(key, result),
        ),
    )
    ctx = _ctx(options=ProcessingOptions(repair_language=True), cache=cache)

    with patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"):
        _process_photo(image, ctx)

    assert stored["key"].title == _REPAIRED_RESULT.title


def test_an_answer_that_is_not_cached_is_none_to_replay(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A photo with a hint of its own skips the cache, so its RAW must not look for it there."""
    jpeg = _pair(tmp_path)[1]
    earlier = EarlierPhotos()
    config = replace(ProcessingOptions().analysis_config(""), hint="A heron", bypass_cache_all=True)
    analyzer = Analyzer(
        _FAKE_AGENT,
        config,
        cache=open_memory_cache(),
        earlier=earlier,
        owned=True,
    )

    with analyzer:
        analyzer.analyze(jpeg)

    assert patched_pipeline["analyze"].call_count == 1
    assert earlier.snapshot() == ()


def test_a_cached_answer_survives_a_repair_whose_image_cannot_be_prepared(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """A good cached answer was lost to a decoder error in the optional repair step."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    cache, _stored = _mixed_cache()
    ctx = _ctx(options=ProcessingOptions(repair_language=True), cache=cache)
    with (
        patch("photo_tagger.pipeline.pixels.content_cache_key", return_value="key"),
        patch(
            "photo_tagger.pipeline.pixels.prepare_image_for_agent",
            side_effect=OSError("decoder"),
        ),
    ):
        assert _process_photo(image, ctx)
    patched_pipeline["analyze"].assert_not_called()


def test_a_foreign_keyword_the_vocabulary_drops_costs_no_repair(
    tmp_path: Path,
    patched_pipeline: dict[str, Any],
) -> None:
    """
    Nothing foreign reaches the file, so there is nothing to repair or flag.

    The check used to look at the raw keywords, so a term the strict vocabulary dropped still cost a
    second model call and flagged the photo.
    """
    image = tmp_path / "img.cr3"
    image.write_text("x")
    patched_pipeline["analyze"].return_value = InferenceResult(
        title="An ocarina on a table",
        description="A small clay ocarina lies on a wooden table by the window.",
        keywords=["Ocarina", "陶笛"],
    )
    options = ProcessingOptions(
        vocabulary=Vocabulary.from_entries(["Ocarina"]),
        vocabulary_strict=True,
        repair_language=True,
    )
    record = PhotoRecord()
    assert _process_photo(image, _ctx(options=options), record=record) is True
    assert patched_pipeline["analyze"].call_count == 1
    assert record.foreign_terms == []


def test_a_waiting_follower_repairs_the_answer_its_leader_could_not(tmp_path: Path) -> None:
    """
    A leader whose repair call failed leaves the mixed-script answer; the follower repairs it.

    The follower replayed it as written, where a later plain cache hit repaired the same answer.
    """
    cache = _DictCache()
    cache.put("same", InferenceResult(title="Ocarina 陶笛", description="D", keywords=[]))
    ctx = _ctx(
        options=ProcessingOptions(repair_language=True, output_language="English"),
        cache=cache,
    )
    ctx.analyzer.inflight = inflight = _InflightTable(followers=1)
    calls: list[str] = []

    def repair(**kwargs: Any) -> InferenceResult:  # noqa: ANN401
        calls.append(kwargs["user_prompt"])
        if len(calls) == 1:
            assert inflight.all_wait.wait(timeout=5.0)
            msg = "server busy"
            raise RuntimeError(msg)
        return InferenceResult(title="Ocarina", description="D", keywords=[])

    with (
        patch("photo_tagger.pipeline.answers.analyze_image_with_ai", side_effect=repair),
        patch("photo_tagger.pipeline.pixels.prepare_image_for_agent", return_value=b"jpeg"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = [
            pool.submit(
                _resolve_for_ctx,
                tmp_path / name,
                ctx,
                contextual_prompt="p",
                content_key="same",
            )
            for name in ("a.cr3", "b.cr3")
        ]
        answers = {future.result(timeout=10.0)[0].title for future in futures}

    assert answers == {"Ocarina 陶笛", "Ocarina"}
    assert cache.store["same"].title == "Ocarina"
