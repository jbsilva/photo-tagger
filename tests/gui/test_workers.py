# mypy: ignore-errors
"""Headless window tests: the background jobs that ask the model, called on their own."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fakes import ANALYSIS_SETTINGS
from gui_helpers import (
    _GUI_MIXED,
    _GUI_REPAIRED,
    _jpeg,
    _patch_gui,
    _services,
    _stub_generation,
)
from PySide6.QtWidgets import QApplication

from photo_tagger import gui
from photo_tagger.errors import ProviderError
from photo_tagger.gui import workers
from photo_tagger.gui_state.items import (
    Proposal,
)
from photo_tagger.gui_state.runs import GenerateOptions
from photo_tagger.metadata import (
    FIELD_TITLE,
    SOURCE_SIDECAR,
    CaptionValue,
    ImageContext,
)
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.pipeline import AnalysisConfig
from photo_tagger.vocabulary import Vocabulary, prompt_with_vocabulary


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_worker_passes_typed_api_key_to_create_agent(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The generate worker forwards its api_key to create_agent."""
    captured: dict[str, object] = {}

    def fake_create_agent(*_a: object, **kwargs: object) -> object:
        captured.update(kwargs)
        msg = "stop before per-photo work"
        raise ProviderError(msg)

    services = _services(create_agent=fake_create_agent)
    worker = workers.GenerateWorker(
        "openai",
        "m",
        None,
        [Path("/a.jpg")],
        api_key="sk-worker",
        services=services,
    )
    worker.file_failed.connect(lambda *_a: None)
    worker.run()
    assert captured["api_key"] == "sk-worker"


def test_worker_hides_url_secrets_and_the_key_in_a_failure(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window and its CSV export show the error text, so no secret may ride along."""

    def fake_create_agent(*_a: object, **_kwargs: object) -> object:
        msg = "401 from https://gw.example/v1?api-key=sk-in-url: Bearer sk-worker"
        raise ProviderError(msg)

    services = _services(create_agent=fake_create_agent)
    worker = workers.GenerateWorker(
        "openai",
        "m",
        None,
        [Path("/a.jpg")],
        api_key="sk-worker",
        services=services,
    )
    messages: list[str] = []
    worker.file_failed.connect(lambda _path, message, *_rest: messages.append(message))
    worker.run()
    assert messages == ["401 from https://gw.example/v1?api-key=***: Bearer [REDACTED]"]


def test_worker_passes_output_language_to_create_agent(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The generate worker forwards its metadata language to create_agent."""
    captured: dict[str, object] = {}

    def fake_create_agent(*_a: object, **kwargs: object) -> object:
        captured.update(kwargs)
        msg = "stop before per-photo work"
        raise ProviderError(msg)

    services = _services(create_agent=fake_create_agent)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(output_language="German"),
        services=services,
    )
    worker.file_failed.connect(lambda *_a: None)
    worker.run()
    assert captured["output_language"] == "German"


def test_thumbnail_worker_emits_bytes(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker decodes each path to bytes and stops when asked."""
    _patch_gui(
        monkeypatch,
        "prepare_image_for_agent",
        lambda *_a, **_k: SimpleNamespace(data=b"jpeg-bytes"),
    )
    emitted: list[tuple[str, bytes]] = []
    worker = workers.ThumbnailWorker([Path("/a.jpg"), Path("/b.jpg")], max_size=160)
    worker.ready.connect(lambda path, data: emitted.append((path, data)))
    worker.run()
    assert emitted == [(str(Path(name)), b"jpeg-bytes") for name in ("/a.jpg", "/b.jpg")]


def test_worker_emits_a_proposal_per_photo(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker reads context, runs the model, and emits one proposal per photo."""
    services = _stub_generation(monkeypatch)
    proposals: list[Proposal] = []
    finished: list[bool] = []
    worker = workers.GenerateWorker("lmstudio", "m", None, [Path("/a.jpg")], services=services)
    worker.file_done.connect(proposals.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run()

    assert len(proposals) == 1
    assert proposals[0].title == "T"
    assert proposals[0].keywords == ["Eagle"]
    assert finished == [True]


def test_worker_reuses_one_exiftool_and_honors_inference_options(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GenerateWorker reuses one ExifTool helper per batch and forwards inference/cap options."""
    services = _stub_generation(monkeypatch)
    helpers_opened = 0
    seen_et: list[object] = []
    seen_ai: list[dict[str, object]] = []

    @contextmanager
    def _counting_helper(et: object = None) -> Iterator[object]:
        nonlocal helpers_opened
        if et is not None:
            yield et
            return
        helpers_opened += 1
        yield f"helper-{helpers_opened}"

    def _capture_context(_path: Path, **kwargs: object) -> ImageContext:
        seen_et.append(kwargs.get("et"))
        return ImageContext()

    def _capture_ai(**kwargs: object) -> InferenceResult:
        seen_ai.append(dict(kwargs))
        return InferenceResult(title="T", description="D", keywords=["One", "Two", "Three"])

    _patch_gui(monkeypatch, "managed_helper", _counting_helper)
    services = replace(services, open_exiftool=lambda: _counting_helper(None))
    _patch_gui(monkeypatch, "read_image_context", _capture_context)
    _patch_gui(monkeypatch, "analyze_image_with_ai", _capture_ai)

    proposals: list[Proposal] = []
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg"), Path("/b.jpg")],
        options=GenerateOptions(temperature=0.45, max_new_keywords=2),
        services=services,
    )
    worker.file_done.connect(proposals.append)
    worker.run()

    assert helpers_opened == 1
    assert seen_et == ["helper-1", "helper-1"]
    assert all(call["temperature"] == 0.45 for call in seen_ai)  # noqa: PLR2004
    assert [p.keywords for p in proposals] == [["One", "Two"], ["One", "Two"]]


def test_worker_marks_all_failed_when_agent_cannot_build(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the agent cannot be created, every photo is reported as failed."""

    def boom(*_a: object, **_k: object) -> object:
        msg = "unreachable"
        raise ProviderError(msg)

    services = _services(create_agent=boom)
    failed: list[str] = []
    worker = workers.GenerateWorker(
        "openai",
        "m",
        None,
        [Path("/a.jpg"), Path("/b.jpg")],
        services=services,
    )
    worker.file_failed.connect(lambda path, _msg: failed.append(path))

    worker.run()

    assert failed == [str(Path("/a.jpg")), str(Path("/b.jpg"))]


def test_a_worker_failure_logs_no_secret_from_the_cause(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scrubbed message went in, and so did the raw traceback, whose cause quoted the URL."""

    def boom(*_a: object, **_k: object) -> object:
        error = ProviderError("unreachable")
        error.__cause__ = OSError("connect to http://llm.example/v1?api_key=hunter2 failed")
        raise error

    from loguru import logger  # noqa: PLC0415

    services = _services(create_agent=boom)
    records: list[str] = []
    handler = logger.add(lambda message: records.append(str(message)), level="DEBUG")
    try:
        workers.GenerateWorker("openai", "m", None, [Path("/a.jpg")], services=services).run()
    finally:
        logger.remove(handler)

    logged = "".join(records)
    assert "gui_agent_construction_failed" in logged
    assert "hunter2" not in logged


def test_worker_reports_finished_even_when_opening_the_cache_raises(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Whatever goes wrong, the window hears the run is over.

    `finished` is what re-enables the buttons and clears the "working..." rows, so a worker that
    dies without emitting it leaves the window unusable for the rest of the session. Opening the
    cache sat outside the block that guarantees the signal.
    """
    services = _stub_generation(monkeypatch)

    def boom(_self: object) -> object:
        msg = "namespace blew up"
        raise RuntimeError(msg)

    monkeypatch.setattr(workers.GenerateWorker, "_open_cache", boom)
    done: list[bool] = []
    worker = workers.GenerateWorker("lmstudio", "m", None, [Path("/a.jpg")], services=services)
    worker.finished.connect(lambda: done.append(True))

    with pytest.raises(RuntimeError, match="namespace blew up"):
        worker.run()

    assert done == [True]


def test_worker_reports_a_single_file_failure(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-photo error is reported without aborting the batch."""
    services = _stub_generation(monkeypatch)

    def boom(*_a: object, **_k: object) -> object:
        msg = "decode failed"
        raise ValueError(msg)

    _patch_gui(monkeypatch, "prepare_image_for_agent", boom)
    failed: list[str] = []
    worker = workers.GenerateWorker("lmstudio", "m", None, [Path("/a.jpg")], services=services)
    worker.file_failed.connect(lambda path, _msg: failed.append(path))

    worker.run()

    assert failed == [str(Path("/a.jpg"))]


@pytest.mark.parametrize(
    "captions",
    [{FIELD_TITLE: [CaptionValue(value="RAW Title", source=SOURCE_SIDECAR)]}, None],
)
def test_a_proposal_carries_which_file_holds_each_caption(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    captions: dict[str, list[CaptionValue]] | None,
) -> None:
    """A context with no captions by file is "not read", not "no file holds one"."""
    services = _stub_generation(monkeypatch)
    context = ImageContext(existing_title="RAW Title", captions=captions or {})
    _patch_gui(monkeypatch, "read_image_context", lambda _p, **_kwargs: context)
    proposals: list[Proposal] = []
    worker = workers.GenerateWorker("lmstudio", "m", None, [Path("/a.jpg")], services=services)
    worker.file_done.connect(proposals.append)

    worker.run()

    assert [proposal.existing_captions for proposal in proposals] == [captions]


def test_worker_stops_after_current_photo_when_cancelled(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling stop() halts the batch at the next photo boundary, not mid-photo."""
    services = _stub_generation(monkeypatch)
    proposals: list[Proposal] = []
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg"), Path("/b.jpg")],
        services=services,
    )

    def record_then_cancel(proposal: Proposal) -> None:
        # Cancel as soon as the first photo's proposal lands; the second photo must not run.
        proposals.append(proposal)
        worker.stop()

    worker.file_done.connect(record_then_cancel)

    worker.run()

    assert len(proposals) == 1


def test_worker_reuses_cached_results(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second run over the same photo hits the cache instead of calling the model."""
    services = _stub_generation(monkeypatch)
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"

    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    done_first: list[Proposal] = []
    first.file_done.connect(done_first.append)
    first.run()
    assert len(done_first) == 1
    assert cache_file.exists()

    def boom(**_k: object) -> object:
        msg = "the model was called despite a cache hit"
        raise AssertionError(msg)

    _patch_gui(monkeypatch, "analyze_image_with_ai", boom)
    second = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    done_second: list[Proposal] = []
    second.file_done.connect(done_second.append)
    second.run()

    assert len(done_second) == 1
    assert done_second[0].title == "T"


def test_worker_puts_the_hint_in_that_photos_prompt(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hinted photo's prompt carries the photographer's note; other photos' prompts do not."""
    services = _stub_generation(monkeypatch)
    prompts: list[str] = []

    def record(**kwargs: object) -> InferenceResult:
        prompts.append(str(kwargs["user_prompt"]))
        return InferenceResult(title="T", description="D", keywords=[])

    _patch_gui(monkeypatch, "analyze_image_with_ai", record)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg"), Path("/b.jpg")],
        options=GenerateOptions(hints={str(Path("/a.jpg")): "The animal is a deer"}),
        services=services,
    )
    worker.file_done.connect(lambda _p: None)
    worker.run()

    assert "Photographer's note about this photo: The animal is a deer" in prompts[0]
    assert "Photographer's note" not in prompts[1]


def test_hinted_photo_skips_the_cache_lookup(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hint forces a fresh model call instead of replaying whatever is already cached."""
    services = _stub_generation(monkeypatch)
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"

    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    first.file_done.connect(lambda _p: None)
    first.run()  # caches the (wrong) title "T"

    _patch_gui(
        monkeypatch,
        "analyze_image_with_ai",
        lambda **_k: InferenceResult(title="Deer", description="D", keywords=["Deer"]),
    )
    second = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        options=GenerateOptions(hints={str(img): "The animal is a deer"}),
        services=services,
    )
    corrected: list[Proposal] = []
    second.file_done.connect(corrected.append)
    second.run()

    assert corrected[0].title == "Deer"  # the stale "T" was not replayed
    assert corrected[0].from_cache is False


def test_a_refresh_run_replaces_the_answer_it_read_past(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The mixed-script pass asks again because the cached answer is the unusable one.

    Reading past it is half the job: what comes back is a plain generic answer for this photo, so it
    has to land under the same key. Otherwise the next run of the folder replays the mixed text and
    re-flags a photo the window already fixed and wrote.
    """
    services = _stub_generation(monkeypatch)
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"
    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    first.file_done.connect(lambda _p: None)
    first.run()  # caches the mixed-script title "T"

    _patch_gui(
        monkeypatch,
        "analyze_image_with_ai",
        lambda **_k: InferenceResult(title="Ocarina", description="D", keywords=["Ocarina"]),
    )
    again = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        options=GenerateOptions(refresh=True),
        services=services,
    )
    fresh: list[Proposal] = []
    again.file_done.connect(fresh.append)
    again.run()
    assert fresh[0].title == "Ocarina"
    assert fresh[0].from_cache is False

    _patch_gui(monkeypatch, "analyze_image_with_ai", lambda **_k: pytest.fail("no call expected"))
    later = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    replayed: list[Proposal] = []
    later.file_done.connect(replayed.append)
    later.run()

    assert replayed[0].title == "Ocarina"  # the refreshed answer, not the one it replaced
    assert replayed[0].from_cache is True


def test_a_cached_mixed_answer_is_repaired_when_the_setting_is_on(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning the repair on fixes a mixed answer cached before, and the fix replaces it."""
    services = _stub_generation(monkeypatch)
    _patch_gui(monkeypatch, "analyze_image_with_ai", lambda **_k: _GUI_MIXED)
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"
    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    first.file_done.connect(lambda _p: None)
    first.run()  # caches the mixed answer, with the repair off

    _patch_gui(monkeypatch, "analyze_image_with_ai", lambda **_k: _GUI_REPAIRED)
    options = GenerateOptions(repair_language=True)
    again = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        options=options,
        services=services,
    )
    fixed: list[Proposal] = []
    again.file_done.connect(fixed.append)
    again.run()
    assert fixed[0].title == _GUI_REPAIRED.title
    assert fixed[0].from_cache is False

    _patch_gui(monkeypatch, "analyze_image_with_ai", lambda **_k: pytest.fail("no call expected"))
    later = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        options=options,
        services=services,
    )
    replayed: list[Proposal] = []
    later.file_done.connect(replayed.append)
    later.run()

    assert replayed[0].title == _GUI_REPAIRED.title
    assert replayed[0].from_cache is True


def test_hinted_photo_does_not_poison_the_shared_cache(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A hint is a one-off correction; it must never become the cached "generic" answer.

    Regression test: a hinted result used to be stored under the same content-only cache key a
    hint-less run reads from, so a later hint-less regeneration of the same photo silently replayed
    someone's one-time correction as if it were the model's generic read.
    """
    services = _stub_generation(monkeypatch)
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"

    _patch_gui(
        monkeypatch,
        "analyze_image_with_ai",
        lambda **_k: InferenceResult(title="Deer", description="D", keywords=["Deer"]),
    )
    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        options=GenerateOptions(hints={str(img): "The animal is a deer"}),
        services=services,
    )
    corrected: list[Proposal] = []
    first.file_done.connect(corrected.append)
    first.run()
    assert corrected[0].title == "Deer"

    _patch_gui(
        monkeypatch,
        "analyze_image_with_ai",
        lambda **_k: InferenceResult(title="Generic Animal", description="D", keywords=[]),
    )
    second = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    replayed: list[Proposal] = []
    second.file_done.connect(replayed.append)
    second.run()

    # The hinted "Deer" answer was never cached, so the hint-less run calls the model again
    # instead of silently replaying someone's one-off correction.
    assert replayed[0].title == "Generic Animal"
    assert replayed[0].from_cache is False


def test_worker_snaps_keywords_onto_the_vocabulary(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generated keyword comes back spelled and filed the way the catalog has it."""
    services = _stub_generation(monkeypatch)
    _patch_gui(
        monkeypatch,
        "analyze_image_with_ai",
        lambda **_k: InferenceResult(title="T", description="D", keywords=["ospreys", "Tractor"]),
    )
    vocabulary = Vocabulary.from_entries(["Animal|Bird|Osprey"])
    proposals: list[Proposal] = []
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(vocabulary=vocabulary),
        services=services,
    )
    worker.file_done.connect(proposals.append)

    worker.run()

    assert proposals[0].keywords == ["Osprey<Bird<Animal", "Tractor"]
    assert proposals[0].vocabulary_mapped == 1
    assert proposals[0].vocabulary_dropped == []


def test_worker_strict_vocabulary_drops_what_the_catalog_lacks(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict mode reports the rejects, so the vocabulary can grow on purpose."""
    services = _stub_generation(monkeypatch)
    _patch_gui(
        monkeypatch,
        "analyze_image_with_ai",
        lambda **_k: InferenceResult(title="T", description="D", keywords=["Osprey", "Tractor"]),
    )
    proposals: list[Proposal] = []
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(
            vocabulary=Vocabulary.from_entries(["Osprey"]),
            vocabulary_strict=True,
        ),
        services=services,
    )
    worker.file_done.connect(proposals.append)

    worker.run()

    assert proposals[0].keywords == ["Osprey"]
    assert proposals[0].vocabulary_dropped == ["Tractor"]


def test_worker_lists_the_vocabulary_in_the_prompt(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model is told the catalog's terms, so it prefers them before any snapping."""
    services = _stub_generation(monkeypatch)
    prompts: list[str] = []

    def capture(**kwargs: object) -> InferenceResult:
        prompts.append(str(kwargs["user_prompt"]))
        return InferenceResult(title="T", description="D", keywords=[])

    _patch_gui(monkeypatch, "analyze_image_with_ai", capture)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(vocabulary=Vocabulary.from_entries(["Animal|Bird|Osprey"])),
        services=services,
    )

    worker.run()

    assert "Controlled Vocabulary" in prompts[0]
    assert "Animal | Bird | Osprey" in prompts[0]


def test_every_analysis_setting_of_a_run_reaches_the_analysis(qapp: QApplication) -> None:
    """The worker hands on each setting it was given, and the prompt with the vocabulary in it."""
    options = GenerateOptions(user_prompt="Describe it.", **ANALYSIS_SETTINGS)

    worker = workers.GenerateWorker("lmstudio", "m", None, [], options=options)

    assert worker._config() == AnalysisConfig(  # noqa: SLF001
        user_prompt=prompt_with_vocabulary("Describe it.", options.vocabulary),
        raw_user_prompt="Describe it.",
        **ANALYSIS_SETTINGS,
    )


def test_vocabulary_is_part_of_the_cache_namespace(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Swapping vocabularies starts a fresh cache slice instead of replaying the old keywords."""
    namespaces: list[str] = []
    monkeypatch.setattr(
        workers,
        "open_cache",
        lambda _path, *, namespace: namespaces.append(namespace),
    )
    cache_file = tmp_path / "cache.sqlite3"
    plain = workers.GenerateWorker("lmstudio", "m", None, [], cache_file=cache_file)
    with_vocabulary = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [],
        cache_file=cache_file,
        options=GenerateOptions(vocabulary=Vocabulary.from_entries(["Osprey"])),
    )
    plain._open_cache()  # noqa: SLF001
    with_vocabulary._open_cache()  # noqa: SLF001
    plain_namespace, vocabulary_namespace = namespaces
    assert plain_namespace != vocabulary_namespace


def test_worker_marks_a_proposal_that_mixes_writing_systems(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag reaches the window with the proposal, naming the word to look at."""
    services = _stub_generation(monkeypatch)
    _patch_gui(monkeypatch, "analyze_image_with_ai", lambda **_k: _GUI_MIXED)
    worker = workers.GenerateWorker("lmstudio", "m", None, [Path("/a.jpg")], services=services)
    done: list[Proposal] = []
    worker.file_done.connect(done.append)
    worker.run()

    assert done[0].foreign_terms == ["陶笛"]


def test_worker_repairs_mixed_output_when_the_setting_is_on(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the toggle on, a second call rewrites the answer and clears the flag."""
    services = _stub_generation(monkeypatch)
    answers = iter([_GUI_MIXED, _GUI_REPAIRED])
    prompts: list[str] = []

    def record(**kwargs: object) -> InferenceResult:
        prompts.append(str(kwargs["user_prompt"]))
        return next(answers)

    _patch_gui(monkeypatch, "analyze_image_with_ai", record)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(repair_language=True),
        services=services,
    )
    done: list[Proposal] = []
    worker.file_done.connect(done.append)
    worker.run()

    assert "陶笛" in prompts[1]
    assert done[0].title == "Decorated Ocarina"
    assert done[0].foreign_terms == []


def test_worker_keeps_the_answer_when_the_repair_call_fails(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead server on the follow-up costs the fix, never the proposal."""
    services = _stub_generation(monkeypatch)
    answers = iter([_GUI_MIXED])

    def flaky(**_k: object) -> InferenceResult:
        try:
            return next(answers)
        except StopIteration:
            msg = "the model server died on the follow-up"
            raise RuntimeError(msg) from None

    _patch_gui(monkeypatch, "analyze_image_with_ai", flaky)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(repair_language=True),
        services=services,
    )
    done: list[Proposal] = []
    worker.file_done.connect(done.append)
    worker.run()

    assert done[0].title == "Decorated陶笛"
    assert done[0].foreign_terms == ["陶笛"]


def test_worker_keeps_the_original_when_the_repair_mixes_scripts_again(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proposal keeps the text the check flagged, and counts what both calls cost."""
    services = _stub_generation(monkeypatch)
    first = replace(_GUI_MIXED, total_tokens=100)
    second = replace(_GUI_MIXED, title="Painted陶器", total_tokens=40)
    answers = iter([first, second])
    _patch_gui(monkeypatch, "analyze_image_with_ai", lambda **_k: next(answers))
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(repair_language=True),
        services=services,
    )
    done: list[Proposal] = []
    worker.file_done.connect(done.append)
    worker.run()

    assert done[0].title == "Decorated陶笛"
    assert done[0].total_tokens == first.total_tokens + second.total_tokens


def test_worker_sends_the_configured_image_size(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The size the model sees comes from the configuration, not from the preview constant.

    Regression test: the window hardcoded its 640 px preview size for generation, so
    `[inference] jpeg_dimensions` was silently ignored and a GUI run and a CLI run over the same
    photo asked the model different questions.
    """
    services = _stub_generation(monkeypatch)
    sizes: list[int] = []

    def record_size(_path: Path, **kwargs: int) -> SimpleNamespace:
        sizes.append(kwargs["max_size"])
        return SimpleNamespace(data=b"x")

    _patch_gui(monkeypatch, "prepare_image_for_agent", record_size)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg")],
        options=GenerateOptions(jpeg_dimensions=1024),
        services=services,
    )

    worker.run()

    assert sizes == [1024]


def test_generate_worker_reports_permission_exiftool_start_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any ExifTool startup failure in GenerateWorker emits file_failed instead of dropping."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    img = _jpeg(tmp_path / "a.jpg")
    services = _services(
        create_agent=lambda *_a, **_k: object(),
        open_exiftool=MagicMock(side_effect=PermissionError("exiftool not executable")),
    )
    worker = gui.workers.GenerateWorker("ollama", "m", None, [img], services=services)
    failures: list[tuple[object, ...]] = []
    worker.file_failed.connect(lambda *args: failures.append(args))

    worker.run()

    assert len(failures) == 1
    assert failures[0][0] == str(img)
    assert "exiftool not executable" in str(failures[0][1])
    assert failures[0][4] is True


def test_worker_cache_survives_metadata_rewrites(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding metadata rewrites the file, but the content-hash key still hits the cache."""
    services = _stub_generation(monkeypatch)
    _patch_gui(
        monkeypatch,
        "read_image_context",
        lambda _p, **_kwargs: ImageContext(
            existing_keywords=KeywordSet(),
            content_hash="pixels-unchanged",
        ),
    )
    img = _jpeg(tmp_path / "a.jpg")
    cache_file = tmp_path / "cache.sqlite"

    first = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    first.file_done.connect(lambda _p: None)
    first.run()

    # Simulate "Embed in Photo": the file bytes change, the image data does not.
    img.write_bytes(img.read_bytes() + b"embedded-metadata")

    def boom(**_k: object) -> object:
        msg = "the model was called although the pixels did not change"
        raise AssertionError(msg)

    _patch_gui(monkeypatch, "analyze_image_with_ai", boom)
    second = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [img],
        cache_file=cache_file,
        services=services,
    )
    done: list[Proposal] = []
    second.file_done.connect(done.append)
    second.run()

    assert len(done) == 1
    assert done[0].from_cache is True
