# mypy: ignore-errors
"""Headless tests of the PySide6 window: generating, the passes a batch chains, telemetry."""

import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import fields, replace
from itertools import batched
from operator import attrgetter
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
    _PACED_PHOTOS,
    _add_dir,
    _begin_batch,
    _capture_beacons,
    _census,
    _criterion,
    _drain_generation,
    _drain_harmonize,
    _drain_open,
    _drain_viewer,
    _grid_order,
    _jpeg,
    _keyword_file,
    _opened_viewers,
    _patch_gui,
    _pump_until,
    _ready_pair_for_autosave,
    _scan_reports,
    _select,
    _select_submenu,
    _services,
    _stopping_scan,
    _stub_generation,
    _stub_reads,
    _two_ready_photos,
    _use_services,
    _window_with_missing_prompt,
)
from pydantic_ai import BinaryContent
from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QApplication,
    QMessageBox,
    QPushButton,
)

from photo_tagger import gui, i18n, metadata, telemetry
from photo_tagger.errors import ProviderError
from photo_tagger.gui import (
    select_menu,
    workers,
)
from photo_tagger.gui.common import COL_STATUS
from photo_tagger.gui_state.items import (
    FAILED,
    PENDING,
    READY,
    SAVED,
    WORKING,
    Proposal,
)
from photo_tagger.gui_state.navigation import Location
from photo_tagger.gui_state.runs import (
    EXTRA_PASSES,
    GUI_GENERATE_RETRIES,
    RERUN_FAILED,
    RERUN_MIXED_SCRIPT,
    GenerateOptions,
)
from photo_tagger.gui_state.selection import (
    FILTER_MIXED_SCRIPT,
)
from photo_tagger.gui_state.text import MIXED_SCRIPT_MARK
from photo_tagger.gui_state.usage import (
    JOB_GENERATE,
    TRIGGER_BATCH,
)
from photo_tagger.gui_state.vocabulary import HarmonizeResult
from photo_tagger.metadata import (
    FIELD_TITLE,
    SOURCE_SIDECAR,
    CaptionValue,
    ImageContext,
)
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.pacing import MAX_BATTERY_FLOOR, PacingPlan
from photo_tagger.pipeline import AnalysisConfig
from photo_tagger.pipeline.pairs import EarlierPhotos
from photo_tagger.prompt_context import prompt_with_hint
from photo_tagger.settings import (
    InferenceSettings,
    VideoScanSettings,
    VideoSettings,
    load_defaults,
)
from photo_tagger.vocabulary import Vocabulary, prompt_with_vocabulary
from photo_tagger.vocabulary.organize import OrganizeStats
from photo_tagger.vocabulary.trim import (
    KeywordCensus,
    TrimRules,
)


# Each test process opens a Qt app that talks to the window server, so several in parallel stall
# the desktop. The default run leaves these out; `poe test-gui` runs them in one process.
pytestmark = pytest.mark.gui


def test_refresh_models_passes_typed_api_key(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key typed into the field is handed to the backend's key resolution."""
    window._connection_bar._api_key.setText("sk-refresh")  # noqa: SLF001
    seen: dict[str, str | None] = {}
    fake = SimpleNamespace(
        default_base_url="http://localhost/v1",
        resolve_api_key=lambda key: seen.setdefault("key", key),
        list_models=lambda _base, _key: ["m"],
    )
    _patch_gui(monkeypatch, "get_backend", lambda _name: fake)
    window._connection_bar.refresh_models()  # noqa: SLF001
    _pump_until(window._connection_bar._refresh_button.isEnabled)  # noqa: SLF001
    assert seen["key"] == "sk-refresh"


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


def test_run_generation_builds_worker_with_typed_api_key(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting a run hands the typed key to the worker it spawns."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)  # so the background worker does no real I/O
    _add_dir(window, {"a": img})
    window._connection_bar._api_key.setText("sk-run")  # noqa: SLF001

    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._api_key == "sk-run"  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started


def test_run_generation_hands_the_metadata_language_to_the_worker(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting a run passes the window's metadata language to the worker it spawns."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)  # so the background worker does no real I/O
    _add_dir(window, {"a": img})
    window._settings_menu._output_language = "German"  # noqa: SLF001

    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._options.output_language == "German"  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started


def test_an_extra_pass_asks_in_the_language_its_batch_began_with(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A language picked while a batch runs is for the next batch, not for its retry pass."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    window._settings_menu._output_language = "German"  # noqa: SLF001
    window.runs.run_generation([item])
    window.runs._teardown_thread()  # noqa: SLF001
    window._settings_menu._output_language = "French"  # noqa: SLF001 - changed mid-run

    window.runs.run_generation([item], extra_pass=RERUN_FAILED)

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._options.output_language == "German"  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001


def test_run_generation_commits_and_passes_the_open_photos_hint(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hint still sitting in the field is committed and handed to the worker."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - open the photo so the field is live
    window._detail._hint.setText("The animal is a deer")  # noqa: SLF001

    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001

    assert window._items[str(img)].hint == "The animal is a deer"  # noqa: SLF001
    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._options.hints == {str(img): "The animal is a deer"}  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started


@pytest.mark.parametrize("job", ["_generate_job", "saves._batch_job"])
def test_clear_is_refused_while_a_run_is_in_flight(
    window: gui.MainWindow,
    tmp_path: Path,
    job: str,
) -> None:
    """
    Neither run may have the list pulled out from under it.

    A save keeps writing from its own job list, so clearing mid-save wrote photos the window no
    longer knew about and then reported "Saved 0" for every one of them.
    """
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    runner = attrgetter(job)(window.runs)
    runner.thread = SimpleNamespace()  # a run is in flight
    try:
        window.library.clear()

        assert window._items != {}  # noqa: SLF001
        assert window._tree.topLevelItemCount() == 1  # noqa: SLF001
    finally:
        # Put it back before the fixture's close(), which would call quit() on the stand-in.
        runner.thread = None


def test_an_uncheck_stopped_stays_dropped_when_a_photo_restarts_the_scan(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo added after Stop restarts the scan, but not the uncheck Stop was pressed on."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    started: list[int] = []
    monkeypatch.setattr(window._scan, "start", lambda: started.append(1))  # noqa: SLF001
    window.library._deselect_tagged(  # noqa: SLF001
        _criterion({FIELD_TITLE}, match_all=True, phrase="a title"),
    )
    started.clear()
    started = _stopping_scan(window, monkeypatch)

    other = tmp_path / "more"
    other.mkdir()
    _add_dir(window, {"b": _jpeg(other / "b.jpg")})
    window._scan._on_finished()  # noqa: SLF001

    assert started == [1]
    assert window._scan._pending is None  # noqa: SLF001
    assert "Stopped reading metadata" in window._status.text()  # noqa: SLF001


def test_tagged_presets_all_run_without_error(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Every menu preset is wired to a real criterion the deselect handler accepts."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    _scan_reports(window, {})
    for _label, criterion in select_menu._TAGGED_PRESETS:  # noqa: SLF001
        window.library._deselect_tagged(criterion)  # noqa: SLF001
        assert criterion.phrase in window._status.text()  # noqa: SLF001


def test_edits_and_hint_survive_navigating_between_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-progress edits (here the hint) stick to their photo when the user browses away."""
    _stub_reads(monkeypatch, keywords=[])
    files = {"a": _jpeg(tmp_path / "a.jpg"), "b": _jpeg(tmp_path / "b.jpg")}
    _add_dir(window, files)

    _select(window, window._tree.leaf_for(files["a"]))  # noqa: SLF001
    window._detail._hint.setText("The animal is a deer")  # noqa: SLF001
    _select(window, window._tree.leaf_for(files["b"]))  # noqa: SLF001

    assert window._items[str(files["a"])].hint == "The animal is a deer"  # noqa: SLF001
    assert window._detail._hint.text() == ""  # noqa: SLF001 - photo b has no hint of its own

    _select(window, window._tree.leaf_for(files["a"]))  # noqa: SLF001
    assert window._detail._hint.text() == "The animal is a deer"  # noqa: SLF001


def test_retry_failed_targets_only_failed_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry failed re-runs every failed photo and leaves the rest alone."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].status = FAILED  # noqa: SLF001
    window._items[str(b)].status = READY  # noqa: SLF001

    captured: list[tuple[list[Path], str]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **kwargs: captured.append(([i.path for i in items], kwargs["trigger"])),
    )
    window.runs.retry_failed()

    assert captured == [([a], "retry")]


def test_retry_failed_keeps_the_text_typed_on_a_failed_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model kept failing, so its title was written by hand; the retry is for the others."""
    a, b = _jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _use_services(window, _stub_generation(monkeypatch))
    _add_dir(window, {"a": a, "b": b})
    typed, other = (window._items[str(path)] for path in (a, b))  # noqa: SLF001
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    typed.status = other.status = FAILED
    window._detail._title.setText("Written by hand")  # noqa: SLF001

    window.runs.retry_failed()
    _drain_generation(window)

    assert (typed.title, typed.description) == ("Written by hand", "D")
    assert (other.title, other.description) == ("T", "D")


def test_retry_failed_with_nothing_failed_nags(window: gui.MainWindow, tmp_path: Path) -> None:
    """With no failures, Retry failed reports it instead of starting a run."""
    _add_dir(window, {"a": _jpeg(tmp_path / "a.jpg")})
    window.runs.retry_failed()
    assert window.runs._generate_job.thread is None  # noqa: SLF001
    assert "No failed photos" in window._status.text()  # noqa: SLF001


def test_retrying_the_open_photo_clears_its_banner(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-queuing the open failed photo hides the stale banner and marks it working."""
    img = _jpeg(tmp_path / "a.jpg")
    # Stub the whole generation path so the background worker does no real I/O.
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window.runs._on_file_failed(str(img), "boom")  # noqa: SLF001
    assert not window._detail._error_banner.isHidden()  # noqa: SLF001

    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001

    # Checked synchronously, before the worker thread's queued signals are processed: the
    # pre-run bookkeeping marks the photo working and clears its stale failure banner.
    assert window._items[str(img)].status == WORKING  # noqa: SLF001
    assert window._detail._error_banner.isHidden()  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started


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
    assert emitted == [("/a.jpg", b"jpeg-bytes"), ("/b.jpg", b"jpeg-bytes")]


def test_on_thumb_ready_sets_icon_and_caches(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished thumbnail updates the grid item and is cached."""
    a = _jpeg(tmp_path / "a.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": a})
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001
    window._folder_grid._on_thumb_ready(str(a), a.read_bytes())  # noqa: SLF001
    assert str(a) in window._folder_grid._thumbs  # noqa: SLF001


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

    assert failed == ["/a.jpg", "/b.jpg"]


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

    assert failed == ["/a.jpg"]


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


def test_generate_current_targets_only_the_open_photo(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate this photo runs for the open photo, ignoring which photos are checked."""
    a = _jpeg(tmp_path / "a.jpg")
    _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a})  # both files added; all checked by default
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001 - open "a"

    captured: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_kwargs: captured.append([i.path for i in items]),
    )
    window.runs.generate_current()

    assert captured == [[a]]


def test_generate_targets_checked_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate selected runs for the checked photos only."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(b)].selected = False  # noqa: SLF001 - uncheck b

    captured: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_kwargs: captured.append([i.path for i in items]),
    )
    window.runs.generate()

    assert captured == [[a]]


def test_generate_current_needs_an_open_photo(window: gui.MainWindow) -> None:
    """With no photo open, Generate this photo nags instead of starting a run."""
    window.runs.generate_current()
    assert window.runs._generate_job.thread is None  # noqa: SLF001 - no generation started
    assert "Open a photo" in window._status.text()  # noqa: SLF001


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


def test_cancel_generation_stops_worker_and_disables_button(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel asks the worker to stop, flags the run as cancelling, and grays the button."""
    img = _jpeg(tmp_path / "a.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": img})
    window.runs.run_generation([window._items[str(img)]])  # noqa: SLF001
    assert window._run_bar.cancel_button.isEnabled()  # noqa: SLF001 - enabled while running

    window.runs.cancel()

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._stop is True  # noqa: SLF001
    assert window.runs._cancelling is True  # noqa: SLF001
    assert not window._run_bar.cancel_button.isEnabled()  # noqa: SLF001
    assert "Cancelling" in window._status.text()  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the run started


def test_a_cancelled_retry_puts_the_failure_and_its_banner_back(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The banner stayed hidden after the cancel, and the photo lost its permanent mark."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    _select(window, leaf)
    item = window._items[str(img)]  # noqa: SLF001
    window.runs._on_file_failed(str(img), "key rejected", permanent=True)  # noqa: SLF001
    monkeypatch.setattr(window, "start_run", lambda *_a, **_k: None)

    window.runs.run_generation([item], use_cache=True)
    assert window._detail._error_banner.isHidden()  # noqa: SLF001 - queued, so no banner
    window.runs._reset_working()  # noqa: SLF001 - the cancel

    assert item.status == FAILED
    assert item.permanent_failure is True
    assert not window._detail._error_banner.isHidden()  # noqa: SLF001


def test_on_file_done_applies_proposal_to_item(window: gui.MainWindow, tmp_path: Path) -> None:
    """A finished proposal updates the matching item and its tree status."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    proposal = Proposal(
        path=img,
        existing_title=None,
        existing_description=None,
        existing_keywords=KeywordSet(),
        title="Generated",
        description="Desc.",
        keywords=["Eagle"],
    )
    window.runs._on_file_done(proposal)  # noqa: SLF001
    item = window._items[str(img)]  # noqa: SLF001
    assert item.status == READY
    assert item.title == "Generated"


def test_a_proposal_for_the_open_photo_leaves_its_buttons_off_during_the_run(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The open photo shows its new proposal, but Save and Generate stay off until the run ends."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window.review._open_location(Location(path=img, is_dir=False))  # noqa: SLF001
    monkeypatch.setattr(window.runs, "busy", lambda: True)
    window.runs.set_running(running=True, total=2)

    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=img,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Generated",
            description="Desc.",
            keywords=["Eagle"],
        ),
    )

    assert window._detail._title.text() == "Generated"  # noqa: SLF001
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001
    assert not window._detail.generate_button.isEnabled()  # noqa: SLF001


def test_opening_a_photo_during_a_run_leaves_its_buttons_off(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A click on a photo mid-run must not offer a Save or Generate the busy window would ignore."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    monkeypatch.setattr(window.runs, "busy", lambda: True)

    window.review._open_location(Location(path=img, is_dir=False))  # noqa: SLF001
    _drain_open(window)

    assert window._detail._title.isEnabled()  # noqa: SLF001
    assert not window._detail.save_button.isEnabled()  # noqa: SLF001


def test_telemetry_toggle_defaults_on_and_persists(window: gui.MainWindow) -> None:
    """The Settings toggle reflects the default (on) and persists the choice when changed."""
    action = window._settings_menu._telemetry_action  # noqa: SLF001
    assert action.isCheckable()
    assert action.isChecked() is True  # default: telemetry on, no saved preference yet
    assert window._settings_menu._telemetry_enabled is True  # noqa: SLF001

    action.setChecked(False)  # user turns it off from the menu
    assert window._settings_menu._telemetry_enabled is False  # noqa: SLF001
    assert telemetry.read_gui_pref() is False  # the choice is persisted for next launch


def test_telemetry_toggle_says_when_the_choice_cannot_be_stored(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It said "off", and the next launch sent telemetry again."""
    monkeypatch.setattr(telemetry, "write_gui_pref", lambda **_kw: False)

    window._settings_menu._telemetry_action.setChecked(False)  # noqa: SLF001

    assert window._settings_menu._telemetry_enabled is False  # noqa: SLF001 - for this session
    assert "Could not store" in window._status.text()  # noqa: SLF001


def test_telemetry_toggle_shows_do_not_track_and_checking_it_opts_in(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Under DO_NOT_TRACK the box starts unchecked, since nothing is sent, and checking it opts in.

    A box left checked would claim a send that DO_NOT_TRACK quietly stops.
    """
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    win = gui.MainWindow()
    try:
        action = win._settings_menu._telemetry_action  # noqa: SLF001
        assert action.isChecked() is False
        assert action.isEnabled() is True
        assert "DO_NOT_TRACK" in action.toolTip()

        action.setChecked(True)  # the user opts Photo Tagger in anyway
        assert telemetry.read_gui_pref() is True
        consent = win._settings_menu.consent()  # noqa: SLF001
        assert consent.send is True
        assert consent.reason == telemetry.CONSENT_GUI_OPT_IN
        assert "turned this on here" in " ".join(action.toolTip().split())
    finally:
        win.close()


def test_telemetry_toggle_is_grayed_out_under_an_environment_opt_out(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PHOTO_TAGGER_TELEMETRY=0 cannot be undone from the menu, so the toggle cannot pretend to."""
    monkeypatch.setenv("PHOTO_TAGGER_TELEMETRY", "0")
    win = gui.MainWindow()
    try:
        action = win._settings_menu._telemetry_action  # noqa: SLF001
        assert action.isChecked() is False
        assert action.isEnabled() is False
        assert "PHOTO_TAGGER_TELEMETRY" in action.toolTip()
    finally:
        win.close()


def test_finished_generation_alerts_with_the_status_line(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notification repeats what the window says, so the two never disagree."""
    raised: list[tuple[str, str, bool, bool]] = []
    _use_services(
        window,
        _services(
            notify=lambda title, message, **kwargs: raised.append(
                (title, message, kwargs["enabled"], kwargs["sound"]),
            ),
        ),
    )
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001
    window._settings_menu._notify_sound_action.setChecked(True)  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001

    assert raised == [("Photo Tagger", "Generation finished.", True, True)]


def test_cancelled_generation_raises_no_alert(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whoever pressed Cancel is already at the keyboard and needs no calling back."""
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001
    window.runs._cancelling = True  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001

    assert raised == []


def test_close_flushes_telemetry_beacon(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Closing the window sends the session beacon and waits for it.

    The process exits right after closeEvent; a beacon still on its daemon thread would die with the
    process, so the GUI beacon would be silently lost on every run.
    """
    sent: list[object] = []
    flushed: list[list[object]] = []

    def fake_emit(event: object, **_kwargs: object) -> object:
        sent.append(event)
        return f"thread for {type(event).__name__}"

    monkeypatch.setattr(telemetry, "emit", fake_emit)
    monkeypatch.setattr(telemetry, "flush", lambda threads: flushed.append(list(threads)))
    window.close()

    assert [type(event) for event in sent] == [telemetry.SessionInfo]
    assert sent[0].interface == "gui"  # type: ignore[attr-defined]
    assert flushed == [[None, "thread for SessionInfo"]], "close waits for what it sent"


def test_close_beacon_reports_session_tagged_count_and_fields(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session beacon reports the generated-photo count and both languages."""
    runs: list[telemetry.SessionInfo] = []
    monkeypatch.setattr(telemetry, "emit", lambda run, **_: runs.append(run))
    monkeypatch.setattr(i18n, "current_language", lambda: "pt_BR")

    img_a = _jpeg(tmp_path / "a.jpg")
    img_b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": img_a, "b": img_b})
    for img in (img_a, img_b):
        window.runs._on_file_done(  # noqa: SLF001
            Proposal(
                path=img,
                existing_title=None,
                existing_description=None,
                existing_keywords=KeywordSet(),
                title="T",
                description="D",
                keywords=["K"],
            ),
        )
    window._settings_menu._output_language = "German"  # noqa: SLF001

    window.close()

    assert len(runs) == 1
    assert runs[0].photos_generated == 2  # noqa: PLR2004 - two distinct photos this session
    assert runs[0].output_language == "German"
    assert runs[0].ui_language == "pt_BR"


def test_retry_button_enabled_only_with_failures(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Retry failed starts disabled, lights up on a failure, and resets with the list."""
    assert not window._run_bar.retry_button.isEnabled()  # noqa: SLF001 - nothing failed yet
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    assert not window._run_bar.retry_button.isEnabled()  # noqa: SLF001

    window.runs._on_file_failed(str(img), "boom")  # noqa: SLF001
    assert window._run_bar.retry_button.isEnabled()  # noqa: SLF001

    window.library.clear()
    assert not window._run_bar.retry_button.isEnabled()  # noqa: SLF001


def test_generate_menus_offer_one_time_skip_cache(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Generate split buttons' arrow menus run once without the cache."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001 - so "this photo" has a target

    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **kwargs: calls.append((len(items), kwargs.get("use_cache", True))),
    )
    window._run_bar.generate_menu.actions()[0].trigger()  # noqa: SLF001
    window._detail.generate_menu.actions()[0].trigger()  # noqa: SLF001

    assert calls == [(1, False), (1, False)]


def test_bulk_menu_check_only_and_skip_cache(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Only keeps just the selection checked; the bulk generate can skip the cache."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    c = _jpeg(tmp_path / "c.jpg")
    _add_dir(window, {"a": a, "b": b, "c": c})
    for path in (a, b):
        leaf = window._tree.leaf_for(path)  # noqa: SLF001
        assert leaf is not None
        leaf.setSelected(True)

    menu = window.library._build_tree_context_menu(window._tree.leaf_for(a))  # noqa: SLF001
    assert menu is not None
    actions = {action.text(): action for action in menu.actions() if action.text()}

    actions["Check Only 2 Photos"].trigger()
    assert window._items[str(a)].selected is True  # noqa: SLF001
    assert window._items[str(b)].selected is True  # noqa: SLF001
    assert window._items[str(c)].selected is False  # noqa: SLF001 - not in the selection

    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **kwargs: calls.append((len(items), kwargs.get("use_cache", True))),
    )
    actions["Generate 2 Photos (Skip Cache)"].trigger()
    assert calls == [(2, False)]


def test_generating_status_pluralizes(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One photo reads "1 photo", several read "N photos" (no "(s)" anywhere)."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    _add_dir(window, {"a": a, "b": b})

    window.runs.run_generation([window._items[str(a)]])  # noqa: SLF001
    assert window._status.text() == "Generating 1 photo..."  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001

    window.runs.run_generation(
        [window._items[str(a)], window._items[str(b)]],  # noqa: SLF001
    )
    assert window._status.text() == "Generating 2 photos..."  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001


def test_metadata_scan_worker_emits_each_batch_with_progress(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The worker reports a batch at a time, keyed by path string, and ticks progress for each.

    Emitting per batch is what fills the Tagged column as the read runs, instead of leaving the list
    blank until a whole library has been read.
    """
    paths = [Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")]
    _patch_gui(
        monkeypatch,
        "iter_field_presence",
        # The middle batch stands in for one exiftool could not read at all.
        lambda scanned: (
            metadata.PresenceBatch(1, {} if path.name == "b.jpg" else {path: {FIELD_TITLE}})
            for path in scanned
        ),
    )
    results: list[dict] = []
    ticks: list[tuple[int, int]] = []
    worker = workers.MetadataScanWorker(paths)
    worker.done.connect(results.append)
    worker.progress.connect(lambda done, total: ticks.append((done, total)))

    worker.run()

    assert results == [{"/a.jpg": {FIELD_TITLE}}, {"/c.jpg": {FIELD_TITLE}}]
    assert ticks == [(0, 3), (1, 3), (2, 3), (3, 3)]  # the unread batch still advances the bar


def test_metadata_scan_worker_looks_for_the_sidecar_of_each_photo(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo that ExifTool cannot read may have a sidecar all the same."""
    paths = [_jpeg(tmp_path / f"{name}.jpg") for name in "abc"]
    (tmp_path / "b.xmp").write_text("<x/>", encoding="utf-8")
    _patch_gui(
        monkeypatch,
        "iter_field_presence",
        lambda scanned: (
            metadata.PresenceBatch(len(batch), {}) for batch in batched(scanned, 2, strict=False)
        ),
    )
    found: list[dict[str, bool]] = []
    worker = workers.MetadataScanWorker(paths)
    worker.sidecars.connect(found.append)

    worker.run()

    a, b, c = map(str, paths)
    assert found == [{a: False, b: True}, {c: False}]


def test_the_scan_finds_the_sidecars_without_exiftool(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing ExifTool ended the scan at its first batch, and no photo got its mark."""
    paths = [
        _jpeg(tmp_path / f"{number}.jpg") for number in range(metadata.PRESENCE_BATCH_SIZE + 1)
    ]
    paths[0].with_suffix(".xmp").write_text("<x/>", encoding="utf-8")
    paths[-1].with_suffix(".xmp").write_text("<x/>", encoding="utf-8")

    def missing() -> str:
        message = "exiftool"
        raise FileNotFoundError(message)

    monkeypatch.setattr(metadata.exiftool_io, "find_exiftool", missing)
    found: dict[str, bool] = {}
    worker = workers.MetadataScanWorker(paths)
    worker.sidecars.connect(found.update)

    worker.run()

    assert found.keys() == set(map(str, paths))
    assert [path for path, present in found.items() if present] == [str(paths[0]), str(paths[-1])]


def test_metadata_scan_worker_stops_after_the_batch_in_flight(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping ends the read at the next batch boundary, leaving the rest of the list unread."""
    worker = workers.MetadataScanWorker([Path("/a.jpg"), Path("/b.jpg"), Path("/c.jpg")])

    def batches(scanned: list[Path]) -> Iterator[metadata.PresenceBatch]:
        for path in scanned:
            worker.stop()  # the UI thread pressing Stop while the read is under way
            yield metadata.PresenceBatch(1, {path: set()})

    _patch_gui(monkeypatch, "iter_field_presence", batches)
    results: list[dict] = []
    worker.done.connect(results.append)

    worker.run()

    assert results == [{"/a.jpg": set()}]


def test_metadata_scan_worker_skips_photos_dropped_while_it_reads(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A folder removed mid-scan stops being read, and leaves the progress total behind it.

    Regression test: the scan used to work from the list it was handed, so removing a folder of
    19000 photos out of 19500 still read all 19500 of them, and the bar still counted to 19500.
    """
    keep = [Path("/keep/0.jpg"), Path("/keep/1.jpg")]
    gone = [Path(f"/gone/{index}.jpg") for index in range(3)]
    worker = workers.MetadataScanWorker([keep[0], *gone, keep[1]])

    def batches(scanned: Iterator[Path]) -> Iterator[metadata.PresenceBatch]:
        for path in scanned:
            if path == keep[0]:
                worker.drop(gone)  # the UI thread removing that folder from the list
            yield metadata.PresenceBatch(1, {path: set()})

    _patch_gui(monkeypatch, "iter_field_presence", batches)
    read: list[str] = []
    ticks: list[tuple[int, int]] = []
    worker.done.connect(read.extend)
    worker.progress.connect(lambda done, total: ticks.append((done, total)))

    worker.run()

    assert read == ["/keep/0.jpg", "/keep/1.jpg"]
    assert ticks == [(0, 5), (1, 2), (2, 2)]  # the removed folder leaves the total at once


def test_on_scan_finished_does_not_restart_a_scan_once_closing(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that finishes after closeEvent already ran must not kick off a new one."""
    started: list[object] = []
    monkeypatch.setattr(window._scan, "start", lambda: started.append(1))  # noqa: SLF001
    window._closing = True  # noqa: SLF001

    window._scan._on_finished()  # noqa: SLF001

    assert not started


def test_context_menu_on_failed_photo_offers_retry(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Right-clicking a failed photo leads with Retry, plus reveal and remove actions."""
    import sys as sys_module  # noqa: PLC0415 - platform-dependent expected label.

    from photo_tagger.gui_state.files import reveal_label  # noqa: PLC0415

    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window._items[str(img)].status = FAILED  # noqa: SLF001

    menu = window.library._build_tree_context_menu(window._tree.leaf_for(img))  # noqa: SLF001
    assert menu is not None
    texts = [action.text() for action in menu.actions() if action.text()]

    assert texts[0] == "Retry Generation"
    assert "Generate (Skip Cache)" in texts
    assert reveal_label(sys_module.platform) in texts
    assert "Remove From List" in texts

    window._items[str(img)].save_failed = True  # noqa: SLF001
    menu = window.library._build_tree_context_menu(window._tree.leaf_for(img))  # noqa: SLF001
    assert menu is not None
    # A photo whose save failed has a good proposal: it needs a save, not a retry.
    assert next(action.text() for action in menu.actions() if action.text()) == "Generate"


def test_context_menu_on_folder_skips_generate_actions(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A folder's context menu has no per-photo generate entries."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    menu = window.library._build_tree_context_menu(window._tree.topLevelItem(0))  # noqa: SLF001
    assert menu is not None
    texts = [action.text() for action in menu.actions() if action.text()]
    assert all("Generate" not in text and "Retry" not in text for text in texts)
    assert "Remove From List" in texts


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


def _paired_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    options: GenerateOptions | None = None,
    cache_file: Path | None = None,
    answered: Path | None = None,
) -> tuple[list[Proposal], list[Path], int]:
    """
    Generate a RAW and its JPEG; return the proposals, the files shown, and the model calls.

    Both pair with *answered*, another file of the shot, when there is one.
    """
    services = _stub_generation(monkeypatch)
    raw, jpeg = tmp_path / "IMG_1.NEF", _jpeg(tmp_path / "IMG_1.JPG")
    raw.write_bytes(b"raw")
    pairs = {raw: jpeg} if answered is None else {raw: answered, jpeg: answered}
    shown: list[Path] = []
    calls: list[int] = []

    def _show(path: Path, **_k: object) -> BinaryContent:
        shown.append(path)
        return BinaryContent(data=b"x", media_type="image/jpeg")

    def _answer(**_k: object) -> InferenceResult:
        calls.append(1)
        return InferenceResult(title=f"T{len(calls)}", description="D", keywords=["Eagle"])

    _patch_gui(monkeypatch, "prepare_image_for_agent", _show)
    _patch_gui(monkeypatch, "analyze_image_with_ai", _answer)
    _patch_gui(monkeypatch, "read_content_hash", lambda _p, **_k: None)
    _patch_gui(monkeypatch, "raw_jpeg_pairs", lambda _paths, **_k: pairs)
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [raw, jpeg],
        cache_file=cache_file,
        options=options,
        services=services,
    )
    done: list[Proposal] = []
    worker.file_done.connect(done.append)
    worker.run()
    return done, shown, len(calls)


def test_generate_asks_once_for_a_raw_jpeg_pair(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As in the CLI: the model sees the JPEG once, and both photos get the same proposal."""
    done, shown, calls = _paired_run(monkeypatch, tmp_path)

    assert calls == 1
    assert [path.name for path in shown] == ["IMG_1.JPG"]
    assert [(p.path.name, p.title) for p in done] == [("IMG_1.JPG", "T1"), ("IMG_1.NEF", "T1")]


def test_skip_cache_asks_once_for_a_raw_jpeg_pair(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The JPEG reads past the cache, and its RAW takes that new answer instead of a second one."""
    done, _shown, calls = _paired_run(
        monkeypatch,
        tmp_path,
        options=GenerateOptions(refresh=True),
        cache_file=tmp_path / "cache.sqlite",
    )

    assert calls == 1
    assert {p.title for p in done} == {"T1"}


def test_skip_cache_asks_once_for_a_pair_with_an_answered_file(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both read the pixels of a DNG that a watch tagged before: the second replays the first."""
    dng = tmp_path / "IMG_1.DNG"
    dng.write_bytes(b"a RAW")
    _patch_gui(monkeypatch, "decodes", lambda *_a: True)
    done, shown, calls = _paired_run(
        monkeypatch,
        tmp_path,
        options=GenerateOptions(refresh=True),
        cache_file=tmp_path / "cache.sqlite",
        answered=dng,
    )

    assert (shown, calls) == ([dng], 1)
    assert {p.title for p in done} == {"T1"}


def test_generate_tells_the_watch_which_file_has_the_answer(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window guessed it after the run, and decoded each failed photo on its own thread."""
    earlier = EarlierPhotos()

    _paired_run(monkeypatch, tmp_path, options=GenerateOptions(earlier=earlier))

    assert earlier.snapshot() == (tmp_path / "IMG_1.JPG",)


def test_generate_without_pairing_asks_for_each_file(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pair_raw_jpeg = false keeps the two files apart, as before."""
    _done, _shown, calls = _paired_run(
        monkeypatch,
        tmp_path,
        options=GenerateOptions(pair_raw_jpeg=False),
    )

    assert calls == 2  # noqa: PLR2004 - one call per file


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


def test_cache_toggle_controls_the_active_cache_file(window: gui.MainWindow) -> None:
    """Caching defaults on; unchecking the Settings toggle disables it for new runs."""
    assert window._settings_menu._cache_action.isChecked()  # noqa: SLF001
    assert window._settings_menu.active_cache_file() is not None  # noqa: SLF001
    window._settings_menu._cache_action.setChecked(False)  # noqa: SLF001
    assert window._settings_menu.active_cache_file() is None  # noqa: SLF001


def test_cached_proposal_shows_in_the_status_column(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A proposal replayed from the cache labels its row 'ready (cached)'."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=img,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="T",
            description="D",
            keywords=[],
            from_cache=True,
        ),
    )
    leaf = window._tree.leaf_for(img)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(2) == "ready (cached)"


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


def test_the_hint_of_the_config_reaches_every_photo(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI sent [inference] hint and the window did not, so one config gave two answers."""
    prompts: list[str] = []

    def record(**kwargs: object) -> InferenceResult:
        prompts.append(str(kwargs["user_prompt"]))
        return InferenceResult(title="T", description="D", keywords=[])

    services = _stub_generation(monkeypatch)
    _patch_gui(monkeypatch, "analyze_image_with_ai", record)
    window = gui.MainWindow(raw_config={"inference": {"hint": "All taken in Peru"}})
    paths = [Path("/a.jpg"), Path("/b.jpg")]
    plan = window.runs._generation_plan(  # noqa: SLF001
        "Describe it.",
        use_cache=False,
        trigger=TRIGGER_BATCH,
        paths=paths,
    )
    window.close()
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        paths,
        options=plan.options_for({str(paths[1]): "It is a llama"}, refresh=False),
        services=services,
    )

    worker.run()

    alone, both = prompts
    assert alone.startswith(prompt_with_hint("Describe it.", "All taken in Peru"))
    # The photo's own note comes last: it is about this photo, the other about all of them.
    assert 0 < both.index("All taken in Peru") < both.index("It is a llama")


def test_every_analysis_setting_of_the_config_reaches_the_plan(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """A setting the window forgets runs on its built-in value there, while the CLI follows it."""
    vocabulary_file = tmp_path / "vocabulary.txt"
    vocabulary_file.write_text("Osprey\n", encoding="utf-8")
    sheet = {spec.name for spec in fields(VideoSettings)} - {
        spec.name for spec in fields(VideoScanSettings)
    }
    raw = {
        "provider": {"retries": ANALYSIS_SETTINGS["retries"]},
        # By the names of the settings groups, so a new one fails here until the plan takes it.
        "inference": {"hint": "In Peru"}
        | {
            spec.name: ANALYSIS_SETTINGS[spec.name]
            for spec in fields(InferenceSettings)
            if spec.name != "hint"
        },
        "video": {name: ANALYSIS_SETTINGS[name] for name in sheet},
        "output": {
            "vocabulary": str(vocabulary_file),
            "vocabulary_strict": ANALYSIS_SETTINGS["vocabulary_strict"],
            "max_keywords": ANALYSIS_SETTINGS["max_new_keywords"],
            "max_keyword_depth": ANALYSIS_SETTINGS["max_keyword_depth"],
            "pair_raw_jpeg": False,
        },
    }
    with closing(gui.MainWindow(raw_config=raw)) as window:
        options = window.runs._generation_plan(  # noqa: SLF001
            "Describe it.",
            use_cache=False,
            trigger=TRIGGER_BATCH,
            paths=[],
        ).options

    assert {name: getattr(options, name) for name in ANALYSIS_SETTINGS} == ANALYSIS_SETTINGS
    assert (options.user_prompt, options.run_hint) == ("Describe it.", "In Peru")
    assert options.pair_raw_jpeg is False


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


def test_run_generation_hands_the_vocabulary_to_the_worker(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the Keyword rules dialog set is what the run uses."""
    photo = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": photo})
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path))  # noqa: SLF001
    window._keyword_rules_dialog._strict_box.setChecked(True)  # noqa: SLF001
    monkeypatch.setattr(QThread, "start", lambda *_a, **_k: None)

    window.runs.run_generation([window._items[str(photo)]])  # noqa: SLF001

    worker = window.runs._generate_job.worker  # noqa: SLF001
    assert worker is not None
    assert worker._options.vocabulary is not None  # noqa: SLF001
    assert worker._options.vocabulary.match("ospreys") == "Osprey"  # noqa: SLF001
    assert worker._options.vocabulary_strict is True  # noqa: SLF001


def test_loading_an_unusable_vocabulary_says_why(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A file with no keywords in it is refused, and the window says so rather than writing."""
    empty = tmp_path / "empty.txt"
    empty.write_text("# just a comment\n", encoding="utf-8")

    window._keyword_rules_dialog.load_vocabulary(empty)  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary is None  # noqa: SLF001
    assert "no keywords" in window._status.text()  # noqa: SLF001
    assert "no keywords" in window._keyword_rules_dialog._vocabulary_label.text()  # noqa: SLF001


def test_keyword_rules_build_button_opens_the_vocabulary_builder(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vocabulary can be built from where it is chosen, without a trip through the Tools menu."""
    opened: list[bool] = []
    monkeypatch.setattr(window._builder_dialog, "exec", lambda: opened.append(True))  # noqa: SLF001
    buttons = window._keyword_rules_dialog.findChildren(QPushButton)  # noqa: SLF001

    next(button for button in buttons if button.text() == "Build...").click()

    assert opened == [True]


def test_the_vocabulary_question_goes_to_the_window_when_the_builder_is_closed(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asked over a closed dialog, the question had no window to sit over."""
    dialog = window._builder_dialog  # noqa: SLF001
    parents: list[object] = []

    def ask(parent: object, *_args: object, **_kwargs: object) -> object:
        parents.append(parent)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", ask)
    dialog.hide()

    dialog._on_done("Built.", 5)  # noqa: SLF001

    assert parents == [window]


def test_generation_summary_reports_what_the_vocabulary_changed(
    window: gui.MainWindow,
) -> None:
    """The closing status line of a run names the rejected terms, not just a count."""
    window.runs._chain.vocabulary_mapped = 2  # noqa: SLF001
    window.runs._chain.vocabulary_dropped = {"Tractor": 3}  # noqa: SLF001

    summary = window.runs._generation_summary()  # noqa: SLF001

    assert summary.startswith("Generation finished.")
    assert "2 keywords rewritten" in summary
    assert "Tractor" in summary


def test_harmonizing_makes_a_shoot_agree_with_itself(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two frames of one bird stop landing in the catalog as two keywords."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Osprey"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Ospreys"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001

    assert window.runs._start_harmonize() is True  # noqa: SLF001
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Osprey"]  # noqa: SLF001
    assert "harmonized" in window._status.text()  # noqa: SLF001


@pytest.mark.parametrize("in_batch", [0, 1])
def test_a_chained_harmonization_leaves_photos_outside_its_batch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_batch: int,
) -> None:
    """The chain after a run changes that run's photos, not every proposal in the window."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Osprey"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Ospreys"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    mine, other = (a, b) if in_batch == 0 else (b, a)
    before = list(window._items[str(other)].keywords)  # noqa: SLF001
    window.runs._chain.generated_keys = [str(mine)]  # noqa: SLF001 - a batch of one

    assert window.runs._start_harmonize(announce=False, chained=True)  # noqa: SLF001
    _drain_harmonize(window)

    # One of the two spellings loses the vote; only a photo of the batch may be the one to change.
    assert window._items[str(other)].keywords == before  # noqa: SLF001


def test_cancel_during_a_manual_harmonize_keeps_the_keywords(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel drops what harmonization found, and says so instead of reporting a harmonize."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Osprey"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Ospreys"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001

    window.runs.harmonize_now()
    window.runs.cancel()
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Ospreys"]  # noqa: SLF001
    assert window._status.text().startswith("Cancelled")  # noqa: SLF001
    assert not window.runs.busy()
    assert window.runs._chain_cancelled is False  # noqa: SLF001


def test_harmonize_now_needs_a_session_gap(window: gui.MainWindow) -> None:
    """Without a gap there are no shoots to harmonize, so the window says what to set."""
    window._keyword_rules_dialog._session_gap_box.setValue(0.0)  # noqa: SLF001

    window.runs.harmonize_now()

    assert window.runs._harmonize_job.thread is None  # noqa: SLF001
    assert "session gap" in window._status.text()  # noqa: SLF001


def test_harmonizing_with_nothing_generated_says_so(window: gui.MainWindow) -> None:
    """Harmonization works on proposals, so an empty list is a nudge rather than a no-op."""
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001

    assert window.runs._start_harmonize() is False  # noqa: SLF001
    assert "generate some photos first" in window._status.text()  # noqa: SLF001


def test_a_finished_run_harmonizes_when_a_gap_is_set(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI harmonizes inside the run; the window does it to the proposals, before review."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    window.runs._chain.generated_keys = [str(a), str(b)]  # noqa: SLF001

    window.runs._after_generation()  # noqa: SLF001
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Sunset"]  # noqa: SLF001


def test_a_chained_harmonize_uses_the_gap_its_batch_began_with(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning harmonization off mid-run is for the next batch; this one still harmonizes."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    plan = window.runs._generation_plan(  # noqa: SLF001
        "prompt",
        use_cache=True,
        trigger=TRIGGER_BATCH,
        paths=[a, b],
    )
    batch = [window._items[str(a)], window._items[str(b)]]  # noqa: SLF001
    window.runs._chain.begin(batch, use_cache=True, plan=plan)  # noqa: SLF001
    window._keyword_rules_dialog._session_gap_box.setValue(0.0)  # noqa: SLF001 - changed mid-run

    window.runs._after_generation()  # noqa: SLF001
    _drain_harmonize(window)

    assert window._items[str(b)].keywords == ["Sunset"]  # noqa: SLF001


def test_a_chained_harmonize_keeps_what_the_generation_reported(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no save to carry them, the vocabulary notes must survive the harmonization line."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    batch = [window._items[str(a)], window._items[str(b)]]  # noqa: SLF001
    window.runs._chain.begin(batch, use_cache=True)  # noqa: SLF001
    window.runs._chain.vocabulary_mapped = 2  # noqa: SLF001

    window.runs._after_generation()  # noqa: SLF001
    _drain_harmonize(window)

    text = window._status.text()  # noqa: SLF001
    assert "harmonized" in text
    assert "2 keywords rewritten" in text


def test_a_chained_harmonize_raises_the_alert_when_it_ends(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The alert came at the end of generation, before the harmonization it chained had run."""
    a, b = _two_ready_photos(window, tmp_path, monkeypatch)
    window._items[str(a)].keywords = ["Sunset"]  # noqa: SLF001
    window._items[str(b)].keywords = ["Sunsets"]  # noqa: SLF001
    monkeypatch.setattr("photo_tagger.vocabulary.sessions.read_capture_times", lambda *_a, **_k: {})
    raised: list[str] = []
    _use_services(window, _services(notify=lambda _t, message, **_k: raised.append(message)))
    window._settings_menu._notify_action.setChecked(True)  # noqa: SLF001
    window._keyword_rules_dialog._session_gap_box.setValue(60.0)  # noqa: SLF001
    plan = window.runs._generation_plan(  # noqa: SLF001
        "prompt",
        use_cache=True,
        trigger=TRIGGER_BATCH,
        paths=[a, b],
    )
    batch = [window._items[str(a)], window._items[str(b)]]  # noqa: SLF001
    window.runs._chain.begin(batch, use_cache=True, plan=plan)  # noqa: SLF001

    window.runs._on_generate_finished()  # noqa: SLF001
    assert raised == []  # the shoot is still to be harmonized

    _drain_harmonize(window)
    assert len(raised) == 1
    assert "harmonized" in raised[0]


def test_generating_leaves_saving_to_the_user_by_default(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review-before-write stays the default, so a plain run writes nothing by itself."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._autosave_action.setChecked(False)  # noqa: SLF001
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == []
    assert window._items[str(a)].status == READY  # noqa: SLF001


def test_the_toggle_renames_both_generate_buttons(
    window: gui.MainWindow,
) -> None:
    """A button that is about to write has to say so before it is pressed."""
    assert window._run_bar.generate_button.text() == "Generate Selected"  # noqa: SLF001
    assert window._detail.generate_button.text() == "Generate This Photo"  # noqa: SLF001

    window._autosave_action.setChecked(True)  # noqa: SLF001

    assert window._run_bar.generate_button.text() == "Generate and Save Selected"  # noqa: SLF001
    assert window._detail.generate_button.text() == "Generate and Save This Photo"  # noqa: SLF001
    # And the tooltip spells out what that write covers, the way the Save buttons do.
    assert "keywords" in window._run_bar.generate_button.toolTip()  # noqa: SLF001

    window._autosave_action.setChecked(False)  # noqa: SLF001

    assert window._run_bar.generate_button.text() == "Generate Selected"  # noqa: SLF001


def test_an_unwritable_run_reports_instead_of_saving_nothing(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coming back to a finished batch that wrote nothing must not be a silent surprise."""
    _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )
    options = window._save_options_menu  # noqa: SLF001
    for action in (options.write_title, options.write_description, options.write_keywords):
        action.setChecked(False)

    window.runs._continue_after_run()  # noqa: SLF001

    assert saved == []
    assert "Pick at least one field" in window._status.text()  # noqa: SLF001


def test_an_unattended_run_retries_what_failed_before_saving(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo lost to a model server that blinked must not sit unwritten until someone looks."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])  # both were in the run
    window._items[str(b)].status = FAILED  # noqa: SLF001
    runs: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_k: runs.append([i.path for i in items]),
    )
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._after_generation()  # noqa: SLF001 - the step a finished run takes next

    assert "Retrying 1 photo that failed" in window._status.text()  # noqa: SLF001
    assert saved == []  # the save waits for the retry
    assert window.runs._pass_timer.isActive()  # noqa: SLF001 - the pause before the pass
    window.runs._run_pending_pass()  # noqa: SLF001 - fire the queued pass without its wait
    assert runs == [[b]]


def test_an_unattended_run_asks_again_for_mixed_writing_systems(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second answer usually comes back in one script, and nobody is there to ask for it."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].foreign_terms = ["陶笛"]  # noqa: SLF001
    runs: list[tuple[list[Path], bool]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **kw: runs.append(([i.path for i in items], kw.get("refresh", False))),
    )
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )

    window.runs._after_generation()  # noqa: SLF001

    assert "Retrying 1 photo that mixed writing systems" in window._status.text()  # noqa: SLF001
    assert saved == []  # the save waits for the answer
    window.runs._run_pending_pass()  # noqa: SLF001

    # Refreshed, not cached: the answer it is unhappy with is the one in the cache.
    assert runs == [([b], True)]


def test_a_mixed_photo_whose_second_ask_fails_is_saved_with_its_first_answer(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second ask is a bonus: a server that drops out of it must not cost the photo its save."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    item = window._items[str(b)]  # noqa: SLF001
    item.title, item.foreign_terms = "Decorated陶笛", ["陶笛"]
    window.start_run(JOB_GENERATE, TRIGGER_BATCH, [window._items[str(a)], item])  # noqa: SLF001
    sent = _capture_beacons(monkeypatch)

    def server_down(*_args: object, **_kwargs: object) -> object:
        message = "the server went away"
        raise ProviderError(message)

    _use_services(window, replace(_stub_generation(monkeypatch), create_agent=server_down))
    written: dict[Path, object] = {}

    def fake_write(path: Path, *_args: object, **kwargs: object) -> bool:
        written[path] = kwargs["title"]
        return True

    monkeypatch.setattr(metadata.photo_write, "write_metadata", fake_write)

    window.runs._after_generation()  # noqa: SLF001
    window.runs._pass_timer.stop()  # noqa: SLF001
    window.runs._run_pending_pass()  # noqa: SLF001 - without its wait
    _pump_until(lambda: not window.runs.busy())

    assert written == {a: "T", b: "Decorated陶笛"}
    assert (item.status, item.error) == (SAVED, "")
    assert item.foreign_terms == ["陶笛"]  # still marked for whoever looks later
    assert "Saved 2 of 2" in window._status.text()  # noqa: SLF001
    [run] = sent
    # Telemetry must not count the photo as failed either.
    assert (run.gui.mixed_pass, run.gui.saved) == (1, 2)
    assert (run.failure_count, run.failure_kinds) == (0, "")


def test_a_fix_typed_during_the_pause_keeps_its_photo_out_of_the_extra_pass(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The open pane holds uncommitted text: the pass must look at it, or it overwrites the fix."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    item = window._items[str(b)]  # noqa: SLF001
    item.title = "Decorated陶笛"
    item.foreign_terms = ["陶笛"]
    _select(window, window._tree.leaf_for(b))  # noqa: SLF001
    runs: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda items, **_kw: runs.append([i.path for i in items]),
    )
    monkeypatch.setattr(window.runs.saves, "write", lambda _items: None)

    window.runs._after_generation()  # noqa: SLF001
    window._detail._title.setText("Decorated Ocarina")  # noqa: SLF001 - typed in the 5 s pause
    window.runs._run_pending_pass()  # noqa: SLF001

    assert runs == []
    assert item.title == "Decorated Ocarina"


def test_an_automatic_retry_keeps_what_was_typed_since_the_batch_began(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry noted the edit as its own start, so the answer replaced it and was saved."""
    a, _b = _two_ready_photos(window, tmp_path, monkeypatch)
    item = window._items[str(a)]  # noqa: SLF001
    window.runs._mark_items_working([item])  # noqa: SLF001
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    window._detail._title.setText("Typed by hand")  # noqa: SLF001
    window._detail.commit()  # noqa: SLF001
    item.status = FAILED

    window.runs._mark_items_working([item])  # noqa: SLF001 - the retry pass
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Model title",
            description="Desc.",
            keywords=["Eagle"],
        ),
    )

    assert item.title == "Typed by hand"
    assert "title" in item.edited_fields


def test_the_failed_pass_runs_before_the_mixed_script_one(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo that failed has no text yet, so its retry can only make more work for the other."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(a)].foreign_terms = ["陶笛"]  # noqa: SLF001
    window._items[str(b)].status = FAILED  # noqa: SLF001

    chain = window.runs._chain  # noqa: SLF001
    wants_save = window.runs.wants_chained_save()
    assert chain.next_pass(window._items, wants_save=wants_save) == RERUN_FAILED  # noqa: SLF001
    chain.passes_done.add(RERUN_FAILED)  # as starting it would
    assert chain.next_pass(window._items, wants_save=wants_save) == RERUN_MIXED_SCRIPT  # noqa: SLF001


def test_a_reviewed_run_leaves_the_mixed_script_call_to_you(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed script is right when the photo shows the text, and only you can tell."""
    a, _b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._autosave_action.setChecked(False)  # noqa: SLF001
    _begin_batch(window, [str(a)])
    window._items[str(a)].foreign_terms = ["陶笛"]  # noqa: SLF001

    assert window.runs._start_extra_pass() is False  # noqa: SLF001


def test_the_retry_pass_keeps_the_batch_tallies(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The closing line is the batch's, so a second pass over two photos must not reset it."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    services = _stub_generation(monkeypatch)
    _use_services(window, services)  # so the background worker does no real I/O
    _begin_batch(window, [str(a), str(b)])
    window.runs._chain.vocabulary_mapped = 7  # noqa: SLF001 - what the first pass rewrote

    window.runs.run_generation([window._items[str(b)]], extra_pass=True)  # noqa: SLF001

    assert window.runs._chain.vocabulary_mapped == 7  # noqa: SLF001, PLR2004 - still the batch's tally
    assert window.runs._generated_keys == [str(a), str(b)]  # noqa: SLF001
    window.runs._teardown_thread()  # noqa: SLF001 - join the worker thread the pass started


def test_the_retry_pass_happens_once_per_batch(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that is simply down must not turn one batch into an endless loop."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].status = FAILED  # noqa: SLF001
    monkeypatch.setattr(window.runs, "run_generation", lambda _items, **_k: None)

    assert window.runs._start_extra_pass() is True  # noqa: SLF001
    # Still failing, but that was its one go.
    assert window.runs._start_extra_pass() is False  # noqa: SLF001

    # A fresh run is a fresh batch, so it gets its own passes again.
    _begin_batch(window, [str(a), str(b)])
    assert window.runs._start_extra_pass() is True  # noqa: SLF001


def test_a_reviewed_run_leaves_retrying_to_the_retry_button(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the toggle off you are at the keyboard, so a second round of calls is your call."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    window._autosave_action.setChecked(False)  # noqa: SLF001
    _begin_batch(window, [str(a), str(b)])
    window._items[str(b)].status = FAILED  # noqa: SLF001

    assert window.runs._start_extra_pass() is False  # noqa: SLF001


def test_an_extra_pass_carries_on_when_its_photos_are_gone(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chain must reach the save even if the photos it queued left the list meanwhile."""
    a, b = _ready_pair_for_autosave(window, tmp_path, monkeypatch)
    _begin_batch(window, [str(a), str(b)])
    saved: list[list[Path]] = []
    monkeypatch.setattr(
        window.runs.saves,
        "write",
        lambda items: saved.append([i.path for i in items]),
    )
    window.runs._chain.passes_done = set(EXTRA_PASSES)  # noqa: SLF001 - both passes already ran
    window.runs._pending_pass = "failed"  # noqa: SLF001 - the pass the pause was for

    window.runs._run_pending_pass()  # noqa: SLF001

    assert saved == [[a, b]]


def test_vocabulary_build_worker_reports_an_empty_library(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library with no keywords cannot seed a vocabulary, and no file is written."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: KeywordCensus())
    output = tmp_path / "vocabulary.txt"
    worker = workers.VocabularyBuildWorker([Path("/a.jpg")], None, output, rules=TrimRules())
    failures: list[str] = []
    worker.failed.connect(failures.append)

    worker.run()

    assert "No keywords found" in failures[0]
    assert not output.exists()


def test_vocabulary_build_worker_organizes_when_asked(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optional model pass runs with the chosen provider, and says so in the file."""
    _patch_gui(monkeypatch, "census_from_photos", lambda *_a, **_k: _census())
    passed: dict[str, object] = {}

    def fake_organize(result: object, **kwargs: object) -> tuple[object, OrganizeStats]:
        passed.update(kwargs)
        return result, OrganizeStats(model_name="qwen-vl", categories=["Animal"], grouped=1)

    _patch_gui(monkeypatch, "organize", fake_organize)
    output = tmp_path / "vocabulary.txt"
    worker = workers.VocabularyBuildWorker(
        [Path("/a.jpg")],
        None,
        output,
        rules=TrimRules(min_uses=2),
        organize_workers=3,
        provider="lmstudio",
        model="qwen-vl",
    )

    worker.run()

    assert passed["workers"] == 3  # noqa: PLR2004 - the value the dialog was set to
    assert passed["provider_name"] == "lmstudio"
    assert "# Organized by qwen-vl" in output.read_text(encoding="utf-8")


def test_changing_the_metadata_language_reloads_the_vocabulary(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plural folding is English-only, so the lookup index has to be rebuilt for a new language."""
    # The file has to exist: find_config_file ignores a $PHOTO_TAGGER_CONFIG that points at
    # nothing, and the window then falls back to the real ~/.config/photo-tagger/config.toml,
    # which this test would rewrite on the developer's own machine.
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    window._keyword_rules_dialog.load_vocabulary(_keyword_file(tmp_path, "Landschaft\n"))  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary.fold_plurals is True  # noqa: SLF001

    window._settings_menu.set_output_language("German")  # noqa: SLF001

    assert window._keyword_rules_dialog.vocabulary is not None  # noqa: SLF001
    assert window._keyword_rules_dialog.vocabulary.fold_plurals is False  # noqa: SLF001


def test_viewer_cache_holds_one_photo_at_a_time(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The viewer's decode is kept for the last photo only, so long sessions do not grow."""
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": a, "b": b})

    opened = _opened_viewers(monkeypatch)
    for path in (a, b, b):
        _select(window, window._tree.leaf_for(path))  # noqa: SLF001
        window._detail.preview.clicked.emit()  # noqa: SLF001
        _drain_viewer(window)
        assert window._detail.preview._viewer_cache[0] == str(path)  # noqa: SLF001
    assert [title for title, _width in opened] == ["a.jpg", "b.jpg", "b.jpg"]

    # Removing the cached photo drops its pixmap with it.
    window.library.remove_items([str(b)])
    assert window._detail.preview._viewer_cache is None  # noqa: SLF001


def test_retry_stays_off_while_a_chain_holds_the_window(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A click in the pause before an extra pass would be ignored, so the button says so."""
    img = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": img})
    window._items[str(img)].status = FAILED  # noqa: SLF001
    window._run_bar.retry_button.setEnabled(False)  # noqa: SLF001
    window.runs._pending_pass = RERUN_FAILED  # noqa: SLF001

    window.update_status()
    window.runs._pending_pass = None  # noqa: SLF001

    assert window._run_bar.retry_button.isEnabled() is False  # noqa: SLF001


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


def test_the_closing_line_counts_only_the_run_s_mixed_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A photo flagged by an earlier run is not this run's to report."""
    old = _jpeg(tmp_path / "a.jpg")
    new = _jpeg(tmp_path / "b.jpg")
    window.library.add_inputs([old, new])
    window._items[str(old)].foreign_terms = ["陶笛"]  # noqa: SLF001
    window.runs._generated_keys = [str(new)]  # noqa: SLF001

    assert "mix" not in window.runs._generation_notes()  # noqa: SLF001


def test_select_by_status_isolates_the_mixed_script_photos(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """The route the run's closing line names: Check Only > Status > Mixed writing systems."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": flagged, "b": clean})
    window._items[str(flagged)].foreign_terms = ["陶笛"]  # noqa: SLF001

    status = _select_submenu(window, "Check Only").actions()[1].menu()
    entry = next(a for a in status.actions() if a.text() == "Mixed writing systems")
    entry.trigger()

    assert window._items[str(flagged)].selected is True  # noqa: SLF001
    assert window._items[str(clean)].selected is False  # noqa: SLF001


def test_the_grid_can_show_only_the_mixed_script_photos(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folder grid offers the same filter, so a visual pass over a shoot works too."""
    flagged = _jpeg(tmp_path / "a.jpg")
    clean = _jpeg(tmp_path / "b.jpg")
    monkeypatch.setattr(window._folder_grid, "_start_thumbs", lambda _paths: None)  # noqa: SLF001
    _add_dir(window, {"a": flagged, "b": clean})
    window._items[str(flagged)].foreign_terms = ["陶笛"]  # noqa: SLF001
    _select(window, window._tree.topLevelItem(0))  # noqa: SLF001 - folder -> grid

    combo = window._folder_grid._filter_combo  # noqa: SLF001
    combo.setCurrentIndex(combo.findData(FILTER_MIXED_SCRIPT))

    assert _grid_order(window) == ["a.jpg"]


def test_the_status_column_marks_a_mixed_script_photo(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """A flagged row can be found by scrolling, and hovering it names the words."""
    flagged = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": flagged})
    item = window._items[str(flagged)]  # noqa: SLF001
    item.status = READY
    item.foreign_terms = ["陶笛"]
    window.refresh_status_cell(item)

    leaf = window._tree.leaf_for(flagged)  # noqa: SLF001
    assert leaf is not None
    assert leaf.text(COL_STATUS) == "ready ⚠"
    assert "陶笛" in leaf.toolTip(COL_STATUS)


def test_worker_rests_between_photos_when_paced(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paced run rests at photo boundaries and tells the window each time."""
    services = _stub_generation(monkeypatch)
    rests: list[str] = []
    paths = [Path(f"/photo{i}.jpg") for i in range(_PACED_PHOTOS)]
    # Every window is over as soon as it starts, so each photo boundary earns a rest. The rests
    # themselves are near-instant: half of nothing worked is nothing owed.
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        paths,
        options=GenerateOptions(pacing=PacingPlan(duty_percent=50, work_seconds=0.0)),
        services=services,
    )
    proposals: list[Proposal] = []
    worker.file_done.connect(proposals.append)
    worker.resting.connect(rests.append)

    worker.run()

    assert len(proposals) == _PACED_PHOTOS
    # One announcement per rest, each followed by the blank that hands the status line back.
    assert rests.count("") == _PACED_PHOTOS - 1
    assert any("works 50%" in text for text in rests)


def test_worker_stop_wakes_a_run_that_is_resting(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop ends the rest at once instead of leaving the user to wait it out."""
    services = _stub_generation(monkeypatch)
    paths = [Path("/a.jpg"), Path("/b.jpg")]
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        paths,
        options=GenerateOptions(
            pacing=PacingPlan(duty_percent=1, work_seconds=0.0, max_pause_seconds=3600),
        ),
        services=services,
    )
    proposals: list[Proposal] = []
    worker.file_done.connect(proposals.append)
    worker.resting.connect(lambda _text: worker.stop())

    worker.run()

    # The first photo went through; the rest that followed was cancelled, so the second never ran.
    assert len(proposals) == 1


def test_worker_without_pacing_never_rests(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run with no plan never rests, so nothing new sits between two photos."""
    services = _stub_generation(monkeypatch)
    rests: list[str] = []
    worker = workers.GenerateWorker(
        "lmstudio",
        "m",
        None,
        [Path("/a.jpg"), Path("/b.jpg")],
        services=services,
    )
    worker.resting.connect(rests.append)

    worker.run()

    assert rests == []


def test_window_paces_a_run_from_the_config_file(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A [pacing] table paces the window's runs, exactly as it paces the CLI's."""
    config = tmp_path / "config.toml"
    config.write_text("[pacing]\nduty = 70\nbattery_floor = 30\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    window = gui.MainWindow()
    try:
        assert window._pacing_dialog.plan.duty_percent == 70  # noqa: SLF001, PLR2004 - window state.
        assert window._pacing_dialog.plan.battery_floor == 30  # noqa: SLF001, PLR2004 - window state.
    finally:
        window.close()


def test_pacing_dialog_edits_the_plan_the_next_run_follows(window: gui.MainWindow) -> None:
    """Editing a spin box changes the plan, so the next Generate rests by it."""
    window._pacing_dialog._duty_spin.setValue(70)  # noqa: SLF001 - the dialog's own widget.
    window._pacing_dialog._battery_floor_spin.setValue(30)  # noqa: SLF001 - the dialog's own widget.
    window._pacing_dialog._work_minutes_spin.setValue(5.0)  # noqa: SLF001 - the dialog's own widget.

    plan = window._pacing_dialog.plan  # noqa: SLF001 - window state.
    assert plan.duty_percent == 70  # noqa: PLR2004 - the value under test.
    assert plan.battery_floor == 30  # noqa: PLR2004 - the value under test.
    assert plan.work_seconds == 300  # noqa: PLR2004 - five minutes, in seconds.
    assert plan.rests is True


def test_pacing_dialog_starts_from_the_config_file(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spin boxes open on what the config file says, not on the built-in defaults."""
    config = tmp_path / "config.toml"
    config.write_text("[pacing]\nduty = 80\nwork_minutes = 2.5\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    paced = gui.MainWindow()
    try:
        assert paced._pacing_dialog._duty_spin.value() == 80  # noqa: SLF001, PLR2004 - the dialog's widget.
        assert paced._pacing_dialog._work_minutes_spin.value() == 2.5  # noqa: SLF001, PLR2004 - ditto.
    finally:
        paced.close()


def test_pacing_dialog_greys_out_the_windows_until_something_rests(
    window: gui.MainWindow,
) -> None:
    """
    An unconfigured window shows the rest fields as inert, because nothing rests.

    The two windows describe the shape of a rest, so with a full duty cycle and no battery floor
    they have nothing to shape, and a dialog that let them be edited would imply a run pauses when
    it does not.
    """
    assert window._pacing_dialog._work_minutes_spin.isEnabled() is False  # noqa: SLF001 - the dialog's widget.
    assert window._pacing_dialog._max_pause_spin.isEnabled() is False  # noqa: SLF001 - the dialog's widget.

    window._pacing_dialog._duty_spin.setValue(70)  # noqa: SLF001 - the dialog's widget.

    assert window._pacing_dialog._work_minutes_spin.isEnabled() is True  # noqa: SLF001 - the dialog's widget.
    assert window._pacing_dialog._max_pause_spin.isEnabled() is True  # noqa: SLF001 - the dialog's widget.


def test_pacing_dialog_battery_floor_alone_enables_the_windows(window: gui.MainWindow) -> None:
    """Watching the battery is a reason to rest too, so the windows come alive for it."""
    window._pacing_dialog._battery_floor_spin.setValue(30)  # noqa: SLF001 - the dialog's widget.

    assert window._pacing_dialog._work_minutes_spin.isEnabled() is True  # noqa: SLF001 - the dialog's widget.


def test_pacing_dialog_summary_follows_the_settings(window: gui.MainWindow) -> None:
    """
    The line under the fields describes the plan as it stands, not as it shipped.

    Regression test: it was a fixed sentence saying a run works flat out, which stayed on screen
    after the duty cycle had been turned down and flatly contradicted the fields above it.
    """
    assert "works flat out" in window._pacing_dialog._pacing_preview.text()  # noqa: SLF001 - the dialog's widget.

    window._pacing_dialog._duty_spin.setValue(90)  # noqa: SLF001 - the dialog's widget.

    summary = window._pacing_dialog._pacing_preview.text()  # noqa: SLF001 - the dialog's widget.
    assert "works flat out" not in summary
    assert "Works 90% of the time" in summary


def test_pacing_dialog_keeps_the_resume_level_above_the_floor(window: gui.MainWindow) -> None:
    """
    A resume level at or below the floor cannot be expressed, so it cannot surprise anyone.

    Regression test: both fields accepted 10, and the run then resumed at 25 because the plan
    substitutes a level above the floor. The dialog said one thing and the run did another.
    """
    floor = window._pacing_dialog._battery_floor_spin  # noqa: SLF001 - the dialog's widget.
    resume = window._pacing_dialog._battery_resume_spin  # noqa: SLF001 - the dialog's widget.
    assert resume.isEnabled() is False  # nothing to resume from yet

    floor.setValue(10)

    assert resume.isEnabled() is True
    assert resume.minimum() == 11  # noqa: PLR2004 - one above the floor.
    assert resume.value() == 25  # noqa: PLR2004 - the margin the CLI would have picked.
    assert window._pacing_dialog.plan.resume_percent == 25  # noqa: SLF001, PLR2004 - what the run does.

    # Typing something too low is not possible: the spin box floor holds it up.
    resume.setValue(5)
    assert resume.value() == 11  # noqa: PLR2004 - clamped, not silently reinterpreted.


def test_pacing_dialog_carries_the_resume_level_up_with_the_floor(window: gui.MainWindow) -> None:
    """Raising the floor past the resume level takes the resume level with it."""
    window._pacing_dialog._battery_floor_spin.setValue(10)  # noqa: SLF001 - the dialog's widget.
    window._pacing_dialog._battery_resume_spin.setValue(20)  # noqa: SLF001 - the dialog's widget.

    window._pacing_dialog._battery_floor_spin.setValue(50)  # noqa: SLF001 - the dialog's widget.

    assert window._pacing_dialog._battery_resume_spin.value() == 65  # noqa: SLF001, PLR2004 - floor plus margin.


def test_pacing_dialog_clears_the_resume_level_when_the_floor_goes(window: gui.MainWindow) -> None:
    """Dropping the floor back to zero puts the resume field back to its inert state."""
    window._pacing_dialog._battery_floor_spin.setValue(30)  # noqa: SLF001 - the dialog's widget.

    window._pacing_dialog._battery_floor_spin.setValue(0)  # noqa: SLF001 - the dialog's widget.

    assert window._pacing_dialog._battery_resume_spin.value() == 0  # noqa: SLF001 - nothing to resume from.
    assert window._pacing_dialog._battery_resume_spin.isEnabled() is False  # noqa: SLF001 - the dialog's widget.


def test_pacing_dialog_warns_about_a_floor_near_full_instead_of_moving_it(
    window: gui.MainWindow,
) -> None:
    """
    A floor in the nineties is kept as typed and flagged, not quietly replaced.

    A plugged-in laptop is rarely brim full (optimized charging parks it around 80), so "rest below
    99%" means resting after almost every window. That is worth saying and not worth overruling:
    silently returning a different number is the same trick the resume level used to play.
    """
    floor = window._pacing_dialog._battery_floor_spin  # noqa: SLF001 - the dialog's widget.
    assert floor.maximum() == MAX_BATTERY_FLOOR

    floor.setValue(99)

    assert floor.value() == 99  # noqa: PLR2004 - exactly what was typed.
    assert MIXED_SCRIPT_MARK in window._pacing_dialog._pacing_preview.text()  # noqa: SLF001 - the dialog's widget.


def test_pacing_dialog_does_not_warn_about_an_ordinary_floor(window: gui.MainWindow) -> None:
    """A floor anyone would actually use carries no warning."""
    window._pacing_dialog._battery_floor_spin.setValue(30)  # noqa: SLF001 - the dialog's widget.

    assert MIXED_SCRIPT_MARK not in window._pacing_dialog._pacing_preview.text()  # noqa: SLF001 - the widget.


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


def test_the_steps_a_generation_still_owes_keep_the_window_busy(window: gui.MainWindow) -> None:
    """
    The pause before an extra pass, and harmonization, belong to the run that just ended.

    A click or a watch batch landing there used to start a run the chain then carried on inside.
    """
    assert window.runs.busy() is False
    window.runs._pending_pass = "failed"  # noqa: SLF001
    assert window.runs.busy() is True
    window.runs._pending_pass = None  # noqa: SLF001
    window.runs._harmonize_job.thread = object()  # type: ignore[assignment]  # noqa: SLF001
    try:
        assert window.runs.busy() is True
    finally:
        window.runs._harmonize_job.thread = None  # noqa: SLF001


def test_an_extra_pass_follows_the_batch_choice_to_skip_the_cache(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After Skip Cache, the retry pass must not replay the cached answer the user skipped."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    item = window._items[str(img)]  # noqa: SLF001
    item.status = FAILED
    window._autosave_action.setChecked(True)  # noqa: SLF001 - the passes serve a chained save
    _begin_batch(window, [str(img)])
    window.runs._chain.batch_uses_cache = False  # noqa: SLF001
    window.runs._pending_pass = "failed"  # noqa: SLF001 - the retry pass (RERUN_FAILED)
    runs: list[dict[str, object]] = []
    monkeypatch.setattr(
        window.runs,
        "run_generation",
        lambda _items, **kwargs: runs.append(kwargs),
    )

    window.runs._run_pending_pass()  # noqa: SLF001

    assert runs
    assert runs[0]["use_cache"] is False


def test_cancel_during_the_pause_ends_the_chain(window: gui.MainWindow) -> None:
    """Cancel between the chain's steps runs no pass and no save, and frees the buttons."""
    window.runs._pending_pass = "failed"  # noqa: SLF001
    window.runs._pass_timer.start()  # noqa: SLF001 - the pause the pass waits out
    window.runs._hold_for_chain()  # noqa: SLF001
    assert not window._run_bar.generate_button.isEnabled()  # noqa: SLF001
    assert window._run_bar.cancel_button.isEnabled()  # noqa: SLF001

    window.runs.cancel()

    assert window.runs._pending_pass is None  # noqa: SLF001
    # Stopped, so it cannot start the pass of a run begun within the pause.
    assert not window.runs._pass_timer.isActive()  # noqa: SLF001
    assert window.runs.busy() is False
    assert window._run_bar.generate_button.isEnabled()  # noqa: SLF001
    window.runs._run_pending_pass()  # noqa: SLF001 - the timer firing later changes nothing
    assert window.runs.busy() is False


def test_remove_waits_for_the_run_in_flight(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save writes from its own job list, so Remove waits for it, as Clear does."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    window.runs._pending_pass = "failed"  # noqa: SLF001 - any busy phase will do

    window.library.remove_items([str(img)])

    assert str(img) in window._items  # noqa: SLF001
    assert "Cancel the run in flight" in window._status.text()  # noqa: SLF001
    window.runs._pending_pass = None  # noqa: SLF001


def test_enter_in_the_hint_field_during_a_run_says_to_wait(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hint field stays live while a run holds the window: Enter must not do nothing quietly."""
    img = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=[])
    _add_dir(window, {"a": img})
    _select(window, window._tree.leaf_for(img))  # noqa: SLF001
    window.runs._pending_pass = "failed"  # noqa: SLF001 - any busy phase will do

    window._detail._hint.returnPressed.emit()  # noqa: SLF001

    assert "Wait for the run in progress" in window._status.text()  # noqa: SLF001
    window.runs._pending_pass = None  # noqa: SLF001


def test_a_generation_sends_one_run_beacon_when_it_ends(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate on two photos: one run beacon at the end, with its trigger and its counts."""
    sent = _capture_beacons(monkeypatch)
    services = _stub_generation(monkeypatch)
    _use_services(window, services)
    a = _jpeg(tmp_path / "a.jpg")
    b = _jpeg(tmp_path / "b.jpg")
    _add_dir(window, {"a": a, "b": b})
    window._items[str(a)].hint = "The bird is an eagle"  # noqa: SLF001

    window.runs.generate()
    _drain_generation(window)

    runs = [event for event in sent if isinstance(event, telemetry.RunInfo)]
    assert len(runs) == 1
    run = runs[0]
    assert (run.job, run.trigger, run.batch_size, run.success_count) == ("generate", "batch", 2, 2)
    assert run.outcome == telemetry.OUTCOME_OK
    assert run.gui is not None
    assert run.gui.hinted == 1
    assert run.settings is not None
    assert run.settings.cache is True
    assert window._usage.features["generate"] == 1  # noqa: SLF001


def test_closing_mid_run_reports_the_run_cancelled_and_then_the_session(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window closed while a run is open sends that run as cancelled before the session."""
    sent: list[object] = []
    monkeypatch.setattr(telemetry, "emit", lambda event, **_k: sent.append(event) or event)
    flushed: list[list[object]] = []
    monkeypatch.setattr(telemetry, "flush", lambda threads: flushed.append(list(threads)))
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    window.start_run("generate", "batch", [window._items[str(a)]])  # noqa: SLF001

    window.close()

    assert [type(event) for event in sent] == [telemetry.RunInfo, telemetry.SessionInfo]
    assert sent[0].outcome == telemetry.OUTCOME_CANCELLED  # type: ignore[attr-defined]
    assert flushed == [sent]


def test_the_launch_beacon_describes_the_screen(
    window: gui.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window opening reports its startup time, settings, and display facts."""
    sent = _capture_beacons(monkeypatch)
    window.report_launch(1.25)
    launch = sent[0]
    assert isinstance(launch, telemetry.LaunchInfo)
    assert launch.startup_seconds == 1.25  # noqa: PLR2004 - what was passed
    assert launch.display is not None
    assert launch.display.qt_version
    assert "x" in launch.display.screen
    assert launch.settings is not None


def test_harmonized_keywords_do_not_count_as_edits(
    window: gui.MainWindow,
    tmp_path: Path,
) -> None:
    """Shoot harmonization rewrites the proposal itself, so a save does not see a manual edit."""
    a = _jpeg(tmp_path / "a.jpg")
    _add_dir(window, {"a": a})
    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="T",
            description="D",
            keywords=["Ospreys"],
        ),
    )
    window.runs._on_harmonize_done(  # noqa: SLF001
        HarmonizeResult(keywords={str(a): ["Osprey"]}, sessions=1),
    )
    item = window._items[str(a)]  # noqa: SLF001
    assert item.keywords == ["Osprey"]
    assert item.proposal is not None
    assert list(item.proposal.keywords) == ["Osprey"]


@pytest.mark.parametrize("content", [None, "  \n"], ids=["missing", "empty"])
def test_gui_missing_prompt_file_warns_and_aborts_generation(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
) -> None:
    """
    A configured prompt_file that cannot be read, or is empty, warns and stops generation cleanly.

    An empty one used to send the default prompt without a word, where the CLI stops on it.
    """
    missing = tmp_path / "missing_prompt.txt"
    if content is not None:
        missing.write_text(content, encoding="utf-8")
    raw = {"artifacts": {"prompt_file": str(missing)}}
    w = gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))
    try:
        img = _jpeg(tmp_path / "a.jpg")
        _stub_reads(monkeypatch, keywords=[])
        _add_dir(w, {"a": img})
        warnings: list[tuple[object, ...]] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))

        w.runs.run_generation([w._items[str(img)]])  # noqa: SLF001

        assert len(warnings) == 1
        assert w.runs._generate_job.thread is None  # noqa: SLF001
        assert w._items[str(img)].status == PENDING  # noqa: SLF001
    finally:
        w.close()


def test_generate_waits_for_a_vocabulary_that_cannot_be_read(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without it, free keywords went to photos meant for its terms only; the CLI stops too."""
    raw = {"output": {"vocabulary": str(tmp_path / "keywords.txt"), "vocabulary_strict": True}}
    w = gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))
    try:
        img = _jpeg(tmp_path / "a.jpg")
        _stub_reads(monkeypatch, keywords=[])
        _use_services(w, _stub_generation(monkeypatch))
        _add_dir(w, {"a": img})
        item = w._items[str(img)]  # noqa: SLF001
        warnings: list[tuple[object, ...]] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))

        w.runs.run_generation([item])

        assert not w.runs.busy()
        assert item.status == PENDING
        assert len(warnings) == 1
        assert "keywords.txt" in str(warnings[0][2])
        assert "Clear" in str(warnings[0][2])

        _keyword_file(tmp_path, "Eagle\n")  # the drive is back
        w.runs.run_generation([item])
        _drain_generation(w)

        assert item.keywords == ["Eagle"]
        assert len(warnings) == 1
    finally:
        monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
        w.close()


def test_an_extra_pass_without_its_prompt_file_ends_the_run(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window comes back, the run's beacon closes, and the watch takes what it queued."""
    w = _window_with_missing_prompt(tmp_path)
    try:
        img = _jpeg(tmp_path / "a.jpg")
        _stub_reads(monkeypatch, keywords=[])
        _add_dir(w, {"a": img})
        monkeypatch.setattr(QMessageBox, "warning", lambda *_a: None)
        item = w._items[str(img)]  # noqa: SLF001
        item.status = FAILED
        w._autosave_action.setChecked(True)  # noqa: SLF001 - the passes serve a chained save
        w.runs._chain.begin([item], use_cache=True, autosave=True)  # noqa: SLF001
        w.start_run(JOB_GENERATE, TRIGGER_BATCH, [item])
        assert w.runs._start_extra_pass()  # noqa: SLF001
        w.runs._hold_for_chain()  # noqa: SLF001
        taken: list[bool] = []
        monkeypatch.setattr(w._watch, "take_queued", lambda: taken.append(True))  # noqa: SLF001

        w.runs._pass_timer.stop()  # noqa: SLF001
        w.runs._run_pending_pass()  # noqa: SLF001

        assert not w.runs.busy()
        assert w._run_bar.generate_button.isEnabled()  # noqa: SLF001
        assert w._usage.run is None  # noqa: SLF001
        assert taken == [True]
    finally:
        w.close()


def test_gui_telemetry_reports_configured_inference_and_prompt_settings(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """GUI telemetry reflects [inference], retries, max_keywords, and prompt_file from config."""
    prompt_file = tmp_path / "custom.txt"
    prompt_file.write_text("Custom prompt", encoding="utf-8")
    raw = {
        "provider": {"retries": 5},
        "inference": {"temperature": 0.25, "jpeg_quality": 92, "max_tokens": 1024},
        "output": {"max_keywords": 12},
        "artifacts": {"prompt_file": str(prompt_file)},
    }
    w = gui.MainWindow(raw_config=raw, defaults=load_defaults(raw))
    try:
        snap = w._telemetry.telemetry_settings()  # noqa: SLF001
        assert snap.retries == 5  # noqa: PLR2004
        assert w._builder_dialog._retries == 5  # noqa: SLF001, PLR2004
        assert snap.temperature == pytest.approx(0.25)
        assert snap.jpeg_quality == 92  # noqa: PLR2004
        assert snap.max_tokens == 1024  # noqa: PLR2004
        assert snap.max_keywords == 12  # noqa: PLR2004
        assert snap.custom_prompt is True
    finally:
        w.close()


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


def test_the_vocabulary_build_retries_as_often_as_generation_when_unset(
    qapp: QApplication,
) -> None:
    """Without [provider] retries the build keeps the window's count, not the CLI's default."""
    w = gui.MainWindow(raw_config={}, defaults=load_defaults({}))
    try:
        assert w._builder_dialog._retries == GUI_GENERATE_RETRIES  # noqa: SLF001
        assert w._telemetry.telemetry_settings().retries == GUI_GENERATE_RETRIES  # noqa: SLF001
    finally:
        w.close()


def test_typing_in_the_open_photo_survives_its_proposal(
    window: gui.MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proposal of the open photo overwrote the title being typed while the run went on."""
    a = _jpeg(tmp_path / "a.jpg")
    _stub_reads(monkeypatch, keywords=["Beach"])
    _add_dir(window, {"a": a})
    _select(window, window._tree.leaf_for(a))  # noqa: SLF001
    item = window._items[str(a)]  # noqa: SLF001
    window.runs._edits_at_start[str(a)] = item.edit_revision  # noqa: SLF001 - the run starts
    window._detail._title.setText("Mine")  # noqa: SLF001 - typed during the run

    window.runs._on_file_done(  # noqa: SLF001
        Proposal(
            path=a,
            existing_title=None,
            existing_description=None,
            existing_keywords=KeywordSet(),
            title="Theirs",
            description="A beach.",
            keywords=["Sand"],
        ),
    )

    assert window._detail._title.text() == "Mine"  # noqa: SLF001
    assert item.title == "Mine"
    assert item.description == "A beach."


def test_a_run_holds_back_the_connection_test_and_the_model_list(window: gui.MainWindow) -> None:
    """A second model request beside the run's competes for a local server."""
    window.runs.set_running(running=True)
    assert not window._connection_bar.test_action.isEnabled()  # noqa: SLF001
    assert not window._connection_bar._refresh_button.isEnabled()  # noqa: SLF001
    window.runs.set_running(running=False)
    assert window._connection_bar.test_action.isEnabled()  # noqa: SLF001
    assert window._connection_bar._refresh_button.isEnabled()  # noqa: SLF001
    window.runs._hold_for_chain()  # noqa: SLF001 - the pause before an extra pass
    assert not window._connection_bar.test_action.isEnabled()  # noqa: SLF001
