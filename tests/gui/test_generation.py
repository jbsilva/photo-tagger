# mypy: ignore-errors
"""Headless window tests: generating: which photos a run takes, its answers, retry, and cancel."""

import os
from contextlib import closing
from dataclasses import fields
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace

import pytest


pytest.importorskip("PySide6")
# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fakes import ANALYSIS_SETTINGS
from gui_helpers import (
    _add_dir,
    _drain_generation,
    _drain_open,
    _jpeg,
    _patch_gui,
    _pump_until,
    _select,
    _services,
    _stub_generation,
    _stub_reads,
    _use_services,
)
from pydantic_ai import BinaryContent
from PySide6.QtWidgets import QApplication, QMessageBox

from photo_tagger import gui
from photo_tagger.gui import workers
from photo_tagger.gui.common import COL_STATUS
from photo_tagger.gui_state.items import FAILED, PENDING, READY, WORKING, Proposal
from photo_tagger.gui_state.navigation import Location
from photo_tagger.gui_state.runs import (
    GenerateOptions,
)
from photo_tagger.gui_state.usage import TRIGGER_BATCH
from photo_tagger.models import InferenceResult, KeywordSet
from photo_tagger.pipeline.pairs import EarlierPhotos
from photo_tagger.prompt_context import prompt_with_hint
from photo_tagger.settings import InferenceSettings, VideoScanSettings, VideoSettings, load_defaults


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
