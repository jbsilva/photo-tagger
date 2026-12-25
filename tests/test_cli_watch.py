"""Tests for the watch command."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Callable, Iterable

import pytest
from cli_helpers import _bounded_watch, _missing_exiftool, _run_app, _settled_photo
from loguru import logger

from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
    watch as cli_watch,
)
from photo_tagger.errors import BatchError, ProviderError
from photo_tagger.metadata.exiftool_io import check_exiftool_version
from photo_tagger.metadata.undo import UndoJournal
from photo_tagger.pipeline import BatchTotals
from photo_tagger.watch import watch_batches


def test_watch_takes_the_lock_file_too(tmp_path: Path) -> None:
    """Two watches on one folder must not race: --lock-file holds for watch as it does for tag."""
    from photo_tagger.locking import FileLock  # noqa: PLC0415 - test-local import.

    lock_path = tmp_path / "run.lock"
    with (
        FileLock(lock_path),
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_watch, "_watch_forever", side_effect=AssertionError("no watch")),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.app(["watch", str(tmp_path), "--lock-file", str(lock_path)])

    assert exc_info.value.code == 1


def test_watch_tags_each_batch_with_one_shared_setup(tmp_path: Path) -> None:
    """Every batch reuses the same agent, cache, and journal instead of rebuilding them."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    first = _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []
    setups: list[object] = []

    def fake_process(image_files: list[Path], setup: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        setups.append(setup)
        if len(calls) == 1:
            _settled_photo(inbox / "b.cr3")

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=fake_process),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert calls == [[first], [inbox / "b.cr3"]]
    assert setups[0] is setups[1]


def test_watch_pairs_a_raw_with_a_jpeg_from_an_earlier_batch(tmp_path: Path) -> None:
    """The RAW's batch knows the JPEG came first, and the answers outlive each batch."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    jpeg = _settled_photo(inbox / "IMG_1.jpg")
    seen: list[tuple[list[Path], tuple[Path, ...], object]] = []

    def fake_run_batch(image_files: list[Path], *_args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        seen.append((list(image_files), kwargs["earlier"].snapshot(), kwargs["cache"]))
        kwargs["earlier"].add(image_files[0])  # as a batch does with each answer
        if len(seen) == 1:
            _settled_photo(inbox / "IMG_1.cr3")

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox), "--ext", "cr3,jpg"])

    (first, before_first, cache), (second, before_second, same_cache) = seen
    assert (first, before_first) == ([jpeg], ())
    assert (second, before_second) == ([inbox / "IMG_1.cr3"], (jpeg,))
    # No --cache-file, yet one cache for the watch: the RAW replays what the JPEG got.
    assert cache is not None
    assert same_cache is cache


def test_watch_records_one_undo_journal_per_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A week-long watch must not fold every import into one journal to undo."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    journals: list[UndoJournal | None] = []

    def fake_process(
        image_files: list[Path],
        setup: Any,  # noqa: ANN401 - the run setup
        **_kwargs: object,
    ) -> None:
        journals.append(setup.journal)
        if len(journals) == 1:
            _settled_photo(inbox / "b.cr3")

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=fake_process),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    first_journal, second_journal = journals
    assert first_journal is not None
    assert second_journal is not None
    assert first_journal.path != second_journal.path


def test_watch_records_nothing_when_the_undo_log_is_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-undo-log holds for every batch, not just the first."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    journals: list[UndoJournal | None] = []

    def fake_process(
        image_files: list[Path],
        setup: Any,  # noqa: ANN401 - the run setup
        **_kwargs: object,
    ) -> None:
        journals.append(setup.journal)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=fake_process),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox), "--no-undo-log"])

    assert journals == [None]


def test_watch_keeps_going_after_a_batch_with_failures(tmp_path: Path) -> None:
    """One bad batch is logged; the watch does not end because a photo failed."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []

    def failing_process(image_files: list[Path], _setup: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        if len(calls) == 1:
            _settled_photo(inbox / "b.cr3")
            raise BatchError(BatchTotals(total_files=1))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=failing_process),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    expected_batches = 2
    assert len(calls) == expected_batches


def test_watch_stops_on_an_exiftool_that_is_too_old(tmp_path: Path) -> None:
    """Every batch would fail the same way, and the watch offered the same photos for ever."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(
            cli_run,
            "process_batch",
            side_effect=lambda *_a, **_k: check_exiftool_version("12.76"),
        ) as process,
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["watch", "--input", str(inbox)])

    assert stopped.value.code == 1
    process.assert_called_once()


def test_watch_keeps_going_after_a_batch_that_could_not_run(tmp_path: Path) -> None:
    """A provider gone for a while ended the whole watch on its first batch."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []

    def failing_process(image_files: list[Path], _setup: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        if len(calls) == 1:
            _settled_photo(inbox / "b.cr3")
            msg = "the server is down"
            raise ProviderError(msg)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=failing_process),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    expected_batches = 2
    assert len(calls) == expected_batches


def test_watch_offers_only_the_photos_a_retry_may_save_again(tmp_path: Path) -> None:
    """A photo that failed waited for the next start of the watch; a broken file still does."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    timed_out = _settled_photo(inbox / "a.cr3")
    broken = _settled_photo(inbox / "b.cr3")
    tagged = _settled_photo(inbox / "c.cr3")
    calls: list[list[Path]] = []

    def failing_once(image_files: list[Path], _setup: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        if len(calls) == 1:
            raise BatchError(
                BatchTotals(
                    total_files=3,
                    success=1,
                    failed_files=[str(timed_out), str(broken)],
                    permanently_failed_files=[str(broken)],
                ),
            )

    def no_retry_delay(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough shim
        return _bounded_watch(*args, retry_delay_seconds=0, **kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=failing_once),
        patch.object(cli_watch, "watch_batches", side_effect=no_retry_delay),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert calls == [[timed_out, broken, tagged], [timed_out]]


@pytest.mark.parametrize("could_run", [True, False])
def test_watch_offers_a_failed_raw_again_with_its_jpeg_to_pair_with(
    tmp_path: Path,
    could_run: bool,  # noqa: FBT001 - a parametrized case
) -> None:
    """A batch that failed, or that could not run, costs the watch no answer it has."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    jpeg = _settled_photo(inbox / "IMG_1.jpg")
    calls: list[tuple[list[Path], tuple[Path, ...]]] = []

    def fake_batch(image_files: list[Path], *_args: object, **kwargs: Any) -> None:  # noqa: ANN401
        calls.append((list(image_files), kwargs["earlier"].snapshot()))
        if len(calls) == 1:
            kwargs["earlier"].add(jpeg)  # as a batch does with each answer
            _settled_photo(inbox / "IMG_1.cr3")
        elif len(calls) == 2:  # noqa: PLR2004 - the RAW's first try
            if not could_run:
                msg = "the server is down"
                raise ProviderError(msg)
            totals = BatchTotals(total_files=1, failed_files=[str(image_files[0])])
            kwargs["on_complete"](totals)
            raise BatchError(totals)

    def no_retry_delay(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough shim
        from photo_tagger.watch import watch_batches as real_watch  # noqa: PLC0415

        kwargs |= dict.fromkeys(("interval_seconds", "settle_seconds", "retry_delay_seconds"), 0)
        kwargs["max_polls"] = 8
        return real_watch(*args, **kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "notify"),
        patch.object(cli_run, "run_batch", side_effect=fake_batch),
        patch.object(cli_watch, "watch_batches", side_effect=no_retry_delay),
    ):
        _run_app(["watch", "-i", str(inbox)])

    raw = inbox / "IMG_1.cr3"
    assert [batch for batch, _earlier in calls] == [[jpeg], [raw], [raw]]
    assert jpeg in calls[1][1]
    assert jpeg in calls[2][1]


def test_watch_names_the_photos_it_gives_up_on(tmp_path: Path) -> None:
    """Out of tries, a photo must not go quiet: the log says which one it was."""
    photo = tmp_path / "a.cr3"
    watcher = MagicMock()
    watcher.retry_failed.return_value = [photo]
    records: list[Any] = []
    handler = logger.add(lambda message: records.append(message.record), level="INFO")
    try:
        cli_watch._offer_failed_photos_again(  # noqa: SLF001
            [photo],
            BatchTotals(total_files=1, failed_files=[str(photo)]),
            watcher,
        )
    finally:
        logger.remove(handler)

    assert [(record["message"], record["extra"]["files"]) for record in records] == [
        ("watch_gave_up_on_photos", [str(photo)]),
    ]


def test_watch_offers_the_photos_of_a_batch_that_could_not_run_again(tmp_path: Path) -> None:
    """They were never offered again for as long as the watch ran, so they stayed untagged."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    first = _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []

    def failing_once(image_files: list[Path], _setup: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        if len(calls) == 1:
            msg = "the server is down"
            raise ProviderError(msg)

    def no_retry_delay(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough shim
        return _bounded_watch(*args, retry_delay_seconds=0, **kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=failing_once),
        patch.object(cli_watch, "watch_batches", side_effect=no_retry_delay),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert calls == [[first], [first]]


@pytest.mark.parametrize("listed_at_start", [True, False])
@pytest.mark.parametrize(
    "break_list",
    [
        pytest.param(
            lambda path: path.write_bytes("skipped.cr3\n".encode("utf-16")),
            id="unreadable",
        ),
        pytest.param(Path.unlink, id="gone"),
    ],
)
def test_watch_outlives_a_skip_list_it_cannot_read_for_a_moment(
    tmp_path: Path,
    break_list: Callable[[Path], object],
    *,
    listed_at_start: bool,
) -> None:
    """
    A list that breaks as a photo lands holds the photo back, and does not end the watch.

    An editor saved it in UTF-16, or its share dropped. A list that is gone counted as an empty one,
    as it does before the first run made it, and the photos on it were tagged.
    """
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    first = _settled_photo(inbox / "a.cr3")
    skip_file = tmp_path / "skip.txt"
    if listed_at_start:
        skip_file.write_text("skipped.cr3\n", encoding="utf-8")
    calls: list[list[Path]] = []

    def break_list_later(image_files: list[Path], *_args: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        if len(calls) == 1 and not listed_at_start:
            skip_file.write_text("skipped.cr3\n", encoding="utf-8")
            _settled_photo(inbox / "between.cr3")
        elif skip_file.exists() and not (inbox / "b.cr3").exists():
            break_list(skip_file)
            _settled_photo(inbox / "b.cr3")
            _settled_photo(inbox / "skipped.cr3")

    class RepairedBeforeRetry(watch_batches):
        def retry_later(self, paths: Iterable[Path]) -> None:
            skip_file.write_text("skipped.cr3\n", encoding="utf-8")
            super().retry_later(paths)

    def bounded(*args: Any, **kwargs: Any) -> watch_batches:  # noqa: ANN401 - passthrough shim
        kwargs["interval_seconds"] = 0
        kwargs["settle_seconds"] = 0
        return RepairedBeforeRetry(*args, max_polls=8, retry_delay_seconds=0, **kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=break_list_later),
        patch.object(cli_watch, "watch_batches", side_effect=bounded),
    ):
        _run_app(["watch", "--input", str(inbox), "--skip-from", str(skip_file)])

    before = [[first]] if listed_at_start else [[first], [inbox / "between.cr3"]]
    assert calls == [*before, [inbox / "b.cr3"]]


@pytest.mark.parametrize("made_by_the_watch", [True, False])
def test_watch_misses_a_skip_list_that_goes_before_its_next_batch(
    tmp_path: Path,
    *,
    made_by_the_watch: bool,
) -> None:
    """
    The resume recipe makes the list in the first batch, and the watch did not take note of it.

    Nor did it of a list read at the start that went away while the model server answered.
    """
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    skip_file = tmp_path / "skip.txt"
    calls: list[list[Path]] = []

    def list_a_photo() -> None:
        skip_file.write_text("skipped.cr3\n", encoding="utf-8")
        _settled_photo(inbox / "skipped.cr3")

    if made_by_the_watch:
        _settled_photo(inbox / "a.cr3")
    else:
        list_a_photo()

    def connect(*_args: object, **_kwargs: object) -> object:
        skip_file.unlink(missing_ok=True)
        return object()

    def tag(image_files: list[Path], *_args: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        list_a_photo()

    class GoneBetweenBatches(watch_batches):
        def __next__(self) -> list[Path]:
            skip_file.unlink(missing_ok=True)
            return super().__next__()

    def bounded(*args: Any, **kwargs: Any) -> watch_batches:  # noqa: ANN401 - passthrough shim
        kwargs["interval_seconds"] = 0
        kwargs["settle_seconds"] = 0
        return GoneBetweenBatches(*args, max_polls=4, **kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=connect),
        patch.object(cli_run, "process_batch", side_effect=tag),
        patch.object(cli_watch, "watch_batches", side_effect=bounded),
    ):
        _run_app(["watch", "--input", str(inbox), "--skip-from", str(skip_file)])

    assert calls == ([[inbox / "a.cr3"]] if made_by_the_watch else [])


def test_watch_refuses_an_unreadable_skip_list_at_the_start(tmp_path: Path) -> None:
    """It stops before the report of the last run is replaced, not when the first photo lands."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    skip_file = tmp_path / "skip.txt"
    skip_file.write_bytes("a.cr3\n".encode("utf-16"))
    report = tmp_path / "report.csv"
    report.write_text("the last run", encoding="utf-8")

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(
            ["watch", "-i", str(inbox), "--skip-from", str(skip_file), "--csv-file", str(report)],
        )

    assert stopped.value.code == 1
    assert report.read_text(encoding="utf-8") == "the last run"


def test_watch_stops_after_an_interrupted_batch(tmp_path: Path) -> None:
    """
    A Ctrl-C mid-batch ends the watch instead of waiting for the next import.

    run_batch absorbs the interrupt to write its summary, so the watch reads it off the totals.
    """
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []

    def interrupted_process(image_files: list[Path], _setup: object, **_kwargs: object) -> None:
        calls.append(list(image_files))
        _settled_photo(inbox / "b.cr3")
        raise BatchError(BatchTotals(total_files=1, interrupted=True))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=interrupted_process),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert len(calls) == 1


def test_watch_applies_the_batch_filters(tmp_path: Path) -> None:
    """--skip-tagged and friends filter each batch, and an empty one is not processed."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    photo = _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(
            cli_run,
            "process_batch",
            side_effect=lambda files, _s: calls.append(
                list(files),
            ),
        ),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch("photo_tagger.discovery.find_tagged_images", return_value={photo}),
    ):
        _run_app(["watch", "--input", str(inbox), "--skip-tagged"])

    assert calls == []


def test_watch_offers_the_photos_again_when_their_tags_cannot_be_read(tmp_path: Path) -> None:
    """A failed --skip-tagged read must neither end the watch nor count the photos as untagged."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    photo = _settled_photo(inbox / "a.cr3")
    calls: list[list[Path]] = []

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(
            cli_run,
            "process_batch",
            side_effect=lambda files, *_a, **_k: calls.append(list(files)),
        ),
        patch.object(
            cli_watch,
            "watch_batches",
            side_effect=lambda *args, **kwargs: _bounded_watch(
                *args,
                **kwargs,
                retry_delay_seconds=0,
            ),
        ),
        patch(
            "photo_tagger.metadata.scan.batched_get_tags",
            side_effect=[OSError("no memory"), []],
        ) as read,
    ):
        _run_app(["watch", "--input", str(inbox), "--skip-tagged"])

    assert read.call_count == 2  # noqa: PLR2004 - the failed read, then the one that worked.
    assert calls == [[photo]]


def test_watch_workers_flag_reaches_the_run(tmp_path: Path) -> None:
    """--workers is read off the watch option group, so the flag must still land on the run."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_watch, "_watch_forever") as forever,
    ):
        _run_app(["watch", "--input", str(inbox), "--workers", "3"])

    assert forever.call_args.args[0].workers == 3  # noqa: PLR2004 - the value typed above.


def test_watch_alerts_once_per_batch(tmp_path: Path) -> None:
    """A watch is the unattended case, so every batch it finishes gets its own notification."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    raised: list[tuple[str, bool]] = []

    def run_one_batch(image_files: list[Path], *_args: object, **kwargs: object) -> None:
        # A second photo lands while the first batch runs, so the watch has another to pick up.
        if not raised:
            _settled_photo(inbox / "b.cr3")
        on_complete = kwargs.get("on_complete")
        if on_complete is not None:
            on_complete(BatchTotals(total_files=len(image_files), success=len(image_files)))  # type: ignore[operator, ty:not-callable]

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=run_one_batch),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch.object(
            cli_run,
            "notify",
            side_effect=lambda _t, message, **kwargs: raised.append((message, kwargs["enabled"])),
        ),
    ):
        _run_app(["watch", "--input", str(inbox), "--notify"])

    assert raised == [("1 of 1 photo tagged.", True), ("1 of 1 photo tagged.", True)]


def test_watch_stops_cleanly_on_ctrl_c(tmp_path: Path) -> None:
    """Ctrl-C ends the watch without a traceback and closes what the run opened."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")

    report = MagicMock()

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "open_csv_report", return_value=report),
        patch.object(cli_run, "process_batch", side_effect=KeyboardInterrupt) as process,
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        exit_code = _run_app(["watch", "--input", str(inbox), "--csv-file", "report.csv"])

    assert exit_code == 0
    process.assert_called_once()
    report.close.assert_called_once()


def test_watch_requires_an_input(tmp_path: Path) -> None:
    """Watching nothing is a clean exit 1, not an infinite loop over an empty list."""
    with (
        patch.object(cli_run, "setup_logging"),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["watch"])

    assert exit_info.value.code == 1
    assert not (tmp_path / "unused").exists()


def test_watch_exits_when_logging_cannot_be_set_up(tmp_path: Path) -> None:
    """The same clean failure as `tag` when the log folder is unusable."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    with (
        patch.object(cli_run, "setup_logging", side_effect=OSError("read-only")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["watch", "--input", str(inbox)])

    assert exit_info.value.code == 1


def test_watch_exits_1_when_the_vocabulary_is_unusable(tmp_path: Path) -> None:
    """A bad --vocabulary stops the watch before it starts, like it stops a tagging run."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    vocabulary = tmp_path / "keywords.txt"
    vocabulary.write_text("# nothing\n", encoding="utf-8")

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["watch", "--input", str(inbox), "--vocabulary", str(vocabulary)])

    assert exit_info.value.code == 1


def test_watch_reads_the_interval_and_settle_flags(tmp_path: Path) -> None:
    """The two watch knobs moved into an option group; the flags themselves did not change."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    seen: dict[str, float] = {}

    def fake_watch(*_args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough shim
        seen["interval"] = kwargs["interval_seconds"]
        seen["settle"] = kwargs["settle_seconds"]
        return iter(())

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_watch, "watch_batches", side_effect=fake_watch),
    ):
        _run_app(["watch", "--input", str(inbox), "--interval", "11", "--settle", "3"])

    assert seen == {"interval": 11.0, "settle": 3.0}


def test_a_watch_waits_for_an_exiftool_that_an_upgrade_took_away(tmp_path: Path) -> None:
    """A package upgrade removes the program for a moment; that ended the watch overnight."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    photo = _settled_photo(inbox / "a.cr3")
    offered: list[list[Path]] = []

    def gone_once(image_files: list[Path], *_args: object, **_kwargs: object) -> None:
        offered.append(list(image_files))
        if len(offered) == 1:
            _missing_exiftool(None)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=gone_once),
        patch.object(
            cli_watch,
            "watch_batches",
            side_effect=lambda *args, **kwargs: _bounded_watch(
                *args,
                **kwargs,
                retry_delay_seconds=0,
            ),
        ),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert offered == [[photo], [photo]]


def test_watch_refuses_an_extension_list_with_no_extensions(tmp_path: Path) -> None:
    """--extensions "," with --no-videos matches nothing, so watch stops before it polls."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent") as create_agent,
        patch.object(cli_watch, "watch_batches") as polls,
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["watch", "--input", str(inbox), "--extensions", ",", "--no-videos"])

    assert exit_info.value.code == 1
    create_agent.assert_not_called()
    polls.assert_not_called()


def test_watch_records_no_journal_before_its_first_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each batch opens its own journal, so a watch that tags nothing opens none at all."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch") as process,
        patch.object(cli_run, "open_journal") as open_journal,
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    process.assert_not_called()
    open_journal.assert_not_called()


def test_watch_counts_only_the_photos_it_tagged(tmp_path: Path) -> None:
    """A batch with a failure adds its successes, not its size, to the photos the watch reports."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    first = [_settled_photo(inbox / "a.cr3"), _settled_photo(inbox / "b.cr3")]
    second = [_settled_photo(inbox / "c.cr3")]

    def two_batches_then_ctrl_c(*_args: object, **_kwargs: object) -> Any:  # noqa: ANN401
        yield first
        yield second
        raise KeyboardInterrupt

    def process(image_files: list[Path], _setup: object, **_kwargs: object) -> None:
        if image_files == first:
            raise BatchError(BatchTotals(total_files=2, success=1))

    stopped: list[dict[str, Any]] = []
    handler = logger.add(
        lambda message: stopped.append(message.record["extra"]),
        filter=lambda record: record["message"] == "watch_stopped_by_user",
    )
    try:
        with (
            patch.object(cli_run, "setup_logging"),
            patch.object(cli_run, "create_agent", return_value=object()),
            patch.object(cli_run, "process_batch", side_effect=process),
            patch.object(cli_watch, "watch_batches", side_effect=two_batches_then_ctrl_c),
        ):
            _run_app(["watch", "--input", str(inbox)])
    finally:
        logger.remove(handler)

    assert [(extra["batches"], extra["photos"]) for extra in stopped] == [(2, 2)]
