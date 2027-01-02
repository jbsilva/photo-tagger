"""Tests for the report sinks of a CLI run: NDJSON, the CSV report, the summary, the alert."""

import csv
import dataclasses
import errno
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Callable
lazy from pathlib import Path

import pytest
from cli_helpers import _make_jpeg, _patches, _point_config_at, _rich_outcome, _run_app

from photo_tagger.cli import (
    reports as cli_reports,
    run as cli_run,
)
from photo_tagger.pipeline import BatchTotals, ImageOutcome


def _outcome(file: Path, *, success: bool = True, from_cache: bool = False) -> ImageOutcome:
    """Build a representative ImageOutcome for NDJSON-emitter tests."""
    return ImageOutcome(
        file=file,
        success=success,
        from_cache=from_cache,
        retry=False,
        title="A Title",
        description="A description.",
        keywords=["Beach", "Sunset"],
        input_tokens=42,
        output_tokens=7,
        total_tokens=49,
        seconds=1.5,
    )


def test_ndjson_emitter_writes_one_line_per_outcome(tmp_path: Path) -> None:
    """Each call to the emitter writes exactly one JSON line that round-trips through json.loads."""
    buf = io.StringIO()
    emitter = cli_reports.NDJSONEmitter(buf)
    emitter(_outcome(tmp_path / "a.cr3", success=True, from_cache=False))
    emitter(_outcome(tmp_path / "b.cr3", success=False, from_cache=True))

    lines = buf.getvalue().splitlines()
    expected_lines = 2
    assert len(lines) == expected_lines
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["status"] == "ok"
    assert first["from_cache"] is False
    assert first["title"] == "A Title"
    assert first["keywords"] == ["Beach", "Sunset"]
    assert second["status"] == "failed"
    assert second["from_cache"] is True


def test_ndjson_line_carries_the_written_keywords_and_the_error(tmp_path: Path) -> None:
    """A script sees what went into the file, and why a photo failed, without the CSV."""
    buf = io.StringIO()
    emitter = cli_reports.NDJSONEmitter(buf)
    emitter(_rich_outcome(tmp_path / "a.cr3"))
    failed = dataclasses.replace(_outcome(tmp_path / "b.cr3", success=False), error="timed out")
    emitter(failed)

    first, second = (json.loads(line) for line in buf.getvalue().splitlines())
    assert first["written_keywords"] == ["Beach", "Sunset"]
    assert first["hierarchical_keywords"] == ["Nature|Beach"]
    assert first["error"] == ""
    assert second["error"] == "timed out"


class _ChunkedSink:
    """
    A stream whose write lands character by character, yielding the GIL between characters.

    io.StringIO.write of a whole line is atomic under the GIL, so a test against it can never
    interleave and would keep passing even with the emitter's lock deleted. This sink models a
    buffered real stdout, where an unlocked concurrent write genuinely shreds lines.
    """

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        for char in s:
            self.chunks.append(char)
            time.sleep(0)  # invite the scheduler to interleave another writer
        return len(s)

    def flush(self) -> None:
        """Match the TextSink protocol; nothing to do."""


def test_ndjson_emitter_is_thread_safe(tmp_path: Path) -> None:
    """Concurrent emitters never interleave a partial line, even on a non-atomic sink."""
    sink = _ChunkedSink()
    emitter = cli_reports.NDJSONEmitter(sink)
    paths = [tmp_path / f"img{i:03d}.cr3" for i in range(60)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda p: emitter(_outcome(p)), paths))

    lines = "".join(sink.chunks).splitlines()
    # Each line parses cleanly: proof that nothing interleaved.
    decoded = [json.loads(line) for line in lines]
    assert sorted(d["file"] for d in decoded) == sorted(str(p) for p in paths)


def test_outcome_to_report_row_maps_fields(tmp_path: Path) -> None:
    """An ImageOutcome maps onto the report row, EXIF dicts resolved to scalar columns."""
    rendered = cli_reports.outcome_to_report_row(_rich_outcome(tmp_path / "img.cr3")).as_dict()
    assert rendered["filename"] == "img.cr3"
    assert rendered["status"] == "ok"
    assert rendered["title"] == "A Title"
    assert rendered["keywords"] == "Beach; Sunset"
    assert rendered["hierarchical_keywords"] == "Nature|Beach"
    assert rendered["existing_keywords"] == "Old"
    assert rendered["existing_title"] == "Old Title"
    assert rendered["existing_description"] == "Old description."
    assert rendered["camera_model"] == "Canon EOS R5"
    assert rendered["lens_model"] == "RF 100mm"
    assert rendered["gps_position"] == "53 N, 9 E"
    assert rendered["city"] == "Hamburg"
    assert rendered["country"] == "Germany"
    assert rendered["from_cache"] == "false"


def test_combine_image_result_callbacks_handles_zero_one_and_many(tmp_path: Path) -> None:
    """Combining returns None for no sinks, the lone sink for one, and a fan-out for many."""
    seen: list[tuple[str, ImageOutcome]] = []

    def first(outcome: ImageOutcome) -> None:
        seen.append(("first", outcome))

    def second(outcome: ImageOutcome) -> None:
        seen.append(("second", outcome))

    assert cli_reports.combine_image_result_callbacks(None, None) is None
    assert cli_reports.combine_image_result_callbacks(None, first) is first

    combined = cli_reports.combine_image_result_callbacks(first, second)
    assert combined is not None
    outcome = _rich_outcome(tmp_path / "img.cr3")
    combined(outcome)
    assert seen == [("first", outcome), ("second", outcome)]


def test_combine_image_result_callbacks_isolates_failing_sink(tmp_path: Path) -> None:
    """One failing callback (e.g. disk full) does not stop sibling callbacks from running."""
    seen: list[ImageOutcome] = []

    def exploding(_outcome: ImageOutcome) -> None:
        msg = "disk full"
        raise OSError(msg)

    def healthy(outcome: ImageOutcome) -> None:
        seen.append(outcome)

    combined = cli_reports.combine_image_result_callbacks(exploding, healthy)
    assert combined is not None
    outcome = _rich_outcome(tmp_path / "img.cr3")
    combined(outcome)
    assert seen == [outcome]


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_ndjson_emitter_keeps_a_file_name_that_is_not_utf8(tmp_path: Path, errors: str) -> None:
    """Stdout refused the line, or put a raw byte in it that no JSON reader takes."""
    photo = tmp_path / "photo-\udce9.jpg"
    sink = io.BytesIO()
    stdout = io.TextIOWrapper(sink, encoding="utf-8", errors=errors)

    cli_reports.NDJSONEmitter(stdout)(_outcome(photo, success=False))

    assert json.loads(sink.getvalue().decode("utf-8"))["file"] == str(photo)


@pytest.mark.parametrize(
    ("platform", "raised"),
    [("win32", BrokenPipeError), ("linux", OSError)],
)
def test_the_json_stream_names_a_closed_pipe_of_windows(
    tmp_path: Path,
    platform: str,
    raised: type[OSError],
) -> None:
    """The pipeline stops for a BrokenPipeError; Windows reports the same as an invalid argument."""
    stdout = MagicMock()
    stdout.flush.side_effect = OSError(errno.EINVAL, "Invalid argument")

    emit = cli_reports.NDJSONEmitter(stdout)
    outcome = _rich_outcome(tmp_path / "img.cr3")

    with patch.object(sys, "platform", platform), pytest.raises(OSError) as caught:  # noqa: PT011
        emit(outcome)

    assert caught.type is raised


def test_a_closed_pipe_still_reaches_the_other_sinks(tmp_path: Path) -> None:
    """--json comes first, so the CSV report missed the photo whose line met the closed pipe."""
    seen: list[ImageOutcome] = []

    def reader_left(_outcome: ImageOutcome) -> None:
        raise BrokenPipeError

    combined = cli_reports.combine_image_result_callbacks(reader_left, seen.append)
    assert combined is not None
    outcome = _rich_outcome(tmp_path / "img.cr3")
    with pytest.raises(BrokenPipeError):  # it still tells the batch to stop
        combined(outcome)
    assert seen == [outcome]


def test_open_csv_report_returns_none_for_none_path() -> None:
    """No --csv-file means no writer, so nothing to open or close."""
    assert cli_reports.open_csv_report(None) is None


def test_open_csv_report_degrades_on_open_error(tmp_path: Path) -> None:
    """A writer that cannot open is logged and skipped, never raised."""
    with patch.object(cli_reports, "CsvReportWriter", side_effect=OSError("denied")):
        assert cli_reports.open_csv_report(tmp_path / "report.csv") is None


def test_write_summary_file_noop_when_path_is_none(tmp_path: Path) -> None:
    """summary_file=None is the normal no-write path."""
    from datetime import UTC, datetime  # noqa: PLC0415

    # Should not raise or create any file.
    cli_reports.write_summary_file(
        None,
        BatchTotals(),
        started_at=datetime.now(tz=UTC),
        model_name="m",
        provider_name="p",
        user_prompt_chars=0,
    )


def test_write_summary_file_noop_when_totals_is_none(tmp_path: Path) -> None:
    """``totals=None`` is the early-exit path when the batch never ran."""
    from datetime import UTC, datetime  # noqa: PLC0415

    dest = tmp_path / "out.json"
    cli_reports.write_summary_file(
        dest,
        None,
        started_at=datetime.now(tz=UTC),
        model_name="m",
        provider_name="p",
        user_prompt_chars=0,
    )
    assert not dest.exists()


def test_write_summary_file_swallows_write_error(tmp_path: Path) -> None:
    """An OSError during write is logged, not raised."""
    from datetime import UTC, datetime  # noqa: PLC0415

    # Point at a directory path so write fails.
    dest = tmp_path / "dir_not_file"
    dest.mkdir()
    dest = dest / "nested" / "summary.json"
    with patch.object(cli_reports, "write_text_atomic", side_effect=OSError("boom")):
        # Must not raise.
        cli_reports.write_summary_file(
            dest,
            BatchTotals(),
            started_at=datetime.now(tz=UTC),
            model_name="m",
            provider_name="p",
            user_prompt_chars=0,
        )


@pytest.mark.parametrize(
    ("totals", "expected"),
    [
        (BatchTotals(total_files=1, success=1), "1 of 1 photo tagged."),
        (BatchTotals(total_files=9, success=9), "9 of 9 photos tagged."),
        (
            BatchTotals(total_files=2, success=0, failed_files=["a.cr3", "b.cr3"]),
            "0 of 2 photos tagged, 2 failed.",
        ),
        (
            BatchTotals(total_files=3, success=3, dry_run=True),
            "Dry run: 3 of 3 photos checked.",
        ),
        (
            BatchTotals(total_files=5, success=2, failed_files=["c", "d", "e"], interrupted=True),
            "Stopped: 2 of 5 photos tagged.",
        ),
    ],
)
def test_alert_message_wording(totals: BatchTotals, expected: str) -> None:
    """The alert says what happened in one glanceable line, singular included."""
    assert cli_reports.alert_message(totals) == expected


def test_write_summary_file_keeps_non_ascii_text_readable(tmp_path: Path) -> None:
    """A model or file name like "café" is written as itself, not as escapes."""
    from datetime import UTC, datetime  # noqa: PLC0415

    dest = tmp_path / "summary.json"
    cli_reports.write_summary_file(
        dest,
        BatchTotals(total_files=1, success=1),
        started_at=datetime.now(tz=UTC),
        model_name="qwen/crème-café",
        provider_name="lmstudio",
        user_prompt_chars=0,
    )

    text = dest.read_text(encoding="utf-8")
    assert "crème-café" in text
    assert "\\u00e8" not in text


def test_write_summary_file_keeps_a_file_name_that_is_not_utf8(tmp_path: Path) -> None:
    """Such a photo fails, so it is listed here; its name must not cost the whole summary."""
    from datetime import UTC, datetime  # noqa: PLC0415

    dest = tmp_path / "summary.json"
    dest.write_text('{"old": true}', encoding="utf-8")
    cli_reports.write_summary_file(
        dest,
        BatchTotals(total_files=1, failed_files=["photo-\udce9.jpg"]),
        started_at=datetime.now(tz=UTC),
        model_name="m",
        provider_name="p",
        user_prompt_chars=0,
    )

    assert json.loads(dest.read_text(encoding="utf-8"))["failed_files"] == ["photo-\udce9.jpg"]


def test_cli_json_flag_installs_ndjson_emitter(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--json makes run_batch's on_image_result callback print one NDJSON line per photo."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--json"])
    capsys.readouterr()

    captured["on_image_result"](_rich_outcome(image))
    assert json.loads(capsys.readouterr().out)["file"] == str(image)


def test_cli_default_does_not_install_ndjson_emitter(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without --json the callback only keeps telemetry figures: nothing reaches stdout."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
    capsys.readouterr()

    captured["on_image_result"](_rich_outcome(image))
    assert capsys.readouterr().out == ""


def test_cli_csv_file_writes_streamed_report(tmp_path: Path) -> None:
    """--csv-file produces a header plus one row per photo the pipeline reports."""
    import csv as csv_module  # noqa: PLC0415 - test-local parser.

    image = _make_jpeg(tmp_path / "img.cr3")
    csv_path = tmp_path / "report.csv"

    def fake_run_batch(
        image_files: list[Path],
        agent: object,
        options: object,
        **kwargs: object,
    ) -> object:
        callback = kwargs.get("on_image_result")
        assert callback is not None
        callback(_rich_outcome(image))  # type: ignore[operator, ty:not-callable]
        return None

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
    ):
        _run_app(["--input", str(image), "--csv-file", str(csv_path)])

    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv_module.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["filename"] == "img.cr3"
    assert rows[0]["title"] == "A Title"
    assert rows[0]["keywords"] == "Beach; Sunset"
    assert rows[0]["camera_model"] == "Canon EOS R5"
    assert rows[0]["city"] == "Hamburg"
    assert rows[0]["status"] == "ok"


def test_cli_csv_file_installs_csv_sink_and_writes_header(tmp_path: Path) -> None:
    """--csv-file writes the header up front and a row for each photo run_batch reports."""
    image = _make_jpeg(tmp_path / "img.cr3")
    csv_path = tmp_path / "report.csv"

    def fake_run_batch(*_args: object, **kwargs: Any) -> None:  # noqa: ANN401 - run_batch's kwargs.
        kwargs["on_image_result"](_rich_outcome(image))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
    ):
        _run_app(["--input", str(image), "--csv-file", str(csv_path)])

    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
    assert [row["filename"] for row in rows] == ["img.cr3"]


def test_cli_csv_and_json_install_fan_out(tmp_path: Path) -> None:
    """--json with --csv-file fans each outcome out to both sinks."""
    image = _make_jpeg(tmp_path / "img.cr3")
    csv_path = tmp_path / "report.csv"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--json", "--csv-file", str(csv_path)])

    callback = captured["on_image_result"]
    assert callable(callback)
    # Neither single sink: the combiner wrapped both behind one callable.
    assert not isinstance(callback, cli_reports.NDJSONEmitter)
    assert not isinstance(callback, cli_reports.CsvImageResultSink)


def test_cli_csv_writer_is_closed_after_the_batch(tmp_path: Path) -> None:
    """The finally block closes the CSV writer, so the report handle never leaks."""
    image = _make_jpeg(tmp_path / "img.cr3")
    csv_path = tmp_path / "report.csv"
    captured: dict[str, Any] = {}

    from photo_tagger.csv_report import CsvReportWriter  # noqa: PLC0415 - test-local import.

    spies: list[MagicMock] = []

    def spying_writer(path: Path) -> MagicMock:
        spy = MagicMock(wraps=CsvReportWriter(path))
        spies.append(spy)
        return spy

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch.object(cli_reports, "CsvReportWriter", spying_writer),
    ):
        _run_app(["--input", str(image), "--csv-file", str(csv_path)])

    assert csv_path.exists()
    spies[0].close.assert_called_once()


def test_an_empty_batch_leaves_the_previous_report_and_the_provider_alone(tmp_path: Path) -> None:
    """
    Nothing to tag must cost nothing: no truncated report, no model validation.

    Building the run opens the CSV report with mode "w", so doing it before discovery replaced the
    last run's report with a bare header for a run that then processed no photos.
    """
    image = _make_jpeg(tmp_path / "img.cr3")
    skip_file = tmp_path / "skip.txt"
    skip_file.write_text("img.cr3\n", encoding="utf-8")
    csv_path = tmp_path / "report.csv"
    csv_path.write_text("previous run's report\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent as agent_mock, run_batch as batch_mock:
        _run_app(
            [
                "--input",
                str(image),
                "--csv-file",
                str(csv_path),
                "--skip-from",
                str(skip_file),
            ],
        )

    assert csv_path.read_text(encoding="utf-8") == "previous run's report\n"
    agent_mock.assert_not_called()
    batch_mock.assert_not_called()


_EXPECTED_TOTAL_TOKENS = 49


def test_cli_summary_file_written_on_completion(tmp_path: Path) -> None:
    """--summary-file receives a JSON payload with run totals after the batch finishes."""
    from photo_tagger.pipeline import BatchTotals  # noqa: PLC0415 - test-local import.

    image = _make_jpeg(tmp_path / "img.cr3")
    summary = tmp_path / "summary.json"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    fake_totals = BatchTotals(
        total_files=1,
        success=1,
        successful_files=[image.name],
        input_tokens=42,
        output_tokens=7,
        total_tokens=_EXPECTED_TOTAL_TOKENS,
        inference_calls=1,
    )

    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--summary-file", str(summary)])
        # Simulate run_batch's on_complete callback firing with realistic totals.
        on_complete = captured["on_complete"]
        assert on_complete is not None
        on_complete(fake_totals)

    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["total_tokens"] == _EXPECTED_TOTAL_TOKENS
    assert payload["successful_files"] == [image.name]
    assert payload["model"]  # provider/model fields are populated.
    assert "started_at" in payload
    assert "finished_at" in payload


def test_cli_summary_file_creates_missing_parent_dir(tmp_path: Path) -> None:
    """--summary-file pointing into a not-yet-existing folder is created transparently."""
    from photo_tagger.pipeline import BatchTotals  # noqa: PLC0415 - test-local import.

    image = _make_jpeg(tmp_path / "img.cr3")
    nested = tmp_path / "reports" / "today" / "summary.json"
    assert not nested.parent.exists()
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    fake_totals = BatchTotals(total_files=1, success=1, successful_files=[image.name])

    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--summary-file", str(nested)])
        captured["on_complete"](fake_totals)

    assert nested.exists()
    payload = json.loads(nested.read_text(encoding="utf-8"))
    assert payload["total_files"] == 1


def test_cli_summary_file_is_zeroed_when_nothing_is_left_to_tag(tmp_path: Path) -> None:
    """An incremental rerun that skips every photo must not leave the last run's numbers."""
    image = _make_jpeg(tmp_path / "img.cr3")
    skip = tmp_path / "done.txt"
    skip.write_text(f"{image}\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    summary.write_text('{"total_files": 40, "success": 40}', encoding="utf-8")

    args = ["--input", str(image), "--skip-from", str(skip), "--summary-file", str(summary)]
    _run_app([*args, "--workers", "2"])

    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["workers"] == 2  # noqa: PLR2004 - the --workers typed
    assert payload["total_files"] == 0
    assert payload["success"] == 0
    assert payload["user_prompt_chars"] == 0


def _run_with_notify(tmp_path: Path, args: list[str], totals: BatchTotals) -> dict[str, Any]:
    """Run the CLI over one photo with *totals*, capturing the desktop alert it raises."""
    image = _make_jpeg(tmp_path / "img.cr3")
    raised: dict[str, Any] = {}

    def fake_run_batch(image_files: list[Path], *_args: object, **kwargs: object) -> None:
        on_complete = kwargs.get("on_complete")
        if on_complete is not None:
            on_complete(totals)  # type: ignore[operator, ty:not-callable]
        assert image_files

    def fake_notify(title: str, message: str, **kwargs: object) -> None:
        raised["title"] = title
        raised["message"] = message
        raised.update(kwargs)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
        patch.object(cli_run, "notify", side_effect=fake_notify),
    ):
        _run_app(["--input", str(image), *args])
    return raised


def test_cli_raises_no_alert_by_default(tmp_path: Path) -> None:
    """A run nobody asked to be told about passes enabled=False, so nothing is spawned."""
    raised = _run_with_notify(tmp_path, [], BatchTotals(total_files=1, success=1))

    assert raised["enabled"] is False


def test_cli_notify_flag_announces_the_finished_batch(tmp_path: Path) -> None:
    """--notify alerts with the run's tally, waiting for it because the CLI exits right after."""
    raised = _run_with_notify(
        tmp_path,
        ["--notify"],
        BatchTotals(total_files=4, success=4),
    )

    assert raised["enabled"] is True
    assert raised["sound"] is False
    assert raised["block"] is True
    assert raised["title"] == "Photo Tagger"
    assert raised["message"] == "4 of 4 photos tagged."


def test_ctrl_c_during_the_alert_keeps_the_summary_file(tmp_path: Path) -> None:
    """The alert can take seconds, and it came first: Ctrl-C then lost a finished run's summary."""
    image = _make_jpeg(tmp_path / "img.cr3")
    summary = tmp_path / "summary.json"

    def fake_run_batch(
        *_args: object,
        on_complete: Callable[[BatchTotals], None],
        **_kwargs: object,
    ) -> None:
        on_complete(BatchTotals(total_files=1, success=1))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
        patch.object(cli_run, "notify", side_effect=KeyboardInterrupt) as alert,
    ):
        _run_app(["--input", str(image), "--notify", "--summary-file", str(summary)])

    alert.assert_called_once()
    assert json.loads(summary.read_text(encoding="utf-8"))["success"] == 1


def test_cli_notify_sound_implies_the_notification(tmp_path: Path) -> None:
    """--notify-sound on its own asks for the notification that carries the sound."""
    raised = _run_with_notify(
        tmp_path,
        ["--notify-sound"],
        BatchTotals(total_files=1, success=1),
    )

    assert raised["enabled"] is True
    assert raised["sound"] is True


def test_cli_notify_reports_a_partly_failed_batch(tmp_path: Path) -> None:
    """The alert fires for a run that half failed, which is the one worth being called back for."""
    raised = _run_with_notify(
        tmp_path,
        ["--notify"],
        BatchTotals(total_files=4, success=3, failed_files=["bad.cr3"]),
    )

    assert raised["message"] == "3 of 4 photos tagged, 1 failed."


def test_cli_notify_can_be_switched_on_from_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[display] notify = true spares the user from typing the flag on every run."""
    _point_config_at(tmp_path, monkeypatch, "[display]\nnotify = true\nnotify_sound = true\n")

    raised = _run_with_notify(tmp_path, [], BatchTotals(total_files=1, success=1))

    assert raised["enabled"] is True
    assert raised["sound"] is True


def test_cli_no_notify_flag_overrides_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flag still beats the config, so one quiet run does not mean editing the file."""
    _point_config_at(tmp_path, monkeypatch, "[display]\nnotify = true\n")

    raised = _run_with_notify(tmp_path, ["--no-notify"], BatchTotals(total_files=1, success=1))

    assert raised["enabled"] is False


def test_notify_sound_false_does_not_drop_saved_notify_setting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved notify = true still raises the alert when --notify-sound=false only mutes it."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        "[display]\nnotify = true\nnotify_sound = true\n",
    )
    image = _make_jpeg(tmp_path / "img.jpg")

    def fake_run_batch(
        files: list[Path],
        agent: object,
        options: object,
        **kwargs: Any,  # noqa: ANN401 - run_batch's keyword arguments, one of them the callback.
    ) -> None:
        kwargs["on_complete"](BatchTotals(total_files=1, success=1))

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
        patch.object(cli_run, "notify") as mock_notify,
    ):
        _run_app(["-i", str(image), "--notify-sound=false"])

    mock_notify.assert_called_once()
    assert mock_notify.call_args.kwargs["enabled"] is True
    assert mock_notify.call_args.kwargs["sound"] is False
