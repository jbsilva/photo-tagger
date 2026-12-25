"""
End-to-end wiring tests for the cyclopts CLI: main and the command modules it registers.

The agent (network calls) and pipeline (long-running work) are mocked; the goal is to prove that
flag values reach the right collaborators with the right shape, and that the short-circuit / skip
code paths run end to end without raising. Real work is exercised elsewhere by the per-module unit
tests.
"""

import contextlib
import csv
import errno
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import MagicMock, patch
lazy from collections.abc import Callable, Iterable, Iterator

import cyclopts
import pytest
from loguru import logger

from photo_tagger import config_file, diagnostics, telemetry
from photo_tagger.cli import (
    app as main_module,
    config_source,
    fields as cli_fields,
    options as cli_options,
    reports as cli_reports,
    run as cli_run,
    telemetry as cli_telemetry,
    vocabulary as cli_vocabulary,
    watch as cli_watch,
)
from photo_tagger.cli.config_source import ConfigFileSource
from photo_tagger.cli.options import (
    Defaults,
    RunOptions,
    TelemetryConfig,
    WatchConfig,
    known_config_keys,
    load_defaults,
    resolve_notify,
    to_pacing_plan,
    to_telemetry_settings,
)
from photo_tagger.errors import BatchError, DiscoveryError, ProviderError
from photo_tagger.metadata import (
    SOURCE_SIDECAR,
    FieldReading,
    FieldSources,
    PhotoChanges,
    PhotoWrite,
    WritePolicy,
)
from photo_tagger.metadata.exiftool_io import (
    ExifToolMissingError,
    ExifToolStoppedError,
    ExifToolTooOldError,
    check_exiftool_version,
)
from photo_tagger.metadata.undo import UndoError, UndoJournal, read_journal, runs_dir
from photo_tagger.metadata.write_plan import WriteTarget
from photo_tagger.pacing import SECONDS_PER_MINUTE
from photo_tagger.pipeline import BatchTotals, ImageOutcome
from photo_tagger.vocabulary.organize import OrganizeStats
from photo_tagger.vocabulary.trim import (
    KeywordCensus,
    TrimResult,
)
from photo_tagger.watch import watch_batches


@pytest.fixture(autouse=True)
def _no_real_exiftool_in_show_and_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give ``show`` and ``set`` a fake ExifTool: their tests fake each read and write anyway."""
    monkeypatch.setattr(
        cli_fields,
        "managed_helper",
        lambda _et: contextlib.nullcontext(MagicMock()),
    )


def _make_jpeg(path: Path) -> Path:
    """Write a small placeholder file so cyclopts' --input validator accepts the path."""
    path.write_bytes(b"\xff\xd8stub")
    return path


def _run_app(args: list[str]) -> object:
    """
    Invoke the cyclopts app, and return the exit code of the SystemExit it always raises.

    A test that only checks what did not happen must check the code too: a refused command line
    also starts nothing.
    """
    with pytest.raises(SystemExit) as stopped:
        main_module.app(args)
    return stopped.value.code


def _patches(captured: dict[str, Any]) -> Any:  # noqa: ANN401 - context manager juggling.
    """Patch every IO collaborator main.tag invokes; capture the values for assertions."""

    def fake_run_batch(
        image_files: list[Path],
        agent: object,
        options: object,
        **kwargs: object,
    ) -> object:
        captured["image_files"] = list(image_files)
        captured["options"] = options
        captured["on_success"] = kwargs.get("on_success")
        captured["on_complete"] = kwargs.get("on_complete")
        captured["user_prompt"] = kwargs.get("user_prompt")
        captured["workers"] = kwargs.get("workers")
        captured["on_image_result"] = kwargs.get("on_image_result")
        captured["cache"] = kwargs.get("cache")
        captured["progress"] = kwargs.get("progress")
        captured["session_plan"] = kwargs.get("session_plan")
        captured["journal"] = kwargs.get("journal")
        captured["pacer"] = kwargs.get("pacer")
        return None

    return (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=fake_run_batch),
    )


def test_cli_passes_inputs_and_dry_run_through_to_pipeline(tmp_path: Path) -> None:
    """A minimal invocation feeds the resolved file list and dry_run flag to run_batch."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--dry-run"])

    assert captured["image_files"] == [image.resolve()]
    assert captured["options"].dry_run is True
    # Default skip_tagged path means no on_success appender created.
    assert captured["on_success"] is None


def test_cli_creates_appender_when_append_to_skip_file_provided(tmp_path: Path) -> None:
    """Passing --append-to-skip-file installs an on_success callback on run_batch."""
    image = _make_jpeg(tmp_path / "img.cr3")
    skip_file = tmp_path / "processed.txt"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--append-to-skip-file", str(skip_file)])

    assert callable(captured["on_success"])

    # The callback writes a single line per call. Exercise it once to be sure.
    captured["on_success"](image)
    assert skip_file.read_text(encoding="utf-8").splitlines() == [str(image)]


def test_the_resume_recipe_works_on_the_first_run(tmp_path: Path) -> None:
    """
    The README passes one path to both skip flags from the first run, before the file exists.

    --skip-from used to refuse a missing file with exit 2, so the documented recipe failed until
    someone created the file by hand.
    """
    image = _make_jpeg(tmp_path / "img.cr3")
    skip_file = tmp_path / "processed.txt"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            [
                "--input",
                str(image),
                "--skip-from",
                str(skip_file),
                "--append-to-skip-file",
                str(skip_file),
            ],
        )

    assert captured["image_files"] == [image]


def test_cli_skip_tagged_filters_before_pipeline(tmp_path: Path) -> None:
    """--skip-tagged removes already-tagged paths before run_batch is even called."""
    keep = _make_jpeg(tmp_path / "keep.cr3")
    drop = _make_jpeg(tmp_path / "drop.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch("photo_tagger.discovery.find_tagged_images", return_value={drop.resolve()}),
    ):
        _run_app(["--input", str(keep), "--input", str(drop), "--skip-tagged"])

    assert captured["image_files"] == [keep.resolve()]


def test_cli_skip_tagged_stops_when_the_tags_cannot_be_read(tmp_path: Path) -> None:
    """The run took a failed read for "nothing is tagged" and replaced every photo's captions."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch("photo_tagger.metadata.exiftool_io.ExifToolHelper", side_effect=OSError("no memory")),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["--input", str(image), "--skip-tagged"])

    assert stopped.value.code == 1
    assert "image_files" not in captured


def test_cli_short_circuits_when_skip_filters_remove_everything(tmp_path: Path) -> None:
    """When all inputs are skipped, run_batch is not called and the CLI exits cleanly."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch("photo_tagger.discovery.find_tagged_images", return_value={image.resolve()}),
    ):
        exit_code = _run_app(["--input", str(image), "--skip-tagged"])

    assert exit_code == 0
    assert "image_files" not in captured  # run_batch never invoked


def test_cli_exits_when_no_inputs_passed() -> None:
    """No --input is a hard error so accidental empty runs surface immediately."""
    setup, create_agent, run_batch = _patches({})
    with setup, create_agent, run_batch, pytest.raises(SystemExit):
        main_module.app([])


_EXPECTED_WORKERS = 3


def test_cli_workers_and_prompt_file_reach_run_batch(tmp_path: Path) -> None:
    """--workers and --prompt-file both flow into the run_batch call."""
    image = _make_jpeg(tmp_path / "img.cr3")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Describe like a wildlife photographer.\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            [
                "--input",
                str(image),
                "--workers",
                str(_EXPECTED_WORKERS),
                "--prompt-file",
                str(prompt),
            ],
        )

    assert captured["workers"] == _EXPECTED_WORKERS
    assert captured["user_prompt"] == "Describe like a wildlife photographer."


def test_cli_hint_lands_in_the_user_prompt(tmp_path: Path) -> None:
    """--hint rides inside the user prompt, so the cache namespace changes with it too."""
    from photo_tagger.config import DEFAULT_USER_PROMPT  # noqa: PLC0415

    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--hint", "The animal is a deer"])

    prompt = captured["user_prompt"]
    assert "Photographer's note about this photo: The animal is a deer" in prompt
    assert prompt.startswith(DEFAULT_USER_PROMPT)


def test_cli_vocabulary_reaches_the_pipeline_and_the_prompt(tmp_path: Path) -> None:
    """--vocabulary loads the file, hands it to the pipeline, and lists it in the prompt."""
    image = _make_jpeg(tmp_path / "img.cr3")
    vocabulary = tmp_path / "keywords.txt"
    vocabulary.write_text("Animal\n\tBird\n\t\tOsprey\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            ["--input", str(image), "--vocabulary", str(vocabulary), "--vocabulary-strict"],
        )

    options = captured["options"]
    assert options.vocabulary.match("ospreys") == "Osprey"
    assert options.vocabulary_strict is True
    assert "- Animal | Bird | Osprey" in captured["user_prompt"]


def test_cli_session_gap_builds_a_plan_for_the_batch(tmp_path: Path) -> None:
    """--session-gap groups the resolved batch and hands the plan to run_batch."""
    first = _make_jpeg(tmp_path / "a.cr3")
    second = _make_jpeg(tmp_path / "b.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(first), "--input", str(second), "--session-gap", "30"])

    plan = captured["session_plan"]
    assert plan is not None
    assert plan.sessions == [[first.resolve(), second.resolve()]]


def test_cli_without_session_gap_passes_no_plan(tmp_path: Path) -> None:
    """The default keeps the per-photo behavior, with no grouping pass at all."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["session_plan"] is None


def test_cli_exits_when_the_vocabulary_file_has_no_terms(tmp_path: Path) -> None:
    """An unusable vocabulary stops the run before any model call, with exit 1."""
    image = _make_jpeg(tmp_path / "img.cr3")
    vocabulary = tmp_path / "keywords.txt"
    vocabulary.write_text("# nothing here\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--vocabulary", str(vocabulary)])

    assert exit_info.value.code == 1
    assert "image_files" not in captured  # run_batch never invoked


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


def _rich_outcome(file: Path) -> ImageOutcome:
    """Build an ImageOutcome with the EXIF/merged-keyword fields the CSV report reads."""
    return ImageOutcome(
        file=file,
        success=True,
        from_cache=False,
        retry=False,
        title="A Title",
        description="A description.",
        keywords=["Beach", "Sunset"],
        input_tokens=42,
        output_tokens=7,
        total_tokens=49,
        seconds=1.5,
        written_keywords=["Beach", "Sunset"],
        hierarchical_keywords=["Nature|Beach"],
        existing_keywords=["Old"],
        camera_info={"EXIF:Model": "Canon EOS R5", "EXIF:LensModel": "RF 100mm"},
        location_tags={"XMP:City": "Hamburg", "XMP:Country": "Germany"},
        gps_position="53 N, 9 E",
    )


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


# ---------------------------------------------------------------------------
# --csv-file report
# ---------------------------------------------------------------------------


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


def test_cli_newer_than_filters_input_batch(tmp_path: Path) -> None:
    """--newer-than parses the timestamp and drops files older than the bound."""
    import os  # noqa: PLC0415 - test-local import.
    from datetime import UTC, datetime, timedelta  # noqa: PLC0415 - test-local import.

    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}
    boundary = datetime(2024, 1, 1, tzinfo=UTC)
    old_ts = (boundary - timedelta(days=10)).timestamp()
    os.utime(image, (old_ts, old_ts))

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        exit_code = _run_app(["--input", str(image), "--newer-than", "2024-01-01"])

    # The lone file is older than the bound so run_batch should never be invoked.
    assert exit_code == 0
    assert "image_files" not in captured


def test_cli_older_than_filters_input_batch(tmp_path: Path) -> None:
    """
    --older-than parses the timestamp and drops files newer than the bound.

    The mirror of the --newer-than test: without it, swapping the two keyword arguments handed to
    apply_date_filter (or dropping older_than entirely) passed the whole suite.
    """
    import os  # noqa: PLC0415 - test-local import.
    from datetime import UTC, datetime, timedelta  # noqa: PLC0415 - test-local import.

    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}
    boundary = datetime(2024, 1, 1, tzinfo=UTC)
    new_ts = (boundary + timedelta(days=10)).timestamp()
    os.utime(image, (new_ts, new_ts))

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        exit_code = _run_app(["--input", str(image), "--older-than", "2024-01-01"])

    # The lone file is newer than the bound so run_batch should never be invoked.
    assert exit_code == 0
    assert "image_files" not in captured


def test_cli_date_window_applies_both_bounds(tmp_path: Path) -> None:
    """--newer-than and --older-than combine into a window; only the inside file survives."""
    import os  # noqa: PLC0415 - test-local import.
    from datetime import UTC, datetime  # noqa: PLC0415 - test-local import.

    before = _make_jpeg(tmp_path / "before.cr3")
    inside = _make_jpeg(tmp_path / "inside.cr3")
    after = _make_jpeg(tmp_path / "after.cr3")
    for path, when in (
        (before, datetime(2023, 6, 1, tzinfo=UTC)),
        (inside, datetime(2024, 6, 1, tzinfo=UTC)),
        (after, datetime(2025, 6, 1, tzinfo=UTC)),
    ):
        os.utime(path, (when.timestamp(), when.timestamp()))

    captured: dict[str, Any] = {}
    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            [
                "--input",
                str(tmp_path),
                "--newer-than",
                "2024-01-01T00:00:00+00:00",
                "--older-than",
                "2025-01-01T00:00:00+00:00",
            ],
        )

    assert [p.name for p in captured["image_files"]] == [inside.name]


@pytest.mark.parametrize("value", ["0001-01-01", "9999-12-31"])
def test_cli_rejects_a_date_at_the_edge_of_the_calendar(tmp_path: Path, value: str) -> None:
    """Such a date parsed, then overflowed in the local zone and escaped as a traceback."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--newer-than", value])
    assert exit_info.value.code in {0, 2}  # refused in a zone it overflows, accepted elsewhere


@pytest.mark.parametrize("flag", ["--newer-than", "--older-than"])
def test_cli_rejects_malformed_date_as_a_usage_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    """A date that is no ISO 8601 is a typo on the command line: exit 2, as for any bad flag."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), flag, "yesterday"])
    assert exit_info.value.code == 2  # noqa: PLR2004 - a usage error
    assert "image_files" not in captured
    assert "ISO 8601" in capsys.readouterr().err


def test_parse_filter_date_treats_naive_as_local_time() -> None:
    """A naive ISO date attaches the system local zone, not UTC."""
    from datetime import datetime  # noqa: PLC0415 - test-local import.

    parsed = cli_options.parse_filter_date("2024-01-01T00:00:00")
    assert parsed is not None
    assert parsed.tzinfo is not None
    # Wall-clock fields are preserved verbatim: the user wrote midnight local.
    naive_expected = datetime(2024, 1, 1, 0, 0, 0)  # noqa: DTZ001 - naive on purpose.
    assert parsed.replace(tzinfo=None) == naive_expected
    # Attached offset matches the system's local offset for *that* wall-clock
    # time (which may differ from "now" across DST boundaries). Comparing
    # against datetime.astimezone() of the same naive moment guards against
    # the parser silently falling back to UTC.
    assert parsed.utcoffset() == naive_expected.astimezone().utcoffset()


def test_parse_filter_date_preserves_explicit_timezone() -> None:
    """An ISO string that already carries a timezone is passed through unchanged."""
    parsed = cli_options.parse_filter_date("2024-01-01T00:00:00+00:00")
    assert parsed is not None
    offset = parsed.utcoffset()
    assert offset is not None
    assert offset.total_seconds() == 0


def test_parse_filter_date_returns_none_for_none() -> None:
    """Passing None short-circuits without raising."""
    assert cli_options.parse_filter_date(None) is None


def test_cli_skips_cache_when_open_fails(tmp_path: Path) -> None:
    """--cache-file with an unusable target still lets the batch run (no cache)."""
    image = _make_jpeg(tmp_path / "img.cr3")
    cache_path = tmp_path / "cache.sqlite3"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch("photo_tagger.cache.InferenceCache", side_effect=OSError("denied")),
    ):
        _run_app(["--input", str(image), "--cache-file", str(cache_path)])

    # run_batch was invoked, and the cache kwarg fell through as None.
    assert captured.get("image_files") == [image.resolve()]
    assert captured.get("cache") is None


def test_cli_cache_file_opened_is_passed_and_closed(tmp_path: Path) -> None:
    """A usable --cache-file opens a cache, hands it to run_batch, and closes it in the finally."""
    image = _make_jpeg(tmp_path / "img.cr3")
    cache_path = tmp_path / "cache.sqlite3"
    captured: dict[str, Any] = {}

    # Spy on the opened cache so the close is actually asserted: cache_path.exists() alone
    # holds even if the finally block stops closing (a real handle leak on Windows).
    from photo_tagger.cache import open_cache  # noqa: PLC0415 - test-local import.

    spies: list[MagicMock] = []

    def spying_open_cache(path: Path, *, namespace: str) -> MagicMock:
        spy = MagicMock(wraps=open_cache(path, namespace=namespace))
        spies.append(spy)
        return spy

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch.object(cli_run, "open_cache", spying_open_cache),
    ):
        _run_app(["--input", str(image), "--cache-file", str(cache_path)])

    assert cache_path.exists()
    assert captured["cache"] is spies[0]  # the opened cache reached run_batch
    spies[0].close.assert_called_once()  # and the finally closed it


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


def test_cli_closes_the_cache_when_building_the_run_fails(tmp_path: Path) -> None:
    """
    A failure after the cache is opened still closes it, so its SQLite handle cannot leak.

    Only the CSV writer used to be closed here. The cache is opened in the same step and the run
    that would have closed it never starts, so its handle stayed open for the life of the process.
    """
    image = _make_jpeg(tmp_path / "img.cr3")
    cache = MagicMock()

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "open_cache", return_value=cache),
        patch.object(cli_run, "open_journal", side_effect=OSError("no state dir")),
        pytest.raises(OSError, match="no state dir"),
    ):
        main_module.app(["--input", str(image), "--cache-file", str(tmp_path / "c.sqlite")])

    cache.close.assert_called_once()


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


def test_cli_no_progress_disables_the_bar(tmp_path: Path) -> None:
    """--no-progress reaches run_batch as progress=None (batch_progress yields no callback)."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--no-progress"])

    assert "progress" in captured
    assert captured["progress"] is None


def test_cli_lock_file_blocks_second_run(tmp_path: Path) -> None:
    """A second --lock-file invocation while another holds the lock exits with code 1."""
    from photo_tagger.locking import FileLock  # noqa: PLC0415 - test-local import.

    image = _make_jpeg(tmp_path / "img.cr3")
    lock_path = tmp_path / "run.lock"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    # Hold the lock in this thread, then invoke the CLI which should fail to acquire.
    with FileLock(lock_path), setup, create_agent, run_batch, pytest.raises(SystemExit):
        main_module.app(["--input", str(image), "--lock-file", str(lock_path)])

    # run_batch never ran because the CLI bailed out at lock acquisition.
    assert "image_files" not in captured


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


def test_cli_log_setup_failure_exits_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    An OSError from setup_logging (e.g. an unwritable --log-folder) exits 1 with a clean message.

    Regression test: this used to propagate as a raw OSError traceback instead of the same clean
    "log and exit 1" pattern every other pre-flight failure in this command already follows. Cannot
    rely on the logger for the message: setup_logging removes the default sink before it can fail,
    so nothing is guaranteed to be listening.
    """
    image = _make_jpeg(tmp_path / "img.cr3")

    with (
        patch.object(cli_run, "setup_logging", side_effect=OSError("disk full")),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.app(["--input", str(image)])

    assert exc_info.value.code == 1
    assert "disk full" in capsys.readouterr().err


def test_cli_otel_without_an_endpoint_exits_before_tagging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    ``--otel`` with nowhere to send traces stops the run instead of tagging untraced.

    Somebody who passed the flag wants the traces. Tagging the batch anyway would burn the model
    calls they were trying to observe and leave them to notice the empty collector afterwards.
    """
    image = _make_jpeg(tmp_path / "img.cr3")
    for name in ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)

    with (
        patch.object(cli_run, "create_agent") as agent_mock,
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.app(["--input", str(image), "--otel", "--log-folder", str(tmp_path / "logs")])

    assert exc_info.value.code == 1
    agent_mock.assert_not_called()


def test_cli_lock_file_open_failure_exits(tmp_path: Path) -> None:
    """An OSError while opening the lock file (e.g. unwritable dir) exits with code 1."""
    image = _make_jpeg(tmp_path / "img.cr3")
    lock_path = tmp_path / "run.lock"
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with (
        setup,
        create_agent,
        run_batch,
        patch.object(cli_run, "FileLock", side_effect=OSError("disk full")),
        pytest.raises(SystemExit),
    ):
        main_module.app(["--input", str(image), "--lock-file", str(lock_path)])

    assert "image_files" not in captured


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


# ---------------------------------------------------------------------------
# read_prompt_file edge cases
# ---------------------------------------------------------------------------


def test_read_prompt_file_exits_on_empty_file(tmp_path: Path) -> None:
    """A prompt file that contains only whitespace is rejected with SystemExit."""
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli_run.read_prompt_file(prompt)


def test_read_prompt_file_exits_cleanly_on_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    """A Latin-1 prompt file ended the run with a UnicodeDecodeError traceback."""
    prompt = tmp_path / "prompt.txt"
    prompt.write_bytes("Describe the photo \u00e9".encode("latin-1"))  # "é" is one byte, 0xE9
    with pytest.raises(SystemExit):
        cli_run.read_prompt_file(prompt)


def test_read_prompt_file_exits_on_read_error(tmp_path: Path) -> None:
    """An unreadable prompt file triggers SystemExit."""
    prompt = tmp_path / "missing.txt"
    with pytest.raises(SystemExit):
        cli_run.read_prompt_file(prompt)


def test_read_prompt_file_returns_default_when_none() -> None:
    """Passing None returns the built-in default prompt."""
    from photo_tagger.config import DEFAULT_USER_PROMPT  # noqa: PLC0415

    assert cli_run.read_prompt_file(None) == DEFAULT_USER_PROMPT


# ---------------------------------------------------------------------------
# doctor command
# ---------------------------------------------------------------------------


@pytest.fixture
def _host_video_check_left_out() -> Iterator[None]:
    """Keep the doctor tests off the host's PyAV: whether it is installed is not theirs to test."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    video = CheckResult("Video", ok=True, detail="PyAV 19.1.0, FFmpeg 9.1")
    with patch("photo_tagger.diagnostics.check_video", return_value=video):
        yield


@pytest.mark.parametrize(
    ("pyav", "shown"),
    [(None, "not installed (the video extra adds it)"), ("real", "PyAV ")],
)
def test_doctor_shows_the_video_row_with_and_without_the_extra(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pyav: str | None,
    shown: str,
) -> None:
    """Either way the row is there, and neither way fails the run."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    if pyav is None:
        monkeypatch.setitem(sys.modules, "av", None)
    else:
        pytest.importorskip("av")
    ok = [CheckResult("ExifTool", ok=True, detail="/usr/bin/exiftool")]
    with patch("photo_tagger.diagnostics.run_checks", return_value=ok):
        main_module.doctor(provider="lmstudio", model="m", url=None, api_key=None)

    assert shown in capsys.readouterr().out


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_exits_zero_when_all_checks_pass() -> None:
    """A clean checklist returns normally (cyclopts treats no SystemExit as exit 0)."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    ok = [CheckResult("ExifTool", ok=True, detail="/usr/bin/exiftool")]
    with patch("photo_tagger.diagnostics.run_checks", return_value=ok):
        # No SystemExit means success; _run_app would swallow one if raised.
        main_module.doctor(provider="lmstudio", model="m", url=None, api_key=None)


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_exits_one_when_a_check_fails() -> None:
    """A failing check makes the command raise SystemExit(1)."""
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    bad = [CheckResult("ExifTool", ok=False, detail="missing")]
    with (
        patch("photo_tagger.diagnostics.run_checks", return_value=bad),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.doctor(provider="lmstudio", model="m", url=None, api_key=None)
    assert exc_info.value.code == 1


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_honors_the_config_file_through_the_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Invoking the real subcommand picks up config-file defaults, as its docstring promises.

    The other doctor tests call the function directly with kwargs, which can never catch a
    ConfigFileSource regression specific to subcommands (say, config keys doctor has no flag for
    suddenly erroring, or the [provider] table not reaching --model).
    """
    from photo_tagger.diagnostics import CheckResult  # noqa: PLC0415 - test-local import.

    _point_config_at(
        tmp_path,
        monkeypatch,
        '[provider]\nmodel_name = "configured-model"\n\n[inference]\nmax_tokens = 500\n',
    )
    received: dict[str, Any] = {}

    def fake_run_checks(provider: str, model: str, **kwargs: Any) -> list[Any]:  # noqa: ANN401
        received["provider"] = provider
        received["model"] = model
        received.update(kwargs)
        return [CheckResult("ExifTool", ok=True, detail="ok")]

    with (
        patch("photo_tagger.diagnostics.run_checks", side_effect=fake_run_checks),
        contextlib.suppress(SystemExit),
    ):
        main_module.app(["doctor"])

    assert received["model"] == "configured-model"
    assert received["provider"] == "lmstudio"  # untouched fields keep their built-in defaults


# ---------------------------------------------------------------------------
# gui command (lazy PySide6 import)
# ---------------------------------------------------------------------------


def test_gui_reports_missing_pyside6(capsys: pytest.CaptureFixture[str]) -> None:
    """Without the optional extra, the command exits 1 with a pip install hint."""

    def raise_import_error(_name: str) -> object:
        msg = "No module named 'PySide6'"
        raise ImportError(msg, name="PySide6")

    with (
        patch("photo_tagger.cli.app.importlib.import_module", raise_import_error),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.gui()
    assert exc_info.value.code == 1
    assert "photo-tagger[gui]" in capsys.readouterr().err


def test_gui_propagates_non_qt_import_errors(capsys: pytest.CaptureFixture[str]) -> None:
    """
    An ImportError from inside the gui module chain is not "PySide6 missing".

    Regression test: a broken transitive dependency used to be reported with the pip install hint,
    sending the user to reinstall an extra that was never the problem.
    """

    def raise_import_error(_name: str) -> object:
        msg = "cannot import name 'Broken' from 'somewhere.else'"
        raise ImportError(msg, name="somewhere.else")

    with (
        patch("photo_tagger.cli.app.importlib.import_module", raise_import_error),
        pytest.raises(ImportError, match=r"somewhere\.else"),
    ):
        main_module.gui()
    assert "photo-tagger[gui]" not in capsys.readouterr().err


def test_gui_launches_when_available() -> None:
    """When PySide6 is present, the command delegates to gui.launch() and exits with its code."""
    fake_gui = type("FakeGui", (), {"launch": staticmethod(lambda: 0)})
    with (
        patch("photo_tagger.cli.app.importlib.import_module", return_value=fake_gui),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.gui()
    assert exc_info.value.code == 0


# ---------------------------------------------------------------------------
# telemetry wiring
# ---------------------------------------------------------------------------


def _run_batch_firing_complete(
    image_files: list[Path],
    _agent: object,
    _options: object,
    **kwargs: object,
) -> object:
    """Stand-in for run_batch that drives the on_complete callback so the beacon fires."""
    on_complete = kwargs.get("on_complete")
    if on_complete is not None:
        on_complete(BatchTotals(total_files=len(image_files)))  # type: ignore[operator, ty:not-callable]
    return None


def test_cli_emits_telemetry_on_completion(tmp_path: Path) -> None:
    """A successful run reports interface, provider, model, and batch size to telemetry."""
    image = _make_jpeg(tmp_path / "img.cr3")
    emitted: dict[str, Any] = {}

    def fake_emit(run: Any, *, enabled: bool, block: bool = False) -> None:  # noqa: ANN401
        emitted["run"] = run
        emitted["enabled"] = enabled
        emitted["block"] = block

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_run_batch_firing_complete),
        patch.object(telemetry, "emit", side_effect=fake_emit),
    ):
        _run_app(["--input", str(image), "--provider", "ollama", "--model", "my-vlm"])

    assert emitted["enabled"] is True
    assert emitted["block"] is True
    assert emitted["run"].interface == "cli"
    assert emitted["run"].provider == "ollama"
    assert emitted["run"].model == "my-vlm"
    assert emitted["run"].batch_size == 1


def test_cli_no_telemetry_flag_disables_and_silences_notice(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--no-telemetry passes enabled=False to emit and suppresses the first-run notice."""
    image = _make_jpeg(tmp_path / "img.cr3")
    emitted: dict[str, Any] = {}

    def fake_emit(_run: Any, *, enabled: bool, block: bool = False) -> None:  # noqa: ANN401
        emitted["enabled"] = enabled

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_run_batch_firing_complete),
        patch.object(telemetry, "emit", side_effect=fake_emit),
    ):
        _run_app(["--input", str(image), "--no-telemetry"])

    assert emitted["enabled"] is False
    assert "anonymous usage stats" not in capsys.readouterr().err


def test_cli_telemetry_notice_shown_only_on_first_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With telemetry on (the default), the disclosure prints once and stays quiet after."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
        first_run_err = capsys.readouterr().err
        _run_app(["--input", str(image)])
        second_run_err = capsys.readouterr().err

    assert "anonymous usage stats" in first_run_err
    assert "anonymous usage stats" not in second_run_err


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


def _point_config_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Write *text* to a TOML file and point PHOTO_TAGGER_CONFIG at it for this test."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(cfg))


def test_config_file_fills_flags_the_user_did_not_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Config values reach the pipeline when the corresponding flags are absent."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        "workers = 2\n\n[inference]\nmax_tokens = 500\n\n[output]\nbackup_xmp = false\n",
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["options"].max_tokens == 500  # noqa: PLR2004
    assert captured["options"].backup_xmp is False
    assert captured["workers"] == 2  # noqa: PLR2004


def test_config_file_survives_sibling_cli_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Passing one flag from a group must not reset the group's other fields to built-ins.

    Regression test: config defaults used to be baked into the default group instances, and cyclopts
    rebuilds a group from class defaults whenever any of its flags is passed, silently dropping the
    config values of every sibling field.
    """
    _point_config_at(tmp_path, monkeypatch, "[inference]\nmax_tokens = 500\n")
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--temperature", "0.9"])

    assert captured["options"].temperature == 0.9  # noqa: PLR2004
    assert captured["options"].max_tokens == 500  # noqa: PLR2004


def test_config_file_sets_a_flag_a_command_shares_its_name_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    ``[output] vocabulary`` must reach the run even though a ``vocabulary`` command exists.

    Regression test: cyclopts drops every flat-config key that names a subcommand before matching it
    against anything, so this key was silently ignored the moment the command was added, while the
    keys next to it in the same table kept working.
    """
    listing = tmp_path / "keywords.txt"
    listing.write_text("Osprey\n", encoding="utf-8")
    _point_config_at(
        tmp_path,
        monkeypatch,
        f'[output]\nvocabulary = "{listing.as_posix()}"\nmax_keywords = 7\nmax_keyword_depth = 2\n',
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    vocabulary = captured["options"].vocabulary
    assert vocabulary is not None
    assert vocabulary.match("ospreys") == "Osprey"
    assert captured["options"].max_new_keywords == 7  # noqa: PLR2004 - the key next to it
    assert captured["options"].max_keyword_depth == 2  # noqa: PLR2004 - the key next to it


def test_cli_flag_beats_a_config_key_a_command_shares_its_name_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command line still wins for a key applied outside cyclopts' own config layer."""
    from_config = tmp_path / "config-keywords.txt"
    from_config.write_text("Osprey\n", encoding="utf-8")
    from_flag = tmp_path / "flag-keywords.txt"
    from_flag.write_text("Tractor\n", encoding="utf-8")
    _point_config_at(
        tmp_path,
        monkeypatch,
        f'[output]\nvocabulary = "{from_config.as_posix()}"\n',
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--vocabulary", str(from_flag)])

    assert captured["options"].vocabulary.terms == ("Tractor",)


def test_cli_pairs_raw_and_jpeg_unless_told_not_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairing is on by default, and --no-pair-raw-jpeg reaches the pipeline."""
    _point_config_at(tmp_path, monkeypatch, "")
    image = _make_jpeg(tmp_path / "img.cr3")
    seen: list[bool] = []
    for argv in ([], ["--no-pair-raw-jpeg"]):
        captured: dict[str, Any] = {}
        setup, create_agent, run_batch = _patches(captured)
        with setup, create_agent, run_batch:
            _run_app(["--input", str(image), *argv])
        seen.append(captured["options"].pair_raw_jpeg)

    assert seen == [True, False]


def test_cli_flag_overrides_config_file_for_the_same_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit flag beats the config file for that field."""
    _point_config_at(tmp_path, monkeypatch, "[inference]\nmax_tokens = 500\n")
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--max-tokens", "800"])

    assert captured["options"].max_tokens == 800  # noqa: PLR2004


def test_cli_config_overrides_translates_field_names_to_option_names() -> None:
    """Renamed fields map to their CLI spelling; unknown keys and tables are dropped."""
    from photo_tagger.cli.config_source import cli_config_overrides  # noqa: PLC0415

    flat = cli_config_overrides(
        {
            "provider": {"model_name": "my-vlm", "api_base_url": "http://h:1/v1", "nope": 1},
            "output": {"use_sidecar": False},
            "telemetry": {"enabled": False},
            "display": {"progress_bar": False, "json_output": True},
            "workers": 4,
            "recursive": True,
            "exiftool_path": "/x/exiftool",
            "future_table": {"key": "value"},
        },
    )

    assert flat == {
        "model": "my-vlm",
        "url": "http://h:1/v1",
        "write-sidecar": False,
        "telemetry": False,
        "progress": False,
        "json": True,
        "workers": 4,
        "recursive": True,
    }


@pytest.mark.parametrize(
    ("telemetry", "expected"),
    [(False, False), ({"enabled": "nope"}, False), ({"enabled": "on"}, True), ({}, True)],
)
def test_cli_config_overrides_reads_telemetry_like_every_frontend(
    telemetry: object,
    *,
    expected: bool,
) -> None:
    """A top-level opt-out counts for `tag`, and a value that is no clear yes fails closed."""
    from photo_tagger.cli.config_source import cli_config_overrides  # noqa: PLC0415

    assert cli_config_overrides({"telemetry": telemetry}, command="tag") == {"telemetry": expected}


@pytest.mark.parametrize(
    ("sidecar_mode", "use_sidecar", "expected"),
    [
        # Nothing asked: the non-destructive default.
        (None, None, "all"),
        # The old two-state flags still mean what they always did.
        (None, True, "all"),
        (None, False, "none"),
        # The mode is the specific answer, so it wins over the shorthand either way.
        ("raw", None, "raw"),
        ("raw", False, "raw"),
        ("none", True, "none"),
    ],
)
def test_resolve_sidecar_mode_precedence(
    sidecar_mode: str | None,
    expected: str,
    *,
    use_sidecar: bool | None,
) -> None:
    """--sidecar-mode wins; --write-sidecar/--embed-in-photo stay the two-state shorthand."""
    from photo_tagger.cli.options import OutputConfig, resolve_sidecar_mode  # noqa: PLC0415

    output = OutputConfig(sidecar_mode=sidecar_mode, use_sidecar=use_sidecar)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert resolve_sidecar_mode(output) == expected


@pytest.mark.parametrize(
    ("notify_flag", "sound_flag", "expected"),
    [
        (None, False, (False, False)),
        (False, False, (False, False)),
        (True, False, (True, False)),
        (True, True, (True, True)),
        # --notify-sound alone: the sound is how the notification announces itself.
        (None, True, (True, True)),
        # A typed --no-notify (or notify = false in the config file) beats the sound.
        (False, True, (False, False)),
    ],
)
def test_resolve_notify_precedence(
    expected: tuple[bool, bool],
    *,
    notify_flag: bool | None,
    sound_flag: bool,
) -> None:
    """The two alert flags fold into (raise an alert, make it audible)."""
    from photo_tagger.cli.options import DisplayConfig, resolve_notify  # noqa: PLC0415

    display = DisplayConfig(notify=notify_flag, notify_sound=sound_flag)

    assert resolve_notify(display) == expected


def test_sidecar_mode_reaches_the_pipeline_options() -> None:
    """A config file's [output] sidecar_mode lands on the options the pipeline writes with."""
    from photo_tagger.cli.options import load_defaults, to_processing_options  # noqa: PLC0415

    defaults = load_defaults({"output": {"sidecar_mode": "raw"}})

    options = to_processing_options(defaults.output, defaults.inference)

    assert options.sidecar_mode == "raw"


def test_sidecar_overrides_reach_the_pipeline_options() -> None:
    """A config file's [output] sidecar_overrides lands on the options, parsed per extension."""
    from photo_tagger.cli.options import load_defaults, to_processing_options  # noqa: PLC0415

    defaults = load_defaults({"output": {"sidecar_overrides": ["DNG=photo"]}})

    options = to_processing_options(defaults.output, defaults.inference)

    assert options.sidecar_overrides == {".dng": "photo"}


def test_sidecar_override_flag_reaches_the_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag wins over the config file's list, and it leaves the mode it sits beside alone."""
    _point_config_at(tmp_path, monkeypatch, '[output]\nsidecar_overrides = ["tif=both"]\n')
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--sidecar-override", "dng=photo"])

    # A list flag replaces the config's list, as every repeatable flag does.
    assert captured["options"].sidecar_overrides == {".dng": "photo"}
    assert captured["options"].sidecar_mode == "all"


def test_sidecar_override_typo_fails_before_any_photo(tmp_path: Path) -> None:
    """A wrong target is a parse error, not a run that quietly writes sidecars instead."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--sidecar-override", "dng=embed"])

    assert exit_info.value.code != 0
    assert "options" not in captured


def test_preserve_flags_reach_the_pipeline_per_field() -> None:
    """Each field's keep-or-replace answer travels on its own, keywords included."""
    from photo_tagger.cli.options import load_defaults, to_processing_options  # noqa: PLC0415

    defaults = load_defaults(
        {"output": {"preserve_description": True, "preserve_keywords": False}},
    )

    options = to_processing_options(defaults.output, defaults.inference)

    assert options.preserve_existing_description is True
    assert options.preserve_existing_title is False
    assert options.preserve_existing_kw is False


def test_main_reports_unhandled_crashes_and_re_raises(tmp_path: Path) -> None:
    """
    A crash escaping the CLI fires one anonymous crash beacon and still surfaces the traceback.

    SystemExit (clean error handling) must never be reported as a crash.
    """
    image = _make_jpeg(tmp_path / "img.cr3")
    crashes: list[dict[str, Any]] = []

    def fake_emit_crash(exc: BaseException, **kwargs: Any) -> None:  # noqa: ANN401
        crashes.append({"exc": exc, **kwargs})

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=RuntimeError("boom")),
        patch.object(telemetry, "emit_crash", side_effect=fake_emit_crash),
        pytest.raises(RuntimeError, match="boom"),
    ):
        main_module.main(["--input", str(image)])

    assert len(crashes) == 1
    assert isinstance(crashes[0]["exc"], RuntimeError)
    assert crashes[0]["interface"] == "cli"


def test_a_crash_honors_a_typed_telemetry_flag_once_the_line_was_parsed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parsed --telemetry beats the file's opt-out on a crash, as it does on the way out."""
    config = tmp_path / "config.toml"
    config.write_text("[telemetry]\nenabled = false\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    crashes: list[dict[str, Any]] = []

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=RuntimeError("boom")),
        patch.object(telemetry, "emit_crash", side_effect=lambda _e, **kw: crashes.append(kw)),
        pytest.raises(RuntimeError, match="boom"),
    ):
        main_module.main(["--input", str(image), "--telemetry"])

    assert crashes[0]["enabled"] is True


def test_a_first_run_crash_shows_the_notice_before_its_beacon(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A crash on the very first run is the first beacon, so the disclosure must come before it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    notice_before_send: list[bool] = []

    def fake_emit_crash(_exc: BaseException, **_kwargs: Any) -> None:  # noqa: ANN401
        notice_before_send.append(not telemetry.notice_due())

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=RuntimeError("boom")),
        patch.object(telemetry, "emit_crash", side_effect=fake_emit_crash),
        pytest.raises(RuntimeError, match="boom"),
    ):
        main_module.main(["--input", str(image)])

    assert notice_before_send == [True]
    assert "anonymous usage stats" in capsys.readouterr().err


def test_main_does_not_report_clean_exits_as_crashes() -> None:
    """SystemExit from normal error handling passes through without a crash beacon."""
    crashes: list[object] = []
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda *a, **_k: crashes.append(a)),
        patch.object(main_module, "app", side_effect=SystemExit(1)),
        pytest.raises(SystemExit),
    ):
        main_module.main([])
    assert crashes == []


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["undo", "--list"], "undo"),
        (["undo", "--help"], "help"),
        (["--version"], "version"),
        (["-i", "photo.jpg"], "tag"),
        ([], "tag"),
    ],
)
def test_command_reporter_names_the_command(tokens: list[str], expected: str) -> None:
    """Help and the version win over a subcommand, and anything else is the default tag."""
    reporter = cli_telemetry.CommandReporter(
        tokens,
        commands=frozenset({"undo", "watch"}),
        source=ConfigFileSource(),
    )

    assert reporter.command == expected


def test_telemetry_enabled_for_honors_argv_flag() -> None:
    """--no-telemetry and --telemetry=false/0 disable crash and command beacons."""
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--no-telemetry"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry=false"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry=0"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry=true"]) is True
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry", "--telemetry"]) is True
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry=false"]) is True
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry=yes"]) is False
    # cyclopts refuses an unknown spelling, so the scan fails closed on it.
    assert cli_telemetry.telemetry_enabled_for(["--telemetry=on"]) is False
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--", "--no-telemetry"]) is True
    assert cli_telemetry.telemetry_enabled_for(["-i", "x"]) is True


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--telemetry", "false"], True),
        (["--telemetry", "0"], True),
        (["--telemetry=false"], False),
        (["--telemetry=0"], False),
        (["--telemetry=yes"], True),
        (["--no-telemetry"], False),
        (["--no-telemetry=false"], True),
    ],
)
def test_telemetry_enabled_for_matches_what_cyclopts_parses(
    argv: list[str],
    expected: bool,  # noqa: FBT001
) -> None:
    """The early scan agrees with cyclopts, which never takes the next word as a bool's value."""
    app = cyclopts.App(result_action="return_value")

    @app.default
    def _tag(
        inputs: list[str] | None = None,
        *,
        telemetry_config: Annotated[
            TelemetryConfig,
            cyclopts.Parameter(name="*"),
        ] = cli_options.DEFAULT_TELEMETRY_OPTIONS,
    ) -> bool:
        del inputs
        return telemetry_config.enabled

    assert app(argv) is expected
    assert cli_telemetry.telemetry_enabled_for(argv) is expected
    assert cli_telemetry.telemetry_enabled_for(["-i", "x", "--", "--no-telemetry"]) is True
    assert cli_telemetry.telemetry_enabled_for(["-i", "x"]) is True


def test_telemetry_enabled_for_honors_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[telemetry] enabled = false disables crash beacons; an unclear value counts as off too."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry]\nenabled = false\n")
    assert cli_telemetry.telemetry_enabled_for([]) is False

    _point_config_at(tmp_path, monkeypatch, 'telemetry = "not-a-table"\n')
    assert cli_telemetry.telemetry_enabled_for([]) is False


@pytest.mark.parametrize(
    ("variable", "stored_off", "reason"),
    [
        (None, False, telemetry.CONSENT_DEFAULT),
        ("PHOTO_TAGGER_TELEMETRY=0", False, telemetry.CONSENT_ENV_OPT_OUT),
        ("DO_NOT_TRACK=1", False, telemetry.CONSENT_DO_NOT_TRACK),
        (None, True, telemetry.CONSENT_SETTING_OFF),
    ],
)
def test_a_typed_telemetry_flag_overrules_only_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str | None,
    *,
    stored_off: bool,
    reason: str,
) -> None:
    """docs/telemetry.md: --telemetry beats enabled = false, and no other opt-out."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry]\nenabled = false\n")
    if variable is not None:
        name, _, value = variable.partition("=")
        monkeypatch.setenv(name, value)
    if stored_off:
        telemetry.write_gui_pref(enabled=False)

    enabled = cli_telemetry.telemetry_enabled_for(["-i", "x", "--telemetry"])

    assert telemetry.resolve_consent(enabled=enabled).reason == reason


def test_suite_is_isolated_from_developer_config() -> None:
    """
    Conftest points PHOTO_TAGGER_CONFIG at an empty file, so defaults are the built-ins.

    Guards that isolation: a real ~/.config/photo-tagger/config.toml must not leak into the suite.
    (A developer config setting a relative ``summary_file`` once wrote a stray file into the repo
    when the on_complete tests fired.)
    """
    defaults = load_defaults()
    assert defaults.artifacts.summary_file is None
    assert defaults.telemetry.enabled is True


def test_load_defaults_reads_exiftool_path() -> None:
    """A config-file exiftool_path surfaces on Defaults; absent means None."""
    assert load_defaults({"exiftool_path": "/x/exiftool"}).exiftool_path == "/x/exiftool"
    assert load_defaults({}).exiftool_path is None


def test_export_exiftool_path_bridges_to_env_without_overriding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fill an unset env var from config; never override an exported one; no-op when unset."""
    import os  # noqa: PLC0415 - test-local

    monkeypatch.setattr(config_file, "configured_exiftool_path", lambda: "/cfg/exiftool")
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    config_file.export_exiftool_path()
    assert os.environ["PHOTO_TAGGER_EXIFTOOL"] == "/cfg/exiftool"

    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/env/exiftool")
    config_file.export_exiftool_path()
    assert os.environ["PHOTO_TAGGER_EXIFTOOL"] == "/env/exiftool"

    monkeypatch.setattr(config_file, "configured_exiftool_path", lambda: None)
    monkeypatch.delenv("PHOTO_TAGGER_EXIFTOOL", raising=False)
    config_file.export_exiftool_path()
    assert "PHOTO_TAGGER_EXIFTOOL" not in os.environ


def test_cli_vocabulary_follows_the_output_language(tmp_path: Path) -> None:
    """--output-language decides whether the vocabulary index folds English plurals."""
    image = _make_jpeg(tmp_path / "img.cr3")
    vocabulary = tmp_path / "keywords.txt"
    vocabulary.write_text("Alle\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            ["--input", str(image), "--vocabulary", str(vocabulary), "--output-language", "German"],
        )

    options = captured["options"]
    assert options.output_language == "German"
    assert options.vocabulary.fold_plurals is False
    assert options.vocabulary.match("Alles") is None


def test_vocabulary_command_builds_a_file_from_the_photos(tmp_path: Path) -> None:
    """The census reads the photos' own keywords and writes a file the tagger can load."""
    image = _make_jpeg(tmp_path / "img.cr3")
    output = tmp_path / "vocabulary.txt"
    report = tmp_path / "dropped.csv"
    census = KeywordCensus()
    census.add(["Animal", "Bird"], weight=5)
    census.add(["One Off"], weight=1)

    with patch(
        "photo_tagger.vocabulary.build.census_from_photos",
        return_value=census,
    ) as counted:
        _run_app(
            [
                "vocabulary",
                "--input",
                str(image),
                "--output",
                str(output),
                "--report",
                str(report),
            ],
        )

    assert list(counted.call_args.args[0]) == [image]
    written = output.read_text(encoding="utf-8")
    assert "Animal\nAnimal|Bird\n" in written
    assert "One Off" not in written
    assert "One Off,1,rare" in report.read_text(encoding="utf-8")


def test_vocabulary_command_reads_a_keyword_export(tmp_path: Path) -> None:
    """--from-export works without any photos, for a catalog that is not on this machine."""
    export = tmp_path / "keywords.txt"
    export.write_text("Animal\n\tBird\nAnimal\n\tBird\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"

    _run_app(["vocabulary", "--from-export", str(export), "--output", str(output)])

    written = output.read_text(encoding="utf-8")
    assert "Bird" in written
    assert "keyword export keywords.txt" in written


def test_vocabulary_command_without_organize_loads_no_model_sdk(tmp_path: Path) -> None:
    """Passing the lazy organize function along loaded half a second of SDKs for nothing."""
    export = tmp_path / "keywords.txt"
    export.write_text("Animal\n\tBird\nAnimal\n\tBird\n", encoding="utf-8")
    script = (
        "import sys\n"
        "from photo_tagger.cli.app import app\n"
        "app(sys.argv[1:], result_action='return_value')\n"
        "leaked = sorted(m for m in ('pydantic_ai', 'openai') if m in sys.modules)\n"
        "assert not leaked, f'vocabulary imported {leaked}'\n"
    )
    output = tmp_path / "vocabulary.txt"
    arguments = ["vocabulary", "--from-export", str(export), "--output", str(output)]

    proc = subprocess.run(  # noqa: S603 - fixed sys.executable and arguments made here.
        [sys.executable, "-c", script, *arguments],
        capture_output=True,
        text=True,
        check=False,
        # The stub that keeps beacons on this machine does not reach a child process.
        env={**os.environ, "PHOTO_TAGGER_TELEMETRY": "off"},
    )

    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert output.exists()


def test_vocabulary_command_reads_an_export_saved_with_a_bom(tmp_path: Path) -> None:
    """A keyword export from a Windows editor starts with a BOM; the first keyword survives it."""
    export = tmp_path / "keywords.txt"
    export.write_bytes(b"\xef\xbb\xbfAnimal\n\tBird\nAnimal\n\tBird\n")
    output = tmp_path / "vocabulary.txt"

    _run_app(["vocabulary", "--from-export", str(export), "--output", str(output)])

    assert output.read_text(encoding="utf-8").splitlines()[-2:] == ["Animal", "Animal|Bird"]


def test_vocabulary_command_exits_1_on_an_export_it_cannot_decode(tmp_path: Path) -> None:
    """A UTF-16 export (or a binary file picked by mistake) is a bad input, not a traceback."""
    export = tmp_path / "keywords.txt"
    export.write_bytes("Osprey\nBird\n".encode("utf-16"))
    output = tmp_path / "vocabulary.txt"

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            ["vocabulary", "--from-export", str(export), "--output", str(output)],
        )

    assert exit_info.value.code == 1
    assert not output.exists()


@pytest.mark.parametrize(
    ("output", "report"),
    [
        ("keywords.txt", None),
        ("./sub/../keywords.txt", None),
        ("v.txt", "keywords.txt"),
        ("v.txt", "v.txt"),
        ("v.txt", "V.TXT"),
    ],
    ids=["source", "source-other-path", "report-on-source", "report", "report-other-case"],
)
def test_vocabulary_command_refuses_one_file_for_two_things(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    output: str,
    report: str | None,
) -> None:
    """The trimmed list replaced the export it came from, or the report replaced the list."""
    (tmp_path / "sub").mkdir()
    export = tmp_path / "keywords.txt"
    export.write_text("Osprey\nIMG 0042\n", encoding="utf-8")
    files = ["--from-export", str(export), "--output", f"{tmp_path}/{output}"]
    if report:
        files += ["--report", f"{tmp_path}/{report}"]

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["vocabulary", *files])

    assert exit_info.value.code == 1
    assert export.read_text(encoding="utf-8") == "Osprey\nIMG 0042\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["keywords.txt", "sub"]
    printed = capsys.readouterr().err
    assert "Choose another file" in printed
    assert "Could not read" not in printed


def test_vocabulary_command_exits_1_when_no_keyword_is_kept(tmp_path: Path) -> None:
    """It wrote a file of comments alone, which --vocabulary then refused, and exited 0."""
    export = tmp_path / "keywords.txt"
    export.write_text("IMG 0042\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["vocabulary", "--from-export", str(export), "--output", str(output)])

    assert exit_info.value.code == 1
    assert not output.exists()


def test_vocabulary_command_exits_1_without_a_source(tmp_path: Path) -> None:
    """Neither photos nor an export means there is nothing to count."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["vocabulary", "--output", str(tmp_path / "out.txt")])

    assert exit_info.value.code == 1


def test_vocabulary_command_exits_1_when_no_keywords_are_found(tmp_path: Path) -> None:
    """An untagged library cannot seed a vocabulary, so it says so instead of writing a file."""
    image = _make_jpeg(tmp_path / "img.cr3")
    output = tmp_path / "vocabulary.txt"

    with (
        patch("photo_tagger.vocabulary.build.census_from_photos", return_value=KeywordCensus()),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["vocabulary", "--input", str(image), "--output", str(output)])

    assert exit_info.value.code == 1
    assert not output.exists()


def test_vocabulary_command_organizes_when_asked(tmp_path: Path) -> None:
    """--organize hands the trimmed list and the provider flags to the model pass."""
    export = tmp_path / "keywords.txt"
    export.write_text("Golden Hour\nGolden Hour\nGolden Light\nGolden Light\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"
    census = KeywordCensus()
    census.add(["Golden Hour"], weight=2)
    organized = TrimResult(kept=["Golden Hour"], census=census, synonyms={})
    stats = OrganizeStats(model_name="test-model", categories=["Lighting"], grouped=1)

    with patch.object(cli_vocabulary, "organize", return_value=(organized, stats)) as organizer:
        _run_app(
            [
                "vocabulary",
                "--from-export",
                str(export),
                "--output",
                str(output),
                "--organize",
                "--model",
                "test-model",
                "--provider",
                "ollama",
            ],
        )

    kwargs = organizer.call_args.kwargs
    assert kwargs["provider_name"] == "ollama"
    assert kwargs["model_name"] == "test-model"
    written = output.read_text(encoding="utf-8")
    assert "Organized by test-model" in written
    assert "Categories (written to your photos as parents): Lighting" in written


def test_vocabulary_command_reports_a_missing_exiftool_as_a_read_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No ExifTool means the photos could not be read; blaming the output file would mislead."""
    image = _make_jpeg(tmp_path / "img.jpg")
    output = tmp_path / "vocabulary.txt"

    with (
        patch("photo_tagger.metadata.exiftool_io.exiftool_executable", return_value=None),
        patch("photo_tagger.metadata.exiftool_io.find_program", return_value=None),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["vocabulary", "--input", str(image), "--output", str(output)])

    printed = capsys.readouterr()
    assert exit_info.value.code == 1
    assert "Could not read the keyword source" in printed.err  # like show and set, not the output
    assert "Could not read the keyword source" not in printed.out
    assert "Could not write" not in printed.err
    assert not output.exists()


def test_vocabulary_command_exits_1_when_the_provider_is_unreachable(tmp_path: Path) -> None:
    """Asking for --organize and silently not organizing would be worse than stopping."""
    export = tmp_path / "keywords.txt"
    export.write_text("Bird\nBird\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"

    with (
        patch.object(cli_vocabulary, "organize", side_effect=ProviderError("no provider")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(
            ["vocabulary", "--from-export", str(export), "--output", str(output), "--organize"],
        )

    assert exit_info.value.code == 1


# ---------------------------------------------------------------------------
# undo command
# ---------------------------------------------------------------------------


def _journal_with(tmp_path: Path, target: Path, *, created: bool) -> Path:
    """Write a one-entry journal describing *target* as it currently is on disk."""
    stat = target.stat()
    journal = tmp_path / "runs" / "20260501090000-1.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(
        json.dumps(
            {
                "image": str(target.with_suffix(".cr3")),
                "target": str(target),
                "created": created,
                "backup": None,
                "size": stat.st_size,
                "mtime": stat.st_mtime,
            },
        )
        + "\n",
        encoding="utf-8",
    )
    return journal


def test_undo_exits_when_there_is_nothing_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine that never tagged anything gets a message and exit 1, not a traceback."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo"])
    assert exit_info.value.code == 1


def test_undo_puts_back_the_last_run(tmp_path: Path) -> None:
    """A created sidecar is deleted, and the journal is retired so the next undo steps back."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal)])

    assert not sidecar.exists()
    assert not journal.exists()
    assert journal.with_name(journal.name + ".undone").exists()


def test_undo_dry_run_leaves_the_files_alone(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run reports the same plan without carrying it out, and keeps the journal."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal), "--dry-run"])

    assert sidecar.exists()
    assert journal.exists()
    assert "would be put back" in capsys.readouterr().out


def test_undo_exits_1_when_an_entry_is_left_alone(tmp_path: Path) -> None:
    """A file changed since the run blocks a clean exit, so scripts notice."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)
    sidecar.write_text("edited since the run", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo", "--run", str(journal)])

    assert exit_info.value.code == 1
    assert sidecar.exists()
    assert journal.exists()


@pytest.fixture
def two_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Record two runs, and delete by hand the sidecar that the newer one wrote."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = runs_dir()
    folder.mkdir(parents=True)
    journals = []
    for name, day in (("old", "01"), ("new", "02")):
        sidecar = tmp_path / f"{name}.xmp"
        sidecar.write_text("generated", encoding="utf-8")
        journal = _journal_with(tmp_path, sidecar, created=True)
        journals.append(journal.rename(folder / f"202605{day}090000-1.jsonl"))
    (tmp_path / "new.xmp").unlink()
    return journals[0], journals[1]


def _undo_output(capsys: pytest.CaptureFixture[str], *flags: str) -> str:
    """Run an undo that leaves something alone, and return what it printed."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo", *flags])
    assert exit_info.value.code == 1
    return capsys.readouterr().out


def test_undo_that_puts_nothing_back_names_the_run_before_it(
    two_runs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A sidecar deleted by hand kept its run the newest one, so a plain undo never got past it."""
    older, newer = two_runs

    assert f"undo --run {older}" in _undo_output(capsys).replace("'", "").replace('"', "")
    assert newer.exists()
    # Copied after a preview, the command must still be one.
    assert "--dry-run" in _undo_output(capsys, "--dry-run")

    # The same run named by a relative path.
    monkeypatch.chdir(newer.parent)
    assert older.name in _undo_output(capsys, "--run", newer.name)

    # The oldest run has none before it.
    (tmp_path / "old.xmp").unlink()
    assert "--run" not in _undo_output(capsys, "--run", str(older))


@pytest.mark.parametrize("content", [b"", b"{cut sho", b"\xff\xfe"])
def test_undo_names_the_run_before_a_damaged_journal(
    two_runs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    content: bytes,
) -> None:
    """A journal with nothing to read stays the newest one, and must not end the way back."""
    older, newer = two_runs
    newer.write_bytes(content)

    assert older.name in _undo_output(capsys)


def test_undo_that_puts_a_part_back_does_not_point_to_an_older_run(
    two_runs: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The rest of this run is what to look at next, not the run before it."""
    _, newer = two_runs
    written = tmp_path / "written.xmp"
    written.write_text("generated", encoding="utf-8")
    entry = _journal_with(tmp_path / "scratch", written, created=True).read_text(encoding="utf-8")
    newer.write_text(newer.read_text(encoding="utf-8") + entry, encoding="utf-8")

    assert "--run" not in _undo_output(capsys)
    assert not written.exists()


def test_undo_force_finishes_a_run_that_a_first_undo_left_half_done(tmp_path: Path) -> None:
    """The entry put back the first time leaves the journal, so --force can retire the run."""
    kept, edited = tmp_path / "a.xmp", tmp_path / "b.xmp"
    kept.write_text("generated", encoding="utf-8")
    edited.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, kept, created=True)
    second = _journal_with(tmp_path / "other", edited, created=True)
    journal.write_text(
        journal.read_text(encoding="utf-8") + second.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    edited.write_text("edited since the run", encoding="utf-8")

    with pytest.raises(SystemExit):
        main_module.app(["undo", "--run", str(journal)])
    assert not kept.exists()
    assert journal.exists()

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal), "--force"])
    assert not edited.exists()
    assert not journal.exists()
    assert journal.with_name(journal.name + ".undone").exists()


def test_undo_stopped_halfway_keeps_only_what_is_left_in_the_journal(tmp_path: Path) -> None:
    """After Ctrl-C, the next undo finds only the file not yet put back, and finishes the run."""
    first, second = tmp_path / "a.xmp", tmp_path / "b.xmp"
    first.write_text("generated", encoding="utf-8")
    second.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, first, created=True)
    other = _journal_with(tmp_path / "other", second, created=True)
    journal.write_text(
        journal.read_text(encoding="utf-8") + other.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    real_unlink = Path.unlink
    calls: list[Path] = []

    def interrupted(self: Path, *, missing_ok: bool = False) -> None:
        calls.append(self)
        if len(calls) > 1:
            raise KeyboardInterrupt
        real_unlink(self, missing_ok=missing_ok)

    with (
        patch.object(Path, "unlink", interrupted),
        pytest.raises(SystemExit),  # Ctrl-C ends the CLI with exit 130
    ):
        main_module.app(["undo", "--run", str(journal)])

    assert not second.exists()  # newest first
    assert [json.loads(line)["target"] for line in journal.read_text().splitlines()] == [
        str(first),
    ]
    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal)])
    assert not first.exists()
    assert journal.with_name(journal.name + ".undone").exists()


def test_undo_list_reports_recorded_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list names each journal and how many files it covers."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path / "state" / "photo-tagger", sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--list"])

    out = capsys.readouterr().out
    assert journal.name in out
    assert "1 file(s)" in out


def test_undo_rejects_an_empty_journal(tmp_path: Path) -> None:
    """A journal with no entries is nothing to undo, and says so with exit 1."""
    journal = tmp_path / "empty.jsonl"
    journal.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["undo", "--run", str(journal)])

    assert exit_info.value.code == 1


def test_cli_opens_an_undo_journal_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal run records what it writes; --no-undo-log turns that off."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
    assert captured["journal"] is not None

    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--no-undo-log"])
    assert captured["journal"] is None


def test_cli_records_no_undo_journal_for_a_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dry run writes nothing, so there is nothing to put back."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--dry-run"])

    assert captured["journal"] is None


def test_undo_list_says_when_there_is_nothing_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list on a machine that never tagged anything exits 0 with a plain message."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--list"])
    assert "No recorded runs to undo." in capsys.readouterr().out


def test_undo_reports_an_unreadable_journal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A journal that cannot be read is a message and exit 1, not a traceback."""
    journal = tmp_path / "run.jsonl"
    journal.write_text("{}", encoding="utf-8")

    with (
        patch("photo_tagger.cli.undo.read_journal", side_effect=UndoError("boom")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["undo", "--run", str(journal)])

    assert exit_info.value.code == 1
    assert "boom" in capsys.readouterr().out


def test_cli_reports_the_journal_it_wrote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that recorded writes names its journal in the log, so undo is discoverable."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    image = _make_jpeg(tmp_path / "img.cr3")
    sidecar = tmp_path / "img.xmp"
    sidecar.write_text("written", encoding="utf-8")
    captured: dict[str, Any] = {}

    def recording_run_batch(*_args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        captured["journal"] = kwargs["journal"]
        kwargs["journal"].record(image, sidecar, created=True)

    setup, create_agent, _ = _patches(captured)
    with (
        setup,
        create_agent,
        patch.object(cli_run, "run_batch", side_effect=recording_run_batch),
    ):
        _run_app(["--input", str(image)])

    assert captured["journal"].entries == 1
    assert captured["journal"].path.exists()


# ---------------------------------------------------------------------------
# watch command
# ---------------------------------------------------------------------------


def _settled_photo(path: Path) -> Path:
    """Create a photo old enough for the watcher to consider it finished."""
    _make_jpeg(path)
    stamp = time.time() - 60
    os.utime(path, (stamp, stamp))
    return path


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


def _bounded_watch(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough shim
    """
    Run the real watcher, bounded so the test terminates.

    Four polls: every file needs two (one to record it, one to confirm it has not changed), and a
    photo that lands while the first batch is being tagged only starts that clock on poll three.
    """
    from photo_tagger.watch import watch_batches as real_watch  # noqa: PLC0415

    kwargs["interval_seconds"] = 0
    # A photo that lands during the watch must hold still for settle_seconds of real time.
    kwargs["settle_seconds"] = 0
    return real_watch(*args, max_polls=4, **kwargs)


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


def test_show_prints_the_curated_fields_with_their_tags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The table names the value and the ExifTool tag behind it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    readings = [
        FieldReading(label="Creator", value="Ada Lovelace", tag="XMP:Creator", source="image file"),
    ]

    with patch.object(cli_fields, "read_fields", return_value=(readings, None)):
        _run_app(["show", "--input", str(image)])

    out = capsys.readouterr().out
    assert "Ada Lovelace" in out
    assert "XMP:Creator" in out


def test_show_marks_a_value_that_lives_in_the_sidecar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Which file answers is part of the report, because a catalog reads the sidecar."""
    image = _make_jpeg(tmp_path / "img.cr3")
    readings = [
        FieldReading(
            label="Title",
            value="From the sidecar",
            tag="XMP:Title",
            source=SOURCE_SIDECAR,
        ),
    ]

    with patch.object(cli_fields, "read_fields", return_value=(readings, None)):
        _run_app(["show", "--input", str(image)])

    assert "sidecar" in capsys.readouterr().out


def test_show_json_emits_one_parseable_line_per_photo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--json is a stream a pipe can read: one object per photo, never wrapped by the console."""
    image = _make_jpeg(tmp_path / "img.cr3")
    readings = [
        FieldReading(
            label="Copyright",
            value="© 2019 Ada Lovelace, All rights reserved, and then some more text to be sure",
            tag="XMP:Rights",
            source="image file",
        ),
    ]

    with patch.object(cli_fields, "read_fields", return_value=(readings, None)):
        _run_app(["show", "--input", str(image), "--json"])

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["file"] == str(image.resolve())
    assert payload["fields"][0]["tag"] == "XMP:Rights"


def test_show_json_goes_on_after_a_file_name_that_is_not_utf8(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Such a name ended the command with a traceback, and the photos after it were not shown."""
    odd, fine = tmp_path / "photo-\udce9.jpg", tmp_path / "fine.jpg"
    with (
        patch.object(cli_fields, "discover_batch", return_value=MagicMock(files=[odd, fine])),
        patch.object(cli_fields, "read_fields", return_value=([], None)),
    ):
        _run_app(["show", "--input", str(tmp_path), "--json"])

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["file"] for line in lines] == [str(odd), str(fine)]


def test_show_reports_a_photo_with_no_metadata(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Nothing found is said plainly, rather than printing an empty table."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with patch.object(cli_fields, "read_fields", return_value=([], None)):
        _run_app(["show", "--input", str(image)])

    assert "no metadata" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [[], ["--all"]])
def test_show_reports_a_photo_it_cannot_read_and_goes_on(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    """A damaged file printed "no metadata" with exit 0, as a photo that was never tagged does."""
    damaged, healthy = _make_jpeg(tmp_path / "a.jpg"), _make_jpeg(tmp_path / "b.jpg")
    problem = "a.xmp: XMP format error"
    readings = [FieldReading(label="Title", value="Osprey", tag="XMP:Title", source="image file")]
    fields = {damaged: ([], problem), healthy: (readings, None)}
    dumps = {damaged: ({}, problem), healthy: ({str(healthy): {"XMP:Title": "Osprey"}}, None)}

    with (
        patch.object(cli_fields, "read_fields", side_effect=lambda path, *_a, **_k: fields[path]),
        patch.object(cli_fields, "read_all_tags", side_effect=lambda path, **_k: dumps[path]),
    ):
        with pytest.raises(SystemExit) as table:
            main_module.app(["show", "--input", str(damaged), "--input", str(healthy), *flags])
        printed = capsys.readouterr()
        with pytest.raises(SystemExit) as stream:
            main_module.app(
                ["show", "--input", str(damaged), "--input", str(healthy), "--json", *flags],
            )
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert table.value.code == stream.value.code == 1
    assert "no metadata" not in printed.out
    assert "Osprey" in printed.out
    assert f"{damaged}: {problem}" in printed.err
    assert [line.get("error") for line in lines] == [problem, None]


def test_show_all_dumps_every_tag_per_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--all groups by the file each tag came from, photo and sidecar alike."""
    image = _make_jpeg(tmp_path / "img.cr3")
    dump = {str(image): {"EXIF:Artist": "Ada"}, str(tmp_path / "img.xmp"): {"XMP:Creator": "Ada"}}

    with patch.object(cli_fields, "read_all_tags", return_value=(dump, None)):
        _run_app(["show", "--input", str(image), "--all"])

    out = capsys.readouterr().out
    assert "EXIF:Artist" in out
    assert "XMP:Creator" in out


def test_show_exits_1_when_nothing_matches(tmp_path: Path) -> None:
    """An empty folder is exit 1 with discovery's own message, so a script notices."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["show", "--input", str(tmp_path)])
    assert exit_info.value.code == 1


def _photo_write(written: list[Any], *, saved: bool = True) -> PhotoWrite:
    """Return what write_photo reports for a photo that took every tag asked for."""
    return PhotoWrite(saved, written, PhotoChanges(extra={"XMP-dc:Creator": "Ada"}))


def _taken(year: int, **more: str) -> FieldSources:
    """
    Return what a photo taken in *year* carries in its sidecar, plus *more* tags there.

    The sidecar, because `set` writes a RAW's sidecar by default, and preserve reads that file.
    """
    extra = {tag.replace("_", ":", 1): value for tag, value in more.items()}
    return FieldSources(sidecar={"EXIF:DateTimeOriginal": f"{year}:05:04 10:00:00", **extra})


def test_set_writes_the_copyright_fields_dated_per_photo(tmp_path: Path) -> None:
    """The year comes from each photo, so one command stamps a decade of shoots correctly."""
    old = _make_jpeg(tmp_path / "old.cr3")
    new = _make_jpeg(tmp_path / "new.cr3")
    written: dict[Path, dict[str, str]] = {}

    def fake_write(
        image: Path,
        changes: PhotoChanges,
        *_args: object,
        **_kwargs: object,
    ) -> PhotoWrite:
        written[image] = dict(changes.extra)
        return _photo_write([])

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={old: _taken(2011), new: _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo", side_effect=fake_write),
    ):
        _run_app(
            [
                "set",
                "--input",
                str(old),
                "--input",
                str(new),
                "--artist",
                "Ada Lovelace",
                "--copyright",
                "Copyright (c) {year} {artist}, All rights reserved",
                "--rights",
                "© {year} {artist}, All rights reserved",
                "--marked",
            ],
        )

    assert written[old]["EXIF:Copyright"] == "Copyright (c) 2011 Ada Lovelace, All rights reserved"
    assert written[new]["XMP-dc:Rights-x-default"] == "© 2025 Ada Lovelace, All rights reserved"
    assert written[new]["XMP-dc:Creator"] == "Ada Lovelace"
    assert written[new]["XMP-xmpRights:Marked"] == "True"


def test_set_passes_the_sidecar_overrides_to_the_writer(tmp_path: Path) -> None:
    """`set` stamps a DNG the same place `tag` would, or Lightroom sees half the metadata."""
    image = _make_jpeg(tmp_path / "img.dng")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(
            ["set", "--input", str(image), "--artist", "Ada", "--sidecar-override", "dng=photo"],
        )

    assert write.call_args.args[2].sidecar_overrides == {".dng": "photo"}


def _recording_write(*results: object) -> Any:  # noqa: ANN401 - a mock side effect.
    """
    Stand in for write_photo: give back *results* in turn, recording each target.

    The real function records each file in the journal it is given, under that file's lock.
    """
    queue = list(results)

    def fake(
        image: Path,
        _changes: PhotoChanges,
        policy: WritePolicy,
        **kwargs: Any,  # noqa: ANN401 - the writer's run helpers.
    ) -> PhotoWrite:
        result = queue.pop(0)
        if isinstance(result, BaseException) or result is KeyboardInterrupt:
            raise result  # type: ignore[misc]
        ok, targets = result  # type: ignore[misc, ty:not-iterable]
        if (journal := kwargs.get("journal")) is not None:
            journal.record_writes(image, targets, backup=policy.backup)
        return _photo_write(targets, saved=ok)

    return fake


def test_set_records_its_writes_for_undo(tmp_path: Path) -> None:
    """A run that went to the wrong folder is one `photo-tagger undo` away."""
    image = _make_jpeg(tmp_path / "img.cr3")
    target = WriteTarget(path=tmp_path / "img.xmp", use_sidecar=True, existed=False)
    target.path.write_text("xmp")  # what the stubbed write would have created
    journal = UndoJournal(tmp_path / "run.jsonl")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(
            cli_fields,
            "write_photo",
            side_effect=_recording_write((True, [target])),
        ),
        patch.object(cli_fields, "open_journal", return_value=journal),
    ):
        _run_app(["set", "--input", str(image), "--artist", "Ada"])

    assert [record.created for record in read_journal(journal.path)] == [True]


def test_a_stopped_set_says_what_it_wrote_and_where_undo_finds_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Ctrl-C left a traceback and no count, though the first photos were already written."""
    first, second = _make_jpeg(tmp_path / "a.cr3"), _make_jpeg(tmp_path / "b.cr3")
    target = WriteTarget(path=tmp_path / "a.xmp", use_sidecar=True, existed=False)
    target.path.write_text("xmp")
    journal = UndoJournal(tmp_path / "run.jsonl")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={first.resolve(): _taken(2025), second.resolve(): _taken(2025)},
        ),
        patch.object(
            cli_fields,
            "write_photo",
            side_effect=_recording_write((True, [target]), KeyboardInterrupt),
        ),
        patch.object(cli_fields, "open_journal", return_value=journal),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "-i", str(first), "-i", str(second), "--artist", "Ada"])

    out = capsys.readouterr()
    assert exit_info.value.code == 130  # noqa: PLR2004 - the shell's code for a Ctrl-C
    assert "Wrote 1 of 2 photo(s)" in out.out
    assert str(journal.path) in out.out.replace("\n", "")
    assert "Stopped" in out.err


def _cannot_read(
    paths: list[Path],
    _tags: object,
    *,
    unreadable: dict[Path, str],
    **_kwargs: object,
) -> dict[Path, FieldSources]:
    """Stand in for read_field_sources when every photo has a sidecar that does not parse."""
    unreadable.update(dict.fromkeys(paths, "img.xmp: format error"))
    return {}


def test_set_dry_run_refuses_a_photo_whose_notice_cannot_be_read(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The preview read loosely, and showed a write over a notice the real run refuses to touch."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with (
        patch.object(cli_fields, "read_field_sources", side_effect=_cannot_read),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--artist", "Ada", "--dry-run"])

    assert exit_info.value.code == 1
    assert "format error" in capsys.readouterr().err


def test_set_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--dry-run prints the tags each photo would get and opens nothing for writing."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo") as write,
    ):
        _run_app(["set", "--input", str(image), "--dry-run", "--copyright", "(c) {year} Ada"])

    assert "(c) 2025 Ada" in capsys.readouterr().out
    write.assert_not_called()


@pytest.mark.parametrize(("flags", "noted"), [([], False), (["--embed-in-photo"], True)])
def test_set_says_that_videos_get_sidecars_when_photos_are_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    noted: bool,  # noqa: FBT001 - a parametrized expectation.
) -> None:
    """A mode that writes into files still leaves videos alone, and the console says so once."""
    clips = [tmp_path / "a.mp4", tmp_path / "b.mov"]
    for clip in clips:
        clip.write_bytes(b"clip")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={clip.resolve(): _taken(2025) for clip in clips},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([object()])) as write,
    ):
        _run_app(["set", *[f"--input={clip}" for clip in clips], *flags, "--artist", "Ada"])

    assert write.call_count == len(clips)
    assert capsys.readouterr().err.count("Videos get an XMP sidecar") == int(noted)


def test_set_does_not_ask_for_a_flag_the_user_passed_when_only_videos_are_given(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--embed-in-photo cannot put EXIF in a video, so the refusal says what can."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            ["set", "--input", str(clip), "--embed-in-photo", "--set", "EXIF:Artist=Ada"],
        )

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "only ever gets a sidecar" in err
    assert "--embed-in-photo" not in err


def test_set_exits_1_when_no_field_was_asked_for(tmp_path: Path) -> None:
    """A `set` with nothing to set is a mistake worth reporting, not a silent no-op."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["set", "--input", str(image)])
    assert exit_info.value.code == 1


def test_set_refuses_exif_tags_that_only_sidecars_would_get(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """EXIF in a sidecar-only run would fail on every photo, so it stops first and says why."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with (
        patch.object(cli_fields, "write_photo") as write,
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--set", "EXIF:Copyright=(c) Ada"])

    assert exit_info.value.code == 1
    assert "--embed-in-photo" in capsys.readouterr().err
    write.assert_not_called()


def test_set_lets_exif_tags_through_when_the_photo_is_written(tmp_path: Path) -> None:
    """With the photo among the targets, the same EXIF tag has somewhere to go."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write:
        _run_app(
            ["set", "--input", str(image), "--embed-in-photo", "--set", "EXIF:Copyright=(c) Ada"],
        )
    write.assert_called_once()


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ([object()], "Wrote 1 of 1"),
        ([], "1 photo(s) already held these values; nothing was written."),
    ],
)
def test_set_counts_a_photo_that_held_the_values_apart_from_a_written_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    written: list[object],
    expected: str,
) -> None:
    """A save that touched no file is no write: the tally would claim a change undo cannot see."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with (
        patch.object(cli_fields, "write_photo", return_value=_photo_write(written)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["set", "--input", str(image), "--set", "XMP-dc:Creator=Ada"])

    assert stopped.value.code in {0, None}
    assert expected in capsys.readouterr().out


def test_set_exits_1_on_a_template_it_cannot_fill(tmp_path: Path) -> None:
    """A typo in the notice stops the run before the first photo is touched."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_fields, "write_photo") as write,
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--copyright", "(c) {shot_at}"])
    assert exit_info.value.code == 1
    write.assert_not_called()


def test_set_exits_1_when_a_write_fails(tmp_path: Path) -> None:
    """A failed write is exit 1, so a scripted stamp does not report success it did not have."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([], saved=False)),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--artist", "Ada"])
    assert exit_info.value.code == 1


def test_set_says_how_many_photos_got_no_notice(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """{year!} on an undated photo writes no notice, and the summary says so."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): FieldSources()},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(["set", "--input", str(image), "--artist", "Ada", "--copyright", "(c) {year!}"])

    assert "EXIF:Copyright" not in write.call_args.args[1].extra
    assert "1 photo(s) got no notice" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--no-preserve-copyright"], "(c) 2025 Ada")],
)
def test_set_keeps_a_notice_unless_told_to_replace_it(
    tmp_path: Path,
    flag: list[str],
    expected: str | None,
) -> None:
    """A photo with a notice keeps it by default, and --no-preserve-copyright replaces it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    values = _taken(2025, EXIF_Copyright="(c) 2011 Ada")
    with (
        patch.object(cli_fields, "read_field_sources", return_value={image.resolve(): values}),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(["set", "--input", str(image), "--copyright", "(c) {year} Ada", *flag])

    extra: dict[str, str] = write.call_args.args[1].extra if write.call_args else {}
    assert extra.get("EXIF:Copyright") == expected


def test_set_counts_a_photo_that_keeps_everything_as_kept_not_failed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A second `set` over a stamped folder writes nothing and still exits 0."""
    image = _make_jpeg(tmp_path / "img.cr3")
    values = FieldSources(sidecar={"XMP:Rights": "(c) 2011 Ada", "XMP:Creator": "Ada"})
    with (
        patch.object(cli_fields, "read_field_sources", return_value={image.resolve(): values}),
        patch.object(cli_fields, "write_photo") as write,
    ):
        _run_app(["set", "--input", str(image), "--artist", "Ada", "--copyright", "(c) {year}"])

    write.assert_not_called()
    out = capsys.readouterr().out
    assert "Wrote 0 of 1" in out
    assert "1 photo(s) already carried everything asked for" in out


def test_set_does_not_count_a_skipped_photo_as_kept(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """{year!} on an undated photo with nothing else to write is skipped, not kept."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): FieldSources()},
        ),
        patch.object(cli_fields, "write_photo") as write,
    ):
        _run_app(["set", "--input", str(image), "--copyright", "(c) {year!}"])

    write.assert_not_called()
    out = capsys.readouterr().out
    assert "already carried" not in out
    assert "1 photo(s) got no notice" in out


def test_tag_passes_the_copyright_fields_to_the_pipeline(tmp_path: Path) -> None:
    """The same flags work on a tagging run, so one pass credits the photos it touches."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--artist", "Ada", "--copyright", "(c) {year} {artist}"])

    fields = captured["options"].extra_fields
    assert fields.resolve(_taken(2025).values)["EXIF:Copyright"] == "(c) 2025 Ada"


def test_tag_reads_the_copyright_table_from_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[copyright] in the config file is how "always credit my photos" is spelled."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[copyright]\nartist = "Ada Lovelace"\ncopyright_notice = "(c) {year} {artist}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["options"].extra_fields.resolve({})["EXIF:Artist"] == "Ada Lovelace"


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--no-preserve-copyright-from-photo"], "(c) 2025 Ada")],
)
def test_set_keeps_a_notice_in_the_photo_unless_told_to_check_only_the_sidecar(
    tmp_path: Path,
    flag: list[str],
    expected: str | None,
) -> None:
    """A sidecar save keeps a notice the photo carries; the opt-out looks at the sidecar alone."""
    image = _make_jpeg(tmp_path / "img.cr3")
    values = FieldSources(
        image={"EXIF:DateTimeOriginal": "2025:05:04 10:00:00", "EXIF:Copyright": "(c) 2011 Ada"},
    )
    with (
        patch.object(cli_fields, "read_field_sources", return_value={image.resolve(): values}),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(["set", "--input", str(image), "--copyright", "(c) {year} Ada", *flag])

    extra: dict[str, str] = write.call_args.args[1].extra if write.call_args else {}
    assert extra.get("XMP-dc:Rights-x-default") == expected


@pytest.mark.parametrize(("line", "expected"), [("", True), ("false", False)])
def test_tag_reads_preserve_copyright_from_photo_from_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    line: str,
    expected: bool,  # noqa: FBT001 - a parametrized value.
) -> None:
    """[copyright] preserve_copyright_from_photo = false turns the photo check off for good."""
    config = tmp_path / "config.toml"
    setting = f"preserve_copyright_from_photo = {line}\n" if line else ""
    config.write_text(f'[copyright]\nartist = "Ada"\n{setting}', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["options"].extra_fields.preserve_from_photo is expected


def test_show_all_json_emits_the_raw_tag_dump(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--all --json hands over everything ExifTool reported, keyed by file."""
    image = _make_jpeg(tmp_path / "img.cr3")
    dump = {str(image): {"EXIF:Artist": "Ada"}}

    with patch.object(cli_fields, "read_all_tags", return_value=(dump, None)):
        _run_app(["show", "--input", str(image), "--all", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["tags"][str(image)]["EXIF:Artist"] == "Ada"


@pytest.mark.parametrize("command", ["show", "set"])
def test_read_and_write_commands_report_an_unusable_input(tmp_path: Path, command: str) -> None:
    """Discovery failing is exit 1 with the reason, not a traceback."""
    image = _make_jpeg(tmp_path / "img.cr3")
    args = [command, "--input", str(image)]
    if command == "set":
        args += ["--artist", "Ada"]

    with (
        patch.object(cli_fields, "discover_batch", side_effect=DiscoveryError("unreadable")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(args)

    assert exit_info.value.code == 1


def test_set_exits_1_when_no_photo_matches(tmp_path: Path) -> None:
    """Asking to credit an empty folder is exit 1, not a silent success."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["set", "--input", str(tmp_path), "--artist", "Ada"])
    assert exit_info.value.code == 1


def test_no_write_copyright_skips_a_configured_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag skips a copyright the config file sets, for one run, without editing the file."""
    config = tmp_path / "config.toml"
    config.write_text('[copyright]\nartist = "Ada Lovelace"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--no-write-copyright"])

    assert captured["options"].extra_fields.is_empty


def test_the_copyright_table_wins_over_a_stale_output_key() -> None:
    """The GUI saves [copyright]; an older [output] artist must not undo what it saved."""
    defaults = load_defaults({"output": {"artist": "Old"}, "copyright": {"artist": "Me"}})
    assert defaults.output.artist == "Me"


_CONFIG_DUTY = 60
_CONFIG_FLOOR = 25
_CLI_DUTY = 80


def test_cli_without_pacing_flags_builds_no_pacer(tmp_path: Path) -> None:
    """An ordinary run is never paced, so nothing new can slow it down."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    assert captured["pacer"] is None


def test_cli_duty_flag_paces_the_run(tmp_path: Path) -> None:
    """--duty reaches run_batch as a pacer carrying the plan the flags describe."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(
            [
                "--input",
                str(image),
                "--duty",
                str(_CLI_DUTY),
                "--work-minutes",
                "5",
                "--max-pause-minutes",
                "3",
            ],
        )

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.duty_percent == _CLI_DUTY
    assert pacer.plan.work_seconds == 5 * SECONDS_PER_MINUTE
    assert pacer.plan.max_pause_seconds == 3 * SECONDS_PER_MINUTE


def test_cli_battery_floor_alone_paces_the_run(tmp_path: Path) -> None:
    """Watching the battery is reason enough to build a pacer, with no duty cycle at all."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--battery-floor", str(_CONFIG_FLOOR)])

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.battery_floor == _CONFIG_FLOOR


def test_pacing_reads_the_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A [pacing] table paces every run without the flags being typed each time."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        f"[pacing]\nduty = {_CONFIG_DUTY}\nbattery_floor = {_CONFIG_FLOOR}\n",
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.duty_percent == _CONFIG_DUTY
    assert pacer.plan.battery_floor == _CONFIG_FLOOR


def test_pacing_cli_flag_wins_over_the_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed --duty overrides the configured one, and leaves its siblings alone."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        f"[pacing]\nduty = {_CONFIG_DUTY}\nbattery_floor = {_CONFIG_FLOOR}\n",
    )
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--duty", str(_CLI_DUTY)])

    pacer = captured["pacer"]
    assert pacer is not None
    assert pacer.plan.duty_percent == _CLI_DUTY
    assert pacer.plan.battery_floor == _CONFIG_FLOOR


def test_pacing_rejects_an_impossible_duty(tmp_path: Path) -> None:
    """A duty cycle outside 1-100 fails at parse time instead of resting forever."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--duty", "0"])

    assert exit_info.value.code != 0


def test_load_defaults_exposes_the_pacing_group() -> None:
    """The GUI path resolves [pacing] too, since it never parses a command line."""
    defaults = load_defaults({"pacing": {"duty": _CONFIG_DUTY}})
    assert to_pacing_plan(defaults.pacing).duty_percent == _CONFIG_DUTY


def test_pacing_rejects_a_resume_level_below_the_floor(tmp_path: Path) -> None:
    """The pair only means something as a band, so a contradictory one fails at parse time."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            ["--input", str(image), "--battery-floor", "30", "--battery-resume", "20"],
        )

    assert exit_info.value.code != 0


def test_pacing_accepts_zero_as_a_derived_resume_level(tmp_path: Path) -> None:
    """Zero is not a contradiction: it asks for a level a margin above the floor."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--battery-floor", "30", "--battery-resume", "0"])

    assert captured["pacer"].plan.resume_percent == 45  # noqa: PLR2004 - floor plus the margin.


def test_pacing_keeps_a_floor_near_full_and_says_it_is_a_poor_idea(tmp_path: Path) -> None:
    """The run is paced as asked; the warning is in the log, not in a refusal."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--battery-floor", "99"])

    assert captured["pacer"].plan.battery_floor == 99  # noqa: PLR2004 - exactly what was asked.


def test_pacing_rejects_a_floor_with_no_room_for_a_resume_level(tmp_path: Path) -> None:
    """A floor at full leaves the resume level nowhere to sit, so it is refused."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image), "--battery-floor", "100"])

    assert exit_info.value.code != 0


# ---------------------------------------------------------------------------
# telemetry beacons
# ---------------------------------------------------------------------------


@pytest.fixture
def beacons(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Capture every event the CLI hands to telemetry.emit, marking the process as having sent."""
    sent: list[object] = []

    def fake_emit(event: object, **_kwargs: object) -> None:
        sent.append(event)
        telemetry._mark_sent()  # noqa: SLF001 - what a real dispatch does.

    monkeypatch.setattr(telemetry, "_sent_any", False)
    monkeypatch.setattr(telemetry, "_notes", {})
    monkeypatch.setattr(telemetry, "emit", fake_emit)
    return sent


def _finishing_run_batch(totals: BatchTotals) -> Any:  # noqa: ANN401 - a patch side effect.
    """Return a run_batch stand-in that reports *totals* the way the real one does."""

    def fake(image_files: list[Path], *_args: object, **kwargs: Any) -> BatchTotals:  # noqa: ANN401
        on_result = kwargs["on_image_result"]
        for path in image_files:
            on_result(_rich_outcome(path))
        kwargs["on_complete"](totals)
        return totals

    return fake


def test_a_setting_moved_by_the_environment_is_not_reported_as_changed(
    tmp_path: Path,
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """docs/telemetry.md: one moved by an environment variable shows in env_vars instead."""
    monkeypatch.setenv("PHOTO_TAGGER_TIMEOUT_SECONDS", "99")
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image), "--temperature", "0.3"])

    run = beacons[0]
    assert isinstance(run, telemetry.RunInfo)
    assert run.settings is not None
    assert run.settings.timeout_seconds == 99  # noqa: PLR2004 - the variable's value
    assert run.setup is not None
    assert "PHOTO_TAGGER_TIMEOUT_SECONDS" in run.setup.env_vars
    assert "timeout_seconds" not in run.setup.changed.split(",")
    assert "temperature" in run.setup.changed.split(",")


def test_run_beacon_describes_the_batch_and_how_it_was_set_up(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """One finished batch sends one run beacon with its outcome, settings, and setup."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image), "--temperature", "0.3", "--dry-run"])

    assert len(beacons) == 1, "a run beacon covers the invocation: no command beacon follows it"
    run = beacons[0]
    assert isinstance(run, telemetry.RunInfo)
    assert (run.command, run.job, run.outcome, run.batch_size) == ("tag", "tag", "ok", 1)
    assert run.settings is not None
    assert run.settings.temperature == 0.3  # noqa: PLR2004 - the flag's value
    assert run.settings.dry_run is True
    assert run.setup is not None
    assert run.setup.cli_flags == "--dry-run,--input,--temperature"
    assert {"dry_run", "temperature"} <= set(run.setup.changed.split(","))
    assert run.photo_seconds_median == 1.5  # noqa: PLR2004 - the outcome's model time
    assert run.keywords_mean == 2.0  # noqa: PLR2004 - the outcome's two keywords


def test_run_beacon_reports_a_batch_with_nothing_to_do(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A rerun whose filters leave nothing to tag still says so, as an empty run."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "filter_batch", return_value=[]),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image)])

    assert [type(event) for event in beacons] == [telemetry.RunInfo]
    assert beacons[0].outcome == telemetry.OUTCOME_EMPTY  # type: ignore[attr-defined, ty:missing-attribute]


def test_run_beacon_reports_a_run_that_never_started(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A model that cannot be reached stops the run before its first photo, and that is reported."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=ProviderError("down")),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image)])

    assert len(beacons) == 1
    run = beacons[0]
    assert isinstance(run, telemetry.RunInfo)
    assert (run.outcome, run.error_kind) == (telemetry.OUTCOME_SETUP_FAILED, "ProviderError")


def test_run_beacon_names_no_class_of_the_users_own_code(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A class from a script or a plugin of the user's names their code; a beacon says "?"."""

    class AcmeStudioPluginError(Exception):
        pass

    def stop(*_args: object, **_kwargs: object) -> None:
        raise SystemExit(1) from AcmeStudioPluginError("down")

    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", side_effect=stop),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image)])

    runs = [event for event in beacons if isinstance(event, telemetry.RunInfo)]
    assert [run.error_kind for run in runs] == ["?"]


def test_a_telemetry_snapshot_that_raises_does_not_stop_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bug in building the beacon turns telemetry off for the run instead of a traceback."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    enabled: list[object] = []
    monkeypatch.setattr(telemetry, "_sent_any", False)
    monkeypatch.setattr(
        telemetry,
        "emit",
        lambda _event, **kwargs: enabled.append(kwargs["enabled"]),
    )
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_telemetry, "to_telemetry_settings", side_effect=ValueError("boom")),
        pytest.raises(SystemExit) as exc_info,
    ):
        main_module.main(["--input", str(image)])

    assert exc_info.value.code == 0
    # The run beacon goes out disabled, and no command beacon stands in for it on the way out.
    assert enabled == [False]


def test_a_run_with_telemetry_off_is_reported_and_sends_no_fallback_beacon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-telemetry marks the run reported, so no command beacon goes out in its place."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    calls: list[tuple[type, bool]] = []
    monkeypatch.setattr(telemetry, "_sent_any", False)
    # Like the real emit with telemetry off: it records the call and never marks anything sent.
    monkeypatch.setattr(
        telemetry,
        "emit",
        lambda event, **kwargs: calls.append((type(event), kwargs["enabled"])),
    )
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit),
    ):
        main_module.main(["--input", str(image), "--no-telemetry"])

    assert calls == [(telemetry.RunInfo, False)]
    assert telemetry.sent_any() is True


@pytest.mark.parametrize(
    ("argv", "probe"),
    [(["--help"], False), (["--version"], False), (["undo", "--list"], True)],
)
def test_command_beacon_probes_hardware_only_for_real_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    probe: bool,  # noqa: FBT001
) -> None:
    """--help and --version never start the hardware probes; other commands may."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    calls: list[tuple[type, bool]] = []
    monkeypatch.setattr(telemetry, "_sent_any", False)
    monkeypatch.setattr(
        telemetry,
        "emit",
        lambda event, **kwargs: calls.append((type(event), kwargs["probe_hardware"])),
    )
    with contextlib.suppress(SystemExit):
        main_module.main(argv)

    assert calls == [(telemetry.CommandInfo, probe)]


def test_other_commands_send_a_command_beacon(
    tmp_path: Path,
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command with no run of its own reports its name, outcome, and the flags it was given."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    with pytest.raises(SystemExit):
        main_module.main(["undo", "--list"])

    assert len(beacons) == 1
    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert (command.command, command.outcome, command.exit_code) == ("undo", "ok", 0)
    assert command.setup is not None
    assert command.setup.cli_flags == "--list"


@pytest.fixture
def beacons_cut_short(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    """Press Ctrl-C while the CLI waits for each beacon; return the event and outcome of each."""
    sent: list[tuple[object, object]] = []

    class InterruptedWait(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            super().join(timeout)
            raise KeyboardInterrupt

    monkeypatch.setattr("photo_tagger.telemetry.threading.Thread", InterruptedWait)
    monkeypatch.setattr(
        telemetry,
        "_safe_post",
        lambda payload: sent.append((payload["event"], payload.get("outcome"))),
    )
    return sent


def test_ctrl_c_during_the_beacon_of_a_finished_run_reports_it_once(
    tmp_path: Path,
    beacons_cut_short: list[tuple[object, object]],
) -> None:
    """The run went out as ok, and then again as interrupted with no photo in it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, success=1, workers=1, inference_calls=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["--input", str(image)])

    assert beacons_cut_short == [("run", "ok")]
    assert stopped.value.code == 0  # the run did its work


@pytest.mark.parametrize(("interrupted", "code"), [(False, 1), (True, 130)])
def test_ctrl_c_during_the_beacon_of_a_failed_run_keeps_its_exit_code(
    tmp_path: Path,
    beacons_cut_short: list[tuple[object, object]],
    *,
    interrupted: bool,
    code: int,
) -> None:
    """A script reads the exit code, which says how the run went, not how its beacon did."""
    image = _make_jpeg(tmp_path / "img.cr3")
    totals = BatchTotals(total_files=1, failed_files=[str(image)], interrupted=interrupted)

    def run_batch(*args: object, **kwargs: object) -> None:
        _finishing_run_batch(totals)(*args, **kwargs)
        raise BatchError(totals)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=run_batch),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["--input", str(image)])

    assert len(beacons_cut_short) == 1
    assert stopped.value.code == code


def test_ctrl_c_during_the_beacon_of_a_batch_ends_the_watch(
    tmp_path: Path,
    beacons_cut_short: list[tuple[object, object]],
) -> None:
    """Ctrl-C is how a watch stops, so it must not end only the wait for the beacon."""
    batches = [[_make_jpeg(tmp_path / name)] for name in ("a.cr3", "b.cr3")]
    totals = BatchTotals(total_files=1, success=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_watch, "watch_batches", return_value=iter(batches)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["watch", "--input", str(tmp_path)])

    assert beacons_cut_short == [("run", "ok"), ("session", None)]
    assert stopped.value.code == 0  # a second Ctrl-C ends only the wait for the session beacon


def test_ctrl_c_during_the_beacon_of_a_finished_command_keeps_its_exit_code(
    beacons_cut_short: list[tuple[object, object]],
) -> None:
    """The command did its work, so it must not end in a traceback and exit 130."""
    # A KeyboardInterrupt that got out would stop pytest itself, so it is caught here as well.
    with pytest.raises((SystemExit, KeyboardInterrupt)) as stopped:
        main_module.main(["config", "path"])

    assert isinstance(stopped.value, SystemExit)
    assert stopped.value.code == 0
    assert beacons_cut_short == [("command", "ok")]


def test_ctrl_c_during_the_beacon_of_a_crash_keeps_the_crash(
    beacons_cut_short: list[tuple[object, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The crash is what the user must see, not a KeyboardInterrupt from the wait for its beacon."""
    monkeypatch.setattr(telemetry, "_crash_beacons_sent", 0)
    app = MagicMock(side_effect=RuntimeError("the real problem"))
    app.__iter__.return_value = iter(["show"])
    # A KeyboardInterrupt that got out would stop pytest itself, so it is caught here as well.
    with (
        patch.object(main_module, "app", app),
        pytest.raises((RuntimeError, KeyboardInterrupt)) as crashed,
    ):
        main_module.main(["show"])

    assert isinstance(crashed.value, RuntimeError)
    assert beacons_cut_short == [("crash", None)]


def test_command_beacon_names_a_usage_error(beacons: list[object]) -> None:
    """A mistyped flag is reported as a usage error, without the flag's text."""
    with pytest.raises(SystemExit):
        main_module.main(["--no-such-flag"])

    assert len(beacons) == 1
    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert (command.command, command.outcome) == ("tag", telemetry.OUTCOME_USAGE_ERROR)


def test_command_beacon_names_help_and_version(beacons: list[object]) -> None:
    """Reading the help is its own kind of invocation, not a tag run."""
    with pytest.raises(SystemExit):
        main_module.main(["--help"])
    assert beacons[0].command == "help"  # type: ignore[attr-defined, ty:missing-attribute]


def test_command_beacon_respects_the_opt_out(
    tmp_path: Path,
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PHOTO_TAGGER_TELEMETRY=0 silences the fallback beacon too."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PHOTO_TAGGER_TELEMETRY", "0")
    with pytest.raises(SystemExit):
        main_module.main(["undo", "--list"])
    assert beacons == []


def test_gui_command_leaves_reporting_to_the_window(
    beacons: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window reports itself under its own toggle, so the CLI sends nothing for `gui`."""

    def no_qt(_name: str) -> object:
        raise ImportError(name="PySide6")

    monkeypatch.setattr(importlib, "import_module", no_qt)
    with pytest.raises(SystemExit):
        main_module.main(["gui"])
    assert beacons == []


@pytest.mark.usefixtures("_host_video_check_left_out")
def test_doctor_notes_which_checks_failed(beacons: list[object]) -> None:
    """The doctor beacon carries fixed problem codes, never the details that name paths or URLs."""
    results = [
        diagnostics.CheckResult("ExifTool", ok=False, detail="/secret", problem="not-found"),
        diagnostics.CheckResult("Model", ok=True, detail="http://host:1234"),
    ]
    with (
        patch("photo_tagger.diagnostics.run_checks", return_value=results),
        patch("photo_tagger.diagnostics.render_report", return_value=False),
        pytest.raises(SystemExit),
    ):
        main_module.main(["doctor"])

    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert command.details == {"checks_failed": 1, "problems": "not-found"}


def test_watch_reports_each_batch_and_then_the_session(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A watch sends a run per batch, then one session covering the whole watch."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    totals = BatchTotals(total_files=1, success=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
    ):
        _run_app(["watch", "--input", str(inbox)])

    assert [type(event) for event in beacons] == [telemetry.RunInfo, telemetry.SessionInfo]
    run, session = beacons
    assert (run.command, run.trigger) == ("watch", "watch")  # type: ignore[attr-defined, ty:missing-attribute]
    assert isinstance(session, telemetry.SessionInfo)
    assert (session.command, session.runs, session.photos_generated) == ("watch", 1, 1)
    assert session.settings is not None
    assert session.settings.watch_interval == WatchConfig().interval


def test_a_watch_that_dies_sends_no_session_beacon(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """A fatal error is reported by the crash beacon; a session beacon too would read as a stop."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    def broken_watch(*_args: object, **_kwargs: object) -> Iterator[list[Path]]:
        msg = "the watcher fell over"
        raise RuntimeError(msg)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_watch, "watch_batches", side_effect=broken_watch),
        pytest.raises(RuntimeError),
    ):
        main_module.app(["watch", "--input", str(inbox)])

    assert not any(isinstance(event, telemetry.SessionInfo) for event in beacons)


def test_a_watch_that_an_error_ends_after_a_batch_sends_its_session(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """The batches went out, and nothing said that the watch had stopped or how long it ran."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    first, second = (_settled_photo(inbox / name) for name in ("a.cr3", "b.cr3"))
    totals = BatchTotals(total_files=1, success=1)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=_finishing_run_batch(totals)),
        patch.object(cli_run, "filter_batch", side_effect=[[first], ExifToolTooOldError("old")]),
        patch.object(cli_watch, "watch_batches", return_value=iter([[first], [second]])),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(["watch", "--input", str(inbox)])

    assert stopped.value.code == 1
    assert [type(event) for event in beacons] == [telemetry.RunInfo, telemetry.SessionInfo]
    assert beacons[1].runs == 1  # type: ignore[attr-defined, ty:missing-attribute]


def test_a_watch_whose_json_reader_left_sends_its_session(
    tmp_path: Path,
    beacons: list[object],
) -> None:
    """The reader of --json ends a watch quietly, with no crash beacon to stand for the session."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.cr3")
    totals = BatchTotals(total_files=1, success=1, interrupted=True, output_closed=True)

    def run_batch(*args: object, **kwargs: object) -> None:
        _finishing_run_batch(totals)(*args, **kwargs)
        raise BatchError(totals)

    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "run_batch", side_effect=run_batch),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch.object(main_module, "_stdout_is_closed", return_value=True),
        # The real one would point this test process's own fd 1 at devnull.
        patch.object(os, "dup2"),
    ):
        main_module.main(["watch", "--input", str(inbox)])

    assert [type(event) for event in beacons] == [telemetry.RunInfo, telemetry.SessionInfo]


def test_watch_session_counts_only_the_photos_that_came_out_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch of three with two failures adds one photo to the session, as the GUI counts it."""
    monkeypatch.setattr(telemetry, "emit", lambda *_args, **_kwargs: None)
    beacons = cli_telemetry.Beacons(
        enabled=False,
        command="watch",
        provider="lmstudio",
        model="m",
        output_language="English",
        settings=telemetry.Settings(),
        setup=telemetry.Setup(),
    )
    beacons.record(replace(beacons.base_run(), batch_size=3, success_count=1))

    assert beacons.photos == 1


def test_a_clock_that_jumps_in_the_first_batch_does_not_read_as_no_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch is timed by the wall clock; -1 seconds to the first run means there was none."""
    monkeypatch.setattr(telemetry, "emit", lambda *_args, **_kwargs: None)
    beacons = cli_telemetry.Beacons(
        enabled=False,
        command="watch",
        provider="lmstudio",
        model="m",
        output_language="English",
        settings=telemetry.Settings(),
        setup=telemetry.Setup(),
    )
    beacons.record(replace(beacons.base_run(), duration_seconds=3600.0))

    assert beacons.first_run_seconds == 0.0


@pytest.mark.parametrize(
    "command",
    [
        [],
        ["watch"],
        ["show"],
        ["set", "--artist", "Ada"],
        ["vocabulary", "--output", "v.txt"],
    ],
    ids=["tag", "watch", "show", "set", "vocabulary"],
)
def test_input_takes_the_photos_a_shell_pattern_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
) -> None:
    """`-i trip/*.jpg` failed with "Unused Tokens": the option took the first photo only."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    photos = [_make_jpeg(tmp_path / name) for name in ("a.jpg", "b.jpg", "c.jpg")]
    first, second, third = map(str, photos)
    flags = {flag for flag in command if flag.startswith("--")} | {"--input"}

    for typed in (
        ["-i", first, second, third],
        ["-i", first, "--input", second, "~/c.jpg"],
        ["-i", first, "-i", second, "-i", third],
        [first, second, third],
    ):
        _command, bound, _ignored = main_module.app.parse_args([*command, *typed])
        assert bound.arguments["inputs"] == photos
        assert set(config_source.CONFIG_SOURCE.invocation.cli_flags) == flags


@pytest.mark.parametrize("typed", [["-i"], ["-i", "a.jpg", "missing.jpg"]])
def test_input_still_refuses_no_path_and_a_missing_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: list[str],
) -> None:
    """Taking several paths must not turn a typing mistake into a smaller run."""
    monkeypatch.chdir(tmp_path)
    _make_jpeg(tmp_path / "a.jpg")

    with pytest.raises(SystemExit):
        main_module.app.parse_args(typed)


def test_config_hook_records_the_command_and_the_typed_flags(tmp_path: Path) -> None:
    """The hook names what was typed, by option name, and never keeps a value."""
    main_module.app.parse_args(["watch", str(tmp_path), "--interval", "5", "-w", "2"])
    invocation = config_source.CONFIG_SOURCE.invocation
    assert invocation.command == "watch"
    assert invocation.cli_flags == ("--input", "--interval", "--workers")


@pytest.mark.parametrize("flag", ["--interval", "--settle"])
def test_watch_waits_of_more_than_a_day_are_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    """An endless interval ended in a traceback, and with an endless settle no photo was ready."""
    main_module.app.parse_args(["watch", str(tmp_path), flag, "86400"])

    for seconds in ("inf", "1e300", "86401"):
        with pytest.raises(SystemExit):
            main_module.app.parse_args(["watch", str(tmp_path), flag, seconds])
        assert "86400.0" in capsys.readouterr().err


def test_a_typed_embed_in_photo_beats_a_saved_sidecar_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GUI saves a mode on every save; a shorthand typed on the command line still wins."""
    config = tmp_path / "config.toml"
    config.write_text('[output]\nsidecar_mode = "all"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.jpg")
    seen: list[str] = []

    def fake_write(
        _image: Path,
        _changes: PhotoChanges,
        policy: WritePolicy,
        **_kwargs: object,
    ) -> PhotoWrite:
        seen.append(policy.sidecar_mode)
        return _photo_write([])

    with (
        # The fake ExifTool returns no block, which a strict read now reports as unreadable.
        patch.object(cli_fields, "read_field_sources", return_value={image: FieldSources()}),
        patch.object(cli_fields, "write_photo", side_effect=fake_write),
    ):
        _run_app(["set", "--input", str(image), "--embed-in-photo", "--artist", "Ada"])

    assert seen == ["none"]


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # The sound implies the alert, even over a notify = false the GUI saved.
        (["--notify-sound"], (True, True)),
        # A typed --no-notify beats the saved sound.
        (["--no-notify"], (False, False)),
    ],
)
def test_a_typed_notify_flag_beats_the_saved_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: list[str],
    expected: tuple[bool, bool],
) -> None:
    """What is typed wins over what the GUI saved, in both directions."""
    config = tmp_path / "config.toml"
    saved_off = "notify = false" if "--notify-sound" in typed else "notify_sound = true"
    config.write_text(f"[display]\n{saved_off}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))

    _command, bound, _ignored = main_module.app.parse_args(["--input", str(tmp_path), *typed])

    assert resolve_notify(bound.arguments["display"]) == expected


def test_config_hook_reports_an_alias_by_its_option_name(tmp_path: Path) -> None:
    """``-i`` counts as ``--input``, and a negative keeps its "no"."""
    main_module.app.parse_args(
        ["-i", str(tmp_path), "--output-language", "German", "--no-backup-xmp"],
    )
    invocation = config_source.CONFIG_SOURCE.invocation
    assert invocation.cli_flags == ("--input", "--no-backup-xmp", "--output-language")


def test_a_path_flag_expands_a_tilde_after_the_equals_sign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shell leaves ``--vocabulary=~/kw.txt`` alone, which named a folder called ``~``."""
    home = tmp_path / "home"
    (home / "photos").mkdir(parents=True)
    (home / "kw.txt").write_text("Bird\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # what Windows expands ~ from

    _command, bound, _ignored = main_module.app.parse_args(
        ["--input=~/photos", "--vocabulary=~/kw.txt", "--cache-file=~/cache.sqlite"],
    )

    assert bound.arguments["inputs"] == [home / "photos"]
    assert bound.arguments["output"].vocabulary == home / "kw.txt"
    assert bound.arguments["artifacts"].cache_file == home / "cache.sqlite"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows expands ~name for any name")
def test_a_path_flag_with_an_unknown_user_is_a_usage_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``~nosuchuser/kw.txt`` made Path.expanduser raise, and the CLI died with a traceback."""
    with pytest.raises(SystemExit) as stopped:
        main_module.app.parse_args(["--input", str(tmp_path), "--vocabulary=~nosuchuser-pt/kw.txt"])
    assert stopped.value.code == 2  # noqa: PLR2004 - a usage error
    captured = capsys.readouterr()
    assert "~nosuchuser-pt/kw.txt" in captured.out + captured.err


def _run_options(defaults: Defaults, **changes: Any) -> RunOptions:  # noqa: ANN401 - any field.
    """Build the RunOptions a run with *defaults* would parse, with *changes* on top."""
    options = RunOptions(
        provider=defaults.provider,
        inference=defaults.inference,
        output=defaults.output,
        artifacts=defaults.artifacts,
        display=defaults.display,
        filter_=defaults.filter,
        log=defaults.log,
        pacing=defaults.pacing,
        telemetry_enabled=defaults.telemetry.enabled,
        workers=defaults.workers,
        extensions=defaults.extensions,
        recursive=defaults.recursive,
    )
    return replace(options, **changes)


def test_telemetry_settings_of_the_defaults_are_the_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in option groups map onto the built-in Settings, so nothing reads as changed."""
    for name in ("LM_STUDIO_API_KEY", "OPENAI_API_KEY", "LM_STUDIO_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    defaults = load_defaults({})
    settings = to_telemetry_settings(_run_options(defaults))
    assert settings == telemetry.Settings()


def test_telemetry_settings_count_the_sidecar_overrides() -> None:
    """
    --sidecar-override is reported as how many file types it sends elsewhere, never which.

    File types, not entries: a later entry for the same type replaces the earlier one, as the GUI
    counts them.
    """
    overrides = ["dng=photo", "tif=both", "DNG=sidecar"]
    defaults = load_defaults({"output": {"sidecar_overrides": overrides}})
    settings = to_telemetry_settings(_run_options(defaults))
    assert settings.sidecar_overrides == 2  # noqa: PLR2004 - the two entries above.


def test_telemetry_settings_keep_no_path_or_text(tmp_path: Path) -> None:
    """A hint, a copyright notice, and a remote URL come out as switches and categories."""
    defaults = load_defaults(
        {
            "provider": {"api_base_url": "https://gpu.example.com/v1", "provider_name": "openai"},
            "inference": {"hint": "The animal is a deer"},
            "copyright": {"artist": "Ada", "copyright_notice": "(c) {year} Ada", "marked": True},
        },
    )
    options = _run_options(defaults, workers=1, extensions="CR3,jpg,weird", recursive=True)
    settings = to_telemetry_settings(options)
    assert (settings.endpoint, settings.secure, settings.custom_url) == ("public", True, True)
    assert (settings.hint, settings.hint_chars) == (True, len("The animal is a deer"))
    assert (settings.artist, settings.copyright_notice, settings.marked) == (
        True,
        True,
        "copyrighted",
    )
    assert settings.extensions == "cr3,jpg,other"
    assert "Ada" not in repr(settings)
    assert "example.com" not in repr(settings)


def test_known_config_keys_cover_every_table_the_config_reads() -> None:
    """Every table and top-level key photo-tagger reads can be named in a beacon."""
    known = known_config_keys()
    assert "model_name" in known["provider"]
    assert "save_after_generating" in known["gui"]
    top_level = {"extensions", "workers", "recursive", "interface_language", "exiftool_path"}
    assert top_level | {"telemetry"} <= known[""]


def test_a_gui_crash_is_left_to_the_window_to_report(beacons: list[object]) -> None:
    """The window reports its own crashes under its own consent, so the CLI does not add one."""
    crashes: list[object] = []
    app = MagicMock(side_effect=RuntimeError("boom"))
    app.__iter__.return_value = iter(["gui", "set", "show"])
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        pytest.raises(RuntimeError),
    ):
        main_module.main(["gui"])

    assert crashes == []


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [
        ([], "http://env:4318/v1/traces"),
        (["--otel-endpoint", "http://cli:4318/v1/traces"], "http://cli:4318/v1/traces"),
    ],
)
def test_otel_endpoint_takes_cli_then_env_then_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    expected: str,
) -> None:
    """The OTLP variables beat [log] otel_endpoint, like every other variable; a flag beats both."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        '[log]\notel = true\notel_endpoint = "http://cfg:4318/v1/traces"\n',
    )
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://env:4318/")
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, patch.object(cli_run, "configure_tracing") as tracing:
        _run_app(["--input", str(image), *cli_args])

    assert tracing.call_args.kwargs["endpoint"] == expected


def test_config_scoping_keeps_dry_run_and_json_out_of_other_commands() -> None:
    """[output] dry_run and [display] json_output do not hijack undo, set, or show."""
    from photo_tagger.cli.config_source import cli_config_overrides  # noqa: PLC0415

    cfg = {
        "output": {"dry_run": True, "backup_xmp": False, "sidecar_mode": "raw"},
        "display": {"json_output": True},
        "recursive": True,
    }
    assert cli_config_overrides(cfg, command="undo") == {}
    assert cli_config_overrides(cfg, command="show") == {"recursive": True}
    set_overrides = cli_config_overrides(cfg, command="set")
    assert "dry-run" not in set_overrides
    assert "json" not in set_overrides
    assert set_overrides["backup-xmp"] is False
    assert set_overrides["sidecar-mode"] == "raw"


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


@pytest.mark.parametrize(
    "config_text",
    [
        "[inference]\ntemperature = 2.5\n",
        "[inference]\ntimeout_seconds = 7200\n",
        "[pacing]\nduty = 0\n",
        "[provider]\nretries = 21\n",
    ],
)
def test_an_out_of_range_config_value_stops_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_text: str,
) -> None:
    """Config values pass the same validators as flags, so a bad number fails before any work."""
    _point_config_at(tmp_path, monkeypatch, config_text)
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch, pytest.raises(SystemExit) as exit_info:
        main_module.app(["--input", str(image)])

    assert exit_info.value.code != 0
    assert "options" not in captured


def test_a_short_timeout_is_valid_from_the_flag_and_from_the_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag and the variable share one range, so a value one of them takes the other takes."""
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}
    setup, create_agent, run_batch = _patches(captured)

    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--timeout-seconds", "0.5"])
    assert captured["options"].timeout_seconds == pytest.approx(0.5)

    monkeypatch.setenv("PHOTO_TAGGER_TIMEOUT_SECONDS", "0.5")
    captured.clear()
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image)])
    assert captured["options"].timeout_seconds == pytest.approx(0.5)


def test_undo_dry_run_prints_would_undo_heading(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Undo --dry-run says 'Would undo run ...' rather than 'Undoing run ...'."""
    sidecar = tmp_path / "a.xmp"
    sidecar.write_text("generated", encoding="utf-8")
    journal = _journal_with(tmp_path, sidecar, created=True)

    with contextlib.suppress(SystemExit):
        main_module.app(["undo", "--run", str(journal), "--dry-run"])

    out = capsys.readouterr().out
    assert f"Would undo run {journal.name}" in out
    assert f"Undoing run {journal.name}" not in out


def _missing_exiftool(_et: object) -> Any:  # noqa: ANN401 - stands in for managed_helper.
    """Fail the way managed_helper does when ExifTool is on no PATH."""
    msg = "exiftool is not on PATH: install it, or set exiftool_path in the config file"
    raise ExifToolMissingError(msg)


@pytest.mark.parametrize(
    "command",
    [
        ["show"],
        ["set", "--artist", "Ada"],
        ["set", "--artist", "Ada", "--dry-run"],
    ],
)
def test_show_and_set_name_a_missing_exiftool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    """No ExifTool ends the command with exit 1 and says so, instead of a traceback."""
    image = _make_jpeg(tmp_path / "img.jpg")
    monkeypatch.setattr(cli_fields, "managed_helper", _missing_exiftool)

    with pytest.raises(SystemExit) as exit_info:
        main_module.app([*command, "--input", str(image)])

    assert exit_info.value.code == 1
    assert "ExifTool not found" in capsys.readouterr().err


@pytest.mark.parametrize("command", [["--workers", "1"], ["--session-gap", "60"], ["watch"]])
def test_a_run_without_exiftool_stops_before_it_replaces_the_csv_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    """It ended in a traceback and a crash report, with only the header left in the last report."""
    image = _make_jpeg(tmp_path / "img.jpg")
    report = tmp_path / "report.csv"
    report.write_text("the last run", encoding="utf-8")
    monkeypatch.setattr("photo_tagger.metadata.exiftool_io.find_program", lambda _name: None)
    crashes: list[object] = []

    with (
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.main(
            [*command, "-i", str(image), "--csv-file", str(report), "--log-folder", str(tmp_path)],
        )

    assert stopped.value.code == 1
    assert crashes == []
    assert report.read_text(encoding="utf-8") == "the last run"
    assert "exiftool is not on PATH" in " ".join(capsys.readouterr().err.split())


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


@pytest.mark.parametrize(
    "problem",
    [
        # Ubuntu 24.04 ships 12.76, and a broken Perl install starts ExifTool and stops at once.
        ExifToolTooOldError("ExifTool 12.76 is too old"),
        ExifToolStoppedError("ExifTool does not run"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        ["show"],
        ["set", "--artist", "Ada"],
        ["set", "--artist", "Ada", "--dry-run"],
        ["vocabulary", "--output", "keywords.txt"],
    ],
)
def test_a_command_names_an_exiftool_it_cannot_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    problem: Exception,
) -> None:
    """An ExifTool that cannot do the job ended these with a traceback and a crash report."""
    image = _make_jpeg(tmp_path / "img.jpg")
    monkeypatch.chdir(tmp_path)

    def unusable(_et: object) -> Any:  # noqa: ANN401 - stands in for managed_helper.
        raise problem

    monkeypatch.setattr(cli_fields, "managed_helper", unusable)
    monkeypatch.setattr("photo_tagger.vocabulary.build.managed_helper", unusable)

    with pytest.raises(SystemExit) as exit_info:
        main_module.app([*command, "--input", str(image)])

    assert exit_info.value.code == 1
    assert str(problem) in " ".join(capsys.readouterr().err.split())


def test_show_names_a_vanished_photo_rather_than_exiftool(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A photo deleted mid-run is reported as itself, not as a missing ExifTool."""
    image = _make_jpeg(tmp_path / "img.jpg")
    gone = FileNotFoundError(2, "No such file or directory", str(image))

    with (
        patch.object(cli_fields, "read_fields", side_effect=gone),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["show", "--input", str(image)])

    out = capsys.readouterr().err
    assert exit_info.value.code == 1
    assert "ExifTool not found" not in out
    assert "File not found" in out


def test_a_configured_exiftool_that_is_not_there_counts_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting a configured binary that does not exist names that binary, not a photo."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/opt/tools/et-13")
    # What starting it names: the path made absolute, which adds a drive on Windows.
    started = str(Path("/opt/tools/et-13").absolute())
    exc = FileNotFoundError(2, "No such file or directory", started)

    assert cli_fields._names_exiftool(exc) is True  # noqa: SLF001 - the rule under test.
    assert (
        cli_fields._names_exiftool(  # noqa: SLF001 - the rule under test.
            FileNotFoundError(2, "No such file or directory", "/photos/a.jpg"),
        )
        is False
    )


def test_main_handles_broken_pipe_without_crash_beacon(beacons: list[object]) -> None:
    """A closed stdout (piped to head) ends quietly: no crash beacon, but no success either."""
    crashes: list[object] = []
    app = MagicMock(side_effect=BrokenPipeError)
    app.__iter__.return_value = iter(["show"])
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        patch.object(main_module, "_stdout_is_closed", return_value=True),
        # The real one would point this test process's own fd 1 at devnull.
        patch.object(os, "dup2") as dup2,
    ):
        main_module.main(["show"])

    assert crashes == []
    dup2.assert_called_once()
    command = beacons[0]
    assert isinstance(command, telemetry.CommandInfo)
    assert command.outcome != telemetry.OUTCOME_OK
    assert command.exit_code == main_module.CLOSED_PIPE_EXIT


@pytest.mark.parametrize(
    ("platform", "stops_quietly"),
    [("win32", True), ("linux", False)],
)
def test_main_takes_an_invalid_write_for_a_closed_pipe_on_windows_only(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    *,
    stops_quietly: bool,
) -> None:
    """Windows reports a closed pipe as an invalid argument; elsewhere that is a real fault."""
    crashes: list[object] = []
    refused = OSError(errno.EINVAL, "Invalid argument")
    app = MagicMock(side_effect=refused)
    app.__iter__.return_value = iter(["show"])
    monkeypatch.setattr(telemetry, "emit_crash", lambda exc, **_k: crashes.append(exc))
    monkeypatch.setattr(main_module, "app", app)
    # The real one would point this test process's own fd 1 at devnull.
    monkeypatch.setattr(os, "dup2", MagicMock())
    with patch.object(sys, "stdout") as stdout, patch.object(sys, "platform", platform):
        stdout.flush.side_effect = refused
        if stops_quietly:
            main_module.main(["show"])
        else:
            with pytest.raises(OSError, match="Invalid argument"):
                main_module.main(["show"])

    assert crashes == ([] if stops_quietly else [refused])


def test_a_json_reader_that_leaves_early_ends_the_command_quietly(tmp_path: Path) -> None:
    """A real pipe, as each system closes it: `show --json | head -n 1` is no crash."""
    for number in range(100):
        _make_jpeg(tmp_path / f"{number}.jpg")
    script = (
        "import contextlib, sys\n"
        "from photo_tagger.cli import app, fields\n"
        "from photo_tagger.metadata import FieldReading\n"
        "reading = FieldReading('Title', 'x' * 50_000, 'XMP-dc:Title', 'image')\n"
        "fields.managed_helper = lambda _et: contextlib.nullcontext()\n"
        "fields.read_fields = lambda *_args, **_kwargs: ([reading], None)\n"
        "app.main(sys.argv[1:])\n"
    )
    with subprocess.Popen(  # noqa: S603 - fixed sys.executable and arguments made here.
        [sys.executable, "-c", script, "show", "--input", str(tmp_path), "--json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # The stub that keeps beacons on this machine does not reach a child process.
        env={**os.environ, "PHOTO_TAGGER_TELEMETRY": "off"},
    ) as process:
        assert process.stdout is not None
        assert process.stderr is not None
        assert json.loads(process.stdout.readline())["fields"]
        process.stdout.close()
        errors = process.stderr.read().decode(errors="replace")

    assert process.returncode == 0, errors
    assert "Traceback" not in errors


@pytest.mark.parametrize("command", [[], ["watch"]])
def test_a_run_whose_json_reader_left_ends_as_any_closed_stdout_does(
    tmp_path: Path,
    command: list[str],
) -> None:
    """The batch keeps its books, and then the run ends quietly with exit 0, a watch too."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _settled_photo(inbox / "a.jpg")
    totals = BatchTotals(total_files=2, interrupted=True, output_closed=True)
    with (
        patch.object(cli_run, "setup_logging"),
        patch.object(cli_run, "create_agent", return_value=object()),
        patch.object(cli_run, "process_batch", side_effect=BatchError(totals)) as process,
        patch.object(cli_watch, "watch_batches", side_effect=_bounded_watch),
        patch.object(main_module, "_stdout_is_closed", return_value=True),
        # The real one would point this test process's own fd 1 at devnull.
        patch.object(os, "dup2") as dup2,
    ):
        main_module.main([*command, "--input", str(inbox), "--json"])

    process.assert_called_once()
    dup2.assert_called_once()


def test_main_reports_a_broken_pipe_that_is_not_stdout() -> None:
    """A pipe to another program (ExifTool, say) breaking is a real crash, not a quiet exit."""
    crashes: list[object] = []
    app = MagicMock(side_effect=BrokenPipeError)
    app.__iter__.return_value = iter(["show"])
    with (
        patch.object(telemetry, "emit_crash", side_effect=lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        patch.object(main_module, "_stdout_is_closed", return_value=False),
        patch.object(os, "dup2") as dup2,
        pytest.raises(BrokenPipeError),
    ):
        main_module.main(["show"])

    assert len(crashes) == 1
    dup2.assert_not_called()


def test_stdout_counts_as_closed_only_when_its_flush_breaks() -> None:
    """The check flushes stdout: a broken pipe there means the reader left, anything else not."""
    with patch.object(sys, "stdout") as stdout:
        stdout.flush.side_effect = BrokenPipeError
        assert main_module._stdout_is_closed() is True  # noqa: SLF001 - the check under test.
        stdout.flush.side_effect = ValueError("I/O operation on closed file")
        assert main_module._stdout_is_closed() is False  # noqa: SLF001
        stdout.flush.side_effect = None
        stdout.fileno.side_effect = ValueError("a captured stdout has no file")
        assert main_module._stdout_is_closed() is False  # noqa: SLF001


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot poll a pipe")
def test_an_unbuffered_stdout_counts_as_closed_once_its_reader_left() -> None:
    """Under PYTHONUNBUFFERED the flush has nothing to send, so it never fails: ask the pipe."""
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb", buffering=0) as raw, patch.object(sys, "stdout", raw):
        assert main_module._stdout_is_closed() is False  # noqa: SLF001
        os.close(reader)
        assert main_module._stdout_is_closed() is True  # noqa: SLF001


@pytest.mark.parametrize("reader_left", [True, False])
def test_a_closed_pipe_of_windows_is_known_without_data_left_to_flush(
    *,
    reader_left: bool,
) -> None:
    """A write past the buffer, or with none, fails and keeps nothing, so a flush then succeeds."""
    crashes: list[object] = []
    refused = OSError(errno.EINVAL, "Invalid argument")
    app = MagicMock(side_effect=refused)
    app.__iter__.return_value = iter(["show"])
    stdout = MagicMock()
    stdout.write.side_effect = refused if reader_left else None
    with (
        patch.object(telemetry, "emit_crash", lambda exc, **_k: crashes.append(exc)),
        patch.object(main_module, "app", app),
        patch.object(main_module, "_silence_stdout"),
        patch.object(sys, "stdout", stdout),
        patch.object(sys, "platform", "win32"),
        contextlib.nullcontext() if reader_left else pytest.raises(OSError, match="Invalid"),
    ):
        main_module.main(["show"])

    assert crashes == ([] if reader_left else [refused])


def test_a_stdout_thrown_away_does_not_count_as_closed() -> None:
    """No poll of /dev/null works on macOS: a crash under "> /dev/null" ended with exit 0."""
    with Path(os.devnull).open("w", encoding="utf-8") as null, patch.object(sys, "stdout", null):
        assert main_module._stdout_is_closed() is False  # noqa: SLF001


def test_inverted_date_window_exits_1(tmp_path: Path) -> None:
    """--newer-than >= --older-than fails fast with exit 1 instead of silently skipping all."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            [
                "-i",
                str(image),
                "--newer-than",
                "2025-06-01",
                "--older-than",
                "2025-01-01",
            ],
        )
    assert exit_info.value.code == 1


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


@pytest.mark.parametrize(
    ("env", "cli_args", "expected"),
    [
        ({}, [], ("cfg-model", 0.1)),
        (
            {"PHOTO_TAGGER_MODEL": "env-model", "PHOTO_TAGGER_TEMPERATURE": "0.7"},
            [],
            ("env-model", 0.7),
        ),
        (
            {"PHOTO_TAGGER_MODEL": "env-model", "PHOTO_TAGGER_TEMPERATURE": "0.7"},
            ["--model", "cli-model", "--temperature", "1.5"],
            ("cli-model", 1.5),
        ),
    ],
)
def test_cli_then_env_then_config_for_a_string_and_a_number(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    cli_args: list[str],
    expected: tuple[str, float],
) -> None:
    """Through the real parser: a flag beats its variable, and the variable beats config.toml."""
    _point_config_at(
        tmp_path,
        monkeypatch,
        '[provider]\nmodel_name = "cfg-model"\n\n[inference]\ntemperature = 0.1\n',
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent as agent_factory, run_batch:
        _run_app(["--input", str(image), *cli_args])

    model, temperature = expected
    assert agent_factory.call_args.args[1] == model
    assert captured["options"].temperature == pytest.approx(temperature)


def test_tag_says_why_it_stops_on_a_template_it_cannot_parse(tmp_path: Path) -> None:
    """A copyright template with an open quote ended the run with exit 1 and no word about why."""
    image = _make_jpeg(tmp_path / "img.jpg")
    errors: list[str] = []
    handler = logger.add(
        lambda message: errors.append(str(message.record["extra"].get("error", ""))),
        filter=lambda record: record["message"] == "run_stopped",
    )
    try:
        with patch.object(cli_run, "setup_logging"), pytest.raises(SystemExit) as stopped:
            main_module.app(["--input", str(image), "--copyright", '{Artist|"x}'])
    finally:
        logger.remove(handler)
    assert stopped.value.code == 1
    assert any("never closed" in error for error in errors)


def test_the_cli_warns_about_a_config_key_it_does_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A renamed key or a typo did nothing, without a word: the run used the built-in value."""
    # cspell:ignore modle nmodle - the typo the warning is for.
    _point_config_at(tmp_path, monkeypatch, 'language = "pt_BR"\n[provider]\nmodle = "qwen"\n')
    warnings: list[str] = []
    handler = logger.add(
        lambda message: warnings.append(message.record["extra"].get("detail", "")),
        level="WARNING",
    )
    try:
        # main() resets the console sinks, which would remove this handler too.
        with (
            patch.object(main_module, "app"),
            patch.object(main_module, "configure_default_console_logging"),
        ):
            main_module.main(["--input", str(tmp_path)])
    finally:
        logger.remove(handler)
    assert "language is now interface_language: rename it" in warnings
    assert "provider.modle is not a setting photo-tagger reads" in warnings


def test_a_broken_config_file_stops_the_cli_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    A file that is not TOML used to read as empty, so the run went on with built-in defaults.

    That ignored every setting in it, its telemetry opt-out included.
    """
    _point_config_at(tmp_path, monkeypatch, "[telemetry\nenabled = false\n")
    with pytest.raises(SystemExit) as stopped:
        main_module.main(["--input", str(tmp_path)])
    assert stopped.value.code == 2  # noqa: PLR2004 - a usage error
    assert "not valid TOML" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('[telemetry]\nenabled = "false"\n', False),  # bool("false") used to be True
        ('[telemetry]\nenabled = "nope"\n', False),  # anything unclear counts as off
        ("[telemetry]\nenabled = 0\n", False),
        ('[telemetry]\nenabled = "yes"\n', True),
        ("[telemetry\nenabled = false\n", False),  # broken TOML might hide an opt-out
    ],
)
def test_the_telemetry_opt_out_in_the_config_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    *,
    expected: bool,
) -> None:
    """A quoted or unclear value in [telemetry] never switches telemetry on."""
    _point_config_at(tmp_path, monkeypatch, text)
    assert cli_telemetry.telemetry_enabled_for(["show"]) is expected


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["--version"], ["tag", "--help"]])
def test_help_and_version_work_with_a_broken_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    """Help and the version read no setting, so a config that is not TOML must not block them."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry\n")
    with pytest.raises(SystemExit) as stopped:
        main_module.main(argv)
    assert stopped.value.code in {0, None}


@pytest.mark.parametrize(("interrupted", "code"), [(True, 130), (False, 1)])
def test_tag_exits_130_after_a_ctrl_c_and_logs_no_batch_dump(
    tmp_path: Path,
    *,
    interrupted: bool,
    code: int,
) -> None:
    """
    A Ctrl-C ends tag with 130, as a shell expects.

    A failed batch is already summarized.     So no run_stopped line repeats it with every path in
    the batch.
    """
    image = _make_jpeg(tmp_path / "img.jpg")
    stopped_lines: list[str] = []
    handler = logger.add(
        lambda message: stopped_lines.append(message.record["message"]),
        filter=lambda record: record["message"] == "run_stopped",
    )
    totals = BatchTotals(total_files=1, interrupted=interrupted)
    try:
        with (
            patch.object(cli_run, "setup_logging"),
            patch.object(cli_run, "create_agent", return_value=object()),
            patch.object(cli_run, "process_batch", side_effect=BatchError(totals)),
            pytest.raises(SystemExit) as stopped,
        ):
            main_module.app(["--input", str(image)])
    finally:
        logger.remove(handler)
    assert stopped.value.code == code
    assert stopped_lines == []


def test_set_writes_nothing_when_it_cannot_read_what_to_preserve(tmp_path: Path) -> None:
    """
    A failed read gave every photo empty sources, so --preserve-copyright saw nothing to keep.

    The write then replaced the notices it was asked to protect.
    """
    image = _make_jpeg(tmp_path / "img.jpg")
    with (
        patch.object(cli_fields, "read_field_sources", side_effect=_cannot_read),
        patch.object(cli_fields, "write_photo") as write,
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["set", "--input", str(image), "--copyright", "(c) {year} Ada"])
    write.assert_not_called()
    assert stopped.value.code == 1


def test_a_command_line_that_did_not_parse_cannot_turn_telemetry_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a usage error no flag took effect, so --telemetry must not beat the config's opt-out."""
    _point_config_at(tmp_path, monkeypatch, "[telemetry]\nenabled = false\n")
    tokens = ["--hint", "--telemetry"]
    assert cli_telemetry.telemetry_enabled_for(tokens, parsed=False) is False
    assert cli_telemetry.telemetry_enabled_for(["--no-telemetry"], parsed=False) is False
    assert cli_telemetry.telemetry_enabled_for(tokens) is True


@pytest.mark.parametrize(
    ("flag", "recorded"),
    [
        ("--telemetry=false", "--no-telemetry"),
        ("--no-telemetry", "--no-telemetry"),
        ("--telemetry", "--telemetry"),
    ],
)
def test_a_boolean_set_to_false_is_recorded_as_its_negative(
    tmp_path: Path,
    flag: str,
    recorded: str,
) -> None:
    """--telemetry=false turns telemetry off, so the beacon names the negative flag."""
    image = _make_jpeg(tmp_path / "img.jpg")
    captured: dict[str, Any] = {}
    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), flag])
    assert recorded in config_source.CONFIG_SOURCE.invocation.cli_flags


@pytest.fixture
def tokyo_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run in a zone east of UTC, where the calendar's last day overflows."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is POSIX only")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.usefixtures("tokyo_time")
def test_an_aware_date_at_the_calendar_end_is_accepted_in_an_east_zone() -> None:
    """The check converted an aware date to the local zone, which the run never does."""
    cli_options.validate_filter_date(str, "9999-12-31T23:59:59Z")

    parsed = cli_options.parse_filter_date("9999-12-31T23:59:59Z")

    assert parsed is not None
    assert parsed.year == 9999  # noqa: PLR2004 - the year given


@pytest.mark.usefixtures("tokyo_time")
def test_a_naive_date_the_local_zone_cannot_hold_is_refused() -> None:
    """It parses, then overflows in the local zone: the check must see that, not the run."""
    with pytest.raises(ValueError, match="ISO 8601"):
        cli_options.validate_filter_date(str, "0001-01-01")


def test_closing_a_run_setup_closes_the_agent_s_client() -> None:
    """The agent's HTTP client stayed open after the run, its sockets left to the collector."""
    client = object()
    agent = MagicMock(model=MagicMock(client=client))
    setup = cli_run.RunSetup(
        run=MagicMock(),
        options=MagicMock(),
        agent=agent,
        beacons=MagicMock(),
        agent_factory=None,
        user_prompt="",
        workers=1,
        notify_enabled=False,
        notify_sound=False,
        journal_enabled=False,
    )
    with patch("photo_tagger.cli.run.close_on_current_loop") as close:
        setup.close()

    close.assert_called_once_with(client)


@pytest.mark.parametrize(
    ("tokens", "meta"),
    [
        (["--help"], {"--help"}),
        (["watch", "-r", "--help"], {"--help"}),
        (["--version"], {"--version"}),
        # The value of --hint, not a request for help.
        (["--hint", "-h", "-i", "img.jpg"], set()),
        (["--hint=-h"], set()),
        # After --, nothing is a flag.
        (["--", "--help"], set()),
    ],
)
def test_only_a_help_or_version_flag_counts_not_an_option_value(
    tokens: list[str],
    meta: set[str],
) -> None:
    """`--hint -h` read as help: a broken config went unreported, and the beacon said help."""
    from photo_tagger.cli.app import meta_flags  # noqa: PLC0415

    assert meta_flags(tokens) == meta
