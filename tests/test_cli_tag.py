"""
End-to-end wiring tests of the default command: a ``tag`` run from its flags to the pipeline.

The agent (network calls) and pipeline (long-running work) are mocked; the goal is to prove that
flag values reach the right collaborators with the right shape, and that the short-circuit / skip
code paths run end to end without raising. Real work is exercised elsewhere by the per-module unit
tests.
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from cli_helpers import _bounded_watch, _make_jpeg, _patches, _point_config_at, _run_app, _taken
from loguru import logger

from photo_tagger import telemetry
from photo_tagger.cli import (
    app as main_module,
    run as cli_run,
    watch as cli_watch,
)
from photo_tagger.errors import BatchError
from photo_tagger.pipeline import BatchTotals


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


def test_tag_passes_the_copyright_fields_to_the_pipeline(tmp_path: Path) -> None:
    """The same flags work on a tagging run, so one pass credits the photos it touches."""
    image = _make_jpeg(tmp_path / "img.cr3")
    captured: dict[str, Any] = {}

    setup, create_agent, run_batch = _patches(captured)
    with setup, create_agent, run_batch:
        _run_app(["--input", str(image), "--artist", "Ada", "--copyright", "(c) {year} {artist}"])

    fields = captured["options"].extra_fields
    assert fields.resolve(_taken(2025).values)["EXIF:Copyright"] == "(c) 2025 Ada"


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
