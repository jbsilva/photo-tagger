"""Tests for the date window of a run: --newer-than and --older-than."""

import time
from pathlib import Path
from typing import Any
lazy from collections.abc import Iterator

import pytest
from cli_helpers import _make_jpeg, _patches, _run_app

from photo_tagger.cli import (
    app as main_module,
    options as cli_options,
)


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
