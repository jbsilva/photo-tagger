"""Unit tests for the decomposed telemetry dashboard modules (client, transforms, demo)."""

import importlib.util
import math
import sqlite3
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
lazy from collections.abc import Iterator

import pytest
from telemetry_samples import sample_payloads


_TELEMETRY = Path(__file__).resolve().parent.parent / "telemetry"


def _load(name: str) -> ModuleType:
    module_name = f"telemetry_{name}"
    spec = importlib.util.spec_from_file_location(module_name, _TELEMETRY / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def client() -> ModuleType:
    """Load telemetry/client.py."""
    return _load("client")


@pytest.fixture(scope="module")
def transforms() -> ModuleType:
    """Load telemetry/transforms.py."""
    return _load("transforms")


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    """Load telemetry/demo.py."""
    return _load("demo")


def test_resolve_dashboard_config_prefers_read_token(client: ModuleType) -> None:
    """CLOUDFLARE_TELEMETRY_READ_TOKEN takes precedence over broad CLOUDFLARE_API_TOKEN."""
    cfg = client.resolve_dashboard_config(
        {
            "CLOUDFLARE_ACCOUNT_ID": "acct-1",
            "CLOUDFLARE_API_TOKEN": "broad-token",
            "CLOUDFLARE_TELEMETRY_READ_TOKEN": "read-only-token",
            "CLOUDFLARE_D1_DATABASE_ID": "db-1",
        },
    )
    assert cfg.source == "d1"
    assert cfg.api_token == "read-only-token"


_READ_ONLY_SQL = [
    "SELECT * FROM events LIMIT 10;",
    "SELECT * FROM events LIMIT 10 ;  -- trailing comment",
    "SELECT 1; /* trailing block comment */",
    "-- comment\nWITH x AS (SELECT 1) SELECT * FROM x",
    "EXPLAIN QUERY PLAN SELECT * FROM events",
    "EXPLAIN SELECT 1",
    "select model from events",
    "SELECT 'DELETE FROM events' AS note",
    "SELECT 'it''s; DROP TABLE events' AS note",
    'SELECT 1 AS "a"";DROP"',
    "SELECT 1 AS `a``; DELETE`",
    "SELECT 1 AS [a;b]",
    "SELECT 1 AS [DELETE]",
    "SELECT replace(model, 'a', 'b') FROM events",
    "SELECT REPLACE /* why */ (model, 'a', 'b') FROM events",
    "SELECT id AS deleted_at, payload AS updated FROM events",
    "SELECT '/*' AS a, '*/' AS b",
    "SELECT '--' AS a",
]

_REFUSED_SQL = [
    "SELECT 1 AS `--`; DELETE FROM events",
    "SELECT 1 AS [/*]; DELETE FROM events; SELECT 1 AS [*/]",
    "SELECT 1 AS [--]; DELETE FROM events",
    'SELECT 1 AS "--"; DELETE FROM events',
    "SELECT '--'; DELETE FROM events",
    "SELECT '/*'; DROP TABLE events; -- */",
    "SELECT 'a''; DELETE FROM events; --'; DELETE FROM events",
    "SELECT 1 AS `a``b`; DELETE FROM events",
    "SELECT 1; DROP TABLE events",
    "SELECT 1;\nDELETE FROM events",
    "WITH gone AS (SELECT 1) DELETE FROM events",
    "WITH gone AS (SELECT 1) REPLACE INTO events (id) VALUES (1)",
    "EXPLAIN DELETE FROM events",
    "DELETE FROM events",
    "DROP TABLE events;",
    "INSERT INTO events VALUES (1)",
    "REPLACE INTO events (id) VALUES (1)",
    "UPDATE events SET event='x'",
    "CREATE TABLE t (x)",
    "ALTER TABLE events ADD COLUMN x",
    "ATTACH DATABASE ':memory:' AS other",
    "DETACH DATABASE other",
    "PRAGMA writable_schema = ON",
    "PRAGMA table_info(events)",
    "VACUUM",
    "REINDEX",
    "ANALYZE",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT s",
    "RELEASE s",
    "SELECT 'unterminated",
    'SELECT "unterminated',
    "SELECT `unterminated",
    "SELECT [unterminated",
    "SELECT /* unterminated",
    "VALUES (1)",
    "SELECT 1;;",
    ";SELECT 1",
    "",
    " ; -- nothing\n",
]


@pytest.fixture
def events_db() -> Iterator[sqlite3.Connection]:
    """Yield an in-memory database with a small events table."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, model TEXT, payload TEXT)")
    db.execute("INSERT INTO events (model) VALUES ('llava'), ('qwen')")
    yield db
    db.close()


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        # The dashboard's own starter query names FORMAT in a comment only.
        (
            "-- Read-only SQL (FORMAT JSON appended automatically).\nSELECT 1",
            "-- Read-only SQL (FORMAT JSON appended automatically).\nSELECT 1\nFORMAT JSON",
        ),
        ("SELECT 1; -- done", "SELECT 1 -- done\nFORMAT JSON"),
        ("SELECT 'FORMAT' AS word;", "SELECT 'FORMAT' AS word\nFORMAT JSON"),
        ("SELECT 1 FORMAT TabSeparated", "SELECT 1 FORMAT TabSeparated"),
    ],
)
def test_an_ae_query_gets_format_json_unless_it_names_a_format(
    client: ModuleType,
    sql: str,
    expected: str,
) -> None:
    """A FORMAT in a comment or a string is no clause, and a ";" before a comment still goes."""
    assert client.as_json_ae_query(sql) == expected


@pytest.mark.parametrize("sql", _READ_ONLY_SQL)
def test_is_read_only_sql_accepts_single_reads(
    client: ModuleType,
    events_db: sqlite3.Connection,
    sql: str,
) -> None:
    """A single SELECT/WITH/EXPLAIN passes, and SQLite runs it as one statement with no write."""
    assert client.is_read_only_sql(sql) is True
    # execute() refuses more than one statement, so this also proves SQLite sees exactly one.
    events_db.execute(sql).fetchall()
    assert events_db.execute("SELECT count(*) FROM events").fetchone() == (2,)


@pytest.mark.parametrize("sql", _REFUSED_SQL)
def test_is_read_only_sql_refuses_writes_and_extra_statements(
    client: ModuleType,
    sql: str,
) -> None:
    """Writes, schema or connection changes, extra statements, and open quotes are refused."""
    assert client.is_read_only_sql(sql) is False


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 AS `--`; DELETE FROM events",
        "SELECT 1 AS [/*]; DELETE FROM events; SELECT 1 AS [*/]",
        "SELECT 'a''; DELETE FROM events; --'; DELETE FROM events",
    ],
)
def test_refused_quote_tricks_really_write_in_sqlite(
    client: ModuleType,
    events_db: sqlite3.Connection,
    sql: str,
) -> None:
    """The quote tricks are real attacks: SQLite runs the hidden DELETE when given the script."""
    events_db.executescript(sql)
    assert events_db.execute("SELECT count(*) FROM events").fetchone() == (0,)
    assert client.is_read_only_sql(sql) is False


def test_client_checks_d1_success_flag_and_blocks_writes(
    client: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """query_d1 refuses mutating SQL and raises when Cloudflare returns success=false."""
    cf = client.TelemetryClient("acct", "tok", database_id="db")
    with pytest.raises(ValueError, match="read-only"):
        cf.query_d1("DELETE FROM events")

    monkeypatch.setattr(
        client.httpx2,
        "post",
        lambda *_a, **_k: SimpleNamespace(
            status_code=200,
            json=lambda: {"success": False, "errors": [{"message": "bad token"}]},
            text="",
        ),
    )
    with pytest.raises(RuntimeError, match="reported failure"):
        cf.query_d1("SELECT 1")


def test_distinct_install_counts_are_unweighted_and_exclude_blank_ids(
    transforms: ModuleType,
) -> None:
    """Distinct install counts weight each install as 1, deduplicate screens, and ignore ''."""
    raw = [
        {
            "ts": "2026-09-01T10:00:00Z",
            "install_id": "u1",
            "sample_weight": 50,
            "display": {"screen": "1920x1080@1"},
            "os": "Darwin",
        },
        {
            "ts": "2026-09-02T10:00:00Z",
            "install_id": "u1",
            "sample_weight": 100,
            "display": {"screen": "2560x1440@2"},
            "os": "Darwin",
        },
        {
            "ts": "2026-09-02T11:00:00Z",
            "install_id": "",
            "sample_weight": 10,
            "display": {"screen": "9999x9999@1"},
            "os": "Linux",
        },
        {
            "ts": "2026-09-02T12:00:00Z",
            "install_id": "u2",
            "sample_weight": -5,
            "display": {"screen": "2560x1440@2"},
            "os": "Linux",
        },
    ]
    events = [transforms.normalize_event(item) for item in raw]
    assert transforms.active_install_count(events) == 2  # noqa: PLR2004
    # Negative sample_weight clamped to >= 1.0
    assert events[-1]["weight"] == 1.0
    screens = transforms.distinct_install_counts(events, "display.screen")
    assert screens == [
        {"display.screen": "2560x1440@2", "installs": 2, "share": 1.0, "label": "2 (100%)"},
    ]


def test_an_install_whose_latest_value_is_nan_is_not_counted(transforms: ModuleType) -> None:
    """NaN is how pandas fills a column an older schema did not send: no value, not a bucket."""
    events = [
        {"ts": "2026-09-01T10:00:00Z", "install_id": "u1", "power": "battery"},
        {"ts": "2026-09-02T10:00:00Z", "install_id": "u2", "power": float("nan")},
    ]

    rows = transforms.distinct_install_counts(events, "power")

    assert rows == [{"power": "battery", "installs": 1, "share": 1.0, "label": "1 (100%)"}]


def test_rich_metric_summaries_and_demo_events(
    transforms: ModuleType,
    demo: ModuleType,
) -> None:
    """Demo events populate token, retry, vocabulary, pacing, and quality summaries."""
    events = [transforms.normalize_event(item) for item in demo.demo_events(30)]
    runs = [ev for ev in events if ev["event"] == "run" and ev["job"] != "save"]
    assert runs
    tok = transforms.token_summary(runs)
    assert tok["input_tokens"] > 0
    assert tok["output_tokens"] > 0
    assert tok["tokens_per_second"] > 0
    ret = transforms.retry_and_recovery_summary(runs)
    assert ret["initial_failures"] >= ret["retry_successes"] >= 0
    vp = transforms.vocabulary_and_pacing_summary(runs)
    assert vp["vocabulary_mapped"] >= 0
    assert vp["rests_taken"] >= 0
    qual = transforms.output_quality_summary(runs)
    assert qual["photo_seconds_p90"] >= qual["photo_seconds_p50"] > 0
    assert qual["title_chars_mean"] > 0
    assert qual["description_chars_mean"] > 0


def test_a_run_stopped_by_ctrl_c_stays_out_of_the_retry_figures(transforms: ModuleType) -> None:
    """Older versions sent the photos it never reached as failures, and it had no retry pass."""
    runs = [
        {"outcome": "partial", "initial_failures": 4, "retry_successes": 3, "failure_count": 1},
        {"outcome": "interrupted", "initial_failures": 990, "failure_count": 990},
    ]

    summary = transforms.retry_and_recovery_summary(runs)

    assert (summary["initial_failures"], summary["final_failures"]) == (4, 1)
    assert summary["recovery_rate"] == pytest.approx(0.75)


def test_a_setting_turned_off_or_zero_still_counts_its_install(transforms: ModuleType) -> None:
    """Every value at or below zero was dropped, so False and a UTC offset of 0 counted nobody."""
    events = [
        {"ts": "2026-09-01T10:00:00Z", "install_id": "u1", "backup": False, "memory_gb": 0},
        {"ts": "2026-09-01T10:00:00Z", "install_id": "u2", "backup": True, "memory_gb": 16},
    ]

    backups = transforms.distinct_install_counts(events, "backup")
    memory = transforms.distinct_install_counts(events, "memory_gb")

    assert sum(row["installs"] for row in backups) == 2  # noqa: PLR2004 - both installs
    assert [row["memory_gb"] for row in memory] == [16]  # zero memory is "not measured"


def test_runs_that_did_no_work_stay_out_of_the_duration_median(transforms: ModuleType) -> None:
    """Six nightly runs that found nothing hid five runs of ten minutes: the median was 0.0 s."""
    empty = {"outcome": "empty", "batch_size": 0, "duration_seconds": 0.0}
    no_start = {"outcome": "setup-failed", "batch_size": 100, "duration_seconds": 1.0}
    worked = {"outcome": "ok", "batch_size": 100, "duration_seconds": 600.0}

    runs = transforms.worked_runs([empty] * 6 + [no_start] * 6 + [worked] * 5)

    assert runs == [worked] * 5
    assert transforms.weighted_quantile(runs, "duration_seconds") == worked["duration_seconds"]


@pytest.mark.parametrize("outcome", ["interrupted", "cancelled"])
def test_a_stopped_run_counts_only_the_photos_it_finished(
    transforms: ModuleType,
    outcome: str,
) -> None:
    """A run of 1000 photos stopped after 20 read as 15 tokens per photo and no cache hits."""
    run = {
        "outcome": outcome,
        "batch_size": 1000,
        "success_count": 20,
        "cache_hits": 10,
        "total_tokens": 15_000,
    }

    assert transforms.token_summary([run])["tokens_per_photo"] == pytest.approx(1500)
    assert transforms.cache_hit_rate([run]) == pytest.approx(0.5)


@pytest.mark.parametrize("finished", [0, 5])
def test_a_stopped_run_counts_the_cached_photos_it_did_not_write(
    transforms: ModuleType,
    finished: int,
) -> None:
    """Ctrl-C before the writes, or photos removed from the window, read as 200% or as nothing."""
    run = {
        "outcome": "cancelled",
        "batch_size": 1000,
        "success_count": finished,
        "cache_hits": 10,
    }

    assert transforms.cache_hit_rate([run]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "posted",
    [
        {"batch_size": -10, "cache_hits": -20, "total_tokens": 1},
        {"cache_hits": -50},
        {"total_tokens": -4000},
    ],
)
def test_a_run_with_counts_below_zero_does_not_move_the_rates(
    transforms: ModuleType,
    posted: dict[str, int],
) -> None:
    """Anyone can post a beacon, and one such row took hits and photos off the honest runs."""
    honest = {"batch_size": 10, "cache_hits": 5, "total_tokens": 5000}
    runs = [transforms.normalize_event(row) for row in (honest, posted)]

    assert transforms.cache_hit_rate(runs) == pytest.approx(0.5)
    assert transforms.token_summary(runs)["tokens_per_photo"] == pytest.approx(1000, abs=1)


def test_a_reading_that_may_be_below_zero_keeps_its_sign(transforms: ModuleType) -> None:
    """A zone west of Greenwich, a program a signal ended, no first run, and no battery."""
    signed = {
        "utc_offset_minutes": -180,
        "exit_code": -9,
        "first_run_seconds": -1,
        "battery_percent": -1,
    }

    event = transforms.normalize_event(signed)

    assert {name: event[name] for name in signed} == signed


def test_a_finished_run_counts_its_failed_photos_too(transforms: ModuleType) -> None:
    """The photos that failed cost tokens as well, so they stay in the count."""
    run = {
        "outcome": "partial",
        "batch_size": 10,
        "success_count": 5,
        "cache_hits": 0,
        "total_tokens": 15_000,
    }

    assert transforms.token_summary([run])["tokens_per_photo"] == pytest.approx(1500)
    assert transforms.cache_hit_rate([run]) == 0.0


def test_the_edit_rate_leaves_out_photos_that_had_no_proposal(transforms: ModuleType) -> None:
    """900 copyright stamps beside 100 proposals, 50 of them edited, read as 5% edited."""
    session = {
        "review": {
            "saved": 1000,
            "copyright_only": 880,
            "manual_only": 20,
            "edited": 50,
            "edited_title": 10,
            "edited_description": 20,
            "edited_keywords": 50,
        },
    }

    summary = transforms.review_summary([transforms.normalize_event(session)])

    assert summary["proposals_saved"] == 100  # noqa: PLR2004 - 1000 less 880 and 20
    assert summary["edited_share"] == pytest.approx(0.5)
    assert summary["edited_title_share"] == pytest.approx(0.1)
    assert summary["edited_description_share"] == pytest.approx(0.2)
    assert summary["edited_keywords_share"] == pytest.approx(0.5)
    # These are shares of every saved photo.
    assert summary["no_proposal_share"] == pytest.approx(0.9)
    assert summary["copyright_only_share"] == pytest.approx(0.88)
    assert summary["manual_only_share"] == pytest.approx(0.02)


def test_sessions_that_saved_nothing_have_no_edit_rate(transforms: ModuleType) -> None:
    """No proposal saved is no rate, not a division by zero."""
    typed_by_hand = transforms.normalize_event({"review": {"saved": 5, "manual_only": 5}})

    assert math.isnan(transforms.review_summary([])["edited_share"])
    assert math.isnan(transforms.review_summary([typed_by_hand])["edited_share"])


@pytest.mark.parametrize(
    "posted",
    [
        {"saved": 0, "manual_only": 100},
        {"saved": 0, "copyright_only": 40, "manual_only": -40},
        {"edited": 1000},
        {"saved": -30},
    ],
)
def test_a_session_with_impossible_counts_does_not_move_the_edit_rate(
    transforms: ModuleType,
    posted: dict[str, int],
) -> None:
    """Anyone can post a beacon, and one such row made the edit rate -50% or 250%."""
    sessions = [{"review": {"saved": 50, "edited": 25}}, {"review": posted}]

    summary = transforms.review_summary([transforms.normalize_event(row) for row in sessions])

    assert summary["edited_share"] == pytest.approx(0.5)
    assert summary["no_proposal_share"] == 0.0


def test_no_field_is_edited_more_often_than_its_photo(transforms: ModuleType) -> None:
    """A posted row said that 50 titles were edited in no photo, so titles beat "Any field"."""
    sessions = [
        {"review": {"saved": 50, "edited": 25}},
        {"review": {"saved": 50, "edited": 0, "edited_title": 50, "edited_keywords": 50}},
    ]

    summary = transforms.review_summary([transforms.normalize_event(row) for row in sessions])

    assert summary["edited_share"] == pytest.approx(0.25)
    assert (summary["edited_title_share"], summary["edited_keywords_share"]) == (0.0, 0.0)


def test_a_feature_count_that_is_no_number_is_no_count(transforms: ModuleType) -> None:
    """Anyone can post text there, and one such row stopped the chart of the GUI features."""
    event = transforms.normalize_event({"features": {"viewer": "x", "grid": 3, "undo": "2"}})

    assert event["features.viewer"] is None
    assert (event["features.grid"], event["features.undo"]) == (3.0, 2.0)
    assert "features.search" not in event


def test_the_videos_of_a_run_are_summed_up(transforms: ModuleType) -> None:
    """A stopped run stays out: up to 0.12.0 its failed videos held those it never reached."""
    groups = [
        ("ok", {"videos": 8, "tagged": 6, "failed": 2, "live_photos_skipped": 3}),
        ("ok", {"without_extra": 2}),
        ("interrupted", {"videos": 90, "tagged": 1, "failed": 89}),
        ("ok", {}),
        ("ok", {}),
    ]
    runs = [
        transforms.normalize_event({"event": "run", "outcome": outcome, "video": video})
        for outcome, video in groups
    ]

    summary = transforms.video_summary(runs)

    assert (summary["videos"], summary["live_photos_skipped"]) == (8, 3)
    assert summary["run_share"] == pytest.approx(0.25)
    assert summary["failed_share"] == pytest.approx(0.25)
    assert summary["without_extra_share"] == pytest.approx(0.2)


def test_the_demo_shows_videos(transforms: ModuleType, demo: ModuleType) -> None:
    """The demo is where a renamed or broken field shows, so it has to hold the group."""
    runs = [transforms.normalize_event(event) for event in demo.demo_events(0)]

    summary = transforms.video_summary(runs)

    assert summary["videos"] > 0
    assert summary["failed_share"] > 0
    assert summary["without_extra_share"] > 0
    assert {"<10s", "10s-1m"} <= {run["video.duration"] for run in runs}


def test_every_group_of_a_beacon_is_read_by_the_dashboard() -> None:
    """The video group was collected for a release with nothing that read it."""
    # Not transforms.py: its lists of columns name every group, whether or not a chart reads it.
    source = (_TELEMETRY / "dashboard.py").read_text(encoding="utf-8")
    groups = {
        name
        for payload in sample_payloads()
        for name, value in payload.items()
        if isinstance(value, dict)
    }
    assert "video" in groups
    # The facts of a helper command differ for each command, so no figure sums them up.
    unread = {name for name in groups - {"details"} if f'"{name}.' not in source}

    assert unread == set()
