"""
Tests for telemetry/backfill.py, the script that copies Analytics Engine rows into D1.

The statements it prints are run by wrangler against the real table, and the values in them come
from beacons anyone can send, so these load them into SQLite through the real migration.
"""

import importlib.util
import json
import re
import sqlite3
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


_TELEMETRY = Path(__file__).resolve().parent.parent / "telemetry"


@pytest.fixture(scope="module")
def backfill() -> ModuleType:
    """Load the script as a module; it lives outside the package on purpose."""
    spec = importlib.util.spec_from_file_location("backfill", _TELEMETRY / "backfill.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def events_db() -> Iterator[sqlite3.Connection]:
    """Yield an in-memory database with the D1 schema the Worker writes to."""
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(
            (_TELEMETRY / "migrations" / "0001_events.sql").read_text(encoding="utf-8"),
        )
        yield db
    finally:
        db.close()


def test_a_v2_row_is_rebuilt_from_its_columns(
    backfill: ModuleType,
    events_db: sqlite3.Connection,
) -> None:
    """A row from before blob19 comes back as a beacon with its fields named again."""
    row = {
        "timestamp": "2026-07-01 10:00:00",
        "index1": "install-a",
        "_sample_interval": 1,
        "blob1": "0.9.0",
        "blob2": "cli",
        "blob4": "qwen/qwen3-vl-30b",
        "blob12": "",
        "double1": 2,
        "double2": 12,
        "double3": 45.5,
    }
    events_db.execute(backfill.insert_statement(row))
    stored = events_db.execute(
        "SELECT received_at, install_id, event, interface, schema_version, payload FROM events",
    ).fetchone()
    assert stored[:5] == ("2026-07-01T10:00:00.000Z", "install-a", "run", "cli", 2)
    payload = json.loads(stored[5])
    assert payload["model"] == "qwen/qwen3-vl-30b"
    assert payload["batch_size"] == 12  # noqa: PLR2004 - the row's own count
    assert payload["duration_seconds"] == 45.5  # noqa: PLR2004 - the row's own duration


def test_a_v3_row_keeps_its_json_and_its_sample_weight(
    backfill: ModuleType,
    events_db: sqlite3.Connection,
) -> None:
    """Blob19 holds the whole beacon, so it is copied as is, plus the weight of a sampled row."""
    beacon = {"schema_version": 3, "event": "session", "install_id": "b", "settings": {"x": 1}}
    row = {"timestamp": "2026-09-01 08:30:00", "_sample_interval": 4, "blob19": json.dumps(beacon)}
    events_db.execute(backfill.insert_statement(row))
    payload = json.loads(events_db.execute("SELECT payload FROM events").fetchone()[0])
    assert payload == {**beacon, "sample_weight": 4}


def test_hostile_text_stays_inside_its_literal(
    backfill: ModuleType,
    events_db: sqlite3.Connection,
) -> None:
    """A quote or a control character in a beacon cannot end the literal or break the file."""
    row = {
        "timestamp": "2026-07-02 00:00:00",
        "index1": "x'); DROP TABLE events; --",
        "blob2": "gui\x00\x07",
        "blob4": "it's",
    }
    events_db.execute(backfill.insert_statement(row))
    install_id, interface, payload = events_db.execute(
        "SELECT install_id, interface, payload FROM events",
    ).fetchone()
    assert install_id == "x'); DROP TABLE events; --"
    assert interface == "gui"
    assert json.loads(payload)["model"] == "it's"


def _reply(body: Mapping[str, object], status: int = 200) -> SimpleNamespace:
    """Fake an httpx2 response with *body* as its JSON."""
    return SimpleNamespace(status_code=status, json=lambda: body, text=json.dumps(body))


def test_the_cutoff_is_the_whole_second_of_the_first_d1_row(
    backfill: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D1 keeps milliseconds and AE whole seconds: the copy stops before that second starts."""
    reply = {"success": True, "result": [{"results": [{"first": "2026-09-23T10:00:05.750Z"}]}]}
    monkeypatch.setattr(backfill.httpx2, "post", lambda *_a, **_k: _reply(reply))
    first = backfill.first_d1_event("acct", "tok", "db")
    assert first == datetime(2026, 9, 23, 10, 0, 5, 750_000, tzinfo=UTC)

    sql = backfill.ae_query(first)
    cutoff = int(datetime(2026, 9, 23, 10, 0, 5, tzinfo=UTC).timestamp())
    # Strictly before 10:00:05: an AE row at 10:00:05 may be the first D1 row itself.
    assert f"toUnixTimestamp(timestamp) < {cutoff} " in sql


def test_ae_query_selects_every_slot_that_schema_json_names(backfill: ModuleType) -> None:
    """The column list comes from schema.json: every blob up to the JSON one, every double."""
    schema = json.loads((_TELEMETRY / "schema.json").read_text(encoding="utf-8"))
    sql = backfill.ae_query(datetime(2026, 9, 23, tzinfo=UTC))
    slots = set(re.findall(r"\b(blob\d+|double\d+)\b", sql))
    expected = {f"blob{i}" for i in range(1, schema["json_blob"] + 1)}
    expected |= {f"double{i}" for i in range(1, len(schema["doubles"]) + 1)}
    assert slots == expected


def test_a_d1_reply_that_reports_failure_stops_the_backfill(
    backfill: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 200 with success=false is a failure: the script stops instead of reading no rows."""
    reply = {"success": False, "errors": [{"message": "bad token"}]}
    monkeypatch.setattr(backfill.httpx2, "post", lambda *_a, **_k: _reply(reply))
    with pytest.raises(SystemExit, match="reported failure"):
        backfill.first_d1_event("acct", "tok", "db")

    monkeypatch.setattr(backfill.httpx2, "post", lambda *_a, **_k: _reply({}, status=403))
    with pytest.raises(SystemExit, match="403"):
        backfill.first_d1_event("acct", "tok", "db")


def test_the_read_only_token_wins_over_the_broad_one(backfill: ModuleType) -> None:
    """Like the dashboard, the backfill reads with CLOUDFLARE_TELEMETRY_READ_TOKEN when set."""
    both = {"CLOUDFLARE_TELEMETRY_READ_TOKEN": "read", "CLOUDFLARE_API_TOKEN": "deploy"}
    assert backfill._read_token(both) == "read"  # noqa: SLF001 - the token choice itself.
    assert backfill._read_token({"CLOUDFLARE_API_TOKEN": "deploy"}) == "deploy"  # noqa: SLF001
    with pytest.raises(SystemExit, match="CLOUDFLARE_TELEMETRY_READ_TOKEN"):
        backfill._read_token({"CLOUDFLARE_TELEMETRY_READ_TOKEN": " "})  # noqa: SLF001
