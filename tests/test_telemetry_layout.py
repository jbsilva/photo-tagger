"""Keep the Analytics Engine layout and allowlist in sync across schema.json and all consumers."""

import importlib.util
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

from photo_tagger import telemetry


_TELEMETRY = Path(__file__).resolve().parent.parent / "telemetry"


def _schema_layout() -> dict[str, str]:
    """Load the canonical slot map from telemetry/schema.json."""
    raw = json.loads((_TELEMETRY / "schema.json").read_text(encoding="utf-8"))
    layout = {f"blob{index}": name for index, name in enumerate(raw["blobs"], start=1)}
    layout |= {f"double{index}": name for index, name in enumerate(raw["doubles"], start=1)}
    return layout


def _queries_layout() -> dict[str, str]:
    """Map each slot to the field the column map at the top of queries.sql names."""
    raw = json.loads((_TELEMETRY / "schema.json").read_text(encoding="utf-8"))
    json_blob = int(raw["json_blob"])
    source = (_TELEMETRY / "queries.sql").read_text(encoding="utf-8")
    comments = "\n".join(line for line in source.splitlines() if line.startswith("--"))
    found = re.findall(r"((?:blob|double)\d+)\s*= (\w+)", comments)
    return {slot: name for slot, name in found if slot != f"blob{json_blob}"}


def test_schema_slots_are_contiguous_and_match_queries_sql() -> None:
    """schema.json has no gaps and agrees with queries.sql."""
    layout = _schema_layout()
    for kind in ("blob", "double"):
        numbers = sorted(int(slot.removeprefix(kind)) for slot in layout if slot.startswith(kind))
        assert numbers == list(range(1, len(numbers) + 1)), kind
    assert _queries_layout() == layout


def _load_script(name: str) -> ModuleType:
    """Load a script from telemetry/ as a module; it lives outside the package on purpose."""
    spec = importlib.util.spec_from_file_location(f"layout_{name}", _TELEMETRY / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _slots(sql: str) -> list[str]:
    """Return the blob and double columns *sql* names, in order."""
    return re.findall(r"\b((?:blob|double)\d+)\b", sql)


def _schema_slots() -> list[str]:
    """Return every AE slot schema.json describes: its blobs, the JSON blob, its doubles."""
    raw = json.loads((_TELEMETRY / "schema.json").read_text(encoding="utf-8"))
    return [
        *(f"blob{index}" for index in range(1, int(raw["json_blob"]) + 1)),
        *(f"double{index}" for index in range(1, len(raw["doubles"]) + 1)),
    ]


def test_the_json_blob_follows_the_named_blobs() -> None:
    """The Worker appends the JSON copy after the named blobs, so schema.json must agree."""
    raw = json.loads((_TELEMETRY / "schema.json").read_text(encoding="utf-8"))
    assert int(raw["json_blob"]) == len(raw["blobs"]) + 1


def test_worker_and_backfill_derive_the_layout_from_schema_json() -> None:
    """The Worker maps schema.json's lists, and the backfill selects exactly its slots."""
    worker = (_TELEMETRY / "worker.js").read_text(encoding="utf-8")
    assert 'import schema from "./schema.json"' in worker
    assert "schema.blobs.map(" in worker
    assert "schema.doubles.map(" in worker
    # worker.test.mjs checks the counts of a written data point against schema.json too.

    backfill = _load_script("backfill")
    sql = backfill.ae_query(datetime(2026, 9, 23, tzinfo=UTC))
    assert _slots(sql) == _schema_slots()


def test_worker_allowlist_covers_all_emitted_fields_and_blocks_sample_weight() -> None:
    """Every field built by telemetry.py is allowlisted in worker.js, and sample_weight is not."""
    source = (_TELEMETRY / "worker.js").read_text(encoding="utf-8")
    match = re.search(r"ALLOWED_TOP_LEVEL_KEYS = new Set\(\[([^\]]*)\]", source, re.DOTALL)
    assert match is not None
    allowed = set(re.findall(r'"([a-z][a-z0-9_]*)"', match.group(1)))
    nested_match = re.search(r"ALLOWED_NESTED_KEYS = new Set\(\[([^\]]*)\]", source, re.DOTALL)
    assert nested_match is not None
    allowed |= set(re.findall(r'"([a-z][a-z0-9_]*)"', nested_match.group(1)))

    assert "sample_weight" not in allowed
    events = [
        telemetry.RunInfo(
            interface="cli",
            provider="lmstudio",
            model="m",
            batch_size=1,
            duration_seconds=1.0,
            output_language="English",
            ui_language="en",
            file_types="jpg",
            settings=telemetry.Settings(),
            setup=telemetry.Setup(),
            gui=telemetry.GuiJob(),
            review=telemetry.ReviewStats(),
        ),
        telemetry.SessionInfo(
            interface="gui",
            command="gui",
            session_seconds=1.0,
            settings=telemetry.Settings(),
            setup=telemetry.Setup(),
            review=telemetry.ReviewStats(),
            display=telemetry.Display(),
            features={"viewer": 1},
        ),
        telemetry.CommandInfo(
            command="doctor",
            outcome="ok",
            exit_code=0,
            duration_seconds=0.1,
            setup=telemetry.Setup(),
            details={"checks_failed": 0},
        ),
        telemetry.LaunchInfo(
            startup_seconds=0.5,
            settings=telemetry.Settings(),
            setup=telemetry.Setup(),
            display=telemetry.Display(),
        ),
    ]
    emitted: set[str] = set()
    for event in events:
        emitted |= set(telemetry.build_payload(event, probe_hardware=False))
    emitted |= set(telemetry.build_crash_payload(ValueError("x"), interface="cli"))
    missing = emitted - allowed
    assert not missing, f"Fields missing from worker.js ALLOWED_TOP_LEVEL_KEYS: {sorted(missing)}"


def test_dashboard_client_derives_the_layout_from_schema_json() -> None:
    """The dashboard reads AE through client.py, whose columns and names come from schema.json."""
    raw = json.loads((_TELEMETRY / "schema.json").read_text(encoding="utf-8"))
    client = _load_script("client")
    schema = client.TelemetryClient("account", "token").schema
    assert (schema.dataset, schema.json_blob) == (raw["dataset"], raw["json_blob"])
    assert (list(schema.blobs), list(schema.doubles)) == (raw["blobs"], raw["doubles"])
    assert _slots(schema.ae_columns_sql) == _schema_slots()

    dashboard = (_TELEMETRY / "dashboard.py").read_text(encoding="utf-8")
    assert "telemetry_client.TelemetryClient(" in dashboard
    assert "schema=" not in dashboard, "the dashboard must use the schema.json layout"
