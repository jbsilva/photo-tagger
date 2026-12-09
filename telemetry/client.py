"""
Cloudflare telemetry read client shared by the dashboard and backfill tools.

Reads the canonical Analytics Engine column map from ``schema.json``, checks D1 API success flags,
prefers a dedicated read-only token (``CLOUDFLARE_TELEMETRY_READ_TOKEN``) over the broad
``CLOUDFLARE_API_TOKEN``, and enforces a read-only SQL guard for the dashboard console.
"""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx2


if TYPE_CHECKING:
    from collections.abc import Mapping


_API_ROOT = "https://api.cloudflare.com/client/v4/accounts"
_TIMEOUT_SECONDS = 60.0
# Analytics Engine retains data for 90 days regardless of the requested window.
AE_RETENTION_DAYS = 90
# Rows per D1 page so a long history never has to fit inside a single HTTP response.
_D1_PAGE_SIZE = 5000

_TRUTHY = frozenset({"1", "true", "yes", "on"})
# Statement keywords that write, change the schema, or change the connection. A read-only console
# refuses any of them outside quotes and comments, even where SQLite would read it as a name.
_WRITE_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "DROP",
        "CREATE",
        "ALTER",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
    },
)
# EXPLAIN only describes a statement and never runs it, so it is as safe as the SELECT it wraps.
_READ_STARTS = frozenset({"SELECT", "WITH", "EXPLAIN"})


@dataclass(frozen=True, slots=True)
class TelemetrySchema:
    """Canonical Analytics Engine slot layout loaded from ``schema.json``."""

    dataset: str
    json_blob: int
    blobs: tuple[str, ...]
    doubles: tuple[str, ...]
    float_doubles: frozenset[str]

    @property
    def int_doubles(self) -> frozenset[str]:
        """Double slots whose values represent integer counters."""
        return frozenset(self.doubles) - self.float_doubles

    @property
    def ae_columns_sql(self) -> str:
        """Comma-separated SELECT column list for fetching every AE slot."""
        columns = [
            "timestamp",
            "index1",
            "_sample_interval",
            *(f"blob{index}" for index in range(1, self.json_blob + 1)),
            *(f"double{index}" for index in range(1, len(self.doubles) + 1)),
        ]
        return ", ".join(columns)


def load_schema(path: Path | None = None) -> TelemetrySchema:
    """Load the canonical AE layout from ``telemetry/schema.json``."""
    target = path or (Path(__file__).resolve().parent / "schema.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return TelemetrySchema(
        dataset=str(raw["dataset"]),
        json_blob=int(raw["json_blob"]),
        blobs=tuple(str(name) for name in raw["blobs"]),
        doubles=tuple(str(name) for name in raw["doubles"]),
        float_doubles=frozenset(str(name) for name in raw["float_doubles"]),
    )


@dataclass(frozen=True, slots=True)
class DashboardConfig:
    """Resolved data source and credentials for the telemetry dashboard."""

    source: str  # "demo", "d1", "ae", or "" when unconfigured
    account_id: str
    api_token: str
    database_id: str


def resolve_dashboard_config(environ: Mapping[str, str]) -> DashboardConfig:
    """
    Resolve dashboard source and credentials from *environ*.

    Prefers ``CLOUDFLARE_TELEMETRY_READ_TOKEN`` so operators can give the dashboard a narrower read-
    only token, falling back to ``CLOUDFLARE_API_TOKEN`` when unset.
    """
    account_id = environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = (
        environ.get("CLOUDFLARE_TELEMETRY_READ_TOKEN", "").strip()
        or environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    )
    database_id = environ.get("CLOUDFLARE_D1_DATABASE_ID", "").strip()
    demo = environ.get("PHOTO_TAGGER_DASHBOARD_DEMO", "").strip().lower() in _TRUTHY
    if demo:
        source = "demo"
    elif account_id and api_token:
        source = "d1" if database_id else "ae"
    else:
        source = ""
    return DashboardConfig(
        source=source,
        account_id=account_id,
        api_token=api_token,
        database_id=database_id,
    )


# What closes each quoted token. SQLite doubles the quote character to escape it inside '...',
# "..." and `...`; a [...] name has no escape and ends at the first ].
_QUOTE_CLOSERS = {"'": "'", '"': '"', "`": "`", "[": "]"}
_WORD = re.compile(r"\w+")


def _quoted_end(sql: str, start: int) -> int | None:
    """Return the index just past the quoted token at *start*, or None if it never closes."""
    closer = _QUOTE_CLOSERS[sql[start]]
    index = start + 1
    while (found := sql.find(closer, index)) >= 0:
        if closer != "]" and sql.startswith(closer, found + 1):
            index = found + 2
            continue
        return found + 1
    return None


def _skip_comment(sql: str, start: int) -> int | None:
    """Return the index just past the comment at *start*, -1 if none starts there, None if open."""
    if sql.startswith("--", start):
        newline = sql.find("\n", start)
        return len(sql) if newline < 0 else newline + 1
    if sql.startswith("/*", start):
        close = sql.find("*/", start + 2)
        return None if close < 0 else close + 2
    return -1


def _sql_tokens(sql: str) -> list[str] | None:
    """
    Split *sql* into upper-case words and single punctuation characters, the way SQLite reads it.

    Each quoted string or name becomes its opening quote character, and comments vanish, so no
    keyword or ``;`` inside them counts. Returns None for an unterminated quote or block comment:
    the guard then fails closed instead of guessing where the text ends.
    """
    spans = _sql_token_spans(sql)
    return None if spans is None else [token for token, _ in spans]


def _sql_token_spans(sql: str) -> list[tuple[str, int]] | None:
    """Return :func:`_sql_tokens` with the index where each token starts in *sql*."""
    tokens: list[tuple[str, int]] = []
    index = 0
    while index < len(sql):
        char = sql[index]
        after_comment = _skip_comment(sql, index)
        if after_comment is None:
            return None
        if after_comment >= 0:
            index = after_comment
        elif char in _QUOTE_CLOSERS:
            after_quote = _quoted_end(sql, index)
            if after_quote is None:
                return None
            tokens.append((char, index))
            index = after_quote
        elif word := _WORD.match(sql, index):
            tokens.append((word.group(0).upper(), index))
            index = word.end()
        else:
            if not char.isspace():
                tokens.append((char, index))
            index += 1
    return tokens


def as_json_ae_query(sql: str) -> str:
    """
    Return *sql* without its final ``;``, and with ``FORMAT JSON`` unless it names a format.

    Both are judged outside quotes and comments. The dashboard's starter query says "FORMAT JSON
    appended automatically" in a comment, which read as a FORMAT clause: nothing was appended, AE
    answered in tab-separated text, and the JSON parse failed. A ``;`` followed by a comment was
    left in place, so the appended clause came after the end of the statement.
    """
    cleaned = sql.strip()
    spans = _sql_token_spans(cleaned) or []
    if spans and spans[-1][0] == ";":
        end = spans[-1][1]
        cleaned = (cleaned[:end] + cleaned[end + 1 :]).strip()
        spans = spans[:-1]
    if "FORMAT" not in {word for word, _ in spans}:
        # On a line of its own, so a trailing line comment cannot swallow it.
        cleaned += "\nFORMAT JSON"
    return cleaned


def _is_write_keyword(tokens: list[str], index: int) -> bool:
    """Return True if ``tokens[index]`` starts a write; ``replace(...)`` is the string function."""
    word = tokens[index]
    if word == "REPLACE":
        return tokens[index + 1 : index + 2] != ["("]
    return word in _WRITE_KEYWORDS


def is_read_only_sql(sql: str) -> bool:
    """
    Return True only when *sql* is a single read-only statement.

    Prevents accidental or pasted writes in the dashboard's SQL console even if the caller supplied
    a token with broader permissions. The statement must start with SELECT, WITH, or EXPLAIN, one
    trailing ``;`` is fine, and no write keyword may appear outside quotes and comments.
    """
    tokens = _sql_tokens(sql)
    if tokens is None:
        return False
    # Only one statement, so nothing but comments and whitespace may follow its ``;``.
    statement = tokens[: tokens.index(";")] if ";" in tokens else tokens
    if len(statement) < len(tokens) - 1 or not statement or statement[0] not in _READ_STARTS:
        return False
    return not any(_is_write_keyword(statement, index) for index in range(len(statement)))


def parse_json_payload(text: object) -> dict[str, Any] | None:
    """Return the JSON object stored in *text*, or None if empty/invalid/non-object."""
    try:
        value = json.loads(str(text or ""))
    except ValueError:
        return None
    return cast("dict[str, Any]", value) if isinstance(value, dict) else None


def event_from_ae_row(row: Mapping[str, object], schema: TelemetrySchema) -> dict[str, Any]:
    """Rebuild one event payload from an Analytics Engine row using *schema*."""
    json_copy = parse_json_payload(row.get(f"blob{schema.json_blob}"))
    if json_copy is not None:
        event = dict(json_copy)
    else:
        event = {
            name: str(row[f"blob{index}"])
            for index, name in enumerate(schema.blobs, start=1)
            if row.get(f"blob{index}")
        }
        for index, name in enumerate(schema.doubles, start=1):
            raw_val = float(str(row.get(f"double{index}") or 0))
            event[name] = int(raw_val) if name in schema.int_doubles else raw_val
        event["install_id"] = str(row.get("index1") or "")
        event.setdefault("event", "run")
    event["ts"] = str(row.get("timestamp") or "")
    try:
        weight = float(str(row.get("_sample_interval") or 1))
    except ValueError:
        weight = 1.0
    event["sample_weight"] = max(1.0, weight)
    return event


class TelemetryClient:
    """Read-only Cloudflare D1 and Analytics Engine client for telemetry queries."""

    def __init__(
        self,
        account_id: str,
        api_token: str,
        *,
        database_id: str = "",
        schema: TelemetrySchema | None = None,
    ) -> None:
        """Store Cloudflare credentials and schema layout."""
        self.account_id = account_id
        self.api_token = api_token
        self.database_id = database_id
        self.schema = schema or load_schema()

    def _post(
        self,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
        content: str | None = None,
    ) -> dict[str, Any]:
        """POST one statement to Cloudflare and check HTTP status and API success."""
        url = f"{_API_ROOT}/{self.account_id}/{path}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        if json_body is not None:
            response = httpx2.post(url, headers=headers, json=json_body, timeout=_TIMEOUT_SECONDS)
        else:
            response = httpx2.post(
                url,
                headers=headers,
                content=content or "",
                timeout=_TIMEOUT_SECONDS,
            )
        if response.status_code != httpx2.codes.OK:
            msg = f"Cloudflare API returned {response.status_code}: {response.text[:500]}"
            raise RuntimeError(msg)
        body = cast("dict[str, Any]", response.json())
        if body.get("success") is False:
            msg = f"Cloudflare API reported failure: {body.get('errors', body)}"
            raise RuntimeError(msg)
        return body

    def query_d1(
        self,
        sql: str,
        params: list[str | int] | None = None,
        *,
        read_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Run one statement against D1 and return its rows."""
        if read_only and not is_read_only_sql(sql):
            msg = "Only single read-only SELECT/WITH/EXPLAIN queries are allowed."
            raise ValueError(msg)
        body = self._post(
            f"d1/database/{self.database_id}/query",
            json_body={"sql": sql, "params": params or []},
        )
        results = body.get("result")
        if not isinstance(results, list) or not results:
            return []
        first = results[0]
        if isinstance(first, dict) and first.get("success") is False:
            msg = f"D1 query failed: {first}"
            raise RuntimeError(msg)
        rows: list[dict[str, Any]] = (
            cast("list[dict[str, Any]]", first.get("results", []))
            if isinstance(first, dict)
            else []
        )
        return rows

    def query_ae(self, sql: str, *, read_only: bool = True) -> list[dict[str, Any]]:
        """Run one statement against Analytics Engine and return its rows."""
        if read_only and not is_read_only_sql(sql):
            msg = "Only single read-only SELECT/WITH/EXPLAIN queries are allowed."
            raise ValueError(msg)
        body = self._post("analytics_engine/sql", content=as_json_ae_query(sql))
        return cast("list[dict[str, Any]]", body.get("data", []))

    def fetch_d1(self, days: int) -> list[dict[str, Any]]:
        """Return every D1 event in the last *days* (0 = all time), oldest first."""
        since = ""
        if days > 0:
            since = (
                (datetime.now(tz=UTC) - timedelta(days=days))
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
        after: list[Any] = [since, "0"]
        events: list[dict[str, Any]] = []
        sql = (
            "SELECT id, received_at, payload FROM events WHERE (received_at, id) > (?, ?) "
            "ORDER BY received_at, id LIMIT ?"
        )
        while rows := self.query_d1(sql, [*after, _D1_PAGE_SIZE], read_only=False):
            after = [str(rows[-1]["received_at"]), str(rows[-1]["id"])]
            for row in rows:
                parsed = parse_json_payload(row.get("payload"))
                if parsed is not None:
                    parsed["ts"] = str(row["received_at"])
                    events.append(parsed)
        return events

    def fetch_ae(self, days: int) -> list[dict[str, Any]]:
        """Return every AE event in the last *days* (clamped to AE retention)."""
        span = min(days or AE_RETENTION_DAYS, AE_RETENTION_DAYS)
        sql = (
            f"SELECT {self.schema.ae_columns_sql} FROM {self.schema.dataset} "  # noqa: S608
            f"WHERE timestamp > NOW() - INTERVAL '{int(span)}' DAY FORMAT JSON"
        )
        rows = self.query_ae(sql, read_only=False)
        return [event_from_ae_row(row, self.schema) for row in rows]
