"""
Pure-Python telemetry transformations and metric summaries for the dashboard.

Kept free of marimo, altair, and pandas so the project test suite can unit-test every aggregation
rule directly: unweighted distinct-install counts, empty ``install_id`` filtering, ``sample_weight``
clamping, token throughput, retry recovery, vocabulary/pacing impact, and output sizing.
"""

import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any
lazy from collections.abc import Iterable, Mapping, Sequence


SCHEMA_V3 = 3

# Every dotted text column exposed by normalized events.
TEXT_COLUMNS: tuple[str, ...] = (
    "event",
    "install_id",
    "session_id",
    "interface",
    "command",
    "job",
    "trigger",
    "outcome",
    "error_kind",
    "consent",
    "app_version",
    "os_release",
    "python_version",
    "provider",
    "model",
    "arch",
    "os",
    "cpu",
    "gpu",
    "install_method",
    "installer",
    "system_locale",
    "output_language",
    "ui_language",
    "file_types",
    "failure_kinds",
    "failure_types",
    "exception_type",
    "exception_module",
    "exception_chain",
    "crash_location",
    "crash_frames",
    "crash_stack",
    "libraries",
    "power",
    "view_mode",
    "setup.config_file",
    "setup.config_keys",
    "setup.cli_flags",
    "setup.env_vars",
    "setup.changed",
    "display.qt_version",
    "display.pyside_version",
    "display.screen",
    "display.color_scheme",
    "display.window",
    "video.duration",
    "video.decode",
)

# Every dotted numeric column exposed by normalized events (including rich v3 metrics).
NUMERIC_COLUMNS: tuple[str, ...] = (
    "sample_weight",
    "schema_version",
    "uptime_seconds",
    "batch_size",
    "duration_seconds",
    "success_count",
    "failure_count",
    "initial_failures",
    "cache_hits",
    "retry_successes",
    "workers",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "inference_calls",
    "inference_seconds",
    "dry_run",
    "cpu_count",
    "memory_gb",
    "battery_percent",
    "ci",
    "terminal",
    "flagged",
    "language_repairs",
    "vocabulary_mapped",
    "vocabulary_dropped",
    "rested_seconds",
    "rests_taken",
    "shoots",
    "photo_seconds_median",
    "photo_seconds_p90",
    "keywords_mean",
    "title_chars_mean",
    "description_chars_mean",
    "local_hour",
    "local_weekday",
    "utc_offset_minutes",
    "session_seconds",
    "busy_seconds",
    "engaged_seconds",
    "idle_seconds",
    "unattended_seconds",
    "runs",
    "save_runs",
    "single_saves",
    "first_run_seconds",
    "photos_added",
    "photos_generated",
    "photos_saved",
    "photos_unsaved",
    "closed_with_unsaved",
    "startup_seconds",
    "exit_code",
    "setup.unknown_config_keys",
    "display.screens",
    "gui.use_cache",
    "gui.autosave",
    "gui.hinted",
    "gui.regenerated_flagged",
    "gui.retry_pass",
    "gui.retry_pass_recovered",
    "gui.mixed_pass",
    "gui.mixed_pass_fixed",
    "gui.harmonized",
    "gui.saved",
    "gui.save_failures",
    "gui.generate_seconds",
    "gui.save_seconds",
    "gui.attended_seconds",
    "review.saved",
    "review.edited",
    "review.edited_title",
    "review.edited_description",
    "review.edited_keywords",
    "review.keywords_added",
    "review.keywords_removed",
    "review.hinted",
    "review.flagged",
    "review.from_cache",
    "review.manual_only",
    "review.copyright_only",
    "review.review_seconds_median",
    "review.review_seconds_max",
    "video.videos",
    "video.tagged",
    "video.failed",
    "video.live_photos_skipped",
    "video.without_extra",
)

# The ones that may be below zero: -1 is a machine with no battery, or a window closed before its
# first run. In any other, less than nothing is a made-up count, and it would take from the total of
# the honest rows.
_SIGNED_COLUMNS = frozenset(
    {"battery_percent", "exit_code", "first_run_seconds", "utc_offset_minutes"},
)


def _flatten(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one level of nested dicts into dotted keys (``settings.endpoint``)."""
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            for inner_key, inner_val in value.items():
                out[f"{key}.{inner_key}"] = inner_val
        else:
            out[key] = value
    return out


def _as_float(value: object) -> float | None:
    """Coerce *value* to a finite float, or None when absent or invalid."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float):
        num = float(value)
        return num if math.isfinite(num) else None
    try:
        num = float(str(value))
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def clamp_weight(value: object) -> float:
    """Return a safe sample weight >= 1.0 (never NaN, negative, or sub-unit)."""
    parsed = _as_float(value)
    if parsed is None or parsed < 1.0:
        return 1.0
    return parsed


def parse_timestamp(value: object) -> datetime | None:
    """Parse an ISO-8601 or AE SQL timestamp string as UTC."""
    text = str(value or "").strip()
    if not text:
        return None
    normalized = text.replace(" ", "T")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _bound_review(flat: dict[str, Any]) -> None:
    """
    Hold the review counts of one row to the photos it says were saved, and edited.

    Anyone can post a beacon, and one row with more photos of a kind than photos would turn the edit
    rate of every honest session negative, or push it above 100%.
    """
    left = flat["review.saved"] = flat["review.saved"] or 0.0
    for name in ("review.copyright_only", "review.manual_only"):
        flat[name] = min(flat[name] or 0.0, left)
        left -= flat[name]
    edited = flat["review.edited"] = min(flat["review.edited"] or 0.0, left)
    for name in ("review.edited_title", "review.edited_description", "review.edited_keywords"):
        flat[name] = min(flat[name] or 0.0, edited)


def normalize_event(payload: Mapping[str, Any]) -> dict[str, Any]:
    """
    Normalize one raw event payload into flat dotted keys with safe types and legacy fixes.

    - Clamps ``weight`` to ``>= 1.0`` (an untrusted or missing ``sample_weight`` becomes 1.0).
    - Reads a count below zero as 0.
    - Holds the review counts to the number of saved photos.
    - Normalizes v1 empty ``event`` to ``"run"``.
    - Converts pre-v3 GUI ``"run"`` rows (which timed the whole window) into ``"session"`` rows.
    - Fills missing pre-v3 CLI ``command`` with ``"tag"``.
    """
    flat = _flatten(payload)
    for col in TEXT_COLUMNS:
        raw = flat.get(col)
        flat[col] = "" if raw is None else str(raw)
    for col in NUMERIC_COLUMNS:
        value = _as_float(flat.get(col))
        flat[col] = value if value is None or col in _SIGNED_COLUMNS else max(0.0, value)
    # The names of the features are the client's, so no list has them. One count that is text would
    # stop the chart that compares them all with zero.
    for col in [name for name in flat if name.startswith("features.")]:
        flat[col] = _as_float(flat[col])
    _bound_review(flat)
    flat["weight"] = clamp_weight(flat.get("sample_weight"))
    if not flat["event"]:
        flat["event"] = "run"
    schema = flat["schema_version"] or 0.0
    if schema < SCHEMA_V3 and flat["interface"] == "gui" and flat["event"] == "run":
        flat["event"] = "session"
        flat["session_seconds"] = flat["duration_seconds"]
        flat["photos_generated"] = flat["batch_size"]
        flat["command"] = "gui"
    if flat["event"] == "run" and not flat["command"]:
        flat["command"] = "tag"
    flat["ts_dt"] = parse_timestamp(flat.get("ts"))
    return flat


def active_install_count(events: Iterable[Mapping[str, Any]]) -> int:
    """Count distinct non-empty ``install_id`` values (blank ids are never counted as installs)."""
    return len({str(ev.get("install_id") or "") for ev in events if ev.get("install_id")})


# Facts where zero means "not measured", not a real reading. A setting or a UTC offset of zero is a
# value like any other, and False (an int too) is a setting turned off.
_POSITIVE_FIELDS = frozenset({"memory_gb", "cpu_count", "display.screens"})


def latest_per_install(
    events: Iterable[Mapping[str, Any]],
    *,
    require_field: str | None = None,
) -> list[dict[str, Any]]:
    """
    Return the latest event per non-empty ``install_id``.

    When *require_field* is given, only events with a value for that field compete (non-empty, and
    above zero for a measured number), so an install whose latest event is a command without
    ``display.screen`` still contributes its latest GUI screen reading.
    """
    chosen: dict[str, tuple[datetime, dict[str, Any]]] = {}
    epoch = datetime.fromtimestamp(0, tz=UTC)
    for raw in events:
        install = str(raw.get("install_id") or "")
        if not install:
            continue
        if require_field is not None:
            val = raw.get(require_field)
            # NaN is how pandas fills a column an older schema did not send: no value, not one.
            if (
                val is None
                or val == ""
                or (isinstance(val, float) and math.isnan(val))
                or (require_field in _POSITIVE_FIELDS and isinstance(val, int | float) and val <= 0)
            ):
                continue
        ts = (
            raw.get("ts_dt")
            if isinstance(raw.get("ts_dt"), datetime)
            else parse_timestamp(raw.get("ts"))
        )
        stamp = ts or epoch
        prev = chosen.get(install)
        if prev is None or stamp >= prev[0]:
            chosen[install] = (stamp, dict(raw))
    return [pair[1] for pair in chosen.values()]


def distinct_install_counts(
    events: Iterable[Mapping[str, Any]],
    field: str,
    *,
    top: int | None = None,
) -> list[dict[str, Any]]:
    """
    Count distinct non-empty installs per latest value of *field* (unweighted!).

    Every distinct install counts as exactly 1 regardless of its latest event's ``sample_weight``,
    fixing the bias where sampled rows inflated distinct install charts.
    """
    latest = latest_per_install(events, require_field=field)
    if not latest:
        return []
    buckets: dict[Any, int] = defaultdict(int)
    for ev in latest:
        buckets[ev[field]] += 1
    total_installs = sum(buckets.values())
    rows = [
        {
            field: value,
            "installs": count,
            "share": count / total_installs if total_installs else 0.0,
            "label": f"{count:,d} ({count / total_installs:.0%})" if total_installs else "0",
        }
        for value, count in sorted(buckets.items(), key=lambda pair: (-pair[1], str(pair[0])))
    ]
    return rows[:top] if top else rows


def weighted_sum(events: Iterable[Mapping[str, Any]], field: str | None = None) -> float:
    """Return weighted event count (when *field* is None) or weighted sum of *field*."""
    total = 0.0
    for ev in events:
        weight = clamp_weight(ev.get("weight", ev.get("sample_weight")))
        if field is None:
            total += weight
        else:
            val = _as_float(ev.get(field))
            if val is not None:
                total += val * weight
    return total


def weighted_quantile(
    events: Iterable[Mapping[str, Any]],
    field: str,
    q: float = 0.5,
    *,
    positive_only: bool = False,
) -> float:
    """Return the weighted *q* quantile of *field*, or NaN when no valid values exist."""
    pairs: list[tuple[float, float]] = []
    for ev in events:
        val = _as_float(ev.get(field))
        if val is None or (positive_only and val <= 0):
            continue
        pairs.append((val, clamp_weight(ev.get("weight", ev.get("sample_weight")))))
    if not pairs:
        return float("nan")
    pairs.sort(key=lambda item: item[0])
    target = q * sum(weight for _, weight in pairs)
    cumulative = 0.0
    for val, weight in pairs:
        cumulative += weight
        if cumulative >= target:
            return val
    return pairs[-1][0]


def ratio(numerator: float, denominator: float) -> float:
    """Divide safely, returning NaN when *denominator* is zero."""
    return numerator / denominator if denominator else float("nan")


def version_key(text: str) -> tuple[int, ...]:
    """Return a numeric sort key so '0.10.2' orders above '0.9.0'."""
    return tuple(int(part) for part in re.findall(r"\d+", str(text))[:4]) or (0,)


def worked_runs(runs: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """
    Return the runs that had photos to work on and started.

    A nightly job that finds nothing new sends a run of 0 photos and 0.0 s each time, which would
    pull a median down to zero.
    """
    return [
        run
        for run in runs
        if (_as_float(run.get("batch_size")) or 0.0) > 0 and run.get("outcome") != "setup-failed"
    ]


def _photos_tried(run: Mapping[str, Any]) -> float:
    """
    Return how many photos *run* spent work on.

    The batch size of a stopped run holds photos it never reached. Up to 0.12.0 its failures held
    them too, so only the photos it finished count. The cache can have answered more than those: the
    answer comes before the write, and a photo removed from the window does not count as finished.
    """
    stopped = run.get("outcome") in {"interrupted", "cancelled"}
    tried = _as_float(run.get("success_count" if stopped else "batch_size")) or 0.0
    return max(tried, _as_float(run.get("cache_hits")) or 0.0)


def cache_hit_rate(runs: Iterable[Mapping[str, Any]]) -> float:
    """Return the share of the photos tried in *runs* that the cache answered."""
    hits = photos = 0.0
    for run in runs:
        weight = clamp_weight(run.get("weight", run.get("sample_weight")))
        hits += (_as_float(run.get("cache_hits")) or 0.0) * weight
        photos += _photos_tried(run) * weight
    return ratio(hits, photos)


def token_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize token volume, input/output split, throughput, and inference calls across *runs*."""
    input_tokens = weighted_sum(runs, "input_tokens")
    output_tokens = weighted_sum(runs, "output_tokens")
    total_tokens = weighted_sum(runs, "total_tokens")
    calls = weighted_sum(runs, "inference_calls")
    inf_seconds = weighted_sum(runs, "inference_seconds")
    inferred_photos = sum(
        (_photos_tried(r) - (_as_float(r.get("cache_hits")) or 0.0))
        * clamp_weight(r.get("weight", r.get("sample_weight")))
        for r in runs
        if (_as_float(r.get("total_tokens")) or 0.0) > 0
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "inference_calls": calls,
        "tokens_per_photo": ratio(total_tokens, inferred_photos),
        "tokens_per_second": ratio(total_tokens, inf_seconds),
        "output_share": ratio(output_tokens, input_tokens + output_tokens),
    }


def retry_and_recovery_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize initial failures, automatic retry recoveries, and mixed-script pass fixes."""
    # A run stopped by Ctrl-C had no full retry pass, and up to 0.12.0 it sent the photos it never
    # reached as failures.
    runs = [run for run in runs if run.get("outcome") != "interrupted"]
    initial_failures = weighted_sum(runs, "initial_failures")
    retry_successes = weighted_sum(runs, "retry_successes")
    final_failures = weighted_sum(runs, "failure_count")
    gui_retry_pass = weighted_sum(runs, "gui.retry_pass")
    gui_retry_recovered = weighted_sum(runs, "gui.retry_pass_recovered")
    gui_mixed_pass = weighted_sum(runs, "gui.mixed_pass")
    gui_mixed_fixed = weighted_sum(runs, "gui.mixed_pass_fixed")
    return {
        "initial_failures": initial_failures,
        "retry_successes": retry_successes,
        "final_failures": final_failures,
        "recovery_rate": ratio(retry_successes, initial_failures),
        "gui_retry_pass": gui_retry_pass,
        "gui_retry_recovered": gui_retry_recovered,
        "gui_mixed_pass": gui_mixed_pass,
        "gui_mixed_fixed": gui_mixed_fixed,
        "mixed_fix_rate": ratio(gui_mixed_fixed, gui_mixed_pass),
    }


def vocabulary_and_pacing_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize controlled vocabulary usage, shoot harmonization, and pacing rests."""
    total_runs = weighted_sum(runs)
    vocab_runs = weighted_sum([r for r in runs if _as_float(r.get("settings.vocabulary")) == 1.0])
    paced_runs = weighted_sum([r for r in runs if _as_float(r.get("settings.paced")) == 1.0])
    return {
        "vocabulary_mapped": weighted_sum(runs, "vocabulary_mapped"),
        "vocabulary_dropped": weighted_sum(runs, "vocabulary_dropped"),
        "vocabulary_run_share": ratio(vocab_runs, total_runs),
        "cli_shoots": weighted_sum(runs, "shoots"),
        "gui_harmonized": weighted_sum(runs, "gui.harmonized"),
        "rests_taken": weighted_sum(runs, "rests_taken"),
        "rested_seconds": weighted_sum(runs, "rested_seconds"),
        "paced_run_share": ratio(paced_runs, total_runs),
    }


def video_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize how many runs hold videos, and how many of the videos failed or were left out."""
    # A stopped run holds videos it never reached, and up to 0.12.0 it sent them as failures.
    runs = [run for run in runs if run.get("outcome") != "interrupted"]
    videos = weighted_sum(runs, "video.videos")
    failed = weighted_sum(runs, "video.failed")
    without_extra = weighted_sum(runs, "video.without_extra")
    with_videos = [run for run in runs if (_as_float(run.get("video.videos")) or 0.0) > 0]
    return {
        "videos": videos,
        "tagged": weighted_sum(runs, "video.tagged"),
        "failed": failed,
        "without_extra": without_extra,
        "live_photos_skipped": weighted_sum(runs, "video.live_photos_skipped"),
        "run_share": ratio(weighted_sum(with_videos), weighted_sum(runs)),
        "failed_share": ratio(failed, videos),
        "without_extra_share": ratio(without_extra, videos + without_extra),
    }


def review_summary(sessions: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """
    Summarize how proposals were edited before a save, and the saves that had no proposal.

    ``review.saved`` counts every saved photo, also one that only got a copyright stamp or was typed
    by hand. Nothing was proposed for those, so an edit rate must not divide by them.
    """
    saved = weighted_sum(sessions, "review.saved")
    manual_only = weighted_sum(sessions, "review.manual_only")
    copyright_only = weighted_sum(sessions, "review.copyright_only")
    proposals_saved = saved - manual_only - copyright_only
    edited = {
        name: weighted_sum(sessions, f"review.{name}")
        for name in ("edited", "edited_title", "edited_description", "edited_keywords")
    }
    return {
        "proposals_saved": proposals_saved,
        **edited,
        **{f"{name}_share": ratio(count, proposals_saved) for name, count in edited.items()},
        "no_proposal_share": ratio(manual_only + copyright_only, saved),
        "manual_only_share": ratio(manual_only, saved),
        "copyright_only_share": ratio(copyright_only, saved),
    }


def output_quality_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize p50/p90 photo latency and generated keyword/title/description lengths."""
    return {
        "photo_seconds_p50": weighted_quantile(
            runs,
            "photo_seconds_median",
            0.5,
            positive_only=True,
        ),
        "photo_seconds_p90": weighted_quantile(runs, "photo_seconds_p90", 0.5, positive_only=True),
        "keywords_mean": weighted_quantile(runs, "keywords_mean", 0.5, positive_only=True),
        "title_chars_mean": weighted_quantile(runs, "title_chars_mean", 0.5, positive_only=True),
        "description_chars_mean": weighted_quantile(
            runs,
            "description_chars_mean",
            0.5,
            positive_only=True,
        ),
    }
