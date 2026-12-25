"""
Deterministic synthetic telemetry generator for ``uv run poe dashboard-demo``.

Populates every schema v3 event kind (``run``, ``session``, ``command``, ``launch``, ``crash``) and
metric group (tokens, retries, vocabulary, pacing, shoots, caption lengths, GUI review modes,
displays, setup, videos) so every chart on the dashboard can be previewed without live Cloudflare
data.
"""

import random
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any


_SWITCH_ODDS: dict[str, tuple[float, float]] = {
    "vocabulary": (0.3, 0.3),
    "vocabulary_strict": (0.12, 0.12),
    "repair_language": (0.2, 0.3),
    "artist": (0.3, 0.3),
    "copyright_notice": (0.25, 0.25),
    "paced": (0.18, 0.2),
    "recursive": (0.6, 1.0),
    "skip_tagged": (0.4, 0.0),
    "cache": (0.35, 1.0),
    "autosave": (0.0, 0.35),
    "dry_run": (0.1, 0.0),
    "hint": (0.08, 0.0),
}

_POOLS: dict[str, list[Any]] = {
    "endpoint": ["localhost"] * 6 + ["lan", "lan", "api.openai.com", "public"],
    "sidecar_mode": ["all", "all", "raw", "none", "both"],
    "jpeg_dimensions": [640, 640, 640, 896, 1024],
    "temperature": [0.2, 0.2, 0.2, 0.4],
    "duty": [100, 100, 100, 50],
    "workers": [1, 1, 2, 4],
}

_DEFAULTS: dict[str, Any] = {
    "endpoint": "localhost",
    "sidecar_mode": "all",
    "jpeg_dimensions": 640,
    "temperature": 0.2,
    "duty": 100,
    "workers": 1,
}

_HARDWARE: tuple[tuple[str, str, str, int, int], ...] = (
    ("arm64", "Apple M3 Pro", "Apple M3 Pro", 12, 36),
    ("arm64", "Apple M1", "Apple M1", 8, 16),
    ("x86_64", "AMD Ryzen 9 7950X", "NVIDIA GeForce RTX 4070", 32, 64),
    ("x86_64", "Intel Core i7-12700H", "Intel Iris Xe", 20, 32),
)

_MODELS = ("qwen/qwen3-vl-30b", "gemma-3-27b", "llava:13b", "gpt-4o-mini")
_FEATURES = (
    "viewer",
    "grid",
    "search",
    "select",
    "copyright",
    "pacing",
    "export_csv",
    "undo",
    "watch_start",
    "keyword_changes",
    "harmonize_now",
    "build_vocabulary",
)
_COMMANDS = ("doctor", "show", "set", "undo", "vocabulary")
_CRASHES = (
    ("KeyError", "main:tag:1204>pipeline:run_batch:714>metadata:read_existing:88"),
    ("OSError", "main:tag:1204>pipeline:run_batch:714>image_io:load_preview:57"),
)
_NO_START = {"outcome": "setup-failed", "error_kind": "ProviderError", "success_count": 0}
_VIDEO_RUNS = 0.25
_NO_VIDEO_EXTRA = 0.2
_GUI_INSTALLS = 0.55
_GUI_SHARE = 0.7
_SAVE_LATER = 0.6
_NOT_A_MODEL_CALL = {
    "photo_seconds_median": 0.0,
    "photo_seconds_p90": 0.0,
    "inference_seconds": 0.0,
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
    "inference_calls": 0,
}


def _demo_envelope(
    rng: random.Random,
    install: dict[str, Any],
    ts: datetime,
    interface: str,
    event: str,
) -> dict[str, Any]:
    """Build the common envelope fields of one synthetic beacon."""
    arch, cpu, gpu, cpu_count, memory_gb = _HARDWARE[install["hardware"]]
    return {
        "ts": ts.isoformat(),
        "schema_version": 3,
        "event": event,
        "install_id": install["install_id"],
        "session_id": f"s-{rng.getrandbits(32):08x}",
        "app_version": rng.choice(["0.9.0", "0.10.0", "0.10.0"]),
        "interface": interface,
        "command": "gui" if interface == "gui" else "tag",
        "consent": rng.choice(["default"] * 12 + ["env-opt-in", "gui-opt-in"]),
        "arch": arch,
        "os": install["os"],
        "os_release": "24.3.0" if install["os"] == "Darwin" else "6.8.0",
        "python_version": "3.15.3",
        "cpu": cpu,
        "gpu": gpu,
        "cpu_count": cpu_count,
        "memory_gb": memory_gb,
        "install_method": install["method"],
        "installer": "uv" if install["method"] in {"uv-tool", "editable"} else "pip",
        "system_locale": install["locale"],
        "utc_offset_minutes": install["utc_offset"],
        "local_hour": rng.choice([9, 10, 14, 20, 21, 22, 23, 1, 2]),
        "local_weekday": rng.randrange(7),
        "ci": False,
        "terminal": interface == "cli",
    }


def _demo_settings(rng: random.Random, interface: str) -> dict[str, Any]:
    """Build synthetic settings for one run or session."""
    gui = interface == "gui"
    settings = {name: rng.choice(pool) for name, pool in _POOLS.items()}
    return settings | {name: rng.random() < odds[gui] for name, odds in _SWITCH_ODDS.items()}


def _demo_run(  # noqa: PLR0913 - synthetic builder for demo beacons
    rng: random.Random,
    base: dict[str, Any],
    settings: dict[str, Any],
    *,
    job: str,
    trigger: str,
    size: int,
) -> dict[str, Any]:
    """Build one synthetic run beacon with realistic tokens, retries, vocabulary, and pacing."""
    initial_failures = min(size, rng.choice([0, 0, 0, 1, 2, 3]))
    retry_successes = rng.randrange(initial_failures + 1) if initial_failures else 0
    failed = initial_failures - retry_successes
    cache_hits = rng.randrange(max(1, size // 3))
    inferred = max(0, size - cache_hits)
    seconds = rng.uniform(2.0, 9.0)
    input_tokens = inferred * rng.randrange(750, 1200)
    output_tokens = inferred * rng.randrange(140, 320)
    changed = [name for name, value in settings.items() if value != _DEFAULTS.get(name, False)]
    rests_taken = rng.choice([0, 1, 2, 4]) if settings["paced"] else 0
    rested_seconds = rests_taken * rng.uniform(45.0, 180.0)
    return base | {
        "event": "run",
        "job": job,
        "trigger": trigger,
        "outcome": "partial" if failed else "ok",
        "provider": "openai" if settings["endpoint"] == "api.openai.com" else "lmstudio",
        "model": rng.choice(_MODELS),
        "batch_size": size,
        "duration_seconds": size * seconds * rng.uniform(1.0, 1.4) + rested_seconds,
        "output_language": rng.choice(["English"] * 5 + ["German", "Brazilian Portuguese"]),
        "ui_language": rng.choice(["en", "en", "pt_BR"]),
        "file_types": rng.choice(["cr3,jpg", "jpg", "nef", "arw,jpg", "dng"]),
        "success_count": size - failed,
        "failure_count": failed,
        "initial_failures": initial_failures,
        "retry_successes": retry_successes,
        "failure_kinds": f"timeout:{failed}" if failed else "",
        "failure_types": f"ReadTimeout:{failed}" if failed else "",
        "cache_hits": cache_hits,
        "workers": settings["workers"] if base["interface"] == "cli" else 1,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "inference_calls": inferred + retry_successes,
        "inference_seconds": inferred * seconds,
        "dry_run": int(settings["dry_run"]),
        "flagged": rng.choice([0, 0, 0, 1]),
        "language_repairs": rng.choice([0, 1]) * int(settings["repair_language"]),
        "vocabulary_mapped": rng.randrange(size * 3) if settings["vocabulary"] else 0,
        "vocabulary_dropped": rng.randrange(12) if settings["vocabulary_strict"] else 0,
        "rested_seconds": rested_seconds,
        "rests_taken": rests_taken,
        "shoots": rng.choice([0, 2, 4, 7]) if base["interface"] == "cli" else 0,
        "photo_seconds_median": seconds,
        "photo_seconds_p90": seconds * rng.uniform(1.3, 1.9),
        "keywords_mean": rng.uniform(12.0, 24.0),
        "title_chars_mean": rng.uniform(28.0, 56.0),
        "description_chars_mean": rng.uniform(110.0, 230.0),
        "power": rng.choice(["ac", "ac", "battery", "none"]),
        "battery_percent": rng.choice([100, 82, 54, -1]),
        "settings": settings,
        "setup": {
            "config_file": rng.choice(["none", "user", "user", "env"]),
            "config_keys": rng.choice(["", "provider.model_name", "output.sidecar_mode"]),
            "unknown_config_keys": rng.choice([0, 0, 0, 1]),
            "cli_flags": rng.choice(["--input", "--input,--recursive", "--dry-run,--input"]),
            "env_vars": rng.choice(
                ["", "OPENAI_API_KEY", "PHOTO_TAGGER_MODEL,PHOTO_TAGGER_RETRIES"],
            ),
            "changed": ",".join(sorted(changed)),
        },
    }


def _demo_video(rng: random.Random) -> dict[str, Any]:
    """Build the video group of one CLI run, on a machine with or without the video extra."""
    count = rng.randrange(1, 12)
    if rng.random() < _NO_VIDEO_EXTRA:
        return {"videos": 0, "tagged": 0, "failed": 0, "without_extra": count}
    failed = rng.choice([0, 0, 0, 1])
    return {
        "videos": count,
        "tagged": count - failed,
        "failed": failed,
        "live_photos_skipped": rng.choice([0, 0, 5, 40]),
        "without_extra": 0,
        "duration": rng.choice(["<10s", "10s-1m", "10s-1m", "1-5m", "5-30m"]),
        "decode": rng.choice(["<1s", "1-5s", "1-5s", "5-20s"]),
    }


def _cli_events(rng: random.Random, install: dict[str, Any], ts: datetime) -> list[dict[str, Any]]:
    base = _demo_envelope(rng, install, ts, "cli", "run")
    kind = rng.choices(("tag", "command", "crash", "no-start"), weights=(76, 18, 3, 3))[0]
    if kind == "command":
        return [
            base
            | {
                "event": "command",
                "command": rng.choice(_COMMANDS),
                "outcome": "ok",
                "exit_code": 0,
                "duration_seconds": rng.uniform(0.5, 4.0),
            },
        ]
    if kind == "crash":
        exception, frames = rng.choice(_CRASHES)
        location = frames.rsplit(">", 1)[-1]
        return [
            base
            | {
                "event": "crash",
                "exception_type": exception,
                "exception_module": "builtins",
                "exception_chain": exception,
                "crash_location": location,
                "crash_frames": frames,
                "crash_stack": "cyclopts.core:__call__:1320>"
                + ">".join(f"photo_tagger.{frame}" for frame in frames.split(">")),
                "libraries": "openai=2.1.0,pydantic=2.13.5,pydantic-ai-slim=2.46.0",
            },
        ]
    run = _demo_run(
        rng,
        base,
        _demo_settings(rng, "cli"),
        job="tag",
        trigger="",
        size=rng.randrange(1, 400),
    )
    if rng.random() < _VIDEO_RUNS:
        run["video"] = _demo_video(rng)
    return [run | _NO_START if kind == "no-start" else run]


def _gui_events(rng: random.Random, install: dict[str, Any], ts: datetime) -> list[dict[str, Any]]:
    base = _demo_envelope(rng, install, ts, "gui", "session")
    settings = _demo_settings(rng, "gui")
    display = {
        "qt_version": "6.10.0",
        "pyside_version": "6.10.0",
        "screen": install["screen"],
        "screens": install["screens"],
        "color_scheme": install["scheme"],
        "window": rng.choice(["1180x760", "1440x900", "maximized"]),
    }
    launch = base | {
        "event": "launch",
        "startup_seconds": rng.uniform(0.6, 2.4),
        "display": display,
        "settings": settings,
    }
    runs: list[dict[str, Any]] = []
    for _ in range(rng.choice([0, 1, 1, 2, 3])):
        size = rng.randrange(1, 300)
        trigger = rng.choice(["batch", "batch", "batch", "single", "hint", "retry", "watch"])
        chained = settings["autosave"] or trigger == "watch"
        run = _demo_run(rng, base, settings, job="generate", trigger=trigger, size=size)
        mixed_pass = int(run["flagged"])
        run["gui"] = {
            "use_cache": True,
            "autosave": chained,
            "saved": size if chained else 0,
            "save_failures": 0,
            "hinted": size if trigger == "hint" else rng.choice([0, 0, 1]),
            "retry_pass": int(run["initial_failures"]),
            "retry_pass_recovered": int(run["retry_successes"]),
            "mixed_pass": mixed_pass,
            "mixed_pass_fixed": rng.randrange(mixed_pass + 1) if mixed_pass else 0,
            "harmonized": rng.choice([0, 0, 5, 18]),
            "regenerated_flagged": rng.choice([0, 0, 1]),
        }
        runs.append(run)
    saves = [
        _demo_run(rng, base, settings, job="save", trigger="batch", size=int(run["batch_size"]))
        | _NOT_A_MODEL_CALL
        for run in runs
        if not run["gui"]["autosave"] and rng.random() < _SAVE_LATER
    ]
    busy = sum(float(run["duration_seconds"]) for run in [*runs, *saves])
    length = busy + rng.uniform(60, 12 * 3600)
    unattended = busy * rng.uniform(0.5, 1.0)
    in_use = min(length - busy, rng.uniform(30, 1800))
    generated = sum(int(run["batch_size"]) for run in runs)
    edited = rng.randrange(20)
    unsaved = rng.choice([0, 0, 0, 3, 12])
    session = base | {
        "session_seconds": length,
        "busy_seconds": busy,
        "engaged_seconds": busy - unattended + in_use,
        "idle_seconds": length - busy - in_use,
        "unattended_seconds": unattended,
        "runs": len(runs),
        "save_runs": len(saves),
        "single_saves": rng.choice([0, 0, 3, 12]),
        "first_run_seconds": rng.uniform(20, 600) if runs else -1.0,
        "photos_added": generated + rng.randrange(0, 20),
        "photos_generated": generated,
        "photos_saved": max(0, generated - unsaved),
        "photos_unsaved": unsaved,
        "closed_with_unsaved": unsaved > 0,
        "view_mode": rng.choice(["tree", "tree", "list"]),
        "features": {name: rng.choice([0, 0, 1, 2, 5]) for name in _FEATURES},
        "review": {
            "saved": edited + 20,
            "edited": edited,
            "edited_title": edited // 2,
            "edited_description": edited // 3,
            "edited_keywords": edited,
            "keywords_added": edited * 2,
            "keywords_removed": edited * 3,
            "hinted": rng.choice([0, 1]),
            "flagged": rng.choice([0, 0, 1]),
            "manual_only": rng.choice([0, 0, 2]),
            "copyright_only": rng.choice([0, 0, 4]),
            "review_seconds_median": rng.uniform(20, 36000),
            "review_seconds_max": rng.uniform(120, 50000),
        },
        "display": display,
        "settings": settings,
    }
    return [launch, *runs, *saves, session]


def demo_events(days: int) -> list[dict[str, Any]]:
    """Generate five months of deterministic synthetic events, filtered to the last *days*."""
    rng = random.Random(7)  # noqa: S311 - deterministic synthetic demo data, not cryptography.
    now = datetime.now(tz=UTC)
    installs: list[dict[str, Any]] = [
        {
            "install_id": str(uuid.UUID(int=rng.getrandbits(128), version=4)),
            "os": rng.choice(["Darwin", "Darwin", "Linux", "Windows"]),
            "hardware": rng.randrange(len(_HARDWARE)),
            "locale": rng.choice(["en_US", "de_DE", "pt_BR", "en_GB", "fr_FR"]),
            "utc_offset": rng.choice([-300, 0, 60, 120, -180]),
            "gui": rng.random() < _GUI_INSTALLS,
            "method": rng.choice(["uv-tool", "uv-tool", "pipx", "conda", "app", "venv"]),
            "screen": rng.choice(["1512x982@2", "1920x1080@1", "2560x1440@1", "1440x900@2"]),
            "screens": rng.choice([1, 1, 2]),
            "scheme": rng.choice(["dark", "dark", "light"]),
            "age": rng.uniform(0, 150),
            "activity": rng.choice([1, 2, 3, 8, 20]),
        }
        for _ in range(45)
    ]
    installs[0] |= {"method": "editable", "activity": 40}
    events: list[dict[str, Any]] = []
    for install in installs:
        for _ in range(install["activity"]):
            ts = now - timedelta(days=rng.uniform(0, install["age"]), hours=rng.uniform(0, 24))
            gui = install["gui"] and rng.random() < _GUI_SHARE
            events += _gui_events(rng, install, ts) if gui else _cli_events(rng, install, ts)
    cutoff = (now - timedelta(days=days)).isoformat()
    return [event for event in events if not days or event["ts"] >= cutoff]
