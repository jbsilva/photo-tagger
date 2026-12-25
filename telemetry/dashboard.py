# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "altair>=6.2.2",
#     "httpx2>=2.10",
#     "marimo>=0.23",
#     "pandas>=2.3.3",
# ]
# ///
# mypy: ignore-errors
# The dependencies above live only in marimo's --sandbox venv, never in the project venv, so no type
# checker can resolve them here ([tool.ty.src] leaves this file out). The floor is Altair 6 because
# 5.x failed to import on Python 3.14.
"""
Marimo dashboard over the photo-tagger telemetry events.

Reads the D1 table when CLOUDFLARE_D1_DATABASE_ID is set (every event since the collector started),
else Analytics Engine (the last three months). Data access, schema normalization, metric
aggregations, and synthetic demo generation live in sibling modules (``client.py``,
``transforms.py``, ``demo.py``) so they are unit-tested without marimo or pandas. Nothing here can
write: the SQL console enforces read-only queries and prefers ``CLOUDFLARE_TELEMETRY_READ_TOKEN``.

Run it (read-only app view, dependencies resolved into an isolated venv):

    uv run poe dashboard

or open it as an editable notebook with ``uv run poe dashboard-edit``. Use
``uv run poe dashboard-demo`` to preview every view on synthetic events.
"""

import marimo


__generated_with = "0.23.13"
app = marimo.App(width="full", app_title="photo-tagger telemetry")


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

    import altair as alt
    import client as telemetry_client
    import demo as telemetry_demo
    import marimo as mo
    import pandas as pd
    import transforms as telemetry_transforms

    return (
        Path,
        alt,
        mo,
        os,
        pd,
        telemetry_client,
        telemetry_demo,
        telemetry_transforms,
    )


@app.cell
def _(mo):
    _dark = mo.app_meta().theme == "dark"
    COLORS = {
        "hue": "#3987e5" if _dark else "#2a78d6",
        "slot2": "#d95926" if _dark else "#eb6834",
        "slot3": "#199e70" if _dark else "#1baf7a",
        "critical": "#d03b3b",
        "good": "#0ca30c",
        "rest": "#383835" if _dark else "#e1e0d9",
        "surface": "#1a1a19" if _dark else "#fcfcfb",
        "grid": "#2c2c2a" if _dark else "#e1e0d9",
        "baseline": "#383835" if _dark else "#c3c2b7",
        "ink": "#ffffff" if _dark else "#0b0b0b",
        "ink2": "#c3c2b7" if _dark else "#52514e",
        "muted": "#898781",
        "seq_low": "#184f95" if _dark else "#cde2fb",
        "seq_high": "#cde2fb" if _dark else "#104281",
    }
    return (COLORS,)


@app.cell
def _(mo, os, telemetry_client):
    cfg = telemetry_client.resolve_dashboard_config(os.environ)
    source = cfg.source
    mo.stop(
        not source,
        mo.md(
            """
            **Credentials missing.** The dashboard reads telemetry through the Cloudflare API:

            1. `CLOUDFLARE_ACCOUNT_ID`: your Cloudflare account id.
            2. `CLOUDFLARE_TELEMETRY_READ_TOKEN` (preferred, read-only) or `CLOUDFLARE_API_TOKEN`
               with **Account Analytics: Read** and **D1: Read**.
            3. `CLOUDFLARE_D1_DATABASE_ID` (optional): reads every event from D1 instead of AE's
               90-day window.

            Export them and restart, or preview on synthetic data with `uv run poe dashboard-demo`.
            """,
        ).callout(kind="warn"),
    )
    cf = (
        telemetry_client.TelemetryClient(
            cfg.account_id,
            cfg.api_token,
            database_id=cfg.database_id,
        )
        if source in {"d1", "ae"}
        else None
    )
    return cf, source


@app.cell
def _(mo, source):
    _where = {
        "d1": "the **D1** table (full history)",
        "ae": "**Analytics Engine** (90-day window; set `CLOUDFLARE_D1_DATABASE_ID` for full D1)",
        "demo": "**synthetic demo events** (`PHOTO_TAGGER_DASHBOARD_DEMO`)",
    }[source]
    mo.md(
        f"""
        # photo-tagger telemetry
        Anonymous usage and crash beacons from the [collector](README.md), read from {_where}.
        Event totals weigh each row by its sample weight (>= 1), while per-install charts count
        distinct non-empty install ids unweighted (1 per install).
        """,
    )


@app.cell
def _(mo):
    window = mo.ui.dropdown(
        options={
            "Last 7 days": 7,
            "Last 30 days": 30,
            "Last 90 days": 90,
            "Last 365 days": 365,
            "All time": 0,
        },
        value="Last 30 days",
        label="Window",
    )
    refresh = mo.ui.button(label="Refresh", value=0, on_click=lambda count: count + 1)
    return refresh, window


@app.cell
def _(cf, refresh, source, telemetry_demo, window):
    _ = refresh.value
    days = int(window.value)
    if source == "demo":
        payloads = telemetry_demo.demo_events(days)
    elif source == "d1":
        payloads = cf.fetch_d1(days)
    else:
        payloads = cf.fetch_ae(days)
    return days, payloads


@app.cell
def _(payloads, pd, telemetry_transforms):
    _normalized = [telemetry_transforms.normalize_event(item) for item in payloads]
    events = pd.DataFrame(_normalized) if _normalized else pd.DataFrame()
    for _col in telemetry_transforms.TEXT_COLUMNS:
        if _col not in events:
            events[_col] = ""
        events[_col] = events[_col].fillna("").astype(str)
    for _col in telemetry_transforms.NUMERIC_COLUMNS:
        if _col not in events:
            events[_col] = float("nan")
        events[_col] = pd.to_numeric(events[_col], errors="coerce")
    if "weight" not in events:
        events["weight"] = pd.Series(dtype="float64")
    else:
        events["weight"] = pd.to_numeric(events["weight"], errors="coerce").fillna(1.0).clip(1.0)
    if "ts" not in events:
        events["ts"] = pd.Series(dtype="datetime64[ns, UTC]")
    events["ts"] = pd.to_datetime(events["ts"], utc=True, format="mixed")
    events["day"] = events["ts"].dt.floor("D")
    return (events,)


@app.cell
def _(Path, events, mo, os, pd):
    def _local_install_ids() -> set[str]:
        base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
        try:
            text = (Path(base) / "photo-tagger" / "install-id").read_text(encoding="utf-8").strip()
        except OSError:
            return set()
        return {text} if text else set()

    _env_ids = {
        part.strip()
        for part in os.environ.get("PHOTO_TAGGER_DASHBOARD_EXCLUDE", "").split(",")
        if part.strip()
    }
    _synthetic = {"00000000-0000-0000-0000-000000000000"}
    _mine = _env_ids | _local_install_ids() | _synthetic
    _named = events[events["install_id"] != ""]
    if _named.empty:
        _installs = pd.DataFrame(columns=["install_id", "events", "last", "os", "arch"])
    else:
        _installs = (
            _named.groupby("install_id")
            .agg(
                events=("weight", "sum"),
                last=("ts", "max"),
                os=("os", "last"),
                arch=("arch", "last"),
            )
            .reset_index()
            .sort_values("events", ascending=False)
        )
    install_labels = {
        f"{row.install_id[:8]} · {row.os or '?'} {row.arch or ''} · {row.events:,.0f} events · "
        f"last {row.last:%Y-%m-%d}"
        + (" · this machine" if row.install_id in _mine else ""): row.install_id
        for row in _installs.itertuples()
    }
    include = mo.ui.multiselect(options=install_labels, label="Only these installs")
    exclude = mo.ui.multiselect(
        options=install_labels,
        value=[label for label, install in install_labels.items() if install in _mine],
        label="Exclude installs",
    )
    interface = mo.ui.dropdown(
        options={"All interfaces": "", "CLI only": "cli", "GUI only": "gui"},
        value="All interfaces",
        label="Interface",
    )
    hide_dev = mo.ui.checkbox(value=True, label="Hide development checkouts and CI")
    return exclude, hide_dev, include, install_labels, interface


@app.cell
def _(
    days,
    exclude,
    hide_dev,
    include,
    interface,
    mo,
    refresh,
    source,
    telemetry_client,
    window,
):
    _controls = mo.hstack(
        [window, interface, include, exclude, hide_dev, refresh],
        justify="start",
        align="end",
        gap=1,
        wrap=True,
    )
    _ret = telemetry_client.AE_RETENTION_DAYS
    _capped = source == "ae" and (days == 0 or days > _ret)
    mo.vstack(
        [
            _controls,
            mo.md(
                f"Analytics Engine keeps {_ret} days. Set `CLOUDFLARE_D1_DATABASE_ID` for full D1.",
            ).callout(kind="info")
            if _capped
            else mo.md(""),
        ],
        gap=0.5,
    )


@app.cell
def _(events, exclude, hide_dev, include, interface, mo, telemetry_transforms):
    ev = events
    if interface.value:
        ev = ev[ev["interface"] == interface.value]
    if include.value:
        ev = ev[ev["install_id"].isin(include.value)]
    if exclude.value:
        ev = ev[~ev["install_id"].isin(exclude.value)]
    if hide_dev.value:
        # A CI job's install is new on every run, so it would count as a new user each time.
        ev = ev[~ev["install_method"].isin(["editable", "source"]) & (ev["ci"] != 1)]
    _all_runs = ev[ev["event"] == "run"]
    runs = _all_runs[_all_runs["job"] != "save"]
    save_runs = _all_runs[_all_runs["job"] == "save"]
    sessions = ev[ev["event"] == "session"]
    commands = ev[ev["event"] == "command"]
    launches = ev[ev["event"] == "launch"]
    crashes = ev[ev["event"] == "crash"]
    v3_runs = runs[runs["schema_version"] >= telemetry_transforms.SCHEMA_V3]
    gui_runs = v3_runs[v3_runs["interface"] == "gui"]
    gui_sessions = sessions[
        (sessions["interface"] == "gui")
        & (sessions["schema_version"] >= telemetry_transforms.SCHEMA_V3)
    ]
    _non_empty = ev[ev["install_id"] != ""]
    _hidden = len(events) - len(ev)
    mo.md(
        f"_{len(ev):,} events from {_non_empty['install_id'].nunique():,} installs in view"
        + (f"; {_hidden:,} hidden by filters._" if _hidden else "._"),
    )
    return (
        commands,
        crashes,
        ev,
        gui_runs,
        gui_sessions,
        launches,
        runs,
        save_runs,
        sessions,
        v3_runs,
    )


@app.cell
def _(pd):
    def fmt_int(value: float) -> str:
        return "n/a" if pd.isna(value) else f"{value:,.0f}"

    def fmt_num(value: float) -> str:
        return "n/a" if pd.isna(value) else f"{value:,.1f}"

    def fmt_pct(value: float) -> str:
        return "n/a" if pd.isna(value) else f"{value:.1%}"

    def fmt_duration(seconds: float) -> str:
        if pd.isna(seconds):
            return "n/a"
        seconds = float(seconds)
        if seconds < 60:  # noqa: PLR2004
            return f"{seconds:,.1f} s"
        if seconds < 3600:  # noqa: PLR2004
            return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"
        return f"{int(seconds // 3600)}h {int(seconds % 3600 // 60):02d}m"

    return fmt_duration, fmt_int, fmt_num, fmt_pct


@app.cell
def _(pd, telemetry_transforms):
    def total(frame: pd.DataFrame, column: str | None = None) -> float:
        if frame.empty:
            return 0.0
        values = frame["weight"] if column is None else frame[column].fillna(0) * frame["weight"]
        return float(values.sum())

    def quantile(frame: pd.DataFrame, column: str, q: float = 0.5) -> float:
        data = frame[[column, "weight"]].dropna()
        if data.empty:
            return float("nan")
        data = data.sort_values(column)
        cumulative = data["weight"].cumsum()
        return float(data.loc[cumulative >= q * data["weight"].sum(), column].iloc[0])

    def counts(frame: pd.DataFrame, column: str, *, top: int | None = None) -> pd.DataFrame:
        # NaN fills a column an older schema did not send; astype(str) would make it "nan".
        data = frame[frame[column].notna() & (frame[column].astype(str) != "")]
        if data.empty:
            return pd.DataFrame(columns=[column, "events", "share", "label"])
        result = data.groupby(column, as_index=False)["weight"].sum()
        result = result.rename(columns={"weight": "events"}).sort_values("events", ascending=False)
        result["share"] = result["events"] / result["events"].sum()
        result["label"] = result.apply(lambda r: f"{r['events']:,.0f} ({r['share']:.0%})", axis=1)
        return result.head(top) if top else result

    def install_counts(frame: pd.DataFrame, column: str, *, top: int | None = None) -> pd.DataFrame:
        """Count unweighted distinct non-empty installs by each install's latest value."""
        # Only the columns latest_per_install reads: turning every column of every row into a dict
        # was most of the time this took, and it runs once per chart.
        wanted = [name for name in ("install_id", "ts", "ts_dt", column) if name in frame.columns]
        records = frame.loc[frame["install_id"] != "", wanted].to_dict("records")
        rows = telemetry_transforms.distinct_install_counts(records, column, top=top)
        return pd.DataFrame(rows, columns=[column, "installs", "share", "label"])

    return counts, install_counts, quantile, total


@app.cell
def _(pd, total):
    def exploded(frame: pd.DataFrame, column: str, *, of: float | None = None) -> pd.DataFrame:
        data = frame[frame[column].astype(str) != ""][[column, "weight"]]
        whole = of if of is not None else total(frame)
        if data.empty or not whole:
            return pd.DataFrame(columns=["name", "events", "share", "label"])
        data = data.assign(name=data[column].str.split(",")).explode("name")
        result = data.groupby("name", as_index=False)["weight"].sum()
        result = result.rename(columns={"weight": "events"}).sort_values("events", ascending=False)
        result["share"] = result["events"] / whole
        result["label"] = result["share"].map(lambda share: f"{share:.0%}")
        return result

    def tallied(frame: pd.DataFrame, column: str, name: str) -> pd.DataFrame:
        pairs = [
            (label, int(count) * weight)
            for cell, weight in zip(frame[column], frame["weight"], strict=True)
            for label, _, count in (entry.rpartition(":") for entry in str(cell).split(","))
            if label and count.isdigit()
        ]
        if not pairs:
            return pd.DataFrame(columns=[name, "photos"])
        return (
            pd.DataFrame(pairs, columns=[name, "photos"])
            .groupby(name, as_index=False)["photos"]
            .sum()
            .sort_values("photos", ascending=False)
        )

    def filled(
        series: pd.Series,
        *,
        start: pd.Timestamp,
        end: pd.Timestamp,
        freq: str = "D",
        axis: str = "day",
    ) -> pd.DataFrame:
        steps = pd.date_range(start, end, freq=freq)
        return series.reindex(steps, fill_value=0).rename_axis(axis).reset_index()

    return exploded, filled, tallied


@app.cell
def _(COLORS, alt, mo, pd):
    def _field(name: str) -> str:
        return name.replace(".", "\\.")

    def _themed(chart, title: str, subtitle: str):
        return (
            chart.properties(
                width="container",
                title=alt.TitleParams(
                    title,
                    subtitle=subtitle or alt.Undefined,
                    anchor="start",
                    color=COLORS["ink"],
                    subtitleColor=COLORS["muted"],
                    fontSize=13,
                    fontWeight=600,
                    subtitleFontSize=11,
                    offset=14,
                ),
                padding={"left": 4, "right": 56, "top": 4, "bottom": 4},
            )
            .configure(background="transparent", font="system-ui, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(
                gridColor=COLORS["grid"],
                gridWidth=1,
                domainColor=COLORS["baseline"],
                tickColor=COLORS["baseline"],
                labelColor=COLORS["muted"],
                titleColor=COLORS["muted"],
                labelFontSize=11,
            )
            .configure_legend(labelColor=COLORS["ink2"], titleColor=COLORS["muted"], orient="top")
        )

    def hbar(
        frame: pd.DataFrame,
        cat: str,
        val: str,
        *,
        title: str,
        subtitle: str = "",
        label: str | None = None,
        tooltips: list | None = None,
        color: str | None = None,
        fmt: str = ",.0f",
    ):
        cat, val = _field(cat), _field(val)
        y = alt.Y(
            f"{cat}:N",
            sort=None,
            title=None,
            axis=alt.Axis(ticks=False, domain=False, labelLimit=240, labelPadding=8),
        )
        x = alt.X(f"{val}:Q", axis=None)
        bars = (
            alt.Chart(frame)
            .mark_bar(size=18, cornerRadiusEnd=4, color=color or COLORS["hue"])
            .encode(
                y=y,
                x=x,
                tooltip=tooltips or [alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=fmt)],
            )
        )
        text = alt.Text(f"{_field(label)}:N") if label else alt.Text(f"{val}:Q", format=fmt)
        tips = (
            alt.Chart(frame)
            .mark_text(align="left", dx=6, color=COLORS["ink2"], fontSize=11)
            .encode(y=y, x=x, text=text)
        )
        return _themed((bars + tips).properties(height=alt.Step(28)), title, subtitle)

    def trend_line(
        frame: pd.DataFrame,
        val: str,
        *,
        title: str,
        subtitle: str = "",
        val_title: str | None = None,
        color: str | None = None,
        x_field: str = "day",
    ):
        hue = color or COLORS["hue"]
        x = alt.X(f"{x_field}:T", title=None, axis=alt.Axis(grid=False, format="%b %d"))
        y = alt.Y(
            f"{val}:Q",
            title=None,
            axis=alt.Axis(domain=False, ticks=False, tickCount=4, tickMinStep=1, format=",d"),
        )
        base = alt.Chart(frame).encode(x=x, y=y)
        tooltip = [
            alt.Tooltip(f"{x_field}:T", title="Date", format="%b %d, %Y"),
            alt.Tooltip(f"{val}:Q", title=val_title or val, format=",.0f"),
        ]
        hover = alt.selection_point(fields=[x_field], nearest=True, on="pointerover", empty=False)
        line = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round", color=hue)
        wash = base.mark_area(opacity=0.1, color=hue)
        targets = base.mark_point(size=400, opacity=0).encode(tooltip=tooltip).add_params(hover)
        dot = base.mark_point(
            filled=True,
            size=80,
            color=hue,
            stroke=COLORS["surface"],
            strokeWidth=2,
        ).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        last = frame.tail(1)
        end_dot = (
            alt.Chart(last)
            .mark_point(filled=True, size=70, color=hue, stroke=COLORS["surface"], strokeWidth=2)
            .encode(x=x, y=y)
        )
        end_label = (
            alt.Chart(last)
            .mark_text(align="left", dx=8, fontWeight=600, color=COLORS["ink2"], fontSize=11)
            .encode(x=x, y=y, text=alt.Text(f"{val}:Q", format=",.0f"))
        )
        return _themed(
            (wash + line + targets + dot + end_dot + end_label).properties(height=240),
            title,
            subtitle,
        )

    def heatmap(
        frame: pd.DataFrame,
        x: str,
        y: str,
        val: str,
        *,
        title: str,
        subtitle: str = "",
        x_title: str = "",
        x_domain: list | None = None,
        y_sort: list | None = None,
    ):
        chart = (
            alt.Chart(frame)
            .mark_rect(cornerRadius=2, stroke=COLORS["surface"], strokeWidth=2)
            .encode(
                x=alt.X(
                    f"{x}:O",
                    title=x_title or None,
                    scale=alt.Scale(domain=x_domain) if x_domain else alt.Undefined,
                    axis=alt.Axis(labelAngle=0, ticks=False),
                ),
                y=alt.Y(f"{y}:O", title=None, sort=y_sort, axis=alt.Axis(ticks=False)),
                color=alt.Color(
                    f"{val}:Q",
                    scale=alt.Scale(range=[COLORS["seq_low"], COLORS["seq_high"]]),
                    legend=alt.Legend(title=None, orient="right", gradientLength=120),
                ),
                tooltip=[
                    alt.Tooltip(f"{y}:O"),
                    alt.Tooltip(f"{x}:O"),
                    alt.Tooltip(f"{val}:Q", format=",.0f"),
                ],
            )
            .properties(height=alt.Step(26))
        )
        return _themed(chart, title, subtitle)

    def stacked_share(frame: pd.DataFrame, *, title: str, subtitle: str = ""):
        data = frame.assign(order=range(len(frame)), row="all")
        data["end"] = data["share"].cumsum()
        data["start"] = data["end"] - data["share"]
        data["mid"] = (data["start"] + data["end"]) / 2
        data["label"] = data["share"].map(lambda share: f"{share:.0%}")
        on_rest = data["color"] == COLORS["rest"]
        data["ink"] = on_rest.map({True: COLORS["ink"], False: "#fff"})
        color = alt.Color(
            "part:N",
            scale=alt.Scale(domain=list(data["part"]), range=list(data["color"])),
            legend=alt.Legend(title=None, orient="top", symbolType="square"),
        )
        bars = (
            alt.Chart(data)
            .mark_bar(size=28, stroke=COLORS["surface"], strokeWidth=2)
            .encode(
                x=alt.X("start:Q", axis=alt.Axis(format="%", tickCount=5, grid=False), title=None),
                x2="end:Q",
                y=alt.Y("row:N", axis=None),
                color=color,
                tooltip=[alt.Tooltip("part:N"), alt.Tooltip("share:Q", format=".1%")],
            )
        )
        labels = (
            alt.Chart(data[data["share"] >= 0.08])  # noqa: PLR2004
            .mark_text(fontSize=11, fontWeight=600)
            .encode(
                x="mid:Q",
                y=alt.Y("row:N", axis=None),
                text="label:N",
                color=alt.Color("ink:N", scale=None),
            )
        )
        return _themed((bars + labels).properties(height=60), title, subtitle)

    def chart_card(chart, frame: pd.DataFrame):
        return mo.ui.tabs({"Chart": chart, "Table": mo.ui.table(frame, page_size=10)})

    def empty(message: str):
        return mo.md(f"_{message}_")

    def pair(left, right):
        return mo.hstack([left, right], widths="equal", gap=1, wrap=True)

    return chart_card, empty, hbar, heatmap, pair, stacked_share, trend_line


@app.cell
def _(
    crashes,
    ev,
    fmt_duration,
    fmt_int,
    fmt_pct,
    launches,
    mo,
    quantile,
    runs,
    sessions,
    telemetry_transforms,
    total,
):
    _named = ev[ev["install_id"] != ""]
    _crashes_named = crashes[crashes["install_id"] != ""]
    _cli = runs[runs["interface"] == "cli"]
    _worked = telemetry_transforms.worked_runs(runs.to_dict("records"))

    def _duration(rows: list) -> str:
        return fmt_duration(telemetry_transforms.weighted_quantile(rows, "duration_seconds"))

    _gui_sessions = sessions[sessions["interface"] == "gui"]
    _inferred = runs[runs["photo_seconds_median"] > 0]
    # Up to 0.12.0, a run stopped by Ctrl-C sent the photos it never reached as failures.
    _real = runs[(runs["dry_run"].fillna(0) == 0) & (runs["outcome"] != "interrupted")]
    _ok = total(_real, "success_count")
    _failed = total(_real, "failure_count")
    _r = telemetry_transforms.ratio
    _p90_runs = runs[runs["photo_seconds_p90"] > 0]
    _p90_text = fmt_duration(quantile(_p90_runs, "photo_seconds_p90"))
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        fmt_int(_named["install_id"].nunique()),
                        label="Active installs",
                        caption="distinct non-empty install ids",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_int(total(runs)),
                        label="Runs",
                        caption=f"{fmt_int(total(runs, 'batch_size'))} photos",
                        bordered=True,
                    ),
                    mo.stat(
                        _duration(_worked),
                        label="Median run duration",
                        caption=(
                            f"CLI {_duration([r for r in _worked if r['interface'] == 'cli'])} · "
                            f"GUI {_duration([r for r in _worked if r['interface'] == 'gui'])}"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_duration(quantile(_inferred, "photo_seconds_median")),
                        label="Model time / photo (p50)",
                        caption=f"p90 {_p90_text}",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_duration(quantile(_gui_sessions, "session_seconds")),
                        label="Median GUI session",
                        caption=(
                            f"{fmt_int(total(_gui_sessions))} sessions · startup "
                            f"{fmt_duration(quantile(launches, 'startup_seconds'))}"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_int(total(crashes)),
                        label="Crashes",
                        caption=(
                            f"{fmt_int(_crashes_named['install_id'].nunique())} installs affected"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
                wrap=True,
            ),
            mo.hstack(
                [
                    mo.stat(
                        fmt_pct(_r(_ok, _ok + _failed)),
                        label="Photo success rate",
                        caption="photos with no final failure, without dry and stopped runs",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(telemetry_transforms.cache_hit_rate(_real.to_dict("records"))),
                        label="Cache hit rate",
                        caption="photos served without a model call",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(_r(total(_cli[_cli["dry_run"] == 1]), total(_cli))),
                        label="Dry runs",
                        caption="CLI runs that previewed without writing",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(_r(total(runs[runs["outcome"] == "setup-failed"]), total(runs))),
                        label="Setup failures",
                        caption="runs stopped before the first photo",
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
                wrap=True,
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo):
    mo.md("## Adoption")


@app.cell
def _(chart_card, empty, ev, filled, mo, pair, trend_line):
    _named = ev[ev["install_id"] != ""]
    mo.stop(_named.empty, empty("No events with install ids in this window yet."))
    _daily = filled(
        _named.groupby("day")["install_id"].nunique().rename("active_installs"),
        start=_named["day"].min(),
        end=_named["day"].max(),
    )
    _first = (
        _named.groupby("install_id")["ts"].min().dt.tz_convert(None).dt.to_period("W").dt.start_time
    )
    _new = _first.value_counts().rename("new_installs")
    _weekly = filled(_new, start=_new.index.min(), end=_new.index.max(), freq="7D", axis="week")
    pair(
        chart_card(
            trend_line(
                _daily,
                "active_installs",
                title="Active installs per day",
                subtitle="distinct non-empty install ids each day",
                val_title="Active installs",
            ),
            _daily,
        ),
        chart_card(
            trend_line(
                _weekly,
                "new_installs",
                title="New installs per week",
                subtitle="first seen in this window that week",
                val_title="New installs",
                x_field="week",
            ),
            _weekly,
        ),
    )


@app.cell
def _(
    chart_card,
    counts,
    empty,
    ev,
    hbar,
    install_counts,
    mo,
    pair,
    pd,
    telemetry_transforms,
):
    mo.stop(ev.empty, empty("No events in this window yet."))
    _versions = counts(ev, "app_version", top=12).sort_values(
        "app_version",
        key=lambda s: s.map(telemetry_transforms.version_key),
        ascending=False,
    )
    _named = ev[ev["install_id"] != ""]
    _days = _named.groupby("install_id")["day"].nunique()
    _buckets = pd.cut(
        _days,
        [0, 1, 3, 7, 30, float("inf")],
        labels=["1 day", "2-3 days", "4-7 days", "8-30 days", "31+ days"],
    )
    _active = _buckets.value_counts(sort=False).reset_index()
    _active.columns = ["active", "installs"]
    _active["active"] = _active["active"].astype(str)
    _methods = install_counts(ev, "install_method")
    _installers = install_counts(ev, "installer")
    mo.vstack(
        [
            pair(
                chart_card(
                    hbar(
                        _versions,
                        "app_version",
                        "events",
                        title="photo-tagger versions",
                        subtitle="newest first",
                        label="label",
                    ),
                    _versions,
                ),
                chart_card(
                    hbar(
                        _active,
                        "active",
                        "installs",
                        title="Active days per install",
                        subtitle="one-off tries vs regular users",
                    ),
                    _active,
                ),
            ),
            pair(
                chart_card(
                    hbar(
                        _methods,
                        "install_method",
                        "installs",
                        title="Install method",
                        subtitle="distinct installs (unweighted)",
                        label="label",
                    ),
                    _methods,
                )
                if not _methods.empty
                else empty("No install methods yet."),
                chart_card(
                    hbar(
                        _installers,
                        "installer",
                        "installs",
                        title="Installer tool",
                        subtitle="uv, pip, conda, ... (distinct installs)",
                        label="label",
                    ),
                    _installers,
                )
                if not _installers.empty
                else empty("No installer data yet."),
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo):
    mo.md("## Usage, models, tokens, and throughput")


@app.cell
def _(
    COLORS,
    chart_card,
    commands,
    counts,
    empty,
    fmt_duration,
    fmt_int,
    fmt_num,
    fmt_pct,
    hbar,
    mo,
    pair,
    pd,
    runs,
    sessions,
    stacked_share,
    telemetry_transforms,
):
    mo.stop(runs.empty, empty("No runs in this window."))
    _records = runs.to_dict("records")
    _tok = telemetry_transforms.token_summary(_records)
    _qual = telemetry_transforms.output_quality_summary(_records)
    _cli_runs = runs[(runs["interface"] == "cli") & (runs["command"] == "tag")]
    _invocations = counts(pd.concat([_cli_runs, sessions, commands]), "command")
    _models = counts(runs, "model", top=12)
    _providers = counts(runs, "provider")
    _tok_total = _tok["input_tokens"] + _tok["output_tokens"]
    _tok_split = pd.DataFrame(
        {
            "part": ["Input tokens", "Output tokens"],
            "tokens": [_tok["input_tokens"], _tok["output_tokens"]],
            "share": [
                telemetry_transforms.ratio(_tok["input_tokens"], _tok_total) if _tok_total else 0.0,
                telemetry_transforms.ratio(_tok["output_tokens"], _tok_total)
                if _tok_total
                else 0.0,
            ],
            "color": [COLORS["hue"], COLORS["slot2"]],
        },
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        fmt_int(_tok["total_tokens"]),
                        label="Total tokens",
                        caption=f"{fmt_int(_tok['inference_calls'])} inference calls",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_int(_tok["tokens_per_photo"]),
                        label="Tokens / inferred photo",
                        caption=f"output share {fmt_pct(_tok['output_share'])}",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_num(_tok["tokens_per_second"]),
                        label="Throughput (tok/s)",
                        caption="total tokens / inference seconds",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_num(_qual["keywords_mean"]),
                        label="Median keywords / photo",
                        caption=(
                            f"title {fmt_int(_qual['title_chars_mean'])} chars · "
                            f"desc {fmt_int(_qual['description_chars_mean'])} chars"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_duration(_qual["photo_seconds_p90"]),
                        label="p90 model time / photo",
                        caption=f"p50 {fmt_duration(_qual['photo_seconds_p50'])}",
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
                wrap=True,
            ),
            chart_card(
                stacked_share(
                    _tok_split[["part", "share", "color"]],
                    title="Input vs output token share",
                    subtitle="prompt + image tokens vs generated metadata tokens",
                ),
                _tok_split.drop(columns="color"),
            )
            if _tok_total > 0
            else empty("No input/output token breakdown yet (schema v3 only)."),
            pair(
                chart_card(
                    hbar(
                        _models,
                        "model",
                        "events",
                        title="Most-used models",
                        subtitle="top 12",
                        label="label",
                    ),
                    _models,
                ),
                chart_card(
                    hbar(_providers, "provider", "events", title="Providers", label="label"),
                    _providers,
                ),
            ),
            chart_card(
                hbar(
                    _invocations,
                    "command",
                    "events",
                    title="Commands",
                    subtitle="tag runs, watch sessions, GUI windows, and helper commands",
                    label="label",
                ),
                _invocations,
            ),
        ],
        gap=1,
    )


@app.cell
def _(chart_card, counts, empty, exploded, hbar, heatmap, mo, pair, pd, runs, v3_runs):
    mo.stop(runs.empty, empty("No runs in this window."))
    _endpoints = counts(v3_runs, "settings.endpoint") if "settings.endpoint" in v3_runs else None
    _sizes = runs[runs["batch_size"] > 0]
    _batch = (
        _sizes.assign(
            bucket=pd.cut(
                _sizes["batch_size"],
                [0, 1, 5, 20, 100, 1000, float("inf")],
                labels=["1 photo", "2-5", "6-20", "21-100", "101-1000", "1000+"],
            ),
        )
        .groupby("bucket", as_index=False, observed=True)["weight"]
        .sum()
        .rename(columns={"weight": "runs"})
    )
    _batch["bucket"] = _batch["bucket"].astype(str)
    _formats = exploded(runs, "file_types")
    _week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    _cells = (
        v3_runs.dropna(subset=["local_hour", "local_weekday"])
        # Rows stored before the Worker range-checked the clock may hold any number.
        .loc[lambda f: f["local_hour"].between(0, 23) & f["local_weekday"].between(0, 6)]
        .assign(
            day=lambda f: f["local_weekday"].astype(int).map(dict(enumerate(_week))),
            hour=lambda f: f["local_hour"].astype(int),
        )
        .groupby(["day", "hour"], as_index=False)["weight"]
        .sum()
        .rename(columns={"weight": "runs"})
    )
    mo.vstack(
        [
            pair(
                chart_card(
                    hbar(
                        _endpoints,
                        "settings.endpoint",
                        "events",
                        title="Model server location",
                        subtitle="localhost, LAN, tailnet, or public service (never URLs)",
                        label="label",
                    ),
                    _endpoints,
                )
                if _endpoints is not None and not _endpoints.empty
                else empty("No endpoint data yet."),
                mo.vstack(
                    [
                        chart_card(
                            hbar(
                                _batch,
                                "bucket",
                                "runs",
                                title="Batch sizes",
                                subtitle="photos per run",
                            ),
                            _batch,
                        ),
                        chart_card(
                            hbar(
                                _formats,
                                "name",
                                "share",
                                title="File formats",
                                subtitle="share of runs containing each format",
                                label="label",
                                fmt=".0%",
                            ),
                            _formats,
                        ),
                    ],
                ),
            ),
            chart_card(
                heatmap(
                    _cells,
                    "hour",
                    "day",
                    "runs",
                    title="When runs happen",
                    subtitle="runs by local weekday and hour",
                    x_title="local hour",
                    x_domain=list(range(24)),
                    y_sort=_week,
                ),
                _cells,
            )
            if not _cells.empty
            else empty("No local-time heatmap data yet."),
        ],
        gap=1,
    )


@app.cell
def _(mo):
    mo.md("## Retries, vocabulary, shoots, and pacing")


@app.cell
def _(
    chart_card,
    counts,
    empty,
    fmt_duration,
    fmt_int,
    fmt_pct,
    hbar,
    mo,
    pair,
    pd,
    runs,
    telemetry_transforms,
    v3_runs,
):
    mo.stop(runs.empty, empty("No runs in this window."))
    _rec = runs.to_dict("records")
    _ret = telemetry_transforms.retry_and_recovery_summary(_rec)
    _vp = telemetry_transforms.vocabulary_and_pacing_summary(_rec)
    _power = counts(v3_runs, "power")
    _recovery_frame = pd.DataFrame(
        {
            "step": [
                "Initial failures",
                "Recovered on retry",
                "Final failures",
                "GUI retry pass photos",
                "GUI retry pass recovered",
                "GUI mixed-script pass",
                "GUI mixed-script fixed",
            ],
            "photos": [
                _ret["initial_failures"],
                _ret["retry_successes"],
                _ret["final_failures"],
                _ret["gui_retry_pass"],
                _ret["gui_retry_recovered"],
                _ret["gui_mixed_pass"],
                _ret["gui_mixed_fixed"],
            ],
        },
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        fmt_pct(_ret["recovery_rate"]),
                        label="Retry recovery rate",
                        caption=(
                            f"{fmt_int(_ret['retry_successes'])} of "
                            f"{fmt_int(_ret['initial_failures'])} recovered"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_int(_vp["vocabulary_mapped"]),
                        label="Vocabulary terms mapped",
                        caption=(
                            f"{fmt_int(_vp['vocabulary_dropped'])} dropped · "
                            f"{fmt_pct(_vp['vocabulary_run_share'])} of runs"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_int(_vp["cli_shoots"] + _vp["gui_harmonized"]),
                        label="Shoots & harmonized",
                        caption=(
                            f"{fmt_int(_vp['cli_shoots'])} CLI shoots · "
                            f"{fmt_int(_vp['gui_harmonized'])} GUI photos harmonized"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_int(_vp["rests_taken"]),
                        label="Pacing rests taken",
                        caption=(
                            f"{fmt_duration(_vp['rested_seconds'])} rested · "
                            f"{fmt_pct(_vp['paced_run_share'])} of runs paced"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
                wrap=True,
            ),
            pair(
                chart_card(
                    hbar(
                        _recovery_frame,
                        "step",
                        "photos",
                        title="Retries and mixed-script passes",
                        subtitle="automatic recovery across CLI and GUI",
                    ),
                    _recovery_frame,
                ),
                chart_card(
                    hbar(
                        _power,
                        "power",
                        "events",
                        title="Power source at end of run",
                        subtitle="AC charger, battery, or desktop",
                        label="label",
                    ),
                    _power,
                )
                if not _power.empty
                else empty("No power data yet."),
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo):
    mo.md("## Videos")


@app.cell
def _(
    chart_card,
    counts,
    empty,
    fmt_int,
    fmt_pct,
    hbar,
    mo,
    pair,
    telemetry_transforms,
    v3_runs,
):
    # Only a CLI run sends the video group. The charts leave out stopped runs, as the figures do.
    _cli = v3_runs[(v3_runs["interface"] == "cli") & (v3_runs["outcome"] != "interrupted")]
    _vid = telemetry_transforms.video_summary(_cli.to_dict("records"))
    mo.stop(
        not _vid["videos"] + _vid["without_extra"] + _vid["live_photos_skipped"],
        empty("No runs with videos in this window."),
    )
    _lengths = counts(_cli, "video.duration")
    _decodes = counts(_cli, "video.decode")
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        fmt_pct(_vid["run_share"]),
                        label="Runs with videos",
                        caption=f"of CLI runs · {fmt_int(_vid['videos'])} videos",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(_vid["failed_share"]),
                        label="Videos that failed",
                        caption=(
                            f"{fmt_int(_vid['failed'])} failed · {fmt_int(_vid['tagged'])} tagged, "
                            "without stopped runs"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(_vid["without_extra_share"]),
                        label="Left out, no video extra",
                        caption=(
                            f"{fmt_int(_vid['without_extra'])} videos · "
                            f"{fmt_int(_vid['live_photos_skipped'])} Live Photo clips skipped"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
                wrap=True,
            ),
            pair(
                chart_card(
                    hbar(
                        _lengths,
                        "video.duration",
                        "events",
                        title="Video length",
                        subtitle="runs by the median length of their videos",
                        label="label",
                    ),
                    _lengths,
                )
                if not _lengths.empty
                else empty("No video lengths yet."),
                chart_card(
                    hbar(
                        _decodes,
                        "video.decode",
                        "events",
                        title="Time to build a contact sheet",
                        subtitle="runs by the median time of their videos",
                        label="label",
                    ),
                    _decodes,
                )
                if not _decodes.empty
                else empty("No decode times yet."),
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo):
    mo.md("## GUI sessions, workflows, and review")


@app.cell
def _(
    COLORS,
    chart_card,
    empty,
    fmt_duration,
    fmt_num,
    fmt_pct,
    gui_runs,
    gui_sessions,
    hbar,
    mo,
    pair,
    pd,
    quantile,
    save_runs,
    stacked_share,
    telemetry_transforms,
    total,
):
    mo.stop(gui_runs.empty and gui_sessions.empty, empty("No GUI v3 runs or sessions yet."))
    _r = telemetry_transforms.ratio
    _total_s = total(gui_sessions, "session_seconds")
    _busy = total(gui_sessions, "busy_seconds")
    _engaged = total(gui_sessions, "engaged_seconds")
    _unattended = total(gui_sessions, "unattended_seconds")
    _watched = max(0.0, _busy - _unattended)
    _reviewing = max(0.0, _engaged - _watched)
    _idle = max(0.0, _total_s - _busy - _reviewing)
    _split = pd.DataFrame(
        {
            "part": ["Run, watched", "Run, unattended", "In use, no run", "Idle"],
            "seconds": [_watched, _unattended, _reviewing, _idle],
            "color": [COLORS["hue"], COLORS["slot2"], COLORS["slot3"], COLORS["rest"]],
        },
    )
    _split["share"] = _split["seconds"] / _split["seconds"].sum() if _total_s else 0.0

    _chained = gui_runs[gui_runs["gui.autosave"] == 1]
    _watched_run = _chained["trigger"] == "watch"
    _paths = pd.DataFrame(
        {
            "path": [
                "Generate and Save (one click)",
                "Save Selected, after review",
                "Saved one photo at a time",
                "Watched folder autosave",
            ],
            "photos": [
                total(_chained[~_watched_run], "gui.saved"),
                total(save_runs, "success_count"),
                total(gui_sessions, "single_saves"),
                total(_chained[_watched_run], "gui.saved"),
            ],
        },
    )
    _written = _paths["photos"].sum()
    _paths["share"] = _paths["photos"] / _written if _written else 0.0
    _paths["label"] = _paths.apply(lambda r: f"{r['photos']:,.0f} ({r['share']:.0%})", axis=1)

    _review = telemetry_transforms.review_summary(gui_sessions.to_dict("records"))
    _edited = _review["edited"]
    _fields = {
        "Any field": "edited",
        "Title": "edited_title",
        "Description": "edited_description",
        "Keywords": "edited_keywords",
    }
    _edits = pd.DataFrame(
        {
            "field": list(_fields),
            "photos": [_review[name] for name in _fields.values()],
            "share": [_review[f"{name}_share"] for name in _fields.values()],
        },
    )
    _edits["share"] = _edits["share"].fillna(0.0)
    _edits["label"] = _edits["share"].map(lambda share: f"{share:.0%}")

    _closed_unsaved = _r(
        total(gui_sessions[gui_sessions["closed_with_unsaved"] == 1]),
        total(gui_sessions),
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        fmt_pct(_review["edited_share"]),
                        label="Edited before saving",
                        caption="saved proposals changed by hand",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(_review["no_proposal_share"]),
                        label="Saved without a proposal",
                        caption=(
                            f"{fmt_pct(_review['copyright_only_share'])} copyright only · "
                            f"{fmt_pct(_review['manual_only_share'])} typed by hand"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_duration(quantile(gui_sessions, "review.review_seconds_median")),
                        label="Proposal to save (median)",
                        caption="median of session medians",
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_num(_r(total(gui_sessions, "review.keywords_removed"), _edited)),
                        label="Keywords removed / edit",
                        caption=(
                            f"{fmt_num(_r(total(gui_sessions, 'review.keywords_added'), _edited))} "
                            "added"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        fmt_pct(_closed_unsaved),
                        label="Closed with unsaved",
                        caption="sessions leaving proposals unsaved",
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
                wrap=True,
            ),
            chart_card(
                stacked_share(
                    _split[["part", "share", "color"]],
                    title="Where GUI window time goes",
                    subtitle="all v3 sessions combined",
                ),
                _split.drop(columns="color").assign(time=_split["seconds"].map(fmt_duration)),
            )
            if _total_s > 0
            else empty("No GUI session durations yet."),
            pair(
                chart_card(
                    hbar(_paths, "path", "photos", title="How photos get saved", label="label"),
                    _paths,
                ),
                chart_card(
                    hbar(
                        _edits,
                        "field",
                        "share",
                        title="What gets edited before saving",
                        label="label",
                        fmt=".0%",
                    ),
                    _edits,
                ),
            ),
        ],
        gap=1,
    )


@app.cell
def _(chart_card, empty, gui_sessions, hbar, mo, pd):
    _columns = [col for col in gui_sessions.columns if col.startswith("features.")]
    mo.stop(gui_sessions.empty or not _columns, empty("No GUI feature counts yet."))
    _total = gui_sessions["weight"].sum()
    _features = pd.DataFrame(
        {
            "feature": [col.removeprefix("features.") for col in _columns],
            "sessions": [
                float(gui_sessions.loc[gui_sessions[col].fillna(0) > 0, "weight"].sum())
                for col in _columns
            ],
        },
    )
    _features["share"] = _features["sessions"] / _total if _total else 0.0
    _features["label"] = _features["share"].map(lambda share: f"{share:.0%}")
    _features = _features.sort_values("share", ascending=False).head(30)
    chart_card(
        hbar(
            _features,
            "feature",
            "share",
            title="GUI features",
            subtitle="share of sessions using each feature at least once",
            label="label",
            fmt=".0%",
        ),
        _features,
    )


@app.cell
def _(mo):
    mo.md("## Setup, hardware, and display (per distinct install)")


@app.cell
def _(
    chart_card,
    empty,
    ev,
    exploded,
    hbar,
    install_counts,
    launches,
    mo,
    pair,
    pd,
    sessions,
    total,
    v3_runs,
):
    mo.stop(ev.empty, empty("No events in this window yet."))
    _cpu_counts = install_counts(ev, "cpu", top=12)
    _gpus = install_counts(ev, "gpu", top=12)
    _os = install_counts(ev, "os")
    _ram = install_counts(ev, "memory_gb")
    if not _ram.empty:
        _ram = _ram.sort_values("memory_gb")
        _ram["ram"] = _ram["memory_gb"].map(lambda gb: f"{gb:,.0f} GB")
    _gui_displays = pd.concat([launches, sessions])
    _screens = install_counts(_gui_displays, "display.screen", top=10)
    _schemes = install_counts(_gui_displays, "display.color_scheme")
    _locales = install_counts(ev, "system_locale", top=12)
    _configs = install_counts(v3_runs, "setup.config_file")
    _env_vars = exploded(v3_runs, "setup.env_vars", of=total(v3_runs)).head(20)
    _changed = exploded(v3_runs, "setup.changed", of=total(v3_runs)).head(25)
    mo.vstack(
        [
            pair(
                chart_card(
                    hbar(
                        _cpu_counts,
                        "cpu",
                        "installs",
                        title="CPUs",
                        subtitle="distinct installs",
                        label="label",
                    ),
                    _cpu_counts,
                )
                if not _cpu_counts.empty
                else empty("No CPU data yet."),
                chart_card(
                    hbar(
                        _gpus,
                        "gpu",
                        "installs",
                        title="GPUs",
                        subtitle="distinct installs",
                        label="label",
                    ),
                    _gpus,
                )
                if not _gpus.empty
                else empty("No GPU data yet."),
            ),
            pair(
                chart_card(
                    hbar(
                        _os,
                        "os",
                        "installs",
                        title="Operating systems",
                        subtitle="distinct installs",
                        label="label",
                    ),
                    _os,
                )
                if not _os.empty
                else empty("No OS data yet."),
                chart_card(
                    hbar(
                        _ram,
                        "ram",
                        "installs",
                        title="RAM",
                        subtitle="distinct installs",
                        label="label",
                    ),
                    _ram,
                )
                if not _ram.empty
                else empty("No RAM data yet."),
            ),
            pair(
                chart_card(
                    hbar(
                        _screens,
                        "display.screen",
                        "installs",
                        title="Screens",
                        subtitle="distinct GUI installs (deduplicated)",
                        label="label",
                    ),
                    _screens,
                )
                if not _screens.empty
                else empty("No screen data yet."),
                chart_card(
                    hbar(
                        _schemes,
                        "display.color_scheme",
                        "installs",
                        title="Color scheme",
                        subtitle="distinct GUI installs",
                        label="label",
                    ),
                    _schemes,
                )
                if not _schemes.empty
                else empty("No color scheme data yet."),
            ),
            pair(
                chart_card(
                    hbar(
                        _changed,
                        "name",
                        "share",
                        title="Settings changed from defaults",
                        label="label",
                        fmt=".0%",
                    ),
                    _changed,
                )
                if not _changed.empty
                else empty("Every run used built-in defaults."),
                chart_card(
                    hbar(
                        _configs,
                        "setup.config_file",
                        "installs",
                        title="Config file source",
                        subtitle="distinct installs",
                        label="label",
                    ),
                    _configs,
                )
                if not _configs.empty
                else empty("No config-source data yet."),
            ),
            pair(
                chart_card(
                    hbar(
                        _env_vars,
                        "name",
                        "share",
                        title="Environment variables set",
                        subtitle="names only, never values",
                        label="label",
                        fmt=".0%",
                    ),
                    _env_vars,
                )
                if not _env_vars.empty
                else empty("No environment variables recorded."),
                chart_card(
                    hbar(
                        _locales,
                        "system_locale",
                        "installs",
                        title="System locales",
                        subtitle="distinct installs",
                        label="label",
                    ),
                    _locales,
                )
                if not _locales.empty
                else empty("No locale data yet."),
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo, v3_runs):
    _settings = sorted(col for col in v3_runs.columns if col.startswith("settings."))
    setting_picker = mo.ui.dropdown(
        options={col.removeprefix("settings."): col for col in _settings},
        value="sidecar_mode" if "settings.sidecar_mode" in _settings else None,
        label="Setting",
        searchable=True,
    )
    return (setting_picker,)


@app.cell
def _(chart_card, counts, empty, hbar, mo, setting_picker, v3_runs):
    mo.stop(v3_runs.empty or setting_picker.value is None, empty("Pick a setting to explore."))
    _col = setting_picker.value
    _values = counts(
        v3_runs.assign(**{_col: v3_runs[_col].astype(str).replace("nan", "")}),
        _col,
        top=15,
    )
    mo.vstack(
        [
            mo.md("### Setting explorer"),
            setting_picker,
            chart_card(
                hbar(
                    _values,
                    _col,
                    "events",
                    title=f"{setting_picker.selected_key}",
                    subtitle="runs per value",
                    label="label",
                ),
                _values,
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo):
    mo.md("## Reliability and crashes")


@app.cell
def _(
    COLORS,
    chart_card,
    counts,
    crashes,
    empty,
    ev,
    filled,
    hbar,
    mo,
    pair,
    pd,
    runs,
    save_runs,
    tallied,
    telemetry_transforms,
    trend_line,
):
    _every = pd.concat([runs, save_runs])
    _kinds = tallied(_every, "failure_kinds", "kind") if not _every.empty else pd.DataFrame()
    _errors = tallied(_every, "failure_types", "error") if not _every.empty else pd.DataFrame()
    _setup = (
        counts(runs[runs["outcome"] == "setup-failed"], "error_kind")
        if not runs.empty
        else pd.DataFrame()
    )

    _blocks = [
        pair(
            chart_card(
                hbar(_kinds, "kind", "photos", title="Why photos fail", color=COLORS["critical"]),
                _kinds,
            )
            if not _kinds.empty
            else mo.md("_No per-photo failures in this window._").callout(kind="success"),
            chart_card(
                hbar(
                    _errors,
                    "error",
                    "photos",
                    title="Error classes behind failures",
                    color=COLORS["critical"],
                ),
                _errors,
            )
            if not _errors.empty
            else empty("No error classes recorded."),
        ),
        chart_card(
            hbar(
                _setup,
                "error_kind",
                "events",
                title="Why runs never start",
                color=COLORS["critical"],
                label="label",
            ),
            _setup,
        )
        if not _setup.empty
        else mo.md("_Every run in view reached its first photo._").callout(kind="success"),
    ]
    if crashes.empty:
        _blocks.insert(0, mo.md("_No crashes in this window._").callout(kind="success"))
    else:
        _daily = filled(
            crashes.groupby("day")["weight"].sum().rename("crashes"),
            start=ev["day"].min(),
            end=ev["day"].max(),
        )
        _versions = counts(crashes, "app_version", top=12).sort_values(
            "app_version",
            key=lambda s: s.map(telemetry_transforms.version_key),
            ascending=False,
        )
        _sigs = (
            crashes.groupby(
                ["exception_type", "crash_location", "app_version", "os"],
                as_index=False,
            )
            .agg(
                crashes=("weight", "sum"),
                installs=("install_id", lambda s: s[s != ""].nunique()),
                chain=("exception_chain", "first"),
                stack=("crash_stack", "first"),
                libraries=("libraries", "first"),
            )
            .sort_values("crashes", ascending=False)
            .head(50)
        )
        _blocks.insert(
            0,
            mo.vstack(
                [
                    pair(
                        chart_card(
                            trend_line(
                                _daily,
                                "crashes",
                                title="Crashes per day",
                                val_title="Crashes",
                                color=COLORS["critical"],
                            ),
                            _daily,
                        ),
                        chart_card(
                            hbar(
                                _versions,
                                "app_version",
                                "events",
                                title="Crashes by app version",
                                color=COLORS["critical"],
                                label="label",
                            ),
                            _versions,
                        ),
                    ),
                    mo.md("### Crash signatures"),
                    mo.ui.table(_sigs, page_size=10),
                ],
                gap=1,
            ),
        )
    mo.vstack(_blocks, gap=1)


@app.cell
def _(install_labels, mo):
    install_picker = mo.ui.dropdown(options=install_labels, label="Install", searchable=True)
    return (install_picker,)


@app.cell
def _(ev, install_picker, mo):
    _cols = [
        "ts",
        "event",
        "interface",
        "command",
        "job",
        "trigger",
        "outcome",
        "batch_size",
        "duration_seconds",
        "session_seconds",
        "model",
        "app_version",
    ]
    if install_picker.value:
        _rows = ev[ev["install_id"] == install_picker.value].sort_values("ts", ascending=False)
        _view = mo.ui.table(_rows[_cols], page_size=15)
    else:
        _view = mo.md("_Pick an install to list its events, newest first._")
    mo.vstack([mo.md("## Install explorer"), install_picker, _view], gap=1)


@app.cell
def _(mo, source):
    _default_d1 = (
        "-- Read-only SQLite query against the D1 events table.\n"
        "SELECT payload ->> '$.settings.sidecar_mode' AS sidecar_mode, COUNT(*) AS runs\n"
        "FROM events\n"
        "WHERE event = 'run'\n"
        "GROUP BY sidecar_mode\n"
        "ORDER BY runs DESC;"
    )
    _default_ae = (
        "-- Read-only Analytics Engine SQL (FORMAT JSON appended automatically).\n"
        "SELECT blob3 AS provider, SUM(_sample_interval) AS runs\n"
        "FROM photo_tagger_telemetry\n"
        "WHERE timestamp > NOW() - INTERVAL '30' DAY AND blob12 IN ('run', '')\n"
        "GROUP BY provider\n"
        "ORDER BY runs DESC;"
    )
    sql_editor = mo.ui.code_editor(
        value=_default_d1 if source in {"d1", "demo"} else _default_ae,
        language="sql",
    )
    run_sql = mo.ui.run_button(label="Run read-only query")
    mo.vstack([mo.md("## SQL console (read-only)"), sql_editor, run_sql], gap=1)
    return run_sql, sql_editor


@app.cell
def _(cf, mo, pd, run_sql, source, sql_editor, telemetry_client):
    mo.stop(not run_sql.value, mo.md("_Edit the SQL above and click **Run read-only query**._"))
    mo.stop(source == "demo", mo.md("_The SQL console needs live D1 or AE credentials._"))
    _sql = sql_editor.value.strip()
    mo.stop(
        not telemetry_client.is_read_only_sql(_sql),
        mo.md(
            "**Blocked:** only single read-only `SELECT` / `WITH` / `EXPLAIN` queries are allowed.",
        ).callout(kind="danger"),
    )
    _rows = cf.query_d1(_sql) if source == "d1" else cf.query_ae(_sql)
    _result = pd.DataFrame(_rows)
    mo.stop(_result.empty, mo.md("_The query returned no rows._"))
    mo.ui.table(_result, page_size=15)


if __name__ == "__main__":
    app.run()
