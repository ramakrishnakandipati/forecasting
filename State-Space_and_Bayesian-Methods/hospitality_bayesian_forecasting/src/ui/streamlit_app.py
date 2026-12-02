"""Revenue management dashboard. Talks to the Flask API, starting one in-process if needed."""

from __future__ import annotations

import datetime as dt
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.generator import SEGMENTS  # noqa: E402
from src.ui import flow_tab  # noqa: E402
from src.utils.config import load_settings  # noqa: E402

SETTINGS = load_settings()
API_URL = os.environ.get("HBF_API_URL", f"http://127.0.0.1:{SETTINGS['api']['port']}")
# Fixed categorical order, so a segment keeps its colour under any filter.
COLORS = dict(zip(SEGMENTS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"


class ApiError(RuntimeError):
    pass


def _healthy(url: str) -> bool:
    try:
        return requests.get(f"{url}/api/health", timeout=3).ok
    except requests.RequestException:
        return False


@st.cache_resource
def embedded_backend() -> str:
    """Serve the Flask app from a background thread of the Streamlit process."""
    from werkzeug.serving import make_server

    from src.api.app import create_app

    server = make_server("127.0.0.1", 0, create_app(), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def backend() -> tuple[str, bool]:
    if "backend" not in st.session_state:
        external = _healthy(API_URL)
        st.session_state.backend = (API_URL if external else embedded_backend(), not external)
    return st.session_state.backend


def api(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    try:
        response = requests.request(method, backend()[0] + path, timeout=1800, **kwargs)
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ApiError(f"API unreachable: {exc}") from exc
    if not response.ok:
        raise ApiError(payload.get("error", response.reason))
    return payload


def run(label: str, method: str, path: str, **kwargs: Any) -> dict[str, Any] | None:
    try:
        with st.spinner(label):
            return api(method, path, **kwargs)
    except ApiError as exc:
        st.error(str(exc))
        return None


def style(fig: go.Figure, title: str, y: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(title=title, template="plotly_white", height=height, yaxis_title=y,
                      margin=dict(l=10, r=10, t=60, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def band(fig: go.Figure, x: list, low: list, high: list, name: str, color: str, alpha: float) -> None:
    rgb = ",".join(str(int(color[i:i + 2], 16)) for i in (1, 3, 5))
    fig.add_trace(go.Scatter(x=x, y=high, mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=low, mode="lines", line=dict(width=0), fill="tonexty", name=name,
                             fillcolor=f"rgba({rgb},{alpha})", hoverinfo="skip"))


def line(x: list, y: list, name: str, color: str, **kwargs: Any) -> go.Scatter:
    style_args = {"color": color, "width": 2, **kwargs.pop("line", {})}
    return go.Scatter(x=x, y=y, name=name, line=style_args, mode="lines", **kwargs)


def fan(x: list, q: dict[str, list], title: str, unit: str) -> go.Figure:
    fig = go.Figure()
    band(fig, x, q["p10"], q["p90"], "P10-P90", BLUE, 0.16)
    band(fig, x, q["p25"], q["p75"], "P25-P75", BLUE, 0.30)
    fig.add_trace(line(x, q["p50"], "P50", BLUE))
    fig.add_trace(line(x, q["p80"], "P80", BLUE, line={"dash": "dot", "width": 1}))
    return style(fig, title, unit, 400)


def as_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


# ---------------------------------------------------------------------- tabs
def tab_data(health: dict[str, Any]) -> None:
    st.subheader("Data and structural breaks")
    defaults = SETTINGS["data"]
    with st.form("generate"):
        a, b, c = st.columns(3)
        capacity = a.number_input("Property capacity (rooms)", 50, 2000, int(defaults["capacity"]))
        seed = b.number_input("Random seed", 0, 10_000, int(defaults["seed"]))
        history = c.number_input("History days", 120, int(defaults["n_stay_days"]) - 30,
                                 int(defaults["history_days"]))
        a, b, c = st.columns(3)
        renovation = a.checkbox("Renovation", True)
        ren_start = a.number_input("Renovation start day", 0, 360, defaults["renovation"]["start_day"])
        competitor = b.checkbox("Competitor entry", True)
        comp_start = b.number_input("Competitor start day", 0, 360, defaults["competitor"]["start_day"])
        events = c.checkbox("Citywide events", True)
        c.caption(f"Event start days: {defaults['events']['start_days']}")
        submitted = st.form_submit_button("Generate data", type="primary")
    if submitted:
        result = run("Generating booking snapshots...", "POST", "/api/data/generate", json={
            "capacity": capacity, "seed": seed, "history_days": history,
            "renovation": {"enabled": renovation, "start_day": ren_start},
            "competitor": {"enabled": competitor, "start_day": comp_start},
            "events": {"enabled": events}})
        if result:
            for key in ("nightly", "forecast", "scenario", "flow"):
                st.session_state.pop(key, None)
            st.session_state.flash = (f"Generated {result['rows']:,} observed snapshots, "
                                      f"as of {result['as_of_date']}. Train a model next.")
            st.rerun()
    if message := st.session_state.pop("flash", None):
        st.success(message)
    if not health["data_ready"]:
        st.info("No dataset yet. Generate one to begin.")
        return

    choice = st.selectbox("Segment", ["All", *SEGMENTS], key="data_segment")
    summary = run("Loading...", "GET", "/api/data/summary", params={"segment": choice})
    if not summary:
        return
    fig = go.Figure()
    for name, curve in summary["booking_curves"].items():
        fig.add_trace(line(summary["lead_times"], curve, name, COLORS[name]))
    fig.update_xaxes(title="Days before arrival", autorange="reversed")
    show(style(fig, "Average on-the-books curve (past stay dates)", "Rooms on books"), "curves")

    heat = summary["heatmap"]
    values = np.array(heat["values"], dtype=float).T
    limit = float(np.nanpercentile(np.abs(values), 98)) or 1.0
    fig = go.Figure(go.Heatmap(
        x=heat["stay_dates"], y=summary["lead_times"], z=values, zmin=-limit, zmax=limit,
        colorscale=[[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#1757ac"]],
        colorbar=dict(title="Net rooms")))
    fig.update_yaxes(title="Days before arrival")
    show(style(fig, "Net pickup by stay date and lead time (blank = not yet observed)",
               "Days before arrival", 420).update_layout(hovermode="closest"), "heatmap")

    dates = summary["dates"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        vertical_spacing=0.06)
    fig.add_trace(line(dates, summary["rooms_on_books"], "Rooms on books", BLUE), row=1, col=1)
    fig.add_trace(line(dates, summary["capacity"], "Capacity", GRAY, line={"dash": "dash"}),
                  row=1, col=1)
    for key, name, color in (("renovation_flag", "Renovation", "#dc3c3d"),
                             ("competitor_entry_flag", "Competitor", "#f47230"),
                             ("citywide_event_flag", "Citywide event", "#6a4ce2")):
        y = [name if v else None for v in summary[key]]
        fig.add_trace(go.Scatter(x=dates, y=y, mode="markers", name=name,
                                 marker=dict(color=color, symbol="square", size=8)), row=2, col=1)
    fig.add_vline(x=summary["as_of_date"], line_dash="dot", line_color=GRAY)
    show(style(fig, "Structural break timeline (dotted line = as-of date)", "Rooms", 440), "breaks")
    st.caption("Share of observed daily snapshots with zero bookings (sparsity): "
               + ", ".join(f"{k} {v:.0%}" for k, v in summary["zero_pickup_share"].items()))


def tab_train(health: dict[str, Any]) -> None:
    st.subheader("Model training and posterior diagnostics")
    hw = health["hardware"]
    a, b, c, d = st.columns(4)
    a.metric("Compute backend", hw["backend"].upper())
    b.metric("Device", hw["device_name"])
    c.metric("VRAM (GB)", hw["vram_gb"] or "n/a")
    d.metric("JAX", hw["jax"]["version"])
    if not health["data_ready"]:
        st.info("Generate data on the first tab before training.")
        return
    label = "GPU" if hw["gpu_available"] else "CPU"
    mode = st.radio("Inference", ["svi", "nuts"], horizontal=True, format_func=lambda m: (
        f"{label} SVI (fast)" if m == "svi" else f"{label} NUTS MCMC (precise, slower)"))
    backtest = st.checkbox("Run rolling-origin backtest (uses SVI)", True)
    if st.button("Train models", type="primary"):
        if mode == "svi":
            result = run("Training...", "POST", "/api/train", json={"mode": mode, "backtest": backtest})
        else:
            result = run("Queuing NUTS...", "POST", "/api/train",
                         json={"mode": mode, "backtest": backtest})
            if result:
                with st.spinner("NUTS is sampling; this can take several minutes..."):
                    job = result
                    while job["status"] in ("queued", "running"):
                        time.sleep(3)
                        job = api("GET", f"/api/train/{result['job_id']}")
                if job["status"] == "failed":
                    st.error(job["error"])
                    result = None
        if result:
            st.session_state.pop("forecast", None)
            st.session_state.pop("flow", None)
            st.session_state.flash_train = "Training complete."
            st.rerun()
    if message := st.session_state.pop("flash_train", None):
        st.success(message)
    if not health["model_ready"]:
        st.info("No trained model yet.")
        return

    diag = run("Loading diagnostics...", "GET", "/api/model/diagnostics")
    if not diag:
        return
    st.caption(f"{diag['mode'].upper()} model trained {diag['trained_at']} on {diag['backend']}: "
               f"Kalman {diag['kalman_seconds']}s, Bayesian {diag['bayes_seconds']}s, "
               f"total {diag['train_seconds']}s.")
    metrics = diag["metrics"]
    if "segment_date" in metrics:
        prop, base = metrics["property_date"], metrics["baseline_pickup"]["property_date"]
        a, b, c, d = st.columns(4)
        a.metric("WAPE (property)", f"{prop['wape']:.1%}")
        b.metric("Baseline pickup WAPE", f"{base['wape']:.1%}")
        c.metric("CRPS (rooms)", f"{prop['crps']:.1f}")
        d.metric("90% interval coverage", f"{prop['coverage_90']:.0%}")
        if prop["wape"] > base["wape"]:
            st.warning("The model does not beat the additive pickup baseline on point error in "
                       "this backtest. Its added value here is the calibrated uncertainty.")
        st.dataframe(pd.DataFrame({"segment x date": metrics["segment_date"],
                                   "property x date": prop}).T.round(3), width="stretch")
    if diag["mode"] == "nuts":
        info = diag["diagnostics"]
        st.write(f"Divergences: {info['divergences']} | max R-hat: {info['max_r_hat']:.3f} | "
                 f"min effective sample size: {info['min_n_eff']:.0f}")
        if info["divergences"] or info["max_r_hat"] > 1.05:
            st.warning("Sampler diagnostics are not clean; treat the intervals with caution.")
    else:
        trace = diag["diagnostics"]["loss_trace"][5:]
        fig = go.Figure(line(list(range(len(trace))), trace, "ELBO loss", BLUE))
        show(style(fig, "SVI loss (after warm-up)", "Negative ELBO", 280), "loss")
    st.dataframe(pd.DataFrame(diag["diagnostics"]["parameters"]).T.round(3), width="stretch")

    curves = diag["curves"]
    left, right = st.columns(2)
    segment = left.selectbox("Lead-time curve for segment", SEGMENTS, index=3)
    item, x = curves["segments"][segment], curves["lead_mid"]
    fig = go.Figure()
    band(fig, x, item["p10"], item["p90"], "Posterior P10-P90", COLORS[segment], 0.25)
    fig.add_trace(line(x, item["p50"], "Posterior median", COLORS[segment]))
    fig.add_trace(go.Scatter(x=x, y=item["raw_rate"], mode="markers", name="Unpooled mean",
                             marker=dict(color=GRAY, size=8)))
    fig.update_xaxes(title="Days before arrival", autorange="reversed")
    with left:
        show(style(fig, f"{segment}: daily booking rate by lead", "Rooms per day"), "leadcurve")
    fig = go.Figure()
    top = 0.0
    for name, data in curves["segments"].items():
        top = max(top, max(data["raw_rate"]))
        fig.add_trace(go.Scatter(x=data["raw_rate"], y=data["p50"], mode="markers", name=name,
                                 marker=dict(color=COLORS[name], size=8)))
    fig.add_trace(line([0, top], [0, top], "No shrinkage", GRAY, line={"dash": "dash", "width": 1}))
    fig.update_xaxes(title="Unpooled rooms per day")
    with right:
        show(style(fig, "Hierarchical shrinkage by segment and lead", "Pooled rooms per day")
             .update_layout(hovermode="closest"), "shrink")
    st.caption("The pooled curve averages out day-of-week and breaks, so some distance from the "
               "unpooled mean reflects those effects as well as shrinkage.")


def tab_kalman(health: dict[str, Any]) -> None:
    st.subheader("Nightly Kalman pickup monitor")
    if not health["model_ready"]:
        st.info("Train a model first.")
        return
    tomorrow = as_date(health["as_of_date"]) + dt.timedelta(days=1)
    st.write(f"Models are current to **{health['as_of_date']}**. Next snapshot: **{tomorrow}**.")
    with st.form("nightly_form"):
        a, b = st.columns(2)
        multiplier = a.slider("Pickup shock multiplier (1 = as expected)", 0.0, 8.0, 3.0, 0.5)
        segment = b.selectbox("Segment to shock", ["All", *SEGMENTS])
        submitted = st.form_submit_button("Ingest tonight's snapshot", type="primary")
    if submitted:
        result = run("Updating filter...", "POST", "/api/kalman/nightly-update",
                     json={"shock_multiplier": multiplier, "segment": segment})
        if result:
            st.session_state.nightly = result
            st.session_state.pop("forecast", None)
            st.rerun()
    result = st.session_state.get("nightly")
    if not result:
        return
    a, b, c = st.columns(3)
    a.metric("Snapshot ingested", result["snapshot_date"])
    b.metric("Filter update (ms)", result["update_ms"])
    c.metric("Series updated", f"{result['series_updated']:,}")
    x = result["stay_dates"]
    fig = go.Figure()
    fig.add_trace(line(x, result["before_mean"], "Before", GRAY, line={"dash": "dash"}))
    fig.add_trace(line(x, result["after_mean"], "After", BLUE))
    show(style(fig, "Kalman expected rooms at arrival, before vs after", "Rooms"), "shift")
    shift = np.array(result["after_mean"]) - np.array(result["before_mean"])
    fig = go.Figure(go.Bar(x=x, y=shift, name="Shift",
                           marker_color=[BLUE if v >= 0 else "#dc3c3d" for v in shift]))
    show(style(fig, "Forecast shift by stay date", "Rooms", 280), "shiftbar")
    st.dataframe(pd.DataFrame(result["top_movers"]), width="stretch", hide_index=True)

    movers = result["top_movers"]
    if movers:
        pick = st.selectbox("State trace for a top mover", range(len(movers)), format_func=lambda i: (
            f"{movers[i]['stay_date']} - {movers[i]['segment']}"))
        trace = run("Loading trace...", "GET", "/api/kalman/trace", params={
            "stay_date": movers[pick]["stay_date"], "segment": movers[pick]["segment"]})
        if trace:
            lead = trace["lead_time"]
            fig = go.Figure()
            band(fig, lead, trace["lower"], trace["upper"], "Filtered 80% state band", BLUE, 0.18)
            fig.add_trace(line(lead, trace["filtered"], "Filtered / projected", BLUE))
            fig.add_trace(line(lead, trace["smoothed"], "Smoothed", ORANGE))
            fig.add_trace(go.Scatter(x=lead, y=trace["observed"], mode="markers", name="Observed",
                                     marker=dict(color=GRAY, size=8)))
            fig.update_xaxes(title="Days before arrival", autorange="reversed")
            show(style(fig, "Daily arrivals: observed and latent state", "Rooms per day"), "trace")


def tab_forecast(health: dict[str, Any]) -> None:
    st.subheader("Probabilistic room nights and revenue")
    if not health["model_ready"]:
        st.info("Train a model first.")
        return
    first = as_date(health["as_of_date"]) + dt.timedelta(days=1)
    with st.form("forecast_form"):
        a, b, c, d = st.columns(4)
        start = a.date_input("Start date", first)
        end = b.date_input("End date", first + dt.timedelta(days=59))
        segment = c.selectbox("Segment", ["All", *SEGMENTS], key="fc_segment")
        lead = d.number_input("Lead time (-1 = totals at arrival)", -1, 120, -1)
        submitted = st.form_submit_button("Run forecast", type="primary")
    if submitted:
        body = {"start_date": str(start), "end_date": str(end), "segment": segment,
                "lead_time": None if lead < 0 else int(lead)}
        result = run("Sampling the posterior...", "POST", "/api/forecast", json=body)
        if result:
            st.session_state.forecast = result
            st.session_state.forecast_segment = segment
    result = st.session_state.get("forecast")
    if not result:
        return
    chosen = st.session_state.forecast_segment
    bucket = result["lead_bucket"]
    what = (f"net pickup at lead {bucket['lead_low']}-{bucket['lead_high']} days" if bucket
            else "at arrival")
    total = result["window_total"]
    a, b, c, d = st.columns(4)
    a.metric("Property room nights P50", f"{total['room_nights']['p50']:,.0f}")
    b.metric("Property room nights P90", f"{total['room_nights']['p90']:,.0f}")
    c.metric("Property revenue P50", f"${total['revenue']['p50']:,.0f}")
    d.metric("Property revenue P90", f"${total['revenue']['p90']:,.0f}")

    st.caption("Forecasts are of unconstrained demand net of cancellations, so they can exceed "
               "capacity.")
    records = pd.DataFrame([{
        "stay_date": r["stay_date"], "segment": r["segment"], "on_books": r["rooms_on_books"],
        **{f"rooms_{k}": v for k, v in r["room_nights"].items()},
        **{f"revenue_{k}": v for k, v in r["revenue"].items()},
        "expected_adr": r["expected_adr"]} for r in result["records"]])
    if chosen == "All":
        series, who = result["property"], "Property"
    else:
        series, who = result["records"], chosen
    x = [r["stay_date"] for r in series]
    for key, title, unit in (("room_nights", "room nights", "Rooms"), ("revenue", "revenue", "USD")):
        q = {k: [r[key][k] for r in series] for k in series[0][key]}
        fig = fan(x, q, f"{who} {title} {what}", unit)
        if key == "room_nights" and chosen == "All" and not bucket:
            fig.add_trace(line(x, [r["capacity"] for r in series], "Capacity", GRAY,
                               line={"dash": "dash"}))
        show(fig, f"fan_{key}")

    left, right = st.columns(2)
    flow = result["waterfall"]
    fig = go.Figure(go.Waterfall(
        x=["On books", "Future bookings", "Cancellations", "Expected revenue"],
        measure=["absolute", "relative", "relative", "total"],
        y=[flow["on_books"], flow["future_bookings"], flow["cancellations"], 0],
        increasing=dict(marker_color=BLUE), decreasing=dict(marker_color="#dc3c3d"),
        totals=dict(marker_color=GRAY)))
    with left:
        show(style(fig, "Revenue bridge, whole property", "USD"), "waterfall")
    mix = records.groupby(["stay_date", "segment"])["rooms_mean"].sum().unstack()
    fig = go.Figure([go.Bar(x=mix.index, y=mix[s], name=s, marker_color=COLORS[s])
                     for s in SEGMENTS if s in mix])
    with right:
        show(style(fig.update_layout(barmode="relative"), "Segment mix (expected rooms)", "Rooms"),
             "mix")
    st.dataframe(records, width="stretch", hide_index=True)
    st.download_button("Download CSV", records.to_csv(index=False), "forecast.csv", "text/csv")


def tab_scenario(health: dict[str, Any]) -> None:
    st.subheader("Overbooking and scenario simulator")
    if not health["model_ready"]:
        st.info("Train a model first.")
        return
    first = as_date(health["as_of_date"]) + dt.timedelta(days=1)
    st.markdown("#### Risk-adjusted overbooking and group displacement")
    with st.form("overbooking_form"):
        a, b, c, d = st.columns(4)
        stay = a.date_input("Stay date", first + dt.timedelta(days=14))
        walk = b.number_input("Cost per walked guest ($)", 1.0, 5000.0,
                              float(SETTINGS["overbooking"]["walk_cost"]))
        spoil = c.number_input("Cost per empty room ($)", 1.0, 5000.0,
                               float(SETTINGS["overbooking"]["spoil_cost"]))
        group = d.number_input("Group request (rooms)", 1, 500, 30)
        submitted = st.form_submit_button("Calculate overbooking", type="primary")
    if submitted:
        result = run("Calculating...", "POST", "/api/forecast", json={
            "start_date": str(stay), "end_date": str(stay), "walk_cost": walk,
            "spoil_cost": spoil, "group_size": int(group)})
        if result:
            st.session_state.overbooking = result["property"][0]
    item = st.session_state.get("overbooking")
    if item:
        over, disp = item["overbooking"], item["displacement"]
        a, b, c, d = st.columns(4)
        a.metric("Recommended buffer (rooms)", over["recommended_buffer"])
        b.metric("Walk probability", f"{over['walk_probability']:.1%}")
        c.metric("P(demand > capacity)", f"{over['prob_demand_exceeds_capacity']:.1%}")
        d.metric("Expected show rate", f"{over['expected_show_rate']:.1%}")
        st.write(f"For {item['stay_date']}: a {disp['group_size']}-room group displaces "
                 f"{disp['expected_rooms_displaced']} transient rooms on average, so its rate should "
                 f"be at least **${disp['minimum_group_adr']:,.2f}** to break even on room revenue.")
        curve = over["cost_curve"]
        fig = go.Figure(line(curve["buffer"], curve["cost"], "Expected cost", BLUE))
        fig.add_vline(x=over["optimal_buffer_if_demand"], line_dash="dot", line_color=GRAY)
        fig.update_xaxes(title="Overbooking buffer (rooms)")
        show(style(fig, "Cost if the house fills (dotted = cost-minimising buffer)", "USD", 300),
             "cost")

    st.markdown("#### Structural break what-if")
    with st.form("scenario_form"):
        a, b, c = st.columns(3)
        kind = a.selectbox("Break", ["citywide_event", "renovation", "competitor_entry"])
        begin = b.date_input("Break start", first + dt.timedelta(days=20))
        days = c.number_input("Duration (days)", 1, 180, 30)
        submitted = st.form_submit_button("Simulate scenario", type="primary")
    if submitted:
        result = run("Simulating...", "POST", "/api/simulate-break", json={
            "break_type": kind, "start_date": str(begin), "duration_days": int(days)})
        if result:
            st.session_state.scenario = result
    result = st.session_state.get("scenario")
    if not result:
        return
    impact = result["impact"]
    a, b = st.columns(2)
    a.metric("Change in room nights (difference of window P50s)",
             f"{impact['room_nights']['p50']:+,.0f}")
    b.metric("Change in revenue (difference of window P50s)", f"{'-' if impact['revenue']['p50'] < 0 else '+'}${abs(impact['revenue']['p50']):,.0f}")
    x = result["stay_dates"]
    for key, title, unit in (("room_nights", "Room nights", "Rooms"), ("revenue", "Revenue", "USD")):
        fig = go.Figure()
        for name, color in (("baseline", GRAY), ("scenario", ORANGE)):
            q = result[name][key]
            band(fig, x, q["p10"], q["p90"], f"{name} P10-P90", color, 0.2)
            fig.add_trace(line(x, q["p50"], f"{name} P50", color))
        show(style(fig, f"{title}: baseline vs scenario", unit), f"scenario_{key}")
    st.caption("Bayesian model only. Effects are associations learned from synthetic history, "
               "not a causal estimate for a real property.")


def main() -> None:
    st.set_page_config(page_title="Hospitality Demand Forecasting", layout="wide")
    st.title("Hospitality State Space & Bayesian Demand Forecasting")
    try:
        health = api("GET", "/api/health")
    except ApiError as exc:
        st.error(str(exc))
        st.session_state.pop("backend", None)
        st.stop()
    url, embedded = backend()
    hw = health["hardware"]
    with st.sidebar:
        st.header("System")
        st.write(f"**Backend:** {hw['backend']}")
        st.write(f"**Device:** {hw['device_name']}")
        st.write(f"**VRAM:** {hw['vram_gb']} GB")
        st.write(f"**GPU available:** {'yes' if hw['gpu_available'] else 'no'}")
        if hw["host_gpu"] and not hw["gpu_available"]:
            st.caption("A GPU is present but JAX is running on CPU. Run under WSL2 for CUDA.")
        st.write(f"**API:** {'embedded' if embedded else 'external'} ({url})")
        st.write(f"**Data:** {'ready' if health['data_ready'] else 'none'}")
        st.write(f"**Model:** {health['model']['mode'] if health['model'] else 'none'}")
        st.write(f"**As of:** {health['as_of_date'] or 'n/a'}")
    tabs = st.tabs(["1. Data & Breaks", "2. Training & Diagnostics", "3. Nightly Kalman",
                    "4. Forecast Fan Charts", "5. Overbooking & Scenarios",
                    "6. End-to-End Flow"])
    for tab, render in zip(tabs, (tab_data, tab_train, tab_kalman, tab_forecast, tab_scenario)):
        with tab:
            render(health)
    with tabs[-1]:
        flow_tab.render(health, run)


main()
