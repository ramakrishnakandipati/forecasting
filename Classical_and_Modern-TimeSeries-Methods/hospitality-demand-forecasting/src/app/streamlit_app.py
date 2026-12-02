"""Revenue-management workbench: end-to-end flow and analysis tabs over the Flask API, with local inference fallback."""
import os
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from src.app import flow_tab  # noqa: E402
from src.config import METRICS_DIR  # noqa: E402
from src.utils.logger import read_events  # noqa: E402

API_URL = os.environ.get("API_URL", "http://127.0.0.1:5000")
BLUE, ORANGE, GREEN, RED, GREY = "#2563eb", "#ea580c", "#059669", "#dc2626", "#6b7280"
SEGMENT_COLORS = [BLUE, ORANGE, GREEN, "#7c3aed"]
METRICS = {"WMAPE": "wmape", "Forecast Bias (MPE)": "bias_mpe",
           "Pickup Skill Score": "skill_score", "Pinball Loss": "pinball"}

st.set_page_config(page_title="Hospitality Demand Forecasting", page_icon="🏨", layout="wide")


class ApiError(RuntimeError):
    pass


@st.cache_resource(show_spinner="Loading local models (API offline)…")
def local_service():
    from src.api.inference import InferenceService
    return InferenceService()


def api_online() -> bool:
    try:
        return requests.get(f"{API_URL}/api/v1/health", timeout=3).ok
    except requests.RequestException:
        return False


def call(name: str, payload: dict | None = None) -> dict:
    """Call the Flask API; fall back to the same inference service in-process if unreachable."""
    path = {"trajectory": "forecast/trajectory", "batch": "forecast/batch", "flow": "forecast/flow"}.get(name, name)
    url = f"{API_URL}/api/v1/{path}"
    try:
        response = requests.get(url, timeout=60) if payload is None else requests.post(url, json=payload, timeout=60)
    except requests.RequestException:
        from src.api import schemas
        from src.api.inference import ForecastError
        service = local_service()
        try:
            if name == "trajectory":
                return service.trajectory(schemas.TrajectoryRequest(**payload))
            if name == "flow":
                return service.flow(schemas.FlowRequest(**payload))
            if name == "batch":
                return service.batch(schemas.BatchRequest(**payload))
            return getattr(service, name)()
        except (ForecastError, ValueError) as exc:
            raise ApiError(str(exc)) from exc
    if not response.ok:
        raise ApiError(f"{response.status_code}: {response.json().get('details', response.text)}")
    return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def cached(name: str, payload: dict | None = None) -> dict:
    return call(name, payload)


def style(fig: go.Figure, height: int = 420, **layout) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.12, x=0), **layout)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key)


def selectors(prefix: str, meta: dict, scenario: dict):
    """Property / segment / date / lead pickers, reset whenever the scenario changes."""
    names = [p["property_id"] for p in meta["properties"]]
    k = f"{prefix}_{scenario['name']}"
    c1, c2, c3, c4 = st.columns(4)
    prop = c1.selectbox("Property", names, index=names.index(scenario["property_id"]), key=f"{k}_p")
    seg = c2.selectbox("Market segment", meta["market_segments"],
                       index=meta["market_segments"].index(scenario["market_segment"]), key=f"{k}_s")
    day = c3.date_input("Stay date", date.fromisoformat(scenario["stay_date"]),
                        min_value=date.fromisoformat(meta["min_stay_date"]),
                        max_value=date.fromisoformat(meta["max_stay_date"]), key=f"{k}_d")
    lead = c4.slider("Lead-time cutoff t (days)", 1, 90, scenario["current_lead_time"], key=f"{k}_t")
    return {"property_id": prop, "market_segment": seg, "stay_date": day.isoformat(), "current_lead_time": lead}


# ---------------------------------------------------------------------- tabs
def tab_curve(meta, scenario):
    base = selectors("curve", meta, scenario)
    model = st.selectbox("Model", meta["models"], key="curve_model")
    res = cached("trajectory", {**base, "model_name": model})
    hist, traj = pd.DataFrame(res["history"]), pd.DataFrame(res["trajectory"])
    c = st.columns(4)
    c[0].metric("On the books now", f"{res['current_otb_rooms']:.0f} rooms")
    c[1].metric(f"{model} final demand (P50)", f"{res['unconstrained_demand_p50']:.1f}",
                f"{res['unconstrained_demand_p50'] - res['mult_pickup_final']:+.1f} vs mult. pickup")
    c[2].metric("Property occupancy forecast", f"{res['property_occupancy_pct']:.1f}%")
    c[3].metric("Actual final", "n/a" if res["actual_final"] is None else f"{res['actual_final']:.0f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=traj.lead_time, y=traj.p90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=traj.lead_time, y=traj.p10, fill="tonexty", fillcolor="rgba(37,99,235,0.18)",
                             line=dict(width=0), name="P10–P90"))
    fig.add_trace(go.Scatter(x=hist.lead_time, y=hist.otb_rooms, name="Historical OTB", line=dict(color=GREY, width=3)))
    fig.add_trace(go.Scatter(x=traj.lead_time, y=traj.p50, name=f"{model} P50", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=traj.lead_time, y=traj.mult_pickup, name="Multiplicative pickup",
                             line=dict(color=ORANGE, dash="dash")))
    fig.add_trace(go.Scatter(x=traj.lead_time, y=traj.fourier, name="Fourier baseline",
                             line=dict(color=GREEN, dash="dot")))
    if res["actual_final"] is not None:
        fig.add_trace(go.Scatter(x=traj.lead_time, y=traj.actual, name="Actual (known later)",
                                 line=dict(color="black", width=1)))
    fig.add_vline(x=res["current_lead_time"], line_dash="dot", line_color=GREY)
    top = max(traj.p90.max(), traj.mult_pickup.max(), hist.otb_rooms.max())
    if res["capacity"] <= 2.5 * top:
        fig.add_hline(y=res["capacity"], line_color=RED, annotation_text=f"Property capacity {res['capacity']}")
    else:
        fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.98, showarrow=False, font=dict(color=RED),
                           text=f"Property capacity {res['capacity']} rooms (above axis range)")
    fig.update_xaxes(title="Days to arrival", autorange="reversed")
    fig.update_yaxes(title="Room nights")
    show(style(fig, 430), "curve_fan")
    note = {"training": "This stay date is inside the production training window, so fit is optimistic. "
                        "See the Benchmark tab for out-of-sample accuracy.",
            "calibration": "This stay date was not used to fit model weights (it calibrated intervals and blending).",
            "future": "Future date: the booking curve is a calendar-based synthetic placeholder."}
    st.caption(note[res["data_status"]])
    if res["sold_out_lead"] is not None:
        st.caption(f"The property sold out {res['sold_out_lead']} days before arrival, so the actual curve is capped "
                   "there. The forecast is of unconstrained demand and can sit above it.")


def tab_pricing(meta, scenario):
    base = {k: scenario[k] for k in ("property_id", "market_segment", "stay_date", "current_lead_time")}
    ref = cached("trajectory", {**base, "model_name": "ensemble"})
    capacity, k = ref["capacity"], f"price_{scenario['name']}"
    st.caption(f"{base['property_id']} · {base['market_segment']} · {base['stay_date']} · t = {base['current_lead_time']}"
               " (change the scenario in the sidebar)")
    c1, c2, c3, c4 = st.columns(4)
    ref_bar = float(round(ref["published_bar"]))
    bar = c1.slider("Published BAR ($)", float(round(ref_bar * 0.6)), float(round(ref_bar * 1.6)), ref_bar, 1.0,
                    key=f"{k}_bar")
    ref_otb = int(round(ref["current_otb_rooms"]))
    otb = c2.slider("Current OTB rooms", 0, int(min(capacity, max(2 * ref_otb, 40))), ref_otb, key=f"{k}_otb")
    event = c3.toggle("Event / compression flag", value=bool(ref["event_flag"]), key=f"{k}_event")
    model = c4.selectbox("Model", meta["models"], key=f"{k}_model")
    adr_now = ref["current_otb_revenue"] / max(ref["current_otb_rooms"], 1)
    changes = {}  # send only what the user moved, so the untouched view matches the stored baseline
    if bar != ref_bar:
        changes["published_bar"] = bar
    if otb != ref_otb:
        changes.update(current_otb_rooms=otb, current_otb_revenue=otb * adr_now)
    if event != bool(ref["event_flag"]):
        changes["event_flag"] = int(event)
    res = cached("trajectory", {**base, "model_name": model, "include_bar_sweep": True, **changes})
    m = st.columns(4)
    for col, label, key, fmt in (
            (m[0], "Final occupancy (property)", "property_occupancy_pct", "{:.1f}%"),
            (m[1], "Forecast pickup rooms (segment)", "pickup_rooms", "{:.1f}"),
            (m[2], "Marginal pickup ADR", "marginal_adr", "${:,.2f}"),
            (m[3], "Total stay-date revenue (segment)", "total_revenue", "${:,.0f}")):
        delta = res[key] - ref[key]
        unchanged = abs(delta) < 0.05
        col.metric(label, fmt.format(res[key]), "no change vs baseline" if unchanged else f"{delta:+,.1f} vs baseline",
                   delta_color="off" if unchanged else "normal")

    left, right = st.columns(2)
    hist = pd.DataFrame(res["compression_history"])
    fig = go.Figure(go.Scatter(x=hist.occupancy_pct, y=hist.adr, mode="markers", name="Last 365 stay dates",
                               marker=dict(color=GREY, opacity=0.45)))
    fig.add_trace(go.Scatter(x=[res["property_occupancy_pct"]], y=[res["total_revenue"] / max(res["final_rooms"], 1)],
                             mode="markers", name="This scenario",
                             marker=dict(color=RED, size=14, symbol="star")))
    fig.update_xaxes(title="Property occupancy (%)")
    fig.update_yaxes(title="Segment ADR ($)")
    with left:
        st.markdown("**ADR vs occupancy compression (historical)**")
        show(style(fig, 330), "price_compression")
    sweep = pd.DataFrame(res["bar_sweep"])
    fig2 = go.Figure(go.Scatter(x=sweep.published_bar, y=sweep.total_revenue, name="Segment revenue ($)",
                                line=dict(color=BLUE, width=3)))
    fig2.add_trace(go.Scatter(x=sweep.published_bar, y=sweep.final_rooms, name="Segment room nights", yaxis="y2",
                              line=dict(color=ORANGE, width=3)))
    fig2.add_vline(x=bar, line_dash="dot", line_color=GREY)
    fig2.update_layout(yaxis=dict(title="Revenue ($)"), yaxis2=dict(title="Room nights", overlaying="y", side="right", rangemode="tozero"),
                       xaxis=dict(title="Published BAR ($)"))
    with right:
        st.markdown("**Model sensitivity to BAR**")
        show(style(fig2, 330), "price_sweep")
    st.caption("The BAR sweep shows how the fitted models respond to price. Historical prices rose with demand, "
               "so this is not a causal price-elasticity estimate and should not be used to set rates on its own.")


def tab_benchmarks():
    data = cached("benchmarks")
    table = pd.DataFrame(data["metrics"])
    c1, c2 = st.columns(2)
    label = c1.radio("Metric", list(METRICS), horizontal=True)
    target = c2.radio("Scored against", ["unconstrained_truth", "observed"], horizontal=True)
    metric = METRICS[label]
    view = table[table.target == target]
    scale = dict(colorscale="RdBu", zmid=0) if metric in ("skill_score", "bias_mpe") else dict(colorscale="Blues")

    def heat(frame, column, key, title):
        grid = frame.pivot_table(index="model", columns=column, values=metric)
        if column == "lead_time":
            grid = grid[sorted(grid.columns, reverse=True)]
            grid.columns = [f"t={int(c)}" for c in grid.columns]
        fig = go.Figure(go.Heatmap(z=grid.values, x=list(grid.columns), y=list(grid.index),
                                   texttemplate="%{z:.3f}", **scale))
        st.markdown(f"**{title}**")
        show(style(fig, 330), key)

    left, right = st.columns(2)
    with left:
        heat(view[view.scope == "lead"], "lead_time", "heat_lead", f"{label} by lead time")
    seg = view[view.scope == "segment"].groupby(["model", "market_segment"], as_index=False)[metric].mean()
    with right:
        heat(seg, "market_segment", "heat_seg", f"{label} by segment (mean over leads)")
    fig = go.Figure()
    lead = view[view.scope == "lead"]
    for model, g in lead.groupby("model", sort=False):
        g = g.sort_values("lead_time", ascending=False)
        fig.add_trace(go.Bar(x=[f"t={int(v)}" for v in g.lead_time], y=g[metric], name=model))
    fig.update_layout(barmode="group", yaxis_title=label)
    show(style(fig, 360), "bench_bars")
    summary = data["run_summary"]
    st.caption(f"Rolling-origin backtest: {summary['folds']} folds × {summary['test_days_per_fold']} stay dates. "
               "Skill = 1 − WMAPE(model) / WMAPE(multiplicative pickup). Bias = Σ(pred − actual) / Σ actual.")


def tab_portfolio(meta):
    names = [p["property_id"] for p in meta["properties"]]
    c1, c2, c3, c4 = st.columns(4)
    prop = c1.selectbox("Property", names, key="port_prop")
    last = date.fromisoformat(meta["last_history_date"])
    start = c2.date_input("First stay date", last - timedelta(days=27),
                          min_value=date.fromisoformat(meta["min_stay_date"]),
                          max_value=date.fromisoformat(meta["max_stay_date"]) - timedelta(days=13))
    lead = c3.select_slider("Lead-time cutoff", meta["eval_leads"][::-1], value=14, key="port_lead")
    method = c4.selectbox("Reconciliation", ["mint", "bottom_up"])
    res = cached("batch", {"property_id": prop, "start_date": start.isoformat(), "n_days": 14,
                           "current_lead_time": lead, "reconciliation": method})
    rows, agg = pd.DataFrame(res["rows"]), pd.DataFrame(res["aggregates"])
    fig = go.Figure()
    for color, (segment, g) in zip(SEGMENT_COLORS, rows.groupby("market_segment", sort=False)):
        fig.add_trace(go.Bar(x=g.stay_date, y=g.reconciled_rooms, name=segment, marker_color=color))
    prop_agg = agg[agg.level == "property"]
    fig.add_trace(go.Scatter(x=prop_agg.stay_date, y=prop_agg.base_rooms, name="Independent property forecast",
                             mode="lines+markers", line=dict(color="black", dash="dot")))
    fig.add_hline(y=res["capacity"], line_color=RED, annotation_text=f"Capacity {res['capacity']}")
    fig.update_layout(barmode="stack", yaxis_title="Unconstrained room nights")
    show(style(fig, 380), "port_stack")
    totals = rows.groupby("stay_date")[["reconciled_rooms", "sellable_rooms", "total_revenue"]].sum()
    check = totals.join(prop_agg.set_index("stay_date")[["base_rooms", "bottom_up_rooms", "reconciled_rooms"]],
                        rsuffix="_property")
    check["coherence_gap"] = check.reconciled_rooms - check.reconciled_rooms_property
    k = st.columns(3)
    k[0].metric("14-day sellable room nights", f"{totals.sellable_rooms.sum():,.0f}")
    k[1].metric("14-day room revenue", f"${totals.total_revenue.sum():,.0f}")
    k[2].metric("Max segment-vs-property gap", f"{check.coherence_gap.abs().max():.4f} rooms")
    st.dataframe(check.round(2), width="stretch", height=240)
    st.download_button("Download forecast CSV", rows.to_csv(index=False).encode(),
                       f"{prop}_{start}_t{lead}_{method}.csv", "text/csv")


def tab_telemetry():
    em = pd.read_csv(METRICS_DIR / "unconstraining.csv")
    c1, c2 = st.columns(2)
    prop = c1.selectbox("Property", sorted(em.property_id.unique()), key="em_prop")
    seg = c2.selectbox("Segment", sorted(em.market_segment.unique()), key="em_seg")
    g = em[(em.property_id == prop) & (em.market_segment == seg)]
    left, right = st.columns([3, 2])
    fig = go.Figure()
    for column, name, color in (("observed_censored", "Observed (censored)", ORANGE),
                                ("em_unconstrained", "EM unconstrained", BLUE),
                                ("true_demand", "True demand (synthetic)", GREEN)):
        fig.add_trace(go.Histogram(x=g[column], name=name, marker_color=color, opacity=0.55, nbinsx=30))
    fig.update_layout(barmode="overlay", xaxis_title="Room nights on sold-out dates", yaxis_title="Dates")
    with left:
        st.markdown(f"**Demand distribution on {len(g)} censored dates**")
        show(style(fig, 330), "em_hist")
    with right:
        st.markdown("**Recovery error vs true demand (all series)**")
        errors = {name: (em[col] - em.true_demand).abs().sum() / em.true_demand.sum()
                  for name, col in (("Censored", "observed_censored"), ("EM", "em_unconstrained"))}
        show(style(go.Figure(go.Bar(x=list(errors), y=list(errors.values()), marker_color=[ORANGE, BLUE],
                                    texttemplate="%{y:.1%}")), 330, yaxis_title="WMAPE"), "em_error")
    st.subheader("GPU telemetry")
    health = call("health")
    device = health["device"]
    m = st.columns(4)
    m[0].metric("Device", device["device_name"].replace("NVIDIA GeForce ", ""))
    m[1].metric("VRAM used (whole GPU)", f"{device['vram_used_gb']:.1f} / {device['vram_total_gb']:.1f} GB")
    m[2].metric("Precision", device["precision"], f"CUDA {device['cuda_version']}", delta_color="off")
    m[3].metric("Model artifacts", len(health["loaded_artifacts"]))
    st.subheader("Recent API requests")
    events = pd.DataFrame(read_events("flask_api.jsonl", 300))
    if events.empty:
        st.info("No API requests logged yet.")
        return
    st.caption(f"Median latency {events.latency_ms.median():.0f} ms · p95 {events.latency_ms.quantile(0.95):.0f} ms "
               f"over the last {len(events)} requests")
    st.dataframe(events[["ts", "method", "path", "status", "latency_ms"]].iloc[::-1].head(15),
                 width="stretch", hide_index=True)


def main():
    st.header("🏨 Hospitality Demand Forecasting · RM Workbench")
    online = api_online()
    try:
        meta = cached("metadata")
    except (ApiError, FileNotFoundError) as exc:
        st.error(str(exc))
        return
    with st.sidebar:
        st.header("Scenario")
        names = [s["name"] for s in meta["scenarios"]]
        scenario = meta["scenarios"][names.index(st.radio("Pre-loaded scenarios", names))]
        st.divider()
        if online:
            st.success(f"Flask API online\n\n{API_URL}")
        else:
            st.warning("Flask API offline — using local inference fallback")
        st.caption("All data is synthetic.")
    tabs = st.tabs(["End-to-End Flow", "Booking Curve Explorer", "Revenue & ADR Simulator", "Benchmark Skill Matrix",
                    "Portfolio Reconciliation", "Unconstraining & Telemetry"])
    renderers = [lambda: flow_tab.render(meta, cached, cached("benchmarks")),
                 lambda: tab_curve(meta, scenario), lambda: tab_pricing(meta, scenario), tab_benchmarks,
                 lambda: tab_portfolio(meta), tab_telemetry]
    for tab, render in zip(tabs, renderers):
        with tab:
            try:
                render()
            except (ApiError, FileNotFoundError) as exc:
                st.error(str(exc))


main()
