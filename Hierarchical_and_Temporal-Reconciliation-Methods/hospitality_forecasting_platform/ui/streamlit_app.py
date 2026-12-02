"""Five-tab operational workbench. Talks to the Flask API only (no torch in this process)."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings  # noqa: E402
from ui.flow_tab import render_flow  # noqa: E402

st.set_page_config(page_title="Hospitality Revenue Workbench", layout="wide")

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
HEAT = "Blues"
METHOD_LABELS = {"mint": "MinT shrinkage", "bottom_up": "Bottom-Up", "top_down": "Top-Down"}


def call(path: str, payload: dict | None = None, **params):
    url = f"{settings.API_URL}/api/v1/{path}"
    try:
        if payload is None:
            response = requests.get(url, params=params, timeout=60)
        else:
            response = requests.post(url, json=payload, timeout=120)
    except requests.RequestException:
        st.error(f"Cannot reach the API at {settings.API_URL}. Start it with `python -m api.app`.")
        st.stop()
    if not response.ok:
        st.error(response.json().get("error", response.text))
        st.stop()
    return response.json()


def show(fig: go.Figure, height: int = 340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=48, b=10),
                      legend=dict(orientation="h", y=-0.18, yanchor="top", x=0))
    st.plotly_chart(fig, width="stretch")


def lines(x, series: dict, title: str, y_title: str, capacity: float | None = None) -> go.Figure:
    fig = go.Figure()
    for (name, y), color in zip(series.items(), [BLUE, ORANGE, AQUA]):
        fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=2))
    if capacity is not None:
        fig.add_hline(y=capacity, line=dict(color=GREY, dash="dash"), annotation_text="capacity")
    fig.update_layout(title=title, yaxis_title=y_title, hovermode="x unified")
    return fig


st.title("Hospitality Demand & Revenue Forecasting")
health = call("health")
job = call("train/status")

if not health["artifacts_ready"]:
    st.warning("No trained model yet. Use the **Model & GPU** tab to train one.")

with st.sidebar:
    st.header("Forecast settings")
    method = st.selectbox("Reconciliation method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
    ready = health["artifacts_ready"]
    if ready:
        meta = health["model"]
        origin = date.fromisoformat(meta["forecast_origin"])
        first = origin + pd.Timedelta(days=1)
        last = origin + pd.Timedelta(days=meta["horizon_days"])
        default_end = min(origin + pd.Timedelta(days=30), last)
        chosen = st.date_input("Stay dates", (first, default_end), min_value=first, max_value=last)
        if len(chosen) != 2:
            st.info("Pick an end date.")
            st.stop()
        window = {"start_date": chosen[0].isoformat(), "end_date": chosen[1].isoformat()}
        st.caption(f"Forecast origin {meta['forecast_origin']} · capacity {meta['capacity']} rooms")

tabs = st.tabs(["Property Overview", "Pricing Matrix", "Reconciliation Audit", "What-If Simulator",
                "Model & GPU", "End-to-End Flow"])

with tabs[5]:
    if ready:
        render_flow(call("flow"), show)
    else:
        st.info("Train a model to see the end-to-end flow.")

if ready:
    result = call("forecast", {"method": method, **window})
    nodes = pd.DataFrame(result["records"])
    prop = pd.DataFrame(result["property"])

    # ---- Tab 1 -------------------------------------------------------------------
    with tabs[0]:
        a, b, c, d = st.columns(4)
        a.metric("Average occupancy", f"{prop.occupancy.mean():.1%}")
        b.metric("Average RevPAR", f"${prop.revpar.mean():,.0f}")
        c.metric("Rooms sold (forecast)", f"{prop.rooms_sold.sum():,.0f}")
        d.metric("Peak / High staffing days", int(prop.staffing_level.isin(["Peak", "High"]).sum()))
        show(lines(prop.date, {"Unconstrained demand": prop.unconstrained_demand,
                               "Rooms sold": prop.rooms_sold, "On the books": prop.on_books},
                   "Total property: forecast by stay date", "rooms", result["capacity"]))
        left, right = st.columns(2)
        history = call("history", days=180)
        with left:
            show(lines(history["dates"], {"EM unconstrained": history["unconstrained"],
                                          "Constrained (booked)": history["constrained"]},
                       "History: censored vs. unconstrained demand", "rooms", history["capacity"]))
        with right:
            fig = go.Figure(go.Bar(x=prop.date, y=prop.revpar, marker_color=BLUE, name="RevPAR"))
            fig.update_layout(title="RevPAR by stay date", yaxis_title="$")
            show(fig)
        st.subheader("Staffing alerts")
        alerts = prop[prop.staffing_level.isin(["Peak", "High"])]
        if alerts.empty:
            st.success("No Peak or High occupancy dates in this window.")
        else:
            st.dataframe(alerts[["date", "occupancy", "rooms_sold", "turned_away", "staffing_level",
                                 "staffing_action"]].style.format(
                {"occupancy": "{:.1%}", "rooms_sold": "{:.0f}", "turned_away": "{:.0f}"}),
                width="stretch", hide_index=True)

    # ---- Tab 2 -------------------------------------------------------------------
    with tabs[1]:
        left, right = st.columns(2)
        segment = left.selectbox("Market segment", settings.SEGMENTS)
        bucket = right.selectbox("Lead-time bucket", settings.BUCKETS)
        cells = nodes[nodes.level == "Segment x Lead-Time"].copy()
        cells[["segment", "bucket"]] = cells.node.str.split("|", expand=True)
        totals = cells.groupby(["segment", "bucket"])[["room_nights", "revenue"]].sum()
        totals["adr"] = totals.revenue / totals.room_nights.clip(lower=1e-4)
        for column, (field, label, fmt) in zip(st.columns(3), [
                ("room_nights", "Room nights", ",.0f"), ("adr", "ADR ($)", ",.0f"),
                ("revenue", "Revenue ($)", ".3s")]):
            grid = totals[field].unstack().reindex(index=settings.SEGMENTS, columns=settings.BUCKETS)
            fig = px.imshow(grid, color_continuous_scale=HEAT, aspect="auto", text_auto=fmt, title=label)
            fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
            with column:
                show(fig, 300)
        st.caption("Totals over the selected stay dates, reconciled. Revenue = Room Nights × ADR.")
        drill = cells[(cells.segment == segment) & (cells.bucket == bucket)]
        left, right = st.columns(2)
        with left:
            show(lines(drill.date, {"Reconciled": drill.room_nights, "Base": drill.base_room_nights,
                                    "On the books": drill.on_books},
                       f"{segment} · {bucket}: room nights", "rooms"))
        with right:
            show(lines(drill.date, {"ADR": drill.adr}, f"{segment} · {bucket}: ADR", "$"))
        st.dataframe(drill[["date", "horizon", "on_books", "room_nights", "adr", "revenue"]].style.format(
            {"on_books": "{:.1f}", "room_nights": "{:.1f}", "adr": "${:.2f}", "revenue": "${:,.0f}"}),
            width="stretch", hide_index=True)

    # ---- Tab 3 -------------------------------------------------------------------
    with tabs[2]:
        audit, base_audit = result["audit"]["reconciled"], result["audit"]["base"]
        labels = {"top_vs_segments": "Top = Σ segments", "top_vs_bottom": "Top = Σ bottom",
                  "rn_all_nodes": "Room nights: all nodes", "revenue_all_nodes": "Revenue: all nodes",
                  "revenue_identity": "Revenue = RN × ADR"}
        if audit["coherent"]:
            st.success(f"{METHOD_LABELS[method]} forecast is coherent: every identity holds to < 1e-6.")
        else:
            st.error("Coherence check failed.")
        st.dataframe(pd.DataFrame({"Identity": list(labels.values()),
                                   "Base (max error)": [f"{base_audit[k]:.3g}" for k in labels],
                                   "Reconciled (max error)": [f"{audit[k]:.1e}" for k in labels]}),
                     width="stretch", hide_index=True)
        total = nodes[nodes.node == "Total_Property"]
        segments = nodes[nodes.level == "Segment"].groupby("date")[["base_room_nights"]].sum()
        show(lines(total.date, {"Base: property model": total.base_room_nights,
                                "Base: sum of segment models": segments.base_room_nights,
                                "Reconciled": total.room_nights},
                   "Incoherent base forecasts vs. one reconciled number", "room nights"))
        by_node = nodes.groupby("node", sort=False)[["base_room_nights", "room_nights"]].sum()
        fig = go.Figure([go.Bar(x=by_node.index, y=by_node.room_nights - by_node.base_room_nights,
                                marker_color=BLUE)])
        fig.update_layout(title="Adjustment made by reconciliation, by node", yaxis_title="room nights")
        show(fig)
        horizon = st.select_slider("Residual correlation for horizon band", options=[5, 20, 60, 100],
                                   value=100, format_func=lambda h: {5: "1-8 days", 20: "9-31 days",
                                                                     60: "32-91 days", 100: "92-120 days"}[h])
        diag = call("diagnostics", horizon=horizon)
        fig = px.imshow(diag["correlation"], x=diag["nodes"], y=diag["nodes"], zmin=-1, zmax=1,
                        color_continuous_scale="RdBu_r", title="W_h residual correlation (open nodes)")
        show(fig, 620)
        st.caption(f"Ledoit-Wolf shrinkage {diag['shrinkage']:.3f} from {diag['residual_samples']:,} "
                   "out-of-fold residual vectors.")

    # ---- Tab 4 -------------------------------------------------------------------
    with tabs[3]:
        st.write("Inject a shock into a segment and lead window, then see the property-level impact.")
        a, b = st.columns(2)
        shock_segment = a.selectbox("Shock segment", ["All", *settings.SEGMENTS],
                                    index=1 + settings.SEGMENTS.index("Group"))
        shock_bucket = b.selectbox("Shock lead-time bucket", ["All", *settings.BUCKETS])
        demand_pct = a.slider("Demand / pickup change (%)", -50, 100, 25, 5)
        rate_pct = b.slider("Competitor rate change (%)", -30, 30, 0, 5)
        st.caption(f"Assumption: own demand moves {settings.COMPETITOR_ELASTICITY}% for each 1% change in "
                   "competitor rate. This is a configured elasticity, not a learned one.")
        if st.button("Run scenario", type="primary"):
            st.session_state["scenario"] = call("simulate-scenario", {
                "method": method, **window,
                "shocks": [{"segment": shock_segment, "bucket": shock_bucket,
                            "demand_pct": demand_pct, "competitor_rate_pct": rate_pct}]})
            st.session_state["scenario_label"] = (
                f"{shock_segment} · {shock_bucket}: demand {demand_pct:+d}%, competitor rate {rate_pct:+d}% "
                f"({window['start_date']} to {window['end_date']}, {METHOD_LABELS[method]})")
        if "scenario" in st.session_state:
            sc = st.session_state["scenario"]
            st.subheader(st.session_state["scenario_label"])
            if sc["warning"]:
                st.warning(sc["warning"])
            table = pd.DataFrame(sc["nodes"])
            top = table.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Property room nights", f"{top.room_nights_after:,.0f}",
                     f"{top.room_nights_delta:+,.0f}")
            b.metric("Property revenue", f"${top.revenue_after:,.0f}", f"{top.revenue_delta:+,.0f}")
            c.metric("Property ADR", f"${top.adr_after:,.2f}", f"{top.adr_after - top.adr_before:+,.2f}")
            before, after = pd.DataFrame(sc["property_before"]), pd.DataFrame(sc["property_after"])
            show(lines(before.date, {"Before": before.unconstrained_demand,
                                     "After": after.unconstrained_demand},
                       "Property demand before and after", "room nights", result["capacity"]))
            st.dataframe(table[["node", "level", "room_nights_before", "room_nights_after",
                                "room_nights_delta", "revenue_delta", "adr_before", "adr_after"]]
                         .style.format({c: "{:,.1f}" for c in table.columns if c not in ("node", "level")}),
                         width="stretch", hide_index=True)

# ---- Tab 5 -----------------------------------------------------------------------
with tabs[4]:
    gpu = health["gpu"]
    a, b, c, d = st.columns(4)
    a.metric("Device", gpu["device_name"].replace("NVIDIA GeForce ", ""))
    b.metric("CUDA", gpu["cuda_version"] or "not available")
    c.metric("VRAM used", f"{gpu['vram_used_gb']:.1f} / {gpu['vram_total_gb']:.1f} GB")
    d.metric("API uptime", f"{health['uptime_seconds']:,.0f} s")

    st.subheader("Retrain")
    with st.form("train"):
        a, b, c = st.columns(3)
        n_days = a.number_input("History (days)", settings.MIN_DAYS, settings.MAX_DAYS, settings.N_DAYS, 30)
        capacity = b.number_input("Capacity (rooms)", 20, 5000, settings.CAPACITY, 10)
        horizon_days = c.number_input("Horizon (days)", 1, settings.MAX_HORIZON, settings.MAX_HORIZON)
        use_gpu = a.checkbox("Use GPU", value=gpu["cuda_available"])
        fast = b.checkbox("Fast mode (small models)", value=False)
        if st.form_submit_button("Start training", disabled=job["status"] == "running"):
            call("train", {"n_days": int(n_days), "capacity": int(capacity),
                           "horizon_days": int(horizon_days), "use_gpu": use_gpu, "fast": fast})
            st.rerun()
    if job["status"] != "idle":
        st.write(f"Job `{job['job_id']}`: **{job['status']}** after {job.get('elapsed_seconds', 0):.0f} s")
        st.code("\n".join(job["log"][-12:]) or "starting...")
        if job["status"] == "running":
            st.button("Refresh status")

    if ready:
        report = call("metrics")
        meta = report["meta"]
        st.subheader("Out-of-sample accuracy")
        target = st.radio("Target", ["room_nights", "revenue"], horizontal=True,
                          format_func=lambda t: t.replace("_", " ").title())
        levels = pd.DataFrame(report["levels"])
        levels = levels[levels.target == target]
        for field, label in (("wape", "WAPE (%)"), ("rmse", "RMSE"), ("mape", "MAPE (%)")):
            grid = levels.pivot(index="level", columns="method", values=field)
            grid = grid.reindex(index=["Property", "Segment", "Segment x Lead-Time", "All nodes"],
                                columns=["base", "bottom_up", "top_down", "mint"])
            st.write(f"**{label}**")
            st.dataframe(grid.style.format("{:.2f}"), width="stretch")
        st.caption("Measured against the simulator's true unconstrained demand over rolling test origins.")
        st.subheader("Model comparison (open booking cells)")
        st.dataframe(pd.DataFrame(report["models_open_cells"])[["model", "wape", "rmse", "mape"]]
                     .style.format({"wape": "{:.2f}", "rmse": "{:.2f}", "mape": "{:.2f}"}),
                     width="stretch", hide_index=True)
        st.write("**Training run**")
        st.json({k: meta[k] for k in ("trained_at", "devices", "blend_weights", "fit_seconds",
                                      "training_seconds", "peak_cuda_memory_gb")}, expanded=False)
        un = report["unconstraining"]
        st.write(f"**EM unconstraining:** on {un['censored_cells']:,} censored cells, error against true "
                 f"demand fell from {un['censored_mae']:.2f} to {un['em_mae']:.2f} rooms (MAE).")
