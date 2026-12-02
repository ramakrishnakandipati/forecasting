"""End-to-end flow tab: two worked examples through every stage, with metrics, then overall metrics."""
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, GREEN, GREY, RED = "#2563eb", "#ea580c", "#059669", "#6b7280", "#dc2626"
STAGES = ["1 · Data", "2 · Unconstraining", "3 · Features", "4 · Forecast", "5 · Revenue",
          "6 · Reconciliation", "7 · Overall"]


def _chart(fig, key, height=300, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15, x=0),
                      **layout)
    st.plotly_chart(fig, width="stretch", key=key)


def _table(frame, **kwargs):
    st.dataframe(frame, width="stretch", hide_index=True, **kwargs)


def _inputs(meta, example, key):
    names = [p["property_id"] for p in meta["properties"]]
    st.markdown(f"**{example['name']}**")
    c1, c2 = st.columns(2)
    prop = c1.selectbox("Property", names, names.index(example["property_id"]), key=f"{key}_p")
    segment = c2.selectbox("Segment", meta["market_segments"],
                           meta["market_segments"].index(example["market_segment"]), key=f"{key}_s")
    c3, c4 = st.columns(2)
    day = c3.date_input("Stay date (backtest window)", date.fromisoformat(example["stay_date"]),
                        min_value=date.fromisoformat(meta["flow_min_date"]),
                        max_value=date.fromisoformat(meta["flow_max_date"]), key=f"{key}_d")
    leads = sorted(meta["eval_leads"], reverse=True)
    lead = c4.selectbox("Forecast cutoff t (days)", leads, leads.index(example["current_lead_time"]), key=f"{key}_t")
    return {"property_id": prop, "market_segment": segment, "stay_date": day.isoformat(), "current_lead_time": lead}


def stage_data(res, key):
    data = res["data"]
    c = st.columns(3)
    c[0].metric("Segment rooms sold", f"{data['observed_final']:.0f}")
    c[1].metric("Property occupancy", f"{data['occupancy_pct']:.1f}%", f"capacity {data['capacity']}",
                delta_color="off")
    c[2].metric("Sold out", "No" if data["sold_out_lead"] is None else f"at t={data['sold_out_lead']}",
                "demand censored" if data["censored"] else "not censored", delta_color="off")
    curve = pd.DataFrame(data["curve"])
    fig = go.Figure(go.Scatter(x=curve.lead_time, y=curve.observed, name="Observed bookings",
                               line=dict(color=GREY, width=3)))
    fig.add_vline(x=res["lead_time"], line_dash="dot", line_color=RED, annotation_text="cutoff")
    fig.update_xaxes(title="Days to arrival", autorange="reversed")
    _chart(fig, key, yaxis_title="Rooms", showlegend=False)
    st.caption(f"Event flag: {'yes' if data['event_flag'] else 'no'}")


def stage_unconstraining(res, key):
    em, metrics = res["unconstraining"], res["stage_metrics"]
    c = st.columns(3)
    c[0].metric("Observed", f"{em['observed']:.0f}")
    c[1].metric("EM unconstrained", f"{em['em_estimate']:.1f}", f"{em['em_estimate'] - em['observed']:+.1f} rooms")
    c[2].metric("True demand", f"{em['true_demand']:.0f}")
    c = st.columns(2)
    c[0].metric("This date: error before EM", f"{em['error_before']:.1f} rooms")
    c[1].metric("This date: error after EM", f"{em['error_after']:.1f} rooms",
                f"{em['error_after'] - em['error_before']:+.1f}",
                delta_color="off" if em["error_after"] == em["error_before"] else "inverse")
    curve = pd.DataFrame(res["data"]["curve"])
    fig = go.Figure()
    for column, name, color, dash in (("observed", "Observed", GREY, "solid"),
                                      ("unconstrained", "EM", BLUE, "dash"),
                                      ("true_demand", "True", GREEN, "dot")):
        fig.add_trace(go.Scatter(x=curve.lead_time, y=curve[column], name=name,
                                 line=dict(color=color, dash=dash, width=2)))
    fig.update_xaxes(title="Days to arrival", autorange="reversed")
    _chart(fig, key, yaxis_title="Rooms")
    if metrics["series_wmape_em"] is None:
        st.caption("This series has no censored dates.")
    else:
        st.caption(f"Series metric over {metrics['series_censored_dates']} censored dates: WMAPE "
                   f"{metrics['series_wmape_censored']:.1%} before → {metrics['series_wmape_em']:.1%} after EM. "
                   f"Weekday fit μ={em['mu']:.1f}, σ={em['sigma']:.1f}.")


def stage_features(res, key):
    values = res["features"]["values"]
    names = ("otb_rooms", "pickup_7d", "pickup_14d", "pace_vs_ly", "published_bar", "comp_otb_at_lead",
             "comp_pickup_to_target", "property_otb_occ")
    st.markdown("Model inputs at the cutoff")
    _table(pd.DataFrame({"feature": names, "value": ["n/a" if values[n] is None else f"{values[n]:,.2f}"
                                                     for n in names]}))
    st.markdown("8 comparable stay dates (completed before the forecast date)")
    comparables = pd.DataFrame(res["features"]["comparables"])
    _table(comparables[["stay_date", "rooms_at_cutoff", "final_rooms"]].round(1), height=320)
    importance = pd.DataFrame(res["stage_metrics"]["feature_importance"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=importance.share, y=importance.feature, orientation="h", marker_color=BLUE,
                           texttemplate="%{x:.0%}"))
    _chart(fig, key, xaxis_title="Share of XGBoost split gain (all series)")


def stage_forecast(res, key):
    forecasts = pd.DataFrame(res["forecasts"])
    if forecasts.empty:
        st.info("No backtest forecast for this date and cutoff.")
        return
    best = forecasts.loc[forecasts.abs_error.idxmin()]
    ensemble = forecasts[forecasts.model == "ensemble"].iloc[0]
    c = st.columns(2)
    c[0].metric("Ensemble P50", f"{ensemble.p50:.1f}", f"{ensemble.error_pct:+.1f}% vs true", delta_color="off")
    c[1].metric("Truth inside P10–P90", f"{int(forecasts.inside_interval.sum())} of {len(forecasts)} models")
    st.caption(f"Closest on this date: **{best.model}**, {best.abs_error:.1f} rooms off.")
    fig = go.Figure(go.Scatter(
        x=forecasts.p50, y=forecasts.model, mode="markers", marker=dict(color=BLUE, size=10), name="P50 with P10–P90",
        error_x=dict(type="data", symmetric=False, array=forecasts.p90 - forecasts.p50,
                     arrayminus=forecasts.p50 - forecasts.p10)))
    fig.add_vline(x=ensemble.actual_demand, line_color=GREEN, annotation_text="true demand")
    _chart(fig, key, xaxis_title="Final room nights (out-of-sample backtest)", showlegend=False)
    st.markdown("**This date** (rooms)")
    st.table(forecasts.set_index("model")[["p10", "p50", "p90", "abs_error"]].map(lambda v: f"{v:.1f}"))
    scores = pd.DataFrame(res["stage_metrics"]["models"]).set_index("model")
    st.markdown(f"**Segment backtest** at t={res['stage_metrics']['eval_lead']}")
    st.table(scores[["wmape", "bias", "skill", "pinball", "coverage"]].map(lambda v: f"{v:.3f}"))


def stage_revenue(res, key):
    rev, metrics = res["revenue"], res["stage_metrics"]
    c = st.columns(3)
    c[0].metric("Revenue on books", f"${rev['otb_revenue']:,.0f}", f"{rev['otb_rooms']:.0f} rooms",
                delta_color="off")
    actual = rev["actual_marginal_adr"]
    c[1].metric("Marginal ADR forecast", f"${rev['marginal_adr']:,.0f}",
                "actual n/a" if actual is None else f"actual ${actual:,.0f}", delta_color="off")
    c[2].metric("Revenue forecast", f"${rev['forecast_revenue']:,.0f}", f"{rev['error_pct']:+.1f}% vs actual",
                delta_color="off")
    st.latex(rf"{rev['otb_revenue']:,.0f} + {rev['sellable_pickup']:.1f} \times {rev['marginal_adr']:,.0f} = "
             rf"{rev['forecast_revenue']:,.0f}")
    fig = go.Figure(go.Bar(x=["On books", "Forecast", "Actual"],
                           y=[rev["otb_revenue"], rev["forecast_revenue"], rev["actual_revenue"]],
                           marker_color=[GREY, BLUE, GREEN], texttemplate="$%{y:,.0f}"))
    _chart(fig, key, yaxis_title="Room revenue ($)")
    st.markdown(f"Backtest revenue metrics at t={metrics['eval_lead']} (all series)")
    _table(pd.DataFrame(metrics["revenue"])[["model", "revenue_wmape", "revenue_bias"]].round(4))
    st.caption("Production models: this date may be in their training data, so use the backtest table for accuracy.")


def stage_reconciliation(res, key):
    recon, metrics = pd.DataFrame(res["reconciliation"]), res["stage_metrics"]
    fig = go.Figure()
    for column, name, color in (("base", "Base", GREY), ("bottom_up", "Bottom-up", ORANGE),
                                ("mint", "MinT", BLUE), ("true_demand", "True", GREEN)):
        fig.add_trace(go.Bar(x=recon.level, y=recon[column], name=name, marker_color=color))
    _chart(fig, key, yaxis_title="Room nights", barmode="group")
    errors = recon.set_index("level")[["base", "bottom_up", "mint"]].sub(
        recon.set_index("level").true_demand, axis=0).abs()
    st.markdown("Absolute error on this date (rooms, production models)")
    _table(errors.round(1).reset_index())
    st.markdown(f"Backtest WMAPE at t={metrics['eval_lead']}")
    grid = pd.DataFrame(metrics["reconciliation"]).pivot(index="method", columns="level", values="wmape")
    _table(grid[["portfolio", "property", "segment"]].round(4).reset_index())


def stage_overall(benchmarks, results):
    metrics, summary = pd.DataFrame(benchmarks["metrics"]), benchmarks["run_summary"]
    overall = metrics[(metrics.scope == "overall") & (metrics.target == "unconstrained_truth")]
    overall = overall.sort_values("wmape")
    revenue = pd.DataFrame(benchmarks["revenue"]).groupby("model", as_index=False).revenue_wmape.mean()
    overall = overall.merge(revenue, on="model", how="left")
    best = overall.iloc[0]
    em = summary["unconstraining"]
    c = st.columns(4)
    c[0].metric("Best model (WMAPE)", best.model, f"{best.wmape:.3f}", delta_color="off")
    c[1].metric("Skill vs multiplicative pickup", f"{best.skill_score:+.3f}")
    c[2].metric("EM censoring error", f"{em['wmape_em_vs_truth']:.1%}",
                f"{em['wmape_em_vs_truth'] - em['wmape_observed_vs_truth']:+.1%} vs censored", delta_color="inverse")
    c[3].metric("Pipeline runtime", f"{summary['runtime_seconds']:.0f} s")
    table = overall[["model", "wmape", "bias_mpe", "skill_score", "pinball", "coverage_80", "revenue_wmape"]]
    _table(table.rename(columns={"revenue_wmape": "revenue_wmape_mean_over_leads"}).round(4))
    fig = go.Figure(go.Bar(x=overall.model, y=overall.wmape, marker_color=BLUE, texttemplate="%{y:.3f}"))
    _chart(fig, "flow_overall", yaxis_title="WMAPE (all leads, lower is better)")
    st.markdown("**The two examples side by side**")
    rows = []
    for label, res in zip("AB", results):
        found = {f["model"]: f for f in res["forecasts"]}
        rows.append({"example": label, "series": f"{res['property_id']} / {res['market_segment']}",
                     "stay_date": res["stay_date"], "t": res["lead_time"],
                     "true_demand": res["unconstraining"]["true_demand"],
                     "em_error": round(res["unconstraining"]["error_after"], 1),
                     "ensemble_p50": round(found["ensemble"]["p50"], 1) if found else None,
                     "mult_pickup_p50": round(found["mult_pickup"]["p50"], 1) if found else None,
                     "revenue_error_pct": round(res["revenue"]["error_pct"], 1)})
    _table(pd.DataFrame(rows))
    st.caption("Two dates cannot rank models; the overall table above is the accuracy evidence. "
               "All data is synthetic.")


def render(meta, fetch, benchmarks):
    st.caption("Follow two examples from raw bookings to reconciled revenue forecast. Change either side to compare.")
    columns = st.columns(2, gap="large")
    requests = []
    for column, example, key in zip(columns, meta["flow_examples"], ("flow_a", "flow_b")):
        with column:
            requests.append(_inputs(meta, example, key))
    results = [fetch("flow", r) for r in requests]
    renderers = [stage_data, stage_unconstraining, stage_features, stage_forecast, stage_revenue,
                 stage_reconciliation]
    tabs = st.tabs(STAGES)
    for index, (tab, renderer) in enumerate(zip(tabs, renderers)):
        with tab:
            for column, res, label in zip(st.columns(2, gap="large"), results, "AB"):
                with column:
                    st.markdown(f"##### Example {label}: {res['market_segment']} · {res['stay_date']}")
                    renderer(res, f"flow_{index}_{label}")
    with tabs[-1]:
        stage_overall(benchmarks, results)
