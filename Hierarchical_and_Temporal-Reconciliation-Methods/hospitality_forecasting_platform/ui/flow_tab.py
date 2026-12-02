"""End-to-End Flow tab: two out-of-sample examples traced through every stage."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
STAGES = ["1 · Data", "2 · Unconstraining", "3 · Features", "4 · Base forecast", "5 · Reconciliation",
          "6 · Revenue", "7 · Operations", "Overall metrics"]
METHOD = {"base": "Base", "bottom_up": "Bottom-Up", "top_down": "Top-Down", "mint": "MinT"}
MODEL = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "deep": "Deep MLP", "ensemble": "Ensemble",
         "additive_pickup_baseline": "Additive pickup", "seasonal_naive": "Seasonal naive"}
LEVELS = ["Property", "Segment", "Segment x Lead-Time", "All nodes"]


def _table(rows, columns: dict, formats: dict | None = None):
    """columns: source key -> header; formats: source key -> format string."""
    frame = pd.DataFrame(rows)[list(columns)].rename(columns=columns)
    st.dataframe(frame.style.format({columns[k]: v for k, v in (formats or {}).items()}),
                 width="stretch", hide_index=True)


def _methods(ex):
    return [{**m, "method": METHOD[m["method"]]} for m in ex["methods"]]


def _bars(x, series: dict, title: str, y_title: str) -> go.Figure:
    fig = go.Figure([go.Bar(x=x, y=y, name=name, marker_color=color)
                     for (name, y), color in zip(series.items(), [BLUE, ORANGE, AQUA, YELLOW])])
    fig.update_layout(title=title, yaxis_title=y_title, barmode="group")
    return fig


def _data(ex, show):
    d = ex["data"]
    a, b, c = st.columns(3)
    a.metric("True demand", f"{d['true_demand']:.0f}")
    b.metric("Booked", f"{d['booked']:.0f}")
    c.metric("Turned away", f"{d['turned_away']:.0f}")
    a, b, c = st.columns(3)
    a.metric("On books at origin", f"{d['on_books_at_origin']:.0f}")
    b.metric("Pickup to come", f"{d['pickup_still_to_come']:.0f}")
    c.metric("Sold out", f"{d['sellout_lead']} days out" if d["sellout_lead"] >= 0 else "No")
    fig = go.Figure()
    for name, label, color in (("true_demand", "True demand", BLUE), ("booked", "Booked", ORANGE)):
        fig.add_scatter(x=d["leads"], y=d["curve"][name], name=label, line=dict(color=color, width=2))
    fig.add_hline(y=d["capacity"], line=dict(color=GREY, dash="dash"), annotation_text="capacity")
    fig.add_vline(x=ex["horizon"], line=dict(color=GREY, dash="dot"), annotation_text="forecast origin",
                  annotation_position="top left")
    fig.update_layout(title="Booking curve", yaxis_title="rooms on the books",
                      xaxis=dict(title="days before arrival", autorange="reversed"))
    show(fig, 340)


def _unconstraining(ex, show):
    u = ex["unconstraining"]
    a, b, c = st.columns(3)
    a.metric("Censored cells", f"{u['censored_cells']} of 16")
    b.metric("Cell MAE: booked", f"{u['constrained_mae']:.2f}")
    c.metric("Cell MAE: EM", f"{u['em_mae']:.2f}", f"{u['em_mae'] - u['constrained_mae']:+.2f}",
             delta_color="inverse")
    show(_bars(["Booked", "EM restated", "True demand"],
               {"rooms": [u["constrained_total"], u["em_total"], u["true_total"]]},
               "Property total for this date", "rooms"), 280)
    if u["censored_cells"]:
        st.write("Cells with the most turned-away demand")
    else:
        st.info("This date never sold out, so EM leaves it unchanged.")
    worst = sorted(u["cells"], key=lambda r: r["true"] - r["booked"], reverse=True)[:6]
    _table(worst, {"node": "Cell", "booked": "Booked", "em": "EM", "true": "True"},
           {"booked": "{:.1f}", "em": "{:.1f}", "true": "{:.1f}"})


def _features(ex, show):
    f = ex["features"]
    a, b, c = st.columns(3)
    a.metric("Open booking cells", f"{f['open_bottom_cells']} of 16")
    b.metric("Pace vs. usual", f"{f['pace_ratio']:.2f}×")
    c.metric("Capacity already sold", f"{f['capacity_pressure']:.0%}")
    st.metric("Additive-pickup baseline WAPE", f"{f['baseline_wape']:.2f}%")
    _table(f["nodes"], {"node": "Node", "otb": "On books", "usual_otb": "Usual", "pace_ratio": "Pace",
                        "usual_pickup": "Usual pickup", "last_year_final": "Last year"},
           {"otb": "{:.1f}", "usual_otb": "{:.1f}", "pace_ratio": "{:.2f}", "usual_pickup": "{:.1f}",
            "last_year_final": "{:.1f}"})


def _forecast(ex, show):
    ensemble = next(m for m in ex["models"] if m["model"] == "ensemble")
    a, b, c = st.columns(3)
    a.metric("True property demand", f"{ex['actual']['property_rn']:.0f}")
    b.metric("Ensemble forecast", f"{ensemble['property_forecast']:.0f}",
             f"{ensemble['property_error_pct']:+.1f}% error", delta_color="off")
    c.metric("Ensemble WAPE", f"{ensemble['open_wape']:.2f}%")
    show(_bars([MODEL[m["model"]] for m in ex["models"]], {"WAPE": [m["open_wape"] for m in ex["models"]]},
               "WAPE over open nodes (lower is better)", "%"), 300)
    _table([{**m, "model": MODEL[m["model"]]} for m in ex["models"]],
           {"model": "Model", "property_forecast": "Property", "property_error_pct": "Error",
            "open_wape": "WAPE"},
           {"property_forecast": "{:.1f}", "property_error_pct": "{:+.1f}%", "open_wape": "{:.2f}%"})


def _reconciliation(ex, show):
    rows = _methods(ex)
    _table(rows, {"method": "Method", "property_rn": "Property", "sum_of_bottom": "Σ bottom",
                  "coherence_gap": "Gap", "wape": "WAPE (21 nodes)"},
           {"property_rn": "{:.1f}", "sum_of_bottom": "{:.1f}", "coherence_gap": "{:.2f}", "wape": "{:.2f}%"})
    top = ex["nodes"][:5]
    show(_bars([n["node"] for n in top], {"True": [n["true"] for n in top],
                                          "Base": [n["base_rn"] for n in top],
                                          "MinT": [n["mint_rn"] for n in top]},
               "Property and segments", "room nights"), 300)
    best = min(rows, key=lambda r: r["wape"])
    st.caption(f"Lowest WAPE on this date: {best['method']}. One date is noisy; see Overall metrics.")


def _revenue(ex, show):
    mint = next(m for m in ex["methods"] if m["method"] == "mint")
    actual = ex["actual"]
    a, b, c = st.columns(3)
    a.metric("MinT room nights", f"{mint['property_rn']:.1f}", f"true {actual['property_rn']:.0f}",
             delta_color="off")
    b.metric("ADR", f"${mint['property_adr']:.2f}", f"true ${actual['property_adr']:.2f}", delta_color="off")
    c.metric("Revenue", f"${mint['property_revenue']:,.0f}", f"true ${actual['property_revenue']:,.0f}",
             delta_color="off")
    _table(_methods(ex), {"method": "Method", "property_revenue": "Revenue", "revenue_wape": "Revenue WAPE",
                          "revenue_aggregation_error": "Aggregation gap ($)",
                          "revenue_identity_error": "RN×ADR gap"},
           {"property_revenue": "${:,.0f}", "revenue_wape": "{:.2f}%", "revenue_aggregation_error": "{:,.2f}",
            "revenue_identity_error": "{:.0e}"})
    _table(ex["nodes"][:5], {"node": "Node", "mint_rn": "RN", "mint_adr": "ADR", "mint_revenue": "Revenue",
                             "true_revenue": "True revenue"},
           {"mint_rn": "{:.1f}", "mint_adr": "${:.2f}", "mint_revenue": "${:,.0f}", "true_revenue": "${:,.0f}"})


def _operations(ex, show):
    mint = next(m for m in ex["methods"] if m["method"] == "mint")
    actual = ex["actual"]
    a, b = st.columns(2)
    a.metric("Forecast occupancy (MinT)", f"{mint['occupancy']:.1%}")
    b.metric("Actual occupancy", f"{actual['occupancy']:.1%}")
    if mint["staffing_level"] == actual["staffing_level"]:
        st.success(f"Staffing level **{mint['staffing_level']}** matched the actual level.")
    else:
        st.warning(f"Forecast level **{mint['staffing_level']}**, actual **{actual['staffing_level']}**.")
    _table(_methods(ex), {"method": "Method", "occupancy": "Occupancy", "staffing_level": "Staffing level"},
           {"occupancy": "{:.1%}"})


def _overall(flow, show):
    metrics, overall = flow["metrics"], flow["overall"]
    st.caption(f"{overall['test_pairs']:,} forecasts from {overall['test_origins']} out-of-sample origins, "
               f"stay dates {overall['first_stay_date']} to {overall['last_stay_date']}, "
               "scored against true unconstrained demand.")
    levels = pd.DataFrame(metrics["levels"])
    every = levels[(levels.level == "All nodes") & (levels.target == "room_nights")].set_index("method")
    un = metrics["unconstraining"]
    a, b, c, d = st.columns(4)
    a.metric("Unconstraining MAE", f"{un['em_mae']:.2f}",
             f"{un['em_mae'] - un['censored_mae']:+.2f} vs booked", delta_color="inverse")
    b.metric("MinT WAPE (all nodes)", f"{every.wape['mint']:.2f}%",
             f"{every.wape['mint'] - every.wape['base']:+.2f} vs base", delta_color="inverse")
    c.metric("MinT RMSE (all nodes)", f"{every.rmse['mint']:.2f}",
             f"{every.rmse['mint'] - every.rmse['base']:+.2f} vs base", delta_color="inverse")
    d.metric("MinT ADR MAPE (property)", f"{overall['adr_mape']['mint']:.2f}%")

    left, right = st.columns(2)
    with left:
        models = metrics["models_open_cells"]
        show(_bars([MODEL[m["model"]] for m in models], {"WAPE": [m["wape"] for m in models]},
                   "Forecast stage: WAPE on open cells", "%"), 340)
    with right:
        rn = levels[levels.target == "room_nights"]
        show(_bars(LEVELS, {METHOD[m]: rn[rn.method == m].set_index("level").loc[LEVELS].wape for m in METHOD},
                   "Reconciliation stage: WAPE by level", "%"), 340)
    for target, label in (("room_nights", "Room nights"), ("revenue", "Revenue")):
        for field in ("wape", "rmse", "mape"):
            if field == "wape":
                st.write(f"**{label}**")
            grid = levels[levels.target == target].pivot(index="level", columns="method", values=field)
            grid = grid.loc[LEVELS, list(METHOD)].rename(columns=METHOD)
            grid.index.name = field.upper()
            st.dataframe(grid.style.format("{:,.2f}"), width="stretch")
    st.write("**Operations stage: occupancy and staffing decisions**")
    _table([{**r, "method": METHOD[r["method"]]} for r in overall["operations"]],
           {"method": "Method", "occupancy_mae_points": "Occupancy MAE (points)",
            "staffing_level_hit_rate": "Correct staffing level"},
           {"occupancy_mae_points": "{:.2f}", "staffing_level_hit_rate": "{:.1f}%"})


def render_flow(flow: dict, show):
    examples = flow["examples"]
    st.write("Data → Unconstraining → Features → Base forecast → Reconciliation → Revenue → Operations")
    for ex in examples:
        st.markdown(f"**Example {ex['key']} ({ex['title']}):** {ex['rule']}")
    tabs = st.tabs(STAGES)
    bodies = (_data, _unconstraining, _features, _forecast, _reconciliation, _revenue, _operations)
    for tab, body in zip(tabs, bodies):
        with tab:
            for column, ex in zip(st.columns(len(examples)), examples):
                with column:
                    st.markdown(f"#### Example {ex['key']}: {ex['title']}")
                    st.caption(f"Stay {ex['stay_date']} · forecast made {ex['origin']} · "
                               f"{ex['horizon']} days ahead")
                    body(ex, show)
    with tabs[-1]:
        _overall(flow, show)
