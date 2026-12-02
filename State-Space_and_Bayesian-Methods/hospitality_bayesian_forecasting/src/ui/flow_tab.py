"""End-to-End Flow tab: two out-of-sample stay dates traced through every stage."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.generator import SEGMENTS

STAGES = ["1 Data", "2 Kalman", "3 Bayesian", "4 Blend", "5 Reconcile", "6 Revenue",
          "7 Overbooking", "8 Nightly", "9 What-if", "Overall metrics"]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
COLORS = dict(zip(SEGMENTS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))


def _chart(fig: go.Figure, title: str, y: str, key: str) -> None:
    fig.update_layout(title=title, yaxis_title=y, template="plotly_white", height=360,
                      barmode="group", margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.35))
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def _metrics(items: list[tuple[str, str]]) -> None:
    for start in range(0, len(items), 3):
        for column, (label, value) in zip(st.columns(3), items[start:start + 3]):
            column.metric(label, value)


def _table(rows: list[dict[str, Any]]) -> None:
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _bars(rows: list[dict[str, Any]], series: dict[str, str], title: str, y: str, key: str) -> None:
    x = [r["segment"] for r in rows]
    fig = go.Figure([go.Bar(x=x, y=[r[field] for r in rows], name=field, marker_color=color)
                     for field, color in series.items()])
    _chart(fig, title, y, key)


def _forecast_metrics(item: dict[str, Any]) -> None:
    _metrics([
        ("Property P50", f"{item['property_p50']:.0f}"),
        ("P10-P90", f"{item['property_p10']:.0f}-{item['property_p90']:.0f}"),
        ("Error (rooms)", f"{item['property_error']:+.0f}"),
        ("Segment WAPE", f"{item['segment_wape']:.1%}"),
        ("Segment CRPS", f"{item['segment_crps']:.2f}"),
        ("Actual inside P10-P90", "yes" if item["actual_in_80"] else "no"),
    ])


def _forecast_stage(example: dict[str, Any], stage: str, key: str) -> None:
    item = example[stage]
    _forecast_metrics(item)
    _bars(item["segments"], {"p50": BLUE, "actual": GRAY}, "Rooms at arrival by segment", "Rooms",
          f"flow_{stage}_{key}")
    _table(item["segments"])


def _data(example: dict[str, Any], key: str) -> None:
    d = example["data"]
    active = [name.replace("_", " ") for name, on in d["flags"].items() if on]
    _metrics([
        ("Final rooms (actual)", f"{d['final_rooms']:.0f}"),
        ("On books at origin", f"{d['on_books_at_origin']:.0f}"),
        ("Net pickup to come", f"{d['pickup_to_come']:.0f}"),
        ("Arrivals / cancels to come", f"{d['future_arrivals']:.0f} / {d['future_cancels']:.0f}"),
        ("Zero-booking snapshots", f"{d['zero_share']:.0%}"),
        ("Censored snapshots", str(d["censored_snapshots"])),
    ])
    st.write(f"Capacity {d['capacity']:.0f}. Active breaks: {', '.join(active) or 'none'}.")
    fig = go.Figure([go.Scatter(x=d["lead_times"], y=v, name=s, mode="lines",
                                line=dict(color=COLORS[s], width=2)) for s, v in d["curves"].items()])
    fig.add_vline(x=example["horizon"], line_dash="dot", line_color=GRAY)
    fig.update_xaxes(title="Days before arrival (dotted = forecast origin)", autorange="reversed")
    _chart(fig, "Booking curves", "Rooms on books", f"flow_data_{key}")


def _kalman(example: dict[str, Any], key: str) -> None:
    _forecast_stage(example, "kalman", key)


def _bayes(example: dict[str, Any], key: str) -> None:
    b = example["bayes"]
    st.write(f"Learned demand multipliers: citywide event x{b['event_multiplier']:.2f}, "
             f"renovation x{b['renovation_multiplier']:.2f}.")
    _forecast_stage(example, "bayes", key)


def _blend(example: dict[str, Any], key: str) -> None:
    b = example["blend"]
    st.write(f"Average Kalman weight over the remaining leads: {b['mean_kalman_weight']:.0%}.")
    _forecast_metrics(b)
    actual = example["data"]["final_rooms"]
    rows = [{"method": name, "property_rooms": example[k]["property_p50"],
             "abs_error": round(abs(example[k]["property_p50"] - actual), 1),
             "segment_wape": example[k]["segment_wape"]}
            for name, k in (("Kalman only", "kalman"), ("Bayesian only", "bayes"), ("Blend", "blend"))]
    rows.append({"method": "Additive pickup", "property_rooms": b["baseline_property"],
                 "abs_error": round(abs(b["baseline_property"] - actual), 1),
                 "segment_wape": b["baseline_segment_wape"]})
    _table(rows)


def _reconcile(example: dict[str, Any], key: str) -> None:
    r = example["reconcile"]
    _metrics([("Property mean", f"{r['property_mean']:.2f}"),
              ("Sum of segment means", f"{r['sum_of_segment_means']:.2f}"),
              ("Coherence gap", f"{r['coherence_gap']:.4f}")])
    _table([{"quantile": q.upper(), "property_from_draws": r[f"property_{q}"],
             "sum_of_segment_quantiles": r[f"sum_of_segment_{q}"],
             "difference": round(r[f"sum_of_segment_{q}"] - r[f"property_{q}"], 1)}
            for q in ("p50", "p90")])
    st.caption("Means add up exactly. Quantiles do not, so property quantiles come from summed draws.")


def _revenue(example: dict[str, Any], key: str) -> None:
    r = example["revenue"]
    _metrics([("Revenue P50", f"${r['p50']:,.0f}"), ("Actual revenue", f"${r['actual']:,.0f}"),
              ("Error", f"{r['error_pct']:+.1%}"),
              ("P10-P90", f"${r['p10'] / 1000:,.0f}-{r['p90'] / 1000:,.0f}k"),
              ("ADR forecast", f"${r['expected_adr']:.0f}"),
              ("ADR actual", f"${r['actual_adr']:.0f}"),
              ("CRPS", f"${r['crps']:,.0f}")])
    _bars(r["segments"], {"p50": BLUE, "actual": GRAY}, "Revenue by segment", "USD",
          f"flow_revenue_{key}")


def _overbooking(example: dict[str, Any], key: str) -> None:
    o = example["overbooking"]
    _metrics([("Recommended buffer", str(o["recommended_buffer"])),
              ("Walk probability", f"{o['walk_probability']:.1%}"),
              ("P(demand > capacity)", f"{o['prob_demand_exceeds_capacity']:.1%}"),
              ("Show rate forecast", f"{o['expected_show_rate']:.1%}"),
              ("Show rate actual", f"{o['actual_show_rate']:.1%}"),
              (f"Rooms displaced by a {o['group_size']}-room group", f"{o['rooms_displaced']:.1f}")])
    st.write(f"Buffer if demand were unlimited: {o['optimal_buffer_if_demand']} rooms. "
             f"Actual demand {'exceeded' if o['actual_over_capacity'] else 'did not exceed'} capacity.")


def _nightly(example: dict[str, Any], key: str) -> None:
    n = example["nightly"]
    _metrics([("Snapshot", n["snapshot_date"]),
              ("Net rooms booked that day", f"{n['rooms_booked_that_day']:+.0f}"),
              ("Kalman before to after", f"{n['before']:.0f} to {n['after']:.0f}"),
              ("Abs error before", f"{n['error_before']:.1f}"),
              ("Abs error after", f"{n['error_after']:.1f}")])
    _bars(n["segments"], {"before": GRAY, "after": BLUE, "actual": ORANGE},
          "Kalman expected rooms by segment", "Rooms", f"flow_nightly_{key}")


def _scenario(example: dict[str, Any], key: str) -> None:
    s = example["scenario"]
    off, on = s["without_event"], s["with_event"]
    _metrics([("Rooms P50 without / with event", f"{off['rooms_p50']:.0f} / {on['rooms_p50']:.0f}"),
              ("Room change", f"{on['rooms_p50'] - off['rooms_p50']:+.0f}"),
              ("Revenue change", f"${on['revenue_p50'] - off['revenue_p50']:,.0f}")])
    _table([{"case": name.replace("_", " "), **values} for name, values in s.items()])
    st.caption("Same random seed in both cases. An association learned from history, not causal.")


def _overall(flow: dict[str, Any]) -> None:
    st.markdown("#### The two examples side by side")
    rows = []
    for key, ex in flow["examples"].items():
        rows.append({
            "example": f"{key}: {ex['title']}", "stay_date": ex["stay_date"], "days_ahead": ex["horizon"],
            "actual_rooms": ex["data"]["final_rooms"], "forecast_p50": ex["blend"]["property_p50"],
            "baseline": ex["blend"]["baseline_property"], "segment_wape": ex["blend"]["segment_wape"],
            "revenue_error": ex["revenue"]["error_pct"], "inside_P10_P90": ex["blend"]["actual_in_80"]})
    _table(rows)
    metrics = flow["backtest"]
    if "segment_date" not in metrics:
        st.info("Train with the backtest enabled to see metrics over many stay dates.")
        return
    st.markdown("#### Rolling-origin backtest (all segments and dates)")
    st.caption(f"Origins {', '.join(metrics['origins'])}; {metrics['horizon_days']}-day horizon.")
    prop, base = metrics["property_date"], metrics["baseline_pickup"]
    _metrics([("Property WAPE", f"{prop['wape']:.1%}"),
              ("Baseline property WAPE", f"{base['property_date']['wape']:.1%}"),
              ("Property 90% coverage", f"{prop['coverage_90']:.0%}")])
    _table([{"level": level, **{k: round(v, 3) for k, v in metrics[level].items()},
             "baseline_wape": round(base[level]["wape"], 3)}
            for level in ("segment_date", "property_date")])
    _table([{"segment": s, **{k: round(v, 3) for k, v in values.items()}}
            for s, values in metrics["by_segment"].items()])


RENDERERS: list[Callable[[dict[str, Any], str], None]] = [
    _data, _kalman, _bayes, _blend, _reconcile, _revenue, _overbooking, _nightly, _scenario]


def render(health: dict[str, Any], run: Callable[..., dict[str, Any] | None]) -> None:
    st.subheader("End-to-end flow: two worked examples")
    if not health["model_ready"]:
        st.info("Train a model first.")
        return
    st.write("Two past stay dates are forecast from an earlier origin, using only what was known "
             "then, and scored stage by stage against what happened.")
    if st.button("Run end-to-end flow", type="primary"):
        result = run("Refitting at both forecast origins (about a minute)...", "GET", "/api/flow")
        if result:
            st.session_state.flow = result
    flow = st.session_state.get("flow")
    if not flow:
        return
    for column, (key, ex) in zip(st.columns(2), flow["examples"].items()):
        column.info(f"**Example {key}: {ex['title']}**\n\nStay {ex['stay_date']}, forecast on "
                    f"{ex['origin_date']} ({ex['horizon']} days ahead). {ex['rule']}")
    tabs = st.tabs(STAGES)
    for tab, renderer in zip(tabs, RENDERERS):
        with tab:
            for column, (key, ex) in zip(st.columns(2), flow["examples"].items()):
                with column:
                    st.markdown(f"##### Example {key}: {ex['stay_date']}")
                    renderer(ex, key)
    with tabs[-1]:
        _overall(flow)
