"""Build the end-to-end presentation from output/metrics, saved models and screenshots.

    python presentation/capture_scenarios.py     # scenario screenshots and numbers
    python presentation/build_presentation.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

from src.api import schemas  # noqa: E402
from src.api.inference import InferenceService  # noqa: E402
from src.config import LOGS_DIR, METRICS_DIR, SCREENSHOTS_DIR, load_config  # noqa: E402
from src.features.pace_features import FEATURE_NAMES  # noqa: E402

ASSETS = HERE / "assets"
OUT = HERE / "Hospitality_Demand_Forecasting_E2E.pptx"
NAVY, TEAL, AMBER = RGBColor(0x0F, 0x2A, 0x43), RGBColor(0x0F, 0x76, 0x6E), RGBColor(0xB4, 0x53, 0x09)
INK, MUTED, WHITE = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xFF, 0xFF, 0xFF)
TINT, GOOD = RGBColor(0xEE, 0xF4, 0xF6), RGBColor(0xD5, 0xEF, 0xE4)
SERIES = [NAVY, TEAL, AMBER, RGBColor(0x7C, 0x3A, 0xED), RGBColor(0xBE, 0x12, 0x3C), RGBColor(0x25, 0x63, 0xEB),
          RGBColor(0x65, 0xA3, 0x0D), RGBColor(0x6B, 0x72, 0x80)]
MODELS = ["additive_pickup", "mult_pickup", "fourier", "nhits", "tft", "xgboost", "lightgbm", "ensemble"]
NAMES = {"additive_pickup": "Additive pickup", "mult_pickup": "Multiplicative pickup", "fourier": "Fourier ridge",
         "nhits": "N-HiTS", "tft": "Compact TFT", "xgboost": "XGBoost", "lightgbm": "LightGBM",
         "ensemble": "Ensemble"}


# ------------------------------------------------------------------ primitives
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.sections = []  # (title, divider slide)

    def _blank(self, title, dark=False, size=28, top=0.35, height=0.75):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[5])  # "Title Only"
        if dark:
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = NAVY
        holder = slide.shapes.title
        holder.left, holder.top = Inches(0.6), Inches(top)
        holder.width, holder.height = Inches(12.1), Inches(height)
        frame = holder.text_frame
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        frame.text = title
        frame.margin_left = frame.margin_right = 0
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.font.size, p.font.bold, p.font.name = Pt(size), True, "Cambria"
        p.font.color.rgb = WHITE if dark else NAVY
        if not dark:
            number = len(self.prs.slides)
            self.text(slide, str(number), 12.4, 7.02, 0.6, 0.3, 10, MUTED, align=PP_ALIGN.RIGHT)
        return slide

    def slide(self, title, takeaway=None, notes=None):
        slide = self._blank(title)
        if takeaway:
            self.text(slide, takeaway, 0.6, 1.12, 12.1, 0.5, 15, TEAL)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def divider(self, number, title, subtitle):
        slide = self._blank(title, dark=True, size=40, top=2.7, height=1.0)
        self.text(slide, f"SECTION {number}", 0.6, 2.2, 5, 0.4, 14, RGBColor(0x7D, 0xD3, 0xC7))
        self.text(slide, subtitle, 0.6, 3.85, 11.5, 1.0, 18, WHITE)
        self.sections.append((f"{number}. {title}", slide))

    def text(self, slide, content, x, y, w, h, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, font="Calibri",
             name=None):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        for i, line in enumerate(content if isinstance(content, list) else [content]):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text, p.alignment, p.space_after = line, align, Pt(6)
            p.font.size, p.font.bold, p.font.name, p.font.color.rgb = Pt(size), bold, font, color
        return box

    def card(self, slide, x, y, w, h, head, body, accent=TEAL, size=13):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = 0.06
        shape.fill.solid()
        shape.fill.fore_color.rgb = TINT
        shape.line.fill.background()
        shape.shadow.inherit = False
        self.text(slide, head, x + 0.15, y + 0.12, w - 0.3, 0.35, 15, accent, bold=True)
        self.text(slide, body, x + 0.15, y + 0.52, w - 0.3, h - 0.6, size)

    def stat(self, slide, x, y, w, value, label, color=TEAL):
        self.text(slide, value, x, y, w, 0.7, 36, color, bold=True, font="Cambria")
        self.text(slide, label, x, y + 0.72, w, 0.6, 12, MUTED)

    def table(self, slide, rows, x, y, w, widths=None, size=12, row_h=0.32, best=None):
        n_r, n_c = len(rows), len(rows[0])
        graphic = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r))
        table = graphic.table
        widths = widths or [1] * n_c
        for c, share in enumerate(widths):
            table.columns[c].width = int(Inches(w) * share / sum(widths))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if r == 0 else (TINT if r % 2 == 0 else WHITE)
                if best and (r, c) in best:
                    cell.fill.fore_color.rgb = GOOD
                p = cell.text_frame.paragraphs[0]
                p.text = str(value)
                p.font.size, p.font.name = Pt(size), "Calibri"
                p.font.bold = r == 0 or bool(best and (r, c) in best)
                p.font.color.rgb = WHITE if r == 0 else INK
        return table

    def chart(self, slide, categories, series, x, y, w, h, kind=XL_CHART_TYPE.COLUMN_CLUSTERED, fmt="0.000",
              labels=False, title=None):
        data = CategoryChartData()
        data.categories = categories
        for name, values in series:
            data.add_series(name, [float(v) for v in values])
        chart = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
        chart.font.size, chart.font.name, chart.font.color.rgb = Pt(11), "Calibri", INK
        chart.has_title = bool(title)
        if title:
            chart.chart_title.text_frame.text = title
            chart.chart_title.text_frame.paragraphs[0].font.size = Pt(13)
        chart.has_legend = len(series) > 1
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        for i, s in enumerate(chart.series):
            if kind == XL_CHART_TYPE.LINE_MARKERS:
                s.format.line.color.rgb = SERIES[i % 8]
                s.marker.format.fill.solid()
                s.marker.format.fill.fore_color.rgb = SERIES[i % 8]
                s.smooth = False
            else:
                s.format.fill.solid()
                s.format.fill.fore_color.rgb = SERIES[i % 8]
        axis = chart.value_axis
        axis.tick_labels.number_format, axis.tick_labels.number_format_is_linked = fmt, False
        axis.major_gridlines.format.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
        if labels:
            plot = chart.plots[0]
            plot.has_data_labels = True
            plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
            plot.data_labels.font.size = Pt(10)
        return chart

    def picture(self, slide, path, x, y, w, h, crop=None, alt=""):
        """Fit an image (optionally cropped, in source pixels) inside the box."""
        if crop:
            target = ASSETS / f"crop_{path.stem}.png"
            Image.open(path).crop(crop).save(target)
            path = target
        iw, ih = Image.open(path).size
        scale = min(w / iw, h / ih)
        pic = slide.shapes.add_picture(str(path), Inches(x + (w - iw * scale) / 2), Inches(y),
                                       Inches(iw * scale), Inches(ih * scale))
        pic.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        return pic

    def flow(self, slide, steps, x, y, w, h, color=TEAL, size=12):
        gap = 0.18
        each = (w - gap * (len(steps) - 1)) / len(steps)
        for i, (head, body) in enumerate(steps):
            left = x + i * (each + gap)
            shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(y), Inches(each),
                                           Inches(0.8))
            shape.fill.solid()
            shape.fill.fore_color.rgb = color if i % 2 == 0 else NAVY
            shape.line.fill.background()
            frame = shape.text_frame
            frame.word_wrap = True
            frame.margin_left = frame.margin_right = Inches(0.04)
            p = frame.paragraphs[0]
            p.text, p.alignment = head, PP_ALIGN.CENTER
            p.font.size, p.font.bold, p.font.color.rgb = Pt(size + 1), True, WHITE
            if i < len(steps) - 1:
                arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + each + 0.02), Inches(y + 0.3),
                                               Inches(gap - 0.04), Inches(0.2))
                arrow.fill.solid()
                arrow.fill.fore_color.rgb = AMBER
                arrow.line.fill.background()
            self.text(slide, body, left + 0.03, y + 0.95, each - 0.06, h - 0.95, size)


# ------------------------------------------------------------------------ data
class Data:
    def __init__(self):
        read = lambda name: pd.read_csv(METRICS_DIR / name)  # noqa: E731
        self.cfg = load_config()
        self.run = json.loads((METRICS_DIR / "run_summary.json").read_text(encoding="utf-8"))
        self.metrics, self.revenue = read("benchmarks.csv"), read("revenue_metrics.csv")
        self.recon, self.em = read("reconciliation_metrics.csv"), read("unconstraining.csv")
        self.scenarios = json.loads((ASSETS / "scenarios.json").read_text(encoding="utf-8"))
        truth = self.metrics[self.metrics.target == "unconstrained_truth"]
        self.overall = truth[truth.scope == "overall"].set_index("model")
        self.observed = self.metrics[(self.metrics.target == "observed")
                                     & (self.metrics.scope == "overall")].set_index("model")
        self.by_lead = truth[truth.scope == "lead"]
        self.by_segment = truth[truth.scope == "segment"]
        self.by_property = truth[truth.scope == "property"]
        self.leads = sorted(self.by_lead.lead_time.unique().astype(int), reverse=True)
        events = [json.loads(line) for line in
                  (LOGS_DIR / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        self.training = {e["model"]: e for e in events if e["event"] == "model_trained" and e["tag"] == "production"}
        service = InferenceService()
        self.examples = []
        for example in service.metadata()["flow_examples"]:
            request = schemas.FlowRequest(**{k: v for k, v in example.items() if k != "name"})
            self.examples.append({"name": example["name"], **service.flow(request)})
        self.importance = self.examples[0]["stage_metrics"]["feature_importance"]

    def lead_grid(self, column):
        grid = self.by_lead.pivot_table(index="model", columns="lead_time", values=column)
        return {m: [grid.loc[m, t] for t in self.leads] for m in MODELS}

    def best(self, column, scope_frame=None):
        frame = self.overall if scope_frame is None else scope_frame
        return frame[column].idxmin()


def grid_rows(grid, leads, fmt, pick=min):
    """Table rows for model x lead plus the cells holding the best value per column."""
    rows = [["Model"] + [f"t={t}" for t in leads]] + [[NAMES[m]] + [fmt.format(v) for v in grid[m]] for m in MODELS]
    best = set()
    for c in range(len(leads)):
        winner = pick(MODELS, key=lambda m: grid[m][c])
        best.add((MODELS.index(winner) + 1, c + 1))
    return rows, best


def column_best(rows, columns):
    """columns: {col_index: key function on the cell text}; lowest key wins."""
    best = set()
    for c, key in columns.items():
        best.add((min(range(1, len(rows)), key=lambda r: key(rows[r][c])), c))
    return best


# --------------------------------------------------------------------- content
def front_matter(deck, d):
    slide = deck._blank("Hospitality Demand Forecasting", dark=True, size=44, top=2.0, height=1.0)
    deck.text(slide, "Room nights and room revenue over stay date × days to arrival", 0.6, 3.15, 12, 0.5, 22, WHITE)
    deck.text(slide, "End-to-end flow, models, metrics and scenarios", 0.6, 3.75, 12, 0.5, 18,
              RGBColor(0x7D, 0xD3, 0xC7))
    deck.text(slide, f"All data is synthetic  ·  Backtest: {d.run['folds']} folds × {d.run['test_days_per_fold']} "
                     f"stay dates  ·  Data to {d.run['data']['last_date']}", 0.6, 6.5, 12, 0.4, 13, WHITE)
    return deck.slide("Table of contents")  # filled after all sections exist


def overview(deck, d):
    o, em = d.overall, d.run["unconstraining"]
    best = d.best("wmape")
    deck.divider(1, "Overview", "The answer first, then the business problem")
    s = deck.slide("Executive summary", "Learned models cut forecast error well below classical pickup, mainly at "
                                        "long lead times")
    deck.stat(s, 0.6, 1.9, 3.0, f"{o.wmape[best]:.3f}", f"Best WMAPE ({NAMES[best]}); lower is better")
    deck.stat(s, 3.75, 1.9, 3.0, f"{o.wmape.mult_pickup:.3f}", "Multiplicative pickup WMAPE (reference)", AMBER)
    deck.stat(s, 6.9, 1.9, 3.0, f"{o.wmape.additive_pickup:.3f}", "Additive pickup WMAPE (tougher benchmark)", AMBER)
    deck.stat(s, 10.05, 1.9, 2.8, f"{em['wmape_em_vs_truth']:.1%}",
              f"Censoring error after EM, from {em['wmape_observed_vs_truth']:.1%}")
    deck.card(s, 0.6, 3.6, 3.9, 3.0, "What works",
              ["N-HiTS and the ensemble rank first and second overall.",
               "Gains are largest 90 to 30 days before arrival.",
               "Revenue error shrinks sharply as arrival approaches."], size=14)
    deck.card(s, 4.7, 3.6, 3.9, 3.0, "Watch out",
              ["At 14 and 7 days the learned models barely beat classical pickup.",
               "P10–P90 ranges are too narrow.",
               "Sold-out compression dates can be badly under-forecast."], accent=AMBER, size=14)
    deck.card(s, 8.8, 3.6, 3.9, 3.0, "Not yet shown",
              ["Accuracy on real hotel data: every number here is from a synthetic generator.",
               "Causal price response: the BAR slider is model sensitivity only."], accent=NAVY, size=14)

    s = deck.slide("The business problem: a two-dimensional booking surface",
                   "For every stay date, rooms on the books grow as arrival approaches")
    surface = [["Stay date \\ days to arrival", "t=90", "t=60", "t=30", "t=14", "t=7", "t=0 (final)"],
               ["Past stay date", "known", "known", "known", "known", "known", "known"],
               ["Stay date 14 days away", "known", "known", "known", "known (today)", "forecast", "forecast"],
               ["Stay date 60 days away", "known", "known (today)", "forecast", "forecast", "forecast", "forecast"]]
    deck.table(s, surface, 0.6, 1.8, 12.1, [3, 1, 1.4, 1, 1.4, 1, 1.3], 14, 0.5)
    props = list(d.cfg["properties"])
    for i, (name, label) in enumerate(zip(props, ["Urban convention", "Beach resort", "Airport"])):
        pc = d.cfg["properties"][name]
        deck.card(s, 0.6 + i * 4.1, 4.2, 3.9, 1.35, label,
                  [f"{name}", f"{pc['capacity']} rooms · base rate ${pc['base_rate']:.0f}"])
    deck.text(s, "Four market segments: Corporate_Neg (negotiated, books late) · Transient_BAR (public rate) · "
                 "OTA_Discount (books early) · Group (blocks, books earliest). Outputs: final room nights, "
                 "the remaining booking curve with P10/P50/P90, and room revenue.", 0.6, 5.9, 12.1, 0.8, 14)


def documentation(deck, d):
    deck.divider(2, "Documentation: the end-to-end flow", "How data becomes a forecast, and how it is served")
    s = deck.slide("End-to-end flow at a high level", "Seven stages, each with its own check metric")
    deck.flow(s, [("1 Data", ["Synthetic PMS snapshots", "Check: occupancy, sell-out share"]),
                  ("2 Unconstrain", ["EM restores lost demand on sold-out dates", "Check: WMAPE vs truth"]),
                  ("3 Features", ["Pace, pickup velocity, comparables, price", "Check: no future data"]),
                  ("4 Forecast", ["Eight model families", "Check: WMAPE, bias, pinball"]),
                  ("5 Revenue", ["On-books revenue + pickup × marginal ADR", "Check: revenue WMAPE"]),
                  ("6 Reconcile", ["Segment → property → portfolio", "Check: WMAPE per level"]),
                  ("7 Evaluate & serve", ["Backtest, API, Streamlit", "Check: skill score, latency"])],
              0.6, 2.0, 12.1, 3.0, size=13)
    deck.card(s, 0.6, 5.2, 12.1, 1.4, "One command", "python scripts/run_pipeline.py generates data, fits EM, "
              f"trains every model, backtests and saves artifacts (about {d.run['runtime_seconds']:.0f} s on "
              f"{d.run['device']['device_name']}).", size=14)

    s = deck.slide("System architecture and request flow", "The UI and the API share one inference service")
    deck.flow(s, [("Streamlit UI", ["Flow tab and five analysis tabs"]),
                  ("Flask REST API", ["Pydantic validation, Swagger, latency log"]),
                  ("InferenceService", ["One native worker thread, GPU access serialised"]),
                  ("Model suite", ["Saved checkpoints and boosters in output/models"]),
                  ("Response", ["Trajectory, ADR, revenue, reconciliation"])], 0.6, 1.9, 12.1, 2.2, size=13)
    deck.card(s, 0.6, 4.4, 5.9, 2.2, "If the API is down",
              "Streamlit calls the same InferenceService in-process and shows a warning, so the results match.",
              size=14)
    deck.card(s, 6.8, 4.4, 5.9, 2.2, "Observability",
              ["training_metrics.jsonl: device, epochs, training time",
               "evaluation_audit.jsonl: fold windows and scores",
               "flask_api.jsonl: request status and latency"], size=14)

    s = deck.slide("Repository, how to run it, and outputs", "hospitality-demand-forecasting/")
    deck.table(s, [["Path", "Responsibility"],
                   ["configs/config.yaml", "Properties, segments, seeds, hyperparameters"],
                   ["src/data", "Synthetic PMS generator and EM unconstraining"],
                   ["src/features", "Leakage-safe pace features and comparable dates"],
                   ["src/models", "All model tiers, reconciliation and the combined suite"],
                   ["src/evaluation", "Rolling-origin backtest and metrics"],
                   ["src/api, src/app", "Flask API, inference service, flow trace, Streamlit"],
                   ["scripts, tests", "Pipeline, screenshots, README tables, pytest"],
                   ["output/", "models, metrics, logs, screenshots, data"],
                   ["presentation/", "This deck and the scripts that rebuild it"]],
               0.6, 1.8, 7.9, [2.2, 5], 13, 0.45)
    deck.card(s, 8.8, 1.8, 3.9, 4.5, "Commands",
              ["make setup", "make pipeline", "make test", "make screenshots", "make api  → port 5000/apidocs",
               "make app  → port 8501", "make all"], size=15)

    s = deck.slide("REST API", "Six endpoints; invalid fields return 422, unservable requests return 400")
    deck.table(s, [["Endpoint", "Input", "Returns"],
                   ["GET /api/v1/health", "—", "Status, GPU, VRAM, artifacts, version"],
                   ["GET /api/v1/metadata", "—", "Properties, segments, capacities, scenarios, flow examples"],
                   ["POST /api/v1/forecast/trajectory", "Series, stay date, cutoff, OTB, BAR, event, model",
                    "P10/P50/P90 curve, benchmarks, ADR, revenue"],
                   ["POST /api/v1/forecast/batch", "Property, date range, cutoff, method",
                    "Segment rows and reconciled totals"],
                   ["POST /api/v1/forecast/flow", "Series, stay date, cutoff", "Every stage with its metrics"],
                   ["GET /api/v1/benchmarks", "—", "Backtest metric tables"]],
               0.6, 1.9, 12.1, [3.3, 4, 4.6], 14, 0.55)
    deck.text(s, "model_name: ensemble, tft, nhits, xgboost, mult_pickup. No authentication: the server binds to "
                 "localhost and needs auth and TLS before any wider exposure.", 0.6, 6.0, 12.1, 0.6, 13, MUTED)


def stages(deck, d):
    em = d.run["unconstraining"]
    deck.divider(3, "Data, unconstraining and features", "Stages 1 to 3, with stage-level metrics")
    s = deck.slide("Stage 1: synthetic property-management data",
                   "Realistic structure, with the true uncensored demand kept for scoring")
    data = d.run["data"]
    deck.stat(s, 0.6, 1.9, 2.8, str(data["days"]), "Stay dates")
    deck.stat(s, 3.5, 1.9, 2.8, str(data["series"]), "Series (property × segment)")
    deck.stat(s, 6.4, 1.9, 2.8, f"{data['mean_final_occupancy']:.1%}", "Mean final occupancy")
    deck.stat(s, 9.3, 1.9, 3.2, f"{em['sellout_property_dates_share']:.1%}", "Property-dates that sold out", AMBER)
    deck.table(s, [["Segment", "Curve midpoint (days)", "Daily wash", "Rate factor", "Dynamic price", "Elasticity"]]
               + [[k, v["curve_mid"], f"{v['wash']:.1%}", v["rate_factor"], "yes" if v["dynamic"] else "no",
                   v["elasticity"]] for k, v in d.cfg["segments"].items()],
               0.6, 3.5, 12.1, [2.5, 2, 1.3, 1.3, 1.5, 1.3], 13, 0.4)
    deck.text(s, "Also modelled: day-of-week and annual seasonality, citywide conference spikes, cancellations, price "
                 "compression near capacity, and hard capacity censoring once a property fills.", 0.6, 5.8, 12.1, 0.7,
              14)

    s = deck.slide("Stage 2: EM demand unconstraining",
                   f"Censoring error falls from {em['wmape_observed_vs_truth']:.1%} to "
                   f"{em['wmape_em_vs_truth']:.1%}, but does not disappear")
    for i, (key, label) in enumerate((("property_id", "By property"), ("market_segment", "By segment"))):
        groups = d.em.groupby(key)
        errors = [[(g[c] - g.true_demand).abs().sum() / g.true_demand.sum() for _, g in groups]
                  for c in ("observed_censored", "em_unconstrained")]
        deck.chart(s, [k.replace("PROP_", "") for k, _ in groups],
                   [("Censored", errors[0]), ("After EM", errors[1])], 0.6 + i * 4.3, 1.8, 4.1, 3.5, fmt="0%",
                   labels=True, title=label)
    deck.card(s, 9.3, 1.8, 3.4, 3.5, "How it works",
              ["Demand per property, segment and weekday is treated as Normal(μ, σ).",
               "A sold-out date only says demand ≥ rooms sold.",
               "E-step: expected demand above that point. M-step: refit μ and σ."], size=13)
    deck.text(s, f"{em['censored_series_dates']} censored series-dates; converged in {em['iterations']} iterations. "
                 "One mean per weekday ignores season and events, which is why large compression dates stay "
                 "under-estimated.", 0.6, 5.6, 12.1, 0.8, 14)

    s = deck.slide("Stage 3: leakage-safe features",
                   "Everything is computed only from what was known on the forecast date")
    deck.chart(s, [f["feature"] for f in d.importance][::-1], [("Share of gain", [f["share"] for f in d.importance]
               [::-1])], 0.6, 1.8, 7.0, 4.8, kind=XL_CHART_TYPE.BAR_CLUSTERED, fmt="0%", labels=True,
               title="XGBoost: top features by split gain")
    deck.card(s, 7.9, 1.8, 4.8, 2.3, "Feature families",
              ["Pace: on-books rooms, 7 and 14 day pickup, versus last year",
               "Comparables: 8 same-weekday dates completed before the forecast date",
               "Context: BAR, event flag, weekday, season, property occupancy"], size=13)
    deck.card(s, 7.9, 4.3, 4.8, 2.3, "Leakage controls",
              ["A test alters every future value and checks the features do not change.",
               "EM, scalers and weights are refitted inside each backtest fold."], size=13)


def models(deck, d):
    deck.divider(4, "The models", "Eight forecasters, a marginal ADR model and two reconciliation methods")
    t = d.training

    def cost(key):
        e = t.get(key)
        return "closed form" if e is None else f"{e['seconds']:.0f} s, {e['device'].upper()}"

    s = deck.slide("Model catalogue", "From spreadsheet-style benchmarks to deep sequence models")
    deck.table(s, [["Model", "Family", "Learns", "Uncertainty", "Training (production)"],
                   ["Additive pickup", "Classical", "Average rooms still to come", "Residual quantiles", "none"],
                   ["Multiplicative pickup", "Classical", "Chain-ladder growth ratio", "Residual quantiles", "none"],
                   ["Fourier ridge", "Stay-date regression", "Seasonality, events, last year",
                    "Residual quantiles", cost("fourier")],
                   ["N-HiTS", "Deep MLP", "Whole remaining curve", "Quantile outputs", cost("nhits")],
                   ["Compact TFT", "Deep attention", "Whole remaining curve", "Quantile outputs", cost("tft")],
                   ["XGBoost", "Boosted trees", "Pickup beyond comparables", "Quantile outputs",
                    cost("xgboost_pace")],
                   ["LightGBM", "Boosted trees", "Median pickup", "Residual quantiles", cost("lightgbm_pace")],
                   ["Ensemble", "Blend", "Weights per lead time", "Weighted quantiles", "weights only"],
                   ["Marginal ADR", "Boosted trees", "Price of rooms still to book", "Point",
                    cost("xgboost_marginal_adr")]],
               0.6, 1.8, 12.1, [2.3, 2, 3.2, 2.2, 2.2], 13, 0.45)

    s = deck.slide("Classical pickup and Fourier baseline", "Simple, transparent, and still hard to beat close in")
    deck.card(s, 0.6, 1.8, 3.9, 4.8, "Additive pickup",
              ["Forecast = on books + average pickup of 8 comparable dates.",
               f"Overall WMAPE {d.overall.wmape.additive_pickup:.3f}.",
               "Strength: stable at long leads.", "Weakness: ignores today's pace level and price."], size=14)
    deck.card(s, 4.7, 1.8, 3.9, 4.8, "Multiplicative pickup",
              ["Forecast = on books × (comparable final ÷ comparable on books).",
               f"Overall WMAPE {d.overall.wmape.mult_pickup:.3f}; the reference for skill score.",
               "Weakness: unstable when few rooms are on the books."], size=14)
    deck.card(s, 8.8, 1.8, 3.9, 4.8, "Fourier ridge",
              ["Ridge regression with 3 weekly and 6 yearly harmonics, events and the 364-day lag.",
               f"Overall WMAPE {d.overall.wmape.fourier:.3f}.",
               "Ignores bookings already on hand, so its error is the same at every lead.",
               "Used as the independent property and portfolio forecast."], size=14)

    s = deck.slide("Deep global models: N-HiTS and compact TFT",
                   "One network for all series, forecasting the whole remaining curve from any cutoff")
    deck.card(s, 0.6, 1.8, 3.9, 3.3, "N-HiTS",
              ["Three stacks at different time resolutions.",
               f"{t['nhits']['parameters']:,} parameters.",
               f"Overall WMAPE {d.overall.wmape.nhits:.3f}."], size=14)
    deck.card(s, 4.7, 1.8, 3.9, 3.3, "Compact TFT",
              ["Variable selection, LSTM, causal attention.",
               f"{t['tft']['parameters']:,} parameters.", f"Overall WMAPE {d.overall.wmape.tft:.3f}.",
               "A simplified version of the published design."], size=14)
    deck.card(s, 8.8, 1.8, 3.9, 3.3, "Shared design",
              ["Positions after the cutoff are masked.",
               "Predicts the residual around comparable pickup.",
               "Pinball loss for P10, P50, P90."], size=14)
    deck.text(s, f"Custom PyTorch, bf16 mixed precision on CUDA, {d.cfg['deep']['epochs']} epochs. Written in-house "
                 "because the NeuralForecast library fixes the horizon at training time.", 0.6, 5.4, 12.1, 0.8, 14)

    s = deck.slide("Gradient-boosted pace model and marginal ADR engine",
                   "Trees forecast pickup; a second model prices it")
    deck.card(s, 0.6, 1.8, 5.9, 2.7, "Pace models",
              [f"XGBoost quantile model on CUDA: WMAPE {d.overall.wmape.xgboost:.3f}.",
               f"LightGBM median model: WMAPE {d.overall.wmape.lightgbm:.3f}. The installed package has no GPU "
               "support, so it runs on CPU.",
               f"{len(FEATURE_NAMES)} features, including the target lead, so one model draws the whole curve."],
              size=14)
    deck.card(s, 6.8, 1.8, 5.9, 2.7, "Marginal pickup ADR",
              ["Predicts the average rate of rooms booked between today and arrival, as a ratio to BAR.",
               "Weighted by the number of rooms picked up."], size=14)
    deck.card(s, 0.6, 4.8, 12.1, 1.7, "Coupled revenue equation",
              "Expected revenue = revenue on books + (forecast final rooms − rooms on books) × marginal ADR. "
              "Final rooms are limited to what the property can still sell.", accent=AMBER, size=16)

    s = deck.slide("Ensemble weights shift with lead time",
                   "Weights are inverse squared validation error, never fitted on test dates")
    weights = d.run["ensemble_weights"]
    members = ["nhits", "tft", "xgboost", "mult_pickup"]
    deck.chart(s, [f"t={k}" for k in weights], [(NAMES[m], [weights[k][m] for k in weights]) for m in members],
               0.6, 1.8, 8.6, 4.8, kind=XL_CHART_TYPE.COLUMN_STACKED_100, fmt="0%")
    deck.card(s, 9.5, 1.8, 3.2, 4.8, "Reading it",
              ["Multiplicative pickup gets little weight far out.",
               "Its share grows close to arrival, where it becomes competitive.",
               "Weights shown are those of the production suite."], size=14)

    s = deck.slide("Hierarchical reconciliation", "Make segment, property and portfolio numbers add up")
    deck.flow(s, [("12 segment series", ["Ensemble forecast"]), ("3 properties", ["Independent Fourier forecast"]),
                  ("1 portfolio", ["Independent Fourier forecast"])], 0.6, 1.9, 12.1, 1.7, size=14)
    deck.card(s, 0.6, 4.0, 5.9, 2.5, "Bottom-up", "Sum the segment forecasts. Always coherent, ignores the "
              "higher-level forecasts.", size=15)
    deck.card(s, 6.8, 4.0, 5.9, 2.5, "MinT (minimum trace)", "Blend all levels, weighting by how reliable and "
              "correlated their past errors are (shrinkage covariance), then re-aggregate.", size=15)


def comparison(deck, d):
    o = d.overall
    deck.divider(5, "Model comparison", "Overall, flow-level and stage-level metrics")
    s = deck.slide("Overall metrics for all models", "Green marks the best value in each column")
    rev = d.revenue.groupby("model").revenue_wmape.mean()
    rows = [["Model", "WMAPE", "Bias", "Skill", "Pinball", "P10–P90 cover", "WMAPE vs observed", "Revenue WMAPE*"]]
    for m in MODELS:
        rows.append([NAMES[m], f"{o.wmape[m]:.3f}", f"{o.bias_mpe[m]:+.3f}", f"{o.skill_score[m]:+.3f}",
                     f"{o.pinball[m]:.2f}", f"{o.coverage_80[m]:.0%}", f"{d.observed.wmape[m]:.3f}", f"{rev[m]:.3f}"])
    best = column_best(rows, {1: float, 2: lambda v: abs(float(v)), 3: lambda v: -float(v), 4: float,
                              5: lambda v: abs(float(v.strip('%')) - 80), 6: float, 7: float})
    deck.table(s, rows, 0.6, 1.8, 12.1, [2.6, 1, 1, 1, 1, 1.4, 1.7, 1.5], 14, 0.45, best)
    deck.text(s, "Scored against true unconstrained demand unless stated. *Mean of the five lead times, against "
                 "observed revenue. Cover should be close to 80%.", 0.6, 6.15, 12.1, 0.5, 12, MUTED)

    ranked = o.sort_values("wmape")
    s = deck.slide("Ranking by error and by skill", "Learned models cluster together, well ahead of the reference")
    deck.chart(s, [NAMES[m] for m in ranked.index], [("WMAPE", ranked.wmape)], 0.6, 1.8, 6.0, 4.8, labels=True,
               title="WMAPE (lower is better)")
    deck.chart(s, [NAMES[m] for m in ranked.index], [("Skill", ranked.skill_score)], 6.8, 1.8, 5.9, 4.8,
               fmt="0.00", labels=True, title="Pickup skill score (higher is better)")

    wmape = d.lead_grid("wmape")
    s = deck.slide("Error by lead time", "All booking-curve methods sharpen as arrival approaches")
    deck.chart(s, [f"t={t}" for t in d.leads], [(NAMES[m], wmape[m]) for m in MODELS], 0.6, 1.7, 12.1, 5.1,
               kind=XL_CHART_TYPE.LINE_MARKERS, fmt="0.00")
    for column, title, takeaway, fmt, pick in (
            ("wmape", "WMAPE by lead time", "The winner changes with the horizon", "{:.3f}", min),
            ("skill_score", "Pickup skill score by lead time", "Skill is large far out and small close in",
             "{:+.3f}", max),
            ("bias_mpe", "Forecast bias by lead time", "Most models run slightly low", "{:+.3f}", None),
            ("pinball", "Pinball loss by lead time", "Quality of the whole P10/P50/P90 range, in rooms", "{:.2f}",
             min),
            ("coverage_80", "P10–P90 coverage by lead time", "Nominal is 80%; most ranges are too narrow",
             "{:.0%}", None)):
        grid = d.lead_grid(column)
        rows, best = grid_rows(grid, d.leads, fmt, pick or min)
        if pick is None:
            target = 0.8 if column == "coverage_80" else 0.0
            best = {(min(range(8), key=lambda i: abs(grid[MODELS[i]][c] - target)) + 1, c + 1)
                    for c in range(len(d.leads))}
        s = deck.slide(title, takeaway)
        deck.table(s, rows, 0.6, 1.8, 12.1, [2.4, 1, 1, 1, 1, 1], 14, 0.47, best)

    for frame, key, title in ((d.by_segment, "market_segment", "Comparison by market segment"),
                              (d.by_property, "property_id", "Comparison by property")):
        grid = frame.groupby(["model", key])[["wmape", "skill_score"]].mean()
        cols = sorted(frame[key].unique())
        s = deck.slide(title, "WMAPE, mean over the five lead times (skill score in brackets)")
        rows = [["Model"] + [c.replace("PROP_", "") for c in cols]]
        rows += [[NAMES[m]] + [f"{grid.wmape[m, c]:.3f}  ({grid.skill_score[m, c]:+.2f})" for c in cols]
                 for m in MODELS]
        best = column_best(rows, {i: lambda v: float(v.split()[0]) for i in range(1, len(cols) + 1)})
        deck.table(s, rows, 0.6, 1.8, 12.1, [2.4] + [2] * len(cols), 14, 0.47, best)

    s = deck.slide("Stage-level metric: room revenue", "Revenue error shrinks sharply as arrival approaches")
    grid = {m: [d.revenue[(d.revenue.model == m) & (d.revenue.lead_time == t)].revenue_wmape.iloc[0]
                for t in d.leads] for m in MODELS}
    rows, best = grid_rows(grid, d.leads, "{:.3f}")
    deck.table(s, rows, 0.6, 1.8, 12.1, [2.4, 1, 1, 1, 1, 1], 14, 0.47, best)

    s = deck.slide("Stage-level metric: reconciliation",
                   "Summing segments beats the independent forecast; MinT does not consistently beat bottom-up")
    for i, level in enumerate(("portfolio", "property", "segment")):
        sub = d.recon[d.recon.level == level]
        deck.chart(s, [f"t={t}" for t in d.leads],
                   [(label, [sub[(sub.method == m) & (sub.lead_time == t)].wmape.iloc[0] for t in d.leads])
                    for m, label in (("base", "Base"), ("bottom_up", "Bottom-up"), ("mint", "MinT"))],
                   0.6 + i * 4.1, 1.8, 3.95, 4.2, fmt="0.00", title=f"{level.title()} WMAPE")
    deck.text(s, "Base = independent Fourier forecast at portfolio and property level, ensemble at segment level.",
              0.6, 6.2, 12.1, 0.4, 12, MUTED)

    s = deck.slide("Which models take part in which stage", "A map of the whole flow")
    deck.table(s, [["Model", "Uses EM demand", "Uses features", "Curve + range", "Revenue", "In ensemble",
                    "In API"],
                   ["Additive pickup", "yes (comparables)", "comparables", "yes", "yes", "no", "no"],
                   ["Multiplicative pickup", "yes (comparables)", "comparables", "yes", "yes", "yes", "yes"],
                   ["Fourier ridge", "yes (target)", "calendar, events", "yes", "yes", "no", "baseline"],
                   ["N-HiTS", "yes (target)", "curve + context", "yes", "yes", "yes", "yes"],
                   ["Compact TFT", "yes (target)", "curve + context", "yes", "yes", "yes", "yes"],
                   ["XGBoost", "yes (target)", "tabular pace", "yes", "yes", "yes", "yes"],
                   ["LightGBM", "yes (target)", "tabular pace", "final only", "yes", "no", "no"],
                   ["Ensemble", "via members", "via members", "yes", "yes", "—", "default"]],
               0.6, 1.8, 12.1, [2.4, 1.9, 1.9, 1.5, 1.1, 1.3, 1.1], 13, 0.47)

    s = deck.slide("Flow-level metrics", "From raw data to served forecast")
    log = [json.loads(line) for line in (LOGS_DIR / "flask_api.jsonl").read_text(encoding="utf-8").splitlines()]
    latency = pd.Series([e["latency_ms"] for e in log])
    best = d.best("wmape")
    deck.table(s, [["Stage", "Headline metric", "Value"],
                   ["1 Data", "Mean occupancy / sold-out property-dates",
                    f"{d.run['data']['mean_final_occupancy']:.1%} / "
                    f"{d.run['unconstraining']['sellout_property_dates_share']:.1%}"],
                   ["2 Unconstraining", "WMAPE vs true demand, censored → EM",
                    f"{d.run['unconstraining']['wmape_observed_vs_truth']:.1%} → "
                    f"{d.run['unconstraining']['wmape_em_vs_truth']:.1%}"],
                   ["3 Features", "Largest XGBoost gain share",
                    f"{d.importance[0]['feature']} {d.importance[0]['share']:.0%}"],
                   ["4 Forecast", "Best overall WMAPE", f"{NAMES[best]} {o.wmape[best]:.3f}"],
                   ["5 Revenue", "Ensemble revenue WMAPE, t=90 → t=7",
                    f"{rev_at(d, 90):.3f} → {rev_at(d, 7):.3f}"],
                   ["6 Reconciliation", "Portfolio WMAPE at t=30, base → bottom-up",
                    f"{recon_at(d, 'base'):.3f} → {recon_at(d, 'bottom_up'):.3f}"],
                   ["7 Serving", "API latency, median / 95th percentile (logged requests)",
                    f"{latency.median():.0f} ms / {latency.quantile(0.95):.0f} ms"],
                   ["End to end", "Full pipeline runtime", f"{d.run['runtime_seconds']:.0f} s"]],
               0.6, 1.8, 12.1, [2.5, 6, 3.6], 14, 0.48)


def rev_at(d, lead):
    return d.revenue[(d.revenue.model == "ensemble") & (d.revenue.lead_time == lead)].revenue_wmape.iloc[0]


def recon_at(d, method, level="portfolio", lead=30):
    r = d.recon
    return r[(r.method == method) & (r.level == level) & (r.lead_time == lead)].wmape.iloc[0]


def examples(deck, d):
    a, b = d.examples
    deck.divider(6, "Two examples through every stage", "A sold-out date and a normal date")

    def level(e, name):
        r = next(x for x in e["reconciliation"] if x["level"] == name)
        return f"{r['base']:.0f} / {r['bottom_up']:.0f} / {r['mint']:.0f} / {r['true_demand']:.0f}"

    s = deck.slide("Stage-by-stage metrics for both examples", "The normal date is easy; the sold-out date is not")
    rows = [["Stage", "Metric", "A: sold-out compression date", "B: normal date"]]
    lines = [("Setup", "Series", lambda e: f"{e['property_id'].replace('PROP_', '')} / {e['market_segment']}"),
             ("Setup", "Stay date, cutoff", lambda e: f"{e['stay_date']}, t={e['lead_time']}"),
             ("1 Data", "Rooms sold / property occupancy",
              lambda e: f"{e['data']['observed_final']:.0f} / {e['data']['occupancy_pct']:.0f}%"),
             ("2 EM", "Estimate / true demand", lambda e: f"{e['unconstraining']['em_estimate']:.1f} / "
              f"{e['unconstraining']['true_demand']:.0f}"),
             ("3 Features", "On books / comparable pickup", lambda e: f"{e['features']['values']['otb_rooms']:.0f} / "
              f"{e['features']['values']['comp_pickup_to_target']:.1f}"),
             ("5 Revenue", "Forecast / actual", lambda e: f"${e['revenue']['forecast_revenue']:,.0f} / "
              f"${e['revenue']['actual_revenue']:,.0f}"),
             ("5 Revenue", "Marginal ADR forecast", lambda e: f"${e['revenue']['marginal_adr']:,.0f}"),
             ("6 Property", "Base / bottom-up / MinT / true", lambda e: level(e, "property")),
             ("6 Portfolio", "Base / bottom-up / MinT / true", lambda e: level(e, "portfolio"))]
    rows += [[stage, metric, fn(a), fn(b)] for stage, metric, fn in lines]
    deck.table(s, rows, 0.6, 1.8, 12.1, [1.8, 3.3, 3.5, 3.5], 13, 0.46)

    s = deck.slide("Stage 4: every model on both examples", "Out-of-sample backtest forecasts of final room nights")
    found = [{f["model"]: f for f in e["forecasts"]} for e in (a, b)]
    rows = [["Model", "A: P10 / P50 / P90", "A: error", "B: P10 / P50 / P90", "B: error"]]
    for m in MODELS:
        row = [NAMES[m]]
        for f in found:
            row += [f"{f[m]['p10']:.0f} / {f[m]['p50']:.0f} / {f[m]['p90']:.0f}", f"{f[m]['abs_error']:.1f}"]
        rows.append(row)
    deck.table(s, rows, 0.6, 1.8, 12.1, [2.6, 2.8, 1.4, 2.8, 1.4], 14, 0.45, column_best(rows, {2: float, 4: float}))
    inside = sum(f["inside_interval"] for f in a["forecasts"])
    deck.text(s, f"True demand: A = {a['unconstraining']['true_demand']:.0f}, B = "
                 f"{b['unconstraining']['true_demand']:.0f}. On A, {inside} of {len(a['forecasts'])} ranges contain "
                 "the truth. Two dates cannot rank models.", 0.6, 6.1, 12.1, 0.5, 13, AMBER)


def story(deck, d):
    deck.divider(7, "Scenario story in the Streamlit workbench", "A revenue manager's week, told through screenshots")
    shots = lambda name: SCREENSHOTS_DIR / f"{name}.png"  # noqa: E731
    s = deck.slide("The story in five scenarios", "Each pre-loaded scenario is a different forecasting problem")
    rows = [["#", "Scenario", "Stay date, t", "On books", "Ensemble P50 (P10–P90)", "Mult. pickup", "Actual"]]
    for i, c in enumerate(d.scenarios, 1):
        rows.append([i, c["name"], f"{c['stay_date']}, {c['current_lead_time']}", f"{c['current_otb_rooms']:.0f}",
                     f"{c['unconstrained_demand_p50']:.0f} ({c['p10']:.0f}–{c['p90']:.0f})",
                     f"{c['mult_pickup_final']:.0f}",
                     "not yet known" if c["actual_final"] is None else f"{c['actual_final']:.0f}"])
    deck.table(s, rows, 0.6, 1.8, 12.1, [0.4, 3.6, 1.9, 1, 2.4, 1.3, 1.3], 13, 0.5)
    deck.text(s, "The four past dates calibrated intervals and blend weights, so they illustrate behaviour; they are not "
                 "out-of-sample accuracy. Actuals are capped where the hotel sold out.", 0.6, 5.2, 12.1, 0.6, 13, MUTED)

    for i, c in enumerate(d.scenarios, 1):
        p50, actual = c["unconstrained_demand_p50"], c["actual_final"]
        if actual is None:
            verdict = "No actual yet: the curve is a calendar-based placeholder, so treat it with extra caution."
        elif c["sold_out_lead"] not in (None, 0) and p50 > actual:
            verdict = (f"The hotel filled {c['sold_out_lead']} days out, capping sales at {actual:.0f}; the forecast "
                       "is of demand, so it sits above.")
        else:
            inside = "inside" if c["p10"] <= actual <= c["p90"] else "outside"
            verdict = f"Actual {actual:.0f} against {p50:.0f} forecast, {inside} the P10–P90 range."
        s = deck.slide(f"Scenario {i}: {c['name']}", verdict)
        deck.picture(s, ASSETS / f"scenario_{i}.png", 0.5, 1.75, 8.6, 5.2, crop=(360, 222, 1380, 1050),
                     alt=f"Booking curve screen for {c['name']}")
        deck.card(s, 9.4, 1.75, 3.3, 5.0, f"{c['market_segment']}",
                  [f"{c['property_id']}", f"{c['stay_date']}, {c['current_lead_time']} days out",
                   f"On books: {c['current_otb_rooms']:.0f} rooms", f"Demand P50: {p50:.0f}",
                   f"Range: {c['p10']:.0f}–{c['p90']:.0f}", f"Property occupancy: {c['property_occupancy_pct']:.0f}%",
                   f"Marginal ADR: ${c['marginal_adr']:,.0f}", f"Segment revenue: ${c['total_revenue']:,.0f}"],
                  size=14)

    tour = [
        ("07_flow_1_data", "Flow 1: look at the raw booking curves", "Example A filled before arrival; B did not", 1130),
        ("08_flow_2_unconstraining", "Flow 2: restore the demand a sell-out hid",
         "EM recovers only part of the lost demand on Example A", 1230),
        ("09_flow_3_features", "Flow 3: see what the models are told",
         "Pace, price and comparables, all known at the cutoff", 1650),
        ("10_flow_4_forecast", "Flow 4: compare every model",
         "Every range misses on A; every range covers on B", 1720),
        ("11_flow_5_revenue", "Flow 5: turn rooms into revenue", "On-books revenue plus priced pickup", 1500),
        ("12_flow_6_reconciliation", "Flow 6: make the hierarchy add up",
         "Summed segments are closer to truth than the independent forecast on most levels", 1250),
        ("13_flow_7_overall", "Flow 7: judge on all dates, not two", "The overall table is the accuracy evidence", 1500),
        ("01_booking_curve_explorer", "Explore one booking curve", "Fan chart with benchmarks and actuals", 1130),
        ("02_revenue_adr_simulator", "Ask what-if on price and pace",
         "Model sensitivity only, not causal price elasticity", 920),
        ("03_benchmark_skill_matrix", "Check where each model is strong", "Heatmaps by lead time and segment", 1220),
        ("04_portfolio_reconciliation", "Roll out 14 days for a property", "Reconciled totals with CSV export", 1190),
        ("05_unconstraining_telemetry", "Monitor unconstraining and the system", "GPU status and request latency", 1480),
        ("06_flask_swagger_apidocs", "Integrate through the API", "Interactive Swagger documentation", None),
    ]
    for name, title, takeaway, bottom in tour:
        s = deck.slide(title, takeaway)
        if bottom is None:
            deck.picture(s, shots(name), 0.6, 1.75, 12.1, 5.2, crop=(0, 0, 1440, 720), alt=title)
            continue
        top = 215 if int(name[:2]) <= 6 else 480
        if name == "01_booking_curve_explorer" or bottom - top <= 750:
            deck.picture(s, shots(name), 0.6, 1.75, 12.1, 5.2, crop=(360, top, 1380, bottom), alt=title)
            continue
        middle = blank_row(shots(name), top, bottom)
        deck.picture(s, shots(name), 0.6, 1.75, 12.1, 5.2, crop=(360, top, 1380, middle), alt=title)
        s.shapes.title.text_frame.paragraphs[0].runs[0].text = f"{title} (1 of 2)"
        s = deck.slide(f"{title} (2 of 2)", takeaway)
        source = ASSETS / f"{name}_part2.png"
        Image.open(shots(name)).crop((360, middle, 1380, bottom)).save(source)
        deck.picture(s, source, 0.6, 1.75, 12.1, 5.2, alt=f"{title}, part 2")


def blank_row(path, top, bottom):
    """The empty pixel row nearest the middle, so a split does not cut through a chart or table."""
    image = Image.open(path).convert("L").crop((360, 0, 1380, bottom))
    target = (top + bottom) // 2

    def empty(y):
        low, high = image.crop((0, y - 4, image.width, y + 5)).getextrema()
        return low >= 250

    rows = [y for y in range(top + 200, bottom - 200) if empty(y)]
    return min(rows, key=lambda y: abs(y - target)) if rows else target


def closing(deck, d):
    deck.divider(8, "Conclusions and next steps", "What to trust, what to fix")
    s = deck.slide("Conclusions", "Use the learned ensemble for long-range planning, with eyes open")
    deck.card(s, 0.6, 1.8, 5.9, 4.8, "What the evidence supports",
              ["N-HiTS and the ensemble are the strongest overall.",
               "Beyond 30 days, learned models clearly improve on pickup methods.",
               "Close to arrival, classical pickup is nearly as good and far simpler.",
               "Unconstraining roughly halves censoring error.",
               "Summing segments is a sound reconciliation default."], size=15)
    deck.card(s, 6.8, 1.8, 5.9, 4.8, "Recommended next steps",
              ["Re-run on real PMS history before any operational use.",
               "Unconstrain with season and event effects, not only weekday.",
               "Widen intervals, for example with conformal calibration.",
               "Run price experiments or causal modelling before rate decisions.",
               "Add authentication, monitoring and scheduled retraining."], accent=AMBER, size=15)


def appendix(deck, d):
    deck.divider(9, "Appendix", "Formulas, settings, glossary and abbreviations")
    s = deck.slide("A1. Formulas", "B = rooms on books, t = days to arrival, C = 8 comparable dates")
    deck.table(s, [["Name", "Formula"],
                   ["Additive pickup", "B(s,0) = B(s,t) + mean over C of [B(c,0) − B(c,t)]"],
                   ["Multiplicative pickup", "B(s,0) = B(s,t) × Σ B(c,0) / Σ B(c,t)"],
                   ["EM E-step (sold out at x)", "E[Y | Y>x] = μ + σ·φ(a) / (1 − Φ(a)),  a = (x − μ) / σ"],
                   ["Revenue", "R(s,0) = R(s,t) + (B̂(s,0) − B(s,t)) × ADR(s, t→0)"],
                   ["WMAPE", "Σ |forecast − actual| / Σ actual"],
                   ["Bias (MPE)", "Σ (forecast − actual) / Σ actual"],
                   ["Pickup skill score", "1 − WMAPE(model) / WMAPE(multiplicative pickup)"],
                   ["Pinball loss", "max(q·(y − ŷ), (q − 1)·(y − ŷ)), averaged over q = 0.1, 0.5, 0.9"],
                   ["MinT", "ỹ = S (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ ŷ"]],
               0.6, 1.8, 12.1, [3, 9], 14, 0.47)
    s = deck.slide("A2. Backtest design and settings", "Rolling origin: train on the past, score on the future")
    bt, deep, xgb = d.cfg["backtest"], d.cfg["deep"], d.cfg["xgboost"]
    deck.table(s, [["Setting", "Value"],
                   ["Folds × test stay dates", f"{bt['n_folds']} × {bt['test_days']}"],
                   ["Validation window", f"{bt['val_days']} stay dates (weights, intervals, MinT)"],
                   ["Training cut-off", "Stay dates completed 90 days before the test window starts"],
                   ["Evaluated leads", ", ".join(map(str, bt["eval_leads"]))],
                   ["Deep models", f"{deep['epochs']} epochs, batch {deep['batch_size']}, learning rate {deep['lr']}"],
                   ["XGBoost", f"{xgb['n_estimators']} trees, depth {xgb['max_depth']}, rate {xgb['learning_rate']}"],
                   ["Hardware", f"{d.run['device']['device_name']}, CUDA {d.run['device']['cuda_version']}, "
                                f"{d.run['device']['precision']}"], ["Random seed", d.cfg["seed"]]],
               0.6, 1.8, 12.1, [3, 9], 14, 0.47)

    glossary = [
        ("A3. Glossary: hospitality terms", [
            ["Stay date", "The night the guest occupies the room."],
            ["Booking date / lead time", "When the reservation is made; days between that and arrival."],
            ["Days to arrival (t)", "Days left before the stay date; t=0 is arrival day."],
            ["On the books (OTB)", "Rooms or revenue already reserved for a stay date."],
            ["Room night", "One room occupied for one night."],
            ["Booking curve / pace", "How OTB builds up over lead time; pace compares it with a reference."],
            ["Pickup", "Net rooms added between two points in time."],
            ["Wash", "Loss from cancellations, no-shows or unused group rooms."],
            ["Capacity / occupancy", "Rooms available; share of them sold."]]),
        ("A4. Glossary: pricing and revenue management", [
            ["Revenue management", "Setting price and availability to earn the most from limited rooms."],
            ["ADR", "Average Daily Rate: room revenue divided by rooms sold."],
            ["RevPAR", "Revenue per available room: occupancy × ADR."],
            ["BAR", "Best Available Rate: the public flexible rate."],
            ["Marginal pickup ADR", "Average rate of the rooms still expected to book."],
            ["Compression", "Demand near or above capacity, often citywide, pushing rates up."],
            ["Constrained demand", "Sales limited by capacity; what the system records."],
            ["Unconstrained demand", "What would have sold with unlimited rooms."],
            ["Censoring / truncation", "Demand hidden because the hotel was full."]]),
        ("A5. Glossary: segments and distribution", [
            ["PMS", "Property Management System: the hotel's reservation record."],
            ["Market segment", "Group of guests with similar booking and price behaviour."],
            ["Corporate_Neg", "Companies on a negotiated rate; tend to book late."],
            ["Transient_BAR", "Individual guests paying the public rate."],
            ["OTA_Discount", "Online travel agency bookings at a discount."],
            ["Group", "Block of rooms for an event or party, booked early."],
            ["OTA", "Online Travel Agency."],
            ["Property / portfolio", "One hotel; all hotels together."],
            ["Event flag", "Marker for a citywide conference or event."]]),
        ("A6. Glossary: forecasting and machine learning", [
            ["Backtest / rolling origin", "Replaying the past, training only on what was known at the time."],
            ["Leakage", "Using information that would not have been available when forecasting."],
            ["Quantile (P10, P50, P90)", "Value the outcome is expected to fall below 10, 50 or 90% of the time."],
            ["Coverage", "Share of actuals that fall inside a predicted range."],
            ["Reconciliation", "Adjusting forecasts so that levels of a hierarchy add up."],
            ["Fourier terms", "Sine and cosine waves that describe seasonality."],
            ["Ensemble", "Weighted combination of several models."],
            ["Feature", "An input variable given to a model."],
            ["Mixed precision", "Using 16-bit and 32-bit arithmetic together to speed up GPU training."]]),
    ]
    for title, items in glossary:
        s = deck.slide(title)
        deck.table(s, [["Term", "Meaning"]] + items, 0.6, 1.4, 12.1, [3.2, 8.9], 14, 0.52)

    abbreviations = [
        ["ADR", "Average Daily Rate"], ["AMP", "Automatic Mixed Precision"], ["API", "Application Programming Interface"],
        ["BAR", "Best Available Rate"], ["bf16", "16-bit brain floating point"], ["BU", "Bottom-Up"],
        ["CUDA", "NVIDIA's GPU computing platform"], ["CV", "Cross-Validation"], ["DOW", "Day Of Week"],
        ["E2E", "End to end"], ["EM", "Expectation-Maximization"], ["GPU", "Graphics Processing Unit"],
        ["JSONL", "JSON Lines log format"], ["LSTM", "Long Short-Term Memory network"],
        ["LY", "Last Year (364 days earlier)"], ["MinT", "Minimum Trace reconciliation"],
        ["MLP", "Multi-Layer Perceptron"], ["MPE", "Mean Percentage Error (here: aggregate bias)"],
        ["N-HiTS", "Neural Hierarchical Interpolation for Time Series"], ["OTA", "Online Travel Agency"],
        ["OTB", "On The Books"], ["PMS", "Property Management System"], ["REST", "Representational State Transfer"],
        ["RevPAR", "Revenue Per Available Room"], ["RM", "Revenue Management"],
        ["TFT", "Temporal Fusion Transformer"], ["UI", "User Interface"], ["VRAM", "Video (GPU) memory"],
        ["WMAPE", "Weighted Mean Absolute Percentage Error"], ["XGBoost", "Extreme Gradient Boosting"],
    ]
    s = deck.slide("A7. Abbreviations")
    half = len(abbreviations) // 2
    for k in range(2):
        deck.table(s, [["Short", "Meaning"]] + abbreviations[k * half:(k + 1) * half], 0.6 + k * 6.15, 1.3, 5.95,
                   [1.3, 4.6], 12, 0.34)


def table_of_contents(deck, slide):
    slides = list(deck.prs.slides)
    starts = [slides.index(s) + 1 for _, s in deck.sections] + [len(slides) + 1]
    table = deck.table(slide, [["Section", "Slides"]] + [
        [title, f"{starts[i]}–{starts[i + 1] - 1}"] for i, (title, _) in enumerate(deck.sections)],
        0.6, 1.4, 12.1, [10, 2], 17, 0.55)
    for i, (_, target) in enumerate(deck.sections):  # clickable section names
        run = table.cell(i + 1, 0).text_frame.paragraphs[0].runs[0]
        link = slide.part.relate_to(target.part, "http://schemas.openxmlformats.org/officeDocument/2006/"
                                                 "relationships/slide")
        click = run._r.get_or_add_rPr().add_hlinkClick(link)
        click.set("action", "ppaction://hlinksldjump")


def main() -> None:
    data, deck = Data(), Deck()
    toc = front_matter(deck, data)
    for part in (overview, documentation, stages, models, comparison, examples, story, closing, appendix):
        part(deck, data)
    table_of_contents(deck, toc)
    deck.prs.save(OUT)
    print(f"saved {OUT.name}: {len(deck.prs.slides)} slides")


if __name__ == "__main__":
    main()
