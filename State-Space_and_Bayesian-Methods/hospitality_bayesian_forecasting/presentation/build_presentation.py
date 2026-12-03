"""Build the end-to-end deck from saved metrics and app screenshots.

    pytest tests/test_e2e_playwright.py         # app screenshots, outputs/flow_metrics.json
    python presentation/analyze_models.py       # every model through the flow (GPU for NUTS)
    python presentation/capture_scenarios.py    # scenario screenshots and numbers
    python presentation/build_presentation.py   # needs python-pptx and Pillow
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageChops  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

from glossary import ABBREVIATIONS, HOTEL_TERMS, MODEL_TERMS  # noqa: E402
from src.utils.config import load_settings  # noqa: E402

ASSETS = HERE / "assets"
SHOTS = ROOT / "outputs" / "screenshots"
OUT = HERE / "State_Space_Bayesian_Forecasting_E2E.pptx"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


SETTINGS = load_settings()
FLOW = load(ROOT / "outputs" / "flow_metrics.json")
COMPARE = load(ASSETS / "model_comparison.json")
SCEN = {item["number"]: item for item in load(ASSETS / "scenarios.json")}
A, B = FLOW["examples"]["A"], FLOW["examples"]["B"]
BT = FLOW["backtest"]
MODELS = COMPARE["models"]
ORDER = ["Seasonal naive", "Additive pickup", "Kalman filter", "Bayesian SVI", "Bayesian NUTS",
         "Blend (SVI)", "Blend (NUTS)"]
for key, example in FLOW["examples"].items():
    assert COMPARE["examples"][key]["stay_date"] == example["stay_date"], \
        "model_comparison.json and flow_metrics.json use different example dates"

NAVY, TEAL, CORAL = RGBColor(0x12, 0x2B, 0x46), RGBColor(0x0F, 0x76, 0x6E), RGBColor(0xC2, 0x4E, 0x2C)
INK, MUTED, WHITE = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xFF, 0xFF, 0xFF)
TINT, GOOD, WARN = RGBColor(0xEE, 0xF4, 0xF6), RGBColor(0xD5, 0xEF, 0xE4), RGBColor(0xFB, 0xE3, 0xDA)
MINT = RGBColor(0x7D, 0xD3, 0xC7)


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def usd(value: float) -> str:
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.sections: list = []

    def slide(self, title, takeaway=None, notes=None, dark=False, top=0.32, size=28):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[5])  # Title Only
        if dark:
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = NAVY
        holder = slide.shapes.title
        holder.left, holder.top = Inches(0.6), Inches(top)
        holder.width, holder.height = Inches(12.1), Inches(0.75 if size < 36 else 1.2)
        frame = holder.text_frame
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        frame.text = title
        frame.margin_left = frame.margin_right = 0
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.font.size, p.font.bold, p.font.name = Pt(size), True, "Cambria"
        p.font.color.rgb = WHITE if dark else NAVY
        if takeaway:
            self.text(slide, takeaway, 0.6, 1.1, 12.1, 0.4, 15, MINT if dark else TEAL)
        if not dark:
            self.text(slide, str(len(self.prs.slides)), 12.35, 7.08, 0.6, 0.25, 10, MUTED,
                      align=PP_ALIGN.RIGHT)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def divider(self, label, title, subtitle):
        slide = self.slide(title, dark=True, size=40, top=2.7)
        self.text(slide, label, 0.6, 2.25, 6, 0.35, 14, MINT, bold=True)
        self.text(slide, subtitle, 0.6, 4.1, 11.5, 1.0, 18, WHITE)
        self.sections.append((label, title, slide))

    def text(self, slide, content, x, y, w, h, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
             space=6):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = 0
        for i, line in enumerate(content if isinstance(content, list) else [content]):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = line
            p.alignment = align
            p.space_after = Pt(space)
            p.font.size, p.font.bold, p.font.name = Pt(size), bold, "Calibri"
            p.font.color.rgb = color
        return box

    def box(self, slide, x, y, w, h, title, body="", fill=TINT, title_color=NAVY, size=14,
            body_size=12):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                       Inches(w), Inches(h))
        shape.adjustments[0] = 0.08
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        shape.line.fill.background()
        frame = shape.text_frame
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        for side in ("margin_left", "margin_right"):
            setattr(frame, side, Inches(0.1))
        for i, (line, s, bold, color) in enumerate(
                [(title, size, True, title_color)]
                + [(line, body_size, False, WHITE if fill == NAVY else INK)
                   for line in body.split("\n") if line]):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text, p.alignment = line, PP_ALIGN.CENTER
            p.font.size, p.font.bold, p.font.name = Pt(s), bold, "Calibri"
            p.font.color.rgb = color
        return shape

    def arrow(self, slide, x, y, w=0.28, h=0.3, shape=MSO_SHAPE.RIGHT_ARROW):
        arrow = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = TEAL
        arrow.line.fill.background()

    def stats(self, slide, items, x=0.6, y=1.65, w=12.1, h=1.1):
        width = (w - 0.2 * (len(items) - 1)) / len(items)
        for i, (value, label) in enumerate(items):
            self.box(slide, x + i * (width + 0.2), y, width, h, value, label, size=24, body_size=12)

    def table(self, slide, rows, x, y, w, widths=None, size=12, row_h=0.31, marks=None):
        """rows[0] is the header; marks maps (row, col) to a fill colour."""
        shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                       Inches(row_h * len(rows)))
        table = shape.table
        total = sum(widths) if widths else len(rows[0])
        for j in range(len(rows[0])):
            table.columns[j].width = int(Inches(w) * ((widths[j] if widths else 1) / total))
        for i, row in enumerate(rows):
            table.rows[i].height = Inches(row_h)
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.01)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if i == 0 else (marks or {}).get(
                    (i, j), TINT if i % 2 == 0 else WHITE)
                p = cell.text_frame.paragraphs[0]
                p.text = str(value)
                p.font.size, p.font.name, p.font.bold = Pt(size), "Calibri", i == 0
                p.font.color.rgb = WHITE if i == 0 else INK
        return shape

    def chart(self, slide, categories, series, x, y, w, h, title, number_format="0.0",
              kind=XL_CHART_TYPE.COLUMN_CLUSTERED, labels=True, colors=(NAVY, TEAL, CORAL)):
        data = CategoryChartData()
        data.categories = categories
        for name, values in series:
            data.add_series(name, values)
        chart = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
        chart.font.size, chart.font.name = Pt(11), "Calibri"
        chart.has_title = True
        chart.chart_title.text_frame.text = title
        chart.chart_title.text_frame.paragraphs[0].font.size = Pt(13)
        chart.has_legend = len(series) > 1
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        chart.value_axis.has_major_gridlines = False
        chart.value_axis.visible = not labels
        chart.value_axis.tick_labels.number_format = number_format
        chart.value_axis.tick_labels.number_format_is_linked = False
        plot = chart.plots[0]
        for i, s in enumerate(plot.series):
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = colors[i % len(colors)]
        if labels:
            plot.has_data_labels = True
            plot.data_labels.number_format = number_format
            plot.data_labels.number_format_is_linked = False
            plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            plot.data_labels.font.size = Pt(10)
        return chart

    def picture(self, slide, path: Path, x, y, w, h):
        """Place an image as large as possible inside the box without distortion."""
        with Image.open(path) as image:
            ratio = image.width / image.height
        width, height = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
        picture = slide.shapes.add_picture(str(path), Inches(x + (w - width) / 2), Inches(y),
                                           Inches(width), Inches(height))
        picture.line.color.rgb = RGBColor(0xD0, 0xD7, 0xDE)
        return picture


def crop(name: str, top: int = 0, left: int = 300, bottom: int | None = None) -> Path:
    """Cut the sidebar (and optionally the header) off an app screenshot and trim blank space."""
    with Image.open(SHOTS / f"{name}.png") as source:
        image = source.convert("RGB").crop((left, top, source.width, bottom or source.height))
    box = ImageChops.difference(image, Image.new("RGB", image.size, (255, 255, 255))).getbbox()
    if box:
        image = image.crop((max(box[0] - 8, 0), 0, min(box[2] + 8, image.width), min(box[3] + 8, image.height)))
    out = ASSETS / f"crop_{name}_{top}_{bottom}.png"
    image.save(out)
    return out


def stage(d: Deck, number, name, takeaway, how, rows, shot, notes, shot_top=640):
    slide = d.slide(f"Stage {number}: {name}", takeaway, notes)
    d.text(slide, how, 0.6, 1.6, 5.5, 1.25, 13)
    table = [["Metric", f"A: {A['stay_date']}", f"B: {B['stay_date']}"]] + rows
    d.table(slide, table, 0.6, 3.0, 5.5, [2.4, 1.55, 1.55], size=12, row_h=0.42)
    d.picture(slide, crop(shot, shot_top), 6.4, 1.6, 6.35, 5.35)


def forecast_rows(key: str):
    out = []
    for label, fmt in (("Property P50", lambda e: f"{e[key]['property_p50']:.0f}"),
                       ("P10 to P90", lambda e: f"{e[key]['property_p10']:.0f} to {e[key]['property_p90']:.0f}"),
                       ("Error (rooms)", lambda e: f"{e[key]['property_error']:+.0f}"),
                       ("Segment WAPE", lambda e: pct(e[key]["segment_wape"])),
                       ("Segment CRPS", lambda e: f"{e[key]['segment_crps']:.2f}")):
        out.append([label, fmt(A), fmt(B)])
    return out


def best_marks(rows, columns, lower_is_better=True):
    """Shade the best numeric cell of each listed column (percent or number strings)."""
    marks = {}
    for j in columns:
        values = []
        for i, row in enumerate(rows[1:], start=1):
            try:
                values.append((float(str(row[j]).strip("%$").replace(",", "")), i))
            except ValueError:
                pass
        if values:
            target = (min if lower_is_better else max)(v for v, _ in values)
            marks.update({(i, j): GOOD for v, i in values if v == target})
    return marks


# ---------------------------------------------------------------------------- deck
def opening(d: Deck):
    s = d.slide("Hospitality Demand Forecasting with State Space and Bayesian Models", dark=True,
                size=36, top=2.0)
    d.text(s, "End-to-end flow, model comparison, metrics and business scenarios", 0.6, 3.6, 11.5, 0.5,
           20, MINT)
    d.text(s, "Room nights and revenue by stay date, market segment and booking lead time. "
              "All results come from synthetic data.", 0.6, 4.3, 11.5, 0.8, 14, WHITE)
    toc = d.slide("Table of contents", "Click an entry to jump to the section")
    return toc


def executive(d: Deck):
    s = d.slide("Executive summary", "Property forecasts beat simple pickup; segment forecasts barely do")
    blend, pickup = MODELS["Blend (SVI)"], MODELS["Additive pickup"]
    d.stats(s, [(pct(blend["property"]["wape"]), "Property WAPE, production blend"),
                (pct(pickup["property"]["wape"]), "Property WAPE, additive pickup"),
                (pct(blend["segment"]["wape"]), f"Segment WAPE (pickup {pct(pickup['segment']['wape'])})"),
                (pct(blend["property"]["coverage_90"], 0), "Property 90% interval coverage")])
    d.box(s, 0.6, 3.1, 3.9, 3.6, "What it does",
          "Forecasts rooms and revenue with uncertainty\nUpdates nightly without retraining\n"
          "Advises on overbooking and groups\nSimulates renovation, event, competitor", size=16, body_size=13)
    d.box(s, 4.7, 3.1, 3.9, 3.6, "What the evidence supports",
          f"Beats seasonal naive clearly ({pct(MODELS['Seasonal naive']['property']['wape'])} property)\n"
          "Adds calibrated ranges that pickup lacks\n"
          f"Bayesian alone: best segment WAPE ({pct(MODELS['Bayesian SVI']['segment']['wape'])} with SVI)\n"
          "NUTS matches SVI at about 13 times the fit time", size=16, body_size=13)
    d.box(s, 8.8, 3.1, 3.9, 3.6, "What it does not show",
          "No test on real hotel data\nOnly two backtest origins, one seed\n"
          "Blend does not beat Bayes at segment level\nGPU does not speed up SVI training",
          fill=WARN, size=16, body_size=13)


def business_flow(d: Deck):
    d.divider("SECTION 1", "Business problem and end-to-end flow",
              "What is forecast, how data moves, and which two dates carry the story")
    s = d.slide("The decisions behind the forecast", "Each question needs a range, not one number")
    for i, (title, body) in enumerate((
            ("How full will we be?", "Rooms by stay date and segment\nDrives staffing and pricing"),
            ("What will we earn?", "Revenue with downside and upside\nDrives budget and pace review"),
            ("How far to overbook?", "Walk risk against empty rooms\nDepends on cancellations"),
            ("Take the group?", "Rooms displaced and break-even rate"),
            ("What if things change?", "Renovation, citywide event, competitor"))):
        d.box(s, 0.6 + i * 2.45, 2.1, 2.25, 2.6, title, body, size=16, body_size=13)
    d.text(s, "Grain: stay date x market segment (Transient BAR, OTA, Corporate, Group, Loyalty) x "
              "booking lead time (0 to 120 days).", 0.6, 5.3, 12, 0.5, 15)

    s = d.slide("High-level end-to-end flow", "Two models read the same bookings and are blended by lead time")
    d.box(s, 0.6, 3.1, 2.1, 1.3, "1 Data", "Bookings, cancels, rates, break flags")
    d.box(s, 3.3, 1.9, 2.4, 1.3, "2 Kalman filter", "Nightly state per stay date and segment")
    d.box(s, 3.3, 4.3, 2.4, 1.3, "3 Bayesian model", "Hierarchical arrivals, cancels, ADR")
    d.box(s, 6.3, 3.1, 2.0, 1.3, "4 Blend", "Kalman near arrival, Bayes far out", fill=GOOD)
    d.box(s, 8.9, 3.1, 1.8, 1.3, "5 Reconcile", "Sum draws to property")
    d.box(s, 11.2, 3.1, 1.5, 1.3, "6 Revenue", "Rooms x rate")
    for x, y in ((2.86, 2.5), (2.86, 4.8), (5.85, 2.9), (5.85, 4.3), (8.46, 3.6), (10.82, 3.6)):
        d.arrow(s, x, y)
    d.box(s, 11.2, 5.2, 1.5, 1.3, "7 Overbook", "Buffer and groups")
    d.arrow(s, 11.8, 4.65, 0.3, 0.35, MSO_SHAPE.DOWN_ARROW)
    d.box(s, 3.3, 5.95, 2.4, 0.85, "9 What-if", "Break flags on/off", size=13, body_size=11)
    d.box(s, 3.3, 0.0 + 1.55, 2.4, 0.3, "8 Nightly update feeds stage 2", size=11)

    s = d.slide("System architecture", "The dashboard only talks to the API; all compute runs on one thread")
    for i, (title, body) in enumerate((
            ("Streamlit UI", "6 tabs\nStarts an embedded API if none runs"),
            ("Flask REST API", "Swagger at /apidocs\nValidation and error codes"),
            ("Orchestrator", "Training, backtest, nightly step, forecasts, flow"),
            ("Models (JAX)", "Kalman, NumPyro Bayes, blending"),
            ("Artifacts", "Parquet snapshots\nNPZ model, JSON metrics"))):
        d.box(s, 0.6 + i * 2.47, 2.4, 2.15, 1.9, title, body, size=15, body_size=12)
        if i < 4:
            d.arrow(s, 2.79 + i * 2.47, 3.2)
    d.text(s, ["GPU path: Linux or WSL2 with CUDA JAX (tested on RTX 3090).",
               "CPU path: native Windows, where JAX has no CUDA build. Same code, same API."],
           0.6, 4.9, 12, 1.0, 15)

    s = d.slide("Data: synthetic booking pace with structural breaks",
                "365 stay dates, five segments, daily leads, breaks and sparse group business")
    data = SETTINGS["data"]
    d.table(s, [["Feature", "How it is generated"],
                ["Day of week", "Leisure peaks Fri and Sat, corporate Tue and Wed"],
                ["Lead curves", "Segment-specific; group centred about 55 days out"],
                ["Cancellations", "OTA spikes at 1 to 7 days; group wash at 30 to 60"],
                ["Renovation", f"{data['renovation']['duration']} days: capacity -30%, demand -22%"],
                ["Competitor entry", f"From day {data['competitor']['start_day']}: share and rate fall"],
                ["Citywide events", "3 days each: demand x1.5, rate x1.28"],
                ["Censoring", "Bookings stop at 115% of capacity"]],
            0.6, 1.7, 5.6, [1.5, 4], size=12, row_h=0.45)
    d.picture(s, crop("01_data", 1180, bottom=2130), 6.5, 1.6, 6.2, 5.35)

    s = d.slide("Two examples carry the stage-by-stage story",
                "Chosen from final demand alone, never from forecast errors")
    d.table(s, [["", "Example A: peak date", "Example B: typical date"],
                ["Rule (last 60 completed dates)", "Highest final demand", "Median final demand"],
                ["Stay date", A["stay_date"], B["stay_date"]],
                ["Forecast made on", f"{A['origin_date']} (7 days ahead)", f"{B['origin_date']} (30 days ahead)"],
                ["Actual rooms / capacity", f"{A['data']['final_rooms']:.0f} / {A['data']['capacity']:.0f}",
                 f"{B['data']['final_rooms']:.0f} / {B['data']['capacity']:.0f}"],
                ["On the books then", f"{A['data']['on_books_at_origin']:.0f}",
                 f"{B['data']['on_books_at_origin']:.0f}"]],
            0.6, 1.8, 12.1, [3, 4, 4], size=14, row_h=0.55)
    d.text(s, "Each example is refitted at its own forecast date, so nothing later is used.", 0.6, 5.5, 12, 0.4, 14)


def models_section(d: Deck):
    d.divider("SECTION 2", "The models", "Two baselines, two engines, two inference methods and their blend")
    s = d.slide("All models at a glance", "Seven forecasters are compared; Blend (SVI) is the default in the app")
    d.table(s, [["Model", "Idea", "Uncertainty", "Role", "Strength", "Weakness"],
                ["Seasonal naive", "Same weekday last completed week", "None", "Floor", "Trivial", "Ignores bookings"],
                ["Additive pickup", "On books + usual remaining pickup", "None", "Industry baseline", "Hard to beat", "No ranges"],
                ["Kalman filter", "Latent level, trend, velocity", "Yes", "Nightly reaction", "Updates in ms", "No scenarios"],
                ["Bayesian SVI", "Hierarchical NB, variational", "Yes", "Long lead, scenarios", "Pooling, fast fit", "Approximate"],
                ["Bayesian NUTS", "Same model, MCMC", "Yes", "Check on SVI", "Diagnostics", "Slow"],
                ["Blend (SVI)", "Quantile mix by lead", "Yes", "Production default", "Best property WAPE", "No segment gain"],
                ["Blend (NUTS)", "Same with NUTS", "Yes", "Alternative", "Like Blend (SVI)", "Slow"]],
            0.6, 1.7, 12.1, [1.8, 3, 1.2, 1.9, 1.9, 1.7], size=12, row_h=0.55)

    s = d.slide("Model 1: dynamic linear model and Kalman filter", "One series per stay date, segment and channel")
    d.box(s, 0.6, 1.8, 6.0, 2.2, "Equations",
          "Observation: y_t = F_t' theta_t + v_t\nState: theta_t = G theta_(t-1) + w_t\n"
          "y = log(1 + daily count) minus pooled baseline\nState: level, damped trend, lead velocity, weekday",
          size=16, body_size=14)
    d.box(s, 6.8, 1.8, 5.9, 2.2, "Engineering",
          "Batched with vmap and scan in JAX\nJoseph-form covariance update\nRTS smoother for diagnostics\n"
          "Arrivals and cancellations filtered separately", size=16, body_size=14)
    for i, (title, body) in enumerate((("Predict", "Move state one booking day"), ("Observe", "Tonight's pickup"),
                                       ("Gain", "Weigh surprise by noise"), ("Update", "New mean and variance"),
                                       ("Forecast", "Mean count x exp(state)"))):
        d.box(s, 0.6 + i * 2.47, 4.5, 2.15, 1.2, title, body)
        if i < 4:
            d.arrow(s, 2.79 + i * 2.47, 4.95)
    d.text(s, "Near-empty cells have their noise floored at the Poisson level, so one booking cannot swing "
              "a far-out forecast.", 0.6, 6.1, 12, 0.5, 13, MUTED)

    s = d.slide("Model 2: hierarchical Bayesian arrivals, cancellations and rate",
                "Sparse segments borrow strength through shared priors")
    d.table(s, [["Part", "Specification"],
                ["Arrivals", "Negative Binomial; log mean = segment + lead curve + weekday + date effect + breaks + OTB"],
                ["Cancellations", "Negative Binomial; mean = hazard x rooms on books x bucket width"],
                ["Rate (ADR)", "Log-normal with segment, weekday, break and lead effects"],
                ["Pooling", "Non-centred segment intercepts; random walks over 16 lead buckets"],
                ["Inference", "SVI (AutoNormal, default) or NUTS (2 chains)"],
                ["Forecast", "Buckets simulated forward so books feed the next bucket without leakage"],
                ["Censoring", "Sold-out cells excluded from the arrival likelihood"]],
            0.6, 1.8, 12.1, [1.7, 9], size=13, row_h=0.55)

    s = d.slide("Blending, reconciliation and revenue", "Mix by lead time, then add up draw by draw")
    d.box(s, 0.6, 1.9, 3.9, 2.4, "Blend",
          "Weight on Kalman is near 1 below 14 days and near 0 above\nQuantile average per cell\n"
          "Keeps Bayesian rank order", size=16, body_size=13)
    d.box(s, 4.7, 1.9, 3.9, 2.4, "Reconcile", "Property draw = sum of segment draws\nMeans add exactly\n"
          "Quantiles are taken after summing", size=16, body_size=13)
    d.box(s, 8.8, 1.9, 3.9, 2.4, "Revenue", "Future rooms x posterior rate\nPlus value already on books\n"
          "Cancellations at blended rate", size=16, body_size=13)
    d.text(s, "Overbooking buffer: choose the number of extra reservations that minimises expected walk cost "
              "plus empty-room cost, capped by what demand could fill.", 0.6, 4.8, 12, 0.8, 15)

    s = d.slide("Training and posterior diagnostics", "SVI loss settles; NUTS checks are clean")
    diag = COMPARE["nuts_diagnostics"]
    d.table(s, [["NUTS check (backtest and example fits)", "Value"],
                ["Divergences", str(sum(x["divergences"] for x in diag))],
                ["Worst R-hat", f"{max(x['max_r_hat'] for x in diag):.3f}"],
                ["Smallest effective sample size", f"{min(x['min_n_eff'] for x in diag):.0f}"],
                ["Mean fit time, Kalman", f"{COMPARE['fit_seconds']['Kalman filter']:.1f} s"],
                ["Mean fit time, SVI", f"{COMPARE['fit_seconds']['Bayesian SVI']:.0f} s"],
                ["Mean fit time, NUTS", f"{COMPARE['fit_seconds']['Bayesian NUTS']:.0f} s"]],
            0.6, 1.8, 5.0, [3, 1.4], size=13, row_h=0.48)
    d.text(s, "Fit times are from the GPU comparison run and include compilation.", 0.6, 5.4, 5, 0.6, 12, MUTED)
    d.picture(s, crop("02_training", 710, bottom=1710), 5.9, 1.6, 6.8, 5.35)


def stages(d: Deck):
    d.divider("SECTION 3", "End-to-end flow, stage by stage",
              "Nine stages, two examples each, scored against what happened")
    da, db = A["data"], B["data"]
    stage(d, 1, "Data", "A is nearly booked a week out; B still has most of its demand to come",
          ["Input: booking snapshots per stay date, segment and lead.",
           "Output: books, remaining pickup, break flags.",
           "Metric: what is still unknown at the forecast date."],
          [["Final rooms / capacity", f"{da['final_rooms']:.0f} / {da['capacity']:.0f}", f"{db['final_rooms']:.0f} / {db['capacity']:.0f}"],
           ["On books at origin", f"{da['on_books_at_origin']:.0f}", f"{db['on_books_at_origin']:.0f}"],
           ["Net pickup to come", f"{da['pickup_to_come']:.0f}", f"{db['pickup_to_come']:.0f}"],
           ["Arrivals / cancels to come", f"{da['future_arrivals']:.0f} / {da['future_cancels']:.0f}", f"{db['future_arrivals']:.0f} / {db['future_cancels']:.0f}"],
           ["Zero-booking snapshots", pct(da["zero_share"], 0), pct(db["zero_share"], 0)]],
          "07_flow_01_data", "A has an event and the competitor active; B only the competitor.")
    stage(d, 2, "Kalman filter", "Close on A; wider range on B",
          ["Filters booking pace to the forecast date, then projects the remaining leads.",
           "Metrics: property error, segment WAPE and CRPS."],
          forecast_rows("kalman"), "07_flow_02_kalman", "Kalman alone had the smaller error on both dates.")
    stage(d, 3, "Bayesian model", "Learns the event lift, but under-estimates it",
          [f"Learned event multiplier {A['bayes']['event_multiplier']:.2f} against a true 1.50; "
           f"renovation {A['bayes']['renovation_multiplier']:.2f} against 0.78.",
           "Metrics: property error, segment WAPE and CRPS."],
          forecast_rows("bayes"), "07_flow_03_bayesian", "The generator truth is known, so recovery can be checked.")
    ka, bl = "kalman", "blend"
    stage(d, 4, "Blend", "On A, simple pickup was closer than any model",
          [f"Kalman weight: {pct(A['blend']['mean_kalman_weight'], 0)} for A, {pct(B['blend']['mean_kalman_weight'], 0)} for B.",
           "Metric: absolute property error in rooms, by method."],
          [[name, f"{A[k]['property_p50']:.0f} ({abs(A[k]['property_p50'] - da['final_rooms']):.0f})",
            f"{B[k]['property_p50']:.0f} ({abs(B[k]['property_p50'] - db['final_rooms']):.0f})"]
           for name, k in (("Kalman only", ka), ("Bayesian only", "bayes"), ("Blend", bl))]
          + [["Additive pickup"] + [f"{e['blend']['baseline_property']:.0f} ({abs(e['blend']['baseline_property'] - e['data']['final_rooms']):.0f})" for e in (A, B)],
             ["Segment WAPE: blend / pickup"] + [f"{pct(e['blend']['segment_wape'])} / {pct(e['blend']['baseline_segment_wape'])}" for e in (A, B)]],
          "07_flow_04_blend", "Rooms forecast with absolute error in brackets.")
    ra, rb = A["reconcile"], B["reconcile"]
    stage(d, 5, "Reconciliation", "Means add up exactly; adding segment P90s would overstate the property",
          ["Property totals are summed draw by draw.", "Metric: coherence gap and quantile difference."],
          [["Property mean", f"{ra['property_mean']:.1f}", f"{rb['property_mean']:.1f}"],
           ["Sum of segment means", f"{ra['sum_of_segment_means']:.1f}", f"{rb['sum_of_segment_means']:.1f}"],
           ["Property P90", f"{ra['property_p90']:.0f}", f"{rb['property_p90']:.0f}"],
           ["Sum of segment P90s", f"{ra['sum_of_segment_p90']:.0f}", f"{rb['sum_of_segment_p90']:.0f}"],
           ["Overstatement", f"{ra['sum_of_segment_p90'] - ra['property_p90']:.0f} rooms", f"{rb['sum_of_segment_p90'] - rb['property_p90']:.0f} rooms"]],
          "07_flow_05_reconcile", "Quantiles are not additive.")
    va, vb = A["revenue"], B["revenue"]
    stage(d, 6, "Revenue", "Rate is forecast closely; volume drives the revenue error",
          ["Rooms and rate are coupled draw by draw.", "Metrics: P50 error, ADR, CRPS."],
          [["Revenue P50", usd(va["p50"]), usd(vb["p50"])], ["Actual", usd(va["actual"]), usd(vb["actual"])],
           ["Error", f"{va['error_pct'] * 100:+.1f}%", f"{vb['error_pct'] * 100:+.1f}%"],
           ["ADR forecast / actual", f"${va['expected_adr']:.0f} / ${va['actual_adr']:.0f}", f"${vb['expected_adr']:.0f} / ${vb['actual_adr']:.0f}"],
           ["CRPS", usd(va["crps"]), usd(vb["crps"])]],
          "07_flow_06_revenue", "ADR within a dollar on both dates.")
    oa, ob = A["overbooking"], B["overbooking"]
    stage(d, 7, "Overbooking", "A should be overbooked a little; B not at all",
          ["Uses posterior show rate and demand.", "Metrics: buffer, walk risk, show-rate accuracy."],
          [["Recommended buffer", str(oa["recommended_buffer"]), str(ob["recommended_buffer"])],
           ["Walk probability", pct(oa["walk_probability"], 0), pct(ob["walk_probability"], 0)],
           ["P(demand > capacity)", pct(oa["prob_demand_exceeds_capacity"]), pct(ob["prob_demand_exceeds_capacity"])],
           ["Did it exceed?", "Yes" if oa["actual_over_capacity"] else "No", "Yes" if ob["actual_over_capacity"] else "No"],
           ["Show rate: forecast / actual", f"{pct(oa['expected_show_rate'])} / {pct(oa['actual_show_rate'])}", f"{pct(ob['expected_show_rate'])} / {pct(ob['actual_show_rate'])}"]],
          "07_flow_07_overbooking", "Walk probability of about a third on A reflects the cost ratio used.")
    na, nb = A["nightly"], B["nightly"]
    stage(d, 8, "Nightly update", "One strong day made A worse; B improved slightly",
          ["Ingests the next booking day without retraining.", "Metric: absolute error before and after."],
          [["Rooms booked that day", f"{na['rooms_booked_that_day']:+.0f}", f"{nb['rooms_booked_that_day']:+.0f}"],
           ["Forecast before", f"{na['before']:.0f}", f"{nb['before']:.0f}"],
           ["Forecast after", f"{na['after']:.0f}", f"{nb['after']:.0f}"],
           ["Error before", f"{na['error_before']:.1f}", f"{nb['error_before']:.1f}"],
           ["Error after", f"{na['error_after']:.1f}", f"{nb['error_after']:.1f}"]],
          "07_flow_08_nightly", "A single day is noisy; the filter can chase it.", shot_top=868)
    wa, wb = A["scenario"], B["scenario"]
    stage(d, 9, "What-if: citywide event", "An event adds about 30 rooms on A and 50 on B",
          ["Toggles the event flag with the same random seed.", "Association learned from history, not causal."],
          [["Rooms without event", f"{wa['without_event']['rooms_p50']:.0f}", f"{wb['without_event']['rooms_p50']:.0f}"],
           ["Rooms with event", f"{wa['with_event']['rooms_p50']:.0f}", f"{wb['with_event']['rooms_p50']:.0f}"],
           ["Revenue without", usd(wa["without_event"]["revenue_p50"]), usd(wb["without_event"]["revenue_p50"])],
           ["Revenue with", usd(wa["with_event"]["revenue_p50"]), usd(wb["with_event"]["revenue_p50"])],
           ["P(over capacity) with", pct(wa["with_event"]["prob_over_capacity"], 0), pct(wb["with_event"]["prob_over_capacity"], 0)]],
          "07_flow_09_whatif", "A really had an event; B did not.")


def comparison(d: Deck):
    d.divider("SECTION 4", "Model comparison across the flow",
              "Every model on the same data, origins and dates")
    note = (f"Rolling-origin backtest: origins {', '.join(COMPARE['origins'])}, "
            f"{COMPARE['horizon_days']}-day horizon, {COMPARE['backend'].upper()} run. Green = best.")

    def level_table(level):
        rows = [["Model", "WAPE", "MAE", "CRPS", "Bias", "80% cover", "90% cover"]]
        for name in ORDER:
            m = MODELS[name][level]
            rows.append([name, pct(m["wape"]), f"{m['mae']:.2f}", f"{m['crps']:.2f}", f"{m['bias'] * 100:+.1f}%",
                         pct(m["coverage_80"], 0) if "coverage_80" in m else "n/a",
                         pct(m["coverage_90"], 0) if "coverage_90" in m else "n/a"])
        return rows

    for level, title, takeaway in (
            ("property", "Accuracy at property level", "Blends have the lowest WAPE; Bayesian SVI the lowest CRPS"),
            ("segment", "Accuracy at segment x date level", "Bayesian NUTS and SVI lead; the blend gives up a little")):
        s = d.slide(title, takeaway, note)
        rows = level_table(level)
        d.table(s, rows, 0.6, 1.7, 12.1, [2.4, 1, 1, 1, 1, 1, 1], size=13, row_h=0.43,
                marks=best_marks(rows, (1, 2, 3)))
        d.text(s, note + " Point models have CRPS equal to MAE.", 0.6, 5.4, 12, 0.5, 12, MUTED)
        d.text(s, "Ideal coverage is 80% and 90%: higher means ranges too wide, lower too narrow.",
               0.6, 5.85, 12, 0.4, 12, MUTED)

    s = d.slide("WAPE by model", "Every informed method is far ahead of seasonal naive")
    d.chart(s, ORDER, [("Segment x date", [MODELS[n]["segment"]["wape"] for n in ORDER]),
                       ("Property x date", [MODELS[n]["property"]["wape"] for n in ORDER])],
            0.6, 1.7, 12.1, 5.2, "WAPE (lower is better)", "0.0%")
    bands = list(MODELS["Blend (SVI)"]["by_horizon"])
    s = d.slide("Accuracy by horizon", "Pickup is as good as any model inside a week; models gain further out")
    keys = ["Additive pickup", "Kalman filter", "Bayesian SVI", "Blend (SVI)"]
    d.chart(s, bands, [(n, [MODELS[n]["by_horizon"][b] for b in bands]) for n in keys], 0.6, 1.7, 12.1, 5.2,
            "Property WAPE by days ahead", "0.0%", colors=(MUTED, TEAL, CORAL, NAVY))
    s = d.slide("Accuracy by segment", "No model wins every segment")
    segments = list(MODELS["Blend (SVI)"]["by_segment"])
    rows = [["Model"] + segments] + [[n] + [pct(MODELS[n]["by_segment"][g]) for g in segments] for n in ORDER]
    d.table(s, rows, 0.6, 1.8, 12.1, [2.2] + [1.6] * 5, size=13, row_h=0.45,
            marks=best_marks(rows, range(1, 6)))
    d.text(s, "Segment WAPE. Group is smooth by this stage, so even pickup does well.", 0.6, 5.7, 12, 0.4, 12, MUTED)

    s = d.slide("Downstream: revenue and operations", "Probabilistic models give far better capacity calls")
    rows = [["Model", "Revenue WAPE", "Revenue bias", "Revenue 90% cover", "Over-capacity Brier", "Show-rate MAE"]]
    for name in ORDER:
        r, o = MODELS[name]["revenue"], MODELS[name]["operations"]
        rows.append([name, pct(r["wape"]), f"{r['bias'] * 100:+.1f}%",
                     pct(r["coverage_90"], 0) if "coverage_90" in r else "n/a", f"{o['capacity_brier']:.3f}",
                     pct(o["show_rate_mae"]) if "show_rate_mae" in o else "n/a"])
    d.table(s, rows, 0.6, 1.8, 12.1, [2.4, 1.4, 1.4, 1.7, 1.8, 1.5], size=13, row_h=0.45,
            marks=best_marks(rows, (1, 4, 5)))
    d.text(s, "Brier score of 'demand exceeds capacity'. A yes/no baseline is penalised heavily when wrong.",
           0.6, 5.75, 12, 0.4, 12, MUTED)

    for key, ex in COMPARE["examples"].items():
        s = d.slide(f"Every model on example {key}: {ex['stay_date']}",
                    f"Actual {ex['actual_rooms']:.0f} rooms and {usd(ex['actual_revenue'])}")
        rows = [["Model", "Rooms", "Room error", "Revenue", "Revenue error", "Segment WAPE"]]
        for name in ORDER:
            m = ex["models"][name]
            rows.append([name, f"{m['rooms']:.0f}", f"{abs(m['rooms'] - ex['actual_rooms']):.0f}", usd(m["revenue"]),
                         pct(abs(m["revenue"] - ex["actual_revenue"]) / ex["actual_revenue"]), pct(m["segment_wape"])])
        d.table(s, rows, 0.6, 1.8, 12.1, [2.4, 1, 1.2, 1.4, 1.4, 1.4], size=13, row_h=0.45,
                marks=best_marks(rows, (2, 4, 5)))
        d.text(s, "One date is an illustration, not evidence of which model is best. GPU run; values differ "
                  "slightly from the CPU screenshots in Section 3.", 0.6, 5.75, 12, 0.6, 12, MUTED)

    s = d.slide("Which model feeds each stage", "Each engine is used where it can do something the other cannot")
    d.table(s, [["Stage", "Kalman", "Bayesian", "Why"],
                ["Forecast under 14 days", "Primary", "Minor", "Reacts to current pace"],
                ["Forecast beyond 14 days", "Minor", "Primary", "Pooled curves and covariates"],
                ["Revenue", "Rooms only", "Rooms and rate", "Rate model is Bayesian"],
                ["Overbooking", "Through blend", "Through blend", "Needs full distribution"],
                ["Nightly update", "Yes", "No refit", "Milliseconds"],
                ["What-if scenarios", "No", "Yes", "Filter has no break inputs"],
                ["Segment pooling", "Baseline only", "Hierarchy", "Helps sparse segments"]],
            0.6, 1.8, 12.1, [2.8, 1.8, 1.8, 4], size=13, row_h=0.48)


def metrics_section(d: Deck):
    d.divider("SECTION 5", "Overall, flow-level and stage-level metrics", "The scorecard behind the story")
    prop, seg, base = BT["property_date"], BT["segment_date"], BT["baseline_pickup"]
    s = d.slide("Overall metrics", "Production blend from the app's CPU run; the GPU comparison differs by a few tenths")
    rows = [["Level", "WAPE", "Baseline", "MAE", "CRPS", "Pinball P10", "P50", "P90", "80%", "90%"]]
    for label, m, key in (("Segment x date", seg, "segment_date"), ("Property x date", prop, "property_date")):
        rows.append([label, pct(m["wape"]), pct(base[key]["wape"]), f"{m['mae']:.2f}", f"{m['crps']:.2f}",
                     f"{m['pinball_p10']:.2f}", f"{m['pinball_p50']:.2f}", f"{m['pinball_p90']:.2f}",
                     pct(m["coverage_80"], 0), pct(m["coverage_90"], 0)])
    d.table(s, rows, 0.6, 1.7, 12.1, [2.2] + [1] * 9, size=12, row_h=0.45)
    d.picture(s, crop("07_flow_10_overall", 640), 1.5, 3.4, 10.3, 3.6)

    pickup = MODELS["Additive pickup"]["property"]["wape"]
    steps = ["Seasonal naive", "Additive pickup", "Kalman filter", "Bayesian SVI", "Blend (SVI)"]
    s = d.slide("Flow-level metrics: what each step adds",
                "Using bookings on hand matters far more than the choice of model")
    d.chart(s, steps, [("Property WAPE", [MODELS[n]["property"]["wape"] for n in steps])], 0.6, 1.7, 7.6, 5.0,
            "Property WAPE", "0.0%", colors=(TEAL,))
    d.box(s, 8.6, 1.9, 4.1, 1.4, pct(MODELS["Seasonal naive"]["property"]["wape"] - pickup),
          "WAPE points gained by using rooms on the books", size=26)
    d.box(s, 8.6, 3.5, 4.1, 1.4, pct(pickup - MODELS["Blend (SVI)"]["property"]["wape"]),
          "Further points from models and blend", size=26)
    d.box(s, 8.6, 5.1, 4.1, 1.4, pct(MODELS["Blend (SVI)"]["property"]["coverage_90"], 0),
          "90% interval coverage, which pickup cannot offer", size=26)

    s = d.slide("Stage-level scorecard", "One measure of success per stage")
    blend = MODELS["Blend (SVI)"]
    d.table(s, [["Stage", "Measure", "Backtest or system", "Example A", "Example B"],
                ["1 Data", "Rooms unknown at origin", "n/a", f"{A['data']['pickup_to_come']:.0f}", f"{B['data']['pickup_to_come']:.0f}"],
                ["2 Kalman", "Property WAPE | error", pct(MODELS['Kalman filter']['property']['wape']), f"{A['kalman']['property_error']:+.0f}", f"{B['kalman']['property_error']:+.0f}"],
                ["3 Bayesian", "Property WAPE | error", pct(MODELS['Bayesian SVI']['property']['wape']), f"{A['bayes']['property_error']:+.0f}", f"{B['bayes']['property_error']:+.0f}"],
                ["4 Blend", "Property WAPE | error", pct(blend['property']['wape']), f"{A['blend']['property_error']:+.0f}", f"{B['blend']['property_error']:+.0f}"],
                ["5 Reconcile", "Coherence gap", "0 by construction", f"{A['reconcile']['coherence_gap']:.4f}", f"{B['reconcile']['coherence_gap']:.4f}"],
                ["6 Revenue", "Revenue WAPE | error", pct(blend['revenue']['wape']), f"{A['revenue']['error_pct'] * 100:+.1f}%", f"{B['revenue']['error_pct'] * 100:+.1f}%"],
                ["7 Overbooking", "Show-rate error", pct(blend['operations']['show_rate_mae']), pct(abs(A['overbooking']['expected_show_rate'] - A['overbooking']['actual_show_rate'])), pct(abs(B['overbooking']['expected_show_rate'] - B['overbooking']['actual_show_rate']))],
                ["8 Nightly", "Error before to after", "milliseconds per update", f"{A['nightly']['error_before']:.0f} to {A['nightly']['error_after']:.0f}", f"{B['nightly']['error_before']:.0f} to {B['nightly']['error_after']:.0f}"],
                ["9 What-if", "Event room lift", "learned x" + f"{A['bayes']['event_multiplier']:.2f}", f"+{A['scenario']['with_event']['rooms_p50'] - A['scenario']['without_event']['rooms_p50']:.0f}", f"+{B['scenario']['with_event']['rooms_p50'] - B['scenario']['without_event']['rooms_p50']:.0f}"]],
            0.6, 1.65, 12.1, [1.8, 2.8, 2.4, 1.5, 1.5], size=12, row_h=0.47)

    s = d.slide("Compute: GPU against CPU", "The GPU pays off for forecasting, not for SVI training")
    d.table(s, [["Step (WSL2, same machine)", "GPU", "CPU"], ["Bayesian SVI fit", "27.7 s", "27.6 s"],
                ["SVI training with backtest", "77.3 s", "84.6 s"], ["30-day forecast", "0.91 s", "7.9 s"],
                ["Nightly Kalman update", "6.2 ms", "3.6 ms"], ["NUTS fit", "about 400 s", "not timed"]],
            0.6, 1.8, 8.0, [3, 1.3, 1.3], size=14, row_h=0.5)
    d.text(s, "Measured values are recorded in the project README; XLA's autotuner is off for numerical accuracy.",
           0.6, 5.2, 12, 0.5, 12, MUTED)

    s = d.slide("Where it falls short", "Read these before relying on the numbers")
    d.table(s, [["Limitation", "Consequence", "What would fix it"],
                ["Synthetic data only", "No evidence about a real property", "Backtest on PMS history"],
                ["One year of stay dates", "No annual seasonality or holidays", "Two or more years"],
                ["Two origins, one seed", "Small differences are noise", "More origins and seeds"],
                ["Blend not tuned", "Bayes alone wins at segment level", "Tune the 14-day cutoff"],
                ["Event lift under-estimated", "Peaks may be low", "More event history, richer priors"],
                ["Mean-field SVI", "Intervals can be narrow", "NUTS checks or richer guide"],
                ["Censored demand dropped", "Sell-outs under-used", "Censored likelihood"],
                ["No API authentication", "Localhost use only", "Add auth before exposure"]],
            0.6, 1.7, 12.1, [3, 4, 3.5], size=13, row_h=0.52)


def scenarios(d: Deck):
    d.divider("SECTION 6", "Scenarios: a revenue manager's morning",
              "Five questions answered in the app, as of 1 December 2026")
    one, two, three, four, five = (SCEN[i] for i in range(1, 6))

    def slide(number, title, question, points, shot_number):
        s = d.slide(f"Scenario {number}: {title}", question)
        d.picture(s, ASSETS / f"scenario_{shot_number}_inputs.png", 0.6, 1.6, 7.9, 1.2)
        d.picture(s, ASSETS / f"scenario_{shot_number}_result.png", 0.6, 2.9, 7.9, 4.1)
        for i, (head, body) in enumerate(points):
            d.box(s, 8.8, 1.6 + i * 1.8, 3.9, 1.65, head, body, size=18, body_size=12,
                  fill=GOOD if i == 2 else TINT)

    total, peak = one["total"], one["peak"]
    slide(1, "What does the next 60 days look like?", "Start with the outlook and find the pressure points",
          [(f"{total['room_nights']['p50']:,.0f} rooms", f"P50; P10 {total['room_nights']['p10']:,.0f}, P90 {total['room_nights']['p90']:,.0f}"),
           (usd(total["revenue"]["p50"]), f"Revenue P50; P90 {usd(total['revenue']['p90'])}"),
           (peak["stay_date"], f"Peak date: P50 {peak['room_nights']['p50']:.0f} rooms against {peak['capacity']:.0f} capacity. Look here next.")], 1)
    item = two["item"]
    over, disp = item["overbooking"], item["displacement"]
    slide(2, "The peak date will fill. How far to overbook?", f"Stay date {two['stay_date']}, with a 30-room group request",
          [(f"+{over['recommended_buffer']} rooms", f"Recommended buffer; walk probability {pct(over['walk_probability'], 0)}"),
           (pct(over["prob_demand_exceeds_capacity"]), f"Chance demand exceeds capacity; show rate {pct(over['expected_show_rate'])}"),
           (f"${disp['minimum_group_adr']:.0f}", f"Minimum group rate: it displaces {disp['expected_rooms_displaced']:.0f} transient rooms")], 2)
    slide(3, "A citywide event is announced", f"{three['days']} days from {three['start']}",
          [(f"+{three['impact']['room_nights']['p50']:.0f} rooms", "Change in window P50"),
           (usd(three["impact"]["revenue"]["p50"]), "Revenue gain at P50"),
           ("Act", "Raise rates and set restrictions early; the lift is learned from only a few past events")], 3)
    slide(4, "What would a 30-day renovation cost?", f"From {four['start']}, capacity down 30%",
          [(f"{four['impact']['room_nights']['p50']:,.0f} rooms", "Change in window P50"),
           (usd(four["impact"]["revenue"]["p50"]), "Revenue at risk at P50"),
           ("Plan", "Compare against works cost, or move the works to a quieter window")], 4)
    s = d.slide("Scenario 5: tonight's pickup comes in three times higher",
                "The Kalman filter adapts without retraining")
    d.picture(s, ASSETS / "scenario_5_inputs.png", 0.6, 1.55, 7.9, 1.25)
    d.picture(s, ASSETS / "scenario_5_result.png", 0.6, 2.9, 7.9, 4.1)
    d.picture(s, ASSETS / "scenario_5_movers.png", 8.8, 1.6, 3.9, 3.0)
    d.box(s, 8.8, 4.8, 3.9, 2.1, "Review, do not auto-act",
          f"Near dates move most, up to about 35 rooms\nLater updates take about {five['update_ms']:.0f} ms "
          "(the first in the app includes compilation)\nOne day can mislead: see Stage 8", fill=WARN,
          size=16, body_size=12)

    s = d.slide("Recommendations and next steps", "Prove it on real data before changing any decision")
    for i, (title, body) in enumerate((
            ("1. Real data", "Run the rolling backtest on two years of PMS history"),
            ("2. Shadow mode", "Publish forecasts beside current practice; compare weekly"),
            ("3. Tune the blend", "Choose the cutoff by horizon from backtest, or drop it where Bayes wins"),
            ("4. Harden", "Authentication, scheduled retraining, drift and coverage monitoring"))):
        d.box(s, 0.6 + i * 3.07, 2.1, 2.85, 3.0, title, body, size=17, body_size=14)


def appendix(d: Deck):
    d.divider("APPENDIX", "Reference material", "App screens, API, configuration, how to run, metric definitions")
    for number, (name, title, note) in enumerate((
            ("01_data", "Data and breaks tab", "Generate and explore data"),
            ("02_training", "Training and diagnostics tab", "Train and inspect the posterior"),
            ("03_kalman", "Nightly Kalman tab", "Ingest a snapshot"),
            ("04_forecast", "Forecast fan chart tab", "Query quantiles"),
            ("05_scenarios", "Overbooking and scenarios tab", "Decide and simulate"),
            ("06_swagger", "Swagger API documentation", "Every endpoint, at /apidocs")), start=1):
        s = d.slide(f"A{number}. {title}", note)
        if name == "06_swagger":
            d.picture(s, crop(name, 0, 0), 0.6, 1.55, 12.1, 5.45)
        else:  # tall page: show it as two readable columns, top then bottom
            d.picture(s, crop(name, 300, bottom=1240), 0.6, 1.55, 5.95, 5.4)
            d.picture(s, crop(name, 1240, bottom=2200), 6.75, 1.55, 5.95, 5.4)
    s = d.slide("A7. API reference", "Base URL http://127.0.0.1:5000")
    d.table(s, [["Method and path", "Purpose"], ["GET /api/health", "Service, GPU and model status"],
                ["POST /api/data/generate", "New dataset"], ["GET /api/data/summary", "Curves, heatmap, breaks"],
                ["POST /api/train", "SVI or NUTS training"], ["GET /api/train/<id>", "Job status"],
                ["GET /api/model/diagnostics", "Posterior and backtest"], ["POST /api/kalman/nightly-update", "Next booking day"],
                ["GET /api/kalman/trace", "Filtered and smoothed path"], ["POST /api/forecast", "Quantiles, overbooking, displacement"],
                ["POST /api/simulate-break", "What-if scenario"], ["GET /api/flow", "Two worked examples"]],
            0.6, 1.6, 12.1, [4, 7], size=12, row_h=0.42)
    s = d.slide("A8. Configuration", "Defaults from config/settings.yaml")
    k, bayes = SETTINGS["kalman"], SETTINGS["bayes"]
    d.table(s, [["Group", "Setting"],
                ["Data", f"{SETTINGS['data']['n_stay_days']} stay dates, {SETTINGS['data']['history_days']} history, capacity {SETTINGS['data']['capacity']}, seed {SETTINGS['data']['seed']}"],
                ["Kalman", f"phi {k['phi']}, q_level {k['q_level']}, q_trend {k['q_trend']}, q_velocity {k['q_velocity']}"],
                ["Bayesian", f"{len(bayes['lead_edges']) - 1} lead buckets, {bayes['svi_steps']} SVI steps, NUTS {bayes['nuts_warmup']}+{bayes['nuts_samples']} x {bayes['nuts_chains']} chains"],
                ["Draws", str(bayes["posterior_draws"])],
                ["Blend", f"cutoff {SETTINGS['blend']['lead_cutoff']} days, width {SETTINGS['blend']['width']}"],
                ["Backtest", f"{SETTINGS['backtest']['n_origins']} origins x {SETTINGS['backtest']['horizon']} days"],
                ["Costs", f"walk ${SETTINGS['overbooking']['walk_cost']:.0f}, empty room ${SETTINGS['overbooking']['spoil_cost']:.0f}"]],
            0.6, 1.7, 12.1, [2, 9], size=13, row_h=0.5)
    s = d.slide("A9. How to run and rebuild", "From hospitality_bayesian_forecasting/")
    d.table(s, [["Step", "Command"], ["Install", "pip install -r requirements.txt"],
                ["GPU (Linux / WSL2)", "pip install -r requirements-gpu.txt"],
                ["API", "python -m src.api.app"], ["UI", "streamlit run src/ui/streamlit_app.py"],
                ["Tests and screenshots", "pytest tests/"], ["Model comparison", "python presentation/analyze_models.py"],
                ["Scenario captures", "python presentation/capture_scenarios.py"],
                ["Build this deck", "python presentation/build_presentation.py"]],
            0.6, 1.7, 12.1, [3, 8], size=14, row_h=0.48)
    s = d.slide("A10. Metric definitions", "y = actual, f = forecast, q = quantile level")
    d.table(s, [["Metric", "Definition", "Better"],
                ["WAPE", "sum |y - f| / sum |y|", "Lower"], ["MAE", "mean |y - f|", "Lower"],
                ["Bias", "sum (f - y) / sum y", "Near 0"],
                ["CRPS", "E|X - y| - 0.5 E|X - X'| over forecast draws", "Lower"],
                ["Pinball loss", "mean max(q (y - f), (q - 1)(y - f))", "Lower"],
                ["Coverage", "share of actuals inside the interval", "Near nominal"],
                ["Brier score", "mean (probability - outcome) squared", "Lower"],
                ["R-hat", "between vs within chain variance", "Below 1.05"]],
            0.6, 1.7, 12.1, [2, 7, 2], size=14, row_h=0.48)


def glossary(d: Deck):
    d.divider("GLOSSARY", "Abbreviations and terms", "Hotel revenue terms and modelling terms in plain language")
    half = (len(ABBREVIATIONS) + 1) // 2
    for part, chunk in enumerate((ABBREVIATIONS[:half], ABBREVIATIONS[half:]), start=1):
        s = d.slide(f"Abbreviations ({part} of 2)", "Short form, expansion and meaning")
        d.table(s, [["Short", "Expansion", "Meaning"]] + [list(r) for r in chunk], 0.6, 1.6, 12.1,
                [1.6, 3.8, 5.6], size=12, row_h=0.35)
    for title, terms, per in (("Hotel and revenue management terms", HOTEL_TERMS, 11),
                              ("Modelling terms", MODEL_TERMS, 10)):
        pages = [terms[i:i + per] for i in range(0, len(terms), per)]
        for part, chunk in enumerate(pages, start=1):
            s = d.slide(f"{title} ({part} of {len(pages)})", "High-level definitions")
            d.table(s, [["Term", "Definition"]] + [list(r) for r in chunk], 0.6, 1.6, 12.1, [2.8, 8.2],
                    size=13, row_h=0.42)


def contents(d: Deck, toc):
    for i, (label, title, target) in enumerate(d.sections):
        y = 1.7 + i * 0.64
        number = d.box(toc, 0.6, y, 1.7, 0.5, label, size=12)
        entry = d.text(toc, title, 2.5, y + 0.08, 8.5, 0.4, 18, NAVY, bold=True)
        page = list(d.prs.slides).index(target) + 1
        d.text(toc, f"slide {page}", 11.2, y + 0.1, 1.4, 0.35, 13, MUTED, align=PP_ALIGN.RIGHT)
        for shape in (number, entry):
            shape.click_action.target_slide = target


def build() -> None:
    d = Deck()
    toc = opening(d)
    executive(d)
    business_flow(d)
    models_section(d)
    stages(d)
    comparison(d)
    metrics_section(d)
    scenarios(d)
    appendix(d)
    glossary(d)
    contents(d, toc)
    d.prs.save(OUT)
    for temporary in ASSETS.glob("crop_*.png"):
        temporary.unlink()
    print(f"saved {OUT.name} with {len(d.prs.slides)} slides")


if __name__ == "__main__":
    build()
