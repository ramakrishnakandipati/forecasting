"""Build the end-to-end deck from trained artifacts, analysis output and app screenshots.

    python -m src.pipeline.train_predict
    python tests/verify_e2e_playwright.py     # app screenshots
    python presentation/analyze_models.py     # every model through the whole flow
    python presentation/capture_scenarios.py  # scenario screenshots and numbers
    python presentation/build_presentation.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageChops  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

from config import settings  # noqa: E402
from src.features.engineering import FEATURE_NAMES  # noqa: E402

ASSETS = HERE / "assets"
SHOTS = settings.SCREENSHOT_DIR
OUT = HERE / "Hierarchical_Forecasting_E2E.pptx"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


META = load(settings.ARTIFACT_DIR / "meta.json")
METRICS = load(settings.ARTIFACT_DIR / "metrics.json")
FLOW = load(settings.ARTIFACT_DIR / "flow.json")
COMPARE = load(ASSETS / "model_comparison.json")
SCEN = load(ASSETS / "scenarios.json")
EX_A, EX_B = FLOW["examples"]
ROWS = {r["model"]: r for r in COMPARE["rows"]}
UN = METRICS["unconstraining"]

NAVY, TEAL, AMBER = RGBColor(0x0F, 0x2A, 0x43), RGBColor(0x0F, 0x76, 0x6E), RGBColor(0xB4, 0x53, 0x09)
INK, MUTED, WHITE = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xFF, 0xFF, 0xFF)
TINT, GOOD = RGBColor(0xEE, 0xF4, 0xF6), RGBColor(0xD5, 0xEF, 0xE4)
MINTY = RGBColor(0x7D, 0xD3, 0xC7)
SERIES = [NAVY, TEAL, AMBER, RGBColor(0x7C, 0x3A, 0xED)]
MODEL = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "deep": "Deep MLP", "ensemble": "Ensemble",
         "additive_pickup": "Additive pickup", "seasonal_naive": "Seasonal naive"}
METHOD = {"base": "Base", "bottom_up": "Bottom-Up", "top_down": "Top-Down", "mint": "MinT"}
LEVELS = ["Property", "Segment", "Segment x Lead-Time", "All nodes"]


def level(target, method, name, field="wape"):
    return next(r[field] for r in METRICS["levels"]
                if r["target"] == target and r["method"] == method and r["level"] == name)


def f2(value):
    return f"{value:.2f}"


def pc(value):
    return f"{value:.2f}%"


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.sections = []

    def slide(self, title, takeaway=None, notes=None, dark=False, top=0.35, size=28, number=True):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[5])    # "Title Only"
        if dark:
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = NAVY
        holder = slide.shapes.title
        holder.left, holder.top = Inches(0.6), Inches(top)
        holder.width, holder.height = Inches(12.1), Inches(0.75 if size < 36 else 1.1)
        frame = holder.text_frame
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        frame.text = title
        frame.margin_left = frame.margin_right = 0
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.font.size, p.font.bold, p.font.name = Pt(size), True, "Cambria"
        p.font.color.rgb = WHITE if dark else NAVY
        if takeaway:
            self.text(slide, takeaway, 0.6, 1.14, 12.1, 0.45, 15, MINTY if dark else TEAL)
        if number and not dark:
            self.text(slide, str(len(self.prs.slides)), 12.4, 7.05, 0.6, 0.25, 10, MUTED, align=PP_ALIGN.RIGHT)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def divider(self, number, title, subtitle):
        slide = self.slide(title, dark=True, size=40, top=2.7)
        self.text(slide, f"SECTION {number}" if number else "APPENDIX", 0.6, 2.25, 5, 0.35, 14, MINTY, bold=True)
        self.text(slide, subtitle, 0.6, 4.0, 11.5, 1.0, 18, WHITE)
        self.sections.append((f"{number}. {title}" if number else title, subtitle, slide))

    def text(self, slide, content, x, y, w, h, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
             font="Calibri", space=6):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        for i, line in enumerate(content if isinstance(content, list) else [content]):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text, p.alignment, p.space_after = line, align, Pt(space)
            p.font.size, p.font.bold, p.font.name, p.font.color.rgb = Pt(size), bold, font, color
        return box

    def box(self, slide, x, y, w, h, label, fill=TINT, color=INK, size=14, bold=False,
            shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        item.fill.solid()
        item.fill.fore_color.rgb = fill
        item.line.fill.background()
        item.shadow.inherit = False
        frame = item.text_frame
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        frame.margin_left = frame.margin_right = Inches(0.05)
        frame.text = label
        for p in frame.paragraphs:
            p.alignment, p.font.size, p.font.bold = PP_ALIGN.CENTER, Pt(size), bold
            p.font.color.rgb, p.font.name = color, "Calibri"
        return item

    def card(self, slide, x, y, w, h, head, body, accent=TEAL, size=14):
        self.box(slide, x, y, w, h, "")
        self.text(slide, head, x + 0.18, y + 0.14, w - 0.36, 0.32, 16, accent, bold=True)
        self.text(slide, body, x + 0.18, y + 0.56, w - 0.36, h - 0.66, size)

    def stat(self, slide, x, y, w, value, label, color=TEAL):
        self.text(slide, value, x, y, w, 0.65, 36, color, bold=True, font="Cambria")
        self.text(slide, label, x, y + 0.7, w, 0.55, 13, MUTED)

    def table(self, slide, rows, x, y, w, widths=None, size=12, row_h=0.32, best=()):
        graphic = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                         Inches(row_h * len(rows)))
        table = graphic.table
        widths = widths or [1] * len(rows[0])
        for c, share in enumerate(widths):
            table.columns[c].width = int(Inches(w) * share / sum(widths))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.margin_left = cell.margin_right = Inches(0.07)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if r == 0 else GOOD if (r, c) in best else TINT if r % 2 else WHITE
                cell.text = str(value)
                p = cell.text_frame.paragraphs[0]
                p.font.size, p.font.name = Pt(size), "Calibri"
                p.font.bold = r == 0 or (r, c) in best
                p.font.color.rgb = WHITE if r == 0 else INK
        return table

    def chart(self, slide, categories, series, x, y, w, h, title, labels=True, fmt="0.0"):
        data = CategoryChartData()
        data.categories = categories
        for name, values in series.items():
            data.add_series(name, [round(float(v), 2) for v in values])
        chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w),
                                       Inches(h), data).chart
        chart.has_title = True
        chart.chart_title.text_frame.text = title
        chart.chart_title.text_frame.paragraphs[0].font.size = Pt(14)
        chart.chart_title.text_frame.paragraphs[0].font.bold = True
        chart.font.size, chart.font.color.rgb = Pt(11), INK
        chart.has_legend = len(series) > 1
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        chart.value_axis.has_major_gridlines = False
        chart.value_axis.visible = not labels
        for s, color in zip(chart.plots[0].series, SERIES):
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = color
        if labels:
            plot = chart.plots[0]
            plot.has_data_labels = True
            plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
            plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            plot.data_labels.font.size = Pt(10)

    def picture(self, slide, path, x, y, w, h, alt, align="left"):
        """Fit an image inside the box, keeping its aspect ratio."""
        with Image.open(path) as image:
            ratio = image.width / image.height
        width, height = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
        left = x + (w - width) / 2 if align == "center" else x
        pic = slide.shapes.add_picture(str(path), Inches(left), Inches(y), Inches(width), Inches(height))
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        pic.line.color.rgb = RGBColor(0xD6, 0xDC, 0xE1)

    def contents(self, slide):
        """Fill the table of contents with links and start-slide numbers."""
        ids = [s.slide_id for s in self.prs.slides]
        for i, (title, subtitle, target) in enumerate(self.sections):
            column, row = divmod(i, 4)
            x, y = 0.6 + column * 6.2, 1.55 + row * 1.35
            item = self.box(slide, x, y, 0.9, 0.9, str(ids.index(target.slide_id) + 1), NAVY, WHITE, 20, True)
            item.click_action.target_slide = target
            link = self.text(slide, title, x + 1.1, y + 0.08, 4.8, 0.35, 18, NAVY, bold=True)
            link.click_action.target_slide = target
            self.text(slide, subtitle, x + 1.1, y + 0.48, 4.8, 0.7, 12, MUTED)


def crop(name, top, out):
    """Crop the app screenshot to its content area and trim trailing white space."""
    with Image.open(SHOTS / name) as image:
        body = image.convert("RGB").crop((360, top, 1440, image.height))
    box = ImageChops.difference(body, Image.new("RGB", body.size, (255, 255, 255))).getbbox()
    path = ASSETS / out
    body.crop((0, 0, body.width, min(box[3] + 10, body.height))).save(path)
    return path


def stage_slide(d, number, name, takeaway, how, rows, widths, shot, notes):
    slide = d.slide(f"Stage {number}: {name}", takeaway, notes)
    d.text(slide, how, 0.6, 1.75, 4.6, 2.0, 14)
    d.table(slide, rows, 0.6, 3.95, 4.6, widths, size=12, row_h=0.38)
    d.picture(slide, crop(shot, 418, f"crop_{shot}"), 5.4, 1.75, 7.5, 5.2,
              f"Streamlit {name} stage showing examples A and B")


def build():
    d = Deck()
    ens, base_all, mint_all = ROWS["ensemble"], level("room_nights", "base", "All nodes"), level(
        "room_nights", "mint", "All nodes")
    ops = {r["method"]: r for r in FLOW["overall"]["operations"]}
    adr = FLOW["overall"]["adr_mape"]

    # ---- title, contents, summary -------------------------------------------------
    title = d.slide("Hierarchical Demand & Revenue Forecasting", dark=True, size=40, top=1.9)
    d.text(title, "End-to-end flow, model comparison, metrics and scenarios", 0.6, 3.2, 11.5, 0.5, 22, MINTY)
    d.text(title, ["Hospitality platform: stay date × market segment × booking lead time",
                   f"All results use synthetic data · forecast origin {META['forecast_origin']} · seed {META['seed']}"],
           0.6, 4.3, 11.5, 1.0, 15, WHITE)
    toc = d.slide("Table of contents", "Click a number or title to jump to the section")

    s = d.slide("Executive summary", "One forecast that every department can add up",
                "Lead with coherence, then accuracy, then the caveats.")
    d.stat(s, 0.6, 1.9, 2.9, "0", "room gap between property and cell forecasts after reconciliation")
    d.stat(s, 3.7, 1.9, 2.9, pc(mint_all), f"MinT WAPE, all nodes (base {pc(base_all)})")
    d.stat(s, 6.8, 1.9, 2.9, f"{ops['mint']['staffing_level_hit_rate']:.1f}%",
           f"correct staffing level (base {ops['base']['staffing_level_hit_rate']:.1f}%)")
    d.stat(s, 9.9, 1.9, 2.9, f2(UN["em_mae"]), f"rooms MAE on censored cells (was {UN['censored_mae']:.2f})")
    d.card(s, 0.6, 3.7, 6.0, 2.9, "What works", [
        "Property, segment and lead-time numbers add up exactly",
        "Revenue = Room Nights × ADR at all 21 nodes",
        "Ensemble beats both classical baselines",
        "MinT improves WAPE and RMSE at every level on average"])
    d.card(s, 6.8, 3.7, 5.9, 2.9, "Read with care", [
        "Synthetic data: no claim about a real hotel yet",
        "MinT is not better on every date: it lost on both worked examples",
        f"Property ADR error: base {pc(adr['base'])}, MinT {pc(adr['mint'])}",
        "Point forecasts only; no cancellations or overbooking"], accent=AMBER)

    # ---- 1. problem ----------------------------------------------------------------
    d.divider(1, "Business problem", "Why two departments get two different numbers")
    s = d.slide("Departments forecast the same hotel differently", "Independent forecasts do not add up")
    d.card(s, 0.6, 1.8, 3.9, 2.2, "Revenue / Pricing", [
        "Needs stay date × segment × lead-time bucket", "Sets rates and booking restrictions"])
    d.card(s, 4.7, 1.8, 3.9, 2.2, "Operations", [
        "Needs total property × stay date", "Plans housekeeping and F&B shifts"])
    d.card(s, 8.8, 1.8, 3.9, 2.2, "Finance", [
        "Needs revenue that equals rooms × rate", "At every level of the report"])
    base_b = EX_B["methods"][0]
    d.stat(s, 0.6, 4.6, 5.5, f"{base_b['coherence_gap']:.1f} rooms",
           f"gap between the property model and the sum of 16 cell models, stay {EX_B['stay_date']}", AMBER)
    d.stat(s, 6.8, 4.6, 5.5, f"${base_b['revenue_aggregation_error']:,.0f}",
           "largest revenue disagreement between a total and the sum of its parts, same date", AMBER)

    s = d.slide("The hierarchy: 21 nodes, 16 of them at the bottom",
                "The summing matrix S (21 × 16) turns 16 cell forecasts into every total")
    d.box(s, 5.0, 1.8, 3.3, 0.7, "Total_Property  (level 0)", NAVY, WHITE, 16, True)
    for i, segment in enumerate(settings.SEGMENTS):
        x = 0.6 + i * 3.1
        d.box(s, x, 3.1, 2.8, 0.65, segment, TEAL, WHITE, 16, True)
        for j, bucket in enumerate(settings.BUCKETS):
            d.box(s, x, 3.95 + j * 0.55, 2.8, 0.45, f"{segment} · {bucket}", TINT, INK, 13)
    d.text(s, "Level 1: four market segments. Level 2: each segment split by how far ahead the room was booked. "
              "A bucket holds the room nights booked in that window, so buckets sum to final demand.",
           0.6, 6.35, 12.1, 0.6, 14, MUTED)

    # ---- 2. end-to-end -------------------------------------------------------------
    d.divider(2, "End-to-end flow", "High-level documentation: stages, components and data splits")
    s = d.slide("From bookings to staffing decisions in seven stages", "Each stage has an input, an output and a metric")
    stages = [("1 Data", "Booking curves"), ("2 Unconstrain", "True demand"), ("3 Features", "As-of-origin"),
              ("4 Forecast", "Rooms + ADR"), ("5 Reconcile", "MinT"), ("6 Revenue", "RN × ADR"),
              ("7 Operations", "Staffing")]
    for i, (name, sub) in enumerate(stages):
        x = 0.6 + i * 1.74
        d.box(s, x, 1.85, 1.62, 1.1, f"{name}\n{sub}", NAVY if i % 2 == 0 else TEAL, WHITE, 14, True,
              MSO_SHAPE.RECTANGLE)
    d.table(s, [["Stage", "Input", "Output", "How it is measured"],
                ["Data", "Bookings by lead day, capacity", "Daily booking curves", "Sell-out dates, turned-away demand"],
                ["Unconstraining", "Capacity-censored curves", "Restated demand", "MAE and bias vs true demand"],
                ["Features", "History up to the origin", f"{len(FEATURE_NAMES)} features per node", "Leakage test, baseline WAPE"],
                ["Forecast", "Features", "Base rooms and ADR, 21 nodes", "WAPE, RMSE, MAPE per model"],
                ["Reconciliation", "Base forecasts, W_h", "Coherent room nights", "Accuracy by level, coherence gap"],
                ["Revenue", "Coherent rooms, ADR", "Revenue and ADR, 21 nodes", "Revenue WAPE, identity error"],
                ["Operations", "Property demand", "Occupancy, RevPAR, shifts", "Occupancy MAE, staffing hit rate"]],
            0.6, 3.3, 12.1, [2, 3.2, 3.2, 3.7], size=13, row_h=0.42)

    s = d.slide("System components", "Training writes artifacts; the API serves them; the workbench only calls the API")
    flow = [("Training pipeline\nsrc/pipeline/train_predict.py", NAVY), ("artifacts/\nmodels, W_h, metrics, flow", TEAL),
            ("Flask API + Swagger\napi/app.py, routes.py", NAVY), ("Streamlit workbench\nui/streamlit_app.py", TEAL)]
    for i, (label, color) in enumerate(flow):
        d.box(s, 0.6 + i * 3.15, 2.0, 2.65, 1.3, label, color, WHITE, 14, True)
        if i < 3:
            d.box(s, 3.3 + i * 3.15, 2.45, 0.4, 0.4, "", MUTED, shape=MSO_SHAPE.RIGHT_ARROW)
    d.card(s, 0.6, 3.8, 3.9, 2.8, "GPU use", [
        f"XGBoost: {META['devices']['xgboost']}", f"PyTorch MLP: {META['devices']['deep']} (mixed precision)",
        f"MinT linear algebra: {META['devices']['linear_algebra']}",
        f"LightGBM: {META['devices']['lightgbm']} (installed build has no GPU support)"])
    d.card(s, 4.7, 3.8, 3.9, 2.8, "Reliability", [
        "Training runs in a separate process", "New artifacts swap in only when complete",
        "Requests are validated; errors return 400 or 409", "pytest suite plus Playwright browser run"])
    d.card(s, 8.8, 3.8, 3.9, 2.8, "Run time", [
        f"Full training: {META['training_seconds']:.0f} s", f"History: {META['n_days']:,} days",
        f"Horizon: {META['horizon_days']} days", f"Capacity: {META['capacity']} rooms"])

    s = d.slide("Data and evaluation design", "Weights, covariance and test scores come from different periods")
    d.card(s, 0.6, 1.8, 3.9, 2.5, "Synthetic data", [
        "4 years, 4 segments, daily lead 0-180", "Day-of-week, season, holiday and event effects",
        f"{UN['sellout_dates']} sold-out historical dates"])
    d.card(s, 4.7, 1.8, 3.9, 2.5, "Rolling-origin folds", [
        "3 folds before the test period", "Give out-of-fold residuals",
        "Used for blend weights and covariance W_h"])
    d.card(s, 8.8, 1.8, 3.9, 2.5, "Out-of-sample test", [
        f"{FLOW['overall']['test_origins']} forecast origins, {FLOW['overall']['test_pairs']:,} forecasts",
        f"{FLOW['overall']['first_stay_date']} to {FLOW['overall']['last_stay_date']}",
        "Scored against true unconstrained demand"])
    d.text(s, "On-the-books lock", 0.6, 4.65, 6, 0.35, 18, TEAL, bold=True)
    d.text(s, "Standing h days before arrival, bookings made earlier are already known. Only the remaining pickup is "
              "forecast and reconciled, over the buckets still open. Open sets define four horizon bands: "
              "1-8, 9-31, 32-91 and 92-120 days, each with its own W_h.", 0.6, 5.1, 12.1, 1.0, 15)

    # ---- 3. stage by stage ---------------------------------------------------------
    d.divider(3, "Stage by stage", "Two worked examples through every stage, with stage and overall metrics")
    s = d.slide("Two examples carry the story", "Chosen from demand alone, never from forecast errors")
    for x, ex, color in ((0.6, EX_A, NAVY), (6.8, EX_B, TEAL)):
        d.card(s, x, 1.8, 5.9, 2.4, f"Example {ex['key']}: {ex['title']}", [
            f"Stay {ex['stay_date']}, forecast made {ex['origin']} ({ex['horizon']} days ahead)", ex["rule"],
            f"True demand {ex['data']['true_demand']:.0f}, capacity {ex['data']['capacity']}"], accent=color)
    d.chart(s, ["True demand", "Booked", "On books at origin"],
            {f"Example {e['key']}": [e["data"]["true_demand"], e["data"]["booked"], e["data"]["on_books_at_origin"]]
             for e in (EX_A, EX_B)}, 0.6, 4.4, 12.1, 2.7, "Rooms", fmt="0")

    a, b = EX_A, EX_B
    stage_slide(d, 1, "Data", "A sells out and hides 77 rooms of demand; B does not sell out",
                ["Simulator generates bookings by segment and lead day.",
                 "Bookings are accepted from the longest lead down until the hotel is full; later requests are lost.",
                 f"Overall: {UN['sellout_dates']} sold-out dates in history."],
                [["Metric", "A", "B"],
                 *[[label, f"{a['data'][k]:.0f}", f"{b['data'][k]:.0f}"] for label, k in (
                     ("True demand", "true_demand"), ("Booked", "booked"), ("Turned away", "turned_away"),
                     ("On books at origin", "on_books_at_origin"), ("Pickup to come", "pickup_still_to_come"))]],
                [3, 1.3, 1.3], "06_flow_1_data.png", "Booked demand is not true demand on sold-out dates.")
    stage_slide(d, 2, "Unconstraining", "EM recovers much, not all, of the lost demand",
                ["Expectation-Maximization per segment × bucket × weekday.",
                 "A censored value only says demand was at least that high.",
                 "E[Y | Y > x] = μ + σ · φ(α) / (1 − Φ(α)),  α = (x − μ) / σ"],
                [["Metric", "A", "B", "Overall"],
                 ["Censored cells", a["unconstraining"]["censored_cells"], b["unconstraining"]["censored_cells"],
                  f"{UN['censored_cells']:,}"],
                 ["MAE booked", f2(a["unconstraining"]["constrained_mae"]),
                  f2(b["unconstraining"]["constrained_mae"]), f2(UN["censored_mae"])],
                 ["MAE after EM", f2(a["unconstraining"]["em_mae"]), f2(b["unconstraining"]["em_mae"]), f2(UN["em_mae"])],
                 ["Property total", f"{a['unconstraining']['em_total']:.0f} / {a['unconstraining']['true_total']:.0f}",
                  f"{b['unconstraining']['em_total']:.0f} / {b['unconstraining']['true_total']:.0f}",
                  f"bias {UN['em_bias']:.2f}"]],
                [2.4, 1.2, 1.2, 1.2], "07_flow_2_unconstraining.png",
                "Property total row shows EM / true. A downward bias remains.")
    stage_slide(d, 3, "Features", "Booking pace tells A is ahead of usual and B is behind",
                [f"{len(FEATURE_NAMES)} features per forecast and node: calendar and Fourier seasonality, on-the-books, "
                 "pickup pace, last week and last year, capacity pressure.",
                 "Only information available at the forecast origin is used (tested for leakage)."],
                [["Metric", "A", "B"],
                 ["Open booking cells (of 16)", a["features"]["open_bottom_cells"], b["features"]["open_bottom_cells"]],
                 ["Pace vs usual", f"{a['features']['pace_ratio']:.2f}×", f"{b['features']['pace_ratio']:.2f}×"],
                 ["Capacity already sold", f"{a['features']['capacity_pressure']:.0%}",
                  f"{b['features']['capacity_pressure']:.0%}"],
                 ["Additive-pickup WAPE", pc(a["features"]["baseline_wape"]), pc(b["features"]["baseline_wape"])],
                 ["Same, all test forecasts", pc(ROWS["additive_pickup"]["open_wape"]), ""]],
                [3, 1.3, 1.3], "08_flow_3_features.png", "The baseline is the number the models must beat.")
    am, bm = ({m["model"]: m for m in e["models"]} for e in (a, b))
    stage_slide(d, 4, "Base forecast", "The ensemble beats both baselines on A, B and overall",
                ["Rooms: XGBoost and LightGBM (Tweedie) and a PyTorch residual MLP, blended with non-negative weights.",
                 "ADR: XGBoost with pseudo-Huber loss.",
                 "WAPE over the open nodes of each date."],
                [["Model", "A", "B", "Overall"],
                 *[[MODEL[k], pc(am[j]["open_wape"]), pc(bm[j]["open_wape"]), pc(ROWS[k]["open_wape"])]
                   for k, j in (("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("deep", "deep"),
                                ("ensemble", "ensemble"), ("additive_pickup", "additive_pickup_baseline"),
                                ("seasonal_naive", "seasonal_naive"))]],
                [2.4, 1.2, 1.2, 1.2], "09_flow_4_forecast.png",
                "On A the deep model alone is better than the blend.")
    meth = {k: {m["method"]: m for m in e["methods"]} for k, e in (("a", a), ("b", b))}
    stage_slide(d, 5, "Reconciliation", "Coherent on both dates, though base is closer on these two",
                ["MinT: ỹ = S (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ ŷ",
                 "W_h: Ledoit-Wolf shrinkage of out-of-fold residual correlation, per horizon band.",
                 "Compared with Bottom-Up and Top-Down. WAPE over all 21 nodes."],
                [["Method", "A", "B", "Overall", "B gap"],
                 *[[METHOD[m], pc(meth["a"][m]["wape"]), pc(meth["b"][m]["wape"]),
                    pc(level("room_nights", m, "All nodes")), f"{meth['b'][m]['coherence_gap']:.1f}"]
                   for m in METHOD]],
                [2, 1.2, 1.2, 1.2, 0.9], "10_flow_5_reconciliation.png",
                "MinT is better on average, not on every date.")
    stage_slide(d, 6, "Revenue", "Revenue = Room Nights × ADR now holds at every node",
                ["Bottom revenue = on-the-books revenue + reconciled pickup × forecast ADR.",
                 "All nodes: revenue = S × bottom revenue; ADR = revenue / room nights."],
                [["Metric", "A", "B", "Overall"],
                 ["Revenue WAPE base", pc(meth["a"]["base"]["revenue_wape"]), pc(meth["b"]["base"]["revenue_wape"]),
                  pc(level("revenue", "base", "All nodes"))],
                 ["Revenue WAPE MinT", pc(meth["a"]["mint"]["revenue_wape"]), pc(meth["b"]["mint"]["revenue_wape"]),
                  pc(level("revenue", "mint", "All nodes"))],
                 ["Gap base ($)", f"{meth['a']['base']['revenue_aggregation_error']:,.0f}",
                  f"{meth['b']['base']['revenue_aggregation_error']:,.0f}", ""],
                 ["Gap MinT ($)", "0", "0", "0"],
                 ["MinT ADR / true", f"{meth['a']['mint']['property_adr']:.0f} / {a['actual']['property_adr']:.0f}",
                  f"{meth['b']['mint']['property_adr']:.0f} / {b['actual']['property_adr']:.0f}",
                  f"MAPE {pc(adr['mint'])}"]],
                [2.4, 1.2, 1.2, 1.2], "11_flow_6_revenue.png", "Property ADR is more accurate from the base model.")
    stage_slide(d, 7, "Operations", "A is called correctly; B sits on the 90% Peak threshold",
                ["Occupancy = min(demand, capacity) / capacity.",
                 "Staffing level: Peak ≥ 90%, High ≥ 75%, Normal ≥ 55%, otherwise Low."],
                [["Metric", "A", "B", "Overall"],
                 ["Actual occupancy", f"{a['actual']['occupancy']:.0%}", f"{b['actual']['occupancy']:.0%}", ""],
                 ["MinT occupancy", f"{meth['a']['mint']['occupancy']:.0%}", f"{meth['b']['mint']['occupancy']:.0%}",
                  f"MAE {ops['mint']['occupancy_mae_points']:.2f} pts"],
                 ["Actual level", a["actual"]["staffing_level"], b["actual"]["staffing_level"], ""],
                 ["MinT level", meth["a"]["mint"]["staffing_level"], meth["b"]["mint"]["staffing_level"],
                  f"{ops['mint']['staffing_level_hit_rate']:.1f}% right"],
                 ["Base level", meth["a"]["base"]["staffing_level"], meth["b"]["base"]["staffing_level"],
                  f"{ops['base']['staffing_level_hit_rate']:.1f}% right"]],
                [2.4, 1.1, 1.1, 1.5], "12_flow_7_operations.png", "Thresholds turn small errors into roster changes.")

    # ---- 4. models -----------------------------------------------------------------
    d.divider(4, "Model comparison", "Every model, carried through the whole flow")
    w = COMPARE["weights"]
    s = d.slide("All models and what each one does", "Three trained room-night models, their blend, one ADR model, two baselines")
    d.table(s, [["Model", "Type", "Target and loss", "Runs on", "Blend weight"],
                ["XGBoost", "Gradient-boosted trees", "Pickup rooms, Tweedie", META["devices"]["xgboost"], f"{w['xgboost']:.2f}"],
                ["LightGBM", "Gradient-boosted trees", "Pickup rooms, Tweedie", META["devices"]["lightgbm"], f"{w['lightgbm']:.2f}"],
                ["Deep MLP", "Residual network, horizon as input", "Pickup multiple, Huber", META["devices"]["deep"], f"{w['deep']:.2f}"],
                ["Ensemble", "Weighted blend (NNLS)", "Pickup rooms", "-", "1.00"],
                ["ADR model", "XGBoost", "Rate ratio, pseudo-Huber", META["devices"]["xgboost"], "-"],
                ["Additive pickup", "Classical baseline", "Usual pickup of last 8 same weekdays", "cpu", "-"],
                ["Seasonal naive", "Naive baseline", "Last completed same weekday", "cpu", "-"]],
            0.6, 1.8, 12.1, [2.2, 3.4, 3.7, 1.2, 1.4], size=14, row_h=0.52)
    d.text(s, "Reconciliation methods compared separately: Base (none), Bottom-Up, Top-Down, MinT shrinkage.",
           0.6, 6.3, 12.1, 0.4, 14, MUTED)

    names = list(MODEL)
    labels = [MODEL[n] for n in names]
    best_of = lambda field, low=True: (min if low else max)(range(len(names)), key=lambda i: ROWS[names[i]][field]) + 1
    s = d.slide("Forecast accuracy by model", "Ensemble is best on WAPE, RMSE and MAPE; the deep model is close")
    d.chart(s, labels, {"WAPE %": [ROWS[n]["open_wape"] for n in names]}, 0.6, 1.7, 7.2, 4.9,
            "WAPE on open booking cells (lower is better)")
    d.table(s, [["Model", "WAPE %", "RMSE", "MAPE %"],
                *[[MODEL[n], f2(ROWS[n]["open_wape"]), f2(ROWS[n]["open_rmse"]), f2(ROWS[n]["open_mape"])] for n in names]],
            8.1, 2.1, 4.6, [2.2, 1, 1, 1], size=13, row_h=0.45,
            best={(best_of("open_wape"), 1), (best_of("open_rmse"), 2), (best_of("open_mape"), 3)})
    d.text(s, "MAPE excludes cells with under one actual room.", 8.1, 5.6, 4.6, 0.5, 12, MUTED)

    bands = [f"band_{lo}_{hi}" for lo, hi in settings.HORIZON_BANDS]
    s = d.slide("Accuracy by forecast horizon", "Error grows with distance; models gain most over baselines far out")
    d.chart(s, ["1-8 days", "9-31 days", "32-91 days", "92-120 days"],
            {MODEL[n]: [ROWS[n][b] for b in bands] for n in ("deep", "ensemble", "additive_pickup", "seasonal_naive")},
            0.6, 1.7, 12.1, 3.0, "WAPE % on open cells")
    d.table(s, [["Model", "1-8", "9-31", "32-91", "92-120"],
                *[[MODEL[n], *[f2(ROWS[n][b]) for b in bands]] for n in names]],
            0.6, 4.85, 12.1, [3, 1.5, 1.5, 1.5, 1.5], size=12, row_h=0.31,
            best={(min(range(len(names)), key=lambda i: ROWS[names[i]][b]) + 1, c + 1) for c, b in enumerate(bands)})

    s = d.slide("Each model carried through the whole flow",
                "Each model gets its own residual covariance, then MinT, revenue and the staffing rule")
    cols = [("Forecast WAPE %", "open_wape", True), ("Base WAPE % (21)", "base_wape", True),
            ("MinT WAPE %", "mint_wape", True), ("MinT RMSE", "mint_rmse", True),
            ("Revenue WAPE %", "revenue_wape", True), ("Occupancy MAE pts", "occupancy_mae", True),
            ("Staffing right %", "staffing_hit", False)]
    d.table(s, [["Model", *[c[0] for c in cols]],
                *[[MODEL[n], *[f2(ROWS[n][c[1]]) for c in cols]] for n in names]],
            0.6, 1.8, 12.1, [2.2, *[1.4] * len(cols)], size=13, row_h=0.5,
            best={(best_of(c[1], c[2]), i + 1) for i, c in enumerate(cols)})
    d.text(s, ["The ensemble is best on room-night forecast accuracy and MinT WAPE.",
               f"The deep model alone is slightly better downstream: MinT RMSE {ROWS['deep']['mint_rmse']:.2f} vs "
               f"{ens['mint_rmse']:.2f}, staffing {ROWS['deep']['staffing_hit']:.2f}% vs {ens['staffing_hit']:.2f}%.",
               "Additive pickup is built from sums, so its base forecasts already add up and MinT changes nothing."],
           0.6, 5.55, 12.1, 1.3, 14)

    s = d.slide("Reconciliation methods compared", "MinT is the only coherent method that also improves on base at every level")
    d.chart(s, LEVELS, {METHOD[m]: [level("room_nights", m, n) for n in LEVELS] for m in METHOD},
            0.6, 1.7, 8.4, 5.0, "Room nights WAPE % by level")
    d.card(s, 9.3, 1.9, 3.4, 4.6, "How they differ", [
        "Base: each node alone; does not add up",
        "Bottom-Up: sum the 16 cells; loses the stronger total signal",
        "Top-Down: split the total by historical shares; weak at detail",
        "MinT: weigh all 21 forecasts by their error covariance"])

    # ---- 5. overall metrics --------------------------------------------------------
    d.divider(5, "Overall metrics", "Flow-level and stage-level scorecards, with the weak spots")
    s = d.slide("Flow-level scorecard: what each step adds", "Room-night error falls from naive to the reconciled forecast")
    steps = ["Seasonal naive", "Additive pickup", "Ensemble (base)", "Ensemble + MinT"]
    d.chart(s, steps, {"WAPE %, all 21 nodes": [ROWS["seasonal_naive"]["base_wape"],
                                                ROWS["additive_pickup"]["base_wape"], ens["base_wape"], ens["mint_wape"]]},
            0.6, 1.7, 8.4, 5.0, "Final room nights WAPE % (lower is better)")
    d.stat(s, 9.4, 1.9, 3.3, pc(ens["mint_wape"]), "final end-to-end room-night WAPE")
    d.stat(s, 9.4, 3.4, 3.3, pc(level("revenue", "mint", "All nodes")), "final end-to-end revenue WAPE")
    d.stat(s, 9.4, 4.9, 3.3, f"{ops['mint']['occupancy_mae_points']:.2f} pts", "occupancy mean absolute error")

    s = d.slide("Stage-level metrics", "One measure of success for each stage, before and after")
    d.table(s, [["Stage", "Metric", "Reference", "Reference value", "This platform"],
                ["1 Data", "Censored cells restated", "-", "-", f"{UN['censored_cells']:,}"],
                ["2 Unconstraining", "MAE, rooms", "Booked", f2(UN["censored_mae"]), f2(UN["em_mae"])],
                ["2 Unconstraining", "Bias, rooms", "Booked", f2(UN["censored_bias"]), f2(UN["em_bias"])],
                ["3 Features", "WAPE, open cells", "Seasonal naive", pc(ROWS["seasonal_naive"]["open_wape"]),
                 pc(ROWS["additive_pickup"]["open_wape"]) + " (pickup)"],
                ["4 Forecast", "WAPE, open cells", "Additive pickup", pc(ROWS["additive_pickup"]["open_wape"]), pc(ens["open_wape"])],
                ["5 Reconciliation", "WAPE, all nodes", "Base", pc(base_all), pc(mint_all)],
                ["5 Reconciliation", "RMSE, all nodes", "Base", f2(level("room_nights", "base", "All nodes", "rmse")),
                 f2(level("room_nights", "mint", "All nodes", "rmse"))],
                ["6 Revenue", "WAPE, all nodes", "Base", pc(level("revenue", "base", "All nodes")),
                 pc(level("revenue", "mint", "All nodes"))],
                ["6 Revenue", "Property ADR MAPE", "Base", pc(adr["base"]), pc(adr["mint"])],
                ["7 Operations", "Occupancy MAE, points", "Base", f2(ops["base"]["occupancy_mae_points"]),
                 f2(ops["mint"]["occupancy_mae_points"])],
                ["7 Operations", "Staffing level right", "Base", pc(ops["base"]["staffing_level_hit_rate"]),
                 pc(ops["mint"]["staffing_level_hit_rate"])]],
            0.6, 1.75, 12.1, [2.4, 2.8, 2.2, 2, 2.4], size=13, row_h=0.43)

    for target, label in (("room_nights", "Room nights"), ("revenue", "Revenue")):
        s = d.slide(f"{label}: accuracy by level and method", "Green marks the best value in each row")
        for i, (field, head) in enumerate((("wape", "WAPE %"), ("rmse", "RMSE"), ("mape", "MAPE %"))):
            y = 1.75 + i * 1.78
            values = [[level(target, m, n, field) for m in METHOD] for n in LEVELS]
            d.table(s, [[head, *METHOD.values()],
                        *[[n, *[f"{v:,.2f}" for v in row]] for n, row in zip(LEVELS, values)]],
                    0.6, y, 12.1, [3, 2, 2, 2, 2], size=12, row_h=0.31,
                    best={(r + 1, c + 1) for r, row in enumerate(values) for c, v in enumerate(row)
                          if round(v, 2) == round(min(row), 2)})

    s = d.slide("Where it falls short", "State these before anyone relies on the numbers")
    d.card(s, 0.6, 1.8, 6.0, 4.8, "Measured weak spots", [
        f"Both worked examples: base beat MinT (A {pc(meth['a']['base']['wape'])} vs {pc(meth['a']['mint']['wape'])}; "
        f"B {pc(meth['b']['base']['wape'])} vs {pc(meth['b']['mint']['wape'])})",
        f"MAPE, all nodes: MinT {f2(level('room_nights', 'mint', 'All nodes', 'mape'))} vs base "
        f"{f2(level('room_nights', 'base', 'All nodes', 'mape'))}",
        f"Property ADR MAPE: MinT {pc(adr['mint'])} vs base {pc(adr['base'])}",
        f"Segment revenue RMSE: MinT {level('revenue', 'mint', 'Segment', 'rmse'):,.0f} vs base "
        f"{level('revenue', 'base', 'Segment', 'rmse'):,.0f}",
        f"EM still under-estimates censored demand by {abs(UN['em_bias']):.2f} rooms"], accent=AMBER)
    d.card(s, 6.8, 1.8, 5.9, 4.8, "Not covered", [
        "Real PMS data", "Cancellations, no-shows, overbooking, multi-night stays", "Prediction intervals",
        "Temporal (daily / weekly / monthly) reconciliation", "Capacity constraint inside reconciliation",
        "API authentication and a production server"])

    # ---- 6. scenarios --------------------------------------------------------------
    d.divider(6, "Scenario stories", "What a Revenue Manager sees in the What-If Simulator")
    window = SCEN["window"]
    s = d.slide("Four decisions, one simulator", f"Stay dates {window['start_date']} to {window['end_date']}, MinT, "
                f"forecast origin {SCEN['origin']}")
    d.table(s, [["Scenario", "Room nights", "Revenue ($)", "Occupancy"],
                *[[f"{i}. {sc['title']}", f"{sc['total']['room_nights_delta']:+,.1f}",
                   f"{sc['total']['revenue_delta']:+,.0f}",
                   f"{sc['occupancy_before']:.1%} → {sc['occupancy_after']:.1%}"]
                  for i, sc in enumerate(SCEN["scenarios"], 1)]],
            0.6, 1.9, 12.1, [6, 1.8, 1.8, 2.2], size=14, row_h=0.6)
    d.text(s, "A shock changes the remaining pickup of the chosen cells and their totals, then the whole hierarchy "
              "is reconciled again. The competitor-rate effect uses an assumed elasticity of "
              f"{settings.COMPETITOR_ELASTICITY}, not a learned one.", 0.6, 5.4, 12.1, 1.0, 15, MUTED)
    stories = [
        ("Group sales hears of a conference. How much does the hotel gain?",
         "Only Group moves. Gain is small because much group demand is booked far ahead and already on the books.",
         "Decision: protect group space; no property-wide rate change needed."),
        ("A competitor drops rates by 10%. What is at risk if we do nothing?",
         "All segments lose pickup (8% under the assumed elasticity).",
         "Decision: compare revenue at risk with the cost of a rate match."),
        ("Leisure guests stop booking late. Where does it hurt?",
         "Only Transient falls, but it is the highest-rate segment, so property ADR drops too.",
         "Decision: consider a targeted last-minute offer; review staffing."),
        ("Can we still sell far-ahead group business into next month?",
         "No open cells match: the 90d+ window for these dates has closed. Nothing changes and the app warns.",
         "Decision: move the effort to dates more than 90 days out."),
    ]
    for i, (sc, (question, saw, decision)) in enumerate(zip(SCEN["scenarios"], stories), 1):
        s = d.slide(f"Scenario {i}: {sc['title']}", question)
        d.picture(s, ASSETS / f"scenario_{i}_inputs.png", 0.6, 1.75, 4.6, 1.8, f"Scenario {i} simulator settings")
        total = sc["total"]
        d.stat(s, 0.6, 3.45, 2.3, f"{total['room_nights_delta']:+,.0f}", "room nights")
        d.stat(s, 3.0, 3.45, 2.4, f"{total['revenue_delta'] / 1000:+,.1f}k", "revenue ($)")
        d.text(s, saw, 0.6, 4.85, 4.7, 1.1, 14)
        d.text(s, decision, 0.6, 6.0, 4.7, 0.8, 14, TEAL, bold=True)
        d.picture(s, ASSETS / f"scenario_{i}_result.png", 5.55, 1.75, 7.2, 5.2, f"Scenario {i} result in the app")

    # ---- 7. close ------------------------------------------------------------------
    d.divider(7, "Next steps", "From synthetic proof to a pilot")
    s = d.slide("Recommended next steps", "Prove it on real data before changing any decision")
    d.table(s, [["Step", "Why", "Done when"],
                ["Load real PMS booking history", "All current results are synthetic", "Backtest on 2+ years"],
                ["Add cancellations and no-shows", "They change net demand", "Net room nights reconcile"],
                ["Calibrate competitor elasticity", "Currently an assumption", "Estimated from rate-shop data"],
                ["Add prediction intervals", "Shift planning needs a range", "Coverage checked out of sample"],
                ["Shadow run beside current forecast", "Build trust per department", "8 weeks of side-by-side error"],
                ["Add authentication and a WSGI server", "Required before wider access", "Security review passed"]],
            0.6, 1.85, 12.1, [4.2, 4.2, 3.7], size=15, row_h=0.6)

    appendix(d)
    d.contents(toc)
    d.prs.save(OUT)
    print(f"saved {OUT.name}: {len(d.prs.slides)} slides")


def appendix(d):
    d.divider(0, "Appendix", "Workbench screens, technical reference, abbreviations and glossary")
    screens = [("01_property_overview.png", "Property overview", "Occupancy, demand curves and staffing alerts"),
               ("02_pricing_matrix.png", "Pricing matrix", "Rooms, ADR and revenue by segment and lead time"),
               ("03_reconciliation_audit.png", "Reconciliation audit", "Coherence checks and residual correlation"),
               ("04_scenario.png", "What-if simulator", "Before and after at every node"),
               ("05_model_gpu.png", "Model and GPU", "Retraining, hardware and accuracy tables"),
               ("13_flow_8_overall.png", "Overall metrics", "Flow tab summary"),
               ("00_swagger.png", "Swagger UI", "Interactive API documentation")]
    for i, (name, label, note) in enumerate(screens, 1):
        s = d.slide(f"A{i}. {label}", note)
        path = ASSETS / f"full_{name}"
        with Image.open(SHOTS / name) as image:
            if name.startswith("00"):
                region = (0, 0, image.width, min(image.height, 900))
            else:   # skip the sidebar and app title so the tab content is legible
                top = {"04_scenario.png": 500, "13_flow_8_overall.png": 420}.get(name, 185)
                region = (360, top, 1440, min(image.height, top + 700))
            image.convert("RGB").crop(region).save(path)
        d.picture(s, path, 0.6, 1.7, 12.1, 5.3, f"{label} screenshot", align="center")

    s = d.slide("A8. API reference", "Base path /api/v1; Swagger UI at /apidocs")
    d.table(s, [["Endpoint", "Purpose"], ["GET /health", "GPU status, model readiness, uptime"],
                ["POST /train · GET /train/status", "Start background training and follow it"],
                ["POST /forecast", "Base and reconciled rooms, ADR, revenue with coherence audit"],
                ["POST /reconcile", "Reconcile caller-supplied base forecasts"],
                ["POST /simulate-scenario", "Apply shocks and re-reconcile"],
                ["GET /metrics", "MAPE, RMSE, WAPE by level and method"],
                ["GET /flow", "Worked examples and overall metrics"],
                ["GET /history · GET /diagnostics", "Demand history; W_h correlation"]],
            0.6, 1.8, 12.1, [4, 8], size=14, row_h=0.48)

    s = d.slide("A9. Configuration and features", "Defaults from config/settings.py")
    x, deep = settings.XGB_PARAMS, settings.DEEP_PARAMS
    d.table(s, [["Setting", "Value"], ["XGBoost", f"{x['n_estimators']} trees, depth {x['max_depth']}, rate {x['learning_rate']}"],
                ["LightGBM", f"{settings.LGB_PARAMS['n_estimators']} trees, {settings.LGB_PARAMS['num_leaves']} leaves"],
                ["Deep MLP", f"width {deep['width']}, {deep['blocks']} blocks, {deep['epochs']} epochs, batch {deep['batch_size']}"],
                ["Tweedie power", settings.TWEEDIE_POWER], ["Capacity / horizon", f"{settings.CAPACITY} rooms / {settings.MAX_HORIZON} days"],
                ["Competitor elasticity", f"{settings.COMPETITOR_ELASTICITY} (assumed)"]],
            0.6, 1.8, 7.0, [2.4, 4.6], size=13, row_h=0.45)
    d.card(s, 7.9, 1.8, 4.8, 5.0, f"{len(FEATURE_NAMES)} model features", [", ".join(FEATURE_NAMES)], size=14)

    s = d.slide("A10. How to run", "PowerShell, from hospitality_forecasting_platform/")
    d.table(s, [["Command", "What it does"],
                ["pip install -r requirements.txt", "Install dependencies"],
                ["playwright install chromium", "Install the test browser"],
                ["python -m src.pipeline.train_predict", "Train and evaluate"],
                ["python -m pytest -q", "Unit and integration tests"],
                ["python tests/verify_e2e_playwright.py", "Browser check and screenshots"],
                ["python -m api.app", "API on port 5000"],
                ["streamlit run ui/streamlit_app.py", "Workbench on port 8501"],
                ["python presentation/analyze_models.py", "Model-by-model comparison"],
                ["python presentation/capture_scenarios.py", "Scenario screenshots"],
                ["python presentation/build_presentation.py", "Rebuild this deck"]],
            0.6, 1.75, 12.1, [6, 6], size=14, row_h=0.45)

    for title, rows in (("A11. Abbreviations (1 of 2)", ABBREVIATIONS[:11]),
                        ("A12. Abbreviations (2 of 2)", ABBREVIATIONS[11:])):
        s = d.slide(title, "Short form, expansion and meaning in this platform")
        d.table(s, [["Term", "Stands for", "Meaning"], *rows], 0.6, 1.7, 12.1, [1.6, 3.6, 6.9], size=13, row_h=0.43)
    for title, subtitle, rows in (
            ("A13. Glossary: hotel demand", "Domain terms", DOMAIN[:8]),
            ("A14. Glossary: revenue and operations", "Domain terms", DOMAIN[8:]),
            ("A15. Glossary: forecasting and reconciliation", "Method terms", TECHNICAL)):
        s = d.slide(title, subtitle)
        d.table(s, [["Term", "High-level definition"], *rows], 0.6, 1.7, 12.1, [3, 9.1], size=14, row_h=0.55)


ABBREVIATIONS = [
    ["ADR", "Average Daily Rate", "Room revenue divided by room nights sold"],
    ["RN", "Room Nights", "One room occupied for one night"],
    ["RevPAR", "Revenue per Available Room", "Room revenue divided by capacity"],
    ["OTA", "Online Travel Agency", "Bookings through third-party sites"],
    ["OTB", "On The Books", "Bookings already held for a future date"],
    ["DOW", "Day Of Week", "Weekday effect on demand"],
    ["F&B", "Food and Beverage", "Restaurant and breakfast operations"],
    ["PMS", "Property Management System", "Hotel system of record for bookings"],
    ["EM", "Expectation-Maximization", "Iterative estimate of censored demand"],
    ["MinT", "Minimum Trace", "Reconciliation that minimises total error variance"],
    ["BU / TD", "Bottom-Up / Top-Down", "Simple reconciliation methods"],
    ["WAPE", "Weighted Absolute Percentage Error", "Total absolute error / total actual"],
    ["MAPE", "Mean Absolute Percentage Error", "Average of per-cell percentage errors"],
    ["RMSE", "Root Mean Squared Error", "Error that penalises large misses"],
    ["MAE", "Mean Absolute Error", "Average size of the error"],
    ["MLP", "Multi-Layer Perceptron", "The residual neural network"],
    ["GBM", "Gradient Boosting Machine", "XGBoost and LightGBM"],
    ["NNLS", "Non-Negative Least Squares", "Fits the blend weights"],
    ["GPU / CUDA", "Graphics Processing Unit / NVIDIA platform", "Hardware acceleration"],
    ["API", "Application Programming Interface", "The Flask REST service"],
]
DOMAIN = [
    ["Stay date", "The night the guest sleeps in the hotel."],
    ["Booking date", "The day the reservation is made."],
    ["Lead time", "Days between booking date and stay date."],
    ["Lead-time bucket", "A lead-time range: 0-7, 8-30, 31-90 or 90+ days."],
    ["Booking curve", "How rooms on the books build up as the stay date approaches."],
    ["Pickup / booking pace", "Bookings added after a point in time, and how fast they arrive versus usual."],
    ["Market segment", "Group of guests with similar behaviour: Transient, Corporate, Group, OTA."],
    ["Transient / Corporate / Group", "Individual guests / company-contracted travel / blocks of rooms for events."],
    ["Capacity", "Number of rooms available to sell (250 here)."],
    ["Sell-out / compression date", "A date where the hotel fills and further requests are turned away."],
    ["Constrained demand", "What was booked, limited by capacity."],
    ["Unconstrained demand", "What would have been booked with unlimited rooms."],
    ["Occupancy", "Rooms sold divided by capacity."],
    ["Revenue management", "Pricing and inventory decisions that maximise room revenue."],
    ["Staffing level", "Roster tier driven by forecast occupancy."],
    ["Price elasticity", "How strongly demand responds to a rate change."],
]
TECHNICAL = [
    ["Hierarchical forecasting", "Forecasting series that are nested sums of one another."],
    ["Coherence", "Every total equals the sum of its parts."],
    ["Reconciliation", "Adjusting independent forecasts so they become coherent."],
    ["Summing matrix S", "Matrix of 0s and 1s saying which cells add into each node."],
    ["Covariance W_h / shrinkage", "How forecast errors move together; shrinkage stabilises the estimate."],
    ["Rolling-origin validation", "Testing by forecasting repeatedly from successive past dates."],
    ["Tweedie / Huber loss", "Loss for non-negative counts / loss that resists outliers."],
    ["Data leakage", "Using information that would not be known when forecasting."],
]

if __name__ == "__main__":
    build()
