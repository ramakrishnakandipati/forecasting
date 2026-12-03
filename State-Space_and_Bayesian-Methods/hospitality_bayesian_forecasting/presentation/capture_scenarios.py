"""Drive the Streamlit app through business scenarios; save screenshots and numbers.

    python presentation/capture_scenarios.py     # needs: playwright install chromium

Writes assets/scenario_<n>_inputs.png, scenario_<n>_result.png and scenarios.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from playwright.sync_api import Page, sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"
sys.path.insert(0, str(ROOT / "tests"))

from test_e2e_playwright import settle, wait_for  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def panel(page: Page):
    return page.locator('[role="tabpanel"]:visible').first


def open_tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    settle(page)


def form(page: Page, index: int = 0):
    return panel(page).locator('[data-testid="stForm"]').nth(index)


def fill(page: Page, scope, label: str, value: str) -> None:
    box = scope.get_by_label(label, exact=True).first
    box.click()
    box.press("Control+a")
    box.type(value)
    box.press("Tab")
    page.wait_for_timeout(300)


def fill_date(page: Page, scope, label: str, value: dt.date) -> None:
    """The date field has separate year, month and day segments: type each, then verify."""
    parts = scope.locator('[data-testid="stDateInput"]', has_text=label).get_by_role("spinbutton")
    for index, text in enumerate((f"{value.year}", f"{value.month:02d}", f"{value.day:02d}")):
        parts.nth(index).click()
        page.keyboard.press("Escape")  # close the picker that opens on click
        parts.nth(index).focus()
        page.keyboard.type(text)
    page.keyboard.press("Tab")
    page.keyboard.press("Escape")
    page.wait_for_timeout(500)
    shown = [int(parts.nth(i).inner_text()) for i in range(3)]
    assert shown == [value.year, value.month, value.day], f"{label} shows {shown}, wanted {value}"


def choose(page: Page, scope, label: str, option: str) -> None:
    scope.locator('[data-testid="stSelectbox"]', has_text=label).locator("input").click()
    page.get_by_role("option", name=option, exact=True).click()
    page.wait_for_timeout(300)


def clip(page: Page, first, last, path: Path) -> None:
    """Screenshot the page region from the top of `first` to the bottom of `last`."""
    a, b = first.bounding_box(), last.bounding_box()
    page.screenshot(path=str(path), clip={
        "x": a["x"] - 8, "y": a["y"] - 8, "width": a["width"] + 16,
        "height": b["y"] + b["height"] - a["y"] + 16})


def run(page: Page, number: int, scope, button: str, ready: str, first, last) -> None:
    scope.screenshot(path=str(ASSETS / f"scenario_{number}_inputs.png"))
    scope.get_by_role("button", name=button).click()
    page.get_by_text(ready).first.wait_for(timeout=600_000)
    settle(page)
    assert page.locator('[data-testid="stException"]').count() == 0
    assert page.locator('[data-testid="stAlertContentError"]').count() == 0
    clip(page, first(), last(), ASSETS / f"scenario_{number}_result.png")


def metrics_row(page: Page):
    return panel(page).locator('[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])').first


def chart(page: Page, index: int):
    return panel(page).locator('[data-testid="stPlotlyChart"]').nth(index)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp())
    api_port, ui_port = free_port(), free_port()
    api = f"http://127.0.0.1:{api_port}"
    env = {**os.environ, "HBF_ARTIFACTS": str(work / "artifacts"), "HBF_API_URL": api}
    commands = [
        ([sys.executable, "-m", "src.api.app", "--port", str(api_port)], f"{api}/api/health"),
        ([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.headless",
          "true", "--server.port", str(ui_port), "--server.address", "127.0.0.1",
          "--server.fileWatcherType", "none"], f"http://127.0.0.1:{ui_port}/_stcore/health"),
    ]
    processes = []
    try:
        for index, (command, health) in enumerate(commands):
            log = work / f"{index}.log"
            processes.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=log.open("w"),
                                              stderr=subprocess.STDOUT))
            wait_for(health, processes[-1], log)
        requests.post(f"{api}/api/data/generate", json={}, timeout=600).raise_for_status()
        requests.post(f"{api}/api/train", json={"backtest": False}, timeout=1800).raise_for_status()

        as_of = dt.date.fromisoformat(requests.get(f"{api}/api/health").json()["as_of_date"])
        first_day = as_of + dt.timedelta(days=1)
        outlook = requests.post(f"{api}/api/forecast", json={
            "start_date": str(first_day), "end_date": str(first_day + dt.timedelta(days=59))},
            timeout=600).json()
        peak = max(outlook["property"], key=lambda r: r["room_nights"]["p50"])["stay_date"]
        quiet_start = first_day + dt.timedelta(days=40)
        numbers: list[dict] = []

        def record(number: int, **values) -> None:
            numbers.append({"number": number, **values})

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 3600})
            page.goto(f"http://127.0.0.1:{ui_port}")
            page.get_by_role("tab", name="1. Data & Breaks").wait_for(timeout=600_000)
            settle(page)

            # 1: the outlook
            open_tab(page, "4. Forecast Fan Charts")
            run(page, 1, form(page), "Run forecast", "Property room nights P50",
                lambda: metrics_row(page), lambda: chart(page, 0))
            total = outlook["window_total"]
            record(1, window=[str(first_day), str(first_day + dt.timedelta(days=59))], total=total,
                   peak=next(r for r in outlook["property"] if r["stay_date"] == peak))

            # 2: overbooking on the peak date
            open_tab(page, "5. Overbooking & Scenarios")
            scope = form(page, 0)
            fill_date(page, scope, "Stay date", dt.date.fromisoformat(peak))
            run(page, 2, scope, "Calculate overbooking", "Recommended buffer (rooms)",
                lambda: metrics_row(page), lambda: chart(page, 0))
            over = requests.post(f"{api}/api/forecast", json={
                "start_date": peak, "end_date": peak, "group_size": 30}, timeout=600).json()
            record(2, stay_date=peak, item=over["property"][0])

            # 3 and 4: structural break what-ifs
            for number, kind, days in ((3, "citywide_event", 3), (4, "renovation", 30)):
                scope = form(page, 1)
                choose(page, scope, "Break", kind)
                fill_date(page, scope, "Break start", quiet_start)
                fill(page, scope, "Duration (days)", str(days))
                result = requests.post(f"{api}/api/simulate-break", json={
                    "break_type": kind, "start_date": str(quiet_start), "duration_days": days},
                    timeout=600).json()
                scope.screenshot(path=str(ASSETS / f"scenario_{number}_inputs.png"))
                scope.get_by_role("button", name="Simulate scenario").click()
                page.wait_for_timeout(3000)
                settle(page)
                assert page.locator('[data-testid="stAlertContentError"]').count() == 0
                row = panel(page).locator(
                    '[data-testid="stHorizontalBlock"]:has-text("Change in room nights")').last
                clip(page, row, chart(page, 2), ASSETS / f"scenario_{number}_result.png")
                record(number, kind=kind, start=str(quiet_start), days=days, impact=result["impact"])

            # 5: tonight's pickup spikes (last, because it advances the as-of date)
            open_tab(page, "3. Nightly Kalman")
            run(page, 5, form(page), "Ingest tonight's snapshot", "Filter update (ms)",
                lambda: metrics_row(page), lambda: chart(page, 1))
            movers = panel(page).locator('[data-testid="stDataFrame"]').first
            movers.screenshot(path=str(ASSETS / "scenario_5_movers.png"))
            browser.close()

        # The UI already ingested one night; a second API call reports comparable figures.
        night = requests.post(f"{api}/api/kalman/nightly-update",
                              json={"shock_multiplier": 3.0}, timeout=600).json()
        record(5, update_ms=night["update_ms"], series=night["series_updated"])
        (ASSETS / "scenarios.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
        print("captured", len(numbers), "scenarios; peak", peak)
    finally:
        for process in processes:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
