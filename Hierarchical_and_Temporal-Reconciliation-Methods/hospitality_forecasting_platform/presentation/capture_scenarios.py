"""Drive the What-If Simulator through four business scenarios; save screenshots and numbers.

    python presentation/capture_scenarios.py   -> presentation/assets/scenario_*.png, scenarios.json
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import requests  # noqa: E402
from PIL import Image  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402
from verify_e2e_playwright import free_port, wait_for  # noqa: E402

ASSETS = HERE / "assets"
SCENARIOS = [
    {"title": "A conference announces: Group pickup +25%", "segment": "Group", "bucket": "All",
     "demand_pct": 25, "competitor_rate_pct": 0},
    {"title": "A competitor cuts rates by 10%", "segment": "All", "bucket": "All",
     "demand_pct": 0, "competitor_rate_pct": -10},
    {"title": "Last-minute leisure softens: Transient 0-7d -30%", "segment": "Transient", "bucket": "0-7d",
     "demand_pct": -30, "competitor_rate_pct": 0},
    {"title": "Too late to act: Group 90d+ +25% on next month", "segment": "Group", "bucket": "90d+",
     "demand_pct": 25, "competitor_rate_pct": 0},
]
WINDOW = {"start_date": None, "end_date": None}


def choose(page, label, value):
    page.get_by_role("tabpanel").get_by_label(label).first.click()
    page.get_by_role("option", name=value, exact=True).click()
    page.wait_for_timeout(600)


def slide_to(page, index, target):
    slider = page.get_by_role("slider").filter(visible=True).nth(index)
    current = int(slider.input_value())
    steps = round((target - current) / 5)
    slider.focus()
    for _ in range(abs(steps)):
        slider.press("ArrowRight" if steps > 0 else "ArrowLeft")
    expect(slider).to_have_value(str(target))
    page.wait_for_timeout(800)


def capture(page, number, scenario):
    choose(page, "Shock segment", scenario["segment"])
    choose(page, "Shock lead-time bucket", scenario["bucket"])
    slide_to(page, 0, scenario["demand_pct"])
    slide_to(page, 1, scenario["competitor_rate_pct"])
    page.get_by_role("button", name="Run scenario").click()
    expected = (f"{scenario['segment']} · {scenario['bucket']}: demand {scenario['demand_pct']:+d}%, "
                f"competitor rate {scenario['competitor_rate_pct']:+d}%")
    heading = page.get_by_role("heading").filter(has_text=expected)
    expect(heading).to_be_visible(timeout=60000)
    page.wait_for_timeout(2500)
    full = ASSETS / "_full.png"
    page.screenshot(path=str(full))
    chart = page.locator('[data-testid="stPlotlyChart"]').filter(visible=True).last.bounding_box()
    top = page.get_by_text("Shock segment").filter(visible=True).first.bounding_box()["y"] - 12
    head = heading.bounding_box()
    with Image.open(full) as image:
        # Two crops: the controls the user set, and the resulting impact.
        image.crop((360, int(top), 1440, int(head["y"]) - 8)).save(ASSETS / f"scenario_{number}_inputs.png")
        image.crop((360, int(head["y"]) - 8, 1440, int(chart["y"] + chart["height"]) + 8)).save(
            ASSETS / f"scenario_{number}_result.png")
    full.unlink()


def main():
    ASSETS.mkdir(exist_ok=True)
    api_port, ui_port = free_port(), free_port()
    api, ui = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{ui_port}"
    env = {**os.environ, "HFP_API_PORT": str(api_port), "HFP_API_URL": api, "HFP_UI_PORT": str(ui_port)}
    logs = Path(tempfile.mkdtemp(prefix="hfp_scen_"))
    servers = []
    try:
        for name, command in (("api", [sys.executable, "-m", "api.app"]),
                              ("ui", [sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py",
                                      "--server.port", str(ui_port), "--server.address", "127.0.0.1",
                                      "--server.headless", "true", "--browser.gatherUsageStats", "false"])):
            log = open(logs / f"{name}.log", "w")
            servers.append((subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                             stderr=subprocess.STDOUT), log))
        wait_for(f"{api}/api/v1/health", servers[0][0])
        wait_for(f"{ui}/_stcore/health", servers[1][0])

        meta = requests.get(f"{api}/api/v1/health", timeout=30).json()["model"]
        records = requests.post(f"{api}/api/v1/forecast", json={}, timeout=60).json()
        dates = [p["date"] for p in records["property"]]
        WINDOW.update(start_date=dates[0], end_date=dates[-1])
        results = {"window": WINDOW, "origin": meta["forecast_origin"], "scenarios": []}
        for scenario in SCENARIOS:
            shock = {k: scenario[k] for k in ("segment", "bucket", "demand_pct", "competitor_rate_pct")}
            body = requests.post(f"{api}/api/v1/simulate-scenario",
                                 json={"shocks": [shock], **WINDOW, "method": "mint"}, timeout=60).json()
            total = next(n for n in body["nodes"] if n["node"] == "Total_Property")
            occupancy = [sum(p["occupancy"] for p in body[k]) / len(body[k])
                         for k in ("property_before", "property_after")]
            results["scenarios"].append({
                **scenario, "total": total, "affected_open_cells": body["affected_open_cells"],
                "warning": body["warning"], "coherent": body["audit"]["coherent"],
                "occupancy_before": occupancy[0], "occupancy_after": occupancy[1],
                "segments": [n for n in body["nodes"] if n["level"] == "Segment"]})

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1500, "height": 1800})
            page.goto(ui)
            page.get_by_role("tab", name="What-If Simulator").click(timeout=60000)
            expect(page.get_by_text("Inject a shock").first).to_be_visible(timeout=60000)
            for number, scenario in enumerate(SCENARIOS, 1):
                capture(page, number, scenario)
                print(f"captured scenario {number}: {scenario['title']}")
            browser.close()
        (ASSETS / "scenarios.json").write_text(json.dumps(results, indent=2))
    finally:
        for process, log in servers:
            process.terminate()
            process.wait(timeout=20)
            log.close()


if __name__ == "__main__":
    main()
