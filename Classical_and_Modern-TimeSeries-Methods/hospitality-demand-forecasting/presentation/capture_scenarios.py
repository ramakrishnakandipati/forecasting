"""Capture the booking-curve screen and API numbers for every pre-loaded scenario."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import requests  # noqa: E402
from capture_screenshots import API, UI, is_up, settle, wait_for  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

ASSETS = HERE / "assets"


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    for url in (f"{API}/api/v1/health", f"{UI}/_stcore/health"):
        if is_up(url):
            raise SystemExit(f"{url} is already in use; stop that server first.")
    env = {**os.environ, "API_URL": API, "PYTHONPATH": str(ROOT)}
    quiet = {"cwd": ROOT, "env": env, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    processes = []
    try:
        processes.append(subprocess.Popen([sys.executable, "src/api/flask_app.py"], **quiet))
        wait_for(f"{API}/api/v1/health", processes[-1])
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "src/app/streamlit_app.py", "--server.port", "8501",
             "--server.address", "127.0.0.1", "--server.headless", "true", "--client.toolbarMode", "minimal",
             "--browser.gatherUsageStats", "false"], **quiet))
        wait_for(f"{UI}/_stcore/health", processes[-1])
        scenarios = requests.get(f"{API}/api/v1/metadata", timeout=60).json()["scenarios"]
        results, errors = [], []
        with sync_playwright() as pw:
            page = pw.chromium.launch().new_page(viewport={"width": 1440, "height": 1250})
            page.goto(UI, wait_until="networkidle")
            expect(page.get_by_role("tab").first).to_be_visible(timeout=120_000)
            page.get_by_role("tab", name="Booking Curve Explorer").click()
            for i, scenario in enumerate(scenarios, 1):
                page.locator('[data-testid="stSidebar"]').get_by_text(scenario["name"]).click()
                page.wait_for_timeout(3000)
                settle(page, scenario["name"], 1, errors)
                page.screenshot(path=str(ASSETS / f"scenario_{i}.png"))
                payload = {k: v for k, v in scenario.items() if k != "name"}
                body = requests.post(f"{API}/api/v1/forecast/trajectory", json=payload, timeout=60).json()
                results.append({**scenario, **{k: body[k] for k in (
                    "data_status", "capacity", "current_otb_rooms", "unconstrained_demand_p50", "mult_pickup_final",
                    "fourier_final", "actual_final", "sold_out_lead", "marginal_adr", "total_revenue",
                    "property_occupancy_pct")}, "p10": body["trajectory"][-1]["p10"],
                    "p90": body["trajectory"][-1]["p90"]})
                print("captured scenario", i, scenario["name"])
        if errors:
            raise RuntimeError(" | ".join(errors))
        (ASSETS / "scenarios.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait(timeout=20)


if __name__ == "__main__":
    main()
