"""Start Flask and Streamlit, smoke-test the API and capture UI screenshots with Playwright."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from src.config import LOGS_DIR, SCREENSHOTS_DIR, ensure_dirs  # noqa: E402

API, UI = "http://127.0.0.1:5000", "http://127.0.0.1:8501"
TABS = [("Booking Curve Explorer", "01_booking_curve_explorer", 1),
        ("Revenue & ADR Simulator", "02_revenue_adr_simulator", 2),
        ("Benchmark Skill Matrix", "03_benchmark_skill_matrix", 3),
        ("Portfolio Reconciliation", "04_portfolio_reconciliation", 1),
        ("Unconstraining & Telemetry", "05_unconstraining_telemetry", 2)]


def is_up(url: str) -> bool:
    try:
        return requests.get(url, timeout=2).ok
    except requests.RequestException:
        return False


def wait_for(url: str, process: subprocess.Popen, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server for {url} exited with code {process.returncode}; see output/logs")
        if is_up(url):
            return
        time.sleep(1)
    raise TimeoutError(url)


def smoke_test() -> None:
    health = requests.get(f"{API}/api/v1/health", timeout=30).json()
    assert health["status"] == "ok", health
    print("health:", health["device"]["device_name"], len(health["loaded_artifacts"]), "artifacts")
    scenario = requests.get(f"{API}/api/v1/metadata", timeout=30).json()["scenarios"][0]
    payload = {k: v for k, v in scenario.items() if k != "name"}
    for model in ("ensemble", "tft", "nhits", "xgboost", "mult_pickup"):
        response = requests.post(f"{API}/api/v1/forecast/trajectory", json={**payload, "model_name": model},
                                 timeout=60)
        response.raise_for_status()
        body = response.json()
        assert body["trajectory"][-1]["lead_time"] == 0
        assert all(p["p10"] <= p["p50"] + 1e-3 and p["p50"] <= p["p90"] + 1e-3 for p in body["trajectory"])
        print(f"trajectory[{model}]: final={body['final_rooms']:.1f} revenue=${body['total_revenue']:,.0f}")
    for example in requests.get(f"{API}/api/v1/metadata", timeout=30).json()["flow_examples"]:
        payload = {k: v for k, v in example.items() if k != "name"}
        response = requests.post(f"{API}/api/v1/forecast/flow", json=payload, timeout=60)
        response.raise_for_status()
        assert response.json()["forecasts"], example
        print("flow:", example["name"], example["stay_date"])


def full_page_shot(page, name: str) -> None:
    """Streamlit scrolls inside its own container, so grow the viewport to the content height."""
    height = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": 1440, "height": max(900, min(int(height), 3200))})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(SCREENSHOTS_DIR / f"{name}.png"))
    page.set_viewport_size({"width": 1440, "height": 900})
    print("captured", name)


FLOW_SHOTS = [("1 · Data", "07_flow_1_data", 2), ("2 · Unconstraining", "08_flow_2_unconstraining", 2),
              ("3 · Features", "09_flow_3_features", 2), ("4 · Forecast", "10_flow_4_forecast", 2),
              ("5 · Revenue", "11_flow_5_revenue", 2), ("6 · Reconciliation", "12_flow_6_reconciliation", 2),
              ("7 · Overall", "13_flow_7_overall", 1)]


def settle(page, label: str, charts: int, errors: list) -> None:
    """Wait for the innermost visible tab to render its charts, and record any UI errors."""
    panel = page.locator('[role="tabpanel"]:visible').last
    expect(panel.locator(".js-plotly-plot").nth(charts - 1)).to_be_visible(timeout=120_000)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_be_hidden(timeout=120_000)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)
    failures = page.locator('[data-testid="stException"], [data-testid="stAlertContentError"]')
    if failures.count():
        errors.append(f"{label}: {failures.first.inner_text()[:300]}")


def capture() -> None:
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(UI, wait_until="networkidle")
        expect(page.get_by_role("tab").first).to_be_visible(timeout=120_000)
        page.get_by_role("tab", name="End-to-End Flow").click()
        for label, name, charts in FLOW_SHOTS:
            page.get_by_role("tab", name=label).click()
            settle(page, label, charts, errors)
            full_page_shot(page, name)
        for label, name, charts in TABS:
            page.get_by_role("tab", name=label).click()
            settle(page, label, charts, errors)
            full_page_shot(page, name)
        page.goto(f"{API}/apidocs/", wait_until="networkidle")
        expect(page.locator(".opblock").first).to_be_visible(timeout=60_000)
        page.screenshot(path=str(SCREENSHOTS_DIR / "06_flask_swagger_apidocs.png"), full_page=True)
        print("captured 06_flask_swagger_apidocs")
        browser.close()
    if errors:
        raise RuntimeError("UI errors: " + " | ".join(errors))


def main() -> None:
    ensure_dirs()
    for url in (f"{API}/api/v1/health", f"{UI}/_stcore/health"):
        if is_up(url):
            raise SystemExit(f"{url} is already in use; stop that server first.")
    env = {**os.environ, "API_URL": API, "PYTHONPATH": str(ROOT)}
    processes, files = [], []

    def start(name, command):
        handle = open(LOGS_DIR / f"{name}_server.log", "w", encoding="utf-8")
        files.append(handle)
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        processes.append(process)
        return process

    try:
        api = start("flask", [sys.executable, "src/api/flask_app.py"])
        wait_for(f"{API}/api/v1/health", api)
        ui = start("streamlit", [sys.executable, "-m", "streamlit", "run", "src/app/streamlit_app.py",
                                 "--server.port", "8501", "--server.address", "127.0.0.1",
                                 "--server.headless", "true", "--client.toolbarMode", "minimal", "--browser.gatherUsageStats", "false"])
        wait_for(f"{UI}/_stcore/health", ui)
        smoke_test()
        capture()
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
        for handle in files:
            handle.close()
        print("servers stopped")


if __name__ == "__main__":
    main()
