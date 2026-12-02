"""End-to-end check: start API and UI, drive every tab and flow stage, check Swagger, save screenshots.

Run:  python tests/verify_e2e_playwright.py     (trains first if there are no artifacts)
"""
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import settings  # noqa: E402

TABS = [("Property Overview", "01_property_overview", "Staffing alerts"),
        ("Pricing Matrix", "02_pricing_matrix", "Totals over the selected stay dates"),
        ("Reconciliation Audit", "03_reconciliation_audit", "forecast is coherent"),
        ("What-If Simulator", "04_scenario", "Inject a shock"),
        ("Model & GPU", "05_model_gpu", "Out-of-sample accuracy")]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, process, seconds: int = 90):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}")
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"{url} did not come up")


def shoot(page, name: str):
    """Screenshot the whole tab: grow the viewport to the height of Streamlit's scroll area."""
    page.wait_for_timeout(2000)
    height = page.evaluate(
        "() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": 1500, "height": min(max(height, 900), 4000)})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(settings.SCREENSHOT_DIR / f"{name}.png"))
    page.set_viewport_size({"width": 1500, "height": 900})


FLOW_STAGES = [("1 · Data", "06_flow_1_data", "Pickup to come"),
               ("2 · Unconstraining", "07_flow_2_unconstraining", "Censored cells"),
               ("3 · Features", "08_flow_3_features", "Pace vs. usual"),
               ("4 · Base forecast", "09_flow_4_forecast", "Ensemble forecast"),
               ("5 · Reconciliation", "10_flow_5_reconciliation", "Lowest WAPE on this date"),
               ("6 · Revenue", "11_flow_6_revenue", "MinT room nights"),
               ("7 · Operations", "12_flow_7_operations", "Actual occupancy"),
               ("Overall metrics", "13_flow_8_overall", "Operations stage")]


def capture_flow(page):
    """Open every stage of the flow tab; stages 1-7 must show both examples."""
    page.get_by_role("tab", name="End-to-End Flow").click()
    for label, name, marker in FLOW_STAGES:
        page.get_by_role("tab", name=label).click()
        expect(page.get_by_text(marker).filter(visible=True).first).to_be_visible(timeout=60000)
        if label != "Overall metrics":
            for key in ("A", "B"):
                heading = page.get_by_role("heading", name=re.compile(f"Example {key}:"))
                expect(heading.filter(visible=True).first).to_be_visible()
        shoot(page, name)
        assert page.locator('[data-testid="stException"]').count() == 0, f"exception on {label}"
        print(f"flow stage OK: {label}")


def main() -> int:
    settings.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if not (settings.ARTIFACT_DIR / "flow.json").exists():
        subprocess.run([sys.executable, "-m", "src.pipeline.train_predict"], cwd=ROOT, check=True)

    api_port, ui_port = free_port(), free_port()
    api, ui = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{ui_port}"
    env = {**os.environ, "HFP_API_PORT": str(api_port), "HFP_API_URL": api, "HFP_UI_PORT": str(ui_port)}
    logs = Path(tempfile.mkdtemp(prefix="hfp_e2e_"))
    servers = []
    try:
        for name, command in (
                ("api", [sys.executable, "-m", "api.app"]),
                ("ui", [sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py",
                        "--server.port", str(ui_port), "--server.address", "127.0.0.1",
                        "--server.headless", "true", "--browser.gatherUsageStats", "false"])):
            log = open(logs / f"{name}.log", "w")
            servers.append((subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                             stderr=subprocess.STDOUT), log))
        wait_for(f"{api}/api/v1/health", servers[0][0])
        wait_for(f"{ui}/_stcore/health", servers[1][0])

        health = requests.get(f"{api}/api/v1/health", timeout=10).json()
        assert health["artifacts_ready"], health
        print("health OK:", health["gpu"]["device_name"])
        for path in ("/apidocs/", "/apispec_1.json"):
            code = requests.get(api + path, timeout=10).status_code
            assert code == 200, f"{path} returned {code}"
            print(f"{path} -> 200")
        forecast = requests.post(f"{api}/api/v1/forecast", json={"method": "mint"}, timeout=60)
        assert forecast.status_code == 200 and forecast.json()["audit"]["reconciled"]["coherent"]
        print("forecast -> 200, coherent")

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1500, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            page.goto(f"{api}/apidocs/")
            expect(page.get_by_text("/api/v1/simulate-scenario").first).to_be_visible(timeout=30000)
            page.screenshot(path=str(settings.SCREENSHOT_DIR / "00_swagger.png"), full_page=True)

            page.goto(ui)
            expect(page.get_by_role("tab", name="Property Overview")).to_be_visible(timeout=60000)
            for label, name, marker in TABS:
                page.get_by_role("tab", name=label).click()
                panel = page.get_by_role("tabpanel")
                expect(panel.get_by_text(re.compile(marker)).first).to_be_visible(timeout=60000)
                if label == "What-If Simulator":
                    page.get_by_role("button", name="Run scenario").click()
                    expect(panel.get_by_text("Property room nights")).to_be_visible(timeout=60000)
                shoot(page, name)
                assert page.locator('[data-testid="stException"]').count() == 0, f"exception on {label}"
                print(f"tab OK: {label}")
            capture_flow(page)
            assert not errors, errors
            browser.close()
        print(f"screenshots saved to {settings.SCREENSHOT_DIR}")
        return 0
    except Exception:
        print(f"server logs: {logs}")
        raise
    finally:
        for process, log in servers:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
            log.close()


if __name__ == "__main__":
    sys.exit(main())
