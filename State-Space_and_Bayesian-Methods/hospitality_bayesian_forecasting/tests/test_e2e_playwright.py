"""End-to-end: boot Flask and Streamlit, drive all six tabs, save screenshots.

Run with `pytest tests/test_e2e_playwright.py` after `playwright install chromium`.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "outputs" / "screenshots"
TIMEOUT_MS = 900_000


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, process: subprocess.Popen, log: Path, seconds: int = 180) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if process.poll() is not None:
            raise AssertionError(f"process exited early:\n{log.read_text(errors='replace')[-3000:]}")
        try:
            if requests.get(url, timeout=3).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise AssertionError(f"timed out waiting for {url}")


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    work = tmp_path_factory.mktemp("e2e")
    api_port, ui_port = free_port(), free_port()
    env = {**os.environ, "HBF_ARTIFACTS": str(work / "artifacts"),
           "HBF_API_URL": f"http://127.0.0.1:{api_port}", "PYTHONUNBUFFERED": "1"}
    commands = {
        "api": [sys.executable, "-m", "src.api.app", "--port", str(api_port)],
        "ui": [sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
               "--server.headless", "true", "--server.port", str(ui_port),
               "--server.address", "127.0.0.1", "--server.fileWatcherType", "none"],
    }
    health = {"api": f"http://127.0.0.1:{api_port}/api/health",
              "ui": f"http://127.0.0.1:{ui_port}/_stcore/health"}
    processes, handles = [], []
    try:
        for name, command in commands.items():
            log = work / f"{name}.log"
            handle = log.open("w")
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                       stderr=subprocess.STDOUT)
            processes.append(process)
            handles.append(handle)
            wait_for(health[name], process, log)
        yield {"api": f"http://127.0.0.1:{api_port}", "ui": f"http://127.0.0.1:{ui_port}",
               "logs": [work / "api.log", work / "ui.log"]}
    finally:
        for process in processes:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
        for handle in handles:
            handle.close()


def settle(page) -> None:
    """Wait until Streamlit has stopped running and charts have drawn."""
    page.wait_for_timeout(800)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]') "
        "&& !document.querySelector('[data-testid=\"stSpinner\"]')", timeout=TIMEOUT_MS)
    page.wait_for_timeout(1200)


def check(page) -> None:
    assert page.locator('[data-testid="stException"]').count() == 0, "traceback in the UI"
    alerts = page.locator('[data-testid="stAlertContentError"]')
    assert alerts.count() == 0, alerts.all_inner_texts()
    assert "Traceback (most recent call last)" not in page.inner_text("body")


def shoot(page, name: str) -> None:
    height = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": 1440, "height": min(max(int(height), 900), 6000)})
    page.wait_for_timeout(1000)
    page.screenshot(path=str(SHOTS / f"{name}.png"))
    page.set_viewport_size({"width": 1440, "height": 900})


def open_tab(page, label: str) -> None:
    page.get_by_role("tab", name=label).click()
    settle(page)


def press(page, label: str, expect_text: str) -> None:
    page.get_by_role("button", name=label).click()
    page.get_by_text(expect_text).first.wait_for(timeout=TIMEOUT_MS)
    settle(page)
    check(page)


def test_full_workflow(servers):
    SHOTS.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(str(e)))

        page.goto(servers["ui"])
        page.get_by_role("tab", name="1. Data & Breaks").wait_for(timeout=TIMEOUT_MS)
        settle(page)

        press(page, "Generate data", "Generated")
        page.get_by_text("Structural break timeline").first.wait_for()
        shoot(page, "01_data")

        open_tab(page, "2. Training & Diagnostics")
        press(page, "Train models", "Training complete.")
        page.get_by_text("WAPE (property)").wait_for()
        shoot(page, "02_training")

        open_tab(page, "3. Nightly Kalman")
        press(page, "Ingest tonight's snapshot", "Filter update (ms)")
        shoot(page, "03_kalman")

        open_tab(page, "4. Forecast Fan Charts")
        press(page, "Run forecast", "Property room nights P50")
        shoot(page, "04_forecast")

        open_tab(page, "5. Overbooking & Scenarios")
        press(page, "Calculate overbooking", "Recommended buffer (rooms)")
        press(page, "Simulate scenario", "Change in revenue")
        shoot(page, "05_scenarios")

        open_tab(page, "6. End-to-End Flow")
        press(page, "Run end-to-end flow", "Example A: Peak date")
        stages = ["1 Data", "2 Kalman", "3 Bayesian", "4 Blend", "5 Reconcile", "6 Revenue",
                  "7 Overbooking", "8 Nightly", "9 What-if", "Overall metrics"]
        for number, stage in enumerate(stages, start=1):
            open_tab(page, stage)
            check(page)
            slug = stage.split(" ", 1)[1].lower().replace("-", "") if stage[0].isdigit() else "overall"
            shoot(page, f"07_flow_{number:02d}_{slug}")
        flow = requests.get(servers["api"] + "/api/flow", timeout=600).json()
        (SHOTS.parent / "flow_metrics.json").write_text(json.dumps(
            flow, indent=1), encoding="utf-8")

        page.goto(servers["api"] + "/apidocs/")
        page.get_by_text("/api/forecast").first.wait_for(timeout=60_000)
        page.screenshot(path=str(SHOTS / "06_swagger.png"), full_page=True)
        browser.close()

    assert not console_errors, console_errors
    health = requests.get(servers["api"] + "/api/health", timeout=30).json()
    assert health["data_ready"] and health["model_ready"], health
    for log in servers["logs"]:
        assert "Traceback" not in log.read_text(errors="replace"), log.read_text(errors="replace")[-3000:]
