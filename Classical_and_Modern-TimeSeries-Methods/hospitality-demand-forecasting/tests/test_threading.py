"""Regression: serving from short-lived threads (as Streamlit does) must not crash the process."""
import subprocess
import sys
import textwrap

import pytest

from src.config import MODELS_DIR, ROOT

SCRIPT = textwrap.dedent("""
    import threading
    from src.api import schemas
    from src.api.inference import InferenceService

    service = InferenceService()
    scenario = service.metadata()["scenarios"][0]
    request = schemas.TrajectoryRequest(**{k: v for k, v in scenario.items() if k != "name"})
    done = []
    for _ in range(4):
        thread = threading.Thread(target=lambda: done.append(service.trajectory(request)))
        thread.start()
        thread.join()
    assert len(done) == 4
""")


@pytest.mark.skipif(not (MODELS_DIR / "suite_meta.json").exists(), reason="run scripts/run_pipeline.py first")
def test_short_lived_threads_do_not_crash():
    result = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
