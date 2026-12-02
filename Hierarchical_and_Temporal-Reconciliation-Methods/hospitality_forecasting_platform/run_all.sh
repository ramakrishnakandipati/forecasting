#!/usr/bin/env bash
# Train, verify, then serve the API and the workbench.  Usage: ./run_all.sh [--skip-tests]
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export HFP_API_PORT="${HFP_API_PORT:-5000}" HFP_UI_PORT="${HFP_UI_PORT:-8501}"

"$PY" -m src.pipeline.train_predict
if [[ "${1:-}" != "--skip-tests" ]]; then
  "$PY" -m pytest -q
  "$PY" tests/verify_e2e_playwright.py
fi

"$PY" -m api.app &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT
echo "API     http://127.0.0.1:$HFP_API_PORT/apidocs/"
echo "UI      http://127.0.0.1:$HFP_UI_PORT"
"$PY" -m streamlit run ui/streamlit_app.py --server.port "$HFP_UI_PORT" --server.address 127.0.0.1
