# Hospitality Demand & Revenue Forecasting Platform

One coherent forecast over `(stay date, market segment, booking lead time)`. Pricing reads it by segment and lead-time bucket, Operations reads it as a property total, and both add up. `Revenue = Room Nights × ADR` holds at every node.

All data is synthetic. The accuracy figures below describe this simulator, not a real hotel.

## Architecture

```mermaid
flowchart LR
  A[simulator.py<br/>capacity-censored booking curves] --> B[unconstraining.py<br/>EM]
  B --> C[engineering.py<br/>as-of-origin features]
  C --> D[XGBoost · LightGBM · PyTorch MLP]
  C --> R[XGBoost Huber ADR]
  D --> E[ensemble.py<br/>NNLS blend + out-of-fold residuals]
  E --> F[Ledoit-Wolf W_h]
  E --> G[MinT / Bottom-Up / Top-Down]
  F --> G
  G --> H[volume_rate.py<br/>Rev = RN × ADR]
  R --> H
  H --> I[Flask API + Swagger] --> J[Streamlit workbench]
```

## Hierarchy

```
Total_Property                                    level 0   1 node
├── Transient │ Corporate │ Group │ OTA           level 1   4 nodes
    └── 0-7d │ 8-30d │ 31-90d │ 90d+ (each)       level 2  16 nodes
```

`S` is 21 × 16 with entries in {0, 1}.

## Method

**What a bucket means.** The room nights *booked* in that lead window for a stay date, so buckets sum to final demand.

**On-the-books lock.** Standing at the forecast origin, a stay date `h` days ahead already holds all bookings with lead ≥ `h`. Only the *remaining pickup* is forecast and reconciled, over the buckets still open (`h` greater than the bucket's lower bound). Four horizon bands share an open set: 1-8, 9-31, 32-91 and 92-120 days. Final value = on-the-books + reconciled pickup.

**Unconstraining.** Per segment × bucket × weekday, demand is modelled as Normal(μ, σ). A bucket is censored when the house filled at a lead day reaching into it. The E-step uses `E[Y | Y > x] = μ + σ · φ(α)/(1 − Φ(α))`, `α = (x − μ)/σ`.

**Forecasting.** Room nights: XGBoost and LightGBM (Tweedie) plus a residual MLP that takes the horizon as input. Weights come from non-negative least squares on rolling-origin out-of-fold predictions. ADR: XGBoost with pseudo-Huber loss on the ratio to the recent same-weekday pickup ADR.

**MinT.** `ỹ = S (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ ŷ`, solved with `torch.linalg` in float64. `W` is estimated per band from out-of-fold residuals: Ledoit-Wolf on standardised residuals, then rescaled. Negative bottom values are clipped and re-aggregated.

**Volume-rate.** Bottom revenue = on-the-books revenue + reconciled pickup × forecast ADR. Revenue at all nodes = `S × bottom revenue`. ADR = revenue / room nights.

**Scenarios.** A shock changes the remaining pickup of the chosen cells, adds the same change to their ancestors, and re-reconciles. Competitor rate changes go through an assumed elasticity (`COMPETITOR_ELASTICITY = 0.8`), which is not learned. Because the shock is added consistently, MinT passes it up the chosen cells' own branch and leaves other segments unchanged.

## Measured results

Default run (1,460 days, seed 42), out of sample over test origins, scored against true unconstrained demand.

| Level (room nights, WAPE %) | Base | Bottom-Up | Top-Down | MinT |
|---|---|---|---|---|
| Property | 8.20 | 9.37 | 8.20 | **7.37** |
| Segment | 13.00 | 13.72 | 18.27 | **12.45** |
| Segment × Lead-Time | 18.96 | 18.96 | 23.79 | **18.25** |
| All nodes | 13.39 | 14.02 | 16.75 | **12.69** |

- MinT also had the lowest WAPE and RMSE (or tied) at every level on seeds 7 and 11.
- **MAPE is the exception:** on seed 42, MinT is slightly worse than Base for Segment × Lead-Time (23.73 vs 23.35) and All nodes (21.04 vs 20.90). Small cells dominate MAPE.
- Open booking cells, WAPE: ensemble 14.21, deep 14.37, XGBoost 14.97, LightGBM 15.06, additive pickup baseline 16.93, seasonal naive 25.20.
- EM unconstraining on censored cells: MAE against true demand fell from 7.87 to 4.44 rooms. A downward bias of about 1.7 rooms remains.
- Training took about 2 minutes on an RTX 3090.

## Setup and run (PowerShell)

```powershell
cd hospitality_forecasting_platform
pip install -r requirements.txt          # install a CUDA build of torch first for GPU
playwright install chromium

python -m src.pipeline.train_predict     # train (add --cpu or --fast if needed)
python -m pytest -q                      # unit and integration tests
python tests/verify_e2e_playwright.py    # browser end-to-end + screenshots

python -m api.app                        # terminal 1: http://127.0.0.1:5000/apidocs/
streamlit run ui/streamlit_app.py        # terminal 2: http://127.0.0.1:8501

.\run_all.ps1                            # or all of the above (bash: ./run_all.sh)
```

Ports and paths: `HFP_API_PORT`, `HFP_UI_PORT`, `HFP_API_URL`, `HFP_ARTIFACTS`.

## API (`/api/v1`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | GPU/CUDA status, artifact readiness, uptime |
| `POST /train` | `n_days`, `capacity`, `horizon_days`, `use_gpu`, `fast`. Returns 202 and runs in a subprocess |
| `GET /train/status` | Job state and log tail |
| `POST /forecast` | `method`, `start_date`, `end_date`: node-level RN, ADR, revenue, coherence audit |
| `POST /reconcile` | Reconcile your own base room nights at a given horizon |
| `POST /simulate-scenario` | `shocks: [{segment, bucket, demand_pct, competitor_rate_pct}]` |
| `GET /metrics` | MAPE, RMSE, WAPE by level and method |
| `GET /history`, `GET /diagnostics` | Demand history; residual correlation of `W_h` |

```bash
curl -X POST http://127.0.0.1:5000/api/v1/simulate-scenario -H "Content-Type: application/json" \
  -d '{"shocks":[{"segment":"Group","bucket":"31-90d","demand_pct":25}]}'
```

## GPU notes

- XGBoost, PyTorch and `torch.linalg` use CUDA when available and fall back to CPU.
- LightGBM is probed at start-up. The standard Windows pip wheel has no GPU support, so it runs on CPU here and prints a one-off `[LightGBM] [Fatal]` line during the probe. That line is expected.

## Limitations

- Synthetic data only. No cancellations, no-shows, overbooking or multi-night stays.
- Forecasts are of **unconstrained** demand; the overview caps rooms sold at capacity. Reconciliation itself does not enforce capacity.
- Point forecasts only, no prediction intervals.
- The forecast origin is the last day of history; retrain to move it.
- The API has no authentication and runs on Flask's development server, bound to localhost. Add both a WSGI server and auth before exposing it.
- Temporal (daily/weekly/monthly) reconciliation is not implemented.
