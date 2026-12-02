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

## End-to-end flow: two worked examples

The **End-to-End Flow** tab traces two out-of-sample dates through every stage. Both are scored against true unconstrained demand, using models that never saw them. They are chosen from demand alone, never from forecast errors:

| | Example A: compression date | Example B: typical date |
|---|---|---|
| Rule | Sells out after the forecast origin; most demand | Does not sell out; median demand |
| Stay date | 2026-07-31 | 2026-08-28 |
| Forecast made | 2026-07-24 (7 days ahead) | 2026-07-14 (45 days ahead) |

```mermaid
flowchart LR
  S1[1 Data] --> S2[2 Unconstraining] --> S3[3 Features] --> S4[4 Base forecast] --> S5[5 Reconciliation] --> S6[6 Revenue] --> S7[7 Operations]
```

### Stage 1: Data

| Metric | A | B |
|---|---|---|
| True demand / booked / turned away | 327 / 250 / 77 | 220 / 220 / 0 |
| On the books at origin | 224 | 52 |
| Pickup still to come | 103 | 168 |
| Sold out | 4 days before arrival | No |

![Data stage](outputs/screenshots/06_flow_1_data.png)

### Stage 2: Unconstraining

| Metric | A | B |
|---|---|---|
| Censored cells (of 16) | 4 | 0 |
| Property total: booked → EM (true) | 250 → 291.1 (327) | 220 → 220 (220) |
| Cell MAE: booked → EM | 4.81 → 2.39 | 0 → 0 |

EM halves the error on A but still falls short of true demand. B is left unchanged.

![Unconstraining stage](outputs/screenshots/07_flow_2_unconstraining.png)

### Stage 3: Features

| Metric | A | B |
|---|---|---|
| Open booking cells (of 16) | 4 | 12 |
| Pace vs. usual | 1.12× | 0.71× |
| Capacity already sold | 90% | 21% |
| Additive-pickup baseline WAPE | 12.69% | 18.96% |

![Features stage](outputs/screenshots/08_flow_3_features.png)

### Stage 4: Base forecast

WAPE over open nodes, with the property forecast in brackets.

| Model | A (true 327) | B (true 220) |
|---|---|---|
| XGBoost | 11.29% (299.0) | 15.35% (238.2) |
| LightGBM | 11.44% (300.8) | 14.41% (236.5) |
| Deep MLP | **8.66%** (306.2) | 12.04% (216.2) |
| Ensemble | 9.50% (304.1) | **11.29%** (223.4) |
| Additive pickup | 12.69% (296.2) | 18.96% (245.6) |
| Seasonal naive | 22.11% (280.1) | 48.89% (317.9) |

![Forecast stage](outputs/screenshots/09_flow_4_forecast.png)

### Stage 5: Reconciliation

WAPE over all 21 nodes; gap = property forecast minus sum of the 16 cells.

| Method | A WAPE | A gap | B WAPE | B gap |
|---|---|---|---|---|
| Base | 7.40% | 0.02 | 10.90% | 11.61 |
| Bottom-Up | 7.73% | 0 | 13.37% | 0 |
| Top-Down | 7.60% | 0 | 12.11% | 0 |
| MinT | 8.14% | 0 | 11.64% | 0 |

**On both dates the incoherent base forecast is more accurate than MinT.** MinT removes the gap, and its accuracy gain is an average over many forecasts (see overall metrics), not a promise for any single date.

![Reconciliation stage](outputs/screenshots/10_flow_5_reconciliation.png)

### Stage 6: Revenue

| Metric (property) | A: MinT / true | B: MinT / true |
|---|---|---|
| Room nights | 302.5 / 327 | 225.8 / 220 |
| ADR | $257.80 / $263.60 | $237.54 / $222.55 |
| Revenue | $77,994 / $86,196 | $53,633 / $48,961 |
| Revenue WAPE (21 nodes), Base → MinT | 9.10% → 9.93% | 14.31% → 14.95% |
| Revenue aggregation gap, Base → MinT | $582 → $0 | $3,661 → $0 |

`Revenue − RN × ADR` is zero to rounding for every method.

![Revenue stage](outputs/screenshots/11_flow_6_revenue.png)

### Stage 7: Operations

| Metric | A | B |
|---|---|---|
| Occupancy: MinT / actual | 100% / 100% | 90% / 88% |
| Staffing level: MinT / actual | Peak / Peak | Peak / High |
| Staffing level: Base | Peak | High |

B sits on the 90% threshold, so a 2-point error changes the roster. Base gets it right and MinT does not.

![Operations stage](outputs/screenshots/12_flow_7_operations.png)

### Overall metrics

1,440 forecasts from 12 out-of-sample origins, stay dates 2026-04-06 to 2026-11-21.

| Stage | Metric | Result |
|---|---|---|
| Unconstraining | MAE on 1,416 censored cells | booked 7.87 → EM 4.44 |
| Forecast | WAPE, open cells | ensemble 14.21%, additive pickup 16.93%, seasonal naive 25.20% |
| Reconciliation | WAPE, all nodes | Base 13.39%, **MinT 12.69%** |
| Reconciliation | RMSE, all nodes | Base 8.84, **MinT 8.24** |
| Revenue | WAPE, all nodes | Base 14.76%, **MinT 14.19%** |
| Revenue | Property ADR MAPE | **Base 2.40%**, MinT 3.12% |
| Operations | Occupancy MAE (points) | Base 3.51, **MinT 3.19** |
| Operations | Correct staffing level | Base 81.0%, **MinT 82.9%** |

MinT is not ahead everywhere: property ADR is better from the direct base model, and segment revenue RMSE is slightly worse (2,904 vs 2,868).

![Overall metrics](outputs/screenshots/13_flow_8_overall.png)

## Workbench screenshots

| Tab | Screenshot |
|---|---|
| Property overview | [01_property_overview.png](outputs/screenshots/01_property_overview.png) |
| Pricing matrix | [02_pricing_matrix.png](outputs/screenshots/02_pricing_matrix.png) |
| Reconciliation audit | [03_reconciliation_audit.png](outputs/screenshots/03_reconciliation_audit.png) |
| What-if simulator | [04_scenario.png](outputs/screenshots/04_scenario.png) |
| Model and GPU | [05_model_gpu.png](outputs/screenshots/05_model_gpu.png) |
| Swagger UI | [00_swagger.png](outputs/screenshots/00_swagger.png) |

The numbers above come from the default run (seed 42). After retraining with other settings, the tab updates itself but this text does not.

## Presentation and documentation

- [End-to-end flow overview](presentation/END_TO_END_FLOW.md): one-page high-level documentation
- [Slide deck](presentation/Hierarchical_Forecasting_E2E.pptx): flow, model comparison, metrics, scenarios, glossary

Rebuild after retraining (the deck needs the app screenshots from the Playwright run):

```powershell
python presentation/analyze_models.py
python presentation/capture_scenarios.py
python presentation/build_presentation.py
```

## Setup and run (PowerShell)

```powershell
cd hospitality_forecasting_platform
pip install -r requirements.txt          # install a CUDA build of torch first for GPU
playwright install chromium

python -m src.pipeline.train_predict     # train (add --cpu or --fast if needed)
python -m pytest -q                      # unit and integration tests
python tests/verify_e2e_playwright.py    # browser end-to-end, saves outputs/screenshots/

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
| `GET /flow` | The two worked examples and overall metrics |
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
