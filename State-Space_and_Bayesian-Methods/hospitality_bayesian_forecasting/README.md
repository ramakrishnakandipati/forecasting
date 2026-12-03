# Hospitality State Space & Bayesian Demand Forecasting

Forecasts room nights and revenue by stay date, market segment and booking lead time, on synthetic
booking-pace data.

- **Kalman filter / smoother** (JAX): one series per stay date, segment and channel (arrivals,
  cancellations), with a nightly update that needs no refit.
- **Hierarchical Negative Binomial model** (NumPyro, SVI or NUTS): pooled segment and lead-time
  effects, break effects, ADR and revenue.
- **Blend**: Kalman weighted up inside 14 days, Bayesian beyond; totals are summed per draw.
- **Flask API** with Swagger, a **6-tab Streamlit UI**, and pytest + Playwright tests.
- An [end-to-end flow](#end-to-end-flow-two-worked-examples) with two worked examples and metrics at every stage.

**Presentation:** [end-to-end deck](presentation/State_Space_Bayesian_Forecasting_E2E.pptx) and
[high-level flow](presentation/END_TO_END_FLOW.md).

## Setup

Python 3.12. Native Windows has **no CUDA build of JAX**, so it runs on CPU there. For the GPU use
Linux or WSL2.

```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install -r requirements-gpu.txt   # Linux / WSL2 with an NVIDIA GPU only
playwright install chromium           # for the browser test
```

The tested WSL2 environment (`conda create -n hbf python=3.12`) was installed **without PyTorch**.
PyTorch is used only to report hardware status, and the app treats it as optional. Installing the
`torch` pin next to `jax[cuda12]` on Linux was not tested, so remove that line there if the CUDA
libraries conflict.

```bash
# 2. Run the API (Swagger UI at http://127.0.0.1:5000/apidocs)
python -m src.api.app

# 3. Launch the UI (starts an embedded API if none is running)
streamlit run src/ui/streamlit_app.py

# 4. Run the tests
pytest tests/
pytest tests/test_pipeline.py         # without the browser
```

Run commands from this folder. `HBF_CONFIG` selects another settings file, `HBF_ARTIFACTS` the
output folder and `HBF_API_URL` the API the UI calls.

## Layout

| Path | Contents |
|---|---|
| `config/settings.yaml` | Data, model, blend, backtest and cost settings |
| `src/data/generator.py` | Synthetic booking pace with breaks, sparsity and latent truth |
| `src/models/` | Kalman filter, Bayesian model, blending |
| `src/pipeline/orchestrator.py` | Training, backtest, nightly step, forecasts, artifacts |
| `src/api/app.py`, `src/ui/streamlit_app.py` | REST API and dashboard |
| `src/utils/` | Hardware detection, metrics, settings, single compute thread |

## API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Service, GPU and model status |
| `POST /api/data/generate` | New dataset (discards the trained model) |
| `GET /api/data/summary` | Booking curves, pickup heatmap, break timeline |
| `POST /api/train` | `mode`: `svi` or `nuts`; NUTS runs as a job by default |
| `GET /api/train/<job_id>` | Job status |
| `GET /api/model/diagnostics` | Posterior summaries, curves, backtest metrics |
| `POST /api/kalman/nightly-update` | Ingest the next booking date |
| `GET /api/kalman/trace` | Filtered and smoothed path of one series |
| `GET /api/flow` | Two worked examples with per-stage metrics |
| `POST /api/forecast` | Quantiles (P10-P90), ADR, overbooking buffer, displacement |
| `POST /api/simulate-break` | Renovation, citywide event or competitor what-if |

```bash
curl -X POST localhost:5000/api/data/generate -H "Content-Type: application/json" -d "{}"
curl -X POST localhost:5000/api/train -H "Content-Type: application/json" -d '{"mode":"svi"}'
curl -X POST localhost:5000/api/forecast -H "Content-Type: application/json" -d '{"segment":"OTA"}'
```

## Method

**Data.** 365 stay dates (275 historical by default), leads 0-120, five segments. `Group` arrives in
occasional blocks. Bookings stop at 115% of capacity and those cells are flagged as censored.

**Kalman.** The observation is `log1p(daily count)` minus a baseline pooled by segment, weekday and
lead. State: level, damped trend, lead velocity, weekday effect (weakly identified within one stay
date, so tightly constrained). Updates use the Joseph form. Forecasts are
`pooled mean count x exp(state deviation)` with gamma-Poisson noise.

**Bayesian.** About 16 lead buckets. Arrivals and cancellations are `NegativeBinomial2` with log
links; cancellation exposure is rooms on books. Rooms on books are simulated forward bucket by
bucket, so no future information enters a forecast.

**Aggregation.** Quantiles come from summed draws. Segment P90s do not add up to the property P90.

**Overbooking.** The buffer minimises expected walk plus empty-room cost using posterior show rates,
and is capped at what demand could plausibly fill.

## End-to-end flow: two worked examples

Tab **6. End-to-End Flow** (and `GET /api/flow`) traces two past stay dates through every stage.
Each is refitted at its own forecast origin, so it uses only what was known then. The dates are
chosen from demand alone, never from forecast errors.

| | Example A: peak date | Example B: typical date |
|---|---|---|
| Rule (last 60 completed dates) | Highest final demand | Median final demand |
| Stay date | 2026-10-28 | 2026-10-04 |
| Forecast made | 2026-10-21 (7 days ahead) | 2026-09-04 (30 days ahead) |

```mermaid
flowchart LR
  S1[1 Data] --> S2[2 Kalman] --> S4[4 Blend]
  S1 --> S3[3 Bayesian] --> S4
  S4 --> S5[5 Reconcile] --> S6[6 Revenue] --> S7[7 Overbooking]
  S2 --> S8[8 Nightly update]
  S3 --> S9[9 What-if]
```

Numbers below come from the Windows CPU run (seed 42, SVI) saved in `outputs/flow_metrics.json`.
Another backend can differ slightly.

### Stage 1: Data

| Metric | A | B |
|---|---|---|
| Final rooms (actual) / capacity | 319 / 300 | 225 / 300 |
| On the books at origin | 235 | 62 |
| Net pickup to come (arrivals / cancels) | 84 (95 / 11) | 163 (186 / 23) |
| Zero-booking daily snapshots | 77% | 78% |
| Active breaks | Citywide event, competitor | Competitor |

![Data stage](outputs/screenshots/07_flow_01_data.png)

### Stage 2: Kalman filter

| Metric | A | B |
|---|---|---|
| Property P50 (P10-P90) | 328.5 (308-351) | 213.0 (182-248) |
| Error (rooms) | +9.5 | -12.0 |
| Segment WAPE / CRPS | 5.0% / 2.27 | 13.3% / 4.24 |

![Kalman stage](outputs/screenshots/07_flow_02_kalman.png)

### Stage 3: Bayesian model

| Metric | A | B |
|---|---|---|
| Property P50 (P10-P90) | 334.0 (314-355) | 201.0 (177-228) |
| Error (rooms) | +15.0 | -24.0 |
| Segment WAPE / CRPS | 4.2% / 2.09 | 18.2% / 5.61 |
| Learned event / renovation multiplier | 1.39 / 0.77 | 1.34 / 0.75 |

The generator's true multipliers are 1.50 and 0.78, so the event effect is under-estimated.

![Bayesian stage](outputs/screenshots/07_flow_03_bayesian.png)

### Stage 4: Blend

| Property rooms (absolute error) | A (actual 319) | B (actual 225) |
|---|---|---|
| Kalman only | 328.5 (9.5) | 213.0 (12.0) |
| Bayesian only | 334.0 (15.0) | 201.0 (24.0) |
| **Blend** | 330.0 (11.0) | 210.8 (14.2) |
| Additive pickup baseline | 310.4 (**8.6**) | 203.9 (21.1) |
| Average Kalman weight | 97% | 50% |
| Segment WAPE: blend / baseline | 5.3% / 4.9% | 14.9% / 14.6% |

On A the simple baseline beats the model. On B the blend beats the baseline at property level but
not by segment WAPE.

![Blend stage](outputs/screenshots/07_flow_04_blend.png)

### Stage 5: Reconciliation

| Metric | A | B |
|---|---|---|
| Property mean = sum of segment means | 329.45 | 210.92 |
| P50: from summed draws / sum of segment P50s | 330.0 / 328.1 | 210.8 / 207.3 |
| P90: from summed draws / sum of segment P90s | 349.0 / 367.1 | 237.3 / 261.5 |

Adding segment P90s would overstate the property P90 by 18 and 24 rooms.

![Reconciliation stage](outputs/screenshots/07_flow_05_reconcile.png)

### Stage 6: Revenue

| Metric | A | B |
|---|---|---|
| Revenue P50 / actual | $83,202 / $80,583 | $39,691 / $42,438 |
| Error | +3.2% | -6.5% |
| P10-P90 | $78,286-88,400 | $34,440-44,966 |
| ADR forecast / actual | $252.87 / $252.61 | $188.18 / $188.61 |
| CRPS | $1,644 | $1,710 |

![Revenue stage](outputs/screenshots/07_flow_06_revenue.png)

### Stage 7: Overbooking

| Metric | A | B |
|---|---|---|
| Recommended buffer (rooms) | 6 | 0 |
| P(demand > capacity) / did it happen | 96.5% / yes | 0.0% / no |
| Walk probability at that buffer | 33% | 0% |
| Show rate forecast / actual | 97.4% / 96.7% | 93.1% / 90.7% |
| Rooms displaced by a 20-room group | 19.8 | 0.0 |

![Overbooking stage](outputs/screenshots/07_flow_07_overbooking.png)

### Stage 8: Nightly update

| Metric | A | B |
|---|---|---|
| Net rooms booked the next day | +20 | +3 |
| Kalman expected rooms: before to after | 329.4 to 343.3 | 213.4 to 215.8 |
| Absolute error: before to after | 10.4 to **24.3** (worse) | 11.6 to 9.2 |

One strong booking day on A pushed the filter further from the final result.

![Nightly stage](outputs/screenshots/07_flow_08_nightly.png)

### Stage 9: What-if (citywide event off / on)

| Metric | A | B |
|---|---|---|
| Rooms P50 | 304 / 334 | 201 / 250 |
| Revenue P50 | $72,399 / $84,341 | $37,772 / $57,701 |
| P(over capacity) | 59% / 98% | 0% / 4% |

A really had an event and B did not.

![What-if stage](outputs/screenshots/07_flow_09_whatif.png)

### Overall metrics

Two dates are illustrations. Judge accuracy on the rolling-origin backtest (origins 2026-10-01 and
2026-10-31, 30-day horizon):

| Level | WAPE | Baseline WAPE | MAE | CRPS | Pinball P10 / P50 / P90 | 80% / 90% coverage |
|---|---|---|---|---|---|---|
| Segment x date | 10.8% | 11.0% | 4.86 | 3.46 | 1.03 / 2.43 / 1.07 | 80% / 92% |
| Property x date | 5.9% | 6.9% | 13.30 | 9.44 | 3.34 / 6.65 / 2.94 | 82% / 90% |

| Segment | WAPE | Baseline WAPE | CRPS |
|---|---|---|---|
| Transient_BAR | 9.5% | 10.3% | 4.67 |
| OTA | 12.9% | 12.3% | 5.09 |
| Corporate | 15.8% | 16.6% | 5.02 |
| Group | 2.9% | 2.9% | 0.55 |
| Loyalty_Member | 9.1% | 8.8% | 1.99 |

![Overall metrics](outputs/screenshots/07_flow_10_overall.png)

## Measured results

Default settings, seed 42, RTX 3090 under WSL2, SVI. Rolling-origin backtest: two origins, 30-day
horizon, compared with additive pickup (rooms on books plus average past pickup).

| Level | WAPE | Baseline WAPE | CRPS | 80% coverage | 90% coverage |
|---|---|---|---|---|---|
| Segment x date | 10.9% | 11.0% | 3.48 | 79% | 92% |
| Property x date | 5.9% | 6.9% | 9.46 | 82% | 90% |

- The gain over the baseline is clear at property level and negligible at segment level. `OTA`
  (13.0% vs 12.3%) and `Loyalty_Member` (9.2% vs 8.8%) are slightly **worse** than the baseline.
- On the same two origins the Bayesian model alone had slightly lower WAPE than the blend
  (about 0.102-0.106 against 0.105-0.111). The Kalman filter earns its place through fast nightly
  reaction, not through backtest accuracy. Tune `blend.lead_cutoff` before relying on it.
- This is two origins of one synthetic dataset. It says nothing about accuracy on a real property.

**NUTS** (500 warm-up + 500 samples, 2 chains, GPU): 382 s, 0 divergences, max R-hat 1.006,
minimum effective sample size 203 (hyperparameters). Measured before the GPU autotuner was disabled.

**GPU vs CPU** (same WSL2 machine):

| Step | GPU | CPU |
|---|---|---|
| Bayesian SVI fit | 27.7 s | 27.6 s |
| SVI training including backtest | 77.3 s | 84.6 s |
| 30-day forecast | 0.91 s | 7.9 s |
| Nightly Kalman update (steady state) | 6.2 ms | 3.6 ms |

At this size the GPU helps forecasting (about 9x) but not SVI or the small nightly update. NUTS was
not timed on CPU.

## GPU notes

- `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set on import so the API and UI can share the card.
- XLA's Triton GEMM and GPU autotuner are disabled (`src/__init__.py`). On the RTX 3090 some matrix
  kernels gave errors near 1e-4 in the batched float32 Kalman filter, against about 1e-8 otherwise,
  and which kernel ran varied between processes.
- All compute runs on one thread. During a NUTS job, other compute requests wait; health and job
  status still respond.
- The first call of each kind includes JIT compilation.

## Limitations

- Synthetic data only. One year of stay dates cannot identify annual seasonality or holidays.
- Break effects are associations. The scenario simulator is not a causal estimate, and uses the
  Bayesian model only.
- A competitor entry is a single step in time, so it is confounded with any other change after it.
- Forecasts are unconstrained demand and can exceed capacity. Censored cells are left out of the
  arrival likelihood rather than modelled.
- SVI with a mean-field guide can understate posterior uncertainty.
- The nightly update changes the Kalman filter and rooms on books; it does not refit the posterior.
- With real `records`, any open stay date and segment you omit counts as no activity.
- The API has no authentication and binds to localhost. Add both before exposing it.

## Screenshots

Written by the browser test to `outputs/screenshots/` (the included set was captured on Windows CPU).

| | |
|---|---|
| ![Data](outputs/screenshots/01_data.png) | ![Training](outputs/screenshots/02_training.png) |
| ![Kalman](outputs/screenshots/03_kalman.png) | ![Forecast](outputs/screenshots/04_forecast.png) |
| ![Scenarios](outputs/screenshots/05_scenarios.png) | ![Swagger](outputs/screenshots/06_swagger.png) |
