# Hospitality State Space & Bayesian Demand Forecasting

Forecasts room nights and revenue by stay date, market segment and booking lead time, on synthetic
booking-pace data.

- **Kalman filter / smoother** (JAX): one series per stay date, segment and channel (arrivals,
  cancellations), with a nightly update that needs no refit.
- **Hierarchical Negative Binomial model** (NumPyro, SVI or NUTS): pooled segment and lead-time
  effects, break effects, ADR and revenue.
- **Blend**: Kalman weighted up inside 14 days, Bayesian beyond; totals are summed per draw.
- **Flask API** with Swagger, a **5-tab Streamlit UI**, and pytest + Playwright tests.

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

## Measured results

Default settings, seed 42, RTX 3090 under WSL2, SVI. Rolling-origin backtest: two origins, 30-day
horizon, compared with additive pickup (rooms on books plus average past pickup).

| Level | WAPE | Baseline WAPE | CRPS | 80% coverage | 90% coverage |
|---|---|---|---|---|---|
| Segment x date | 10.8% | 11.0% | 3.47 | 79% | 92% |
| Property x date | 5.9% | 6.9% | 9.46 | 82% | 90% |

- The gain over the baseline is clear at property level and negligible at segment level. `OTA`
  (12.9% vs 12.3%) and `Loyalty_Member` (9.1% vs 8.8%) are slightly **worse** than the baseline.
- On the same two origins the Bayesian model alone had slightly lower WAPE than the blend
  (about 0.102-0.106 against 0.105-0.111). The Kalman filter earns its place through fast nightly
  reaction, not through backtest accuracy. Tune `blend.lead_cutoff` before relying on it.
- This is two origins of one synthetic dataset. It says nothing about accuracy on a real property.

**NUTS** (500 warm-up + 500 samples, 2 chains, GPU): 382 s, 0 divergences, max R-hat 1.006,
minimum effective sample size 203 (hyperparameters).

**GPU vs CPU** (same WSL2 machine):

| Step | GPU | CPU |
|---|---|---|
| Bayesian SVI fit | 28.3 s | 27.6 s |
| SVI training including backtest | 80.6 s | 84.6 s |
| 30-day forecast | 0.69 s | 7.9 s |
| Nightly Kalman update (steady state) | 7.0 ms | 3.6 ms |

At this size the GPU helps forecasting (about 11x) but not SVI or the small nightly update. NUTS was
not timed on CPU.

## GPU notes

- `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set on import so the API and UI can share the card.
- XLA's Triton GEMM is disabled (`src/__init__.py`): on the RTX 3090 it gave errors near 1e-4 in the
  batched float32 Kalman filter, against about 1e-8 without it.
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
