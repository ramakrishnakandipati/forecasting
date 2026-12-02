# Hospitality Demand Forecasting

GPU-accelerated forecasting of **room nights** and **room revenue** over the `(stay_date, days_to_arrival)` surface, by property and market segment, with a Flask REST API and a Streamlit revenue-management workbench.

**All data is synthetic.** The results show that the pipeline works and how the methods compare on a known generator. They are not evidence of accuracy on a real hotel.

## Executive summary

- 3 properties × 4 market segments × 730 stay dates × lead times 0–90.
- Tiers: classical pickup, Fourier ridge baseline, N-HiTS, a compact TFT, XGBoost and LightGBM, a blended ensemble, and Bottom-Up / MinT reconciliation.
- Rolling-origin backtest with no future information: each fold trains only on stay dates completed before its earliest forecast date.
- In the recorded run the learned models clearly beat multiplicative pickup at 90 to 30 days. At 14 and 7 days the gap is small.
- **Additive pickup is a much stronger benchmark than multiplicative pickup at long leads.** Skill Score is defined against multiplicative pickup, so it flatters every model there. Compare with the `additive_pickup` row too.
- P10–P90 intervals cover less than the nominal 80% for most models. Treat them as somewhat narrow.

## Quick start

Requires Python 3.11+, and an NVIDIA GPU for acceleration (the code falls back to CPU). Install a CUDA build of PyTorch first.

```bash
make setup        # pip install -e ".[test]" and Playwright Chromium
make all          # pipeline, tests, screenshots, README results
make api          # http://127.0.0.1:5000/apidocs
make app          # http://127.0.0.1:8501   (second terminal)
```

Without `make`:

```bash
python -m pip install -e ".[test]"
python -m playwright install chromium
python scripts/run_pipeline.py            # add --quick for a short smoke run
python -m pytest -q
python scripts/capture_screenshots.py     # needs ports 5000 and 8501 free
python scripts/update_readme.py
python src/api/flask_app.py
python -m streamlit run src/app/streamlit_app.py
```

Run the pipeline before the API, UI or API tests: model files and the generated panel are not committed. Set `API_URL` to point the UI at another API address.

## GPU architecture and hardware use

| Component | Device and technique |
|---|---|
| N-HiTS, TFT | CUDA, bf16 (or fp16) autocast, pinned-memory `DataLoader`. The training tensors live on the GPU. |
| XGBoost pickup and ADR | `device="cuda"`, `tree_method="hist"` |
| LightGBM | Tries `device_type="gpu"`; the standard Windows pip wheel has no GPU learner, so it falls back to CPU histograms and logs the reason |
| Fourier ridge, MinT, EM | Batched float64 `torch.linalg` / tensor operations on CUDA |
| Data generation, features | NumPy on CPU |

The device name, VRAM and CUDA version are written to `output/logs/training_metrics.jsonl`. This workload is small, so it does not saturate a large GPU.

The deep models are written directly in PyTorch rather than with NeuralForecast. NeuralForecast fixes the horizon at training time; here one model must forecast from any cutoff `t` down to 0. The TFT is a compact version (variable selection, LSTM, causal self-attention, gated residual blocks), not the full published architecture.

## Method

Let $B_{s,t}$ be rooms on the books for stay date $s$ at $t$ days before arrival, and $\mathcal{C}$ the 8 most recent same-weekday stay dates completed before the forecast date.

**Additive pickup**

$$\hat B_{s,0} = B_{s,t} + \frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}\left(B_{c,0}-B_{c,t}\right)$$

**Multiplicative (chain-ladder) pickup**

$$\hat B_{s,0} = B_{s,t}\cdot\frac{\sum_{c\in\mathcal C} B_{c,0}}{\sum_{c\in\mathcal C} B_{c,t}}$$

It falls back to additive when comparables had nothing on the books, and the factor is capped at 25.

**EM unconstraining.** Demand per (property, segment, weekday) is $Y\sim\mathcal N(\mu,\sigma^2)$. On a sold-out date only $Y\ge x$ is known. With $a=(x-\mu)/\sigma$ and $h(a)=\phi(a)/(1-\Phi(a))$:

$$E[Y\mid Y>x]=\mu+\sigma h(a),\qquad E[Y^2\mid Y>x]=\mu^2+\sigma^2+\sigma(x+\mu)h(a)$$

The M-step sets $\mu$ to the mean of the completed values and $\sigma^2$ to the mean completed second moment minus $\mu^2$. Censored dates get $\max(x, E[Y\mid Y>x])$.

**Coupled revenue**

$$\hat R_{s,0} = R_{s,t} + (\hat B_{s,0}-B_{s,t})\times\widehat{\text{ADR}}_{s,t\to0}$$

Here $\hat B_{s,0}$ is limited to the rooms the property can still sell, while the booking-curve forecast itself is of unconstrained demand. The ADR model predicts the ratio of pickup ADR to published BAR.

**Metrics.** $\text{WMAPE}=\sum|\hat y-y|/\sum y$. Bias (reported as MPE) is the aggregate $\sum(\hat y-y)/\sum y$, which stays stable when single actuals are small. Skill $=1-\text{WMAPE}_{model}/\text{WMAPE}_{mult}$. Pinball loss is averaged over q10, q50 and q90.

**Intervals and ensemble.** N-HiTS, TFT and XGBoost predict quantiles directly. Point models get empirical residual quantiles from a validation window. Ensemble weights are inverse squared validation WMAPE per lead time, never fitted on test dates.

**Reconciliation.** MinT computes $\tilde y = S(S^\top W^{-1}S)^{-1}S^\top W^{-1}\hat y$ with a shrinkage covariance $W$ from validation residuals, then clips negative segment values and re-aggregates.

## System

```mermaid
flowchart LR
  G[Synthetic PMS<br/>generator] --> P[(panel.npz)]
  P --> E[EM unconstraining]
  E --> F[Pace features and<br/>comparable curves]
  F --> M1[Classical pickup]
  F --> M2[Fourier ridge]
  F --> M3[N-HiTS / TFT]
  F --> M4[XGBoost / LightGBM<br/>and marginal ADR]
  M1 & M2 & M3 & M4 --> B[Rolling-origin backtest]
  M1 & M2 & M3 & M4 --> S[(output/models)]
  M1 & M2 & M3 & M4 --> R[MinT / Bottom-Up]
  B --> O[(output/metrics)]
```

```mermaid
sequenceDiagram
  participant U as User
  participant UI as Streamlit
  participant API as Flask API
  participant SVC as InferenceService
  participant GPU as Models (CUDA)
  U->>UI: pick scenario or move slider
  UI->>API: POST /api/v1/forecast/trajectory
  API->>API: Pydantic validation
  API->>SVC: trajectory(request)
  SVC->>GPU: forecast all segments of the property
  GPU-->>SVC: quantile trajectories and ADR
  SVC-->>API: validated response
  API-->>UI: JSON (latency logged to flask_api.jsonl)
  UI-->>U: fan chart and KPIs
  Note over UI,SVC: If the API is unreachable, Streamlit calls InferenceService in-process
```

## REST API

| Method and path | Purpose |
|---|---|
| `GET /api/v1/health` | Status, GPU, VRAM, loaded artifacts, version |
| `GET /api/v1/metadata` | Properties, segments, capacities, date range, sample scenarios |
| `POST /api/v1/forecast/trajectory` | Remaining curve with P10/P50/P90, benchmarks, marginal ADR, revenue |
| `POST /api/v1/forecast/flow` | Stage-by-stage trace of one stay date with metrics |
| `POST /api/v1/forecast/batch` | Up to 31 stay dates with reconciliation |
| `GET /api/v1/benchmarks` | Backtest metrics |

`model_name` is one of `ensemble`, `tft`, `nhits`, `xgboost`, `mult_pickup`. Invalid fields return 422; requests that cannot be served (unknown property, date out of range) return 400.

```bash
curl -X POST http://127.0.0.1:5000/api/v1/forecast/trajectory -H "Content-Type: application/json" \
  -d '{"property_id":"PROP_URBAN_CONV","market_segment":"Transient_BAR","stay_date":"2026-11-18","current_lead_time":30}'
```

The request carries only the current position, so the server reads the earlier booking curve from the stored panel and applies your OTB, revenue, BAR and event overrides to it. The API has no authentication and binds to localhost; add both authentication and TLS before exposing it.

## Benchmark results

<!-- RESULTS:START -->

Run: NVIDIA GeForce RTX 3090, CUDA 13.2, bf16-mixed, PyTorch 2.15.0+cu132. 3 folds × 60 stay dates. Full pipeline 152 s. LightGBM device: cpu.

### Overall (all lead times)

| model | WMAPE | Bias | Skill | Pinball | P10–P90 coverage | WMAPE vs observed |
|---|---|---|---|---|---|---|
| additive_pickup | 0.128 | -0.032 | +0.289 | 3.22 | 66% | 0.120 |
| mult_pickup | 0.179 | -0.055 | +0.000 | 4.06 | 71% | 0.176 |
| fourier | 0.163 | -0.009 | +0.090 | 3.67 | 71% | 0.173 |
| nhits | 0.105 | -0.018 | +0.415 | 2.36 | 75% | 0.106 |
| tft | 0.112 | -0.017 | +0.377 | 2.55 | 75% | 0.112 |
| xgboost | 0.111 | -0.019 | +0.383 | 2.58 | 69% | 0.110 |
| lightgbm | 0.112 | -0.022 | +0.376 | 2.60 | 70% | 0.110 |
| ensemble | 0.107 | -0.022 | +0.403 | 2.43 | 76% | 0.106 |

Scored against true unconstrained demand, except the last column (capacity-censored actuals).

### WMAPE by lead time

| model | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| additive_pickup | 0.209 | 0.170 | 0.116 | 0.079 | 0.065 |
| mult_pickup | 0.324 | 0.244 | 0.184 | 0.080 | 0.065 |
| fourier | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 |
| nhits | 0.159 | 0.134 | 0.099 | 0.074 | 0.059 |
| tft | 0.166 | 0.143 | 0.107 | 0.077 | 0.065 |
| xgboost | 0.171 | 0.144 | 0.105 | 0.075 | 0.059 |
| lightgbm | 0.173 | 0.146 | 0.106 | 0.075 | 0.059 |
| ensemble | 0.163 | 0.137 | 0.101 | 0.073 | 0.061 |

### Pickup Skill Score by lead time

| model | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| additive_pickup | +0.355 | +0.305 | +0.371 | +0.013 | -0.001 |
| mult_pickup | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| fourier | +0.496 | +0.332 | +0.113 | -1.040 | -1.525 |
| nhits | +0.510 | +0.451 | +0.461 | +0.075 | +0.088 |
| tft | +0.487 | +0.415 | +0.420 | +0.032 | -0.006 |
| xgboost | +0.471 | +0.412 | +0.431 | +0.065 | +0.084 |
| lightgbm | +0.466 | +0.401 | +0.422 | +0.057 | +0.093 |
| ensemble | +0.496 | +0.440 | +0.449 | +0.083 | +0.058 |

### Forecast Bias by lead time

| model | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| additive_pickup | -0.061 | -0.035 | -0.020 | -0.018 | -0.024 |
| mult_pickup | -0.049 | -0.100 | -0.085 | -0.018 | -0.025 |
| fourier | -0.009 | -0.009 | -0.009 | -0.009 | -0.009 |
| nhits | -0.020 | -0.022 | -0.021 | -0.014 | -0.013 |
| tft | -0.018 | -0.012 | -0.014 | -0.020 | -0.024 |
| xgboost | -0.029 | -0.019 | -0.017 | -0.014 | -0.015 |
| lightgbm | -0.037 | -0.022 | -0.019 | -0.015 | -0.014 |
| ensemble | -0.025 | -0.026 | -0.023 | -0.016 | -0.019 |

### Pinball loss by lead time (room nights)

| model | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| additive_pickup | 5.57 | 4.21 | 2.69 | 1.92 | 1.73 |
| mult_pickup | 7.54 | 5.17 | 3.91 | 1.95 | 1.74 |
| fourier | 3.67 | 3.67 | 3.67 | 3.67 | 3.67 |
| nhits | 3.49 | 2.94 | 2.20 | 1.71 | 1.47 |
| tft | 3.67 | 3.16 | 2.39 | 1.82 | 1.71 |
| xgboost | 3.90 | 3.27 | 2.42 | 1.79 | 1.51 |
| lightgbm | 3.92 | 3.31 | 2.45 | 1.80 | 1.49 |
| ensemble | 3.61 | 3.00 | 2.25 | 1.72 | 1.57 |

### Pickup Skill Score by market segment (mean over leads)

| model | Corporate_Neg | Group | OTA_Discount | Transient_BAR |
|---|---|---|---|---|
| additive_pickup | +0.136 | +0.076 | +0.076 | +0.139 |
| mult_pickup | +0.000 | +0.000 | +0.000 | +0.000 |
| fourier | +0.069 | -2.117 | -1.573 | -0.154 |
| nhits | +0.270 | +0.139 | +0.170 | +0.273 |
| tft | +0.241 | +0.064 | +0.119 | +0.208 |
| xgboost | +0.246 | +0.112 | +0.132 | +0.243 |
| lightgbm | +0.229 | +0.107 | +0.132 | +0.244 |
| ensemble | +0.261 | +0.133 | +0.163 | +0.251 |

### Room revenue WMAPE (against observed revenue)

| model | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| additive_pickup | 0.238 | 0.186 | 0.099 | 0.052 | 0.028 |
| mult_pickup | 0.331 | 0.263 | 0.147 | 0.052 | 0.028 |
| fourier | 0.205 | 0.188 | 0.160 | 0.135 | 0.127 |
| nhits | 0.194 | 0.153 | 0.088 | 0.050 | 0.029 |
| tft | 0.208 | 0.165 | 0.095 | 0.051 | 0.029 |
| xgboost | 0.207 | 0.163 | 0.091 | 0.049 | 0.028 |
| lightgbm | 0.207 | 0.163 | 0.091 | 0.050 | 0.029 |
| ensemble | 0.199 | 0.155 | 0.089 | 0.048 | 0.028 |

### Reconciliation WMAPE (ensemble base)

**Portfolio level**

| method | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| base | 0.067 | 0.067 | 0.067 | 0.067 | 0.067 |
| bottom_up | 0.067 | 0.056 | 0.038 | 0.030 | 0.028 |
| mint | 0.067 | 0.055 | 0.039 | 0.030 | 0.028 |

**Property level**

| method | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| base | 0.111 | 0.111 | 0.111 | 0.111 | 0.111 |
| bottom_up | 0.109 | 0.086 | 0.059 | 0.045 | 0.038 |
| mint | 0.108 | 0.088 | 0.061 | 0.046 | 0.039 |

**Segment level**

| method | t=90 | t=60 | t=30 | t=14 | t=7 |
|---|---|---|---|---|---|
| base | 0.163 | 0.137 | 0.101 | 0.073 | 0.061 |
| bottom_up | 0.163 | 0.137 | 0.101 | 0.073 | 0.061 |
| mint | 0.165 | 0.138 | 0.103 | 0.074 | 0.061 |

`base` is the independent Fourier forecast at portfolio and property level, and the ensemble at segment level.

### EM unconstraining

| censored series-dates | sell-out share of property-dates | WMAPE censored | WMAPE after EM |
|---|---|---|---|
| 740 | 16.3% | 22.3% | 12.5% |

<!-- RESULTS:END -->

## End-to-end flow

The **End-to-End Flow** tab takes two stay dates through every stage side by side:

- **Example A:** a sold-out compression date (urban property, `Transient_BAR`, cutoff t=30).
- **Example B:** a date that did not sell out (airport property, `Corporate_Neg`, cutoff t=14).

| Stage | What it shows | Metrics at this stage |
|---|---|---|
| 1 · Data | Observed booking curve | Rooms sold, occupancy, sell-out lead |
| 2 · Unconstraining | Observed, EM and true demand | Error before and after EM, for the date and the series |
| 3 · Features | Model inputs and 8 comparable dates | XGBoost gain importance |
| 4 · Forecast | Every model's out-of-sample P10/P50/P90 | Date error; segment WMAPE, bias, skill, pinball, coverage |
| 5 · Revenue | OTB revenue + pickup × marginal ADR | Date revenue error; backtest revenue WMAPE and bias |
| 6 · Reconciliation | Base, Bottom-Up, MinT and truth | Date error; backtest WMAPE by level |
| 7 · Overall | All models and both examples together | WMAPE, bias, skill, pinball, coverage, revenue WMAPE |

Stage 4 uses backtest forecasts, so those errors are out of sample. Stages 5 and 6 use the production models, which may have trained on the chosen date. Both examples can be changed in the UI (any date in the backtest window). Two dates illustrate the flow; they cannot rank models.

<!-- EXAMPLES:START -->

| stage | metric | Example A | Example B |
|---|---|---|---|
| Setup | Series | PROP_URBAN_CONV / Transient_BAR | PROP_AIRPORT / Corporate_Neg |
| Setup | Stay date, cutoff | 2026-09-20, t=30 | 2026-06-21, t=14 |
| 1 Data | Segment rooms sold | 108 | 85 |
| 1 Data | Property occupancy | 100.0% | 90.3% |
| 2 Unconstraining | EM estimate / true demand | 114.3 / 161 | 85.0 / 85 |
| 2 Unconstraining | Error before → after EM (rooms) | 53.0 → 46.7 | 0.0 → 0.0 |
| 3 Features | On books / comparable pickup to arrival | 67 / 44.9 | 34 / 51.6 |
| 4 Forecast | ensemble P50 (error, rooms) | 131.5 (29.5) | 87.0 (2.0) |
| 4 Forecast | nhits P50 (error, rooms) | 132.4 (28.6) | 85.0 (0.0) |
| 4 Forecast | xgboost P50 (error, rooms) | 119.0 (42.0) | 90.6 (5.6) |
| 4 Forecast | mult_pickup P50 (error, rooms) | 184.9 (23.9) | 85.2 (0.2) |
| 5 Revenue | Forecast / actual | $41,839 / $42,615 | $11,495 / $11,503 |
| 5 Revenue | Error | -1.8% | -0.1% |
| 6 Reconciliation | Property: base / MinT / true | 395 / 449 / 578 | 267 / 263 / 271 |
| 6 Reconciliation | Portfolio: base / MinT / true | 850 / 919 / 1062 | 752 / 801 / 818 |

<!-- EXAMPLES:END -->

![Stage 1: data](output/screenshots/07_flow_1_data.png)
![Stage 2: unconstraining](output/screenshots/08_flow_2_unconstraining.png)
![Stage 3: features](output/screenshots/09_flow_3_features.png)
![Stage 4: forecast](output/screenshots/10_flow_4_forecast.png)
![Stage 5: revenue](output/screenshots/11_flow_5_revenue.png)
![Stage 6: reconciliation](output/screenshots/12_flow_6_reconciliation.png)
![Stage 7: overall metrics](output/screenshots/13_flow_7_overall.png)

## Screenshots

### Booking curve explorer
![Booking curve explorer](output/screenshots/01_booking_curve_explorer.png)

### Revenue and ADR simulator
![Revenue and ADR simulator](output/screenshots/02_revenue_adr_simulator.png)

### Benchmark skill matrix
![Benchmark skill matrix](output/screenshots/03_benchmark_skill_matrix.png)

### Portfolio reconciliation
![Portfolio reconciliation](output/screenshots/04_portfolio_reconciliation.png)

### Unconstraining and telemetry
![Unconstraining and telemetry](output/screenshots/05_unconstraining_telemetry.png)

### Swagger UI
![Flask Swagger UI](output/screenshots/06_flask_swagger_apidocs.png)

## Outputs

| Path | Contents |
|---|---|
| `output/models/` | PyTorch checkpoints, XGBoost and LightGBM boosters, scalers and calibration state |
| `output/metrics/` | `benchmarks.csv`, `revenue_metrics.csv`, `reconciliation_metrics.csv`, `backtest_forecasts.csv`, `unconstraining.csv`, `run_summary.json` |
| `output/logs/` | `training_metrics.jsonl`, `evaluation_audit.jsonl`, `flask_api.jsonl` |

Beyond the core layout, `src/models/suite.py` trains and serves all tiers together, `src/api/inference.py` is shared by the API and UI fallback, `src/api/flow.py` and `src/app/flow_tab.py` implement the end-to-end flow, `src/utils/native_thread.py` keeps native model code on one thread (needed to avoid a Windows crash), and `src/api/schemas.py` holds the request and response models.

## Limitations

- The BAR slider shows model sensitivity, **not causal price elasticity**. Historical prices rose with demand, so do not use it to set rates on its own.
- Production models are trained on almost all history, so forecasts for most past dates in the UI are in-sample. The API marks this in `data_status`. Use the backtest for accuracy.
- Future stay dates use a placeholder booking curve averaged from comparable dates.
- EM assumes normal demand with one mean per weekday, ignoring season and events. It reduces censoring error but does not remove it.
- MinT does not beat Bottom-Up at every level and lead time; see the table.
