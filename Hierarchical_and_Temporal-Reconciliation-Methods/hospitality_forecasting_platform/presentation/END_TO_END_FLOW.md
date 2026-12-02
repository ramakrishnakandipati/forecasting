# End-to-end flow (high level)

**Purpose.** Give Pricing, Operations and Finance one forecast that adds up. All results use synthetic data.

```mermaid
flowchart LR
  A[1 Data] --> B[2 Unconstraining] --> C[3 Features] --> D[4 Base forecast]
  D --> E[5 Reconciliation] --> F[6 Revenue] --> G[7 Operations]
```

| Stage | What happens | Input → output | Code | Measured by |
|---|---|---|---|---|
| 1 Data | Simulate bookings by segment and lead day under a room limit | settings → booking curves | `src/data/simulator.py` | sell-outs, turned-away demand |
| 2 Unconstraining | Estimate demand hidden by sell-outs (EM) | censored → restated demand | `src/data/unconstraining.py` | MAE and bias vs true demand |
| 3 Features | Describe each date as seen from the forecast origin | history → features per node | `src/features/engineering.py` | leakage test, baseline WAPE |
| 4 Base forecast | XGBoost, LightGBM, deep MLP, blend; ADR model | features → rooms and ADR, 21 nodes | `src/models/` | WAPE, RMSE, MAPE |
| 5 Reconciliation | Make the 21 forecasts add up (MinT; Bottom-Up and Top-Down for comparison) | base + W_h → coherent rooms | `src/reconciliation/mint.py` | accuracy by level, coherence |
| 6 Revenue | Revenue = Room Nights × ADR at every node | rooms + ADR → revenue | `src/reconciliation/volume_rate.py` | revenue WAPE, identity error |
| 7 Operations | Occupancy, RevPAR and staffing level | property demand → shift guidance | `src/pipeline/serving.py` | occupancy MAE, staffing hit rate |

**How it runs.** `src/pipeline/train_predict.py` executes stages 1-6 and writes `artifacts/`. The Flask API (`api/`) reads the artifacts, reconciles on request and applies stage 7. The Streamlit workbench (`ui/`) calls only the API.

**How it is tested.** Blend weights and the error covariance come from three rolling-origin folds. Accuracy is scored on a later test period that those folds and the evaluation models did not train on.

**Where to read more.** [README](../README.md) for method, measured results and limitations; the [slide deck](Hierarchical_Forecasting_E2E.pptx) for stage metrics, model comparison, scenarios and glossary.
