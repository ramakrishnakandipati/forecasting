# End-to-end flow (high level)

The system forecasts hotel **room nights** and **revenue** by stay date, market segment and
booking lead time, then turns the forecast into overbooking and group advice. All data is
synthetic. Full detail and numbers are in
[`State_Space_Bayesian_Forecasting_E2E.pptx`](State_Space_Bayesian_Forecasting_E2E.pptx);
method detail is in the [project README](../README.md).

```mermaid
flowchart LR
  D[1 Data<br/>bookings, cancels, rates, breaks] --> K[2 Kalman filter]
  D --> B[3 Bayesian model]
  K --> M[4 Blend by lead time]
  B --> M
  M --> R[5 Reconcile<br/>segments to property]
  R --> V[6 Revenue]
  V --> O[7 Overbooking and groups]
  N[8 Nightly snapshot] --> K
  W[9 What-if breaks] --> B
```

| Stage | In | Out | Judged by |
|---|---|---|---|
| 1 Data | Booking snapshots, rates, break flags | On-the-books and pickup cube (stay date, segment, lead) | Completeness, sparsity |
| 2 Kalman filter | Daily pickup up to the as-of date | State per series, remaining arrivals and cancellations | WAPE, CRPS |
| 3 Bayesian model | Same history, covariates | Posterior draws of arrivals, cancellations, rate | WAPE, CRPS, sampler diagnostics |
| 4 Blend | Both sets of draws | One distribution per cell; Kalman dominates under 14 days | WAPE against each engine and baseline |
| 5 Reconcile | Segment draws | Property draws that add up | Coherence gap |
| 6 Revenue | Rooms and rate draws | Revenue quantiles | Revenue error, CRPS |
| 7 Overbooking | Demand and show-rate draws | Buffer, walk risk, displacement | Show-rate error, Brier score |
| 8 Nightly update | Tonight's snapshot | Updated state, no retraining | Error before and after, latency |
| 9 What-if | Renovation, event or competitor flags | Change in rooms and revenue | Direction and size |

## How it runs

1. `POST /api/data/generate` creates a dataset.
2. `POST /api/train` fits the Kalman filter and the Bayesian model (SVI, or NUTS as a job).
3. Each night, `POST /api/kalman/nightly-update` ingests the next booking day.
4. `POST /api/forecast` returns quantiles, overbooking and displacement for a date range.
5. `POST /api/simulate-break` answers what-if questions.

The Streamlit app wraps these calls; its *End-to-End Flow* tab walks two example stay dates
(a peak date and a typical date) through every stage.

## What to expect from the results

- At property level the blend has lower error than the additive pickup baseline. At segment
  level the gain is very small.
- Bayesian models alone are at least as accurate as the blend at segment level.
- The citywide event effect is under-estimated against the generator's true value.
- Two backtest origins and one random seed: treat small differences between models as noise.

## Rebuilding the presentation

```powershell
pytest tests/test_e2e_playwright.py          # app screenshots and outputs/flow_metrics.json
python presentation/analyze_models.py        # model comparison (use a GPU for NUTS)
python presentation/capture_scenarios.py     # scenario screenshots
python presentation/build_presentation.py    # the deck
powershell -File presentation/render_slides.ps1 -Deck presentation/State_Space_Bayesian_Forecasting_E2E.pptx -OutDir presentation/render
```

## Terms

Key abbreviations and hotel terms are in the glossary at the end of the presentation
(source: [`glossary.py`](glossary.py)).
