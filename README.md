# HelioSentry ☀️

**Calibrated 24-hour solar-flare forecasts, live from NOAA data, with an explanation for every number.**

StarForge 2026 · Software track · Problem statement **SW-2: Solar Flare Probability Forecaster**

HelioSentry predicts the probability of an **M-class or stronger solar flare in the next 24 hours**.
- **Training data:** 30 years of GOES X-ray measurements and NOAA sunspot reports.
- **Live updates:** a new forecast every minute from NOAA's live feeds.
- **Explanations:** every forecast comes with a plain-English reason ("Why?").
- **Validation:** checked on 2023–2026 data the model never saw, against persistence and against NOAA's own human forecasters.

## Results on held-out data

**Test period:** 1 Jan 2023 – 22 Nov 2026. That's 34,128 hourly forecasts during the peak of Solar Cycle 25; an M-class flare followed within 24 h in 47% of hours. The model, the ensemble and the alert rule were chosen on 1996–2022 only.

| Forecast | Brier ↓ | Brier skill vs persistence | ROC AUC | TSS |
|---|---|---|---|---|
| **HelioSentry** | **0.176** (95% CI 0.164–0.189) | **+25%** (CI +20% to +29%) | **0.813** | 0.385 (CI 0.33–0.44) |
| Persistence ("a flare in the last 24 h means yes") | 0.234 | 0 | 0.696 | 0.393 |
| Climatology (1996–2021 average) | 0.331 | −41% | 0.500 | 0 |

**Head-to-head with NOAA SWPC's official forecast** (730 days, 2023–2024, same days, same GOES labels, same alert rule):

| | Brier ↓ | AUC ↑ | TSS ↑ |
|---|---|---|---|
| NOAA SWPC human forecasters | 0.204 | 0.781 | 0.322 |
| **HelioSentry** | **0.180** (12% lower) | **0.802** | **0.395** |
| HelioSentry with inputs cut off at 22:00 UTC (same information as NOAA) | 0.180 | 0.806 | 0.390 |

What these numbers say:
- **Probability skill:** significantly better than persistence (the whole confidence interval is above zero) and better than NOAA.
- **Calibration:** reliable during solar maximum. "30%" happens about 30% of the time.
- **Yes/no skill (TSS):** statistically tied with persistence over 2023–26. HelioSentry wins in 2023, 2025 and 2026. It loses in 2024, when the M-flare rate was 69% and "there was a flare yesterday" was almost always right.
- **Storm onset:** before region 14274's X-flares in November 2025, HelioSentry alerted ahead of **11 of 11** M/X flares; persistence managed 8.
- **Full disclosure:** the test years were scored twice. The first time was for a plain LightGBM with a fixed threshold (TSS 0.315). The second was after an out-of-fold model selection on 2009–2022 replaced it. Both result files are in `artifacts/history/`.

**Which model was chosen, and how** (out-of-fold 2009–2022; each year predicted by models trained only on earlier years):

| Candidate | Brier | AUC (mean per year) | TSS (mean per year) |
|---|---|---|---|
| LightGBM | 0.0761 | 0.856 | 0.478 |
| LightGBM with monotone constraints | 0.0745 | 0.861 | 0.446 |
| Logistic regression | 0.0736 | 0.874 | 0.481 |
| **Monotone LightGBM + logistic regression ✓** | **0.0735** | 0.869 | 0.473 |
| Persistence | – | – | 0.273 |

The alert rule says "alert when P is at least the M-flare rate of the last 81 days, clipped to 5–60%". It scored a mean per-year TSS of 0.473, against 0.371 for a fixed threshold. For a calibrated forecast, TSS is maximised at the event base rate, so the threshold follows the solar cycle.

## What the dashboard shows

| Tab | What you get |
|---|---|
| **Live** | <ul><li>P(M+ flare in 24 h) gauge and risk level (LOW / MODERATE / HIGH / SEVERE)</li><li>Current X-ray class</li><li>72-hour GOES flux chart</li><li>"Why this forecast?" (SHAP drivers in plain English)</li><li>Sunspot-region watchlist on a solar disk</li><li>30-day track record</li></ul> |
| **Skill scorecard** | <ul><li>Brier score, Brier skill score, TSS, HSS, ROC AUC and POD/FAR for HelioSentry, persistence, climatology and logistic regression on the held-out test years</li><li>Reliability diagram</li><li>Bootstrap confidence intervals</li><li>Year-by-year scores</li></ul> |
| **vs NOAA** | Head-to-head with NOAA SWPC's official daily M-class probability (2023–2024), on identical days and labels |
| **Storm replay** | Replays the May 2024 superstorm, the Oct 2024 X8.9, Nov 2025 and Feb 2026 hour by hour: the forecast, its reasons, and what actually happened |
| **How it works** | Pipeline, global feature importance, model card, live-vs-archive skew check, data licences, limitations |

## How it works

```
NOAA archives ──► ingest ──► clean & align ──► labels + 45 features ──► LightGBM ──► isotonic calibration
 (GOES-8…19 XRS,                                                                         │
  flare report,                                                       evaluation gate: must beat persistence
  sunspot reports)                                                                       │
NOAA live JSON ──► same feature code ──► predict ──► SHAP explain ──► FastAPI ──► React dashboard
```

- **Label:** a GOES 0.1–0.8 nm flare peak ≥ 1×10⁻⁵ W/m² (M1.0) in the window (T, T+24 h].
- **Forecast cadence:** hourly issue times from 1996 to 2026, 270,768 in total.
- **Model:** the average of a LightGBM with physics-based monotone constraints (more flux, more flares or more complex spots can never lower the risk) and a logistic regression, followed by isotonic calibration.
- **Features (45), all computed only from data available at time T:**
  - *X-ray flux:* current level, peaks over 1/3/6/24/72 h, background, trends, variability, hours spent at C/M level.
  - *Flare history:* C/M/X counts over 24 h to 81 days, time since the last C/M/X flare.
  - *Sunspot regions:* number, area, spot counts, McIntosh class, magnetic complexity, δ-spots.
  - *McIntosh/magnetic Poisson prior:* M-flare rates per sunspot class, in the style of Bloomfield et al. 2012, learned from the training years only.
- **Leak-proof protocol:**
  - Train on 1996–2021, validate on 2022, test on 2023 to Nov 2026.
  - A 24 h embargo at each boundary.
  - Region reports are used only after their 00:30 UTC issue time.
  - Hyperparameters are chosen by forward-chaining cross-validation inside the training years.
  - The alert threshold is chosen on 2022 only.
  - The test years are touched once.
- **Class imbalance:** weighted and unweighted losses were both tried in cross-validation. Isotonic calibration is fitted on out-of-fold years 2009–2022, a full solar cycle, so probabilities stay honest even though the M-flare rate swings from about 1% to 68% between solar minimum and maximum.
- **No training/serving skew:**
  - The live service uses the same `features.py` as training.
  - A unit test checks that the live (time-anchored) and offline feature grids are identical.
  - `python -m heliosentry.skewcheck` compares live NOAA data against the archive on real overlapping days. One feature, the XRS-A/B hardness ratio, was **removed** because live and archive values differed by about 0.4 dex.
- **Robustness:**
  - Every NOAA response is cached.
  - If the feed drops, the dashboard keeps serving the last good forecast with a "stale" badge.
  - A committed seed cache lets the app start with no internet at all.

## Run it

**Docker (one command)** — the trained model is committed in `artifacts/`:
```bash
docker compose up --build
# open http://localhost:8000
```
On Windows, run this from PowerShell or CMD. Git Bash rewrites paths, and Compose v5 then fails with "additional privileges requested".

**Local development:**
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (use source .venv/bin/activate on Linux/macOS)
pip install -r requirements-dev.txt
python -m heliosentry serve                            # API + built dashboard on :8000
cd web && npm install && npm run dev                   # hot-reload dashboard on :5173 (proxies /api)
```

**Rebuild everything from raw NOAA data** (about 1.2 GB download; CPU-only, under an hour on a laptop):
```bash
python -m heliosentry all          # download → dataset → train → selection → train → evaluate → replay → context
pytest -q tests                    # leakage, labels, embargo, live/offline parity
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiment tracking
```

## API

| Endpoint | Returns |
|---|---|
| `GET /api/now` | Latest forecast: probability, level, flux, SHAP drivers, regions, NOAA's number, staleness |
| `GET /api/flux?hours=72` | GOES 1-minute X-ray flux (downsampled) |
| `GET /api/history?days=30` | Hourly forecasts vs observed M-class flares |
| `GET /api/skill` | Test-set metrics, confidence intervals, reliability, per-year scores, gate |
| `GET /api/compare` | NOAA head-to-head summary and daily series |
| `GET /api/replay`, `/api/replay/{id}` | Storm replay events |
| `GET /api/importance`, `/api/model`, `/api/skewcheck`, `/api/health` | Model card, global SHAP, skew check, health |

## Repository layout

```
heliosentry/   download · flares · srs · xrs · features · dataset · train · selection · model · evaluate · explain · replay · live · api · skewcheck
artifacts/     trained model, calibrator, metrics, replay events, live context (committed, so the demo runs without retraining)
web/           React + Vite + Tailwind + Plotly dashboard
tests/         leakage / label / embargo / parity tests
```

## Data (all free, no API keys)

| Data | Source | Licence |
|---|---|---|
| GOES-8…19 XRS 1-minute science-quality flux | NOAA NCEI | Public domain |
| Composite GOES X-ray flare report 1995–present | NOAA NCEI | Public domain |
| Solar Region Summaries 1996–present | NOAA SWPC via NCEI | Public domain |
| Live X-rays, flares, regions, probabilities | NOAA SWPC JSON services | Public domain |
| SWPC flare-forecast archive 1998–2024 | Zenodo [10.5281/zenodo.16620803](https://doi.org/10.5281/zenodo.16620803) | CC-BY-4.0 |

## References

- Bloomfield D. S. et al. (2012), *Toward reliable benchmarking of solar flare forecasting methods*, ApJL 747 L41.
- Leka K. D. et al. (2019), *A comparison of flare forecasting methods II*, ApJS 243 36.
- Ke G. et al. (2017), *LightGBM*, NeurIPS.
- Lundberg S. & Lee S.-I. (2017), *A unified approach to interpreting model predictions*, NeurIPS.
- Niculescu-Mizil A. & Caruana R. (2005), *Predicting good probabilities with supervised learning*, ICML.

*Experimental research forecast, not an official space-weather warning.*
