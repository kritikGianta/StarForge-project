# HelioSentry: build log and project memory

StarForge (BMSIT&M) hackathon · Software track · **SW-2 Solar Flare Probability Forecaster**.
Repo: https://github.com/kritikGianta/StarForge-project

## Status (2026-11-26): working end to end
- [x] Data: GOES-8..19 XRS 1-min science data (12 satellites), composite flare report (82,208 flares, 6,069 M+), 11,244 Solar Region Summaries, NOAA forecast archive (Zenodo)
- [x] Merged 1-min X-ray series: 16.2 M minutes, 99.1% coverage, 1995-10 .. 2026-11-24
- [x] Dataset: 270,768 hourly rows x 45 features; M+ rate train 18.2%, val 26.2%, test 46.8%
- [x] Model selection (OOF 2009-2022) → monotone LightGBM + logistic regression ensemble, isotonic, alert rule `rate81c`
- [x] Test 2023-01-01..2026-11-22: Brier 0.176 (persistence 0.234, CI 0.164-0.189), BSS vs persistence +25% (CI 0.21-0.29), AUC 0.813, TSS 0.385 (persistence 0.393: statistically tied, gain CI -0.06..+0.04)
- [x] NOAA head-to-head 2023-24 (730 days): Brier 0.180 vs 0.204, AUC 0.802 vs 0.781, TSS 0.395 vs 0.322
- [x] Live engine on real SWPC data; skew check: live/archive flux ratio 0.999, worst feature diff 0.06 dex
- [x] FastAPI + React dashboard (Live, Skill, vs NOAA, Storm replay, How it works), screenshots checked
- [x] Tests: 13 passing (leakage, labels, embargo, live/offline parity, recent-rate, API, path traversal)
- [x] Docker, CI workflow, README

## Key decisions (and why)
- Label: any flare with GOES 0.1-0.8 nm peak >= 1e-5 W/m^2 peaking in (T, T+24h]. From the NCEI composite flare report (science-quality scale = GOES-16+ live scale).
- Hourly issue times; train 1996-2021, validate 2022, test 2023+; 24 h embargo at each boundary.
- Region reports usable only after 00:30 UTC issue. McIntosh/magnetic Poisson rates learned on training years only.
- **Dropped the XRS-A/B hardness ratio feature**: live XRS-A differs from the science archive by ~0.4 dex at quiet levels (training/serving skew).
- **Live context = 400 days** (longest look-back: hours since last X flare, capped at 333 d). 120 days caused a skew.
- Calibration: isotonic on forward-chained OOF 2009-2021 + 2022 (a full solar cycle).
- Alert rule: TSS is maximised at the base rate for calibrated forecasts → threshold = M-flare rate of the past 81 days (known at T), clipped 5-60%. Chosen OOF.
- **Test set scored twice** (v1 LightGBM fixed threshold: Brier 0.184, TSS 0.315; v2 final). Both in `artifacts/history/`. Do not tune on test again.
- NOAA Zenodo CSV "Date" = issue date (22:00 UTC) → valid next UTC day. Same alert rule applied to NOAA in the head-to-head.
- MLflow 3 needs a DB backend: `sqlite:///mlflow.db`, artifacts in `mlruns/` (both git-ignored).
- pandas 3 stores datetimes in µs: never do `.astype("int64")` on datetimes expecting ns (this broke the bootstrap once).

## Run order
```
python -m heliosentry all            # download, dataset, train, selection(+retrain), evaluate, replay, context, skewcheck
python -m heliosentry serve          # http://localhost:8000
docker compose up --build            # same, in Docker
```

## Ideas not done yet
- X-class probability head (same pipeline, y_x label already in the dataset)
- Refresh the 400-day context automatically at startup from NCEI (now: rerun `python -m heliosentry context` before a demo)
