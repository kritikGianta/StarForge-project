"""One-shot evaluation on the held-out test years (2023 onward).

    python -m heliosentry.evaluate

Writes artifacts/metrics.json (read by the dashboard's Skill Scorecard),
artifacts/test_predictions.parquet and plots, and logs them to MLflow.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402
from .metrics import (best_tss_threshold, block_bootstrap, brier, categorical,  # noqa: E402
                      full_report, reliability)
from .model import Forecaster  # noqa: E402,F401


def load_noaa() -> pd.DataFrame:
    p = C.RAW / "noaa_forecasts" / "data" / "event_probabilities_with_classes_final.csv"
    n = pd.read_csv(p, parse_dates=["Date"])
    # issued 22:00 UTC on Date, valid for the next UTC day
    n["target_day"] = n["Date"] + pd.Timedelta(days=1)
    return n[["Date", "target_day", "M_24"]].dropna()


def predictions(ds: pd.DataFrame, fc: Forecaster) -> pd.DataFrame:
    meta = fc.meta
    lr = joblib.load(C.ARTIFACTS / "logreg.joblib")
    pt = meta["persistence_table"]
    out = pd.DataFrame(index=ds.index)
    out["y"] = ds["y_m"].values
    out["split"] = ds["split"].values
    out["raw"] = fc.raw(ds)
    out["heliosentry"] = fc.cal.predict(out["raw"].values)
    out["logreg"] = lr.predict_proba(ds[fc.features])[:, 1]
    out["persist_flag"] = (ds["fl_nm_24h"] > 0).astype(int).values
    out["persistence"] = np.where(out["persist_flag"] == 1, pt["1"], pt["0"])
    out["climatology"] = meta["climatology"]
    fl = pd.read_parquet(C.PROCESSED / "flares.parquet")
    out["thr"] = fc.alert_threshold(fl, ds.index)          # fixed or recent-base-rate rule
    return out


def noaa_head_to_head(pred: pd.DataFrame, years) -> dict:
    noaa = load_noaa()
    noaa = noaa[noaa.target_day.dt.year.isin(years)]
    # fair-time: our forecast at 00:00 of the target day (2 h more data than NOAA)
    ours = pred.reindex(noaa.target_day.values)
    # strict: our forecast issued at 22:00 the day before, same data cut-off as NOAA
    strict = pred.reindex((noaa.target_day - pd.Timedelta(hours=2)).values)
    df = pd.DataFrame({
        "y": ours["y"].values,                     # GOES label for the target UTC day
        "noaa": noaa["M_24"].values / 100.0,
        "ours": ours["heliosentry"].values,
        "ours_strict": strict["heliosentry"].values,
        "persistence": ours["persistence"].values,
        "thr": ours["thr"].values,                # the same alert rule is applied to both forecasts
        "thr_strict": strict["thr"].values,
    }, index=pd.DatetimeIndex(noaa.target_day.values)).dropna()
    # NOAA with its own best fixed threshold on 2022 (shown for completeness)
    val = load_noaa()
    val = val[val.target_day.dt.year == C.VAL_YEAR]
    vy = pred.reindex(val.target_day.values)["y"]
    ok = vy.notna().values
    thr_noaa = best_tss_threshold(vy.values[ok].astype(int), val["M_24"].values[ok] / 100.0)
    res = {"n_days": int(len(df)), "years": list(years), "threshold_noaa_fixed": thr_noaa}
    p_clim = float(pred.loc[pred.split == "train", "y"].mean())
    for name, col, thr in (("NOAA SWPC", "noaa", df.thr.values),
                           ("HelioSentry", "ours", df.thr.values),
                           ("HelioSentry (22:00 cut-off)", "ours_strict", df.thr_strict.values),
                           ("NOAA SWPC (fixed 2022 threshold)", "noaa", thr_noaa)):
        res[name] = full_report(df.y, df[col], thr, p_clim=p_clim, p_ref_persist=df.persistence)
    res["daily"] = df
    return res


def plot_reliability(rel: dict, path):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1, label="perfect")
    for name, r in rel.items():
        r = r[r.n >= 30]
        ax.plot(r.p_mean, r.y_rate, "o-", label=name, ms=4)
    ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Reliability, test 2023+"); ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ds = pd.read_parquet(C.PROCESSED / "dataset.parquet")
    fc = Forecaster()
    meta = fc.meta
    pred = predictions(ds, fc)
    pred.to_parquet(C.ARTIFACTS / "all_predictions.parquet")
    test = pred[pred.split == "test"]
    val = pred[pred.split == "val"]
    p_clim = meta["climatology"]
    thr = test.thr.values                                   # per-hour alert threshold
    thr_lr = best_tss_threshold(val.y.values, val.logreg.values)

    # ---------------- hourly test metrics, every model
    models = {
        "HelioSentry": full_report(test.y, test.heliosentry, thr, p_clim, test.persistence),
        "HelioSentry (fixed 2022 threshold)": full_report(test.y, test.heliosentry, fc.threshold, p_clim, test.persistence),
        "Logistic regression": full_report(test.y, test.logreg, thr_lr, p_clim, test.persistence),
        "Persistence": full_report(test.y, test.persistence, 0.5, p_clim, test.persistence),
        "Climatology": full_report(test.y, test.climatology, 0.5, p_clim, test.persistence),
    }
    # persistence as a yes/no forecast: TSS from its flag
    models["Persistence"].update(categorical(test.y, test.persist_flag == 1))

    # ---------------- confidence intervals (27-day block bootstrap)
    t = test.copy()
    ci = {
        "Brier": block_bootstrap(t, lambda s: brier(s.y, s.heliosentry)),
        "BSS_clim": block_bootstrap(t, lambda s: 1 - brier(s.y, s.heliosentry) / brier(s.y, np.full(len(s), p_clim))),
        "BSS_persistence": block_bootstrap(t, lambda s: 1 - brier(s.y, s.heliosentry) / brier(s.y, s.persistence)),
        "TSS": block_bootstrap(t, lambda s: categorical(s.y, s.heliosentry >= s.thr)["TSS"]),
        "TSS_gain_vs_persistence": block_bootstrap(
            t, lambda s: categorical(s.y, s.heliosentry >= s.thr)["TSS"] - categorical(s.y, s.persist_flag == 1)["TSS"]),
    }

    # ---------------- daily (00 UTC) issue times, per year
    daily = test[test.index.hour == 0]
    per_year = {}
    for yr, g in test.groupby(test.index.year):
        per_year[int(yr)] = {
            "n": int(len(g)), "base_rate": float(g.y.mean()),
            "Brier": brier(g.y, g.heliosentry), "Brier_persistence": brier(g.y, g.persistence),
            "TSS": categorical(g.y, g.heliosentry >= g.thr)["TSS"],
            "TSS_persistence": categorical(g.y, g.persist_flag == 1)["TSS"],
        }

    # ---------------- NOAA head-to-head (NOAA archive ends 2024)
    h2h = noaa_head_to_head(pred, years=[2023, 2024])
    h2h_daily = h2h.pop("daily")

    # ---------------- reliability curves
    rel = {"HelioSentry": reliability(test.y, test.heliosentry),
           "Persistence": reliability(test.y, test.persistence),
           "Logistic regression": reliability(test.y, test.logreg)}
    rel_noaa = reliability(h2h_daily.y, h2h_daily.noaa)
    rel_ours_d = reliability(h2h_daily.y, h2h_daily.ours)

    hs, ps = models["HelioSentry"], models["Persistence"]
    def status(ci_pair):          # significance from the 27-day block bootstrap
        lo, hi = ci_pair
        return "better" if lo > 0 else "worse" if hi < 0 else "tied"

    gate = {
        "beats_persistence_brier": bool(hs["Brier"] < ps["Brier"]),
        "beats_persistence_tss": bool(hs["TSS"] > ps["TSS"]),
        "brier_vs_persistence": status(ci["BSS_persistence"]),
        "tss_vs_persistence": status(ci["TSS_gain_vs_persistence"]),
    }
    gate["passed"] = bool(gate["beats_persistence_brier"] and gate["beats_persistence_tss"])   # strict
    gate["passed_statistical"] = bool(gate["brier_vs_persistence"] == "better"
                                      and gate["tss_vs_persistence"] != "worse")

    metrics = {
        "generated": pd.Timestamp.now("UTC").isoformat(),
        "test_period": [str(test.index.min()), str(test.index.max())],
        "n_test_hours": int(len(test)),
        "kind": fc.kind,
        "threshold_rule": fc.rule,
        "threshold": float(np.mean(thr)),
        "threshold_fixed": fc.threshold,
        "models": models,
        "ci95": ci,
        "daily_00utc": full_report(daily.y, daily.heliosentry, daily.thr.values, p_clim, daily.persistence),
        "per_year": per_year,
        "noaa_head_to_head": h2h,
        "reliability": {k: v.to_dict(orient="records") for k, v in rel.items()},
        "reliability_daily": {"NOAA SWPC": rel_noaa.to_dict(orient="records"),
                              "HelioSentry": rel_ours_d.to_dict(orient="records")},
        "gate": gate,
        "validation": meta["validation"],
    }
    json.dump(metrics, open(C.ARTIFACTS / "metrics.json", "w"), indent=1, default=float)
    test.to_parquet(C.ARTIFACTS / "test_predictions.parquet")
    h2h_daily.to_parquet(C.ARTIFACTS / "noaa_h2h_daily.parquet")

    plots = C.ARTIFACTS / "plots"
    plots.mkdir(exist_ok=True)
    plot_reliability({k: v for k, v in rel.items()}, plots / "reliability_test.png")
    plot_reliability({"HelioSentry": rel_ours_d, "NOAA SWPC": rel_noaa}, plots / "reliability_vs_noaa.png")

    # ---------------- print summary
    cols = ["Brier", "BSS_clim", "BSS_persistence", "ROC_AUC", "TSS", "HSS", "POD", "FAR"]
    print(pd.DataFrame(models).T[cols].round(3).to_string())
    print("\n95% CI (27-day block bootstrap):", {k: tuple(round(x, 3) for x in v) for k, v in ci.items()})
    print("\nNOAA head-to-head", h2h["years"], f"({h2h['n_days']} days)")
    print(pd.DataFrame({k: v for k, v in h2h.items() if isinstance(v, dict)}).T[cols].round(3).to_string())
    print("\nper year:\n", pd.DataFrame(per_year).T.round(3).to_string())
    print("\nEVALUATION GATE:", "PASSED" if gate["passed"] else "FAILED", gate)

    C.mlflow_setup()
    with mlflow.start_run(run_id=meta["mlflow_run_id"]):
        for k in cols:
            v = hs.get(k)
            if v is not None and np.isfinite(v):
                mlflow.log_metric(f"test_{k}", float(v))
        mlflow.log_metric("test_noaa_brier", h2h["NOAA SWPC"]["Brier"])
        mlflow.log_metric("test_h2h_brier", h2h["HelioSentry"]["Brier"])
        mlflow.log_artifact(str(C.ARTIFACTS / "metrics.json"))
        mlflow.log_artifacts(str(plots), "plots")


if __name__ == "__main__":
    main()
