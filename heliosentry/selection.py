"""Model and alert-threshold selection using ONLY 1996-2022 (no test data).

    python -m heliosentry.selection

Forward-chaining out-of-fold predictions for 2009-2022: each year is predicted
by models trained only on earlier years. Probabilities are calibrated with
leave-one-year-out isotonic regression on these OOF predictions, so the Brier
comparison is fair. Compares:
  * LightGBM (CV-chosen config)
  * LightGBM with physics-based monotone constraints
  * logistic regression
  * ensembles
and alert rules: fixed threshold vs. recent-base-rate threshold (27 / 81 days).
Writes artifacts/selection.json and logs to MLflow.
"""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import recent_rate
from .metrics import brier, categorical
from .model import threshold_rule
from .train import TARGET, feature_cols, fit_lgb, year_split

YEARS = list(range(2009, 2023))

# risk can only rise with these (more flux, more flares, bigger / more complex spots) ...
MONO_UP = ("xr_now", "xr_max_", "xr_mean_24h", "xr_bg_", "xr_hours_", "fl_nc_", "fl_nm_", "fl_nx_",
           "ar_n", "ar_area_", "ar_spots", "ar_extent_max", "ar_n_bg", "ar_n_delta", "ar_mag_max",
           "ar_zur_max", "ar_pen_max", "ar_comp_max", "ar_lam_", "ar_p_mcintosh")
# ... and only fall with time since the last flare
MONO_DOWN = ("fl_hours_since_",)


def monotone_vector(feats):
    v = []
    for f in feats:
        if f.startswith(MONO_DOWN):
            v.append(-1)
        elif f.startswith(MONO_UP) and f != "ar_age_h":
            v.append(1)
        else:
            v.append(0)
    return v


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=3000))


def loyo_calibrate(oof: pd.DataFrame, col: str) -> np.ndarray:
    """Leave-one-year-out isotonic calibration of OOF scores."""
    out = np.empty(len(oof))
    yr = oof.index.year.values
    for y in np.unique(yr):
        m = yr == y
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
        iso.fit(oof.loc[~m, col].values, oof.loc[~m, "y"].values)
        out[m] = iso.predict(oof.loc[m, col].values)
    return out


def main():
    ds = pd.read_parquet(C.PROCESSED / "dataset.parquet")
    ds = ds[ds.split != "test"]                       # the test years never enter this script
    fl = pd.read_parquet(C.PROCESSED / "flares.parquet")
    feats = feature_cols(ds)
    meta = json.load(open(C.ARTIFACTS / "meta.json"))
    cfg, rounds = meta["lgb_config"], meta["rounds"]
    cfg_mono = {**cfg, "monotone_constraints": monotone_vector(feats), "monotone_constraints_method": "advanced"}

    parts = []
    for yr in YEARS:
        tr, va = year_split(ds, yr)
        m1 = fit_lgb(cfg, tr[feats], tr[TARGET], rounds=rounds)
        m2 = fit_lgb(cfg_mono, tr[feats], tr[TARGET], rounds=rounds)
        lr = make_lr().fit(tr[feats], tr[TARGET])
        parts.append(pd.DataFrame({
            "y": va[TARGET].values,
            "lgb": m1.predict(va[feats]),
            "lgb_mono": m2.predict(va[feats]),
            "logreg": lr.predict_proba(va[feats])[:, 1],
            "persist": (va["fl_nm_24h"] > 0).astype(int).values,
        }, index=va.index))
        print(f"  OOF {yr}: n={len(va)}", flush=True)
    oof = pd.concat(parts)
    oof["ens_lr_lgb"] = (oof.lgb + oof.logreg) / 2
    oof["ens_lr_mono"] = (oof.lgb_mono + oof.logreg) / 2

    oof.to_parquet(C.PROCESSED / "oof_selection.parquet")
    return evaluate_oof(oof, fl)


RULES = ["fixed", "rate27", "rate81", "rate27c", "rate81c", "blend27", "blend81"]


def evaluate_oof(oof, fl):
    models = ["lgb", "lgb_mono", "logreg", "ens_lr_lgb", "ens_lr_mono"]
    cal = {m: loyo_calibrate(oof, m) for m in models}
    rates = {d: recent_rate(fl, oof.index, d) for d in (27, 81)}
    yrs = oof.index.year

    def per_year_tss(p, thr):
        return float(np.mean([categorical(oof.y[yrs == y], p[yrs == y] >= thr[yrs == y])["TSS"] for y in YEARS]))

    res = {}
    for m in models:
        p = cal[m]
        fixed = {t: categorical(oof.y, p >= t)["TSS"] for t in np.round(np.arange(0.05, 0.6, 0.01), 2)}
        t_best = float(max(fixed, key=fixed.get))
        r = {
            "brier": brier(oof.y, p),
            "brier_per_year_mean": float(np.mean([brier(oof.y[yrs == y], p[yrs == y]) for y in YEARS])),
            "auc": roc_auc_score(oof.y, p),
            "auc_per_year_mean": float(np.mean([roc_auc_score(oof.y[yrs == y], p[yrs == y]) for y in YEARS])),
            "fixed_threshold": t_best,
        }
        for rule in RULES:
            d = int(rule.rstrip("c").replace("rate", "").replace("blend", "")) if rule != "fixed" else 27
            thr = threshold_rule(rule, fl, oof.index, t_best, rate=rates[d])
            r[f"tss_pooled_{rule}"] = categorical(oof.y, p >= thr)["TSS"]
            r[f"tss_per_year_{rule}"] = per_year_tss(p, thr)
        res[m] = r
    pf = oof.persist.values
    res["persistence"] = {"tss_pooled_fixed": categorical(oof.y, pf == 1)["TSS"],
                          "tss_per_year_fixed": per_year_tss(pf.astype(float), np.full(len(pf), 0.5))}
    table = pd.DataFrame(res).T
    with pd.option_context("display.width", 250):
        print(table.round(4).to_string())

    best = min(models, key=lambda m: res[m]["brier_per_year_mean"])
    rules = {k: res[best][f"tss_per_year_{k}"] for k in RULES}
    rule = max(rules, key=rules.get)
    out = {"years": YEARS, "results": res, "chosen_model": best, "chosen_threshold_rule": rule,
           "criterion": "lowest mean per-year Brier (OOF 2009-2022); threshold rule with highest mean per-year TSS"}
    json.dump(out, open(C.ARTIFACTS / "selection.json", "w"), indent=1, default=float)
    print(f"\nchosen model: {best}   threshold rule: {rule}  ({rules})")

    C.mlflow_setup()
    with mlflow.start_run(run_name="model-selection-oof-2009-2022"):
        for m, r in res.items():
            for k, v in r.items():
                if isinstance(v, (int, float)) and v is not None and np.isfinite(v):
                    mlflow.log_metric(f"{m}.{k}", float(v))
        mlflow.log_params({"chosen_model": best, "chosen_threshold_rule": rule})
        mlflow.log_artifact(str(C.ARTIFACTS / "selection.json"))


if __name__ == "__main__":
    import sys
    p = C.PROCESSED / "oof_selection.parquet"
    if "--reuse-oof" in sys.argv and p.exists():
        evaluate_oof(pd.read_parquet(p), pd.read_parquet(C.PROCESSED / "flares.parquet"))
    else:
        main()
