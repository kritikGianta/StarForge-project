"""Train HelioSentry: LightGBM + calibration, with baselines, tracked in MLflow.

    python -m heliosentry.train

Protocol (never touches the 2023+ test years):
  1. hyper-parameters chosen by forward-chaining CV inside the training years
     (each fold year is predicted by a model trained only on earlier years)
  2. out-of-fold predictions for 2009-2021 + the 2022 validation year feed an
     isotonic calibrator, so calibration has seen a full solar cycle
  3. final model trained on 1996-2021; 2022 picks the TSS decision threshold
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .metrics import best_tss_threshold, brier, categorical

TARGET = "y_m"
NON_FEATURES = {"y_m", "y_x", "split"}
SEARCH_FOLDS = [2013, 2015, 2017, 2019, 2021]
OOF_YEARS = list(range(2009, 2022))
EMB = pd.Timedelta(hours=C.HORIZON_H)

BASE = dict(objective="binary", learning_rate=0.05, verbose=-1, seed=7,
            feature_fraction_seed=7, bagging_seed=7, n_jobs=-1)
GRID = {
    "num_leaves": [15, 31, 63],
    "min_data_in_leaf": [200, 800],
    "feature_fraction": [0.7],
    "bagging_fraction": [0.8],
    "bagging_freq": [1],
    "lambda_l2": [5.0],
    "class_weight": ["none", "balanced"],
}


def feature_cols(ds):
    return [c for c in ds.columns if c not in NON_FEATURES]


def year_split(ds, year):
    """train: all rows before `year` (minus embargo); valid: that year."""
    start = pd.Timestamp(f"{year}-01-01")
    tr = ds[(ds.index < start - EMB)]
    va = ds[(ds.index >= start) & (ds.index < pd.Timestamp(f"{year + 1}-01-01") - EMB)]
    return tr, va


def _params(cfg, y):
    p = {**BASE, **{k: v for k, v in cfg.items() if k != "class_weight"}}
    if cfg["class_weight"] == "balanced":
        p["scale_pos_weight"] = float((1 - y.mean()) / y.mean())
    return p


def fit_lgb(cfg, Xtr, ytr, Xva=None, yva=None, rounds=3000):
    params = _params(cfg, ytr)
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    if Xva is None:
        return lgb.train(params, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def search(ds, feats):
    keys = list(GRID)
    configs = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for i, cfg in enumerate(configs):
        aucs, its = [], []
        for yr in SEARCH_FOLDS:
            tr, va = year_split(ds, yr)
            m = fit_lgb(cfg, tr[feats], tr[TARGET], va[feats], va[TARGET])
            p = m.predict(va[feats], num_iteration=m.best_iteration)
            aucs.append(roc_auc_score(va[TARGET], p))
            its.append(m.best_iteration)
        rows.append({**cfg, "cv_auc": float(np.mean(aucs)), "best_iter": int(np.median(its))})
        print(f"  [{i + 1:2d}/{len(configs)}] {cfg} auc={np.mean(aucs):.4f} it={int(np.median(its))}", flush=True)
    res = pd.DataFrame(rows).sort_values("cv_auc", ascending=False)
    return res


def oof_predictions(ds, feats, cfg, rounds):
    parts = []
    for yr in OOF_YEARS:
        tr, va = year_split(ds, yr)
        m = fit_lgb(cfg, tr[feats], tr[TARGET], rounds=rounds)
        parts.append(pd.DataFrame({"raw": m.predict(va[feats]), "y": va[TARGET].values}, index=va.index))
    return pd.concat(parts)


def main():
    t0 = time.time()
    ds = pd.read_parquet(C.PROCESSED / "dataset.parquet")
    feats = feature_cols(ds)
    train = ds[ds.split == "train"]
    val = ds[ds.split == "val"]
    print(f"train {len(train):,}  val {len(val):,}  features {len(feats)}")

    C.mlflow_setup()
    with mlflow.start_run(run_name="lgbm-isotonic") as run:
        mlflow.log_params({"n_features": len(feats), "train_rows": len(train), "val_rows": len(val),
                           "train_end": C.TRAIN_END, "val_year": C.VAL_YEAR, "horizon_h": C.HORIZON_H})

        # ---- baselines fitted on training years
        clim = float(train[TARGET].mean())
        pers_flag = train["fl_nm_24h"] > 0
        pers_table = {"0": float(train.loc[~pers_flag, TARGET].mean()),
                      "1": float(train.loc[pers_flag, TARGET].mean())}

        # ---- hyper-parameter search (training years only)
        cv_path = C.ARTIFACTS / "cv_search.csv"
        if "--reuse-search" in sys.argv and cv_path.exists():
            print("reusing hyper-parameter search results")
            res = pd.read_csv(cv_path)
        else:
            print("hyper-parameter search (forward-chaining CV) ...")
            res = search(ds[ds.split == "train"], feats)
            res.to_csv(cv_path, index=False)
        best = res.iloc[0].to_dict()
        cfg = {k: best[k] for k in GRID}
        cfg = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in cfg.items()}
        rounds = int(best["best_iter"])
        mlflow.log_params({f"lgb_{k}": v for k, v in cfg.items()})
        mlflow.log_params({"lgb_rounds": rounds})
        mlflow.log_metric("cv_auc", best["cv_auc"])
        mlflow.log_artifact(str(C.ARTIFACTS / "cv_search.csv"))

        # ---- model family and alert rule chosen on 2009-2022 OOF (heliosentry.selection)
        sel_path = C.ARTIFACTS / "selection.json"
        sel = json.load(open(sel_path)) if sel_path.exists() else {}
        kind = sel.get("chosen_model", "lgb")
        rule = sel.get("chosen_threshold_rule", "fixed")
        if kind in ("lgb_mono", "ens_lr_mono"):
            from .selection import monotone_vector
            cfg = {**cfg, "monotone_constraints": monotone_vector(feats), "monotone_constraints_method": "advanced"}
        mlflow.log_params({"kind": kind, "threshold_rule": rule})

        def fit_all(tr):
            m = {}
            if kind != "logreg":
                m["tree"] = fit_lgb(cfg, tr[feats], tr[TARGET], rounds=rounds)
            if kind in ("logreg", "ens_lr_lgb", "ens_lr_mono"):
                m["lr"] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        LogisticRegression(C=0.5, max_iter=3000)).fit(tr[feats], tr[TARGET])
            return m

        def score(m, X):
            parts = []
            if "tree" in m:
                parts.append(m["tree"].predict(X[feats]))
            if "lr" in m:
                parts.append(m["lr"].predict_proba(X[feats])[:, 1])
            return np.mean(parts, axis=0)

        # ---- out-of-fold predictions for calibration (full solar cycle)
        print(f"out-of-fold predictions 2009-2021 for calibration ({kind}) ...", flush=True)
        tr_only = ds[ds.split == "train"]
        oof_x, oof_y = [], []
        for yr in OOF_YEARS:
            a, b = year_split(tr_only, yr)
            oof_x.append(score(fit_all(a), b)); oof_y.append(b[TARGET].values)

        # ---- final model(s) on all training years
        final = fit_all(train)
        val_raw = score(final, val)
        cal_x = np.concatenate(oof_x + [val_raw])
        cal_y = np.concatenate(oof_y + [val[TARGET].values])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(cal_x, cal_y)
        val_p = iso.predict(val_raw)

        thr = best_tss_threshold(val[TARGET].values, val_p)
        vrep = categorical(val[TARGET].values, val_p >= thr)
        vm = {"val_brier": brier(val[TARGET], val_p), "val_brier_raw": brier(val[TARGET], val_raw),
              "val_auc": roc_auc_score(val[TARGET], val_p), "val_logloss": log_loss(val[TARGET], val_p),
              "val_tss_fixed": vrep["TSS"], "threshold": thr}
        mlflow.log_metrics(vm)
        print("validation 2022:", {k: round(v, 4) for k, v in vm.items()})

        # ---- logistic-regression baseline (always saved for the scorecard)
        lr = final.get("lr") or make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              LogisticRegression(C=0.5, max_iter=3000)).fit(train[feats], train[TARGET])

        # ---- save artifacts
        (C.ARTIFACTS / "model.txt").unlink(missing_ok=True)
        if "tree" in final:
            final["tree"].save_model(str(C.ARTIFACTS / "model.txt"))
        joblib.dump(iso, C.ARTIFACTS / "calibrator.joblib")
        joblib.dump(lr, C.ARTIFACTS / "logreg.joblib")
        meta = {
            "kind": kind, "threshold_rule": rule,
            "features": feats, "lgb_config": cfg, "rounds": rounds, "threshold": thr,
            "climatology": clim, "persistence_table": pers_table,
            "train_end": C.TRAIN_END, "val_year": C.VAL_YEAR, "test_start": C.TEST_START,
            "horizon_h": C.HORIZON_H, "mlflow_run_id": run.info.run_id,
            "trained_at": pd.Timestamp.now("UTC").isoformat(),
            "validation": vm,
        }
        json.dump(meta, open(C.ARTIFACTS / "meta.json", "w"), indent=1)
        for f in ("model.txt", "meta.json", "region_rates.json", "selection.json"):
            if (C.ARTIFACTS / f).exists():
                mlflow.log_artifact(str(C.ARTIFACTS / f))
        print(f"done in {time.time() - t0:.0f}s; run {run.info.run_id}")


if __name__ == "__main__":
    main()
