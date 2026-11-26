"""Forecast verification metrics used by the space-weather community."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def bss(y, p, p_ref) -> float:
    """Brier skill score of p relative to a reference forecast (1 = perfect, 0 = no gain)."""
    return 1.0 - brier(y, p) / brier(y, p_ref)


def contingency(y, yhat):
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    tp = int(np.sum(y & yhat)); fp = int(np.sum(~y & yhat))
    fn = int(np.sum(y & ~yhat)); tn = int(np.sum(~y & ~yhat))
    return tp, fp, fn, tn


def categorical(y, yhat) -> dict:
    tp, fp, fn, tn = contingency(y, yhat)
    pod = tp / (tp + fn) if tp + fn else np.nan
    pofd = fp / (fp + tn) if fp + tn else np.nan
    far = fp / (tp + fp) if tp + fp else np.nan
    n = tp + fp + fn + tn
    exp = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / n
    hss = (tp + tn - exp) / (n - exp) if n != exp else np.nan
    return {"TSS": pod - pofd, "HSS": hss, "POD": pod, "FAR": far, "POFD": pofd,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def best_tss_threshold(y, p, grid=None) -> float:
    grid = np.linspace(0.02, 0.9, 89) if grid is None else grid
    scores = [categorical(y, p >= t)["TSS"] for t in grid]
    return float(grid[int(np.nanargmax(scores))])


def reliability(y, p, bins=10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    df = pd.DataFrame({"y": y, "p": p, "b": idx})
    g = df.groupby("b").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
    g["lo"], g["hi"] = edges[g.index], edges[g.index + 1]
    return g.reset_index(drop=True)


def full_report(y, p, threshold: float, p_clim: float, p_ref_persist=None) -> dict:
    y = np.asarray(y, int); p = np.asarray(p, float)
    out = {
        "n": int(len(y)), "base_rate": float(y.mean()),
        "Brier": brier(y, p),
        "BSS_clim": bss(y, p, np.full_like(p, p_clim)),
        "ROC_AUC": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan,
        "PR_AUC": float(average_precision_score(y, p)) if 0 < y.mean() < 1 else np.nan,
        "threshold": float(np.mean(threshold)),        # per-row thresholds allowed (adaptive rule)
    }
    if p_ref_persist is not None:
        out["BSS_persistence"] = bss(y, p, p_ref_persist)
    out.update(categorical(y, p >= threshold))
    return out


def block_bootstrap(df: pd.DataFrame, stat, block="27D", n=1000, seed=0) -> tuple[float, float]:
    """95% CI by resampling 27-day (one solar rotation) blocks, respecting autocorrelation."""
    rng = np.random.default_rng(seed)
    # resolution-independent (pandas 3 may store datetimes in us, not ns)
    days = np.asarray((df.index - df.index.min()) / pd.Timedelta(days=1))
    key = np.floor(days / pd.Timedelta(block).days).astype(int)
    codes = pd.factorize(key)[0]
    groups = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        s = df.iloc[np.concatenate([groups[i] for i in pick])]
        try:
            vals.append(stat(s))
        except ValueError:
            continue
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
