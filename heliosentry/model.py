"""Trained forecaster (model(s) + calibrator + alert rule), shared by evaluation,
replay and the live API.

kind:
  lgb          LightGBM
  lgb_mono     LightGBM with physics-based monotone constraints
  logreg       logistic regression
  ens_lr_lgb   mean of LightGBM and logistic-regression probabilities
  ens_lr_mono  mean of monotone LightGBM and logistic-regression probabilities
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C


class Forecaster:
    def __init__(self, art=C.ARTIFACTS):
        self.meta = json.load(open(art / "meta.json"))
        self.features = self.meta["features"]
        self.kind = self.meta.get("kind", "lgb")
        self.model = lgb.Booster(model_file=str(art / "model.txt")) if (art / "model.txt").exists() else None
        self.lr = joblib.load(art / "logreg.joblib") if (art / "logreg.joblib").exists() else None
        self.cal = joblib.load(art / "calibrator.joblib")
        self.threshold = self.meta["threshold"]
        self.rule = self.meta.get("threshold_rule", "fixed")

    @property
    def uses_tree(self):
        return self.kind in ("lgb", "lgb_mono", "ens_lr_lgb", "ens_lr_mono")

    @property
    def uses_lr(self):
        return self.kind in ("logreg", "ens_lr_lgb", "ens_lr_mono")

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.uses_tree:
            parts.append(self.model.predict(X[self.features]))
        if self.uses_lr:
            parts.append(self.lr.predict_proba(X[self.features])[:, 1])
        return np.mean(parts, axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.cal.predict(self.raw(X))

    def alert_threshold(self, flares: pd.DataFrame, T) -> np.ndarray:
        """Decision threshold per issue time (see `threshold_rule`)."""
        T = pd.DatetimeIndex(T)
        return threshold_rule(self.rule, flares, T, self.threshold)


def threshold_rule(rule: str, flares: pd.DataFrame, T: pd.DatetimeIndex, fixed: float,
                   rate: np.ndarray | None = None) -> np.ndarray:
    """Alert threshold rules.

    fixed      the TSS-optimal threshold from the validation period
    rate{d}    the M-flare base rate of the last d days (TSS-optimal for a calibrated forecast)
    rate{d}c   same, clipped to [0.05, 0.60] so quiet periods do not alert on every hour
    blend{d}   average of rate{d} and the fixed threshold
    """
    import re
    if rule == "fixed":
        return np.full(len(T), fixed)
    m = re.fullmatch(r"(rate|blend)(\d+)(c?)", rule)
    if not m:
        raise ValueError(f"unknown threshold rule {rule}")
    kind, days, clip = m.group(1), int(m.group(2)), m.group(3)
    if rate is None:
        from .features import recent_rate
        rate = recent_rate(flares, T, days)
    r = np.where(np.isnan(rate), fixed, rate)
    if kind == "blend":
        r = 0.5 * r + 0.5 * fixed
    if clip:
        r = np.clip(r, 0.05, 0.60)
    return r
