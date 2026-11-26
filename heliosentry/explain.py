"""Per-forecast explanations: SHAP TreeExplainer -> plain-English drivers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import warnings

import shap

warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")

from .flares import flux_to_class


def _cls(logf):
    return flux_to_class(10 ** logf) if pd.notna(logf) else "n/a"


def _n(v):
    return "n/a" if pd.isna(v) else f"{int(round(v))}"


def _h(v):
    if pd.isna(v):
        return "n/a"
    if v >= 48:
        return f"{v / 24:.0f} days"
    return f"{v:.0f} h"


# feature -> (short label, sentence builder given the value)
DESCR = {
    "xr_now": ("Current X-ray level", lambda v: f"X-ray flux right now is {_cls(v)}"),
    "xr_max_1h": ("Peak flux, last hour", lambda v: f"peak X-ray flux in the last hour was {_cls(v)}"),
    "xr_max_3h": ("Peak flux, last 3 h", lambda v: f"peak X-ray flux in the last 3 h was {_cls(v)}"),
    "xr_max_6h": ("Peak flux, last 6 h", lambda v: f"peak X-ray flux in the last 6 h was {_cls(v)}"),
    "xr_max_24h": ("Peak flux, last 24 h", lambda v: f"peak X-ray flux in the last 24 h was {_cls(v)}"),
    "xr_max_72h": ("Peak flux, last 72 h", lambda v: f"peak X-ray flux in the last 3 days was {_cls(v)}"),
    "xr_mean_24h": ("Average flux, 24 h", lambda v: f"average X-ray level over 24 h is {_cls(v)}"),
    "xr_bg_24h": ("Background level", lambda v: f"X-ray background is {_cls(v)}"),
    "xr_bg_72h": ("Background, 3 days", lambda v: f"3-day X-ray background is {_cls(v)}"),
    "xr_excess": ("Flux above background", lambda v: f"flux is {10 ** v:.1f}x the background" if pd.notna(v) else "flux vs background n/a"),
    "xr_trend_1h": ("1-hour trend", lambda v: f"flux changed {10 ** v:.1f}x in the last hour" if pd.notna(v) else "1-h trend n/a"),
    "xr_trend_6h": ("6-hour trend", lambda v: f"flux changed {10 ** v:.1f}x over 6 h" if pd.notna(v) else "6-h trend n/a"),
    "xr_trend_24h": ("24-hour trend", lambda v: f"flux changed {10 ** v:.1f}x over 24 h" if pd.notna(v) else "24-h trend n/a"),
    "xr_std_6h": ("Flux variability", lambda v: f"X-ray variability over 6 h is {'high' if v > 0.3 else 'moderate' if v > 0.1 else 'low'}"),
    "xr_ratio": ("Spectral hardness", lambda v: f"X-ray hardness ratio is {10 ** v:.3f} (hotter plasma when higher)" if pd.notna(v) else "hardness n/a"),
    "xr_hours_c_24h": ("Hours at C-level", lambda v: f"{_n(v)} of the last 24 h reached C-class flux"),
    "xr_hours_m_72h": ("Hours at M-level", lambda v: f"{_n(v)} of the last 72 h reached M-class flux"),
    "xr_valid_24h": ("Data coverage", lambda v: f"{v * 100:.0f}% of the last 24 h has valid data"),
    "fl_nc_24h": ("C flares, 24 h", lambda v: f"{_n(v)} C-class or stronger flares in the last 24 h"),
    "fl_nc_72h": ("C flares, 72 h", lambda v: f"{_n(v)} C-class or stronger flares in the last 3 days"),
    "fl_nm_24h": ("M flares, 24 h", lambda v: f"{_n(v)} M-class or stronger flares in the last 24 h"),
    "fl_nm_72h": ("M flares, 72 h", lambda v: f"{_n(v)} M-class or stronger flares in the last 3 days"),
    "fl_nm_27d": ("M flares, 27 days", lambda v: f"{_n(v)} M-class flares in the last solar rotation (27 days)"),
    "fl_nm_81d": ("M flares, 81 days", lambda v: f"{_n(v)} M-class flares in the last 3 rotations"),
    "fl_nx_72h": ("X flares, 72 h", lambda v: f"{_n(v)} X-class flares in the last 3 days"),
    "fl_nx_27d": ("X flares, 27 days", lambda v: f"{_n(v)} X-class flares in the last 27 days"),
    "fl_hours_since_c": ("Time since C flare", lambda v: f"last C-class flare was {_h(v)} ago"),
    "fl_hours_since_m": ("Time since M flare", lambda v: f"last M-class flare was {_h(v)} ago"),
    "fl_hours_since_x": ("Time since X flare", lambda v: f"last X-class flare was {_h(v)} ago"),
    "ar_n": ("Sunspot regions", lambda v: f"{_n(v)} numbered sunspot regions on the disk"),
    "ar_area_total": ("Total spot area", lambda v: f"total sunspot area is {_n(v)} millionths of the hemisphere"),
    "ar_area_max": ("Largest region", lambda v: f"largest region covers {_n(v)} millionths"),
    "ar_spots": ("Number of spots", lambda v: f"{_n(v)} individual sunspots"),
    "ar_extent_max": ("Region extent", lambda v: f"largest region spans {_n(v)} degrees"),
    "ar_n_bg": ("Complex regions", lambda v: f"{_n(v)} magnetically complex (beta-gamma or worse) regions"),
    "ar_n_delta": ("Delta-spot regions", lambda v: f"{_n(v)} regions with a delta spot (most flare-prone)"),
    "ar_mag_max": ("Magnetic complexity", lambda v: f"most complex magnetic class score is {_n(v)} of 5"),
    "ar_zur_max": ("Zurich class", lambda v: f"most evolved sunspot group is Zurich type {'ABCDEF'[int(v)] if pd.notna(v) and int(v) < 6 else 'n/a'}"),
    "ar_pen_max": ("Penumbra size", lambda v: f"largest penumbra category is {'XRSAHK'[int(v)] if pd.notna(v) and int(v) < 6 else 'n/a'}"),
    "ar_comp_max": ("Spot compactness", lambda v: f"spot distribution is {['single', 'open', 'intermediate', 'compact'][int(v)] if pd.notna(v) and int(v) < 4 else 'n/a'}"),
    "ar_lam_sum": ("McIntosh flare rate", lambda v: f"sunspot classes historically produce {v:.2f} M-flares per day" if pd.notna(v) else "McIntosh rate n/a"),
    "ar_lam_max": ("Most flare-prone region", lambda v: f"the most flare-prone region historically gives a {(1 - np.exp(-v)) * 100:.0f}% daily M-flare chance" if pd.notna(v) else "n/a"),
    "ar_p_mcintosh": ("McIntosh probability", lambda v: f"sunspot classification alone implies a {v * 100:.0f}% M-flare chance" if pd.notna(v) else "n/a"),
    "ar_area_27d": ("27-day spot area", lambda v: f"average spot area over the last rotation is {_n(v)} millionths"),
    "ar_lam_27d": ("27-day activity", lambda v: f"solar-rotation activity level is {v:.2f} M-flares/day" if pd.notna(v) else "n/a"),
    "ar_age_h": ("Region report age", lambda v: f"sunspot report is {_h(v)} old"),
}


class Explainer:
    """Per-feature contributions in log-odds.

    Tree model: exact TreeSHAP. Logistic regression: the linear model's exact
    SHAP values, coef * standardised value (relative to the training mean).
    Ensemble: the average of the two members' contributions."""

    def __init__(self, fc):
        self.features = fc.features
        self.tree = shap.TreeExplainer(fc.model) if fc.uses_tree else None
        self.lr = None
        if fc.uses_lr:
            steps = dict(fc.lr.named_steps)
            self.lr = (steps["simpleimputer"], steps["standardscaler"], steps["logisticregression"].coef_[0])

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.tree is not None:
            sv = self.tree.shap_values(X[self.features])
            parts.append(np.asarray(sv[1] if isinstance(sv, list) else sv))
        if self.lr is not None:
            imp, sc, coef = self.lr
            z = sc.transform(imp.transform(X[self.features]))
            parts.append(z * coef)
        return np.mean(parts, axis=0)

    def drivers(self, X: pd.DataFrame, k: int = 4) -> list[list[dict]]:
        sv = self.shap_values(X)
        out = []
        for i in range(len(X)):
            row = X.iloc[i]
            order = np.argsort(-np.abs(sv[i]))[:k]
            items = []
            for j in order:
                f = self.features[j]
                label, sent = DESCR.get(f, (f, lambda v, f=f: f"{f} = {v}"))
                v = row[f]
                items.append({
                    "feature": f, "label": label,
                    "value": None if pd.isna(v) else float(v),
                    "impact": float(sv[i, j]),
                    "direction": "raises" if sv[i, j] > 0 else "lowers",
                    "text": sent(v)[0].upper() + sent(v)[1:],
                })
            out.append(items)
        return out

    def global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        sv = self.shap_values(X)
        imp = pd.DataFrame({"feature": self.features, "mean_abs_shap": np.abs(sv).mean(0)})
        imp["label"] = imp.feature.map(lambda f: DESCR.get(f, (f,))[0])
        return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
