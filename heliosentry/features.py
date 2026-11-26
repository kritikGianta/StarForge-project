"""Feature engineering shared by training (30 years) and the live service.

Rule: every feature for issue time T uses only data available at or before T.
The same functions run offline (hourly grid anchored at midnight) and online
(bins anchored at "now"), so there is no training/serving skew.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

H = pd.Timedelta(hours=1)

# --------------------------------------------------------------- X-ray flux

def hourly_bins(flux: pd.DataFrame, anchor: pd.Timestamp | None = None) -> pd.DataFrame:
    """1-minute flux -> hourly bins (T-1h, T], labelled by their end time T."""
    f = flux.set_index("t")[["xrsa", "xrsb"]].astype("float64")
    f = f[(f.xrsb > 0)]
    lb = np.log10(f["xrsb"])
    la = np.log10(f["xrsa"].where(f["xrsa"] > 0))
    origin = anchor if anchor is not None else "start_day"
    kw = dict(rule="h", closed="right", label="right", origin=origin)
    g = pd.DataFrame({"lb": lb, "la": la}).resample(**kw)
    out = pd.DataFrame({
        "lb_max": g["lb"].max(),
        "lb_min": g["lb"].min(),
        "lb_mean": g["lb"].mean(),
        "lb_last": g["lb"].last(),
        "la_mean": g["la"].mean(),
        "n": g["lb"].count(),
    })
    full = pd.date_range(out.index.min(), out.index.max(), freq="h")
    return out.reindex(full)


def flux_features(hb: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=hb.index)
    mean = hb["lb_mean"]
    x["xr_now"] = hb["lb_last"]
    x["xr_max_1h"] = hb["lb_max"]
    for w in (3, 6, 24, 72):
        x[f"xr_max_{w}h"] = hb["lb_max"].rolling(w, min_periods=1).max()
    x["xr_mean_24h"] = mean.rolling(24, min_periods=6).mean()
    x["xr_bg_24h"] = mean.rolling(24, min_periods=6).quantile(0.1)
    x["xr_bg_72h"] = mean.rolling(72, min_periods=12).quantile(0.1)
    x["xr_excess"] = x["xr_now"] - x["xr_bg_24h"]
    x["xr_trend_1h"] = mean - mean.shift(1)
    x["xr_trend_6h"] = mean - mean.shift(6)
    x["xr_trend_24h"] = mean - mean.shift(24)
    x["xr_std_6h"] = mean.rolling(6, min_periods=3).std()
    # NB: the XRS-A/XRS-B hardness ratio was dropped: live SWPC XRS-A differs from the
    # science archive by ~0.4 dex at quiet levels (verified 19-22 Nov 2026), which
    # would create training/serving skew. All remaining features agree within 0.04 dex.
    x["xr_hours_c_24h"] = (hb["lb_max"] >= -6).astype(float).rolling(24, min_periods=1).sum()
    x["xr_hours_m_72h"] = (hb["lb_max"] >= -5).astype(float).rolling(72, min_periods=1).sum()
    x["xr_valid_24h"] = hb["n"].fillna(0).rolling(24, min_periods=1).sum() / 1440.0
    return x


# --------------------------------------------------------------- flare history

def flare_features(flares: pd.DataFrame, T: pd.DatetimeIndex) -> pd.DataFrame:
    t = T.values.astype("datetime64[ns]")
    x = pd.DataFrame(index=T)
    sets = {
        "c": flares.loc[flares.is_c, "peak"].values.astype("datetime64[ns]"),
        "m": flares.loc[flares.is_m, "peak"].values.astype("datetime64[ns]"),
        "x": flares.loc[flares.is_x, "peak"].values.astype("datetime64[ns]"),
    }
    windows = {"c": [24, 72], "m": [24, 72, 27 * 24, 81 * 24], "x": [72, 27 * 24]}
    for k, ws in windows.items():
        p = np.sort(sets[k])
        hi = np.searchsorted(p, t, side="right")
        for w in ws:
            lo = np.searchsorted(p, t - np.timedelta64(w, "h"), side="right")
            name = f"fl_n{k}_{w}h" if w < 24 * 7 else f"fl_n{k}_{w // 24}d"
            x[name] = (hi - lo).astype(float)
        if len(p) == 0:
            last = np.full(len(t), np.datetime64("NaT", "ns"))
        else:
            last = np.where(hi > 0, p[np.maximum(hi - 1, 0)], np.datetime64("NaT", "ns"))
        since = (t - last) / np.timedelta64(1, "h")
        cap = {"c": 240.0, "m": 2000.0, "x": 8000.0}[k]
        x[f"fl_hours_since_{k}"] = np.where(np.isnan(since), cap, np.minimum(since, cap))
    return x


# --------------------------------------------------------------- sunspot regions

ZURICH = {"A": 0, "B": 1, "C": 2, "H": 2, "D": 3, "E": 4, "F": 5}
PENUMBRA = {"X": 0, "R": 1, "S": 2, "A": 3, "H": 4, "K": 5}
COMPACT = {"X": 0, "O": 1, "I": 2, "C": 3}


@dataclass
class RegionRates:
    """Per-class M-flare Poisson rates learned from the training years only."""
    mcintosh: dict
    zurich: dict
    mag: dict
    global_rate: float

    def region_lambda(self, mc: str, mag: str) -> float:
        lm = self.mcintosh.get(mc, self.zurich.get(mc[:1], self.global_rate))
        lg = self.mag.get(mag, self.global_rate)
        return float(np.sqrt(lm * lg))          # geometric blend of the two experts

    def to_json(self, path):
        json.dump(self.__dict__, open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path):
        return cls(**json.load(open(path)))


def fit_region_rates(srs: pd.DataFrame, flares: pd.DataFrame, end: str, k: float = 20.0) -> RegionRates:
    s = srs[srs.available <= pd.Timestamp(end)].copy()
    fm = flares[flares.is_m & flares.region.notna()].copy()
    fm["available"] = (fm.peak - pd.Timedelta(minutes=30)).dt.floor("D") + pd.Timedelta(minutes=30)
    cnt = fm.groupby(["available", "region"]).size().rename("nm").reset_index()
    cnt["region"] = cnt.region.astype(int)
    s = s.merge(cnt, on=["available", "region"], how="left").fillna({"nm": 0})
    g = s.nm.sum() / len(s)

    def shrink(col, prior):
        agg = s.groupby(col)["nm"].agg(["sum", "count"])
        return {i: float((r["sum"] + k * prior(i)) / (r["count"] + k)) for i, r in agg.iterrows()}

    s["z"] = s.mcintosh.str[0]
    zur = shrink("z", lambda i: g)
    mc = shrink("mcintosh", lambda i: zur.get(i[0], g))
    mag = shrink("mag", lambda i: g)
    return RegionRates(mcintosh=mc, zurich=zur, mag=mag, global_rate=float(g))


def region_table(srs: pd.DataFrame, rates: RegionRates) -> pd.DataFrame:
    r = srs.copy()
    r["lam"] = [rates.region_lambda(m, g) for m, g in zip(r.mcintosh, r.mag)]
    r["p_m"] = 1 - np.exp(-r["lam"])
    return r


def region_daily(srs: pd.DataFrame, srs_days: pd.DataFrame, rates: RegionRates) -> pd.DataFrame:
    """One row per SRS issue time with aggregated sunspot-region features."""
    r = region_table(srs, rates)
    r["delta"] = r.mag.str.contains("DELTA")
    r["zur"] = r.mcintosh.str[0].map(ZURICH)
    r["pen"] = r.mcintosh.str[1].map(PENUMBRA)
    r["comp"] = r.mcintosh.str[2].map(COMPACT)
    agg = r.groupby("available").agg(
        ar_n=("region", "size"),
        ar_area_total=("area", "sum"),
        ar_area_max=("area", "max"),
        ar_spots=("nspots", "sum"),
        ar_extent_max=("extent", "max"),
        ar_n_bg=("mag_score", lambda v: float((v >= 3).sum())),
        ar_n_delta=("delta", "sum"),
        ar_mag_max=("mag_score", "max"),
        ar_zur_max=("zur", "max"),
        ar_pen_max=("pen", "max"),
        ar_comp_max=("comp", "max"),
        ar_lam_sum=("lam", "sum"),
        ar_lam_max=("lam", "max"),
    )
    days = pd.DatetimeIndex(srs_days["available"]).sort_values().unique()
    agg = agg.reindex(days)
    zero_cols = [c for c in agg.columns]
    agg[zero_cols] = agg[zero_cols].fillna(0.0)          # issued, but no spotted regions
    agg["ar_p_mcintosh"] = 1 - np.exp(-agg["ar_lam_sum"])
    agg["ar_area_27d"] = agg["ar_area_total"].rolling(27, min_periods=1).mean()
    agg["ar_lam_27d"] = agg["ar_lam_sum"].rolling(27, min_periods=1).mean()
    agg.index.name = "available"
    return agg.astype(float)


def region_features(daily: pd.DataFrame, T: pd.DatetimeIndex) -> pd.DataFrame:
    left = pd.DataFrame({"T": T})
    right = daily.reset_index()
    m = pd.merge_asof(left.sort_values("T"), right, left_on="T", right_on="available",
                      direction="backward", tolerance=pd.Timedelta(days=3))
    m["ar_age_h"] = (m["T"] - m["available"]) / H
    return m.drop(columns=["available"]).set_index("T").reindex(T)


# --------------------------------------------------------------- assembly

def build_features(flux1m: pd.DataFrame, flares: pd.DataFrame, region_day: pd.DataFrame,
                   T: pd.DatetimeIndex, anchor: pd.Timestamp | None = None) -> pd.DataFrame:
    hb = hourly_bins(flux1m, anchor)
    ff = flux_features(hb).reindex(T)
    fl = flare_features(flares, T)
    ar = region_features(region_day, T)
    X = pd.concat([ff, fl, ar], axis=1)
    X.index.name = "T"
    return X


def labels(flares: pd.DataFrame, T: pd.DatetimeIndex, horizon_h: int = C.HORIZON_H) -> pd.DataFrame:
    t = T.values.astype("datetime64[ns]")
    out = pd.DataFrame(index=T)
    for k, col in (("y_m", "is_m"), ("y_x", "is_x")):
        p = np.sort(flares.loc[flares[col], "peak"].values.astype("datetime64[ns]"))
        lo = np.searchsorted(p, t, side="right")
        hi = np.searchsorted(p, t + np.timedelta64(horizon_h, "h"), side="right")
        out[k] = (hi > lo).astype(int)
    return out


def recent_rate(flares: pd.DataFrame, T: pd.DatetimeIndex, days: int = 27) -> np.ndarray:
    """Recent M-flare base rate known at T: share of hourly issue times t in
    (T - days, T - 24h] whose own 24-h window contained an M+ flare. Every such
    window ends by T, so this uses no future information. Used as an adaptive
    alert threshold (for calibrated forecasts TSS peaks at the base rate)."""
    T = pd.DatetimeIndex(T)
    off = T[0] - T[0].floor("h")
    grid = pd.date_range(T.min().floor("h") - pd.Timedelta(days=days), T.max().floor("h"), freq="h") + off
    y = labels(flares, grid)["y_m"].astype(float)
    W = days * 24 - C.HORIZON_H
    r = y.rolling(W, min_periods=W // 2).mean().shift(C.HORIZON_H)
    return r.reindex(T).to_numpy()
