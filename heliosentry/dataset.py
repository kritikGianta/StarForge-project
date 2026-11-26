"""Build the time-ordered hourly dataset: features at T, label = M+ flare in (T, T+24h].

    python -m heliosentry.dataset            # parse raw -> processed -> dataset.parquet
"""
from __future__ import annotations

import sys

import pandas as pd

from . import config as C
from . import flares as F
from . import srs as S
from . import xrs as X
from .features import build_features, fit_region_rates, labels, region_daily

EMBARGO = pd.Timedelta(hours=C.HORIZON_H)


def split_of(T: pd.DatetimeIndex) -> pd.Series:
    """train <= 2021, val = 2022, test >= 2023, with a 24 h embargo before each
    boundary so no training label window overlaps the next period."""
    s = pd.Series("drop", index=T)
    train_end = pd.Timestamp(C.TRAIN_END)
    val_start = pd.Timestamp(f"{C.VAL_YEAR}-01-01")
    test_start = pd.Timestamp(C.TEST_START)
    s[T <= train_end - EMBARGO] = "train"
    s[(T >= val_start) & (T <= test_start - EMBARGO - pd.Timedelta(hours=1))] = "val"
    s[T >= test_start] = "test"
    return s


def load_processed():
    fl = pd.read_parquet(C.PROCESSED / "flares.parquet")
    srs = pd.read_parquet(C.PROCESSED / "srs_regions.parquet")
    days = pd.read_parquet(C.PROCESSED / "srs_days.parquet")
    xrs = pd.read_parquet(C.PROCESSED / "xrs_1m.parquet")
    return fl, srs, days, xrs


def build(reparse: bool = True) -> pd.DataFrame:
    if reparse:
        F.build()
        S.build()
        X.build()
    fl, srs, days, xrs = load_processed()

    rates = fit_region_rates(srs, fl, C.TRAIN_END)          # training years only
    rates.to_json(C.ARTIFACTS / "region_rates.json")
    daily = region_daily(srs, days, rates)
    daily.to_parquet(C.PROCESSED / "region_daily.parquet")

    last = min(fl.peak.max(), xrs.t.max()).floor("h") - pd.Timedelta(hours=C.HORIZON_H)
    T = pd.date_range(C.START, last, freq="h")
    feats = build_features(xrs, fl, daily, T)
    ys = labels(fl, T)
    ds = feats.join(ys)
    ds["split"] = split_of(T).values
    ds = ds[ds.split != "drop"]
    ds.to_parquet(C.PROCESSED / "dataset.parquet")

    print(f"dataset: {len(ds):,} hourly rows x {feats.shape[1]} features "
          f"({ds.index.min():%Y-%m-%d} .. {ds.index.max():%Y-%m-%d})")
    print(ds.groupby("split")["y_m"].agg(["size", "mean"]).rename(columns={"mean": "M+ rate"}))
    return ds


if __name__ == "__main__":
    build(reparse="--no-reparse" not in sys.argv)
