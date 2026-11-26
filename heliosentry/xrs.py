"""Merge GOES-8..19 science-quality 1-minute XRS files into one continuous series.

For each UTC day the "primary" satellite is the one NOAA's own composite flare
report used that day (forward-filled over quiet days). Minutes where the
primary has no good data are filled from the other satellites, newest first.
Output: data/processed/xrs_1m.parquet with columns t, xrsa, xrsb, sat.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C


def _sat_files() -> dict[int, str]:
    out = {}
    for p in sorted((C.RAW / "xrs").glob("sci_xrsf-l2-avg1m_g*_s*.nc")):
        g = int(re.search(r"_g(\d{2})_", p.name).group(1))
        out[g] = p
    return out


def _bad_mask(var) -> tuple[int, int]:
    """Bit mask of unusable flags, read from the file's own flag_meanings
    (the bit layout differs between satellite generations). Returns (mask, nan_value)."""
    vals = [int(v) for v in np.atleast_1d(var.attrs.get("flag_values", var.attrs.get("flag_masks", [])))]
    names = str(var.attrs.get("flag_meanings", "")).split()
    mask = 0
    for v, n in zip(vals, names):
        if re.search(r"eclips|bad|missing|temperature", n):
            mask |= v
    return mask or (1 | 2 | 4), mask or 4


def load_satellite(path, g: int) -> pd.DataFrame:
    import xarray as xr          # only needed when rebuilding from raw netCDF
    ds = xr.open_dataset(path)
    fa = "xrsa_flags" if "xrsa_flags" in ds else "xrsa_flag"
    fb = "xrsb_flags" if "xrsb_flags" in ds else "xrsb_flag"
    bad, nanv = _bad_mask(ds[fb])
    t = pd.to_datetime(ds["time"].values)
    a = ds["xrsa_flux"].values.astype("float32")
    b = ds["xrsb_flux"].values.astype("float32")
    qa = np.nan_to_num(ds[fa].values, nan=nanv).astype("int64")
    qb = np.nan_to_num(ds[fb].values, nan=nanv).astype("int64")
    ds.close()
    a[(qa & bad) != 0] = np.nan
    b[(qb & bad) != 0] = np.nan
    a[~(a > 0)] = np.nan
    b[~(b > 0)] = np.nan
    df = pd.DataFrame({"xrsa": a, "xrsb": b}, index=t.floor("min"))
    df = df[~df.index.duplicated()]
    return df.dropna(how="all")


def daily_primary(index: pd.DatetimeIndex) -> pd.Series:
    """Primary satellite per day, from the flare report's 'xrsb_irrad_source'."""
    fl = pd.read_parquet(C.PROCESSED / "flares.parquet", columns=["peak", "source"])
    fl["day"] = fl.peak.dt.floor("D")
    fl["sat"] = fl.source.str.extract(r"(\d+)").astype(float)
    prim = fl.groupby("day")["sat"].agg(lambda s: s.mode().iloc[0])
    days = pd.date_range(index.min().floor("D"), index.max().floor("D"), freq="D")
    return prim.reindex(days).ffill().bfill().astype(int)


def build() -> pd.DataFrame:
    files = _sat_files()
    if not files:
        raise FileNotFoundError("run `python -m heliosentry.download xrs` first")
    sats = {}
    for g, p in files.items():
        sats[g] = load_satellite(p, g)
        s = sats[g]
        print(f"  GOES-{g:02d}: {len(s):>9,} min  {s.index.min():%Y-%m-%d} .. {s.index.max():%Y-%m-%d}")

    t0 = pd.Timestamp(C.START) - pd.Timedelta(days=90)     # history for 81-day features
    t1 = max(s.index.max() for s in sats.values())
    idx = pd.date_range(t0, t1, freq="min")
    prim = daily_primary(idx)
    prim_min = prim.reindex(idx.floor("D")).to_numpy()

    A = np.full(len(idx), np.nan, dtype="float32")
    B = np.full(len(idx), np.nan, dtype="float32")
    SAT = np.zeros(len(idx), dtype="int8")
    pos = {g: idx.get_indexer(s.index) for g, s in sats.items()}

    # 1) primary satellite of the day
    for g, s in sats.items():
        p = pos[g]
        ok = p >= 0
        p, sb, sa = p[ok], s["xrsb"].to_numpy()[ok], s["xrsa"].to_numpy()[ok]
        use = (prim_min[p] == g) & ~np.isnan(sb)
        B[p[use]], A[p[use]], SAT[p[use]] = sb[use], sa[use], g
    # 2) fill remaining gaps, newest satellite first
    for g in sorted(sats, reverse=True):
        s = sats[g]
        p = pos[g]
        ok = p >= 0
        p, sb, sa = p[ok], s["xrsb"].to_numpy()[ok], s["xrsa"].to_numpy()[ok]
        use = np.isnan(B[p]) & ~np.isnan(sb)
        B[p[use]], A[p[use]], SAT[p[use]] = sb[use], sa[use], g

    out = pd.DataFrame({"t": idx, "xrsa": A, "xrsb": B, "sat": SAT})
    out = out[out.sat > 0].reset_index(drop=True)
    out.to_parquet(C.PROCESSED / "xrs_1m.parquet", index=False)
    cov = len(out) / len(idx)
    print(f"xrs composite: {len(out):,} minutes, coverage {cov:.1%}, "
          f"{out.t.min():%Y-%m-%d} .. {out.t.max():%Y-%m-%d}")
    return out


if __name__ == "__main__":
    build()
