"""Composite GOES flare report -> clean flare table (the source of labels)."""
from __future__ import annotations

import pandas as pd

from . import config as C

CLASS_BASE = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}


def class_to_flux(cls: str) -> float:
    """'M2.4' -> 2.4e-5 W/m^2."""
    try:
        return CLASS_BASE[cls[0].upper()] * float(cls[1:])
    except (KeyError, ValueError, IndexError, TypeError):
        return float("nan")


def flux_to_class(f: float) -> str:
    if not f or f != f or f <= 0:
        return "-"
    for letter, base in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)):
        if f >= base:
            return f"{letter}{f / base:.1f}"
    return f"A{f / 1e-8:.1f}"


def load_flares(path=None) -> pd.DataFrame:
    path = path or C.RAW / "flare_report.csv"
    df = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "peak": pd.to_datetime(df["time"]),
        "start": pd.to_datetime(df["start_time"]),
        "end": pd.to_datetime(df["end_time"]),
        "cls": df["flare_class"].astype(str),
        "flux": df["xrsb_irrad"].astype(float),
        "region": pd.to_numeric(df["active_region"], errors="coerce").astype("Int64"),
        "source": df["xrsb_irrad_source"].astype(str),
    })
    # fall back to the class string where the peak flux is missing
    miss = out["flux"].isna()
    if miss.any():
        out.loc[miss, "flux"] = out.loc[miss, "cls"].map(class_to_flux).astype(float).values
    out = out.dropna(subset=["peak", "flux"]).sort_values("peak").reset_index(drop=True)
    out["is_c"] = out["flux"] >= 1e-6
    out["is_m"] = out["flux"] >= C.M_FLUX
    out["is_x"] = out["flux"] >= C.X_FLUX
    return out


def build() -> pd.DataFrame:
    fl = load_flares()
    fl.to_parquet(C.PROCESSED / "flares.parquet", index=False)
    print(f"flares: {len(fl):,} rows, {int(fl.is_m.sum()):,} M+, {int(fl.is_x.sum())} X "
          f"({fl.peak.min():%Y-%m-%d} .. {fl.peak.max():%Y-%m-%d})")
    return fl


if __name__ == "__main__":
    build()
