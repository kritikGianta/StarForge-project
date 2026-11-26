"""Training/serving skew check on real data.

Downloads the live SWPC 7-day X-ray feed, finds the hours that overlap the
science archive, computes features both ways with the same code, and reports
how far apart they are. Writes artifacts/skew_check.json.

    python -m heliosentry.skewcheck
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import requests

from . import config as C
from .features import flux_features, hourly_bins
from .live import parse_xrays


def run(live_json=None):
    js = live_json or requests.get(C.LIVE_XRAYS, timeout=30).json()
    live = parse_xrays(js)
    arch = pd.read_parquet(C.PROCESSED / "xrs_1m.parquet")
    arch = arch[arch.t >= live.t.min() - pd.Timedelta(days=4)]
    j = live.set_index("t").xrsb.to_frame("live").join(arch.set_index("t").xrsb.rename("arch"), how="inner").dropna()
    ratio = (j.live / j.arch)

    t0 = live.t.min() + pd.Timedelta(hours=72)               # need 72 h of history for every feature
    t1 = min(live.t.max(), arch.t.max()).floor("h")
    Ts = pd.date_range(t0.ceil("h"), t1, freq="3h")
    off = flux_features(hourly_bins(arch))
    diffs = []
    for T in Ts:
        on = flux_features(hourly_bins(live[live.t <= T], anchor=T)).loc[T]
        diffs.append((on - off.loc[T, on.index]).abs())
    d = pd.DataFrame(diffs)
    out = {
        "checked": pd.Timestamp.now("UTC").isoformat(),
        "window": [str(j.index.min()), str(j.index.max())],
        "overlap_minutes": int(len(j)),
        "flux_ratio_live_over_archive": {"median": float(ratio.median()), "p05": float(ratio.quantile(0.05)),
                                         "p95": float(ratio.quantile(0.95))},
        "n_issue_times": int(len(Ts)),
        "feature_abs_diff_dex": {c: {"median": float(d[c].median()), "max": float(d[c].max())} for c in d.columns},
        "max_level_feature_diff_dex": float(d[[c for c in d.columns if c.startswith("xr_") and "hours" not in c
                                               and "valid" not in c]].max().max()),
    }
    json.dump(out, open(C.ARTIFACTS / "skew_check.json", "w"), indent=1)
    print(f"overlap {out['overlap_minutes']} min, flux ratio median {out['flux_ratio_live_over_archive']['median']:.4f}; "
          f"{len(Ts)} issue times; worst feature diff {out['max_level_feature_diff_dex']:.3f} dex")
    print(d.max().round(3).to_string())
    return out


if __name__ == "__main__":
    run()
