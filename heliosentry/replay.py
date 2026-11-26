"""Pre-compute Storm Replay events (test period only) and global SHAP importance.

    python -m heliosentry.replay
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .model import Forecaster
from .explain import Explainer

EVENTS = [
    {"id": "may-2024", "when": "3–16 May 2024", "title": "The May 2024 superstorm",
     "subtitle": "AR 13664 · X8.6 · strongest geomagnetic storm in 20 years",
     "start": "2024-05-03", "end": "2024-05-16",
     "description": "Sunspot region 13664 grew into one of the most flare-productive regions of Solar Cycle 25. "
                    "Its flares and CMEs drove the G5 'Gannon' storm and auroras seen as far south as India."},
    {"id": "oct-2024", "when": "28 Sep – 6 Oct 2024", "title": "The X8.9 flare of 3 October",
     "subtitle": "AR 13842 · X7.0 and X8.9 within two days",
     "start": "2024-09-28", "end": "2024-10-06",
     "description": "Region 13842 produced the largest flare of the cycle so far (X8.9, X9.0 on NOAA's operational scale) "
                    "two days after an X7.0, causing strong HF radio blackouts over the dayside."},
    {"id": "nov-2025", "when": "7–16 Nov 2025", "title": "November 2025 X-flares",
     "subtitle": "AR 14274 · X5.1 and X4.0",
     "start": "2025-11-07", "end": "2025-11-16",
     "description": "Region 14274 rotated into view and fired a series of M and X flares, including an X5.1 on 11 November."},
    {"id": "feb-2026", "when": "27 Jan – 7 Feb 2026", "title": "February 2026 X8.1",
     "subtitle": "AR 14366 · X8.1 and X4.2 · 73 M-flares in a week",
     "start": "2026-01-27", "end": "2026-02-07",
     "description": "One of the most active weeks on record for Cycle 25: region 14366 produced an X8.1 on 1 February "
                    "and dozens of M-class flares."},
]


def build():
    ds = pd.read_parquet(C.PROCESSED / "dataset.parquet")
    fl = pd.read_parquet(C.PROCESSED / "flares.parquet")
    xrs = pd.read_parquet(C.PROCESSED / "xrs_1m.parquet", columns=["t", "xrsb"])
    fc = Forecaster()
    ex = Explainer(fc)
    out = C.ARTIFACTS / "replay"
    out.mkdir(exist_ok=True)
    index = []
    for ev in EVENTS:
        a, b = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"]) + pd.Timedelta(hours=23)
        X = ds.loc[a:b]
        if X.empty:
            print("skip", ev["id"]); continue
        p = fc.predict(X)
        drv = ex.drivers(X, k=3)
        thr_t = fc.alert_threshold(fl, X.index)
        hours = [{"t": t.isoformat() + "Z", "p": round(float(pi), 4), "level": C.risk_level(pi),
                  "thr": round(float(th), 4), "alert": bool(pi >= th), "y": int(yi), "drivers": d}
                 for t, pi, th, yi, d in zip(X.index, p, thr_t, X.y_m.values, drv)]
        f = xrs[(xrs.t >= a) & (xrs.t <= b + pd.Timedelta(hours=1))].set_index("t").xrsb
        f = f.resample("5min").max().dropna()
        evf = fl[(fl.peak >= a) & (fl.peak <= b + pd.Timedelta(hours=1)) & fl.is_m]
        # was there an alert in the 24 h before each flare (issued >= 1 h ahead)? vs persistence
        alert = pd.Series(p >= thr_t, index=X.index)
        pers = pd.Series(X.fl_nm_24h.values > 0, index=X.index)
        warned = warned_p = 0
        for pk in evf.peak:
            sl = (alert.index > pk - pd.Timedelta(hours=24)) & (alert.index <= pk - pd.Timedelta(hours=1))
            warned += int(alert[sl].any())
            warned_p += int(pers[sl].any())
        false_h = int((alert & (X.y_m.values == 0)).sum())
        stats = [
            {"label": "M / X flares", "value": f"{int(evf.is_m.sum())} / {int(evf.is_x.sum())}"},
            {"label": "Largest flare", "value": evf.sort_values("flux").cls.iloc[-1] if len(evf) else "–"},
            {"label": "Warned ≥1 h ahead (persistence)", "value": f"{warned}/{len(evf)} ({warned_p}/{len(evf)})"},
            {"label": "False-alarm hours", "value": f"{false_h} of {len(X)}"},
        ]
        rec = {**ev, "hours": hours, "stats": stats,
               "flux": {"t": [t.isoformat() + "Z" for t in f.index], "xrsb": [float(v) for v in f.values]},
               "flares": [{"peak": r.peak.isoformat() + "Z", "cls": r.cls, "flux": float(r.flux)} for r in evf.itertuples()]}
        json.dump(rec, open(out / f"{ev['id']}.json", "w"))
        index.append({k: ev[k] for k in ("id", "when", "title", "subtitle")})
        print(f"{ev['id']}: {len(hours)} h, {stats}")
    json.dump({"events": index}, open(out / "index.json", "w"), indent=1)

    # global importance on the test period
    test = ds[ds.split == "test"].sample(6000, random_state=0)
    imp = ex.global_importance(test)
    imp.to_json(C.ARTIFACTS / "importance.json", orient="records", indent=1)
    print(imp.head(10).to_string())


if __name__ == "__main__":
    build()
