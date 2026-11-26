"""Parse NOAA/USAF Solar Region Summaries (SRS) into a per-region table.

Each SRS is issued at 00:30 UTC and describes sunspot regions as of 24:00 UTC
the previous day. A forecast may only use an SRS once it has been issued, so
every row carries `available` = issue time.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import config as C

LINE = re.compile(
    r"^\s*(\d{1,5})\s+([NS])(\d{2})([EW])(\d{2})\s+(\d{1,3})\s+(\d{1,4})\s+([A-Z]{3})\s+(\d{1,3})\s+(\d{1,3})\s+([A-Z-]+)",
    re.I,
)

MAG_SCORE = {  # Hale/Mount Wilson magnetic class -> complexity score
    "ALPHA": 1, "BETA": 2, "GAMMA": 3, "BETA-GAMMA": 3,
    "BETA-DELTA": 4, "GAMMA-DELTA": 4, "BETA-GAMMA-DELTA": 5,
}


def _norm_mag(s: str) -> str:
    s = s.upper().strip("-")
    return {"B-G": "BETA-GAMMA", "B-G-D": "BETA-GAMMA-DELTA"}.get(s, s)


def parse_text(text: str, issued: datetime) -> list[dict]:
    rows, in_sec = [], False
    for line in text.splitlines():
        u = line.strip().upper()
        if u.startswith("I.") and "SUNSPOT" in u:
            in_sec = True
            continue
        if in_sec and (u.startswith("IA.") or u.startswith("II.")):
            break
        if not in_sec:
            continue
        m = LINE.match(line)
        if not m:
            continue
        nmbr, ns, lat, ew, lon, lo, area, z, ll, nn, mag = m.groups()
        lat = int(lat) * (1 if ns.upper() == "N" else -1)
        lon = int(lon) * (-1 if ew.upper() == "E" else 1)   # east of CM negative
        mag = _norm_mag(mag)
        rows.append({
            "available": issued,
            "region": int(nmbr) % 10000,
            "lat": lat, "lon": lon,
            "area": int(area), "mcintosh": z.upper(),
            "extent": int(ll), "nspots": int(nn),
            "mag": mag, "mag_score": MAG_SCORE.get(mag, 2),
        })
    return rows


def parse_file(path: Path) -> list[dict]:
    d = datetime.strptime(path.name[:8], "%Y%m%d")
    issued = d + timedelta(minutes=30)
    return parse_text(path.read_text(errors="ignore"), issued)


def build() -> pd.DataFrame:
    files = sorted((C.RAW / "srs").rglob("*SRS.txt"))
    rows, days = [], []
    for p in files:
        r = parse_file(p)
        rows.extend(r)
        days.append(datetime.strptime(p.name[:8], "%Y%m%d") + timedelta(minutes=30))
    df = pd.DataFrame(rows)
    df.to_parquet(C.PROCESSED / "srs_regions.parquet", index=False)
    # also keep the list of issue times (days with zero spotted regions matter)
    pd.DataFrame({"available": days}).to_parquet(C.PROCESSED / "srs_days.parquet", index=False)
    print(f"srs: {len(files):,} files, {len(df):,} region-days, "
          f"{df.region.nunique():,} regions, {df.mcintosh.nunique()} McIntosh classes")
    return df


if __name__ == "__main__":
    build()
