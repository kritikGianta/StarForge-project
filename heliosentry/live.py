"""Live forecasting: poll NOAA SWPC, compute the same features, predict, explain.

Every successful download is cached to disk; if NOAA is unreachable the
service falls back to the last cached data and marks the forecast as stale.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from . import config as C
from .model import Forecaster
from .explain import Explainer
from .features import RegionRates, build_features, region_daily, region_table
from .srs import parse_text

CACHE = C.DATA / "live_cache"
SEED = C.ARTIFACTS / "live_seed"           # committed copy for a cold start with no internet
CACHE.mkdir(parents=True, exist_ok=True)
SRS_TXT = f"{C.SWPC}/text/srs.txt"
ENDPOINTS = {
    "xrays": C.LIVE_XRAYS,
    "flares": C.LIVE_FLARES,
    "regions": C.LIVE_REGIONS,
    "probs": C.LIVE_PROBS,
    "srs": SRS_TXT,
}


def _fetch(name: str, url: str, timeout=20):
    """Return (payload, from_cache). Writes successful downloads to the cache."""
    path = CACHE / (name + (".txt" if name == "srs" else ".json"))
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "HelioSentry/1.0"})
        r.raise_for_status()
        path.write_bytes(r.content)
        return (r.text if name == "srs" else r.json()), False
    except Exception:
        for p in (path, SEED / path.name):
            if p.exists():
                txt = p.read_text()
                return (txt if name == "srs" else json.loads(txt)), True
        raise


# ------------------------------------------------------------------ parsers

def parse_xrays(js) -> pd.DataFrame:
    df = pd.DataFrame(js)
    df["t"] = pd.to_datetime(df["time_tag"]).dt.tz_localize(None).dt.floor("min")
    df = df.pivot_table(index="t", columns="energy", values="flux", aggfunc="last")
    out = pd.DataFrame({"t": df.index,
                        "xrsa": df.get("0.05-0.4nm").values,
                        "xrsb": df.get("0.1-0.8nm").values})
    out.loc[~(out.xrsb > 0), "xrsb"] = np.nan
    out.loc[~(out.xrsa > 0), "xrsa"] = np.nan
    return out.dropna(subset=["xrsb"]).reset_index(drop=True)


def parse_flares(js) -> pd.DataFrame:
    df = pd.DataFrame(js)
    if df.empty:
        return pd.DataFrame(columns=["peak", "flux", "cls", "region"])
    df = df[df["max_time"].notna() & df["max_xrlong"].notna()]
    out = pd.DataFrame({
        "peak": pd.to_datetime(df["max_time"]).dt.tz_localize(None),
        "flux": df["max_xrlong"].astype(float),
        "cls": df["max_class"].astype(str),
        "region": pd.NA,
    })
    return out.sort_values("peak").reset_index(drop=True)


def parse_srs_live(text: str) -> pd.DataFrame:
    m = re.search(r":Issued:\s+(\d{4} \w{3} \d{2} \d{4}) UTC", text)
    issued = datetime.strptime(m.group(1), "%Y %b %d %H%M") if m else datetime.now(timezone.utc).replace(tzinfo=None)
    return pd.DataFrame(parse_text(text, issued)), pd.Timestamp(issued)


# ------------------------------------------------------------------ engine

class LiveEngine:
    def __init__(self):
        self.fc = Forecaster()
        self.explainer = Explainer(self.fc)
        self.rates = RegionRates.from_json(C.ARTIFACTS / "region_rates.json")
        self.lock = threading.Lock()
        self.snapshot: dict | None = None
        self.flux: pd.DataFrame | None = None
        # archive context for long-window features (81-day flare counts, 27-day region means)
        self.arch_flares = pd.read_parquet(C.ARTIFACTS / "context_flares.parquet")
        self.arch_srs = pd.read_parquet(C.ARTIFACTS / "context_srs.parquet")
        self.arch_days = pd.read_parquet(C.ARTIFACTS / "context_srs_days.parquet")
        self.context_status = {"refreshed": False, "flares_until": str(self.arch_flares.peak.max()),
                               "srs_until": str(self.arch_days.available.max())}
        self._init_db()

    # ------------------------------------------------ keep the archive context current
    def refresh_context(self, days: int = 400):
        """Download the latest NCEI flare report and any missing daily region reports so
        long-window features have no gap before NOAA's 7-day live feed. Safe to fail:
        the committed context is used if there is no internet."""
        import re as _re
        from . import download as D
        from .flares import load_flares
        try:
            url = D._mission_file(C.FLARE_REPORT_DIR, r"^sci_xrsf-l2-flrpt_geo_s\d{8}_e\d{8}_.*\.csv$")
            path = D._stream(url, CACHE / "flare_report.csv")
            fl = load_flares(path)
            self.arch_flares = fl[fl.peak >= fl.peak.max() - pd.Timedelta(days=days)].reset_index(drop=True)

            have = set(pd.to_datetime(self.arch_days.available).dt.normalize())
            today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
            missing = [d for d in pd.date_range(today - pd.Timedelta(days=60), today, freq="D") if d not in have]
            rows, new_days = [], []
            for d in missing:
                r = D._get(f"{C.SRS_BASE}/{d:%Y}/{d:%m}/{d:%Y%m%d}SRS.txt", timeout=20, tries=2)
                if r.status_code != 200:
                    continue
                issued = d + pd.Timedelta(minutes=30)
                rows.extend(parse_text(r.text, issued.to_pydatetime()))
                new_days.append(issued)
            if new_days:
                self.arch_srs = pd.concat([self.arch_srs, pd.DataFrame(rows)], ignore_index=True)
                self.arch_days = pd.concat([self.arch_days, pd.DataFrame({"available": new_days})], ignore_index=True)
            self.context_status = {"refreshed": True, "flares_until": str(self.arch_flares.peak.max()),
                                   "srs_until": str(pd.to_datetime(self.arch_days.available).max()),
                                   "srs_added": len(new_days), "source": _re.sub(r".*/", "", url)}
        except Exception as e:      # offline: keep the committed context
            self.context_status = {**self.context_status, "refreshed": False, "error": repr(e)}
        return self.context_status

    # ------------------------------------------------ storage
    def _init_db(self):
        with sqlite3.connect(C.LIVE_DB) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS forecasts(
                issued TEXT PRIMARY KEY, p REAL, level TEXT, flux REAL,
                noaa_m REAL, stale INTEGER, drivers TEXT)""")

    def _store(self, snap):
        with sqlite3.connect(C.LIVE_DB) as db:
            db.execute("INSERT OR REPLACE INTO forecasts VALUES (?,?,?,?,?,?,?)", (
                snap["issued"], snap["probability"], snap["level"], snap["flux_now"],
                snap["noaa"]["m_today"], int(snap["stale"]), json.dumps(snap["drivers"])))

    def history(self, hours=72) -> pd.DataFrame:
        with sqlite3.connect(C.LIVE_DB) as db:
            df = pd.read_sql("SELECT issued, p, level, flux, noaa_m FROM forecasts ORDER BY issued DESC LIMIT ?",
                             db, params=(hours * 60,))
        return df.iloc[::-1]

    # ------------------------------------------------ one forecast cycle
    def cycle(self) -> dict:
        stale = []
        data = {}
        for name, url in ENDPOINTS.items():
            try:
                data[name], cached = _fetch(name, url)
                if cached:
                    stale.append(name)
            except Exception:
                data[name] = None
                stale.append(name)

        flux = parse_xrays(data["xrays"])
        live_fl = parse_flares(data["flares"] or [])
        srs_now, srs_issued = parse_srs_live(data["srs"]) if data["srs"] else (pd.DataFrame(), None)

        # merge archive context with live data
        cut = live_fl.peak.min() if len(live_fl) else pd.Timestamp.max
        fl = pd.concat([self.arch_flares[self.arch_flares.peak < cut][["peak", "flux"]],
                        live_fl[["peak", "flux"]]], ignore_index=True).sort_values("peak")
        fl["is_c"], fl["is_m"], fl["is_x"] = fl.flux >= 1e-6, fl.flux >= C.M_FLUX, fl.flux >= C.X_FLUX
        srs, days = self.arch_srs, self.arch_days
        if srs_issued is not None and srs_issued not in set(days.available):
            srs = pd.concat([srs, srs_now], ignore_index=True)
            days = pd.concat([days, pd.DataFrame({"available": [srs_issued]})], ignore_index=True)
        daily = region_daily(srs, days, self.rates)

        T = flux.t.max()
        X = build_features(flux, fl, daily, pd.DatetimeIndex([T]), anchor=T)
        p = float(self.fc.predict(X)[0])
        thr = float(self.fc.alert_threshold(fl, [T])[0])
        drivers = self.explainer.drivers(X, k=4)[0]

        # watchlist: today's regions with our McIntosh rate and NOAA's own number
        watch = []
        if len(srs_now):
            rt = region_table(srs_now, self.rates).sort_values("p_m", ascending=False)
            noaa_reg = {}
            if data["regions"]:
                rj = pd.DataFrame(data["regions"])
                rj = rj[rj.observed_date == rj.observed_date.max()]
                noaa_reg = {int(r.region) % 10000: r for r in rj.itertuples()}
            for r in rt.itertuples():
                nr = noaa_reg.get(int(r.region))
                watch.append({
                    "region": int(r.region) + (10000 if int(r.region) < 5000 else 0),
                    "location": f"{'N' if r.lat >= 0 else 'S'}{abs(r.lat):02d}{'E' if r.lon < 0 else 'W'}{abs(r.lon):02d}",
                    "lon": int(r.lon), "lat": int(r.lat),
                    "area": int(r.area), "mcintosh": r.mcintosh, "mag": r.mag,
                    "p_m_mcintosh": float(r.p_m),
                    "noaa_m_prob": (float(nr.m_flare_probability) / 100 if nr is not None and pd.notna(nr.m_flare_probability) else None),
                    "m_events_today": (int(nr.m_xray_events) if nr is not None and pd.notna(nr.m_xray_events) else 0),
                })

        noaa_today = None
        if data["probs"]:
            pr = sorted(data["probs"], key=lambda d: d["date"])[-1]
            noaa_today = pr.get("m_class_1_day")
        recent = live_fl[live_fl.flux >= 1e-6].tail(12)
        snap = {
            "issued": T.isoformat() + "Z",
            "valid_until": (T + pd.Timedelta(hours=C.HORIZON_H)).isoformat() + "Z",
            "generated": datetime.now(timezone.utc).isoformat(),
            "probability": p,
            "level": C.risk_level(p),
            "threshold": thr,
            "threshold_rule": self.fc.rule,
            "alert": p >= thr,
            "flux_now": float(flux.xrsb.iloc[-1]),
            "flux_class": _cls(flux.xrsb.iloc[-1]),
            "flux_max_24h": float(flux[flux.t > T - pd.Timedelta(hours=24)].xrsb.max()),
            "drivers": drivers,
            "regions": watch,
            "recent_flares": [{"peak": r.peak.isoformat() + "Z", "cls": r.cls, "flux": float(r.flux)}
                              for r in recent.itertuples()][::-1],
            "noaa": {"m_today": (noaa_today / 100 if noaa_today is not None else None)},
            "stale": bool(stale),
            "stale_sources": stale,
            "data_age_min": float((pd.Timestamp.now("UTC").tz_localize(None) - T) / pd.Timedelta(minutes=1)),
            "srs_issued": srs_issued.isoformat() + "Z" if srs_issued is not None else None,
        }
        with self.lock:
            self.snapshot = snap
            self.flux = flux
        self._store(snap)
        return snap


def _cls(f):
    from .flares import flux_to_class
    return flux_to_class(float(f))


def export_context(days: int = 400):
    """Save the recent archive slice the live engine needs (small, committed to git).
    400 days > the longest look-back of any feature (hours since last X flare, capped at 8000 h = 333 d)."""
    fl = pd.read_parquet(C.PROCESSED / "flares.parquet")
    srs = pd.read_parquet(C.PROCESSED / "srs_regions.parquet")
    sd = pd.read_parquet(C.PROCESSED / "srs_days.parquet")
    t0 = fl.peak.max() - pd.Timedelta(days=days)
    fl[fl.peak >= t0].to_parquet(C.ARTIFACTS / "context_flares.parquet", index=False)
    srs[srs.available >= t0].to_parquet(C.ARTIFACTS / "context_srs.parquet", index=False)
    sd[sd.available >= t0].to_parquet(C.ARTIFACTS / "context_srs_days.parquet", index=False)
    print(f"context exported from {t0:%Y-%m-%d}")


if __name__ == "__main__":
    export_context()
    eng = LiveEngine()
    s = eng.cycle()
    print(json.dumps({k: v for k, v in s.items() if k not in ("regions", "recent_flares")}, indent=1, default=str))
