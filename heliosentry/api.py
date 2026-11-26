"""HelioSentry API.

    uvicorn heliosentry.api:app --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config as C
from .live import LiveEngine

log = logging.getLogger("heliosentry")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

POLL_S = int(os.environ.get("HELIO_POLL_SECONDS", "60"))
STATE: dict = {"engine": None, "error": None}


def _job():
    try:
        s = STATE["engine"].cycle()
        STATE["error"] = None
        log.info("forecast %.3f %s (flux %s, stale=%s)", s["probability"], s["level"], s["flux_class"], s["stale"])
    except Exception as e:  # keep serving the last good snapshot
        STATE["error"] = repr(e)
        log.exception("forecast cycle failed")


@asynccontextmanager
async def lifespan(app):
    STATE["engine"] = LiveEngine()
    if os.environ.get("HELIO_NO_POLL"):          # tests: no network, no background jobs
        yield
        return
    def _startup():
        _job()                                       # forecast immediately from the committed context
        st = STATE["engine"].refresh_context()       # then close any gap with fresh NCEI archives
        log.info("context refresh: %s", st)
        _job()

    threading.Thread(target=_startup, daemon=True).start()
    sched = BackgroundScheduler(daemon=True)
    sched.add_job(_job, "interval", seconds=POLL_S, max_instances=1, coalesce=True)
    sched.add_job(lambda: STATE["engine"].refresh_context(), "interval", hours=6, max_instances=1)
    sched.start()
    yield
    sched.shutdown(wait=False)


app = FastAPI(title="HelioSentry API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def _json(path):
    p = C.ARTIFACTS / path
    if not p.exists():
        raise HTTPException(404, f"{path} not built yet")
    return json.load(open(p))


def _clean(o):
    """Make numpy/NaN values JSON-safe."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


@app.get("/api/health")
def health():
    e = STATE["engine"]
    snap = e.snapshot if e else None
    return {"ok": snap is not None, "error": STATE["error"], "issued": snap and snap["issued"],
            "stale": snap and snap["stale"], "model": e and e.fc.meta.get("mlflow_run_id"),
            "context": e and e.context_status}


@app.get("/api/now")
def now():
    e = STATE["engine"]
    if not e or not e.snapshot:
        raise HTTPException(503, "first forecast is being computed")
    return _clean(e.snapshot)


@app.get("/api/flux")
def flux(hours: int = 72):
    e = STATE["engine"]
    if e is None or e.flux is None:
        raise HTTPException(503, "no flux yet")
    f = e.flux
    f = f[f.t > f.t.max() - pd.Timedelta(hours=min(hours, 168))]
    step = 1 if hours <= 24 else 5 if hours <= 72 else 10
    g = f.set_index("t").resample(f"{step}min").max().dropna(subset=["xrsb"])
    return {"t": [t.isoformat() + "Z" for t in g.index],
            "xrsb": g.xrsb.round(12).tolist(),
            "xrsa": [None if not np.isfinite(v) else v for v in g.xrsa.tolist()]}


@app.get("/api/history")
def history(days: int = 30):
    """Archive forecasts (hourly) with what actually happened, plus the live log."""
    p = pd.read_parquet(C.ARTIFACTS / "all_predictions.parquet", columns=["y", "heliosentry", "persistence"])
    p = p[p.index > p.index.max() - pd.Timedelta(days=days)]
    fl = pd.read_parquet(C.ARTIFACTS / "context_flares.parquet")
    fl = fl[(fl.flux >= C.M_FLUX) & (fl.peak > p.index.min())]
    e = STATE["engine"]
    live = e.history(hours=days * 24) if e else pd.DataFrame()
    live = live.iloc[::10] if len(live) > 2000 else live
    return _clean({
        "archive": {"t": [t.isoformat() + "Z" for t in p.index], "p": p.heliosentry.round(4).tolist(),
                    "y": p.y.astype(int).tolist(), "persistence": p.persistence.round(4).tolist()},
        "m_flares": [{"peak": r.peak.isoformat() + "Z", "cls": r.cls, "flux": float(r.flux)} for r in fl.itertuples()],
        "live": {"t": live.issued.tolist() if len(live) else [], "p": live.p.round(4).tolist() if len(live) else []},
    })


@app.get("/api/skill")
def skill():
    m = _json("metrics.json")
    return _clean({k: m[k] for k in ("test_period", "n_test_hours", "threshold", "models", "ci95",
                                     "daily_00utc", "per_year", "reliability", "gate", "validation")})


@app.get("/api/compare")
def compare():
    m = _json("metrics.json")
    d = pd.read_parquet(C.ARTIFACTS / "noaa_h2h_daily.parquet")
    e = STATE["engine"]
    today = None
    if e and e.snapshot:
        today = {"ours": e.snapshot["probability"], "noaa": e.snapshot["noaa"]["m_today"]}
    return _clean({
        "summary": m["noaa_head_to_head"],
        "reliability": m["reliability_daily"],
        "daily": {"t": [t.isoformat() for t in d.index], "y": d.y.astype(int).tolist(),
                  "noaa": d.noaa.round(3).tolist(), "ours": d.ours.round(4).tolist()},
        "today": today,
    })


@app.get("/api/importance")
def importance():
    return _json("importance.json")


@app.get("/api/replay")
def replay_list():
    return _json("replay/index.json")


@app.get("/api/replay/{event_id}")
def replay(event_id: str):
    if not event_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(400, "bad id")
    return _json(f"replay/{event_id}.json")


@app.get("/api/model")
def model_card():
    m = _json("meta.json")
    keys = ("kind", "threshold_rule", "lgb_config", "rounds", "threshold", "climatology", "train_end",
            "val_year", "test_start", "horizon_h", "trained_at", "mlflow_run_id")
    out = {k: m.get(k) for k in keys} | {"n_features": len(m["features"])}
    out["lgb_config"] = {k: v for k, v in (m.get("lgb_config") or {}).items() if k != "monotone_constraints"}
    return _clean(out)


@app.get("/api/selection")
def selection():
    return _json("selection.json")


@app.get("/api/skewcheck")
def skewcheck():
    return _json("skew_check.json")


# ---- serve the built dashboard (web/dist) in production
DIST = C.ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    ROOT_DIST = DIST.resolve()

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/") or path == "api":
            raise HTTPException(404, "unknown API endpoint")
        f = (DIST / path).resolve()
        inside = f == ROOT_DIST or ROOT_DIST in f.parents       # block path traversal
        return FileResponse(f if path and inside and f.is_file() else DIST / "index.html")
