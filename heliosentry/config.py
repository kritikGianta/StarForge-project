"""Central configuration: paths, data sources, split years and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"          # trained model, calibrator, metrics
LIVE_DB = DATA / "live.sqlite"

for _p in (RAW, PROCESSED, ARTIFACTS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- sources
NCEI_XRS_OLD = "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs"
NCEI_XRS_NEW = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"

# directories holding the mission-long 1-minute science-quality XRS files
# (NOAA NCEI, public domain). File names carry the end date, so the
# downloader picks the "_s########_e########_" file from each listing.
XRS_DIRS = {
    g: (f"{NCEI_XRS_OLD}/goes{g:02d}/xrsf-l2-avg1m_science/" if g <= 15
        else f"{NCEI_XRS_NEW}/goes{g}/l2/data/xrsf-l2-avg1m_science/")
    for g in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
}

# composite GOES flare report 1995-present (labels)
FLARE_REPORT_DIR = f"{NCEI_XRS_NEW}/multi/l2/data/xrsf-l2-flrpt_science/csv/"
SRS_BASE = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_region_summaries"
NOAA_FORECAST_ZIP = "https://zenodo.org/api/records/16620803/files/data.zip/content"

# live SWPC JSON (no key needed)
SWPC = "https://services.swpc.noaa.gov"
LIVE_XRAYS = f"{SWPC}/json/goes/primary/xrays-7-day.json"
LIVE_FLARES = f"{SWPC}/json/goes/primary/xray-flares-7-day.json"
LIVE_REGIONS = f"{SWPC}/json/solar_regions.json"
LIVE_PROBS = f"{SWPC}/json/solar_probabilities.json"

# ---------------------------------------------------------------- modelling
START = "1996-01-01"           # SRS archive starts 1996
TRAIN_END = "2021-12-31 23:00"
VAL_YEAR = 2022
TEST_START = "2023-01-01"
HORIZON_H = 24                  # forecast window
M_FLUX = 1e-5                   # M1.0 threshold, W/m^2 (0.1-0.8 nm)
X_FLUX = 1e-4

RISK_LEVELS = [                 # (upper bound of probability, label)
    (0.10, "LOW"),
    (0.30, "MODERATE"),
    (0.60, "HIGH"),
    (1.01, "SEVERE"),
]


MLFLOW_EXPERIMENT = "heliosentry-m-class-24h"


def mlflow_setup():
    """Local MLflow tracking: runs in mlflow.db, artifacts in mlruns/.
    Browse with:  mlflow ui --backend-store-uri sqlite:///mlflow.db"""
    import os
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    return mlflow


def risk_level(p: float) -> str:
    for ub, name in RISK_LEVELS:
        if p < ub:
            return name
    return "SEVERE"
