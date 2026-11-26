"""Download every historical archive HelioSentry needs (all free, no keys).

    python -m heliosentry.download            # everything
    python -m heliosentry.download xrs srs     # selected sources

Downloads are resumable: existing complete files are skipped.
"""
from __future__ import annotations

import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import requests

from . import config as C

UA = {"User-Agent": "HelioSentry/1.0 (research; solar flare forecasting)"}
S = requests.Session()
S.headers.update(UA)


def _get(url: str, timeout: int = 60, tries: int = 4) -> requests.Response:
    for i in range(tries):
        try:
            r = S.get(url, timeout=timeout)
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def _listing(url: str) -> list[str]:
    return re.findall(r'href="([^"?/][^"?]*)"', _get(url).text)


def _stream(url: str, dest: Path) -> Path:
    """Stream a large file to disk, skipping it if the size already matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = S.head(url, allow_redirects=True, timeout=60)
    size = int(head.headers.get("content-length", 0))
    if dest.exists() and size and dest.stat().st_size == size:
        print(f"  skip {dest.name} (complete)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with S.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    print(f"  got  {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _mission_file(listing_url: str, pattern: str) -> str:
    names = [n for n in _listing(listing_url) if re.search(pattern, n)]
    if not names:
        raise FileNotFoundError(f"no file matching {pattern} at {listing_url}")
    return listing_url + sorted(names)[-1]


# ------------------------------------------------------------------ sources
def download_xrs() -> None:
    print("GOES XRS 1-minute science data")
    out = C.RAW / "xrs"
    for g, d in C.XRS_DIRS.items():
        url = _mission_file(d, rf"^sci_xrsf-l2-avg1m_g{g:02d}_s\d{{8}}_e\d{{8}}_.*\.nc$")
        # remove stale copies of the same satellite with an older end date
        for old in out.glob(f"sci_xrsf-l2-avg1m_g{g:02d}_s*.nc"):
            if old.name != url.rsplit("/", 1)[1]:
                old.unlink()
        _stream(url, out / url.rsplit("/", 1)[1])


def download_flares() -> None:
    print("Composite GOES flare report")
    url = _mission_file(C.FLARE_REPORT_DIR, r"^sci_xrsf-l2-flrpt_geo_s\d{8}_e\d{8}_.*\.csv$")
    dest = C.RAW / "flare_report.csv"
    _stream(url, dest)
    (C.RAW / "flare_report.source.txt").write_text(url)


def download_srs(workers: int = 48) -> None:
    print("Solar Region Summaries (daily, 1996-present)", flush=True)
    out = C.RAW / "srs"
    out.mkdir(parents=True, exist_ok=True)
    months = [(y, m) for y in range(1996, date.today().year + 1) for m in range(1, 13)
              if date(y, m, 1) <= date.today()]

    def listing(ym):
        y, m = ym
        base = f"{C.SRS_BASE}/{y}/{m:02d}/"
        r = _get(base)
        if r.status_code == 404:
            return []
        return [(base + nm, out / f"{y}" / nm) for nm in re.findall(r'href="(\d{8}SRS\.txt)"', r.text)]

    with ThreadPoolExecutor(workers) as ex:
        files = [f for fs in ex.map(listing, months) for f in fs]
    todo = [(u, p) for u, p in files if not (p.exists() and p.stat().st_size > 0)]
    print(f"  {len(files)} files listed, {len(todo)} to fetch", flush=True)

    def fetch(job):
        u, p = job
        p.parent.mkdir(parents=True, exist_ok=True)
        r = _get(u)
        if r.status_code != 200:
            return 0
        tmp = p.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(p)                       # atomic: never leaves a half-written file
        return 1

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, n in enumerate(ex.map(fetch, todo), 1):
            done += n
            if i % 1000 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print(f"  done: {done} new files, {sum(1 for _ in out.rglob('*SRS.txt'))} total", flush=True)


def download_noaa_forecasts() -> None:
    print("NOAA SWPC historical flare forecasts (Zenodo 10.5281/zenodo.16620803)")
    dest = C.RAW / "noaa_forecasts" / "data.zip"
    _stream(C.NOAA_FORECAST_ZIP, dest)
    with zipfile.ZipFile(dest) as z:
        z.extractall(dest.parent)


SOURCES = {
    "flares": download_flares,
    "srs": download_srs,
    "noaa": download_noaa_forecasts,
    "xrs": download_xrs,
}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SOURCES)
    for name in wanted:
        SOURCES[name]()
