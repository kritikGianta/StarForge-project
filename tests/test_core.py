"""Core correctness tests: no future leakage, correct labels, correct splits."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from heliosentry import config as C
from heliosentry.dataset import split_of
from heliosentry.features import (RegionRates, build_features, labels, recent_rate, region_daily,
                                  flare_features)
from heliosentry.flares import class_to_flux, flux_to_class
from heliosentry.srs import parse_text

SRS = """:Product: 0510SRS.txt
:Issued: 2024 May 10 0030 UTC
Joint USAF/NOAA Solar Region Summary
I.  Regions with Sunspots.  Locations Valid at 09/2400Z
Nmbr Location  Lo  Area  Z   LL   NN Mag Type
3664 S18E11   352  2400 Fkc  16   73 Beta-Gamma-Delta
3663 N25W56   047  0400 Ekc  14   24 Beta-Gamma
IA. H-alpha Plages without Spots.  Locations Valid at 09/2400Z May
Nmbr  Location  Lo
None
"""


def synthetic(days=10, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=days * 1440, freq="min")
    b = 10 ** (-6.5 + 0.3 * rng.standard_normal(len(t)).cumsum() / 200)
    flux = pd.DataFrame({"t": t, "xrsa": b / 20, "xrsb": b})
    peaks = pd.to_datetime(["2020-01-03 05:00", "2020-01-05 12:30", "2020-01-08 23:59"])
    fl = pd.DataFrame({"peak": peaks, "flux": [2e-5, 3e-6, 1.5e-4]})
    fl["is_c"], fl["is_m"], fl["is_x"] = fl.flux >= 1e-6, fl.flux >= 1e-5, fl.flux >= 1e-4
    srs = pd.DataFrame(parse_text(SRS, datetime(2020, 1, 4, 0, 30)))
    days_ = pd.DataFrame({"available": pd.date_range("2020-01-01 00:30", periods=days, freq="D")})
    rates = RegionRates(mcintosh={"FKC": 0.5}, zurich={"F": 0.4, "E": 0.2}, mag={}, global_rate=0.05)
    return flux, fl, srs, days_, rates


def test_class_conversion():
    assert class_to_flux("M2.4") == pytest.approx(2.4e-5)
    assert flux_to_class(2.4e-5) == "M2.4"
    assert flux_to_class(1.1e-4) == "X1.1"


def test_srs_parser():
    rows = parse_text(SRS, datetime(2024, 5, 10, 0, 30))
    assert len(rows) == 2
    r = rows[0]
    assert r["region"] == 3664 and r["mcintosh"] == "FKC" and r["mag"] == "BETA-GAMMA-DELTA"
    assert r["lat"] == -18 and r["lon"] == -11 and r["area"] == 2400 and r["mag_score"] == 5


def test_labels_window_is_strictly_future():
    _, fl, *_ = synthetic()
    T = pd.DatetimeIndex(["2020-01-03 05:00", "2020-01-03 04:59", "2020-01-02 05:00", "2020-01-02 04:00"])
    y = labels(fl, T)
    # flare peaking exactly at T is NOT in (T, T+24h]; one at T+24h is
    assert list(y.y_m) == [0, 1, 1, 0]


def test_no_future_leakage():
    """Changing any data after T must not change the features at T."""
    flux, fl, srs, days_, rates = synthetic()
    daily = region_daily(srs, days_, rates)
    T = pd.DatetimeIndex(["2020-01-05 06:00"])
    a = build_features(flux, fl, daily, T)

    flux2 = flux.copy()
    after = flux2.t > T[0]
    flux2.loc[after, "xrsb"] *= 1000                     # huge future flare
    fl2 = pd.concat([fl, pd.DataFrame({"peak": [T[0] + pd.Timedelta(minutes=1)], "flux": [5e-4],
                                       "is_c": [True], "is_m": [True], "is_x": [True]})])
    srs2 = srs.copy()
    srs2["available"] = pd.Timestamp("2020-01-05 06:30")  # region report issued after T
    daily2 = region_daily(pd.concat([srs, srs2]), days_, rates)
    b = build_features(flux2, fl2.sort_values("peak"), daily2, T)
    pd.testing.assert_frame_equal(a, b)


def test_region_report_used_only_after_issue():
    flux, fl, srs, days_, rates = synthetic()
    daily = region_daily(srs, days_, rates)
    before = build_features(flux, fl, daily, pd.DatetimeIndex(["2020-01-04 00:00"]))
    after = build_features(flux, fl, daily, pd.DatetimeIndex(["2020-01-04 01:00"]))
    assert before["ar_n"].iloc[0] == 0 and after["ar_n"].iloc[0] == 2


def test_flare_counts():
    _, fl, *_ = synthetic()
    x = flare_features(fl, pd.DatetimeIndex(["2020-01-03 05:00", "2020-01-04 04:59"]))
    assert list(x.fl_nm_24h) == [1, 1]
    assert x.fl_hours_since_m.iloc[1] == pytest.approx(23 + 59 / 60)


def test_live_anchor_matches_offline_grid():
    """Live bins anchored at T must equal offline bins on the midnight grid when T is on the hour."""
    flux, fl, srs, days_, rates = synthetic()
    daily = region_daily(srs, days_, rates)
    T = pd.DatetimeIndex(["2020-01-06 13:00"])
    off = build_features(flux, fl, daily, T)
    on = build_features(flux[flux.t <= T[0]], fl, daily, T, anchor=T[0])
    pd.testing.assert_frame_equal(off, on, check_exact=False, rtol=1e-9)


def test_recent_rate_uses_only_known_outcomes():
    _, fl, *_ = synthetic()
    T = pd.DatetimeIndex(["2020-01-09 12:00"])
    r = recent_rate(fl, T, days=7)
    # a flare after T - 24h must not change the rate known at T
    late = pd.DataFrame({"peak": [T[0] - pd.Timedelta(hours=2)], "flux": [5e-5],
                         "is_c": [True], "is_m": [True], "is_x": [False]})
    r2 = recent_rate(pd.concat([fl, late]).sort_values("peak"), T, days=7)
    assert r[0] == pytest.approx(r2[0])
    # live (minute-anchored) and offline (hourly) give the same answer on the hour
    grid = pd.date_range("2020-01-08 00:00", "2020-01-09 12:00", freq="h")
    assert recent_rate(fl, grid, days=7)[-1] == pytest.approx(r[0])


def test_split_embargo():
    T = pd.date_range("2021-12-29", "2023-01-02", freq="h")
    s = split_of(T)
    assert s[pd.Timestamp("2021-12-31 00:00")] == "drop"          # label would reach into 2022
    assert s[pd.Timestamp("2021-12-30 23:00")] == "train"
    assert s[pd.Timestamp("2022-12-31 12:00")] == "drop"
    assert s[pd.Timestamp("2023-01-01 00:00")] == "test"
    assert set(s.unique()) == {"train", "drop", "val", "test"}
