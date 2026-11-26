"""API smoke tests against the committed artifacts (no network)."""
import os

import pytest

from heliosentry import config as C

pytestmark = pytest.mark.skipif(not (C.ARTIFACTS / "metrics.json").exists(), reason="model not built")


@pytest.fixture(scope="module")
def client():
    os.environ["HELIO_NO_POLL"] = "1"
    from fastapi.testclient import TestClient
    from heliosentry.api import app
    with TestClient(app) as c:
        yield c


def test_skill(client):
    r = client.get("/api/skill").json()
    assert "HelioSentry" in r["models"] and 0 <= r["models"]["HelioSentry"]["Brier"] <= 1


def test_compare(client):
    r = client.get("/api/compare").json()
    assert r["summary"]["n_days"] > 300


def test_replay(client):
    ev = client.get("/api/replay").json()["events"]
    assert ev
    one = client.get(f"/api/replay/{ev[0]['id']}").json()
    assert one["hours"] and 0 <= one["hours"][0]["p"] <= 1
    assert client.get("/api/replay/..%2Fmeta").status_code in (400, 404)
    assert client.get("/api/does-not-exist").status_code == 404
    r = client.get("/..%2F..%2Fheliosentry%2Fconfig.py")
    assert "ROOT = Path" not in r.text                     # no files outside web/dist


def test_model_and_history(client):
    assert client.get("/api/model").json()["n_features"] > 30
    h = client.get("/api/history?days=7").json()
    assert len(h["archive"]["t"]) == len(h["archive"]["p"]) > 100
