import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMPAIGN_DB", str(tmp_path / "api.db"))
    import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "api.db")
    from api import app
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_recommend(client):
    r = client.post("/recommend", json={"seed": 1, "policy": "rules_baseline"}).json()
    assert len(r["recommendations"]) == 20 and "reason" in r["recommendations"][0]


def test_simulate_then_read_back(client):
    s = client.post("/simulate", json={"seed": 1, "days": 5, "policy": "rules_tuned"}).json()
    assert s["days"] == 5 and len(s["daily_profit"]) == 5
    assert len(client.get(f"/runs/{s['run_id']}/decisions").json()) == 100
    assert client.get("/runs").json()[0]["run_id"] == s["run_id"]
    assert client.get("/learning/action-outcomes").status_code == 200


def test_bad_policy(client):
    assert client.post("/recommend", json={"policy": "nope"}).status_code == 400
