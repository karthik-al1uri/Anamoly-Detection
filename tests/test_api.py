import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

EVENT = {
    "image_path": "data/raw/bottle/test/broken_large/000.png",
    "source_label": "broken_large",
    "category": "bottle",
    "mse_score": 0.031,
    "threshold": 0.012,
    "status": "anomaly",
    "is_anomaly": True,
    "event_ts": "2026-03-01T10:00:00Z",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from app.core import config
    from app.main import app
    from app.services import databricks

    events = tmp_path / "anomaly_events.jsonl"
    events.write_text(json.dumps(EVENT) + "\nnot json\n\n")
    patched = dataclasses.replace(config.settings, anomaly_events_path=str(events))
    monkeypatch.setattr(databricks, "settings", patched)
    monkeypatch.setattr(databricks, "fetch_recent_anomaly_events", lambda limit: [])
    return TestClient(app)


def test_root(client):
    assert client.get("/").json()["status"] == "ok"


def test_health(client):
    assert client.get("/api/health").json() == {"status": "healthy"}


def test_recent_anomalies_fall_back_to_local_file(client):
    items = client.get("/api/anomalies/recent").json()["items"]
    assert len(items) == 1
    assert items[0]["is_anomaly"] is True and items[0]["status"] == "anomaly"


def test_diagnostics_requires_valid_payload(client):
    assert client.post("/api/diagnostics/from-anomaly", json={"image_path": "x"}).status_code == 422
