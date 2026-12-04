"""The whole job through the API on the real model: capture -> analysis -> discovery."""
import time

import pytest
from fastapi.testclient import TestClient

from latent_views.server import make_app
from latent_views.store import Store

pytestmark = pytest.mark.gpu


def test_discovery_experiment_end_to_end(rt, tmp_path):
    client = TestClient(make_app(rt, Store(tmp_path / "data")))
    info = client.get("/api/info").json()
    P = info["n_points"]
    assert info["model"] == rt.name and P == len(rt.layers) + 1
    spec = {"name": "tiny", "type": "discovery", "model": rt.name, "samples": 2, "max_new_tokens": 8,
            "sets": [{"name": "facts", "color": "#e6194b",
                      "prompts": ["Why is the sky blue?", "How do magnets work?", "What is a black hole?"]},
                     {"name": "stories", "color": "#4363d8",
                      "prompts": ["Tell me a story about a dragon.", "Write a poem about rain.",
                                  "Tell a joke about a cat."]}]}
    assert client.post("/api/estimate", json=spec).json()["ok"]
    r = client.post("/api/experiments", json=spec)
    assert r.status_code == 200, r.text
    eid = r.json()["id"]
    stages = set()
    end = time.time() + 600
    while (s := client.get("/api/job").json())["stage"] is not None:
        stages.add(s["stage"])
        assert time.time() < end, "job did not finish"
        time.sleep(0.2)
    assert s["error"] is None and s["eid"] == eid
    assert stages <= {"capture", "analysis", "discovery", "anomaly"}  # B runs after every capture
    e = client.get(f"/api/experiments/{eid}").json()
    assert e["meta"]["status"] == "done" and len(e["runs"]) == 12
    for layer in (0, P - 1):
        v = client.get(f"/api/experiments/{eid}/view", params={"layer": layer, "mode": "token"}).json()
        assert len(v["rows"]) > 0 and len(v["coords"]) == 3 * len(v["rows"])
    d = client.get(f"/api/experiments/{eid}/discovery", params={"variant": "token", "k": 8}).json()
    assert len(d["layers"]) == P
    assert client.get(f"/api/experiments/{eid}/anomalies").json()["b_status"] == "ok"
