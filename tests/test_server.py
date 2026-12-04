"""The HTTP API on CPU: a stub runtime (no model) over synthetic store experiments. Capture is replaced by a fake that
writes synthetic states, so the job runner is covered too; the real capture runs in test_server_gpu.py."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from latent_views import jobs as jobs_mod
from latent_views import server
from latent_views.experiments import starters
from latent_views.store import Store, TokenRow

MODEL = "unsloth/Qwen3.5-2B"


def stub_template(messages, **kw):
    """A trivial chat template: the messages' contents (the system prompt included), one word per token."""
    return " ".join(m["content"] for m in messages)


def stub_rt(n_layers=3, d=16):
    """What make_app needs from a runtime when no model is touched (see make_app's docstring)."""
    return SimpleNamespace(name=MODEL, lock=threading.RLock(), encode=lambda text: [0] * len(text.split()),
                           tok=SimpleNamespace(apply_chat_template=stub_template),
                           layers=[None] * n_layers, model=SimpleNamespace(config=SimpleNamespace(hidden_size=d)))


@pytest.fixture
def setup(synthetic_store):
    store, eid, direction = synthetic_store
    return TestClient(server.make_app(stub_rt(), store)), store, eid


@pytest.fixture
def client(setup):
    return setup[0]


@pytest.fixture
def eid(setup):
    return setup[2]


def persona():
    return starters(MODEL)["persona"].to_dict()


def wait_idle(client, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get("/api/job").json()
        if s["stage"] is None:
            return s
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_info_and_starters(client):
    info = client.get("/api/info").json()
    assert (info["model"], info["n_points"], info["d_model"]) == (MODEL, 4, 16)
    assert MODEL in info["models"] and info["free_bytes"] > 0
    st = client.get("/api/starters").json()
    assert set(st) == {"persona", "atlas", "discovery"} and st["persona"]["sets"][0]["name"] == "A"


def test_list_and_view(client, eid):
    assert client.get("/api/experiments").json()[0]["id"] == eid
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 3, "mode": "token"}).json()
    assert len(v["coords"]) == 3 * len(v["rows"]) and 0 < sum(v["var_ratio"]) <= 1 and "A" in v["scores"]
    assert len(v["sets"]) == len(v["runs"]) == len(v["rows"]) == 2 * 4 * 2 * 6
    r = client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "run"}).json()
    assert r["rows"] == r["runs"] == list(range(16)) and r["sets"] == [0] * 8 + [1] * 8


def test_view_is_cached_and_sign_aligned(setup):
    client, store, eid = setup
    cache = store.cache_dir(eid)
    client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": "token"})
    assert {p.name for p in cache.glob("view-token-*.npz")} == {"view-token-L0.npz", "view-token-L1.npz",
                                                                 "view-token-L2.npz"}  # aligned from point 0 up


def test_cached_view_loads_only_its_layer(setup):
    from latent_views.analysis import load_view
    client, store, eid = setup
    cache = store.cache_dir(eid)
    client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": "token"})
    (cache / "view-token-L0.npz").unlink()
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": "token"}).json()
    assert not (cache / "view-token-L0.npz").exists()  # served from L2's file alone, nothing recomputed
    want = load_view(cache, "token", 2)
    assert np.allclose(v["coords"], want["coords"], rtol=1e-5, atol=1e-6 * np.abs(want["coords"]).max())
    assert v["rows"] == want["rows"].tolist() and "components" not in v


def test_view_bad_params(client, eid):
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 4, "mode": "token"}).status_code == 400
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "x"}).status_code == 400
    r = client.get(f"/api/experiments/{eid}/view", params={"mode": "token"})  # layer missing: 400 sentences, not 422
    assert r.status_code == 400 and all(isinstance(d, str) for d in r.json()["detail"])
    assert "layer" in r.json()["detail"][0]
    assert client.get(f"/api/experiments/{eid}/runs/2", params={"layer": 9}).status_code == 400
    assert client.get(f"/api/experiments/{eid}/runs/2", params={"layer": "x"}).status_code == 400


def test_unknown_id_404(client):
    for path in ("/api/experiments/nope", "/api/experiments/..%2F..%2Fetc/view?layer=0&mode=token",
                 "/api/experiments/nope/labels"):
        assert client.get(path).status_code == 404
    assert client.delete("/api/experiments/nope").status_code == 404
    assert client.get("/api/experiments/nope/discovery", params={"variant": "bad"}).status_code == 404
    assert client.get("/api/experiments/nope/discovery/members",
                      params={"variant": "bad", "layer": 0}).status_code == 404
    assert client.post("/api/experiments/nope/discovery", json={"variant": "bad", "ks": [8]}).status_code == 404


def test_detail(client, eid):
    d = client.get(f"/api/experiments/{eid}").json()
    assert d["spec"]["type"] == "behavior" and d["meta"]["status"] == "done" and len(d["runs"]) == 16
    r = d["runs"][3]
    assert (r["run"], r["set"], r["prompt"], r["sample"], r["n_generated"]) == (3, 0, 1, 1, 6)
    assert (r["first_row"], r["n_rows"]) == (27, 9) and [s["name"] for s in d["sets"]] == ["A", "B"]


def test_tokens_at_position(tmp_path, make_experiment):
    from latent_views.store import Store
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, gen_lens={1: 2, 2: 0})  # run 1 stops after 2 tokens, run 2 generates none
    client = TestClient(server.make_app(stub_rt(), store))
    d = client.get(f"/api/experiments/{eid}/tokens-at", params={"pos": 3}).json()
    by_run = {r["run"]: r for r in d["runs"]}
    assert d["pos"] == 3 and len(by_run) == 16
    assert by_run[1] == {"run": 1, "ended": 2} and by_run[2] == {"run": 2, "ended": 0}
    detail = client.get(f"/api/experiments/{eid}/runs/0").json()["tokens"]
    fourth = [x for x in detail if not x["is_prompt"]][3]
    assert by_run[0] == {"run": 0, "row": fourth["row"], "text": fourth["text"]}
    assert client.get(f"/api/experiments/{eid}/tokens-at", params={"pos": -1}).status_code == 400
    assert client.get("/api/experiments/nope/tokens-at", params={"pos": 0}).status_code == 404


def test_run_tokens_have_projection(client, eid):
    r = client.get(f"/api/experiments/{eid}/runs/2", params={"layer": 3}).json()
    toks = r["tokens"]
    assert len(toks) == 9 and [t["row"] for t in toks] == list(range(18, 27))
    gen = [t for t in toks if not t["is_prompt"]]
    assert len(gen) == 6 and all(isinstance(t["proj"], float) for t in gen)
    assert all(t["prob"] is None for t in toks if t["is_prompt"]) and gen[0]["text"] == "t3"
    assert np.mean([t["proj"] for t in gen]) > 1  # set A sits +3 along the direction from point 2 on
    other = client.get(f"/api/experiments/{eid}/runs/10", params={"layer": 3}).json()["tokens"]
    assert np.mean([t["proj"] for t in other if not t["is_prompt"]]) < -1
    assert client.get(f"/api/experiments/{eid}/runs/99").status_code == 404


def test_scores_and_divergence(client, eid):
    s = client.get(f"/api/experiments/{eid}/scores").json()
    assert len(s["token"]) == len(s["run"]) == 4 and s["token"][3]["A"]["acc"] > 0.9
    div = client.get(f"/api/experiments/{eid}/divergence").json()["values"]
    assert len(div) == 4 and len(div[0]) == 6 and all(x is None or isinstance(x, float) for row in div for x in row)


def test_divergence_404_for_more_sets(make_experiment, tmp_path):
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, sets={"a": ["p1", "p2"], "b": ["p3", "p4"], "c": ["p5", "p6"]})
    client = TestClient(server.make_app(stub_rt(), store))
    assert client.get(f"/api/experiments/{eid}/divergence").status_code == 404


@pytest.mark.parametrize("mutate, phrase", [  # Review Focus 4: the five cases from Task 2's test
    (lambda s: s["sets"][0]["prompts"].append(""), "empty prompt"),
    (lambda s: s["sets"][1].update(name=s["sets"][0]["name"]), "unique"),
    (lambda s: s["sets"].pop(), "exactly 2 sets"),
    (lambda s: s["sets"][0]["prompts"].append("x " * 600), "512 tokens"),
    (lambda s: s.update(samples=0), "samples"),
])
def test_create_rejects_bad_specs(client, mutate, phrase):
    bad = persona()
    mutate(bad)
    r = client.post("/api/experiments", json=bad)
    assert r.status_code == 400 and any(phrase in d for d in r.json()["detail"])
    e = client.post("/api/estimate", json=bad).json()
    assert e["ok"] is False and any(phrase in d for d in e["errors"])


def test_create_rejects_malformed(client):
    bad = persona()
    bad["sets"][0]["prompts"] = "not a list"
    r = client.post("/api/experiments", json=bad)
    assert r.status_code == 400 and any("prompts" in d for d in r.json()["detail"])
    bad = persona()
    bad["type"] = "other"
    assert client.post("/api/experiments", json=bad).status_code == 400
    bad = persona()
    bad["sampels"] = 3  # a misspelt field is an error, not silently ignored
    r = client.post("/api/experiments", json=bad)
    assert r.status_code == 400 and any("sampels" in d for d in r.json()["detail"])
    bad = persona()
    bad["sets"][0]["color"] = "red"
    r = client.post("/api/experiments", json=bad)
    assert r.status_code == 400 and any("sets.0.color" in d for d in r.json()["detail"])
    bad = persona()
    bad["model"] = "Qwen/Qwen3-1.7B"  # a known model, but not the one this server runs
    r = client.post("/api/experiments", json=bad)
    assert r.status_code == 400 and any("runs unsloth/Qwen3.5-2B" in d for d in r.json()["detail"])


def test_estimate(client):
    e = client.post("/api/estimate", json=persona()).json()
    assert e["ok"] and e["errors"] == [] and e["tokens"] > 0 and e["bytes"] == e["tokens"] * 4 * 16 * 2
    # the formatted prompt is counted: set A's system prompt too (the stub template keeps every message's words)
    spec = starters(MODEL)["persona"]
    words = lambda s, p: len(((s.system + " ") if s.system else "").split() + p.split())
    assert e["tokens"] == sum(spec.samples * (words(s, p) + spec.max_new_tokens) for s in spec.sets for p in s.prompts)
    assert e["tokens"] > sum(spec.samples * (len(p.split()) + spec.max_new_tokens) for s in spec.sets for p in s.prompts)


def test_create_refuses_when_disk_short(client, monkeypatch):
    monkeypatch.setattr(server, "free_bytes", lambda path: 5 * 1024 ** 3)
    r = client.post("/api/experiments", json=persona())
    assert r.status_code == 400 and any("disk" in d for d in r.json()["detail"])
    assert client.post("/api/estimate", json=persona()).json()["ok"] is False


def test_interrupted_on_startup(tmp_path, make_experiment):
    # Review Focus 2: a store with a "running" experiment -> listed as "interrupted", /view 409, DELETE succeeds
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, status="running")
    client = TestClient(server.make_app(stub_rt(), store))
    assert client.get("/api/experiments").json()[0]["status"] == "interrupted"
    r = client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"})
    assert r.status_code == 409 and "interrupted" in r.json()["detail"]
    assert client.get(f"/api/experiments/{eid}").json()["meta"]["status"] == "interrupted"
    assert client.delete(f"/api/experiments/{eid}").status_code == 200
    assert client.get("/api/experiments").json() == []


def test_corrupt_listed_and_deletable(setup):
    client, store, eid = setup
    (store.root / eid / "experiment.json").write_text("{")
    assert client.get("/api/experiments").json()[0]["status"] == "corrupt"
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"}).status_code == 409
    assert client.delete(f"/api/experiments/{eid}").status_code == 200


def test_pool_missing_rejected(client, eid, make_experiment, setup):
    # Review Focus 5: pooling an id that does not exist, is not done, or ran on another model -> 400 naming it
    store = setup[1]
    spec = starters(MODEL)["discovery"].to_dict()
    spec["pool"] = ["nope"]
    r = client.post("/api/experiments", json=spec)
    assert r.status_code == 400 and any("'nope'" in d for d in r.json()["detail"])
    other, _ = make_experiment(store, name="other", model="Qwen/Qwen3-1.7B")
    failed, _ = make_experiment(store, name="failed", status="failed")
    spec["pool"] = [eid, other, failed]
    detail = client.post("/api/experiments", json=spec).json()["detail"]
    assert any(other in d and "Qwen/Qwen3-1.7B" in d for d in detail)
    assert any(failed in d and "failed" in d for d in detail) and not any(f"'{eid}'" in d for d in detail)


def test_labels_roundtrip_and_validation(setup):
    client, store, eid = setup
    assert client.get(f"/api/experiments/{eid}/labels").json() == []
    client.get(f"/api/experiments/{eid}/view", params={"layer": 1, "mode": "token"})
    client.get(f"/api/experiments/{eid}/scores")
    lab = [{"name": "early", "color": "#123456", "spans": [[r, 3, 5] for r in range(0, 16, 2)]}]
    cache = store.cache_dir(eid)
    kept = {p.name: p.stat().st_mtime_ns for p in [cache / "scores.json", *cache.glob("view-*.npz")]}
    assert client.put(f"/api/experiments/{eid}/labels", json=lab).status_code == 200
    assert client.get(f"/api/experiments/{eid}/labels").json() == lab
    # the geometry and set scores do not depend on the labels: kept as they were
    assert {p.name: p.stat().st_mtime_ns for p in [cache / "scores.json", *cache.glob("view-*.npz")]} == kept
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 1, "mode": "token"}).json()
    assert "early" in v["scores"] and "A" in v["scores"]
    s = client.get(f"/api/experiments/{eid}/scores").json()
    assert "early" in s["token"][1] and "A" in s["token"][0]
    for bad in ([{"name": "x", "color": "#000000", "spans": [[999, 0, 1]]}],
                [{"name": "x", "color": "#000000", "spans": [[0, 4, 2]]}],
                [{"name": "x", "color": "#000000", "spans": [[0, 0, 9]]}],
                [{"name": "", "color": "#000000", "spans": []}],
                [{"name": "x", "color": "#000000", "spans": []}, {"name": "x", "color": "#000000", "spans": []}],
                [{"name": "x", "spans": "no"}],
                [{"name": "x", "color": "red", "spans": []}]):
        r = client.put(f"/api/experiments/{eid}/labels", json=bad)
        assert r.status_code == 400, bad
    assert client.get(f"/api/experiments/{eid}/labels").json() == lab


def test_discovery_not_run_404(client, eid):
    r = client.get(f"/api/experiments/{eid}/discovery", params={"variant": "token", "k": 8})
    assert r.status_code == 404 and r.json()["detail"] == "not run"
    assert client.get(f"/api/experiments/{eid}").json()["discovery"] == []


def test_detail_lists_discovery_files(setup):
    """The page learns which discovery results exist from the detail (no 404 probing)."""
    client, store, eid = setup
    for name in ("discovery-token-k8.json", "discovery-smooth-k16.json", "discovery-token-k8.json.tmp", "view-x.npz"):
        (store.cache_dir(eid) / name).write_text("{}")
    assert client.get(f"/api/experiments/{eid}").json()["discovery"] == [
        {"variant": "smooth", "k": 16}, {"variant": "token", "k": 8}]


def fake_capture(gate=None, fail=False):
    """A stand-in for capture_experiment: synthetic states (4 points, d=16; set 0 shifted from point 2 on)."""
    def capture(rt, store, eid, progress, batch_size=16):
        if gate is not None:
            gate.wait(10)
        if fail:
            raise RuntimeError("the GPU caught fire")
        spec, rng = store.spec(eid), np.random.default_rng(0)
        runs = [(si, pi, k) for si, s in enumerate(spec.sets) for pi in range(len(s.prompts))
                for k in range(spec.samples)]
        w = store.writer(eid)
        for run, (si, pi, k) in enumerate(runs):
            n = 3 + spec.max_new_tokens
            st = rng.normal(scale=0.3, size=(4, n, 16)) + rng.normal(size=16) * (pi + 1) * 0.1
            st[2:, 3:, 0] += 3.0 * (si == 0)
            w.append([TokenRow(run, si, pi, k, i, i < 3, 100 + i % 5, f"t{i % 5}", np.nan if i < 3 else 0.5)
                      for i in range(n)], st.astype(np.float16))
            progress(run + 1, len(runs))
        w.close()
    return capture


def small_spec(type="behavior", n_sets=2):
    sets = [{"name": f"s{i}", "color": "#888888", "prompts": [f"question {j}" for j in range(4)]}
            for i in range(n_sets)]
    return {"name": "small", "type": type, "model": MODEL, "sets": sets, "samples": 2, "max_new_tokens": 6}


def test_job_runs_capture_then_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    s = wait_idle(client)
    assert s["eid"] == eid and s["error"] is None and s["done"] == s["total"] == 4
    assert client.get(f"/api/experiments/{eid}").json()["meta"]["status"] == "done"
    assert (store.cache_dir(eid) / "scores.json").exists() and (store.cache_dir(eid) / "divergence.npy").exists()
    assert not list(store.cache_dir(eid).glob("discovery-*"))  # behavior experiments skip discovery
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 3, "mode": "token"}).json()
    assert v["scores"]["s0"]["acc"] > 0.9


def test_job_busy_and_delete_conflict(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture(gate))
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    assert client.get("/api/job").json()["stage"] == "capture"
    assert client.post("/api/experiments", json=small_spec()).status_code == 409
    assert client.delete(f"/api/experiments/{eid}").status_code == 409
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"}).status_code == 409
    gate.set()
    wait_idle(client)
    assert client.delete(f"/api/experiments/{eid}").status_code == 200


def test_job_failure_marks_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture(fail=True))
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    s = wait_idle(client)
    assert "GPU caught fire" in s["error"]
    e = client.get("/api/experiments").json()[0]
    assert e["status"] == "failed" and "GPU caught fire" in e["error"]


def test_discovery_job_and_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec("discovery", 3)).json()["id"]
    s = wait_idle(client)
    assert s["error"] is None
    d = client.get(f"/api/experiments/{eid}/discovery", params={"variant": "token", "k": 8}).json()
    assert len(d["layers"]) == 4 and "links" in d and all("members" not in c for L in d["layers"] for c in L)
    m = client.get(f"/api/experiments/{eid}/discovery/members",
                   params={"variant": "token", "k": 8, "layer": 2}).json()
    assert {int(c) for c in m} == {c["id"] for c in d["layers"][2]}
    assert sum(len(r) for r in m.values()) == 3 * 4 * 2 * 6  # every generated row in exactly one cluster
    assert client.get(f"/api/experiments/{eid}/discovery",
                      params={"variant": "smooth", "k": 8}).status_code == 404
    assert client.post(f"/api/experiments/{eid}/discovery", json={"variant": "bad", "ks": [8]}).status_code == 400
    assert client.post(f"/api/experiments/{eid}/discovery", json={"variant": "smooth", "ks": [4]}).status_code == 200
    s = wait_idle(client)
    assert s["error"] is None and s["eid"] == eid
    assert len(client.get(f"/api/experiments/{eid}/discovery",
                          params={"variant": "smooth", "k": 4}).json()["layers"]) == 4
    assert client.get(f"/api/experiments/{eid}/discovery/members",
                      params={"variant": "smooth", "k": 4, "layer": 9}).status_code == 400


def test_old_discovery_file_is_retagged_on_load(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec("discovery", 3)).json()["id"]
    assert wait_idle(client)["error"] is None
    path = store.cache_dir(eid) / "discovery-token-k8.json"
    doc = json.loads(path.read_text())
    fresh = [(c["tag"], c["stretch"]) for L in doc["layers"] for c in L if c["stable"]]
    assert fresh
    for L in doc["layers"]:  # as written before the new rule
        for c in L:
            if c["stable"]:
                c["entropy"], c["tag"] = 0.9, "mode"
                for f in ("spread", "stretch", "n_sets"):
                    del c[f]
    path.write_text(json.dumps(doc))
    client = TestClient(server.make_app(stub_rt(), store))  # a restarted server
    d = client.get(f"/api/experiments/{eid}/discovery", params={"variant": "token", "k": 8}).json()
    assert [(c["tag"], c["stretch"]) for L in d["layers"] for c in L if c["stable"]] == fresh
    saved = json.loads(path.read_text())
    assert all("entropy" not in c and "stretch" in c for L in saved["layers"] for c in L if c["stable"])


def test_detail_of_running_experiment_with_partial_line(tmp_path, make_experiment):
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store)
    client = TestClient(server.make_app(stub_rt(), store))
    store.set_status(eid, "running")  # as if a capture were writing it now
    with open(store.root / eid / "tokens.jsonl", "a") as f:
        f.write('{"run": 16, "set": 1, "pro')
    d = client.get(f"/api/experiments/{eid}").json()
    assert d["meta"]["status"] == "running" and len(d["runs"]) == 16


def test_discovery_failure_keeps_done_and_success_clears(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    real = jobs_mod.discover

    def broken(*a, **kw):
        raise RuntimeError("k-means diverged")
    monkeypatch.setattr(jobs_mod, "discover", broken)
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec("discovery", 3)).json()["id"]
    assert "k-means diverged" in wait_idle(client)["error"]
    m = client.get(f"/api/experiments/{eid}").json()["meta"]
    assert m["status"] == "done" and m["error"] == "Discovery failed: k-means diverged"
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"}).status_code == 200
    monkeypatch.setattr(jobs_mod, "discover", real)
    assert client.post(f"/api/experiments/{eid}/discovery", json={"variant": "token", "ks": [4]}).status_code == 200
    assert wait_idle(client)["error"] is None
    m = client.get(f"/api/experiments/{eid}").json()["meta"]
    assert m["status"] == "done" and m["error"] is None


def test_recompute_while_job_runs_is_409_at_once(setup, monkeypatch):
    client, store, eid = setup
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture(gate))
    job = client.post("/api/experiments", json=small_spec()).json()["id"]
    try:
        t0 = time.time()  # no cached view for eid: it needs the GPU the job holds
        r = client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"})
        assert r.status_code == 409 and job in r.json()["detail"] and "capture" in r.json()["detail"]
        assert time.time() - t0 < 5
        assert client.get(f"/api/experiments/{eid}/scores").status_code == 409
    finally:
        gate.set()
        wait_idle(client)
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"}).status_code == 200


SPANS = [[r, 3, 5] for r in range(0, 16, 2)]


def test_cached_view_served_during_job_with_label_scores_pending(setup, monkeypatch):
    # a labelled experiment whose view geometry is cached but whose label scores for the layer are not: while a job
    # holds the GPU, the view still comes back (set scores, no label scores, a pending note); after it, all of it
    client, store, eid = setup
    assert client.get(f"/api/experiments/{eid}/view", params={"layer": 1, "mode": "token"}).status_code == 200
    assert client.put(f"/api/experiments/{eid}/labels",
                      json=[{"name": "mine", "color": "#123456", "spans": SPANS}]).status_code == 200
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture(gate))
    job = client.post("/api/experiments", json=small_spec()).json()["id"]
    try:
        t0 = time.time()
        r = client.get(f"/api/experiments/{eid}/view", params={"layer": 1, "mode": "token"})
        assert time.time() - t0 < 5
        assert r.status_code == 200
        v = r.json()
        assert v["coords"] and "A" in v["scores"] and "mine" not in v["scores"]
        assert job in v["labels_pending"]
    finally:
        gate.set()
        wait_idle(client)
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 1, "mode": "token"}).json()
    assert "mine" in v["scores"] and v["labels_pending"] is None


def test_stale_compute_not_saved_after_delete_of_another(setup, make_experiment, monkeypatch):
    # a label-score compute starts, a labels PUT invalidates it, a DELETE of another experiment follows: the stale
    # result must still not be saved
    client, store, eid = setup
    other, _ = make_experiment(store, name="other")
    assert client.put(f"/api/experiments/{eid}/labels",
                      json=[{"name": "early", "color": "#123456", "spans": SPANS}]).status_code == 200
    started, release = threading.Event(), threading.Event()
    real = server.label_scores

    def slow(*a, **kw):
        started.set()
        release.wait(10)
        return real(*a, **kw)
    monkeypatch.setattr(server, "label_scores", slow)
    out = {}
    th = threading.Thread(target=lambda: out.update(
        r=client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"})))
    th.start()
    assert started.wait(10)
    lab = [{"name": "late", "color": "#123456", "spans": SPANS}]
    assert client.put(f"/api/experiments/{eid}/labels", json=lab).status_code == 200
    assert client.delete(f"/api/experiments/{other}").status_code == 200
    release.set()
    th.join(10)
    assert out["r"].status_code == 200
    assert (store.cache_dir(eid) / "view-token-L0.npz").exists()  # the view does not depend on the labels
    assert not (store.cache_dir(eid) / "label-scores-token.json").exists()  # the stale label scores were refused
    monkeypatch.setattr(server, "label_scores", real)
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"}).json()
    assert "late" in v["scores"] and "early" not in v["scores"]
    assert "late" in client.get(f"/api/experiments/{eid}/scores").json()["token"][0]


def test_label_save_keeps_views_and_computes_one_layer(setup, monkeypatch):
    """A labels PUT leaves the views and set scores; /view computes its own layer's label scores only, and /scores
    computes nothing (it never holds the GPU for long)."""
    client, store, eid = setup
    for k in range(4):
        client.get(f"/api/experiments/{eid}/view", params={"layer": k, "mode": "token"})
    client.get(f"/api/experiments/{eid}/scores")

    def no_views(*a, **kw):
        raise AssertionError("a view was recomputed")
    monkeypatch.setattr(server, "layer_view", no_views)
    calls, real = [], server.label_scores
    monkeypatch.setattr(server, "label_scores", lambda ds, k, mode: calls.append((k, mode)) or real(ds, k, mode))
    assert client.put(f"/api/experiments/{eid}/labels",
                      json=[{"name": "early", "color": "#123456", "spans": SPANS}]).status_code == 200
    s = client.get(f"/api/experiments/{eid}/scores").json()
    assert calls == [] and all("early" not in sc and "A" in sc for sc in s["token"])
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": "token"}).json()
    assert calls == [(2, "token")] and v["scores"]["early"]["acc"] is not None and "A" in v["scores"]
    client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": "token"})
    assert calls == [(2, "token")]  # cached
    s = client.get(f"/api/experiments/{eid}/scores").json()
    assert "early" in s["token"][2] and "early" not in s["token"][1]
    assert client.put(f"/api/experiments/{eid}/labels", json=[]).status_code == 200
    v = client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": "token"}).json()
    assert set(v["scores"]) == {"A", "B"} and calls == [(2, "token")]


def test_legacy_view_with_label_scores_is_filtered(setup):
    """Views cached before label scores were kept apart embed them: the label entries are dropped."""
    client, store, eid = setup
    from latent_views.analysis import load_view, save_view
    client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token"})
    cache = store.cache_dir(eid)
    v = load_view(cache, "token", 0)
    v["scores"]["gone"] = v["scores"]["A"]
    save_view(cache, "token", 0, v)
    assert set(client.get(f"/api/experiments/{eid}/view",
                          params={"layer": 0, "mode": "token"}).json()["scores"]) == {"A", "B"}


def test_delete_refused_while_pooled(setup, make_experiment):
    client, store, eid = setup
    a, _ = make_experiment(store, name="pools it", pool=[eid], seed=1)
    b, _ = make_experiment(store, name="also pools it", pool=[eid], seed=2)
    r = client.delete(f"/api/experiments/{eid}")
    assert r.status_code == 409
    d = r.json()["detail"]
    assert d.startswith("'synthetic' is pooled by: ") and d.endswith(". Delete those first.")
    assert "'pools it'" in d and "'also pools it'" in d and a in d and b in d
    assert (store.root / eid).exists()
    assert client.get(f"/api/experiments/{a}/view", params={"layer": 0, "mode": "token"}).status_code == 200
    assert client.delete(f"/api/experiments/{a}").status_code == 200
    assert client.delete(f"/api/experiments/{b}").status_code == 200
    assert client.delete(f"/api/experiments/{eid}").status_code == 200


def test_dataset_cache_is_bounded(tmp_path, make_experiment, monkeypatch):
    # with room for one experiment, opening A, B, then A again reads A from disk twice (least recently used dropped)
    store = Store(tmp_path / "d")
    a, _ = make_experiment(store, name="a")
    b, _ = make_experiment(store, name="b", seed=1)
    monkeypatch.setattr(server, "DATASET_CACHE", 1)
    opened = []
    real = server.Dataset.open
    monkeypatch.setattr(server.Dataset, "open", staticmethod(lambda st, eid, **kw: opened.append(eid) or real(st, eid, **kw)))
    client = TestClient(server.make_app(stub_rt(), store))
    for eid in (a, a, b, a):
        assert client.get(f"/api/experiments/{eid}/tokens-at", params={"pos": 0}).status_code == 200
    assert opened == [a, b, a]


class ByteTok:
    """A byte-level tokenizer for tests: id 1000 + b is the byte b; any other id is "t<id>"."""
    def decode(self, ids):
        return b"".join(bytes([i - 1000]) if 1000 <= i < 1256 else f"t{i}".encode() for i in ids).decode(
            "utf-8", errors="replace")

    def apply_chat_template(self, *a, **kw):
        return stub_template(*a, **kw)


def test_split_characters_repaired_on_open(tmp_path, make_experiment):
    # an experiment captured before token_texts: run 0's first four generated tokens are the four bytes of 🎉, each
    # stored as decoded alone ("�"). Opened with a real tokenizer, the emoji sits whole on the fourth token
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store)
    path = store.root / eid / "tokens.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    gen0 = [d for d in lines if d["run"] == 0 and not d["is_prompt"]][:4]
    for d, b in zip(gen0, "🎉".encode()):
        d["token_id"], d["text"] = 1000 + b, "�"
    path.write_text("".join(json.dumps(d) + "\n" for d in lines))
    rt = stub_rt()
    rt.tok = ByteTok()
    client = TestClient(server.make_app(rt, store))
    texts = [x["text"] for x in client.get(f"/api/experiments/{eid}/runs/0").json()["tokens"] if not x["is_prompt"]]
    assert texts[:4] == ["", "", "", "🎉"] and "�" not in "".join(texts)
    assert "\ufffd" in "".join(json.loads(x)["text"] for x in path.read_text().splitlines())  # store untouched


# ---- finding sources ------------------------------------------------------------------------------------------

def fake_sources(monkeypatch, gate=None):
    """Replace sources.direct / sources.ablate with fakes writing a small result (and direct's means file, as the
    real one does; the job saves direct's result); returns the list of calls."""
    from latent_views import sources
    calls = []

    def direct(rt, ds, store, eid, finding, members, progress=lambda d, t: None, **kw):
        calls.append(("direct", finding.key(), len(members)))
        if gate is not None:
            gate.wait(10)
        progress(1, 1)
        np.savez(sources.means_path(store, eid, finding.key()), **{"L0.MLP": np.zeros(16, np.float32)})
        comps = [{"key": "L0.MLP", "kind": "mlp", "layer": 0, "share": 1.0, "frac": 1.0, "ablation": None}]
        return {"finding": finding.to_dict(), "layer": finding.layer, "F": 1.0, "cap": 200, "baseline_cap": 100,
                "components": comps}

    def ablate(rt, ds, store, eid, finding, members, top=20, progress=lambda d, t: None, **kw):
        calls.append(("ablate", finding.key(), top))
        r = sources.load(store, eid, finding.key())
        if r is None:
            raise sources.FindingError("Run direct contribution first.")
        r.pop("finding")
        r.update(F_clean=0.9, ablation_top=1)
        r["components"][0]["ablation"] = {"effect": 0.9, "frac": 1.0, "disagree": False}
        progress(1, 1)
        sources.save(store, eid, finding, r)
        return {"finding": finding.to_dict(), **r}
    monkeypatch.setattr(sources, "direct", direct)
    monkeypatch.setattr(sources, "ablate", ablate)
    return calls


def test_sources_direct_job_and_get(setup, monkeypatch):
    client, store, eid = setup
    calls = fake_sources(monkeypatch)
    base = f"/api/experiments/{eid}/sources"
    assert client.get(base).json() == []
    assert client.get(f"{base}/set-L2-a-559aead0").json() == {"detail": "not run"}
    r = client.post(base, json={"kind": "set", "layer": 2, "name": "A"})
    assert r.status_code == 202 and r.json() == {"key": "set-L2-a-559aead0"}
    s = wait_idle(client)
    assert s["error"] is None and s["eid"] == eid and (s["done"], s["total"]) == (1, 1)
    assert calls == [("direct", "set-L2-a-559aead0", 4 * 2 * 6)]
    got = client.get(f"{base}/set-L2-a-559aead0").json()
    assert got["F"] == 1.0 and got["finding"]["name"] == "A" and got["finding"]["layer"] == 2
    r = client.post(base, json={"kind": "set", "layer": 2, "name": "A"})
    assert r.status_code == 200 and r.json() == {"key": "set-L2-a-559aead0", "cached": True}
    assert len(calls) == 1  # no second job
    assert client.get(base).json() == [{"key": "set-L2-a-559aead0", "finding": got["finding"], "has_ablation": False,
                                        "stale": False}]
    for top in (0, 61):
        assert client.post(f"{base}/set-L2-a-559aead0/ablate", json={"top": top}).status_code == 400
    r = client.post(f"{base}/set-L2-a-559aead0/ablate", json={"top": 3})
    assert r.status_code == 202 and r.json() == {"key": "set-L2-a-559aead0"}
    assert wait_idle(client)["error"] is None
    assert calls[-1] == ("ablate", "set-L2-a-559aead0", 3)
    assert client.get(f"{base}/set-L2-a-559aead0").json()["F_clean"] == 0.9
    assert client.get(base).json()[0]["has_ablation"] is True
    assert client.get(f"{base}/..%2Fexperiment").status_code in (400, 404)
    assert client.get("/api/experiments/nope/sources").status_code == 404


def test_sources_bad_finding_400(setup, monkeypatch):
    client, store, eid = setup
    fake_sources(monkeypatch)
    base = f"/api/experiments/{eid}/sources"
    for body, phrase in [({"kind": "set", "layer": 0, "name": "A"}, "embedding"),
                         ({"kind": "set", "layer": 2, "name": "Z"}, "no set named 'Z'"),
                         ({"kind": "label", "layer": 2, "name": "nope"}, "no hand label"),
                         ({"kind": "bogus", "layer": 2, "name": "A"}, "kind"),
                         ({"kind": "cluster", "layer": 2, "variant": "../x", "k": 8, "cluster": 0}, "variant"),
                         ({"kind": "cluster", "layer": 2, "variant": "token", "k": 8, "cluster": 0}, "discovery"),
                         ({"kind": "set", "name": "A"}, "layer")]:
        r = client.post(base, json=body)
        assert r.status_code == 400, body
        assert phrase in json.dumps(r.json()["detail"]), (body, r.json())
    assert client.get("/api/job").json()["stage"] is None


def test_ablate_before_direct_409(setup, monkeypatch):
    client, store, eid = setup
    calls = fake_sources(monkeypatch)
    r = client.post(f"/api/experiments/{eid}/sources/set-L2-a-559aead0/ablate", json={"top": 20})
    assert r.status_code == 409 and r.json()["detail"] == "Run direct contribution first."
    assert calls == []


def test_sources_busy_409(setup, monkeypatch):
    client, store, eid = setup
    fake_sources(monkeypatch)
    base = f"/api/experiments/{eid}/sources"
    client.post(base, json={"kind": "set", "layer": 2, "name": "A"})
    wait_idle(client)
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture(gate))
    client.post("/api/experiments", json=small_spec())
    try:
        r = client.post(base, json={"kind": "set", "layer": 3, "name": "A"})
        assert r.status_code == 409 and "already running" in r.json()["detail"]
        assert client.post(f"{base}/set-L2-a-559aead0/ablate", json={"top": 5}).status_code == 409
        # reading results and a cached POST never wait for the job
        assert client.get(f"{base}/set-L2-a-559aead0").status_code == 200
        assert client.get(base).status_code == 200
        assert client.post(base, json={"kind": "set", "layer": 2, "name": "A"}).json()["cached"] is True
    finally:
        gate.set()
        wait_idle(client)


def test_sources_job_blocks_other_jobs(setup, monkeypatch):
    client, store, eid = setup
    gate = threading.Event()
    fake_sources(monkeypatch, gate)
    client.post(f"/api/experiments/{eid}/sources", json={"kind": "set", "layer": 2, "name": "A"})
    try:
        s = client.get("/api/job").json()
        assert s["stage"] == "sources" and s["eid"] == eid
        assert client.post("/api/experiments", json=small_spec()).status_code == 409
        assert client.delete(f"/api/experiments/{eid}").status_code == 409
    finally:
        gate.set()
        wait_idle(client)


def test_sources_other_model_409(tmp_path, make_experiment, monkeypatch):
    store = Store(tmp_path / "d")
    other = "Qwen/Qwen3-1.7B"
    eid, _ = make_experiment(store, model=other)
    client = TestClient(server.make_app(stub_rt(), store))
    calls = fake_sources(monkeypatch)
    r = client.post(f"/api/experiments/{eid}/sources", json={"kind": "set", "layer": 2, "name": "A"})
    assert r.status_code == 409
    assert r.json()["detail"] == f"This experiment was captured with {other}; the server runs {MODEL}."
    from latent_views import sources
    sources.save(store, eid, sources.Finding("set", 2, "A"), {"F": 1.0, "cap": 200, "baseline_cap": 100})
    np.savez(sources.means_path(store, eid, "set-L2-a-559aead0"), x=np.zeros(1))
    r = client.post(f"/api/experiments/{eid}/sources/set-L2-a-559aead0/ablate", json={"top": 3})
    assert r.status_code == 409 and "captured with" in r.json()["detail"]
    assert calls == []


def test_label_edit_makes_result_stale(setup, monkeypatch):
    client, store, eid = setup
    calls = fake_sources(monkeypatch)
    base = f"/api/experiments/{eid}/sources"
    v1 = [{"name": "lab", "color": "#112233", "spans": [[0, 3, 5]]}]
    assert client.put(f"/api/experiments/{eid}/labels", json=v1).status_code == 200
    k1 = client.post(base, json={"kind": "label", "layer": 2, "name": "lab"}).json()["key"]
    wait_idle(client)
    assert client.get(f"{base}/{k1}").status_code == 200
    v2 = [{"name": "lab", "color": "#112233", "spans": [[0, 3, 6]]}]
    assert client.put(f"/api/experiments/{eid}/labels", json=v2).status_code == 200
    r = client.post(base, json={"kind": "label", "layer": 2, "name": "lab"})
    k2 = r.json()["key"]
    assert k2 != k1 and "cached" not in r.json()
    assert client.get(f"{base}/{k1}").status_code == 200  # the old result stays readable
    # the old result's label changed: ablating it would use other members
    r = client.post(f"{base}/{k1}/ablate", json={"top": 3})
    assert r.status_code == 409 and "changed" in r.json()["detail"]
    wait_idle(client)
    assert client.get(f"{base}/{k2}").status_code == 200
    assert [c[:2] for c in calls] == [("direct", k1), ("direct", k2)]
    assert {d["key"]: d["stale"] for d in client.get(base).json()} == {k1: True, k2: False}


def test_rerun_discovery_makes_cluster_result_stale(setup, monkeypatch):
    """A cluster whose members change (discovery re-run) gets a new key: no cached result, the old one still
    readable, and ablating the old one is refused."""
    from latent_views.dataset import Dataset
    from latent_views.discovery import discover
    client, store, eid = setup
    calls = fake_sources(monkeypatch)
    discover(Dataset.open(store, eid), store, eid, ks=(8,), variant="token")
    path = store.cache_dir(eid) / "discovery-token-k8.json"
    doc = json.loads(path.read_text())
    L, c = next((L, c) for L, cs in enumerate(doc["layers"]) if L >= 1 for c in cs if c["stable"])
    base = f"/api/experiments/{eid}/sources"
    body = {"kind": "cluster", "layer": L, "variant": "token", "k": 8, "cluster": c["id"]}
    k1 = client.post(base, json=body).json()["key"]
    wait_idle(client)
    assert client.post(base, json=body).json() == {"key": k1, "cached": True}
    c["members"] = sorted(c["members"])[:-1]
    path.write_text(json.dumps(doc))
    r = client.post(base, json=body)
    k2 = r.json()["key"]
    assert r.status_code == 202 and k2 != k1 and "cached" not in r.json()
    wait_idle(client)
    assert client.get(f"{base}/{k1}").status_code == 200 and client.get(f"{base}/{k2}").status_code == 200
    r = client.post(f"{base}/{k1}/ablate", json={"top": 3})
    assert r.status_code == 409 and "changed" in r.json()["detail"]
    assert [x[:2] for x in calls] == [("direct", k1), ("direct", k2)]


@pytest.mark.parametrize("names", [("A", "a"), ("喜び", "悲しみ"), ("C++", "C#")])
def test_similar_set_names_get_own_results(tmp_path, make_experiment, monkeypatch, names):
    """Set names that slug alike have their own keys and results: the second is never served the first's."""
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, sets={n: [f"question {i}" for i in range(4)] for n in names})
    client = TestClient(server.make_app(stub_rt(), store))
    calls = fake_sources(monkeypatch)
    base = f"/api/experiments/{eid}/sources"
    keys = []
    for n in names:
        r = client.post(base, json={"kind": "set", "layer": 2, "name": n})
        assert r.status_code == 202 and "cached" not in r.json(), (n, r.json())
        keys.append(r.json()["key"])
        assert wait_idle(client)["error"] is None
    assert keys[0] != keys[1] and len(calls) == 2
    for n, k in zip(names, keys):
        assert client.get(f"{base}/{k}").json()["finding"]["name"] == n


def test_cache_hit_requires_same_finding(setup, monkeypatch):
    """A stored result under the key whose finding differs (a key collision) is not served: the job runs."""
    from latent_views import sources
    client, store, eid = setup
    calls = fake_sources(monkeypatch)
    key = sources.Finding("set", 2, "A").key()
    other = {"kind": "set", "layer": 2, "name": "not A", "variant": None, "k": None, "cluster": None,
             "spans_hash": None, "members_hash": None}
    (store.cache_dir(eid) / f"sources-{key}.json").write_text(json.dumps({"finding": other, "F": 7.0}))
    r = client.post(f"/api/experiments/{eid}/sources", json={"kind": "set", "layer": 2, "name": "A"})
    assert r.status_code == 202 and r.json() == {"key": key}
    wait_idle(client)
    assert len(calls) == 1 and client.get(f"/api/experiments/{eid}/sources/{key}").json()["F"] == 1.0


def test_sources_pooled_other_model_409(tmp_path, make_experiment, monkeypatch):
    """An experiment pooling one captured with another model cannot be replayed: 409, no job."""
    store = Store(tmp_path / "d")
    other = "Qwen/Qwen3-1.7B"
    pid, _ = make_experiment(store, name="other", model=other)
    eid, _ = make_experiment(store, name="pools", pool=[pid], seed=1)
    client = TestClient(server.make_app(stub_rt(), store))
    calls = fake_sources(monkeypatch)
    r = client.post(f"/api/experiments/{eid}/sources", json={"kind": "set", "layer": 2, "name": "A"})
    assert r.status_code == 409 and other in r.json()["detail"]
    assert calls == [] and client.get("/api/job").json()["stage"] is None


def test_similarity_endpoint(client, eid):
    r = client.get(f"/api/experiments/{eid}/similarity", params={"layer": 3, "variant": "token", "k": 8})
    assert r.status_code == 200 and {"findings", "order", "cos", "overlap", "pairs", "notes"} <= set(r.json())
    assert client.get(f"/api/experiments/{eid}/similarity", params={"layer": 0}).status_code == 400
    assert client.get(f"/api/experiments/{eid}/similarity", params={"layer": 4}).status_code == 400
    assert client.get("/api/experiments/nope/similarity", params={"layer": 1}).status_code == 404
    assert client.get(f"/api/experiments/{eid}/similarity", params={"layer": 1, "other": "nope"}).status_code == 404
    assert client.get(f"/api/experiments/{eid}/similarity", params={"layer": 1, "other": eid}).status_code == 400


def test_similarity_other_rules(setup, make_experiment):
    client, store, eid = setup
    url = f"/api/experiments/{eid}/similarity"

    def other(**kw):
        o, _ = make_experiment(store, **kw)
        r = client.get(url, params={"layer": 2, "other": o})
        return r, o

    r, _ = other(name="m", model="other/model")
    assert r.status_code == 400 and "model" in r.json()["detail"]
    r, _ = other(name="np", n_points=5)
    assert r.status_code == 400 and "layers" in r.json()["detail"]
    r, _ = other(name="d", d=8)
    assert r.status_code == 400 and "state size" in r.json()["detail"]
    r, _ = other(name="run", status="running")
    assert r.status_code == 400 and "done" in r.json()["detail"]
    r, _ = other(name="pools", pool=[eid])
    assert r.status_code == 400 and "pool" in r.json()["detail"]
    o, _ = make_experiment(store, name="ok", seed=1)
    assert client.get(url, params={"layer": 2, "other": o}).status_code == 200
    # A pooling `other`
    a, _ = make_experiment(store, name="pooler", pool=[o])
    r = client.get(f"/api/experiments/{a}/similarity", params={"layer": 2, "other": o})
    assert r.status_code == 400 and "pool" in r.json()["detail"]


def test_similarity_refuses_experiments_sharing_a_pooled_experiment(setup, make_experiment):
    client, store, eid = setup
    x, _ = make_experiment(store, name="shared", seed=3)
    a, _ = make_experiment(store, name="poolsx-a", pool=[x], seed=4)
    b, _ = make_experiment(store, name="poolsx-b", pool=[x], seed=5)
    r = client.get(f"/api/experiments/{a}/similarity", params={"layer": 2, "other": b})
    assert r.status_code == 400 and "pool" in r.json()["detail"] and "\n" not in r.json()["detail"]


def test_similarity_cache_follows_other_experiments_labels(setup, make_experiment):
    client, store, eid = setup
    o, _ = make_experiment(store, name="other", seed=1)
    url = f"/api/experiments/{eid}/similarity"
    p = {"layer": 3, "other": o}
    first = client.get(url, params=p).json()
    lab = [{"name": "late", "color": "#123456", "spans": [[r, 3, 8] for r in range(0, 16, 2)]}]
    assert client.put(f"/api/experiments/{o}/labels", json=lab).status_code == 200
    names = [f["name"] for f in client.get(url, params=p).json()["findings"]]
    assert "late" in names and "late" not in [f["name"] for f in first["findings"]]


def test_similarity_cache_follows_labels(client, eid):
    url = f"/api/experiments/{eid}/similarity"
    p = {"layer": 3, "variant": "token", "k": 8}
    first = client.get(url, params=p).json()
    assert client.get(url, params=p).json() == first
    lab = [{"name": "early", "color": "#123456", "spans": [[r, 3, 8] for r in range(0, 16, 2)]}]
    assert client.put(f"/api/experiments/{eid}/labels", json=lab).status_code == 200
    names = [f["name"] for f in client.get(url, params=p).json()["findings"]]
    assert "early" in names and "early" not in [f["name"] for f in first["findings"]]


def test_delete_refuses_live_foreign_owner(setup, make_experiment):
    import socket
    import subprocess
    client, store, _ = setup
    other, _ = make_experiment(store, name="theirs", seed=5)
    proc = subprocess.Popen(["sleep", "30"])
    try:
        store._update_meta(other, status="running",
                           owner=dict(pid=proc.pid, host=socket.gethostname(), started="t"))
        r = client.delete(f"/api/experiments/{other}")
        assert r.status_code == 409
        assert r.json()["detail"] == (f"Experiment '{other}' is running under another server "
                                      f"(process {proc.pid}); wait for it to finish.")
        assert (store.root / other).exists()
    finally:
        proc.terminate()
        proc.wait()
    assert client.delete(f"/api/experiments/{other}").status_code == 200


# ---- replay ----------------------------------------------------------------------------------------------------

def replay_rt():
    """stub_rt plus what check_replay reads: a vocabulary and a decoder matching the synthetic tokens' texts."""
    rt = stub_rt()
    class Tok:
        apply_chat_template = staticmethod(stub_template)

        def __len__(self):
            return 1000

        def decode(self, ids):
            return "".join(f"t{i - 100}" for i in ids)
    rt.tok = Tok()
    return rt


def from_other_model(store, eid):
    doc = store._read(eid)
    doc["spec"]["model"] = "other/model"
    store._write(eid, doc)


def fake_replay(gate=None, fail=False):
    """A stand-in for replay_experiment: the source's rows, row for row, with random float16 states."""
    def replay_experiment(rt, store, source, eid, progress, batch_size=8):
        if gate is not None:
            gate.wait(10)
        if fail:
            raise RuntimeError("the other model fell over")
        t, rng = store.tokens(source), np.random.default_rng(1)
        runs = sorted(set(t.run.tolist()))
        w = store.writer(eid)
        for n, run in enumerate(runs, 1):
            idx = np.flatnonzero(t.run == run)
            idx = idx[np.argsort(t.pos[idx])]
            rows = [TokenRow(run, int(t.set[i]), int(t.prompt[i]), int(t.sample[i]), int(t.pos[i]),
                             bool(t.is_prompt[i]), int(t.token_id[i]), t.text[i], float("nan")) for i in idx]
            w.append(rows, rng.normal(size=(4, len(idx), 16)).astype(np.float16))
            progress(n, len(runs))
        w.close()
    return replay_experiment


@pytest.fixture
def rsetup(synthetic_store):
    store, eid, _ = synthetic_store
    from_other_model(store, eid)
    return TestClient(server.make_app(replay_rt(), store)), store, eid


def test_replay_endpoint_refusals(setup, monkeypatch):
    _, store, eid = setup
    client = TestClient(server.make_app(replay_rt(), store))
    r = client.post(f"/api/experiments/{eid}/replay")  # captured by this server's own model
    assert r.status_code == 400 and isinstance(r.json()["detail"], list) and "own model" in r.json()["detail"][0]
    assert client.post("/api/experiments/nope/replay").status_code == 404
    assert client.get("/api/experiments/nope/replays").status_code == 404
    assert client.get(f"/api/experiments/{eid}/replays").json() == []
    from_other_model(store, eid)
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "replay_experiment", fake_replay(gate))
    assert client.post(f"/api/experiments/{eid}/replay").status_code == 200
    r = client.post(f"/api/experiments/{eid}/replay")
    assert r.status_code == 409
    gate.set()
    wait_idle(client)


def test_replay_job_runs_end_to_end(rsetup, monkeypatch):
    client, store, eid = rsetup
    monkeypatch.setattr(jobs_mod, "replay_experiment", fake_replay())
    new = client.post(f"/api/experiments/{eid}/replay").json()["id"]
    assert new != eid
    s = wait_idle(client)
    assert s["error"] is None and s["eid"] == new
    d = client.get(f"/api/experiments/{new}").json()
    assert d["meta"]["status"] == "done" and d["spec"]["replay_of"] == eid and d["spec"]["model"] == MODEL
    assert len(d["runs"]) == 16 and d["meta"]["n_tokens"] == store.meta(eid)["n_tokens"]
    assert (store.cache_dir(new) / "scores.json").exists()
    assert {(x["variant"], x["k"]) for x in d["discovery"]} == {("token", 8), ("token", 16), ("token", 32)}
    got = client.get(f"/api/experiments/{eid}/replays").json()
    assert got == [{"id": new, "model": MODEL, "status": "done", "n_tokens": d["meta"]["n_tokens"]}]
    assert client.post(f"/api/experiments/{new}/replay").status_code == 400  # a replay is not replayed


def test_replay_failure_marks_failed(rsetup, monkeypatch):
    client, store, eid = rsetup
    monkeypatch.setattr(jobs_mod, "replay_experiment", fake_replay(fail=True))
    new = client.post(f"/api/experiments/{eid}/replay").json()["id"]
    s = wait_idle(client)
    assert "fell over" in s["error"]
    m = store.meta(new)
    assert m["status"] == "failed" and "fell over" in m["error"]
    assert client.get(f"/api/experiments/{eid}/replays").json()[0]["status"] == "failed"
    assert client.delete(f"/api/experiments/{new}").status_code == 200


def test_replay_interrupted_is_deletable(rsetup):
    import subprocess
    import sys
    client, store, eid = rsetup
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    rep = store.create(server.ExperimentSpec.from_dict({**store.spec(eid).to_dict(), "model": MODEL,
                                                        "replay_of": eid}), 4, 16)
    doc = store._read(rep)
    doc["meta"]["owner"]["pid"] = p.pid
    store._write(rep, doc)
    client = TestClient(server.make_app(replay_rt(), store))  # starting marks runs of dead processes interrupted
    assert store.meta(rep)["status"] == "interrupted"
    assert client.delete(f"/api/experiments/{rep}").status_code == 200


def test_delete_source_refused_while_replay_runs(rsetup, monkeypatch):
    client, store, eid = rsetup
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "replay_experiment", fake_replay(gate))
    new = client.post(f"/api/experiments/{eid}/replay").json()["id"]
    r = client.delete(f"/api/experiments/{eid}")
    assert r.status_code == 409 and f"The running job replays experiment '{eid}'; wait for it to finish." in r.json()["detail"]
    gate.set()
    wait_idle(client)
    assert client.delete(f"/api/experiments/{eid}").status_code == 200  # a finished replay does not pin its source
    assert store.meta(new)["status"] == "done"


# ---- comparison ------------------------------------------------------------------------------------------------

def comparison_pair(store, eid, discover_both=True):
    """A replay of eid (identical token table, other states, another model) with discovery in both. Returns its id."""
    from latent_views.dataset import Dataset
    from latent_views.discovery import discover
    from tests.conftest import _make_experiment
    from_other_model(store, eid)
    rep, _ = _make_experiment(store, name="rep", seed=2)
    doc = store._read(rep)
    doc["spec"]["replay_of"] = eid
    store._write(rep, doc)
    for e in (eid, rep) if discover_both else (eid,):
        discover(Dataset.open(store, e), store, e, ks=(8,), variant="token")
    return rep


def test_comparison_endpoint(setup):
    client, store, eid = setup
    rep = comparison_pair(store, eid)
    r = client.get(f"/api/experiments/{eid}/comparison", params={"replay": rep, "layer": 2})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"replay", "replay_model", "layer", "clusters", "strip", "notes"}
    assert d["replay"] == rep and d["replay_model"] == MODEL and d["layer"] == 2
    assert len(d["strip"]) == store.meta(eid)["n_points"] and isinstance(d["notes"], list)
    src = json.loads((store.cache_dir(eid) / "discovery-token-k8.json").read_text())
    assert len(d["clusters"]) == sum(1 for c in src["layers"][2] if c["stable"])
    assert all(c["verdict"] in ("new", "unscored", "readable", "has") and "members" not in c for c in d["clusters"])


def test_comparison_refusals(setup):
    client, store, eid = setup
    rep = comparison_pair(store, eid)
    other = comparison_pair(store, eid, discover_both=False)
    url = f"/api/experiments/{eid}/comparison"

    def get(**kw):
        return client.get(url, params={"replay": rep, "layer": 2, **kw})
    for r in (get(layer=0), get(layer=99), get(replay=eid), get(replay=other), get(variant="x"), get(k=16)):
        assert r.status_code == 400 and isinstance(r.json()["detail"], str), r.text
    assert "above 0" in get(layer=0).json()["detail"]
    assert "not a replay" in get(replay=eid).json()["detail"]
    assert other in get(replay=other).json()["detail"] and "replay" in get(replay=other).json()["detail"]
    assert eid in get(k=16).json()["detail"] and "k 16" in get(k=16).json()["detail"]
    assert client.get("/api/experiments/nope/comparison", params={"replay": rep, "layer": 2}).status_code == 404
    assert get(replay="nope").status_code == 404
    # the source without discovery: the sentence names the source
    (store.cache_dir(eid) / "discovery-token-k8.json").unlink()
    r = get()
    assert r.status_code == 400 and eid in r.json()["detail"]


def test_comparison_cache_follows_discovery(setup):
    from latent_views.dataset import Dataset
    from latent_views.discovery import discover
    client, store, eid = setup
    rep = comparison_pair(store, eid)
    p = {"replay": rep, "layer": 2}
    a = client.get(f"/api/experiments/{eid}/comparison", params=p).json()
    assert client.get(f"/api/experiments/{eid}/comparison", params=p).json() == a
    path = store.cache_dir(rep) / "discovery-token-k8.json"
    doc = json.loads(path.read_text())
    for layer in doc["layers"]:
        layer.clear()  # the replay has no clusters now: nothing can match
    path.write_text(json.dumps(doc))
    b = client.get(f"/api/experiments/{eid}/comparison", params=p).json()
    assert b != a and all(c["verdict"] != "has" for c in b["clusters"]) and all(s["has"] == 0 for s in b["strip"])


def test_delete_allowed_when_owner_pid_was_reused(setup, make_experiment):
    import socket
    import subprocess
    client, store, _ = setup
    other, _ = make_experiment(store, name="stale", seed=5)
    proc = subprocess.Popen(["sleep", "30"])
    try:
        store._update_meta(other, status="running", owner=dict(pid=proc.pid, host=socket.gethostname(), started="t",
                                                               boot_id="x", proc_start="1"))
        assert client.delete(f"/api/experiments/{other}").status_code == 200
    finally:
        proc.terminate()
        proc.wait()


def test_delete_refuses_foreign_host_owner_with_our_pid_number(setup, make_experiment):
    import os
    client, store, _ = setup
    other, _ = make_experiment(store, name="far", seed=5)
    store._update_meta(other, status="running", owner=dict(pid=os.getpid(), host="elsewhere.invalid", started="t"))
    r = client.delete(f"/api/experiments/{other}")
    assert r.status_code == 409 and "another server" in r.json()["detail"]


def test_comparison_single_flight(setup, monkeypatch):
    from latent_views import comparison
    client, store, eid = setup
    rep = comparison_pair(store, eid)
    calls, gate, entered = [], threading.Event(), threading.Event()
    real = comparison.compare_clusters

    def counting(*a, **k):
        calls.append(1)
        entered.set()
        gate.wait(10)
        return real(*a, **k)
    monkeypatch.setattr(comparison, "compare_clusters", counting)
    got = []
    params = {"replay": rep, "layer": 2}
    ts = [threading.Thread(target=lambda: got.append(client.get(f"/api/experiments/{eid}/comparison", params=params)))
          for _ in range(2)]
    ts[0].start()
    assert entered.wait(10)
    ts[1].start()
    time.sleep(0.3)  # the second request waits for the first
    gate.set()
    for t in ts:
        t.join(10)
    assert len(calls) == 1 and [r.status_code for r in got] == [200, 200] and got[0].json() == got[1].json()


def test_comparison_single_flight_clears_after_failure(setup, monkeypatch):
    from latent_views import comparison
    client, store, eid = setup
    rep = comparison_pair(store, eid)
    real = comparison.compare_clusters
    boom = [True]

    def flaky(*a, **k):
        if boom[0]:
            raise RuntimeError("boom")
        return real(*a, **k)
    monkeypatch.setattr(comparison, "compare_clusters", flaky)
    app_client = TestClient(client.app, raise_server_exceptions=False)
    params = {"replay": rep, "layer": 2}
    assert app_client.get(f"/api/experiments/{eid}/comparison", params=params).status_code == 500
    boom[0] = False
    assert app_client.get(f"/api/experiments/{eid}/comparison", params=params).status_code == 200


# ---- UMAP -------------------------------------------------------------------------------------------------------

def fake_fit(X, init):
    """A stand-in for cuML: the first three columns (so layouts are deterministic and need no GPU)."""
    return np.asarray(X[:, :3], np.float32)


@pytest.fixture
def fake_umap(monkeypatch):
    from latent_views import umap_layout
    monkeypatch.setattr(umap_layout, "_fit", fake_fit)
    monkeypatch.setattr(umap_layout, "_free_gpu_pools", lambda: None)
    monkeypatch.setattr(umap_layout, "available", lambda: True)
    return umap_layout


def test_view_umap_projection(setup, fake_umap):
    client, store, eid = setup
    fake_umap.compute_layouts(__import__("latent_views.dataset", fromlist=["Dataset"]).Dataset.open(store, eid),
                              store, eid)
    for mode in ("token", "run"):
        p = client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": mode}).json()
        u = client.get(f"/api/experiments/{eid}/view", params={"layer": 2, "mode": mode, "projection": "umap"}).json()
        coords, center, scale = fake_umap.load_layout(store, eid, mode, 2)
        assert u["rows"] == p["rows"] and u["sets"] == p["sets"] and u["runs"] == p["runs"]
        assert np.allclose(u["coords"], coords.reshape(-1), atol=1e-4) and len(u["coords"]) == 3 * len(u["rows"])
        assert u["center"] == pytest.approx(center) and u["scale"] == pytest.approx(scale)
        assert u["coords"] != p["coords"] and "A" in u["scores"]
    assert client.get(f"/api/experiments/{eid}").json()["umap"] == {"token": True, "run": True}


def test_view_umap_missing_404(client, eid):
    r = client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token", "projection": "umap"})
    assert r.status_code == 404 and "No UMAP layout yet." in r.json()["detail"]
    assert client.get(f"/api/experiments/{eid}").json()["umap"] == {"token": False, "run": False}


def test_view_bad_projection_400(client, eid):
    r = client.get(f"/api/experiments/{eid}/view", params={"layer": 0, "mode": "token", "projection": "tsne"})
    assert r.status_code == 400


def test_post_umap_without_cuml_400(client, eid, monkeypatch):
    from latent_views import umap_layout
    monkeypatch.setattr(umap_layout, "available", lambda: False)
    r = client.post(f"/api/experiments/{eid}/umap")
    assert r.status_code == 400 and r.json()["detail"] == "UMAP needs cuML (the umap dependency group): run uv sync, then restart the server"
    assert client.post("/api/experiments/nope/umap").status_code == 404


def test_post_umap_runs_job(setup, fake_umap):
    client, store, eid = setup
    r = client.post(f"/api/experiments/{eid}/umap")
    assert r.status_code == 200
    s = wait_idle(client)
    assert s["error"] is None and s["eid"] == eid and s["done"] == s["total"] == 8
    assert client.get(f"/api/experiments/{eid}").json()["umap"] == {"token": True, "run": True}
    assert client.get(f"/api/experiments/{eid}").json()["meta"]["status"] == "done"


def test_post_umap_busy_409(tmp_path, monkeypatch, fake_umap):
    gate = threading.Event()
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture(gate))
    client = TestClient(server.make_app(stub_rt(), Store(tmp_path / "d")))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    assert client.post(f"/api/experiments/{eid}/umap").status_code in (409,)  # not done / busy
    gate.set()
    wait_idle(client)


def test_capture_job_runs_umap_when_available(tmp_path, monkeypatch, fake_umap):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    assert wait_idle(client)["error"] is None
    assert client.get(f"/api/experiments/{eid}").json()["umap"]["token"] is True
    assert client.get(f"/api/experiments/{eid}/view",
                      params={"layer": 1, "mode": "token", "projection": "umap"}).status_code == 200


def test_capture_job_without_cuml_finishes_done(tmp_path, monkeypatch):
    from latent_views import umap_layout
    monkeypatch.setattr(umap_layout, "available", lambda: False)
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    assert wait_idle(client)["error"] is None
    m = client.get(f"/api/experiments/{eid}").json()
    assert m["meta"]["status"] == "done" and m["umap"] == {"token": False, "run": False}


def test_umap_failure_in_capture_job_keeps_done(tmp_path, monkeypatch, fake_umap):
    def boom(X, init):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(fake_umap, "_fit", boom)
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    client = TestClient(server.make_app(stub_rt(), Store(tmp_path / "d")))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    assert wait_idle(client)["error"] == "UMAP failed: out of memory"
    m = client.get(f"/api/experiments/{eid}").json()
    assert m["meta"]["status"] == "done" and not m["meta"].get("error")


def test_info_reports_umap(client, monkeypatch):
    from latent_views import umap_layout
    monkeypatch.setattr(umap_layout, "available", lambda: True)
    assert client.get("/api/info").json()["umap"] is True
    monkeypatch.setattr(umap_layout, "available", lambda: False)
    assert client.get("/api/info").json()["umap"] is False


def test_view_umap_regions_centroids_from_layout(tmp_path, make_experiment, fake_umap):
    from latent_views.dataset import Dataset
    store = Store(tmp_path / "d")
    sets = {n: [f"{n} {i}" for i in range(4)] for n in ("animals", "cities", "foods", "tools", "numbers")}
    atlas, _ = make_experiment(store, name="atlas", type="atlas", samples=1, sets=sets)
    fake_umap.compute_layouts(Dataset.open(store, atlas), store, atlas)
    client = TestClient(server.make_app(stub_rt(), store))
    for mode in ("token", "run"):
        pca = client.get(f"/api/experiments/{atlas}/view", params={"layer": 2, "mode": mode}).json()
        u = client.get(f"/api/experiments/{atlas}/view",
                       params={"layer": 2, "mode": mode, "projection": "umap"}).json()
        xyz, names = np.asarray(u["coords"]).reshape(-1, 3), np.array([list(sets)[i] for i in u["sets"]])
        assert set(u["regions"]) == set(sets)
        for name, r in u["regions"].items():
            assert r["centroid"] == pytest.approx(xyz[names == name].mean(0), abs=1e-4)
            assert r["centroid"] != pytest.approx(pca["regions"][name]["centroid"])
            assert r["others"] == pca["regions"][name]["others"] and r["spread"] == pca["regions"][name]["spread"]


def test_anomalies_missing_then_computed(client, eid):
    r = client.get(f"/api/experiments/{eid}/anomalies").json()
    assert r["b_status"] == "missing" and r["spans"] == []
    assert client.post(f"/api/experiments/{eid}/anomalies", json={"what": "b"}).status_code == 200
    wait_idle(client)
    r = client.get(f"/api/experiments/{eid}/anomalies").json()
    assert r["b_status"] == "ok" and r["c_status"] == "missing" and "overlap" in r["header"]


@pytest.mark.parametrize("q", ["percentile=0", "percentile=100", "limit=0", "limit=1001", "sort=zz"])
def test_anomalies_bad_params(client, eid, q):
    r = client.get(f"/api/experiments/{eid}/anomalies?{q}")
    assert r.status_code == 400 and str(r.json()["detail"]).endswith(".")


def test_anomaly_post_bad_what(client, eid):
    assert client.post(f"/api/experiments/{eid}/anomalies", json={"what": "x"}).status_code == 400


def test_anomaly_c_refused_for_other_model(setup):
    _, store, eid = setup
    other = SimpleNamespace(**{**vars(stub_rt()), "name": "other/model"})
    client = TestClient(server.make_app(other, store))
    assert client.post(f"/api/experiments/{eid}/anomalies", json={"what": "c"}).status_code == 409


def test_job_runs_b_after_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    s = wait_idle(client)
    assert s["error"] is None
    assert (store.cache_dir(eid) / "anomaly-b.npz").exists()


def test_anomaly_failure_keeps_done_and_umap_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "capture_experiment", fake_capture())
    monkeypatch.setattr(jobs_mod, "score_b", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    seen = []
    monkeypatch.setattr(jobs_mod.umap_layout, "available", lambda: True)
    monkeypatch.setattr(jobs_mod.umap_layout, "compute_layouts", lambda *a, **k: seen.append(1))
    store = Store(tmp_path / "d")
    client = TestClient(server.make_app(stub_rt(), store))
    eid = client.post("/api/experiments", json=small_spec()).json()["id"]
    s = wait_idle(client)
    assert s["error"] == "Anomaly scoring failed: boom" and seen
    assert client.get(f"/api/experiments/{eid}").json()["meta"]["status"] == "done"


def test_span_detail(client, eid):
    url = f"/api/experiments/{eid}/anomalies/span"
    assert client.get(url, params={"run": 0, "start": 0, "end": 1}).status_code == 404  # B not computed
    client.post(f"/api/experiments/{eid}/anomalies", json={"what": "b"})
    wait_idle(client)
    runs = client.get(f"/api/experiments/{eid}").json()["runs"]
    r = client.get(url, params={"run": 0, "start": 3, "end": 4})
    assert r.status_code == 200, r.text
    assert len(r.json()["tokens"]) == 2
    for p in ({"run": 0, "start": 0, "end": 999}, {"run": 0, "start": 3, "end": 2}, {"run": 0, "start": -1, "end": 1},
              {"run": 999, "start": 0, "end": 1}):
        r = client.get(url, params=p)
        assert r.status_code == 400 and str(r.json()["detail"]).endswith(".")
