import json
import os
import types

import numpy as np

from latent_views import depth_profile
from latent_views.dataset import Dataset
from latent_views.depth_profile import (DRIVERS, Lens, deciding_rows, load_c, save_c, settle_and_flips)


def test_settle_and_flips():
    top1 = np.array([[7, 8, 7, 9, 9, 9]]); rank = np.array([[3, 2, 1, 0, 0, 0]])
    s, f = settle_and_flips(top1, rank)
    assert s.tolist() == [3] and f.tolist() == [3]


def test_settle_reverses_late():
    top1 = np.array([[9, 9, 9, 4, 9]]); rank = np.array([[0, 0, 0, 1, 0]])
    assert settle_and_flips(top1, rank)[0].tolist() == [4]


def test_deciding_rows_first_generated_uses_last_prompt(synthetic_store):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    rows, dec = deciding_rows(ds); t = ds.tokens
    assert (t.run[dec] == t.run[rows]).all() and (t.pos[dec] == t.pos[rows] - 1).all()
    assert t.is_prompt[dec[t.pos[rows] == 3]].all()   # n_prompt = 3


def _fake_rt(tmp_path, mtime):
    p = tmp_path / "tuned-lens.pt"
    p.write_bytes(b"x")
    os.utime(p, (mtime, mtime))
    return types.SimpleNamespace(name="m/x"), p


def test_c_cache_stale_on_lens_change(synthetic_store, tmp_path, monkeypatch):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    rt, p = _fake_rt(tmp_path, 1.0)
    monkeypatch.setattr(depth_profile, "lens_path", lambda r: str(p))
    arrays = {"rows": np.arange(3)}
    assert load_c(store, eid, ds, rt)[0] == "missing"
    save_c(store, eid, arrays, ds, rt, Lens("tuned"))
    status, got = load_c(store, eid, ds, rt)
    assert status == "ok" and got["lens"] == "tuned" and got["rows"].tolist() == [0, 1, 2]
    assert load_c(store, eid, ds)[0] == "ok"
    os.utime(p, (2.0, 2.0))
    assert load_c(store, eid, ds, rt)[0] == "stale"
    assert load_c(store, eid, ds)[0] == "ok"   # no rt: lens mtime not checked


def test_c_cache_unreadable_is_not_an_error(synthetic_store, tmp_path, monkeypatch):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    rt, p = _fake_rt(tmp_path, 1.0)
    monkeypatch.setattr(depth_profile, "lens_path", lambda r: str(p))
    save_c(store, eid, {"rows": np.arange(3)}, ds, rt, Lens("tuned"))
    c = store.cache_dir(eid)
    (c / "anomaly-c.npz").write_bytes(b"not a zip")
    assert load_c(store, eid, ds, rt)[0] in ("missing", "stale")
    save_c(store, eid, {"rows": np.arange(3)}, ds, rt, Lens("tuned"))
    (c / "anomaly-c.json").write_text("{bad")
    assert load_c(store, eid, ds, rt)[0] in ("missing", "stale")


class _FakeLens(Lens):
    """Logits from a fixed random projection of the hidden state: no model."""
    def __init__(self, V=40, d=16):
        super().__init__("logit")
        self.W = np.random.default_rng(1).normal(size=(d, V)).astype(np.float32)

    def logits(self, h, k):
        import torch
        return h.float() @ torch.from_numpy(self.W)


def test_score_c_shapes_and_empty(tmp_path, make_experiment):
    from latent_views.store import Store
    store = Store(tmp_path); eid, _ = make_experiment(store, n_gen=6)
    ds = Dataset.open(store, eid)
    rt = types.SimpleNamespace(name="m/x", dev="cpu", lock=__import__("threading").RLock())
    a = depth_profile.score_c(rt, ds, _FakeLens(), batch=7)
    n, P = int((~ds.tokens.is_prompt).sum()), ds.n_points
    assert a["top1"].shape == (n, P) and a["top1"].dtype == np.int32
    assert a["step"].shape == (n, P - 1) and a["step"].dtype == np.float16
    assert a["norm"].shape == (n, P) and a["settle"].dtype == np.int16 and a["flips"].dtype == np.int16
    assert a["score"].dtype == np.float32 and a["driver"].dtype == np.int8
    assert a["driver"].max() < len(DRIVERS)
    assert np.array_equal(a["sampled_not_top"], ds.tokens.token_id[a["rows"]] != a["top1"][:, -1])
    assert np.array_equal(np.isnan(a["score"]), a["driver"] == -1)
    store2 = Store(tmp_path / "e"); eid2, _ = make_experiment(store2, n_gen=0)
    e = depth_profile.score_c(rt, Dataset.open(store2, eid2), _FakeLens())
    assert len(e["rows"]) == 0 and e["step"].shape == (0, P - 1) and e["top1"].dtype == np.int32
    assert e["driver"].dtype == np.int8 and e["score"].dtype == np.float32


def _cpu_rt():
    return types.SimpleNamespace(name="m/x", dev="cpu", lock=__import__("threading").RLock())


def _six(tmp_path, make_experiment, monkeypatch):
    from latent_views.store import Store
    def vecs(ds, ids):   # every type its own direction: nothing borrows, so L0 cannot change the keys
        u = np.unique(ids)
        return {int(t): np.eye(len(u))[i] for i, t in enumerate(u)}
    monkeypatch.setattr(depth_profile, "_type_vecs", vecs)
    store = Store(tmp_path)
    eid, _ = make_experiment(store, n_gen=6, samples=2, sets={"A": [f"q{i}" for i in range(6)]})
    return store, eid


def test_c_excludes_point0(tmp_path, make_experiment, monkeypatch):
    store, eid = _six(tmp_path, make_experiment, monkeypatch)
    a = depth_profile.score_c(_cpu_rt(), Dataset.open(store, eid), _FakeLens())
    t = Dataset.open(store, eid).tokens
    i = int(np.flatnonzero((t.run[a["rows"]] == 3) & (t.pos[a["rows"]] == 6))[0])
    dec = int(a["deciding"][i])
    n, d = store.meta(eid)["n_tokens"], store.meta(eid)["d_model"]
    m = np.memmap(store.root / eid / "states" / "L0.bin", np.float16, "r+", shape=(n, d))
    m[dec] = (m[dec].astype(np.float32) * 100).astype(np.float16)
    m.flush()
    b = depth_profile.score_c(_cpu_rt(), Dataset.open(store, eid), _FakeLens())
    assert b["norm"][i, 0] > 10 * a["norm"][i, 0]
    assert np.isfinite(a["z_norm"][i]) and np.isfinite(a["z_step"][i])
    assert b["z_norm"][i] == a["z_norm"][i] and b["z_step"][i] == a["z_step"][i]


def test_c_count_fields(tmp_path, make_experiment, monkeypatch):
    from latent_views.store import Store
    store, eid = _six(tmp_path, make_experiment, monkeypatch)
    ds = Dataset.open(store, eid)
    a = depth_profile.score_c(_cpu_rt(), ds, _FakeLens())
    n = len(a["rows"])
    assert a["count"].dtype == np.int32 and a["units"].dtype == np.int32 and a["borrowed"].dtype == bool
    assert len(a["count"]) == len(a["units"]) == len(a["borrowed"]) == n
    first = ds.tokens.is_prompt[a["deciding"]]   # the first generated token's deciding row is a prompt row
    assert first.any() and (a["count"][first] == 0).all() and np.isnan(a["z_norm"][first]).all()
    assert (a["count"][~first] == 10).all() and (a["units"][~first] == 5).all()
    store2 = Store(tmp_path / "e"); eid2, _ = make_experiment(store2, n_gen=0)
    e = depth_profile.score_c(_cpu_rt(), Dataset.open(store2, eid2), _FakeLens())
    assert e["count"].dtype == np.int32 and e["units"].dtype == np.int32 and e["borrowed"].dtype == bool
    assert len(e["count"]) == len(e["units"]) == len(e["borrowed"]) == 0
