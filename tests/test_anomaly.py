import json

import numpy as np
import pytest

from latent_views.anomaly import load_b, save_b, score_b
from latent_views.dataset import Dataset
from latent_views.store import Store


def _shift_state(store, eid, row, from_point, vec):
    n, d = store.meta(eid)["n_tokens"], store.meta(eid)["d_model"]
    for k in range(from_point, store.meta(eid)["n_points"]):
        m = np.memmap(store.root / eid / "states" / f"L{k}.bin", np.float16, "r+", shape=(n, d))
        m[row] = (m[row].astype(np.float32) + vec).astype(np.float16)
        m.flush()


def _type_component(store, eid, scale=1.0, seed=0):
    """Give each token type a fixed random vector, added to every row of that type at every readout point, so
    occurrences of a type cohere (the fixture's states are otherwise prompt mean + noise, with nothing per type)."""
    meta = store.meta(eid); n, d = meta["n_tokens"], meta["d_model"]
    ids = store.tokens(eid).token_id
    rng = np.random.default_rng(seed)
    vecs = {int(t): rng.normal(size=d) * scale for t in np.unique(ids)}
    add = np.stack([vecs[int(t)] for t in ids])
    for k in range(meta["n_points"]):
        m = np.memmap(store.root / eid / "states" / f"L{k}.bin", np.float16, "r+", shape=(n, d))
        m[:] = (m.astype(np.float32) + add).astype(np.float16)
        m.flush()


@pytest.mark.parametrize("seed", range(6))
def test_moved_occurrence_ranks_top(tmp_path, make_experiment, seed):
    store = Store(tmp_path); eid, _ = make_experiment(store, offset=0.0, samples=2, n_gen=6, seed=seed)
    _type_component(store, eid, seed=seed)
    t = Dataset.open(store, eid).tokens
    row = int(np.flatnonzero((t.run == 3) & (t.pos == 5))[0])
    _shift_state(store, eid, row, from_point=2, vec=np.full(16, 3.0))
    a = score_b(Dataset.open(store, eid))
    top = a["rows"][np.nanargmax(a["peak"])]
    t = Dataset.open(store, eid).tokens
    assert (t.run[top], t.pos[top]) == (3, 5)


def test_loop_not_self_normalising(tmp_path, make_experiment):
    store = Store(tmp_path); eid, _ = make_experiment(store, offset=0.0, samples=2, n_gen=6, sets={"A": [f"q{i}" for i in range(4)]})
    _type_component(store, eid)
    t = Dataset.open(store, eid).tokens
    loop = np.flatnonzero((t.run == 0) & ~t.is_prompt)
    for r in loop: _shift_state(store, eid, int(r), from_point=1, vec=np.full(16, 2.0))
    a = score_b(Dataset.open(store, eid))
    in_loop = np.isin(a["rows"], loop)
    assert np.nanmin(a["peak"][in_loop]) > np.nanpercentile(a["peak"][~in_loop], 90)


def test_deterministic(synthetic_store):
    store, eid, _ = synthetic_store
    a, b = score_b(Dataset.open(store, eid)), score_b(Dataset.open(store, eid))
    for k in a: assert np.array_equal(a[k], b[k], equal_nan=True)


def test_empty_runs_and_all_rare(tmp_path, make_experiment):
    store = Store(tmp_path); eid, _ = make_experiment(store, gen_lens={0: 0}, samples=2, sets={"A": ["q0"]})
    a = score_b(Dataset.open(store, eid))
    assert len(a["rows"]) == 6 and np.isnan(a["peak"]).all()   # one prompt: no leave-one-out reference


def test_no_generated_rows(tmp_path, make_experiment):
    store = Store(tmp_path); eid, _ = make_experiment(store, n_gen=0)
    a = score_b(Dataset.open(store, eid))
    assert len(a["rows"]) == 0 and a["z"].shape == (0, 4) and a["z"].dtype == np.float16
    assert a["peak"].dtype == np.float32 and a["count"].dtype == np.int32 and a["borrowed"].dtype == bool


def test_cache_status(synthetic_store, make_experiment):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    assert load_b(store, eid, ds)[0] == "missing"
    save_b(store, eid, score_b(ds), ds)
    assert load_b(store, eid, ds)[0] == "ok"
    sig = json.loads((store.cache_dir(eid) / "anomaly-b.json").read_text())
    sig["signature"]["n_tokens"][0] += 1
    (store.cache_dir(eid) / "anomaly-b.json").write_text(json.dumps(sig))
    assert load_b(store, eid, ds)[0] == "stale"


def test_split_half_reference_ignores_other_half(tmp_path, make_experiment):
    store = Store(tmp_path); eid, _ = make_experiment(store, offset=0.0, samples=2, n_gen=6)
    _type_component(store, eid)
    a = score_b(Dataset.open(store, eid))
    ds = Dataset.open(store, eid)
    from latent_views.anomaly import halves
    h1 = halves(ds)
    h2_rows = np.flatnonzero(~h1)
    n, d = store.meta(eid)["n_tokens"], store.meta(eid)["d_model"]
    for k in range(1, store.meta(eid)["n_points"]):   # reverse half-2's states among half-2 rows: same column mean
        m = np.memmap(store.root / eid / "states" / f"L{k}.bin", np.float16, "r+", shape=(n, d))
        m[h2_rows] = m[h2_rows[::-1]].copy()
        m.flush()
    b = score_b(Dataset.open(store, eid))
    in_h1 = h1[a["rows"]]
    assert in_h1.any()
    np.testing.assert_allclose(b["peak_h1"][in_h1], a["peak_h1"][in_h1], rtol=1e-4, equal_nan=True)
    assert not np.allclose(b["peak"][in_h1], a["peak"][in_h1], equal_nan=True)


SIX = {"A": [f"q{i}" for i in range(6)]}


def _one_hot_vecs(monkeypatch):
    """Every token type its own direction: no type has a neighbour to borrow from."""
    from latent_views import anomaly
    def vecs(ds, types):
        u = np.unique(types)
        return {int(t): np.eye(len(u))[i] for i, t in enumerate(u)}
    monkeypatch.setattr(anomaly, "_type_vecs", vecs)


def test_prompt_tokens_not_reference(tmp_path, make_experiment, monkeypatch):
    _one_hot_vecs(monkeypatch)
    store = Store(tmp_path); eid, _ = make_experiment(store, offset=0.0, samples=2, n_gen=6, sets=SIX)
    _type_component(store, eid)
    ds = Dataset.open(store, eid)
    t = ds.tokens
    only_prompt = int(t.token_id[0])        # pos 0: a prompt-only type, 12 occurrences over 6 prompts
    assert not (t.token_id[~t.is_prompt] == only_prompt).any()
    rare = int(np.flatnonzero((t.run == 4) & (t.pos == 6))[0])

    def score():
        d = Dataset.open(store, eid)
        d.tokens.token_id[rare] = only_prompt   # its one generated occurrence
        return score_b(d)
    a = score()
    i = int(np.flatnonzero(a["rows"] == rare)[0])
    assert np.isnan(a["peak"][i]) and a["count"][i] == 0 and a["units"][i] == 0
    assert np.isfinite(np.delete(a["peak"], i)).all()
    rows = np.flatnonzero(t.is_prompt & (t.token_id == only_prompt))
    n, d = store.meta(eid)["n_tokens"], store.meta(eid)["d_model"]
    for k in range(1, store.meta(eid)["n_points"]):   # reverse that type's prompt states: same column mean
        m = np.memmap(store.root / eid / "states" / f"L{k}.bin", np.float16, "r+", shape=(n, d))
        m[rows] = m[rows[::-1]].copy()
        m.flush()
    b = score()
    for key in ("z", "peak", "peak_h1", "peak_h2"):
        np.testing.assert_allclose(b[key].astype(np.float64), a[key].astype(np.float64), rtol=1e-3, atol=1e-3,
                                   equal_nan=True)


def test_units_array(tmp_path, make_experiment):
    store = Store(tmp_path); eid, _ = make_experiment(store, offset=0.0, samples=2, n_gen=6, sets=SIX)
    a = score_b(Dataset.open(store, eid))
    assert a["units"].dtype == np.int32 and len(a["units"]) == len(a["rows"]) and (a["units"] == 5).all()


def test_z_clipped(tmp_path, make_experiment, monkeypatch):
    """States that differ only in a near-zero coordinate give near-zero spreads; one moved state then has a z far
    beyond float16's range."""
    _one_hot_vecs(monkeypatch)
    store = Store(tmp_path); eid, _ = make_experiment(store, offset=0.0, samples=2, n_gen=6, sets=SIX)
    meta = store.meta(eid); n, d = meta["n_tokens"], meta["d_model"]
    t = store.tokens(eid)
    rng = np.random.default_rng(0)
    base = {int(x): rng.normal(size=d) for x in np.unique(t.token_id)}
    X = np.stack([base[int(x)] for x in t.token_id])
    X[:, -1] = rng.normal(size=n) * 1e-5
    row = int(np.flatnonzero((t.run == 2) & (t.pos == 5))[0])
    X[row] = rng.normal(size=d) * 3
    for k in range(1, meta["n_points"]):
        m = np.memmap(store.root / eid / "states" / f"L{k}.bin", np.float16, "r+", shape=(n, d))
        m[:] = X.astype(np.float16)
        m.flush()
    a = score_b(Dataset.open(store, eid))
    i = int(np.flatnonzero(a["rows"] == row)[0])
    assert a["z"].dtype == np.float16 and np.isfinite(a["z"][:, 1:]).all()
    assert a["z"][i, 1] == np.float16(60000) and a["peak"][i] == 60000
