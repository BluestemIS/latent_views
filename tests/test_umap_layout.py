import json

import numpy as np

from latent_views import umap_layout as ul
from latent_views.dataset import Dataset


def test_procrustes_recovers_rotation_scale_translation():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 3))
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R[:, 0] *= -1 if np.linalg.det(R) > 0 else 1  # make it a reflection
    assert np.linalg.det(R) < 0
    B = 2.5 * A @ R + np.array([1.0, -2.0, 3.0])
    np.testing.assert_allclose(ul.procrustes(A, B), A, atol=1e-5)


def _recording_fit(calls):
    rng = np.random.default_rng(1)

    def fit(X, init):
        calls.append((X.shape, init if isinstance(init, str) else init.copy()))
        return (X[:, :3] + rng.normal(scale=0.01, size=(len(X), 3))).astype(np.float32)
    return fit


def test_compute_layouts_chains_init(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    calls, seen = [], []
    out = ul.compute_layouts(ds, store, eid, progress=lambda d, t: seen.append((d, t)), fit=_recording_fit(calls))
    assert out == {"token": True, "run": True}
    n_pts = ds.n_points
    assert len(calls) == 2 * n_pts and seen[-1] == (2 * n_pts, 2 * n_pts)
    assert calls[0][1] == "spectral"
    cache = store.cache_dir(eid)
    for k in range(1, n_pts):
        np.testing.assert_array_equal(calls[k][1], np.load(cache / f"umap-token-L{k - 1}.npy"))
    assert calls[n_pts][1] == "spectral"  # run mode restarts
    assert calls[0][0][1] <= 50
    Y = np.load(cache / "umap-token-L0.npy")
    assert Y.dtype == np.float32 and Y.shape[1] == 3
    assert has_ok(store, eid)


def has_ok(store, eid):
    return ul.has_layout(store, eid, "token") and ul.has_layout(store, eid, "run")


def test_small_run_mode_skipped(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, sets={"A": ["q0", "q1"], "B": ["q0", "q1"]}, samples=2)  # 8 runs
    ds = Dataset.open(store, eid)
    out = ul.compute_layouts(ds, store, eid, fit=_recording_fit([]))
    assert out == {"token": True, "run": False}
    assert not ul.has_layout(store, eid, "run")
    assert not (store.cache_dir(eid) / "umap-run.json").exists()


def test_partial_layouts_count_as_missing(synthetic_store):
    store, eid, _ = synthetic_store
    cache = store.cache_dir(eid)
    for k in range(4):
        np.save(cache / f"umap-token-L{k}.npy", np.zeros((5, 3), np.float32))
    assert not ul.has_layout(store, eid, "token")


def test_json_center_scale_shared(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    ul.compute_layouts(ds, store, eid, fit=_recording_fit([]))
    meta = json.loads((store.cache_dir(eid) / "umap-token.json").read_text())
    assert meta["layers"] == ds.n_points and meta["version"] == 1 and meta["params"] == ul.PARAMS
    allp = np.concatenate([ul.load_layout(store, eid, "token", k)[0] for k in range(ds.n_points)])
    for k in range(ds.n_points):
        Y, c, s = ul.load_layout(store, eid, "token", k)
        assert c == meta["center"] and s == meta["scale"]
    assert np.linalg.norm(allp - np.array(meta["center"]), axis=1).max() <= meta["scale"] * (1 + 1e-5)


def test_available_does_not_import_cuml():
    import sys
    before = "cuml" in sys.modules
    ul.available()
    assert ("cuml" in sys.modules) == before
