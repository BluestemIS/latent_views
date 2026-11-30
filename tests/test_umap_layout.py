import json

import numpy as np
import pytest

from latent_views import umap_layout as ul
from latent_views.dataset import Dataset


def test_procrustes_recovers_rotation_and_translation():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 3))
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R[:, 0] *= -1 if np.linalg.det(R) > 0 else 1  # make it a reflection
    assert np.linalg.det(R) < 0
    B = A @ R + np.array([1.0, -2.0, 3.0])
    np.testing.assert_allclose(ul.procrustes(A, B), A, atol=1e-5)
    # the scale is left alone: a scaled copy comes back with its own spread
    np.testing.assert_allclose(ul.rms_spread(ul.procrustes(A, 2.5 * B)), 2.5 * ul.rms_spread(A), rtol=1e-5)


def test_rescale_and_zero_spread():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(50, 3)) + 4
    Z = ul.rescale(Y, 3.0)
    assert ul.rms_spread(Z) == pytest.approx(3.0, rel=1e-5)
    np.testing.assert_allclose(Z.mean(0), Y.mean(0), atol=1e-5)
    same = np.ones((5, 3), np.float32)
    np.testing.assert_array_equal(ul.rescale(same, 2.0), same)  # no spread: untouched, no division by zero


def test_chain_keeps_spread(make_experiment, tmp_path):
    from latent_views.store import Store
    rng = np.random.default_rng(3)
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, n_points=10)
    ds = Dataset.open(store, eid)

    def noisy(X, init):  # a different draw each layer, spread constant but alignment imperfect
        Y = rng.normal(size=(len(X), 3)) * 3
        return Y.astype(np.float32)
    ul.compute_layouts(ds, store, eid, fit=noisy)
    for mode in ("token", "run"):
        spreads = [ul.rms_spread(ul.load_layout(store, eid, mode, k)[0]) for k in range(10)]
        assert all(abs(s / spreads[0] - 1) < 0.05 for s in spreads), spreads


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
    tok, run = calls[0::2], calls[1::2]  # layer-outer: modes alternate within a layer
    assert tok[0][1] == "spectral" and run[0][1] == "spectral"
    cache = store.cache_dir(eid)
    for k in range(1, n_pts):
        np.testing.assert_array_equal(tok[k][1], np.load(cache / f"umap-token-L{k - 1}.npy"))
        np.testing.assert_array_equal(run[k][1], np.load(cache / f"umap-run-L{k - 1}.npy"))
    assert tok[0][0][1] <= 50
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


def test_available_does_not_import_cuml(monkeypatch):
    import importlib
    import sys
    monkeypatch.undo()  # the autouse stub would be tested otherwise
    real = importlib.reload(ul).available
    before = "cuml" in sys.modules
    real()
    assert ("cuml" in sys.modules) == before


def test_interrupted_rerun_is_not_complete(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    ul.compute_layouts(ds, store, eid, fit=_recording_fit([]))
    assert has_ok(store, eid)
    good = _recording_fit([])
    n = [0]

    def failing(X, init):
        n[0] += 1
        if n[0] > 4:  # token layer 2 of the re-run (modes alternate per layer)
            raise RuntimeError("boom")
        return good(X, init)
    import pytest
    with pytest.raises(RuntimeError):
        ul.compute_layouts(ds, store, eid, fit=failing)
    assert not ul.has_layout(store, eid, "token") and not ul.has_layout(store, eid, "run")


def test_mode_now_too_small_loses_old_layout(synthetic_store, monkeypatch):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    ul.compute_layouts(ds, store, eid, fit=_recording_fit([]))
    monkeypatch.setattr(ul, "MIN_POINTS", 17)  # the 16 runs are now too few
    out = ul.compute_layouts(ds, store, eid, fit=_recording_fit([]))
    assert out["run"] is False and not ul.has_layout(store, eid, "run")
    assert ul.has_layout(store, eid, "token")


def test_missing_layer_file_is_incomplete(synthetic_store):
    store, eid, _ = synthetic_store
    ul.compute_layouts(Dataset.open(store, eid), store, eid, fit=_recording_fit([]))
    (store.cache_dir(eid) / "umap-token-L1.npy").unlink()
    assert not ul.has_layout(store, eid, "token")
