import numpy as np
import pytest

from latent_views import umap_layout as ul
from latent_views.analysis import _points
from latent_views.dataset import Dataset
from latent_views.store import Store

pytestmark = pytest.mark.gpu


def test_real_umap_is_continuous(make_experiment, tmp_path):
    pytest.importorskip("cuml")
    import cupy
    store = Store(tmp_path / "data")
    # 4 well-separated groups (one per prompt text); the states drift slowly between points
    prompts = [f"group {i}" for i in range(4)]
    eid, _ = make_experiment(store, sets={"A": prompts, "B": prompts}, samples=8, n_points=5, d=64, n_gen=20,
                             noise=0.3, prompt_sd=3.0, offset=0.5)
    ds = Dataset.open(store, eid)
    out = ul.compute_layouts(ds, store, eid)
    assert out["token"] and ul.has_layout(store, eid, "token")
    assert cupy.get_default_memory_pool().used_bytes() == 0
    assert cupy.get_default_memory_pool().total_bytes() == 0
    groups = ds.holdout_of_row()[_points(ds, ds.layer(0), "token")["rows"]]
    for k in range(1, ds.n_points):
        A, _, _ = ul.load_layout(store, eid, "token", k - 1)
        B, _, _ = ul.load_layout(store, eid, "token", k)
        resid = ((ul.procrustes(A, B) - A) ** 2).sum()
        r2 = 1 - resid / ((A - A.mean(0)) ** 2).sum()
        assert r2 > 0.8
        D = np.linalg.norm(B[:, None] - B[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        nn = np.argsort(D, axis=1)[:, :10]
        assert (groups[nn] == groups[:, None]).mean() > 0.9
