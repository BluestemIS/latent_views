import json

import numpy as np
import pytest

from latent_views.analysis import (align_signs, analyse, direction, divergence, label_scores, layer_scores, layer_view,
                                   load_view,
                                   normalize, pca, regions, run_means, separability)
from latent_views.dataset import Dataset, DatasetError

rng = np.random.default_rng(0)


def test_pca_and_alignment():
    X = rng.normal(size=(200, 8)).astype(np.float32); X[:, 0] *= 10
    coords, comps, mean, var = pca(X, 3)
    assert var[0] > 0.5 and abs(abs(comps[0, 0]) - 1) < 1e-2
    assert (align_signs(comps, -comps) == comps).all()
    assert coords.shape == (200, 3) and comps.shape == (3, 8) and coords.dtype == np.float32
    assert np.allclose(coords, (X - mean) @ comps.T, atol=1e-3) and 0 < var.sum() <= 1


def test_pca_few_rows_pads():
    X = rng.normal(size=(2, 8)).astype(np.float32)
    coords, comps, _, var = pca(X, 3)
    assert coords.shape == (2, 3) and comps.shape == (3, 8) and np.isfinite(coords).all()
    assert abs(var.sum() - 1) < 1e-5 and (comps[1:] == 0).all()  # two points: one direction carries everything


def test_align_signs_mixed():
    prev = np.eye(3, 5, dtype=np.float32)
    cur = np.stack([prev[0], -prev[1], prev[2]])
    assert (align_signs(prev, cur) == prev).all() and (align_signs(None, cur) == cur).all()


def test_normalize_unit_rows():
    A = rng.integers(-5, 6, size=(20, 6))
    X = (np.concatenate([A, -A, np.zeros((1, 6))]) + 4).astype(np.float32)  # mean exactly 4; last row centers to 0
    N = normalize(X)
    norms = np.linalg.norm(N, axis=1)
    nonzero = np.abs(A).sum(1) > 0
    assert np.allclose(norms[:20][nonzero], 1, atol=1e-5) and (N[-1] == 0).all()


def test_separability_by_layer(synthetic_store):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    early = layer_scores(ds, 1, "token")["A"]; late = layer_scores(ds, 3, "token")["A"]
    assert late["acc"] > 0.95 and early["acc"] < 0.75 and late["control"] < 0.75
    assert early["acc"] > 0.35  # not below chance: a question's twin in the other set is held out with it
    assert late["n"] == 96 and late["std"] >= 0
    assert layer_scores(ds, 3, "token")["B"] == late  # two sets: the same score twice
    run = layer_scores(ds, 3, "run")["A"]
    assert run["n"] == 16 and run["acc"] > 0.95 and run["method"] == "diff_means"
    assert late["method"] == "diff_means"  # 96 tokens: too few training rows for the logistic regression


def test_weak_signal_run_mode_high_dim(make_experiment, tmp_path):
    # 2048 dims, 224 runs, each prompt with its own random mean (norm ~14): a planted offset of 3 is a small share
    # of the variance, and only 56 runs carry it; run mode (difference of means) still finds it held out
    from latent_views.store import Store
    store = Store(tmp_path)
    sets = {f"s{i}": [f"p{i}-{j}" for j in range(28)] for i in range(4)}
    eid, _ = make_experiment(store, type="discovery", sets=sets, samples=2, n_points=3, d=2048, n_prompt=2, n_gen=4,
                             offset=3.0, offset_from=1)
    ds = Dataset.open(store, eid)
    s = layer_scores(ds, 2, "run")["s0"]
    assert s["method"] == "diff_means" and s["acc"] > 0.7 and s["control"] < 0.65, s
    assert layer_scores(ds, 0, "run")["s0"]["acc"] < 0.65  # before the offset: chance


def test_separability_method_choice():
    X = rng.normal(size=(600, 6)).astype(np.float32); g = np.repeat(np.arange(20), 30); y = g % 2 == 0
    X[y, 0] += 5
    big = separability(X, y, g)
    assert big["method"] == "logistic" and big["acc"] > 0.95
    assert separability(X[:120], y[:120], g[:120])["method"] == "diff_means"
    forced = separability(X, y, g, method="diff_means")
    assert forced["method"] == "diff_means" and forced["acc"] > 0.95 and forced["control"] < 0.7


def test_separability_needs_two_groups():
    # Review Focus 3: one group per class -> acc None and a reason
    X = rng.normal(size=(40, 4)).astype(np.float32); y = np.arange(40) < 20
    r = separability(X, y, groups=np.where(y, 0, 1)); assert r["acc"] is None and "groups" in r["reason"]
    r = separability(X, np.zeros(40, bool), groups=np.arange(40)); assert r["acc"] is None


def test_separability_held_out_by_group():
    # each group has its own random mean and one label: rows memorise groups, but held-out groups are chance
    g = np.repeat(np.arange(20), 30)
    X = (rng.normal(size=(20, 30))[g] * 3 + rng.normal(size=(600, 30)) * 0.1).astype(np.float32)
    y = (g % 2 == 0)
    r = separability(X, y, g)
    assert r["acc"] < 0.8 and r["n"] == 600


def test_label_on_single_run_is_null(synthetic_store):
    # Review Focus 3: a hand label on one run cannot be held out
    store, eid, _ = synthetic_store
    store.save_labels(eid, [{"name": "lone", "color": "#000", "spans": [[0, 3, 5]]}])
    ds = Dataset.open(store, eid)
    s = layer_scores(ds, 3, "token")["lone"]
    assert s["acc"] is None and "groups" in s["reason"]


def test_label_mask(synthetic_store):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    m = ds.label_mask({"name": "x", "color": "#000", "spans": [[1, 4, 5], [3, 0, 0]]})
    t = ds.tokens
    hit = sorted(zip(t.run[m].tolist(), t.pos[m].tolist()))
    assert hit == [(1, 4), (1, 5), (3, 0)]


def test_label_scores_separate(synthetic_store):
    store, eid, _ = synthetic_store
    # label every generated token of set A's runs 0..7: the same contrast as set A vs rest
    store.save_labels(eid, [{"name": "pirate", "color": "#000", "spans": [[r, 3, 8] for r in range(8)]}])
    s = layer_scores(Dataset.open(store, eid), 3, "token")["pirate"]
    assert s["acc"] > 0.95 and s["control"] < 0.75


def test_view_scores_leave_labels_out(synthetic_store):
    """The view (geometry and set scores) does not depend on the labels; label_scores gives their part alone."""
    store, eid, _ = synthetic_store
    plain = layer_view(Dataset.open(store, eid), 3, "token", None)
    assert label_scores(Dataset.open(store, eid), 3, "token") == {}
    store.save_labels(eid, [{"name": "pirate", "color": "#000", "spans": [[r, 3, 8] for r in range(8)]},
                            {"name": "A", "color": "#000", "spans": [[0, 3, 4], [9, 3, 4]]}])
    ds = Dataset.open(store, eid)
    v = layer_view(ds, 3, "token", None)
    assert set(v["scores"]) == {"A", "B"} and v["scores"] == plain["scores"]
    assert np.array_equal(v["coords"], plain["coords"])
    lab = label_scores(ds, 3, "token")
    assert set(lab) == {"pirate", "label: A"} and lab["pirate"]["acc"] > 0.95
    assert {**v["scores"], **lab} == layer_scores(ds, 3, "token")


def test_group_of_row_by_prompt_text(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path)
    eid, _ = make_experiment(store, sets={"A": ["x", "y", "x"], "B": ["x", "z"]}, samples=1)
    ds = Dataset.open(store, eid)
    g, t = ds.group_of_row(), ds.tokens
    first = {r: g[t.run == r][0] for r in range(5)}
    assert first[0] == first[2]  # same set, same text
    assert len({first[0], first[1], first[3], first[4]}) == 4  # other text or other set: other group
    assert (g[t.run == 0] == first[0]).all()
    h = ds.holdout_of_row()
    hf = {r: h[t.run == r][0] for r in range(5)}
    assert hf[0] == hf[2] == hf[3] and len({hf[0], hf[1], hf[4]}) == 3  # text alone, across sets


def test_group_of_row_atlas_by_item(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path)
    eid, _ = make_experiment(store, type="atlas", samples=1,
                             sets={"animals": ["about cat", "about dog"], "cities": ["about Paris", "the cat"]},
                             items={"animals": ["cat", "dog"], "cities": ["Paris", "Paris"]})
    ds = Dataset.open(store, eid)
    g, t = ds.group_of_row(), ds.tokens
    first = [g[t.run == r][0] for r in range(4)]
    assert first[2] == first[3] and len(set(first)) == 3


def test_direction_recovers_offset(synthetic_store):
    store, eid, planted = synthetic_store; ds = Dataset.open(store, eid)
    gen = ds.generated()
    X, y = ds.layer(3)[gen], ds.tokens.set[gen] == 0
    unit, mid = direction(X, y)
    assert float(unit @ planted) > 0.95 and abs(np.linalg.norm(unit) - 1) < 1e-5
    proj = X @ unit - mid
    assert (proj[y] > 0).mean() > 0.95 and (proj[~y] < 0).mean() > 0.95


def test_divergence_late_layers(synthetic_store):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    div = divergence(ds, 8)
    assert div.shape == (4, 8)
    assert np.isnan(div[:, 6:]).all() and np.isfinite(div[:, :6]).all()  # 6 generated tokens per run
    assert np.nanmean(div[3]) > 3 * np.nanmean(div[1])


def test_divergence_needs_two_runs(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path)
    # set A: runs 0..7, only run 0 is long; set B: all 6
    eid, _ = make_experiment(store, gen_lens={0: 9})
    div = divergence(Dataset.open(store, eid), 9)
    assert np.isnan(div[:, 6:]).all() and np.isfinite(div[:, :6]).all()


def test_run_means_skips_empty_runs(make_experiment, tmp_path):
    # Review Focus 1: a run with zero generated rows is absent from run_means and from layer_view in run mode
    X = np.arange(12, dtype=np.float32).reshape(6, 2)
    means, ids = run_means(X, np.array([4, 4, 1, 1, 1, 7]))
    assert ids.tolist() == [1, 4, 7] and np.allclose(means, [[6, 7], [1, 2], [10, 11]])

    from latent_views.store import Store
    store = Store(tmp_path)
    eid, _ = make_experiment(store, gen_lens={2: 0, 9: 1})
    ds = Dataset.open(store, eid)
    v = layer_view(ds, 3, "run", None)
    assert 2 not in v["rows"].tolist() and 9 in v["rows"].tolist() and len(v["rows"]) == 15
    assert len(v["coords"]) == 3 * len(v["rows"])
    tv = layer_view(ds, 3, "token", None)
    assert not (ds.tokens.run[tv["rows"]] == 2).any() and (~ds.tokens.is_prompt[tv["rows"]]).all()
    assert np.isfinite(divergence(ds, 6)[:, :6]).all()
    analyse(ds, store, eid)  # no errors with an empty run


def test_regions_atlas(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path)
    sets = {n: [f"{n} {i}" for i in range(4)] for n in ("a", "b", "c", "d", "e")}
    eid, _ = make_experiment(store, type="atlas", samples=1, sets=sets)
    ds = Dataset.open(store, eid)
    v = layer_view(ds, 3, "run", None)
    reg = v["regions"]
    assert set(reg) == set(sets)
    a = reg["a"]
    assert len(a["centroid"]) == 3 and a["spread"] > 0 and len(a["nearest"]) == 3
    assert a["nearest"] == a["others"][:3] and len(a["others"]) == 4
    assert all(n != "a" for n, _ in a["nearest"]) and [d for _, d in a["nearest"]] == sorted(d for _, d in a["nearest"])
    # centroid is the mean of the set's points in the layer's PCA coords
    coords = v["coords"].reshape(-1, 3)
    set_of = ds.tokens.set[np.searchsorted(ds.tokens.run, v["rows"])]
    assert np.allclose(a["centroid"], coords[set_of == 0].mean(0), atol=1e-4)
    assert layer_view(Dataset.open(store, eid), 3, "token", None)["regions"] is not None


def test_regions_direct():
    X = np.concatenate([rng.normal(size=(10, 4)) + [5, 0, 0, 0], rng.normal(size=(10, 4)) - [5, 0, 0, 0],
                        rng.normal(size=(10, 4)) + [4, 1, 0, 0]]).astype(np.float32)
    ids = np.repeat(np.array(["p", "q", "r"]), 10)
    reg = regions(X, ids)
    assert reg["p"]["nearest"][0][0] == "r" and len(reg["p"]["nearest"]) == 2


def test_dataset_pool_errors(synthetic_store, make_experiment):
    # Review Focus 5: pool naming a missing id -> DatasetError mentioning that id;
    # pool naming an experiment on another model -> DatasetError mentioning the model
    store, eid, _ = synthetic_store
    missing, _ = make_experiment(store, name="disc", type="discovery", pool=["nope-123"])
    with pytest.raises(DatasetError, match="nope-123"):
        Dataset.open(store, missing)
    other, _ = make_experiment(store, name="other", model="Qwen/Qwen3-1.7B")
    bad, _ = make_experiment(store, name="disc2", type="discovery", pool=[other])
    with pytest.raises(DatasetError, match="Qwen/Qwen3-1.7B"):
        Dataset.open(store, bad)
    unfinished, _ = make_experiment(store, name="unf", status="interrupted")
    bad, _ = make_experiment(store, name="disc3", type="discovery", pool=[unfinished])
    with pytest.raises(DatasetError, match=unfinished):
        Dataset.open(store, bad)


def test_pooled_dataset(synthetic_store, make_experiment):
    store, eid, _ = synthetic_store
    disc, _ = make_experiment(store, name="disc", type="discovery", pool=[eid], seed=1,
                              sets={"topics": ["p0", "p1", "p2"]}, samples=1)
    ds = Dataset.open(store, disc)
    assert ds.sources == [disc, eid] and [s.name for s in ds.sets] == ["topics", "A", "B"]
    t = ds.tokens
    assert len(t) == 3 * 9 + 16 * 9 and ds.layer(2).shape == (len(t), 16) and ds.layer(2).dtype == np.float32
    assert set(t.run[t.source == 0].tolist()) == {0, 1, 2} and set(t.run[t.source == 1].tolist()) == set(range(3, 19))
    assert set(t.set[t.source == 1].tolist()) == {1, 2}
    assert np.array_equal(ds.layer(2)[t.source == 1], store.layer(eid, 2).astype(np.float32))
    g = ds.group_of_row()
    assert not set(g[t.source == 0]) & set(g[t.source == 1])


def test_cannot_open_interrupted(synthetic_store, make_experiment):
    store, _, _ = synthetic_store
    eid, _ = make_experiment(store, name="cut", status="interrupted")
    with pytest.raises(DatasetError, match="interrupted"):
        Dataset.open(store, eid)
    with pytest.raises(DatasetError, match="gone"):
        Dataset.open(store, "gone")


def test_analyse_writes_cache(synthetic_store):
    store, eid, _ = synthetic_store; ds = Dataset.open(store, eid)
    seen = []
    analyse(ds, store, eid, lambda done, total: seen.append((done, total)))
    cache = store.cache_dir(eid)
    for mode in ("token", "run"):
        for k in range(4):
            assert (cache / f"view-{mode}-L{k}.npz").exists()
    v = load_view(cache, "token", 3)
    assert len(v["coords"]) == 3 * len(v["rows"]) and "A" in v["scores"] and v["regions"] is None
    scores = json.loads((cache / "scores.json").read_text())
    assert len(scores["token"]) == 4 and scores["token"][3]["A"]["acc"] > 0.95
    div = np.load(cache / "divergence.npy")
    assert div.shape == (4, 6)
    assert seen[-1] == (4, 4)
    # signs aligned layer to layer
    for mode in ("token", "run"):
        for k in range(1, 4):
            a, b = load_view(cache, mode, k - 1)["components"], load_view(cache, mode, k)["components"]
            assert ((a * b).sum(1) >= 0).all()


def test_not_gpu_tests_run_on_cpu():
    from latent_views import discovery
    from latent_views import analysis
    assert analysis.DEVICE == "cpu" and discovery.DEVICE == "cpu"
