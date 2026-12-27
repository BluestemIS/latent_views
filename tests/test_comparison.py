import numpy as np

from latent_views.comparison import MATCH, READABLE, best_match, compare_clusters, readable, verdict
from latent_views.dataset import Dataset
from latent_views.store import Store, TokenRow

SETS = {"A": [f"q{i}" for i in range(6)], "B": [f"q{i}" for i in range(6)]}


def cl(id, members, stable=True, tag="t", size=None):
    return {"id": id, "stable": stable, "members": list(members), "tag": tag, "top_tokens": [tag],
            "size": size or len(members), "passages": []}


def pair(tmp_path, planted_rows, **kw):
    """Source and replay experiments with identical token tables (different state seeds). Returns
    (ds_replay, planted_rows, direction, store, eid)."""
    store = Store(tmp_path / "data")
    common = dict(sets=SETS, samples=2, n_points=3, d=16, n_gen=6, offset=0.0, **kw)
    from tests.conftest import _make_experiment
    _make_experiment(store, name="src", seed=1, **common)
    eid, _ = _make_experiment(store, name="rep", seed=2, **common)
    ds = Dataset.open(store, eid)
    d = np.random.default_rng(5).normal(size=16)
    d /= np.linalg.norm(d)
    plant = np.asarray(sorted(planted_rows), int)
    return ds, plant, d, store, eid


class Planted:
    """Dataset wrapper that serves layers with `rows` shifted along d at the layers in `at`."""
    def __init__(self, ds, rows, d, at):
        self.ds, self.rows, self.d, self.at = ds, rows, d, set(at)
        self.tokens, self.n_points = ds.tokens, ds.n_points

    def generated(self):
        return self.ds.generated()

    def holdout_of_row(self):
        return self.ds.holdout_of_row()

    def layer(self, k):
        X = self.ds.layer(k).copy()
        if k in self.at:
            X[self.rows] += 4.0 * self.d
        return X


def ds_and_rows(tmp_path):
    ds = pair(tmp_path, [])[0]
    d = np.random.default_rng(5).normal(size=16)
    d /= np.linalg.norm(d)
    gen = np.flatnonzero(ds.generated())
    # rows of prompts 0..2 (a prompt-held-out-friendly subset, in both sets)
    hold = ds.holdout_of_row()
    rows = gen[np.isin(hold[gen], [0, 1, 2])]
    return ds, rows, d


def test_best_match_prefers_overlap_over_layers():
    layers = [[cl(0, [0, 1, 2, 3]), cl(1, [10, 11], stable=False)],
              [cl(0, [0, 1, 2, 9], tag="hit"), cl(1, [10, 11, 12])]]
    m = best_match(np.array([0, 1, 2, 3]), layers)
    assert (m["layer"], m["cluster"], m["jaccard"]) == (0, 0, 1.0)
    m = best_match(np.array([0, 1, 2, 9]), layers)
    assert (m["layer"], m["cluster"], m["tag"]) == (1, 0, "hit")
    # unstable clusters are ignored
    assert best_match(np.array([10, 11]), layers)["cluster"] == 1


def test_best_match_none_without_stable_clusters():
    assert best_match(np.array([1, 2]), [[cl(0, [1, 2], stable=False)], []]) is None
    assert best_match(np.array([1, 2]), []) is None


def test_readable_finds_planted_layer(tmp_path):
    ds, rows, d = ds_and_rows(tmp_path)
    r = readable(Planted(ds, rows, d, at=[1]), rows)
    assert r["layer"] == 1 and r["acc"] >= READABLE and abs(r["control"] - 0.5) < 0.2
    assert r["reason"] is None


def test_readable_unscored_when_one_prompt(tmp_path):
    ds, rows, d = ds_and_rows(tmp_path)
    one = rows[ds.holdout_of_row()[rows] == 0]
    r = readable(ds, one)
    assert r["acc"] is None and r["layer"] is None and r["reason"]


def test_verdict_table():
    m = lambda j: {"jaccard": j}
    assert verdict(m(MATCH), {"acc": None}) == "has"
    assert verdict(m(0.49), {"acc": READABLE}) == "readable"
    assert verdict(m(0.1), {"acc": 0.79}) == "new"
    assert verdict(None, {"acc": 0.5}) == "new"
    assert verdict(m(0.49), {"acc": None}) == "unscored"
    assert verdict(None, {"acc": None}) == "unscored"
    assert (MATCH, READABLE) == (0.5, 0.8)


def test_compare_clusters_ranks_new_first_and_strip_counts(tmp_path):
    ds, rows, d = ds_and_rows(tmp_path)
    gen = np.flatnonzero(ds.generated())
    hold = ds.holdout_of_row()
    r_has = gen[np.isin(hold[gen], [0, 1, 2])]       # clustered in the replay
    r_read = gen[np.isin(hold[gen], [3, 4])]         # planted in states, not clustered
    r_new = gen[::2]       # not planted anywhere
    rep = Planted(ds, r_read, d, at=[0, 1, 2])
    src = {"layers": [[cl(0, r_has), cl(1, r_read), cl(2, r_new), cl(3, r_new, stable=False)],
                      [cl(0, r_new)]]}
    rep_doc = {"layers": [[cl(0, r_has)], [], []]}
    out = compare_clusters(src, rep_doc, rep, 0)
    assert [c["id"] for c in out["clusters"]] == [2, 1, 0]
    assert [c["verdict"] for c in out["clusters"]] == ["new", "readable", "has"]
    assert out["clusters"][2]["match"]["jaccard"] == 1.0
    assert out["strip"] == [{"layer": 0, "new": 2, "has": 1}, {"layer": 1, "new": 1, "has": 0}]


def test_compare_clusters_cost_and_unscored_ranking(tmp_path, monkeypatch):
    from latent_views import comparison
    ds, rows, d = ds_and_rows(tmp_path)
    gen = np.flatnonzero(ds.generated())
    hold = ds.holdout_of_row()
    r_has = gen[np.isin(hold[gen], [0, 1, 2])]
    r_read = gen[np.isin(hold[gen], [3, 4])]
    r_new = gen[::2]
    r_one = gen[hold[gen] == 5]  # one prompt: cannot be held out
    rep = Planted(ds, r_read, d, at=[0, 1, 2])
    loads = []
    orig = rep.layer
    rep.layer = lambda k: (loads.append(k), orig(k))[1]
    calls = []
    real = comparison._diff_means
    monkeypatch.setattr(comparison, "_diff_means", lambda X, Y, TR: (calls.append((X.shape[0], Y.shape[1])), real(X, Y, TR))[1])
    src = {"layers": [[cl(0, r_has), cl(1, r_read), cl(2, r_new), cl(3, r_one)]]}
    out = compare_clusters(src, {"layers": [[cl(0, r_has)], [], []]}, rep, 0)
    by = {c["id"]: c for c in out["clusters"]}
    assert [c["verdict"] for c in out["clusters"]] == ["new", "unscored", "readable", "has"]
    assert by[0]["readable"] is None
    assert len(calls) == rep.n_points - 1  # batched: one _diff_means call per layer >= 1
    assert all(cols == 2 * 10 * 2 for _, cols in calls)  # only r_read and r_new are scored (r_has skipped, r_one unscorable)
    assert sorted(loads) == list(range(1, rep.n_points))  # each layer loaded once


def test_readable_skips_layer_zero_and_empty_lists_load_nothing(tmp_path):
    from latent_views.comparison import _readable_many
    ds, rows, d = ds_and_rows(tmp_path)
    r = readable(Planted(ds, rows, d, at=[0]), rows)  # separable only in the embedding: not readable
    assert r["layer"] != 0 and (r["acc"] is None or r["acc"] < READABLE)
    loads = []
    orig = ds.layer
    ds.layer = lambda k: (loads.append(k), orig(k))[1]
    assert _readable_many(ds, [], None) == [] and loads == []
    src = {"layers": [[cl(0, rows)]]}
    out = compare_clusters(src, {"layers": [[cl(0, rows)]]}, ds, 0)
    assert out["clusters"][0]["verdict"] == "has" and loads == []  # every cluster matched: no layer is read


def test_new_needs_the_source_to_read_the_cluster(tmp_path):
    ds, rows, d = ds_and_rows(tmp_path)
    gen = np.flatnonzero(ds.generated())
    hold = ds.holdout_of_row()
    r_a = gen[np.isin(hold[gen], [0, 1, 2])]   # the source reads it, the replay does not
    r_b = gen[::2]                             # scattered over every prompt: the source cannot read it either
    src_ds = Planted(ds, r_a, d, at=[1, 2])
    rep_ds = Planted(ds, gen[:0], d, at=[])
    src = {"layers": [[cl(0, r_a), cl(1, r_b)]]}
    rep_doc = {"layers": [[], [], []]}
    out = compare_clusters(src, rep_doc, rep_ds, 0, ds_src=src_ds)
    by = {c["id"]: c for c in out["clusters"]}
    assert by[0]["verdict"] == "new" and by[0]["source_readable"]["acc"] >= READABLE
    assert by[1]["verdict"] == "unscored" and by[1]["source_readable"]["acc"] < READABLE
    assert by[1]["reason"].startswith("the source model's own probe barely separates this cluster (best 0.")
    assert by[1]["reason"].endswith("so the comparison cannot say")
    assert [c["id"] for c in out["clusters"]] == [0, 1]  # new, then unscored
    old = compare_clusters(src, rep_doc, rep_ds, 0)  # without the source dataset: as before
    assert {c["id"]: c["verdict"] for c in old["clusters"]} == {0: "new", 1: "new"}
    assert all(c["source_readable"] is None for c in old["clusters"])
