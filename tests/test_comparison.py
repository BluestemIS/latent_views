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
    real = comparison.separability
    monkeypatch.setattr(comparison, "separability", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    src = {"layers": [[cl(0, r_has), cl(1, r_read), cl(2, r_new), cl(3, r_one)]]}
    out = compare_clusters(src, {"layers": [[cl(0, r_has)], [], []]}, rep, 0)
    by = {c["id"]: c for c in out["clusters"]}
    assert [c["verdict"] for c in out["clusters"]] == ["new", "unscored", "readable", "has"]
    assert by[0]["readable"] is None
    assert len(calls) == 3 * rep.n_points  # the has cluster is never scored
    assert sorted(loads) == list(range(rep.n_points))  # each layer loaded once
