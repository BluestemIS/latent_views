import json
import sys

import numpy as np

from latent_views.dataset import Dataset
from latent_views.discovery import (Cluster, depth_flow, describe, discover, kmeans, nearest_atlas, normalize, overlap,
                                    reduce, smooth, spread, stable_clusters)
from latent_views.store import Store

rng = np.random.default_rng(0)


def planted(n_clusters=4, per=150, d=32, sep=8.0, run_len=10, seed=0):
    """Rows around n_clusters random centers (|center| = sep, N(0, 1) noise per dim); each run of run_len rows sits in
    one cluster. Returns (X float32, runs)."""
    r = np.random.default_rng(seed)
    C = r.normal(size=(n_clusters, d))
    C *= sep / np.linalg.norm(C, axis=1, keepdims=True)
    X = np.concatenate([C[i] + r.normal(size=(per, d)) for i in range(n_clusters)]).astype(np.float32)
    return X, np.arange(len(X)) // run_len


def test_normalize_unit_rows():
    X = rng.normal(loc=3.0, size=(50, 6)).astype(np.float32)
    X[7] = X.mean(0)  # centers to (nearly) zero
    N = normalize(X)
    norms = np.linalg.norm(N, axis=1)
    big = np.linalg.norm(X - X.mean(0), axis=1) > 1e-3
    assert np.allclose(norms[big], 1, atol=1e-5)
    Z = normalize(np.ones((4, 3), np.float32))
    assert (Z == 0).all()


def test_smooth_window():
    pos = np.arange(10)
    X = np.concatenate([pos, 100 + pos]).astype(np.float32)[:, None]
    runs = np.repeat([0, 1], 10)
    p = np.concatenate([pos, pos])
    perm = rng.permutation(20)  # rows need not be in order
    S = smooth(X[perm], runs[perm], p[perm])
    out = np.empty_like(S); out[perm] = S
    assert out[9, 0] == np.mean(np.arange(2, 10)) and out[0, 0] == 0 and out[2, 0] == 1
    assert out[10, 0] == 100 and out[19, 0] == 100 + np.mean(np.arange(2, 10))  # runs do not mix


def test_reduce_shape():
    X = rng.normal(size=(30, 100)).astype(np.float32)
    assert reduce(X, 64).shape == (30, 29) and reduce(X, 8).shape == (30, 8)
    R = reduce(X, 5)
    assert np.allclose(R.var(0)[:-1] >= R.var(0)[1:] - 1e-4, True)  # components in order of variance


def test_kmeans_finds_planted():
    X, _ = planted()
    lab = kmeans(normalize(X), 4, seed=0)
    assert lab.dtype.kind == "i" and len(lab) == 600
    truth = np.arange(600) // 150
    assert all(len(np.unique(lab[truth == i])) == 1 for i in range(4)) and len(np.unique(lab)) == 4


def test_overlap():
    a = np.array([1, 1, 0, 0], bool); b = np.array([1, 0, 1, 0], bool)
    assert overlap(a, b) == 1 / 3 and overlap(a, a) == 1.0 and overlap(~(a | True), ~(a | True)) == 0.0


def test_planted_clusters_are_stable():
    X, runs = planted(n_clusters=4, per=150, d=32, sep=8.0)
    cl = stable_clusters(normalize(X), 4, runs)
    assert sum(c.stable for c in cl) == 4
    assert all(c.stability > 0.95 for c in cl)
    assert sorted(len(c.members) for c in cl) == [150] * 4


def test_noise_has_no_stable_clusters():
    X = rng.normal(size=(600, 32)).astype(np.float32); runs = np.repeat(np.arange(60), 10)
    assert not any(c.stable for c in stable_clusters(normalize(X), 8, runs))


def test_planted_among_noise():
    # one tight planted cluster inside isotropic noise: it is the stable one
    X = rng.normal(size=(800, 32)).astype(np.float32)
    X[:150] = rng.normal(size=32) * 0 + 6 * np.eye(32)[0] + 0.3 * rng.normal(size=(150, 32))
    runs = np.arange(800) // 10
    cl = stable_clusters(normalize(X), 8, runs)
    stable = [c for c in cl if c.stable]
    assert len(stable) >= 1
    best = max(stable, key=lambda c: overlap(np.isin(np.arange(800), c.members), np.arange(800) < 150))
    assert overlap(np.isin(np.arange(800), best.members), np.arange(800) < 150) > 0.9


def test_depth_flow_shows_split():
    c0 = Cluster(0, np.arange(200), 1.0, True)
    c1a, c1b = Cluster(3, np.arange(100), 1.0, True), Cluster(5, np.arange(100, 200), 1.0, True)
    flow = depth_flow([[c0], [c1a, c1b]])
    assert {(l["from"], l["to"]) for l in flow} == {(c0.id, c1a.id), (c0.id, c1b.id)}
    assert all(l["layer"] == 0 and l["share"] == 0.5 for l in flow)


def test_depth_flow_rules():
    a = Cluster(0, np.arange(100), 1.0, True)
    small = Cluster(1, np.arange(60, 400), 1.0, True)  # 40 shared: 40 / min(100, 340) < 0.5
    unstable = Cluster(2, np.arange(100), 0.2, False)
    assert depth_flow([[a], [small, unstable]]) == []
    merged = depth_flow([[a, Cluster(1, np.arange(100, 150), 1.0, True)], [Cluster(0, np.arange(150), 1.0, True)]])
    assert {(l["from"], l["to"]) for l in merged} == {(0, 0), (1, 0)}


def _layout():
    """40 prompts × 30 tokens, one run per prompt (pos 0..29); prompts 0-9 in set 0, 10-19 set 1, 20-29 set 2,
    30-39 set 3."""
    groups = np.repeat(np.arange(40), 30)
    runs = groups.copy()
    pos = np.tile(np.arange(30), 40)
    sets = groups // 10
    return groups, runs, pos, sets


def test_spread_word_class():
    # one scattered token in every prompt of every set: stretch 1, spread over all prompts
    groups, runs, pos, sets = _layout()
    s = spread(np.arange(0, 1200, 30) + 7, groups, runs, pos, sets)
    assert s["tag"] == "word class" and s["stretch"] == 1.0 and s["spread"] > 0.95 and s["n_prompts"] == 40


def test_spread_topic():
    # whole runs of 3 prompts of one set: long stretches, few prompts, one set
    groups, runs, pos, sets = _layout()
    s = spread(np.arange(0, 90), groups, runs, pos, sets)
    assert s["tag"] == "topic" and s["stretch"] == 30.0 and s["sets"] == 1.0 and s["spread"] < 0.35


def test_spread_mode():
    # 4-token stretches in 2 prompts of each of the 4 sets: medium stretches across sets
    groups, runs, pos, sets = _layout()
    m = np.concatenate([np.arange(p * 30 + 10, p * 30 + 14) for p in (0, 1, 10, 11, 20, 21, 30, 31)])
    s = spread(m, groups, runs, pos, sets)
    assert s["tag"] == "mode" and s["stretch"] == 4.0 and abs(s["sets"] - 4) < 1e-9 and s["n_prompts"] == 8


def test_spread_mixed_and_single_set_never_mode():
    groups, runs, pos, sets = _layout()
    # medium stretches over half the prompts, from two sets: not word class (stretch 3), not topic (spread 0.5),
    # not mode (2 sets)
    m = np.concatenate([np.arange(p * 30, p * 30 + 3) for p in range(20)])
    s = spread(m, groups, runs, pos, sets)
    assert s["tag"] == "mixed" and abs(s["sets"] - 2) < 1e-9 and abs(s["spread"] - 0.5) < 1e-9
    one_set = np.zeros_like(sets)
    m2 = np.concatenate([np.arange(p * 30 + 10, p * 30 + 14) for p in (0, 1, 10, 11, 20, 21, 30, 31)])
    assert spread(m2, groups, runs, pos, one_set)["tag"] != "mode"


def _ds(make_experiment, tmp_path, **kw):
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store, **kw)
    return store, eid, Dataset.open(store, eid)


def test_describe_lifts_overrepresented_token(make_experiment, tmp_path):
    store, eid, ds = _ds(make_experiment, tmp_path)
    t = ds.tokens
    gen = np.flatnonzero(ds.generated())
    members = gen[t.run[gen] < 4]  # every generated token of the first 4 runs
    special = members[t.pos[members] == 5]  # 4 rows: make them a token that occurs nowhere else
    t.token_id[special] = 999
    for r in special:
        t.text[r] = "ZEBRA"
    X = np.zeros((len(t), 3), np.float32)
    X[members] = rng.normal(size=(len(members), 3))
    d = describe(members, ds, X, X[members].mean(0))
    assert d["top_tokens"][0][0] == "ZEBRA" and d["top_tokens"][0][2] == 4
    assert abs(d["top_tokens"][0][1] - len(gen) / len(members)) < 1e-6
    assert all(c >= 3 for _, _, c in d["top_tokens"]) and len(d["top_tokens"]) <= 15
    ps = d["passages"]
    assert len(ps) == 8
    near = members[np.argsort(np.linalg.norm(X[members] - X[members].mean(0), axis=1))[:8]]
    assert sorted((p["run"], p["pos"]) for p in ps) == sorted(zip(t.run[near].tolist(), t.pos[near].tolist()))
    for p in ps:
        rows = np.flatnonzero(t.run == p["run"])
        assert len(p["tokens"]) == len(p["hit"]) == len(rows)  # 9 tokens per run: all within +-12
        assert p["tokens"][p["at"]] == t.text[rows[t.pos[rows] == p["pos"]][0]]
        assert p["hit"] == [bool(np.isin(r, members)) for r in rows[np.argsort(t.pos[rows])]]
    json.dumps(d)


def test_describe_ranks_by_smoothed_lift(make_experiment, tmp_path):
    """Tokens seen only in the cluster all have the largest raw lift; the smoothed lift ranks the more frequent one
    first, and a token that is far more frequent in the cluster but also seen once outside beats a rare one."""
    store, eid, ds = _ds(make_experiment, tmp_path)
    t = ds.tokens
    gen = np.flatnonzero(ds.generated())
    members = gen[t.run[gen] < 4]  # 4 runs x 6 generated tokens
    outside = gen[t.run[gen] >= 4]

    def plant(rows, tid, text):
        t.token_id[rows] = tid
        for r in rows:
            t.text[r] = text
    plant(members[:3], 901, "RARE")  # 3 in the cluster, nowhere else: raw lift at the maximum
    plant(members[3:13], 902, "OFTEN")  # 10 in the cluster, 1 outside
    plant(outside[:1], 902, "OFTEN")
    X = np.zeros((len(t), 3), np.float32)
    d = describe(members, ds, X, X[members].mean(0))
    top = {text: (lift, n) for text, lift, n in d["top_tokens"]}
    n_gen, n_mem = len(gen), len(members)
    assert abs(top["RARE"][0] - n_gen / n_mem) < 1e-6 and top["RARE"][1] == 3  # raw lift and count are shown
    assert abs(top["OFTEN"][0] - (10 / n_mem) / (11 / n_gen)) < 1e-6 and top["OFTEN"][1] == 10
    assert top["RARE"][0] > top["OFTEN"][0]  # raw lift would put RARE first
    assert [x[0] for x in d["top_tokens"][:2]] == ["OFTEN", "RARE"]


def test_describe_context_window(make_experiment, tmp_path):
    store, eid, ds = _ds(make_experiment, tmp_path, n_gen=40)
    t = ds.tokens
    m = np.flatnonzero((t.run == 0) & (t.pos == 20))
    X = np.zeros((len(t), 2), np.float32)
    d = describe(m, ds, X, X[m].mean(0))
    p = d["passages"][0]
    assert len(p["tokens"]) == 25 and p["at"] == 12 and p["hit"] == [i == 12 for i in range(25)]


def test_nearest_atlas():
    atlas = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0]), "c": np.array([0, 0, 1.0]),
             "d": np.array([-1.0, 0, 0])}
    out = nearest_atlas(np.array([0.9, 0.1, 0]), atlas)
    assert [n for n, _ in out] == ["a", "b", "c"] and abs(out[0][1] - np.sqrt(0.02)) < 1e-6
    assert nearest_atlas(np.zeros(3), {}) == []


def test_discover_writes_files(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    seen = []
    discover(ds, store, eid, ks=(2,), progress=lambda d, t: seen.append((d, t)))
    doc = json.loads((store.cache_dir(eid) / "discovery-token-k2.json").read_text())
    assert len(doc["layers"]) == ds.n_points and seen[-1] == (4, 4)
    gen = set(np.flatnonzero(ds.generated()).tolist())
    keys = {"id", "size", "stability", "stable", "tag", "spread", "stretch", "n_sets", "n_prompts", "top_tokens", "passages",
            "nearest_atlas", "sets", "labels", "members"}
    for layer in doc["layers"]:
        assert sum(c["size"] for c in layer) == len(gen)
        for c in layer:
            assert keys <= set(c) and set(c["members"]) <= gen and len(c["members"]) == c["size"]
            assert abs(sum(c["sets"].values()) - 1) < 1e-6
    # set A sits 3 apart from B from point 2 on: there, the two clusters are the two sets, and stable
    late = doc["layers"][3]
    assert all(c["stable"] for c in late) and sorted(max(c["sets"].values()) for c in late) == [1.0, 1.0]
    assert all(c["tag"] in ("word class", "topic", "mode", "mixed") and c["passages"] for c in late)
    assert any(l["layer"] == 2 for l in doc["links"])


def test_discover_smooth_and_atlas(make_experiment, tmp_path):
    store = Store(tmp_path / "data")
    aid, _ = make_experiment(store, name="atlas", type="atlas", sets={"x": ["i0", "i1", "i2"], "y": ["j0", "j1"]},
                             seed=1)
    eid, _ = make_experiment(store)
    store.save_labels(eid, [{"name": "mine", "spans": [[0, 3, 8]]}])
    ds = Dataset.open(store, eid)
    discover(ds, store, eid, ks=(2,), variant="smooth")
    doc = json.loads((store.cache_dir(eid) / "discovery-smooth-k2.json").read_text())
    stable = [c for layer in doc["layers"] for c in layer if c["stable"]]
    assert stable and all(len(c["nearest_atlas"]) == 2 and {n for n, _ in c["nearest_atlas"]} == {"x", "y"}
                          for c in stable)
    assert all(set(c["labels"]) == {"mine"} for layer in doc["layers"] for c in layer)
    discover(ds, store, eid, ks=(2,), atlas_eid=None)
    # an experiment never uses itself as its atlas
    discover(Dataset.open(store, aid), store, aid, ks=(2,))
    doc = json.loads((store.cache_dir(aid) / "discovery-token-k2.json").read_text())
    assert all(c["nearest_atlas"] in (None, []) for layer in doc["layers"] for c in layer)


# ---- the stability rule, piece by piece -------------------------------------------------------------------------
# k-means is replaced by scripted labelings, so each part of the rule (4 of 5 reruns, both halves, the 0.5 bound,
# clusters confined to one half) is tested on its own. Rows carry their index in column 0 so a half's labeling can
# be scripted by row.

import latent_views.discovery as disc_mod  # noqa: E402
import torch  # noqa: E402

N_ROWS, RUNS = 40, np.repeat(np.arange(10), 4)  # 10 runs of 4 rows
REF = np.repeat([0, 1], 20)  # the reference: rows 0-19 and 20-39 (runs 0-4 and 5-9)


def _halves():
    perm = np.random.default_rng(0).permutation(np.unique(RUNS))
    return [np.flatnonzero(np.isin(RUNS, h)) for h in (perm[:5], perm[5:])]


def _script(monkeypatch, reruns, half=None):
    """reruns: 5 labelings of all rows (seeds 1..5); half: rows -> labels for the half reruns (default: agree with
    the reference)."""
    def fake(Xt, k, seed):
        rows = Xt[:, 0].long().cpu().numpy()
        if len(rows) == N_ROWS:
            return torch.from_numpy(REF if seed == 0 else np.asarray(reruns[seed - 1]))
        return torch.from_numpy(np.asarray((half or (lambda r: REF[r]))(rows)))
    monkeypatch.setattr(disc_mod, "_kmeans", fake)
    X = np.zeros((N_ROWS, 2), np.float32)
    X[:, 0] = np.arange(N_ROWS)
    return {c.members[0]: c for c in stable_clusters(X, 2, RUNS)}  # keyed by first member: 0 = A, 20 = B


def _broken():
    """A labeling under which A's best Jaccard is below 0.5: A split in three (7, 7, 6 rows: best 7 / 20), B intact."""
    lab = REF.copy()
    lab[7:14], lab[14:20] = 2, 3
    return lab


def test_best_overlap_is_jaccard():
    ref = np.array([0, 0, 0, 0, 1, 1])
    other = np.array([0, 0, 1, 1, 1, 1])
    # ref 0 vs other 0: 2 shared / 4 in the union = 0.5; vs other 1: 2 / 6. ref 1 vs other 1: 2 / 4 = 0.5
    assert np.allclose(disc_mod._best_overlap(ref, other, 2), [0.5, 0.5])
    assert np.allclose(disc_mod._best_overlap(ref, other, 3), [0.5, 0.5, 0.0])  # a label with no rows scores 0


def test_stable_needs_4_of_5_reruns(monkeypatch):
    four = _script(monkeypatch, [REF, REF, REF, REF, _broken()])
    assert four[0].stable and four[20].stable
    three = _script(monkeypatch, [REF, REF, REF, _broken(), _broken()])
    assert not three[0].stable and three[20].stable  # only A was broken twice
    j = disc_mod._best_overlap(REF, _broken(), 2)[0]
    assert abs(j - 7 / 20) < 1e-12
    assert abs(three[0].stability - (3 + 2 * j) / 5) < 1e-9  # stability is the mean of the 5 best overlaps


def test_stable_needs_both_halves(monkeypatch):
    first, second = _halves()

    def half(rows):  # the second half scatters A's rows over three labels; the first half agrees
        lab = REF[rows].copy()
        if set(rows) == set(second.tolist()):
            a = np.flatnonzero(lab == 0)
            for i, part in enumerate(np.array_split(a, 3)):
                lab[part] = 2 + i
        return lab
    out = _script(monkeypatch, [REF] * 5, half)
    assert not out[0].stable and out[20].stable and out[0].stability == 1.0  # 5 of 5 reruns, one half fails


def test_overlap_of_exactly_half_counts(monkeypatch):
    lab = REF.copy()
    lab[10:20] = 1  # A keeps 10 of its 20 rows on its own; Jaccard with label 0 is 10 / 20 = 0.5
    assert abs(disc_mod._best_overlap(REF, lab, 2)[0] - 0.5) < 1e-12
    out = _script(monkeypatch, [lab] * 5)
    assert out[0].stable  # >= 0.5, not > 0.5


def test_cluster_in_one_half_only_is_never_stable(monkeypatch):
    first, _ = _halves()
    ref = np.ones(N_ROWS, np.int64)
    ref[first[:8]] = 0  # cluster 0 lives only in runs of the first half
    monkeypatch.setattr(sys.modules[__name__], "REF", ref)
    out = _script(monkeypatch, [ref] * 5)
    only_first = out[int(first[0])]
    assert not only_first.stable and only_first.stability == 1.0
