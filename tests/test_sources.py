import threading
from types import SimpleNamespace

import numpy as np
import pytest

from latent_views.dataset import Dataset
from latent_views.sources import (DISAGREE_FLOOR, Finding, FindingError, ablation_effects, disagree, finding_size,
                                  load, resolve, run_ids, sample_rows, sample_warning, save, select_runs, spans_hash)


def test_resolve_set_and_label(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "set", 3, name="A")
    assert f.key() == "set-L3-a-559aead0"
    assert np.array_equal(m, np.flatnonzero((ds.tokens.set == 0) & ds.generated()))
    store.save_labels(eid, [{"name": "first", "spans": [[0, 3, 5], [1, 0, 4]]}])
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "label", 3, name="first")
    t = ds.tokens
    assert set(zip(t.run[m].tolist(), t.pos[m].tolist())) == {(0, 3), (0, 4), (0, 5), (1, 3), (1, 4)}


def test_resolve_rejects(discovery_store):
    store, eid = discovery_store
    ds = Dataset.open(store, eid)
    cases = [dict(kind="set", layer=0, name="A"), dict(kind="set", layer=ds.n_points, name="A"),
             dict(kind="set", layer=1, name="Z"), dict(kind="label", layer=1, name="nope"),
             dict(kind="cluster", layer=1, variant="token", k=8, cluster=999),
             dict(kind="cluster", layer=1, variant="token", k=32, cluster=0)]
    for c in cases:
        with pytest.raises(FindingError) as e:
            resolve(ds, store, eid, **c)
        assert str(e.value).endswith(".")
    assert "embedding" in str(pytest.raises(FindingError, resolve, ds, store, eid, "set", 0, name="A").value)
    import json
    layers = json.loads((store.cache_dir(eid) / "discovery-token-k8.json").read_text())["layers"]
    bad = [(L, c["id"]) for L, cs in enumerate(layers) if L >= 1 for c in cs if not c["stable"]]
    assert bad
    with pytest.raises(FindingError, match="stable"):
        resolve(ds, store, eid, "cluster", bad[0][0], variant="token", k=8, cluster=bad[0][1])
    with pytest.raises(FindingError, match="does not exist"):
        resolve(ds, store, eid, "cluster", ds.n_points, variant="token", k=8, cluster=0)


def test_resolve_cluster(discovery_store):
    import json
    store, eid = discovery_store
    ds = Dataset.open(store, eid)
    layers = json.loads((store.cache_dir(eid) / "discovery-token-k8.json").read_text())["layers"]
    found = [(L, c) for L, cs in enumerate(layers) if L >= 1 for c in cs if c["stable"]]
    assert found
    L, c = found[0]
    f, m = resolve(ds, store, eid, "cluster", L, variant="token", k=8, cluster=c["id"])
    assert m.tolist() == sorted(c["members"])
    assert f.key() == f"cluster-token-k8-L{L}-c{c['id']}-{f.members_hash[:10]}"
    assert Finding.from_dict(f.to_dict()) == f


def test_cluster_key_changes_with_members(discovery_store):
    """Discovery re-run with other members for the same cluster id gives a new key; the same members keep it."""
    import json
    store, eid = discovery_store
    ds = Dataset.open(store, eid)
    path = store.cache_dir(eid) / "discovery-token-k8.json"
    doc = json.loads(path.read_text())
    L, c = next((L, c) for L, cs in enumerate(doc["layers"]) if L >= 1 for c in cs if c["stable"])
    f1, _ = resolve(ds, store, eid, "cluster", L, variant="token", k=8, cluster=c["id"])
    path.write_text(json.dumps(doc))
    assert resolve(ds, store, eid, "cluster", L, variant="token", k=8, cluster=c["id"])[0].key() == f1.key()
    c["members"] = sorted(c["members"])[:-1]
    path.write_text(json.dumps(doc))
    f2, m2 = resolve(ds, store, eid, "cluster", L, variant="token", k=8, cluster=c["id"])
    assert f2.key() != f1.key() and f2.key().startswith(f"cluster-token-k8-L{L}-c{c['id']}-")
    assert len(m2) == len(c["members"])


def test_label_key_changes_with_spans():
    a = {"name": "x", "spans": [[0, 1, 2]]}
    b = {"name": "x", "spans": [[0, 1, 3]]}
    fa, fb = (Finding("label", 2, "x", spans_hash=spans_hash(d)) for d in (a, b))
    assert fa.key() != fb.key()
    assert spans_hash({"spans": [[1, 0, 1], [0, 0, 1]]}) == spans_hash({"spans": [[0, 0, 1], [1, 0, 1]]})
    assert Finding.from_dict(fa.to_dict()) == fa


def test_finding_size_planted(synthetic_store):
    store, eid, direction = synthetic_store
    ds = Dataset.open(store, eid)
    _, m = resolve(ds, store, eid, "set", 3, name="A")
    u, F = finding_size(ds, store, m, 3)
    assert abs(u @ direction) > 0.95 and u @ direction > 0
    assert F > 1
    assert abs(np.linalg.norm(u) - 1) < 1e-9


def test_select_runs_members_first(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    _, m = resolve(ds, store, eid, "set", 3, name="A")
    member_runs = set(np.unique(ds.tokens.run[m]).tolist())
    assert len(member_runs) == 8
    small = select_runs(ds, m, cap=3)
    assert len(small) == 3 and set(small.tolist()) <= member_runs
    assert np.array_equal(small, select_runs(ds, m, cap=3))
    big = select_runs(ds, m, cap=12)
    assert len(big) == 12 and set(big[:8].tolist()) == member_runs and not set(big[8:].tolist()) & member_runs
    assert len(select_runs(ds, m)) == 16


def test_select_runs_pooled(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    pid, _ = make_experiment(store, name="pooled", seed=1)
    eid, _ = make_experiment(store, name="main", pool=[pid], sets={"A": ["q0", "q1"], "B": ["q0", "q1"]}, seed=2)
    ds = Dataset.open(store, eid)
    assert ds.sources == [eid, pid]
    mask = (ds.tokens.source == 1) & ds.generated() & (ds.tokens.set == 2)  # pooled source's set A
    m = np.flatnonzero(mask)
    runs = select_runs(ds, m, cap=8)
    assert set(runs.tolist()) == set(np.unique(ds.tokens.run[m]).tolist())
    assert all(ds.tokens.source[ds.tokens.run == r][0] == 1 for r in runs)
    # run ids of a pooled run equal the ids in its own source
    own = store.tokens(pid)
    r = int(runs[0])
    local = r - int(ds.tokens.run[ds.tokens.source == 1].min())
    sel = np.flatnonzero(own.run == local)
    expect = own.token_id[sel[np.argsort(own.pos[sel])]].tolist()
    assert run_ids(ds, store, r) == expect and len(expect) == 9


def test_save_load_roundtrip(tmp_path, make_experiment):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store)
    f = Finding("set", 3, "A")
    assert load(store, eid, f.key()) is None
    save(store, eid, f, {"F": 1.5, "rows": [1, 2]})
    got = load(store, eid, f.key())
    assert got["F"] == 1.5 and got["rows"] == [1, 2] and Finding.from_dict(got["finding"]) == f
    assert (store.cache_dir(eid) / "sources-set-L3-a-559aead0.json").exists()


def _check_size(ds, store, m, L):
    h = ds.layer(L).astype(np.float64)
    diff = h[m].mean(0) - h[ds.generated()].mean(0)
    u, F = finding_size(ds, store, m, L)
    assert F == pytest.approx(np.linalg.norm(diff), rel=1e-6)
    assert u == pytest.approx(diff / np.linalg.norm(diff), rel=1e-6, abs=1e-9)


def test_finding_size_definition(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    pid, _ = make_experiment(store, name="pooled", seed=1, sets={"C": ["q0", "q1"], "D": ["q0", "q1"]})
    eid, _ = make_experiment(store, name="main", pool=[pid], seed=2)
    store.save_labels(eid, [{"name": "sub", "spans": [[0, 4, 6], [3, 3, 8]]}])
    ds = Dataset.open(store, eid)
    for kind, name in (("set", "A"), ("set", "C"), ("label", "sub")):
        _, m = resolve(ds, store, eid, kind, 3, name=name)
        _check_size(ds, store, m, 3)
    _check_size(ds, store, resolve(ds, store, eid, "set", 2, name="A")[1], 2)


def test_resolve_duplicate_set_name(make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    pid, _ = make_experiment(store, name="pooled", seed=1)
    eid, _ = make_experiment(store, name="main", pool=[pid], seed=2)
    ds = Dataset.open(store, eid)
    with pytest.raises(FindingError, match="'A'"):
        resolve(ds, store, eid, "set", 3, name="A")


def test_sample_rows_all_runs_when_few(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    _, m = resolve(ds, store, eid, "set", 3, name="A")
    rm, rb, mem, base, sampled = sample_rows(ds, m, cap=16, baseline_cap=2)
    assert not sampled and len(rm) == 8 and len(rb) == 16
    assert np.array_equal(mem, m) and np.array_equal(base, np.flatnonzero(ds.generated()))


def test_sample_rows_baseline_is_representative(make_experiment, tmp_path):
    """Set A is 10% of 200 runs and sits +3 along u at point 2. With the caps far below 200 runs, the member side
    takes up to `cap` member runs and the baseline is all generated rows of a uniform sample of `baseline_cap` runs,
    so F from the samples stays near the whole finding's F (a baseline drawn mostly from member runs would give
    about half of it)."""
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store, sets={"A": [f"a{i}" for i in range(10)], "B": [f"b{i}" for i in range(90)]},
                             samples=2, prompt_sd=0.1)
    ds = Dataset.open(store, eid)
    _, m = resolve(ds, store, eid, "set", 2, name="A")
    u, F_all = finding_size(ds, store, m, 2)
    rm, rb, mem, base, sampled = sample_rows(ds, m, cap=10, baseline_cap=60)
    t = ds.tokens
    assert sampled and len(rm) == 10 and len(rb) == 60
    assert set(t.run[mem].tolist()) == set(rm.tolist()) and np.isin(mem, m).all()
    assert np.array_equal(base, np.flatnonzero(np.isin(t.run, rb) & ds.generated()))
    assert len(set(rb.tolist()) - set(rm.tolist())) > 40  # drawn from every run, not member runs first
    h = ds.layer(2)
    F = h[mem].mean(0, dtype=np.float64) @ u - h[base].mean(0, dtype=np.float64) @ u
    assert abs(F - F_all) < 0.1 * abs(F_all), (F, F_all)
    rm2, rb2, *_ = sample_rows(ds, m, cap=10, baseline_cap=60)
    assert np.array_equal(rm, rm2) and np.array_equal(rb, rb2)  # seeded


def test_disagree_flag():
    """Direct and ablation fractions disagree when they differ by more than half of the larger one, and the larger
    one is at least DISAGREE_FLOOR of F (tiny components are not flagged for noise)."""
    assert DISAGREE_FLOOR == 0.03
    assert disagree(0.4, 0.1) and disagree(0.1, 0.4) and disagree(0.3, -0.3)
    assert not disagree(0.4, 0.3) and not disagree(-0.4, -0.3) and not disagree(0.0, 0.0)
    assert not disagree(0.02, 0.0) and not disagree(0.0, -0.029) and not disagree(0.01, -0.01)  # below the floor
    assert disagree(0.03, 0.0) and disagree(-0.001, 0.05) and disagree(0.03, -0.03)  # at or above it


def test_sample_warning():
    """When sampled, a sentence if F / F_all is outside [0.5, 2] (or of opposite sign); None otherwise."""
    assert sample_warning(0.4, 1.0, sampled=False) is None and sample_warning(-1.0, 1.0, sampled=False) is None
    for F in (0.5, 1.0, 2.0, 1.3):
        assert sample_warning(F, 1.0, sampled=True) is None
    for F in (0.49, 2.01, -1.0, 0.0):
        w = sample_warning(F, 1.0, sampled=True)
        assert w.startswith("The sampled runs give a finding size far from the whole finding's (F = ")
        assert w.endswith("read the shares with care.") and "whole: 1)" in w
    assert sample_warning(-1.0, -1.5, sampled=True) is None  # same sign, ratio 2/3
    assert "F = 4.5, whole: 1.5" in sample_warning(4.5, 1.5, sampled=True)


def test_ablation_effects():
    """effect = (clean_M - abl_M) - (clean_N - abl_N): a shift of every token by the same amount is no effect; a shift
    of the members only is all effect; without non-members the effect is the member shift and baseline_shift None."""
    e = ablation_effects(5.0, 1.0, np.array([4.0, 5.0, 2.0, 7.0]), np.array([0.0, 1.0, 1.0, 1.5]))
    np.testing.assert_allclose(e["member_shift"], [1.0, 0.0, 3.0, -2.0])
    np.testing.assert_allclose(e["baseline_shift"], [1.0, 0.0, 0.0, -0.5])
    np.testing.assert_allclose(e["effect"], [0.0, 0.0, 3.0, -1.5])  # the first: every token shifts by 1
    shift = np.array([0.7, -2.0, 30.0])  # every token shifts alike, whatever the amount
    np.testing.assert_allclose(ablation_effects(3.0, -1.0, 3.0 - shift, -1.0 - shift)["effect"], 0, atol=1e-12)
    e = ablation_effects(5.0, None, np.array([4.0, 6.0]), None)
    assert e["baseline_shift"] is None
    np.testing.assert_allclose(e["effect"], [1.0, -1.0])
    np.testing.assert_allclose(e["member_shift"], [1.0, -1.0])


def _fake_direct(store, eid, finding, F, **extra):
    """A saved direct result with one testable node (L0.MLP, mean 0) and its means file, without the GPU."""
    from latent_views.sources import means_path
    comps = [{"key": "embed", "kind": "embedding", "layer": -1, "share": 0.1 * F, "frac": 0.1, "ablation": None},
             {"key": "L0.MLP", "kind": "mlp", "layer": 0, "share": 0.9 * F, "frac": 0.9, "ablation": None}]
    save(store, eid, finding, {"layer": finding.layer, "F": F, "components": comps, **extra})
    np.savez(means_path(store, eid, finding.key()), **{"L0.MLP": np.zeros(16, np.float32)})


class _Layer:
    def register_forward_hook(self, fn):
        self.hook = fn
        return SimpleNamespace(remove=lambda: None)


def test_ablate_without_caps_asks_for_direct(synthetic_store):
    """A result saved without the direct pass's caps (not from direct) is not ablatable: a sentence, not KeyError."""
    from latent_views.sources import ablate
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "set", 3, name="A")
    _fake_direct(store, eid, f, 1.0)
    with pytest.raises(FindingError, match="Run direct contribution first."):
        ablate(None, ds, store, eid, f, m)


CAPS = {"cap": 200, "baseline_cap": 100}


def _replay(monkeypatch, sources, ds, m, fn=lambda r, x: None, max_runs=32):
    """A fake forward replaying the stored states at layer 3 of each run ablate visits (the tested member runs, then
    the member-free ones), with fn(token rows of the run, x [batch rows, T, d] float64) editing them in place first.
    Returns the runtime stub."""
    import torch
    rt = SimpleNamespace(dev="cpu", lock=threading.RLock(), layers=[_Layer() for _ in range(3)])
    h = torch.tensor(ds.layer(3), dtype=torch.float64)
    t = ds.tokens
    runs = list(sources._ablation_rows(ds, m, CAPS, max_runs)[0]) + list(sources.ablation_other_runs(ds, m, CAPS))

    def fake_forward(rt_, ids, rows, positions=None):
        r = np.flatnonzero(t.run == runs.pop(0))
        r = r[np.argsort(t.pos[r], kind="stable")]
        x = h[r][None].repeat(len(rows), 1, 1)
        fn(r, x)
        rt_.layers[2].hook(None, None, (x.float(),))
    monkeypatch.setattr(sources, "forward", fake_forward)
    return rt


@pytest.mark.parametrize("flip", [0.0, -1.0])
def test_ablate_refuses_vanished_or_flipped_finding(synthetic_store, monkeypatch, flip):
    """When the clean replay gives the finding no size, or the opposite sign to the direct pass's F, the fractions
    would be meaningless or inverted: a FindingError sentence instead."""
    import torch
    from latent_views import sources
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "set", 3, name="A")
    u, F = finding_size(ds, store, m, 3)
    _fake_direct(store, eid, f, F, **CAPS)
    is_mem = np.isin(np.arange(len(ds.tokens)), m)

    def fn(r, x):  # members project to flip * F, every other token to 0: F_clean = flip * F
        x[:] = torch.from_numpy(np.where(is_mem[r], flip * F, 0.0))[None, :, None] * torch.from_numpy(u)
    rt = _replay(monkeypatch, sources, ds, m, fn)
    with pytest.raises(FindingError) as e:
        sources.ablate(rt, ds, store, eid, f, m)
    assert str(e.value).endswith(".") and ("opposite" in str(e.value) if flip else "no size" in str(e.value))


def test_ablation_other_runs(make_experiment, tmp_path):
    """Member-free runs of the direct pass's baseline sample, seeded, at most ABLATION_OTHER_RUNS."""
    from latent_views.sources import ABLATION_OTHER_RUNS, ablation_other_runs
    from latent_views.store import Store
    assert ABLATION_OTHER_RUNS == 16
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store, sets={"A": [f"a{i}" for i in range(10)], "B": [f"b{i}" for i in range(90)]},
                             samples=2)
    ds = Dataset.open(store, eid)
    _, m = resolve(ds, store, eid, "set", 2, name="A")
    member_runs = set(np.unique(ds.tokens.run[m]).tolist())
    for caps in ({"cap": 10, "baseline_cap": 60}, {"cap": 200, "baseline_cap": 100}):
        _, rb, *_ = sample_rows(ds, m, **caps)
        ro = ablation_other_runs(ds, m, caps)
        assert len(ro) == 16 and np.all(np.diff(ro) > 0)
        assert set(ro.tolist()) <= set(rb.tolist()) and not set(ro.tolist()) & member_runs
        assert np.array_equal(ro, ablation_other_runs(ds, m, caps))  # seeded
        assert len(ablation_other_runs(ds, m, caps, cap=3)) == 3
        assert not np.array_equal(ro, ablation_other_runs(ds, m, caps, seed=1))


def test_ablate_records_tested_count(synthetic_store, monkeypatch):
    """ablation_top is the number of nodes tested (fewer than top when fewer nodes exist). Set A: every generated
    token of its runs is a member, so the other tokens are those of the member-free baseline runs; F_clean is the
    members' mean minus theirs."""
    from latent_views import sources
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "set", 3, name="A")
    u, F = finding_size(ds, store, m, 3)
    _fake_direct(store, eid, f, F, **CAPS)
    ro = sources.ablation_other_runs(ds, m, CAPS)
    assert len(ro) == 8  # the 8 runs without set A
    rt = _replay(monkeypatch, sources, ds, m)
    a = sources.ablate(rt, ds, store, eid, f, m, top=20)
    t = ds.tokens
    other = np.flatnonzero(np.isin(t.run, ro) & ds.generated())
    h = ds.layer(3)
    F_mn = h[m].mean(0, dtype=np.float64) @ u - h[other].mean(0, dtype=np.float64) @ u
    assert a["ablation_top"] == 1 and a["F_clean"] == pytest.approx(F_mn, rel=1e-4)
    assert a["ablation_runs"] == 8 and a["ablation_other_runs"] == 8 and a["ablation_nonmembers_used"] == len(other)
    assert a["ablation_warning"] is None
    ab = next(c for c in a["components"] if c["key"] == "L0.MLP")["ablation"]
    assert ab["baseline_shift"] == pytest.approx(0, abs=1e-4) and ab["effect"] == pytest.approx(0, abs=1e-4)


def test_ablate_without_other_tokens_warns(synthetic_store, monkeypatch):
    """Every run has members and the tested run is all members: N is empty, so the member-only fallback with a
    warning."""
    import torch
    from latent_views import sources
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    t, gen = ds.tokens, ds.generated()
    rm_all = np.unique(t.run[gen])
    chosen = int(np.random.default_rng([0, 2]).choice(rm_all, 1, replace=False)[0])  # _ablation_rows' pick
    spans = []
    for r in rm_all.tolist():
        pos = t.pos[(t.run == r) & gen]
        spans.append([r, int(pos.min()), int(pos.max()) if r != (chosen + 1) % 16 else int(pos.min())])
    store.save_labels(eid, [{"name": "most", "spans": spans}])
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "label", 3, name="most")
    u, F = finding_size(ds, store, m, 3)
    _fake_direct(store, eid, f, F, **CAPS)
    assert sources._ablation_rows(ds, m, CAPS, 1)[0].tolist() == [chosen]
    assert len(sources.ablation_other_runs(ds, m, CAPS)) == 0
    shift = 0.3
    rt = _replay(monkeypatch, sources, ds, m, lambda r, x: x[1:].add_(shift * torch.from_numpy(u)),
                 max_runs=1)
    a = sources.ablate(rt, ds, store, eid, f, m, max_runs=1)
    assert a["ablation_nonmembers_used"] == 0 and a["ablation_other_runs"] == 0
    assert a["ablation_warning"] == "No other tokens to compare against: effects may include shifts of every token."
    ab = next(c for c in a["components"] if c["key"] == "L0.MLP")["ablation"]
    assert ab["baseline_shift"] is None and ab["effect"] == ab["member_shift"] == pytest.approx(-shift, abs=1e-4)


def test_ablate_nets_out_a_shift_of_every_token(synthetic_store, monkeypatch):
    """A label (members and non-members share runs): an ablation that moves every token by the same amount along u
    has no effect; one that moves only the members by d has effect d. The other tokens are the non-members of the
    member runs and the generated tokens of the member-free runs; F_clean is the members' mean minus theirs."""
    import torch
    from latent_views import sources
    store, eid, _ = synthetic_store
    store.save_labels(eid, [{"name": "lab", "spans": [[0, 3, 5], [1, 3, 6], [2, 4, 7]]}])
    ds = Dataset.open(store, eid)
    f, m = resolve(ds, store, eid, "label", 3, name="lab")
    u, F = finding_size(ds, store, m, 3)
    _fake_direct(store, eid, f, F, **CAPS)
    rm, mem, _ = sources._ablation_rows(ds, m, CAPS)
    ro = sources.ablation_other_runs(ds, m, CAPS)
    t = ds.tokens
    is_mem = np.isin(np.arange(len(t)), mem)
    non = np.flatnonzero(np.isin(t.run, np.concatenate([rm, ro])) & ds.generated() & ~is_mem)
    assert len(ro) == 13 and np.isin(t.run[non], rm).any()
    h = ds.layer(3)
    F_mn = h[mem].mean(0, dtype=np.float64) @ u - h[non].mean(0, dtype=np.float64) @ u
    assert F_mn > 0
    u_t = torch.from_numpy(u)

    rt = _replay(monkeypatch, sources, ds, m, lambda r, x: x[1:].add_(-0.8 * u_t))
    a = sources.ablate(rt, ds, store, eid, f, m)
    ab = next(c for c in a["components"] if c["key"] == "L0.MLP")["ablation"]
    assert set(ab) == {"effect", "frac", "disagree", "member_shift", "baseline_shift"}
    assert ab["member_shift"] == pytest.approx(0.8, abs=1e-4) and ab["baseline_shift"] == pytest.approx(0.8, abs=1e-4)
    assert ab["effect"] == pytest.approx(0, abs=1e-4) and ab["frac"] == pytest.approx(0, abs=1e-4)
    assert ab["disagree"]  # direct 0.9 of F, ablation 0
    assert a["F_clean"] == pytest.approx(F_mn, rel=1e-4) and a["ablation_nonmembers_used"] == len(non)
    assert a["ablation_other_runs"] == 13 and a["ablation_warning"] is None

    def members_only(r, x):
        x[1:] += torch.from_numpy(np.where(is_mem[r], -0.5 * F_mn, 0.0))[:, None] * u_t
    rt = _replay(monkeypatch, sources, ds, m, members_only)
    a = sources.ablate(rt, ds, store, eid, f, m)
    ab = next(c for c in a["components"] if c["key"] == "L0.MLP")["ablation"]
    assert ab["baseline_shift"] == pytest.approx(0, abs=1e-4)
    assert ab["effect"] == pytest.approx(0.5 * F_mn, rel=1e-3) and ab["frac"] == pytest.approx(0.5, rel=1e-3)


def test_names_that_slug_alike_get_distinct_keys():
    for a, b in [("A", "a"), ("喜び", "悲しみ"), ("C++", "C#")]:
        assert Finding("set", 2, a).key() != Finding("set", 2, b).key()
        la, lb = (Finding("label", 2, n, spans_hash="0" * 64).key() for n in (a, b))
        assert la != lb
