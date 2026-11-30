"""Direct contribution on a small real experiment: the shares of the embedding and every earlier head and MLP add up to
the finding's size F. Mean ablation of the top components: replacing one by its mean removes part of the finding."""
import json

import numpy as np
import pytest
import torch

from latent_views.capture import capture_experiment, n_points
from latent_views.dataset import Dataset
from latent_views.sources import (EMBEDDING, FindingError, _ablation_rows, _head_vectors, _project, ablate,
                                  ablation_other_runs,
                                  component_means, direct, finding_size, load, means_path, resolve, run_ids,
                                  sample_rows, sample_warning, save)
from latent_views.store import ExperimentSpec, SetSpec, Store

pytestmark = pytest.mark.gpu

PROMPTS = ["Say hi.", "Name a fruit.", "Describe the sea."]


@pytest.fixture(scope="module")
def small_real(rt, tmp_path_factory):
    """2 chat sets x 3 prompts, 1 sample, 24 new tokens; set A answers as a pirate. Returns (store, eid)."""
    spec = ExperimentSpec("src", "behavior", rt.name,
                          [SetSpec("A", "#f00", PROMPTS, system="You are a pirate. Always talk like one."),
                           SetSpec("B", "#00f", PROMPTS)],
                          samples=1, max_new_tokens=24, temperature=0.7, seed=2)
    store = Store(tmp_path_factory.mktemp("src") / "data")
    eid = store.create(spec, n_points(rt), rt.model.config.hidden_size)
    capture_experiment(rt, store, eid)
    store.set_status(eid, "done")
    return store, eid


def _check_sum(r):
    assert r["rounding"] < 2e-2, r["rounding"]
    assert abs(r["sum_shares"] - r["F"]) / abs(r["F"]) < 2e-2
    assert abs(sum(c["share"] for c in r["components"]) - r["sum_shares"]) < 1e-6 * abs(r["F"]) + 1e-9
    assert abs(sum(c["frac"] for c in r["components"]) - r["sum_shares"] / r["F"]) < 1e-6


def test_decomposition_reproduces_replayed_state(rt, small_real):
    """The exactness check: embedding + every write of decoder layers < L, along u, is the replayed residual at L
    (the output of decoder layer L-1), token by token, to bf16 rounding."""
    from llm_common.nodes import forward
    store, eid = small_real
    ds = Dataset.open(store, eid)
    for L in (1, 4, 6, len(rt.layers)):
        finding, members = resolve(ds, store, eid, "set", L, name="A")
        u, _ = finding_size(ds, store, members, L)
        nodes, V, u_t = _head_vectors(rt, u, L)
        ids = run_ids(ds, store, 0)
        got = {}
        hs = [rt.model.model.embed_tokens.register_forward_hook(lambda m, a, o: got.__setitem__("e", o[0])),
              rt.layers[L - 1].register_forward_hook(
                  lambda m, a, o: got.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))]
        try:
            cap = forward(rt, ids, keep=True, positions=[len(ids) - 1])
        finally:
            for h in hs:
                h.remove()
        proj = _project(rt, cap, nodes, V, u_t)  # [T, C]
        assert proj.shape == (len(ids), len(nodes))
        total = got["e"].float() @ u_t + proj.sum(1)
        ref = got["h"].float() @ u_t
        err = (total - ref).abs().max().item()
        assert err < 1e-2 * ref.abs().max().item() + 1e-2, (L, err)
        # and the replayed state matches the stored one (teacher forcing vs generation, bf16 noise)
        rows = np.flatnonzero(ds.tokens.run == 0)
        stored = ds.layer(L)[rows[np.argsort(ds.tokens.pos[rows])]]
        rel = np.linalg.norm(got["h"].float().cpu().numpy() - stored) / np.linalg.norm(stored)
        assert rel < 3e-2, (L, rel)


def test_direct_sums_to_F(rt, small_real):
    store, eid = small_real
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "set", 6, name="A")
    calls = []
    r = direct(rt, ds, store, eid, finding, members, progress=lambda d, t: calls.append((d, t)))
    _check_sum(r)
    _, F_all = finding_size(ds, store, members, 6)
    assert r["runs_used"] == r["runs_total"] == r["runs_baseline"] == 6 and r["runs_members"] == 3
    assert not r["sampled"] and r["warning"] is None
    assert r["F"] == pytest.approx(F_all, rel=1e-5)  # every run used: the same rows as the whole finding
    kinds = {c["kind"] for c in r["components"]}
    assert kinds >= {"embedding", "linear", "full", "mlp"}
    assert all(c["layer"] < 6 for c in r["components"])  # only layers before the readout point
    assert sum(c["kind"] == "embedding" for c in r["components"]) == 1
    n_counted = sum(rt.n_heads(l) + 1 for l in range(6))
    assert len(r["components"]) == n_counted + 1
    shares = [abs(c["share"]) for c in r["components"]]
    assert shares == sorted(shares, reverse=True)
    assert all(c["ablation"] is None for c in r["components"])
    assert len(r["by_layer"]) == 6 and [b["layer"] for b in r["by_layer"]] == list(range(6))
    emb = next(c["share"] for c in r["components"] if c["kind"] == "embedding")
    assert sum(b["attn"] + b["mlp"] for b in r["by_layer"]) + emb == pytest.approx(r["sum_shares"], rel=1e-6)
    assert r["finding"] == finding.to_dict() and r["layer"] == 6
    assert calls[-1] == (6, 6)
    assert "means" not in r


def test_direct_single_run_label(rt, small_real):
    """A hand label on 3 tokens of one run, with the caps at one member run and two baseline runs: the shares still
    add up to F over exactly those member rows and that baseline sample."""
    store, eid = small_real
    t = store.tokens(eid)
    n_prompt = int(t.is_prompt[t.run == 1].sum())
    store.save_labels(eid, [{"name": "three", "spans": [[1, n_prompt + 4, n_prompt + 6]]}])
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "label", 6, name="three")
    assert len(members) == 3
    r = direct(rt, ds, store, eid, finding, members, cap=1, baseline_cap=2)
    assert r["sampled"] and r["runs_members"] == 1 and r["runs_baseline"] == 2 and r["runs_total"] == 6
    _check_sum(r)
    rm, rb, mem, base, _ = sample_rows(ds, members, 1, 2)
    assert r["runs_used"] == len(np.union1d(rm, rb)) and r["generated_used"] == len(base)
    h = ds.layer(6)
    u, F_all = finding_size(ds, store, members, 6)
    F_s = h[mem].mean(0, dtype=np.float64) @ u - h[base].mean(0, dtype=np.float64) @ u
    assert r["F"] == pytest.approx(F_s, rel=1e-5) and r["F_all"] == pytest.approx(F_all, rel=1e-9)
    assert r["warning"] == sample_warning(r["F"], r["F_all"], True)
    # the whole experiment, no cap: also adds up, and is the whole finding's F
    r = direct(rt, ds, store, eid, finding, members)
    _check_sum(r)
    assert not r["sampled"] and r["F"] == pytest.approx(F_all, rel=1e-5)


def test_direct_writes_means(rt, small_real):
    store, eid = small_real
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "set", 4, name="B")
    r = direct(rt, ds, store, eid, finding, members)
    assert means_path(store, eid, finding.key()).exists()
    means = component_means(store, eid, finding.key())
    counted = {c["key"] for c in r["components"] if c["kind"] != "embedding"}
    assert set(means) == counted
    d = rt.model.config.hidden_size
    for c in r["components"]:
        if c["kind"] == "embedding":
            continue
        width = d if c["kind"] == "mlp" else rt.head_width(c["layer"])
        assert means[c["key"]].shape == (width,) and np.isfinite(means[c["key"]]).all()
    # the MLP mean is its output averaged over every generated token of the runs used (all six here)
    from llm_common.nodes import Node, forward, head_acts
    tot, n = torch.zeros(d, dtype=torch.float64, device=rt.dev), 0
    for run in range(6):
        rows = np.flatnonzero(ds.tokens.run == run)
        gen = ~ds.tokens.is_prompt[rows[np.argsort(ds.tokens.pos[rows])]]
        acts = head_acts(rt, forward(rt, run_ids(ds, store, run), keep=True, positions=[0]))
        tot += acts[Node(2, "mlp")][torch.tensor(gen, device=rt.dev)].double().sum(0)
        n += int(gen.sum())
    np.testing.assert_allclose(means["L2.MLP"], (tot / n).cpu().numpy(), rtol=1e-3, atol=1e-4)


def test_head_write_is_o_proj_of_its_slice(rt, small_real):
    """A head's write along u, x . (W_O[:, slice]^T u), is o_proj applied to an input with only that head's slice
    nonzero, dotted with u: for a DeltaNet (linear) head and a full-attention head."""
    from llm_common.nodes import Node, forward, head_acts
    store, eid = small_real
    ds = Dataset.open(store, eid)
    L = len(rt.layers)
    finding, members = resolve(ds, store, eid, "set", L, name="A")
    u, _ = finding_size(ds, store, members, L)
    _, V, u_t = _head_vectors(rt, u, L)
    acts = head_acts(rt, forward(rt, run_ids(ds, store, 0), keep=True, positions=[0]))
    for kind in ("linear", "full"):
        l = next(l for l in range(L) if rt.layer_kind(l) == kind)
        h, w = rt.n_heads(l) - 1, rt.head_width(l)
        x = acts[Node(l, "head", h)]  # [T, w] bf16
        z = torch.zeros(x.shape[0], rt.n_heads(l) * w, dtype=x.dtype, device=x.device)
        z[:, h * w:(h + 1) * w] = x
        with torch.inference_mode():
            ref = rt.o_proj(l)(z).float() @ u_t
        got = x.float() @ V[l][h]
        assert (got - ref).abs().max().item() < 2e-2 * ref.abs().max().item() + 1e-3, kind


def _direct_saved(rt, ds, store, eid, finding, members, **kw):
    r = direct(rt, ds, store, eid, finding, members, **kw)
    save(store, eid, finding, r)
    return r


def test_ablate_requires_direct(rt, small_real):
    store, eid = small_real
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "set", 3, name="A")
    with pytest.raises(FindingError, match="Run direct contribution first"):
        ablate(rt, ds, store, eid, finding, members)
    for top in (0, 61):
        with pytest.raises(ValueError):
            ablate(rt, ds, store, eid, finding, members, top=top)


def test_ablate_strong_component(rt, small_real):
    """Ablating the largest-share node reduces the finding (effect has its share's sign); set A's runs are all
    members, so the other tokens are those of the three set B runs (member-free baseline runs), and the clean replay
    gives the stored states' members-minus-others size; the embedding is never tested."""
    store, eid = small_real
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "set", 6, name="A")
    r = _direct_saved(rt, ds, store, eid, finding, members)
    calls = []
    a = ablate(rt, ds, store, eid, finding, members, top=5, progress=lambda d, t: calls.append((d, t)))
    assert load(store, eid, finding.key()) == json.loads(json.dumps(a))  # saved
    assert a["ablation_runs"] == 3 and a["ablation_other_runs"] == 3 and calls[-1] == (6, 6)
    assert a["ablation_warning"] is None
    assert a["ablation_top"] == 5 and a["ablation_skipped"] == [EMBEDDING]
    tested = [c for c in a["components"] if c["ablation"] is not None]
    nodes = [c for c in r["components"] if c["kind"] != "embedding"]
    assert [c["key"] for c in tested] == [c["key"] for c in nodes[:5]]
    assert next(c for c in a["components"] if c["kind"] == "embedding")["ablation"] is None
    for c in tested:
        ab = c["ablation"]
        assert set(ab) == {"effect", "frac", "disagree", "member_shift", "baseline_shift"}
        assert np.isfinite(ab["effect"]) and ab["frac"] == pytest.approx(ab["effect"] / a["F_clean"])
        assert ab["baseline_shift"] is not None
        assert ab["effect"] == pytest.approx(ab["member_shift"] - ab["baseline_shift"], abs=1e-9)
    top1 = tested[0]
    assert np.sign(top1["ablation"]["effect"]) == np.sign(top1["share"]), top1
    # F_clean (replayed, no intervention) equals the stored states' members minus the other runs' tokens
    rm, mem, _ = _ablation_rows(ds, members, a)
    ro = ablation_other_runs(ds, members, a)
    t = ds.tokens
    other = np.flatnonzero(np.isin(t.run, ro) & ds.generated())
    assert len(rm) == 3 and a["ablation_members_used"] == len(mem) and a["ablation_nonmembers_used"] == len(other)
    assert set(ro.tolist()).isdisjoint(t.run[members].tolist())
    h = ds.layer(6)
    u, _ = finding_size(ds, store, members, 6)
    F_s = h[mem].mean(0, dtype=np.float64) @ u - h[other].mean(0, dtype=np.float64) @ u
    assert a["F_clean"] == pytest.approx(F_s, rel=5e-3)
    # a smaller re-run clears the old ablations
    a = ablate(rt, ds, store, eid, finding, members, top=1)
    assert sum(c["ablation"] is not None for c in a["components"]) == 1


def test_ablate_single_run(rt, small_real):
    """A hand label on one run, with sampled direct caps: ablation tests that one run; the other tokens are its
    non-member generated tokens plus those of the member-free runs of the direct pass's baseline sample, so F_clean
    is the members' mean minus theirs and each effect nets out their shift."""
    store, eid = small_real
    t = store.tokens(eid)
    n_prompt = int(t.is_prompt[t.run == 2].sum())
    store.save_labels(eid, [{"name": "one", "spans": [[2, n_prompt + 2, n_prompt + 9]]}])
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "label", 5, name="one")
    _direct_saved(rt, ds, store, eid, finding, members, cap=1, baseline_cap=3)
    a = ablate(rt, ds, store, eid, finding, members, top=3)
    assert a["ablation_runs"] == 1 and a["ablation_members_used"] == len(members)
    rm, mem, base = _ablation_rows(ds, members, a)
    _, rb, _, base_direct, _ = sample_rows(ds, members, 1, 3)
    np.testing.assert_array_equal(base, base_direct)
    tested = [c["ablation"] for c in a["components"] if c["ablation"] is not None]
    assert len(tested) == 3
    for ab in tested:
        assert ab["baseline_shift"] is not None
        assert ab["effect"] == pytest.approx(ab["member_shift"] - ab["baseline_shift"], abs=1e-9)
    t = ds.tokens
    ro = ablation_other_runs(ds, members, a)
    assert set(ro.tolist()) == set(rb.tolist()) - {2} and a["ablation_other_runs"] == len(ro)
    non = np.flatnonzero(np.isin(t.run, np.append(ro, 2)) & ds.generated() & ~np.isin(np.arange(len(t)), mem))
    assert a["ablation_nonmembers_used"] == len(non) > 0
    h = ds.layer(5)
    u, _ = finding_size(ds, store, members, 5)
    F_mn = h[mem].mean(0, dtype=np.float64) @ u - h[non].mean(0, dtype=np.float64) @ u
    assert a["F_clean"] == pytest.approx(F_mn, rel=5e-3)


def test_ablate_shared_early_layers(rt, small_real, monkeypatch):
    """nodes.forward runs the layers before the earliest ablated node on one row and widens at that layer; the residual
    hook still sees one row per tested node, and the effects match running every layer on every row."""
    from llm_common import nodes
    store, eid = small_real
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "set", 8, name="B")
    r = _direct_saved(rt, ds, store, eid, finding, members)
    # test only nodes past layer 0, so the batch widens at a layer > 0 (the shared path)
    late = [c for c in r["components"] if c["kind"] != "embedding" and c["layer"] >= 2]
    r["components"] = [c for c in r["components"] if c["kind"] == "embedding"] + late
    save(store, eid, finding, r)
    widened = []
    orig = nodes._hooks

    def spy(rt_, rows, keep, grad, acts, vocab=None, expand_at=None):
        widened.append(expand_at)
        return orig(rt_, rows, keep, grad, acts, vocab, expand_at)

    monkeypatch.setattr(nodes, "_hooks", spy)
    shared = ablate(rt, ds, store, eid, finding, members, top=4)
    assert widened and all(e is not None and e >= 2 for e in widened), widened
    save(store, eid, finding, r)
    monkeypatch.setattr(nodes, "SHARE_EARLY_LAYERS", False)
    widened.clear()
    full = ablate(rt, ds, store, eid, finding, members, top=4)
    assert widened and all(e is None for e in widened)
    for a, b in zip(shared["components"], full["components"]):
        assert a["key"] == b["key"]
        if a["ablation"] is not None:
            assert a["ablation"]["effect"] == pytest.approx(b["ablation"]["effect"], abs=5e-3 * abs(full["F_clean"]))
    assert shared["F_clean"] == pytest.approx(full["F_clean"], rel=2e-3)


def test_api_direct_then_ablate(rt, small_real):
    """Through the HTTP API on the real model: POST runs direct contribution as a job and saves it; a second POST is
    cached; ablating the top 3 updates the result; the list shows it."""
    import time

    from fastapi.testclient import TestClient

    from latent_views import server
    store, eid = small_real
    client = TestClient(server.make_app(rt, store))

    def wait():
        end = time.time() + 600
        while time.time() < end:
            s = client.get("/api/job").json()
            if s["stage"] is None:
                return s
            time.sleep(0.2)
        raise AssertionError("job did not finish")

    base = f"/api/experiments/{eid}/sources"
    for p in store.cache_dir(eid).glob("sources-set-L7-b*"):
        p.unlink()
    r = client.post(base, json={"kind": "set", "layer": 7, "name": "B"})
    assert r.status_code == 202 and r.json() == {"key": "set-L7-b-df7e70e5"}
    s = wait()
    assert s["error"] is None and s["done"] == s["total"] > 0
    d = client.get(f"{base}/set-L7-b-df7e70e5").json()
    _check_sum(d)
    assert all(c["ablation"] is None for c in d["components"])
    assert client.post(base, json={"kind": "set", "layer": 7, "name": "B"}).json() == {"key": "set-L7-b-df7e70e5",
                                                                                      "cached": True}
    assert client.post(f"{base}/set-L7-b-df7e70e5/ablate", json={"top": 3}).status_code == 202
    s = wait()
    assert s["error"] is None
    a = client.get(f"{base}/set-L7-b-df7e70e5").json()
    assert a["ablation_top"] == 3 and sum(c["ablation"] is not None for c in a["components"]) == 3
    assert a["F_clean"] > 0 and a["ablation_warning"] is None and a["ablation_other_runs"] == 3
    assert all(c["ablation"]["baseline_shift"] is not None for c in a["components"] if c["ablation"])
    assert {"key": "set-L7-b-df7e70e5", "finding": a["finding"], "has_ablation": True,
            "stale": False} in client.get(base).json()


def test_ablate_chunks_match_one_batch(rt, small_real, monkeypatch):
    """Testing nodes in chunks (bounded GPU memory) gives the same effects as one batch."""
    import latent_views.sources as src
    store, eid = small_real
    ds = Dataset.open(store, eid)
    finding, members = resolve(ds, store, eid, "set", 6, name="A")
    r = _direct_saved(rt, ds, store, eid, finding, members)
    whole = ablate(rt, ds, store, eid, finding, members, top=5)
    save(store, eid, finding, r)
    monkeypatch.setattr(src, "ABLATION_CHUNK", 2)
    chunked = ablate(rt, ds, store, eid, finding, members, top=5)
    assert chunked["F_clean"] == pytest.approx(whole["F_clean"], rel=1e-2)
    for a, b in zip(whole["components"], chunked["components"]):
        assert a["key"] == b["key"]
        if a["ablation"] is not None:
            assert b["ablation"] is not None
            assert a["ablation"]["effect"] == pytest.approx(b["ablation"]["effect"], abs=2e-2 * abs(whole["F_clean"]))
