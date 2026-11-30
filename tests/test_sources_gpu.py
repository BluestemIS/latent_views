"""Direct contribution on a small real experiment: the shares of the embedding and every earlier head and MLP add up to
the finding's size F."""
import numpy as np
import pytest
import torch

from latent_views.capture import capture_experiment, n_points
from latent_views.dataset import Dataset
from latent_views.sources import (_head_vectors, _project, component_means, direct, finding_size, means_path,
                                  resolve, run_ids, sample_rows)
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
    assert not r["sampled"]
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
