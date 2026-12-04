import time

import numpy as np
import pytest
import torch

from latent_views import depth_profile
from latent_views.capture import capture_experiment, d_model, n_points
from latent_views.dataset import Dataset
from latent_views.depth_profile import Lens, settle_and_flips
from latent_views.store import ExperimentSpec, SetSpec, Store

pytestmark = pytest.mark.gpu


def _decided_at(final_rank):
    """llm_tools logit_lens.lens.decided_at, [P, T] -> [T]."""
    L1, T = final_rank.shape
    out = np.full(T, L1 - 1)
    for l in range(L1 - 1, -1, -1):
        out = np.where((final_rank[l:] == 0).all(0), l, out)
    return out


def _hidden(rt, ids):
    hs, hooks = [], []
    hooks.append(rt.model.model.embed_tokens.register_forward_hook(lambda m, a, o: hs.append(o[0])))
    for layer in rt.layers:
        hooks.append(layer.register_forward_hook(
            lambda m, a, o: hs.append((o[0] if isinstance(o, tuple) else o)[0])))
    try:
        with torch.no_grad():
            out = rt.model(input_ids=torch.tensor([ids], device=rt.dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(hs), out.logits[0].float()


def test_plain_lens_settle_matches_decided_at_and_model_logits(rt):
    ids = rt.encode("The capital of France is Paris, and the capital of Italy is")
    hs, model_logits = _hidden(rt, ids)
    P, T = hs.shape[0], hs.shape[1]
    lens = Lens("logit", rt)
    assert lens.logits(hs[-1], P - 1).shape[-1] == model_logits.shape[-1]
    assert (lens.logits(hs[-1], P - 1) - model_logits).abs().max().item() < 0.2
    lg = [lens.logits(hs[k], k) for k in range(P)]
    final = lg[-1].argmax(-1)
    top1 = torch.stack([x.argmax(-1) for x in lg], 1).cpu().numpy()          # [T, P]
    rank = torch.stack([(x > x.gather(1, final[:, None])).sum(-1) for x in lg], 1).cpu().numpy()
    s, f = settle_and_flips(top1, rank)
    np.testing.assert_array_equal(s, _decided_at(rank.T))
    assert (f >= 0).all()


def test_score_c_end_to_end(rt, tmp_path):
    store = Store(tmp_path)
    spec = ExperimentSpec("tiny", "behavior", rt.name, [SetSpec("s", "#000", ["Name three colors.", "Say hi."])],
                          samples=2, max_new_tokens=8, temperature=0.0)
    eid = store.create(spec, n_points(rt), d_model(rt))
    capture_experiment(rt, store, eid)
    store.set_status(eid, "done")
    ds = Dataset.open(store, eid)
    lens = Lens.load(rt)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.time()
    a = depth_profile.score_c(rt, ds, lens, batch=64)
    torch.cuda.synchronize()
    print(f"score_c: {time.time() - t0:.2f}s, lens={lens.kind}, peak above baseline "
          f"{(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB, n={len(a['rows'])}")
    n = int((~ds.tokens.is_prompt).sum())
    assert len(a["rows"]) == n and a["top1"].shape == (n, n_points(rt))
    assert (a["settle"] >= 0).all() and (a["settle"] < n_points(rt)).all()
    depth_profile.save_c(store, eid, a, ds, rt, lens)
    status, got = depth_profile.load_c(store, eid, ds, rt)
    assert status == "ok" and got["lens"] == lens.kind
