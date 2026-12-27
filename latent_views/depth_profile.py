"""C scores: how unusual a token's path through depth is.

Generated token j is described by the states at position j - 1 (the decision that produced it; the first generated
token uses the last prompt token's). Per readout point: step ||h_{k+1} - h_k|| / ||h_k|| (raw space), norm, and the
lens readout (top-1, its probability, rank of the final top-1, entropy). Per token: settle layer (decided_at's
definition), flips (changes of top-1 up to settling), and the max of the norm z over points k >= 1 and of the step z
over steps from point 1 on (point 0 is the embedding, where a type's norm is fixed: B leaves it out too). Every z is
scored against the same token type (stat_keys on the deciding rows' types, other prompts only, loo_means centre,
robust_z spread); the score is the largest of the four. References are the deciding rows whose own token is
generated: the first generated token's deciding row is a prompt row, scored but not a reference. The arrays carry the
deciding rows' count, units and borrowed (see anomaly_stats). z values and norms are clipped to +-Z_CLIP.

The lens reader mirrors logit_lens.lens (Translators.forward, Lens._read_tuned, final_logits) so latent_views needs
only llm_common. Points are read one at a time, last first (its top-1 is the "final top-1"), keeping only the
previous point's deciding-row states.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Callable, Literal

import numpy as np
import torch

from llm_common.nodes import CACHE

from latent_views import analysis
from latent_views.anomaly import Z_CLIP, _type_vecs
from latent_views.anomaly_stats import loo_means, robust_z, stat_keys
from latent_views.dataset import Dataset
from latent_views.store import Store

VERSION = 2
DRIVERS = ("settle", "flips", "step", "norm")


def lens_path(rt) -> str:
    return os.path.join(CACHE, rt.name.replace("/", "--"), "tuned-lens.pt")


def _final_logits(rt, h: torch.Tensor) -> torch.Tensor:
    """[N, D] -> [N, V] float32 logits through the final RMSNorm and unembedding (as logit_lens.lens.final_logits)."""
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + rt.final_eps()) * rt.final_gain()
    if hasattr(rt, "unembed"):
        U = rt.unembed()
        return (x.to(U.dtype) @ U.T).float()
    return rt.vocab_scores(x)


class _Translators(torch.nn.Module):
    """One affine residual correction per readout point except the last."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(n, d, d))
        self.bias = torch.nn.Parameter(torch.zeros(n, d))

    def forward(self, h: torch.Tensor, l: int) -> torch.Tensor:
        if l >= self.weight.shape[0]:
            return h
        w, b = self.weight[l], self.bias[l]
        return h + (h.to(w.dtype) @ w.T + b).to(h.dtype)


class Lens:
    """Readout of hidden states as logits; kind is "logit" or "tuned"."""

    def __init__(self, kind: Literal["logit", "tuned"], rt=None, translators: _Translators | None = None):
        self.kind, self.rt, self.tr = kind, rt, translators

    @staticmethod
    def load(rt) -> "Lens":
        """Tuned when the lens file exists, else the plain logit lens."""
        path = lens_path(rt)
        if not os.path.exists(path):
            return Lens("logit", rt)
        state = torch.load(path, map_location=rt.dev)
        n, d, _ = state["weight"].shape
        tr = _Translators(n, d).to(rt.dev)
        tr.load_state_dict({"weight": state["weight"].float(), "bias": state["bias"].float()})
        tr.requires_grad_(False)
        return Lens("tuned", rt, tr)

    def logits(self, h: torch.Tensor, k: int) -> torch.Tensor:
        """[N, D] hidden states at readout point k -> [N, V] float32 logits."""
        if self.kind == "tuned":
            h = self.tr(h.float(), k)
        return _final_logits(self.rt, h)


def deciding_rows(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """(generated rows, for each the row of the same run at pos - 1)."""
    t = ds.tokens
    rows = np.flatnonzero(ds.generated())
    key = t.run.astype(np.int64) * (int(t.pos.max(initial=0)) + 2) + t.pos
    order = np.argsort(key)
    want = t.run[rows].astype(np.int64) * (int(t.pos.max(initial=0)) + 2) + t.pos[rows] - 1
    at = np.searchsorted(key[order], want)
    at = np.minimum(at, len(key) - 1)
    dec = order[at]
    if len(rows) and not (key[dec] == want).all():
        raise ValueError("a generated token has no row at the previous position of its run")
    return rows.astype(np.int64), dec.astype(np.int64)


def settle_and_flips(top1: np.ndarray, final_rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """top1, final_rank: [n, P]. settle: first point from which final_rank == 0 through the last point (P - 1 when
    the last point is not rank 0). flips: changes of top1 over points 0..settle."""
    top1 = np.asarray(top1); P = top1.shape[1]
    tail = np.logical_and.accumulate((np.asarray(final_rank) == 0)[:, ::-1], axis=1)
    settle = np.minimum(P - tail.sum(1), P - 1)
    changed = top1[:, 1:] != top1[:, :-1]
    upto = np.arange(1, P)[None, :] <= settle[:, None]
    flips = (changed & upto).sum(1)
    return settle.astype(np.int16), flips.astype(np.int16)


def _readout(lens: Lens, h: torch.Tensor, k: int, final: torch.Tensor | None):
    """top1, top1 probability, entropy, rank of `final` (or None) for a [N, D] block."""
    lg = lens.logits(h, k)
    top, top1 = lg.max(-1)
    lse = torch.logsumexp(lg, -1)
    rank = None if final is None else (lg > lg.gather(1, final[:, None])).sum(-1)
    lg.sub_(lse[:, None])
    p = lg.exp()
    ent = -(p * lg).nan_to_num().sum(-1)
    return top1, (top - lse).exp(), ent, rank


def _z(values: np.ndarray, keys: np.ndarray, units: np.ndarray, ref: np.ndarray) -> np.ndarray:
    v = np.asarray(values, np.float64).copy()
    v[~np.isfinite(v)] = np.nan
    r = ref & np.isfinite(v)
    centre, _ = loo_means(torch.from_numpy(np.where(r, v, 0.0)), keys, units, r)
    return np.clip(robust_z(v, keys, center=centre.numpy(), ref=r), -Z_CLIP, Z_CLIP)


def _nanmax(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.maximum(a, b)))


def score_c(rt, ds: Dataset, lens: Lens, progress: Callable[[int, int], None] = lambda d, t: None,
            batch: int = 256) -> dict[str, np.ndarray]:
    rows, dec = deciding_rows(ds)
    n, P = len(rows), ds.n_points
    out = {"rows": rows, "deciding": dec,
           "top1": np.zeros((n, P), np.int32), "top1_p": np.zeros((n, P), np.float16),
           "entropy": np.zeros((n, P), np.float16), "norm": np.zeros((n, P), np.float16),
           "step": np.zeros((n, max(P - 1, 0)), np.float16)}
    if n == 0:
        out.update(settle=np.empty(0, np.int16), flips=np.empty(0, np.int16),
                   z_settle=np.empty(0, np.float32), z_flips=np.empty(0, np.float32),
                   z_step=np.empty(0, np.float32), z_norm=np.empty(0, np.float32),
                   score=np.empty(0, np.float32), driver=np.empty(0, np.int8), sampled_not_top=np.empty(0, bool),
                   count=np.empty(0, np.int32), units=np.empty(0, np.int32), borrowed=np.empty(0, bool))
        return out
    types = ds.tokens.token_id[dec]
    units = ds.holdout_of_row()[dec]
    ref = ds.generated()[dec]
    sk = stat_keys(types, units, _type_vecs(ds, ds.tokens.token_id), ref)
    keys = sk.key
    final_rank = np.zeros((n, P), np.int32)
    z_step = np.full(n, np.nan); z_norm = np.full(n, np.nan)
    prev = None
    with rt.lock, torch.no_grad():
        for done, k in enumerate(range(P - 1, -1, -1)):
            cur = ds.layer(k)[dec]
            ds._cache = None  # don't hold the full layer matrix alongside prev and cur
            nrm = np.linalg.norm(cur, axis=1).astype(np.float64)
            out["norm"][:, k] = np.clip(nrm, -Z_CLIP, Z_CLIP)
            if k >= 1:
                z_norm = _nanmax(z_norm, _z(nrm, keys, units, ref))
            if prev is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    st = np.linalg.norm(prev - cur, axis=1) / nrm
                out["step"][:, k] = st
                if k >= 1:   # step k is point k -> k + 1
                    z_step = _nanmax(z_step, _z(st, keys, units, ref))
            prev = cur
            top1_parts, p_parts, ent_parts, rank_parts = [], [], [], []
            final_all = None
            if k < P - 1:
                final_all = torch.from_numpy(out["top1"][:, P - 1].astype(np.int64)).to(rt.dev)
            for i in range(0, n, batch):
                h = torch.from_numpy(cur[i:i + batch]).to(rt.dev)
                final = None if final_all is None else final_all[i:i + batch]
                top1, p, ent, rank = _readout(lens, h, k, final)
                top1_parts.append(top1)
                p_parts.append(p)
                ent_parts.append(ent)
                if rank is not None:
                    rank_parts.append(rank)
            out["top1"][:, k] = torch.cat(top1_parts).cpu().numpy()
            out["top1_p"][:, k] = torch.cat(p_parts).cpu().numpy()
            out["entropy"][:, k] = torch.cat(ent_parts).cpu().numpy()
            if rank_parts:
                final_rank[:, k] = torch.cat(rank_parts).cpu().numpy()
            progress(done + 1, P)
    settle, flips = settle_and_flips(out["top1"], final_rank)
    z_settle = _z(settle, keys, units, ref)
    z_flips = _z(flips, keys, units, ref)
    zs = np.stack([z_settle, z_flips, z_step, z_norm], 1)
    allnan = np.isnan(zs).all(1)
    filled = np.where(np.isnan(zs), -np.inf, zs)
    score = np.where(allnan, np.nan, filled.max(1)).astype(np.float32)
    out.update(settle=settle, flips=flips, z_settle=z_settle.astype(np.float32), z_flips=z_flips.astype(np.float32),
               z_step=z_step.astype(np.float32), z_norm=z_norm.astype(np.float32), score=score,
               driver=np.where(allnan, -1, filled.argmax(1)).astype(np.int8),
               sampled_not_top=ds.tokens.token_id[rows] != out["top1"][:, -1],
               count=sk.count.astype(np.int32), units=sk.units.astype(np.int32), borrowed=sk.borrowed)
    return out


def _lens_mtime(rt) -> float | None:
    try:
        return os.path.getmtime(lens_path(rt))
    except OSError:
        return None


def signature(ds: Dataset, rt, lens: Lens) -> dict:
    return {"version": VERSION, "sources": ds.sources,
            "n_tokens": [ds.store.meta(s)["n_tokens"] for s in ds.sources],
            "model": rt.name, "lens": lens.kind, "lens_mtime": _lens_mtime(rt)}


def _paths(store: Store, eid: str):
    c = store.cache_dir(eid)
    return c / "anomaly-c.npz", c / "anomaly-c.json"


def save_c(store: Store, eid: str, arrays: dict[str, np.ndarray], ds: Dataset, rt, lens: Lens) -> None:
    npz, js = _paths(store, eid)
    npz.parent.mkdir(parents=True, exist_ok=True)
    analysis._write_atomic(npz, lambda f: np.savez(f, **arrays))
    meta = {"signature": signature(ds, rt, lens), "lens": lens.kind,
            "created": datetime.now(timezone.utc).isoformat()}
    analysis._write_atomic(js, lambda f: f.write(json.dumps(meta).encode()))


def load_c(store: Store, eid: str, ds: Dataset, rt=None) -> tuple[Literal["ok", "missing", "stale"], dict | None]:
    """The arrays plus "lens" ("tuned" | "logit"). With rt, also stale when the model or the lens file changed; an
    unreadable cache counts as missing or stale, never an error."""
    npz, js = _paths(store, eid)
    if not (npz.exists() and js.exists()):
        return "missing", None
    try:
        meta = json.loads(js.read_text())
        sig = meta["signature"]
        now = {"version": VERSION, "sources": ds.sources,
               "n_tokens": [ds.store.meta(s)["n_tokens"] for s in ds.sources]}
        if {k: sig.get(k) for k in now} != now:
            return "stale", None
        if rt is not None:
            kind = "tuned" if _lens_mtime(rt) is not None else "logit"
            if (sig.get("model"), sig.get("lens"), sig.get("lens_mtime")) != (rt.name, kind, _lens_mtime(rt)):
                return "stale", None
        with np.load(npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["lens"] = meta["lens"]
        return "ok", arrays
    except Exception:
        return "stale", None
