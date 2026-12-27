"""Anomaly scores for generated tokens. B: how far a token's state sits from other occurrences of the same token
type (other prompts only), per readout point, as a robust z-score.

Space: analysis.normalize of each readout point. Type statistics: leave-one-holdout-unit-out means over the
reference rows with the same key (see anomaly_stats). Reference rows are generated rows only: prompt templates repeat
the same tokens at the same positions, which would collapse a type's spread. Type vectors for borrowing still come
from all rows at L0. Score: robust z (median centre, MAD spread, floored) of the distance to that mean, with centre,
spread and floor taken from the reference rows of a key only (all generated rows for the full reference, one half's
generated rows for a half), reported for generated rows and clipped to +-Z_CLIP. Column 0 is stored but the peak
takes k >= 1 only (at L0 every occurrence of a type is identical). Three references are computed in one pass over
the layers: all generated rows, and generated rows of each random half of the holdout units (for split-half
agreement).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable, Literal

import numpy as np
import torch

from latent_views import analysis
from latent_views.anomaly_stats import loo_means, robust_z, stat_keys, type_neighbors
from latent_views.dataset import Dataset
from latent_views.store import Store

VERSION = 2
Z_CLIP = 60000.0  # below float16's largest finite value (65504)


def signature(ds: Dataset) -> dict:
    return {"version": VERSION, "sources": ds.sources,
            "n_tokens": [ds.store.meta(s)["n_tokens"] for s in ds.sources]}


def halves(ds: Dataset, seed: int = 0) -> np.ndarray:
    """bool [n_rows]: true for rows whose holdout unit is in half 1 (the first half of a seeded permutation)."""
    units = ds.holdout_of_row()
    n = int(units.max(initial=-1)) + 1
    first = np.zeros(n, bool)
    first[np.random.default_rng(seed).permutation(n)[:n // 2]] = True
    return first[units]


def _type_vecs(ds: Dataset, types: np.ndarray) -> dict[int, np.ndarray]:
    X = torch.from_numpy(analysis.normalize(ds.layer(0)))
    uniq, inv = np.unique(types, return_inverse=True)
    sums = torch.zeros(len(uniq), X.shape[1]).index_add_(0, torch.from_numpy(inv), X)
    cnt = torch.from_numpy(np.bincount(inv, minlength=len(uniq))).float().unsqueeze(1)
    means = (sums / cnt).numpy()
    return {int(t): means[i] for i, t in enumerate(uniq)}


def _peak(z: np.ndarray) -> np.ndarray:
    """max over columns >= 1 (float32), NaN where there is none."""
    z = np.asarray(z, np.float32)[:, 1:]
    out = np.full(len(z), np.nan, np.float32)
    if z.shape[1]:
        ok = ~np.isnan(z).all(1)
        out[ok] = np.nanmax(z[ok], axis=1)
    return out


def score_b(ds: Dataset, progress: Callable[[int, int], None] = lambda d, t: None) -> dict[str, np.ndarray]:
    gen = np.flatnonzero(ds.generated())
    P = ds.n_points
    if len(gen) == 0:
        e32 = np.empty(0, np.float32)
        return {"rows": np.empty(0, np.int64), "z": np.empty((0, P), np.float16), "peak": e32,
                "count": np.empty(0, np.int32), "units": np.empty(0, np.int32), "borrowed": np.empty(0, bool),
                "peak_h1": e32.copy(), "peak_h2": e32.copy()}
    types = ds.tokens.token_id
    units = ds.holdout_of_row()
    h1 = halves(ds)
    g = ds.generated()
    refs = {"all": g, "h1": g & h1, "h2": g & ~h1}
    vecs = _type_vecs(ds, types)
    nbrs = type_neighbors(vecs)
    keys = {n: stat_keys(types, units, vecs, r, neighbors=nbrs) for n, r in refs.items()}
    z = {n: np.full((len(gen), P), np.nan, np.float32) for n in refs}
    for k in range(P):
        Xn = torch.from_numpy(analysis.normalize(ds.layer(k))).to(analysis.DEVICE)
        for n, r in refs.items():
            if n != "all" and k == 0:
                continue
            mean, ok = loo_means(Xn, keys[n].key, units, r)
            dist = torch.linalg.norm(Xn - mean, dim=1).cpu().numpy().astype(np.float64)
            dist[~ok] = np.nan
            z[n][:, k] = np.clip(robust_z(dist, keys[n].key, ref=r)[gen], -Z_CLIP, Z_CLIP)
        del Xn
        progress(k + 1, P)
    full = keys["all"]
    return {"rows": gen.astype(np.int64), "z": z["all"].astype(np.float16), "peak": _peak(z["all"]),
            "count": full.count[gen].astype(np.int32), "units": full.units[gen].astype(np.int32),
            "borrowed": full.borrowed[gen],
            "peak_h1": _peak(z["h1"]), "peak_h2": _peak(z["h2"])}


def _paths(store: Store, eid: str):
    c = store.cache_dir(eid)
    return c / "anomaly-b.npz", c / "anomaly-b.json"


def save_b(store: Store, eid: str, arrays: dict[str, np.ndarray], ds: Dataset) -> None:
    npz, js = _paths(store, eid)
    npz.parent.mkdir(parents=True, exist_ok=True)
    analysis._write_atomic(npz, lambda f: np.savez(f, **arrays))
    meta = {"signature": signature(ds), "created": datetime.now(timezone.utc).isoformat()}
    analysis._write_atomic(js, lambda f: f.write(json.dumps(meta).encode()))


def load_b(store: Store, eid: str, ds: Dataset) -> tuple[Literal["ok", "missing", "stale"], dict | None]:
    npz, js = _paths(store, eid)
    if not (npz.exists() and js.exists()):
        return "missing", None
    try:
        if json.loads(js.read_text())["signature"] != signature(ds):
            return "stale", None
        with np.load(npz, allow_pickle=False) as z:
            return "ok", {k: z[k] for k in z.files}
    except (ValueError, KeyError, OSError):
        return "stale", None
