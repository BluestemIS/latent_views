"""Per-type statistics behind the anomaly scores: which rows share a statistic, leave-one-prompt-out means, and
robust z-scores.

A token is judged against other occurrences of the same token type, but only occurrences in other holdout units
(whole prompts), so a prompt never sets its own baseline. A type is rare when, with its largest single unit
removed, too few reference occurrences remain (total minus the largest unit's count < MIN_COUNT), or when, with any
one unit removed, too few distinct units remain (distinct units - 1 < MIN_UNITS): occurrences that nearly all sit in
one context have no real spread. A rare type then borrows: it merges with its nearest types by cosine of their
vectors (at least NEIGHBOR_MIN_COS), nearest first, until both worst cases reach their minimum. All merged types are
pooled into one group (union-find, so chains and mutual pairs collapse) whose rows share one key (the smallest type
id in the group); common types a rare type joins share that key too. A rare type with no close neighbour keeps its
own key and is not marked borrowed; its count is whatever it has (possibly 0, which the caller scores as NaN).

Reference rows (`ref`) are the rows allowed to form statistics; every row still gets a key, a count and a units
figure, so a split-half scheme can score one half against the other.

robust_z scales (value - center) by the key's median absolute deviation (times MAD, so it matches a standard
deviation for normal data), floored at a share of the median spread over all keys so a nearly constant key cannot
turn tiny differences into huge scores. All torch code runs on the device of its input.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

MIN_COUNT = 10
MIN_UNITS = 5
NEIGHBOR_MIN_COS = 0.5
SPREAD_FLOOR = 0.1
MAD = 1.4826


@dataclass
class StatKeys:
    key: np.ndarray  # int64 [n]: rows with the same key share statistics
    borrowed: np.ndarray  # bool [n]: the row's type was rare and merged with neighbours
    count: np.ndarray  # int64 [n]: reference rows with the same key outside the row's own unit
    units: np.ndarray  # int64 [n]: distinct units with reference rows of the same key, other than the row's own


def _worst_case(unit_counts: Counter) -> int:
    """Reference rows left when the single largest unit is removed."""
    return sum(unit_counts.values()) - max(unit_counts.values(), default=0)


def _rare(unit_counts: Counter) -> bool:
    units = sum(1 for v in unit_counts.values() if v > 0)
    return _worst_case(unit_counts) < MIN_COUNT or units - 1 < MIN_UNITS


def type_neighbors(type_vecs: dict[int, np.ndarray], min_cos: float = NEIGHBOR_MIN_COS) -> dict[int, list[int]]:
    """Per token type id with non-zero vector, its neighbor type ids with cosine >= min_cos, nearest first.
    Computed with one matrix multiply instead of pairwise Python dot products."""
    ids = []
    rows = []
    for t, v in type_vecs.items():
        a = np.asarray(v, np.float32)
        n = float(np.linalg.norm(a))
        if n > 0:
            ids.append(int(t))
            rows.append(a / n)
    if len(ids) < 2:
        return {}
    M = np.stack(rows)
    sim = M @ M.T
    np.fill_diagonal(sim, -np.inf)
    out: dict[int, list[int]] = {}
    for i, t in enumerate(ids):
        js = np.flatnonzero(sim[i] >= min_cos)
        if len(js):
            order = js[np.argsort(-sim[i, js], kind="stable")]
            out[t] = [ids[int(j)] for j in order]
    return out


def stat_keys(types: np.ndarray, units: np.ndarray, type_vecs: dict[int, np.ndarray],
              ref: np.ndarray | None = None, neighbors: dict[int, list[int]] | None = None) -> StatKeys:
    types = np.asarray(types); units = np.asarray(units)
    ref = np.ones(len(types), bool) if ref is None else np.asarray(ref, bool)
    per_type: dict[int, Counter] = {int(t): Counter() for t in np.unique(types)}
    for t, u in zip(types[ref].tolist(), units[ref].tolist()):
        per_type[t][u] += 1

    if neighbors is None:
        sub_vecs = {t: type_vecs[t] for t in per_type if t in type_vecs}
        neighbors = type_neighbors(sub_vecs)
    parent = {t: t for t in per_type}
    rare_merged: set[int] = set()

    def find(t: int) -> int:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for t, counts in per_type.items():
        if not _rare(counts):
            continue
        cands = [o for o in neighbors.get(t, ()) if o in per_type and o != t]
        merged = Counter(counts)
        used = []
        for o in cands:
            if not _rare(merged):
                break
            merged.update(per_type[o])
            used.append(o)
        if used:
            rare_merged.add(t)
            for o in used:
                ra, rb = find(t), find(o)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

    key = np.array([find(int(t)) for t in types], np.int64)
    borrowed = np.array([int(t) in rare_merged for t in types], bool)
    _, kinv = np.unique(key, return_inverse=True)
    _, uinv = np.unique(units, return_inverse=True)
    nk, nu = int(kinv.max(initial=-1)) + 1, int(uinv.max(initial=-1)) + 1
    per_key = np.bincount(kinv[ref], minlength=nk)
    _, pinv = np.unique(kinv * nu + uinv, return_inverse=True)
    per_pair = np.bincount(pinv[ref], minlength=int(pinv.max(initial=-1)) + 1)
    count = per_key[kinv] - per_pair[pinv]
    pair_key = np.zeros(len(per_pair), np.int64)
    pair_key[pinv] = kinv
    units_per_key = np.bincount(pair_key[per_pair > 0], minlength=nk)
    n_units = units_per_key[kinv] - (per_pair[pinv] > 0)
    return StatKeys(key, borrowed, count.astype(np.int64), n_units.astype(np.int64))


def loo_means(X: torch.Tensor, keys: np.ndarray, units: np.ndarray,
              ref: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Per row, the mean of X over reference rows with the same key and a different unit.

    X is [n, d] or [n]. Returns the means (NaN where there are no such rows) and a bool mask of rows that have some.
    """
    dev = X.device
    _, kinv = np.unique(keys, return_inverse=True)
    _, uinv = np.unique(units, return_inverse=True)
    nk, nu = int(kinv.max(initial=-1)) + 1, int(uinv.max(initial=-1)) + 1
    ref = np.asarray(ref, bool)
    flat = X.reshape(len(X), -1)
    k = torch.from_numpy(kinv).to(dev)
    pair_ids, pinv = np.unique(kinv * nu + uinv, return_inverse=True)  # only (key, unit) pairs that occur
    npair = len(pair_ids)
    p = torch.from_numpy(pinv).to(dev)
    r = torch.from_numpy(np.flatnonzero(ref)).to(dev)
    xr = flat[r]
    key_sum = torch.zeros(nk, flat.shape[1], dtype=flat.dtype, device=dev).index_add_(0, k[r], xr)
    pair_sum = torch.zeros(npair, flat.shape[1], dtype=flat.dtype, device=dev).index_add_(0, p[r], xr)
    ones = torch.ones(len(r), dtype=flat.dtype, device=dev)
    key_n = torch.zeros(nk, dtype=flat.dtype, device=dev).index_add_(0, k[r], ones)
    pair_n = torch.zeros(npair, dtype=flat.dtype, device=dev).index_add_(0, p[r], ones)
    den = key_n[k] - pair_n[p]
    ok = den > 0
    mean = (key_sum[k] - pair_sum[p]) / den.clamp(min=1).unsqueeze(1)
    mean = torch.where(ok.unsqueeze(1), mean, torch.full_like(mean, float("nan")))
    return mean.reshape(X.shape), ok.cpu().numpy()


def _group_median(values: np.ndarray, kinv: np.ndarray, nk: int) -> np.ndarray:
    """Per group, the median of its non-NaN values (NaN for a group with none), from one sort."""
    order = np.lexsort((values, kinv))  # by group, then value; NaN last within a group
    sv = values[order]
    n_all = np.bincount(kinv, minlength=nk)
    n_fin = np.bincount(kinv[~np.isnan(values)], minlength=nk)
    start = np.cumsum(n_all) - n_all
    has = n_fin > 0
    lo = np.where(has, start + (n_fin - 1) // 2, 0)
    hi = np.where(has, start + n_fin // 2, 0)
    med = (sv[lo] + sv[hi]) / 2 if len(sv) else np.empty(nk)
    return np.where(has, med, np.nan)


def robust_z(values: np.ndarray, keys: np.ndarray, center: np.ndarray | None = None,
             floor_scale: float = SPREAD_FLOOR, ref: np.ndarray | None = None) -> np.ndarray:
    """(value - center) / spread per key; center defaults to the key's median, NaN values stay NaN.

    ref (bool mask, default all rows): only these rows set each key's median, spread and the spread floor; every
    row is still scored with them."""
    values = np.asarray(values, float); keys = np.asarray(keys)
    uk, kinv = np.unique(keys, return_inverse=True)
    nk = len(uk)
    ref = np.ones(len(values), bool) if ref is None else np.asarray(ref, bool)
    if center is None:
        center = _group_median(np.where(ref, values, np.nan), kinv, nk)[kinv]
    dev = values - np.asarray(center, float)
    spread = MAD * _group_median(np.where(ref, np.abs(dev), np.nan), kinv, nk)
    floor = floor_scale * np.nanmedian(spread) if np.isfinite(spread).any() else 0.0
    spread = np.maximum(spread, floor)
    s = spread[kinv]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = dev / s
    return np.where(s > 0, z, np.where(np.isnan(dev), np.nan, 0.0))
