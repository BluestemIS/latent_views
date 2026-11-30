"""Similarity between findings: cosines of residual directions (pure numpy)."""
from __future__ import annotations

import numpy as np

RELIABLE = 0.5
OVERLAP = 0.5
TOP_PAIRS = 15


def _direction(h, gen_mean, rows):
    d = h[rows].astype(np.float64).mean(axis=0) - np.asarray(gen_mean, np.float64)
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def reliability(h, gen_mean, members, runs, seed: int = 0):
    members = np.asarray(members)
    member_runs = np.unique(runs[members])
    if len(member_runs) < 2:
        return None
    perm = np.random.default_rng(seed).permutation(member_runs)
    half = len(perm) // 2
    dirs = []
    for part in (perm[:half], perm[half:]):
        rows = members[np.isin(runs[members], part)]
        dirs.append(_direction(h, gen_mean, rows))
    return float(dirs[0] @ dirs[1])


def cosines(U):
    U = np.asarray(U, np.float64)
    C = U @ U.T
    np.fill_diagonal(C, 1.0)
    return C


def containment(members):
    sets = [set(np.asarray(m).tolist()) for m in members]
    n = len(sets)
    out = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i != j:
                s = len(sets[i])
                out[i, j] = len(sets[i] & sets[j]) / min(s, len(sets[j])) if s and sets[j] else 0.0
    return out


def leaf_order(C):
    n = len(C)
    if n <= 2:
        return list(range(n))
    D = 1.0 - np.asarray(C, np.float64)
    clusters = [[i] for i in range(n)]
    while len(clusters) > 1:
        best, bi, bj = None, 0, 1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = D[np.ix_(clusters[i], clusters[j])].mean()
                if best is None or d < best:
                    best, bi, bj = d, i, j
        merged = clusters[bi] + clusters[bj]
        clusters = [c for k, c in enumerate(clusters) if k not in (bi, bj)] + [merged]
    return clusters[0]


def surprising(C, overlap, reliable, top: int = TOP_PAIRS):
    n = len(C)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if not (reliable[i] and reliable[j]):
                continue
            if overlap is not None:
                o = overlap[i][j]
                if not np.isnan(o) and o >= OVERLAP:
                    continue
            pairs.append({"a": i, "b": j, "cos": float(C[i][j])})
    pairs.sort(key=lambda p: -abs(p["cos"]))
    return pairs[:top]
