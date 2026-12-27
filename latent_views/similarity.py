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


def surprising(C, overlap, reliable, top: int = TOP_PAIRS, skip=None):
    """skip: optional boolean [n, n], True for pairs left out for another reason."""
    n = len(C)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if not (reliable[i] and reliable[j]):
                continue
            if skip is not None and skip[i][j]:
                continue
            if overlap is not None:
                o = overlap[i][j]
                if not np.isnan(o) and o >= OVERLAP:
                    continue
            pairs.append({"a": i, "b": j, "cos": float(C[i][j])})
    pairs.sort(key=lambda p: -abs(p["cos"]))
    return pairs[:top]


def findings(ds, store, eid: str, layer: int, variant: str, k: int):
    """The findings of one experiment at one layer: its first set when it has exactly two (otherwise every set), its hand labels and its stable discovery clusters.
    Returns (info dicts, member arrays, U [n, d] unit directions, notes)."""
    import json

    from latent_views.discovery import describe
    from latent_views.sources import FindingError, finding_size, resolve

    name = ds.spec.name
    notes: list[str] = []
    wanted = []  # (kind, name, kwargs, tag)
    set_list = ds.sets[:1] if len(ds.sets) == 2 else ds.sets
    seen_set_names: set[str] = set()
    for s in set_list:
        if s.name in seen_set_names:
            notes.append(f"set '{s.name}' skipped: more than one set shares this name.")
            continue
        seen_set_names.add(s.name)
        wanted.append(("set", s.name, {}, None))
    for lab in ds.labels:
        wanted.append(("label", lab.get("name"), {}, None))
    path = store.cache_dir(eid) / f"discovery-{variant}-k{k}.json"
    layers = None
    if path.exists():
        layers = json.loads(path.read_text())["layers"]
        for c in (layers[layer] if layer < len(layers) else []):
            if c["stable"]:
                wanted.append(("cluster", None, {"variant": variant, "k": k, "cluster": c["id"]}, c.get("tag")))
    else:
        notes.append(f"{name} has no discovery for {variant} k={k}: only its sets and labels are compared.")

    info, members_out, dirs = [], [], []
    runs = ds.tokens.run
    h = ds.layer(layer) if 1 <= layer < ds.n_points else None
    gen_mean = h[np.flatnonzero(ds.generated())].mean(0, dtype=np.float64) if h is not None else None
    for kind, fname, kw, tag in wanted:
        try:
            finding, members = resolve(ds, store, eid, kind, layer, name=fname, layers=layers, **kw)
            u, size = finding_size(ds, store, members, layer, m_all=gen_mean)
        except FindingError as e:
            label = fname if fname is not None else f"{variant} k{k} cluster {kw['cluster']}"
            notes.append(f"{kind} '{label}' skipped: {e}")
            continue
        P = np.asarray(h @ u.astype(h.dtype), np.float64)
        desc = describe(members, ds, P[:, None], np.array([P[members].max()]), k_passages=3, ctx=12)
        info.append({"exp": eid, "kind": kind, "name": finding.name, "variant": finding.variant, "k": finding.k,
                     "cluster": finding.cluster, "size": size, "n_tokens": int(len(members)),
                     "runs": int(len(np.unique(runs[members]))),
                     "reliability": reliability(h, gen_mean, members, runs), "tag": tag,
                     "top_tokens": desc["top_tokens"], "passages": desc["passages"]})
        members_out.append(members)
        dirs.append(u)
    U = np.array(dirs, np.float64).reshape(len(dirs), ds.d_model)
    return info, members_out, U, notes


def hidden_members(ds, layer: int):
    """The generated rows of the second set of a two-set experiment (not a finding, roughly the first's mirror image),
    or None."""
    if len(ds.sets) != 2:
        return None
    return np.flatnonzero((ds.tokens.set == 1) & ds.generated())


def _contained(m, hidden) -> float:
    if hidden is None or not len(m) or not len(hidden):
        return 0.0
    return len(np.intersect1d(m, hidden)) / min(len(m), len(hidden))


def compare(store, a, b, layer: int, variant: str, k: int) -> dict:
    """Findings of A (and B) at a layer, their cosines, within-experiment overlap and the surprising pairs."""
    from latent_views.sources import FindingError

    ds_a, ea = a
    if b is not None and b[0].d_model != ds_a.d_model:
        raise FindingError("The two experiments have different state sizes, so their directions cannot be compared.")
    info, members, notes, owner, dirs, mirror = [], [], [], [], [], []
    for side, (ds, eid) in enumerate([a] + ([b] if b is not None else [])):
        i, m, U, n = findings(ds, store, eid, layer, variant, k)
        info += i
        members += m
        notes += n
        owner += [side] * len(i)
        hid = hidden_members(ds, layer)
        mirror += [_contained(x, hid) for x in m]
        dirs.append(U)
    U = np.concatenate(dirs) if dirs else np.zeros((0, ds_a.d_model))
    C = cosines(U)
    n = len(info)
    O = np.full((n, n), np.nan)
    for side in set(owner):
        idx = [i for i in range(n) if owner[i] == side]
        O[np.ix_(idx, idx)] = containment([members[i] for i in idx])
    reliable = [f["reliability"] is not None and f["reliability"] >= RELIABLE for f in info]
    skip = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            both_sets = info[i]["kind"] == "set" and info[j]["kind"] == "set"
            if owner[i] == owner[j]:
                # a set against a set is the experiment's design; a finding in the hidden mirror set is a set's opposite
                a_set, b_set = info[i]["kind"] == "set", info[j]["kind"] == "set"
                skip[i, j] = both_sets or (a_set and mirror[j] >= OVERLAP) or (b_set and mirror[i] >= OVERLAP)
            else:
                skip[i, j] = both_sets and info[i]["name"] == info[j]["name"]  # same prompts: alike by construction
    pairs = surprising(C, O, reliable, skip=skip)
    overlap = [[None if np.isnan(x) else float(x) for x in row] for row in O]
    return {"layer": layer, "findings": info, "order": leaf_order(C), "cos": C.tolist(), "overlap": overlap,
            "pairs": pairs, "notes": notes}
