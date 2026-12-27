"""Discovery: k-means clusters of the stored states at every readout point, kept as findings only when they are
stable, followed through depth, tagged (word class, topic, mode or mixed), and described.

Pipeline per readout point (generated rows only): smooth (variant "smooth": each token becomes the mean of the up-to-8
tokens of its run ending at it), normalize (analysis.normalize: subtract the column mean, unit rows), reduce (PCA to
64 dims), then for every k the stability check, and for stable clusters where its tokens come from (spread over prompts, stretch, sets: the tag),
a description (over-represented tokens, nearest passages) and the nearest atlas groups.

Stability (spec): the reference clustering is kmeans(seed=0). It is rerun with seeds 1..5 on all rows, and with seed 0
on each of two halves of the runs (split at random with seed 0). A reference cluster is matched in a rerun by its best
Jaccard overlap with any cluster there (in a half, computed on that half's rows only). It is stable when that overlap
is >= 0.5 in at least 4 of the 5 full reruns and in both halves; its stability is the mean of the 5 full-rerun
overlaps. A cluster that lives in the runs of one half only cannot match in the other half and is never stable: one
run's quirk is not a finding.

Nearest atlas groups: each atlas set's center at the same readout point is the mean of that atlas experiment's
generated rows after normalize, and the cluster's center is the mean of its members after normalize (before reduce),
in the full space. normalize centers each experiment by its own column mean, so the two are compared after each was
centered on its own data: distances say which atlas groups point the same way from their experiment's mean, not
where they sit in raw activation space. With variant "smooth" the cluster center is in the smoothed space and the
atlas centers are not smoothed.

k-means runs on the GPU when there is one (analysis.DEVICE).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import torch

from latent_views.analysis import DEVICE, _write_atomic, normalize
from latent_views.dataset import Dataset
from latent_views.store import Store

__all__ = ["Cluster", "normalize", "smooth", "reduce", "kmeans", "overlap", "stable_clusters", "depth_flow", "spread",
           "retag", "describe", "nearest_atlas", "discover"]

THRESHOLD = 0.5
LINK = 0.5  # depth flow: |a & b| / min(|a|, |b|) needed for a link
REDUCE_DIM = 64


@dataclass
class Cluster:
    id: int
    members: np.ndarray  # row indices (into the clustered rows; in discover, token row indices)
    stability: float
    stable: bool


def smooth(X: np.ndarray, runs: np.ndarray, pos: np.ndarray, window: int = 8) -> np.ndarray:
    """Each row replaced by the mean of the up-to-`window` rows of the same run ending at it (rows ordered by pos
    within a run; the input rows may be in any order, the output keeps it)."""
    X = np.asarray(X, np.float32)
    n = len(X)
    if n == 0:
        return X.copy()
    order = np.lexsort((np.asarray(pos), np.asarray(runs)))
    r = np.asarray(runs)[order]
    start = np.searchsorted(r, r, "left")  # first row of each row's run, in sorted order
    back = torch.from_numpy(np.arange(n) - start).to(DEVICE)  # rows of the same run before each row
    Xs = torch.from_numpy(X[order]).to(DEVICE)
    acc = Xs.clone()
    for j in range(1, window):
        ok = (back[j:] >= j).to(Xs.dtype)[:, None]
        acc[j:] += Xs[:-j] * ok
    acc /= (torch.clamp(back, max=window - 1) + 1).to(Xs.dtype)[:, None]
    out = np.empty_like(X)
    out[order] = acc.cpu().numpy()
    return out


def reduce(X: np.ndarray, dim: int = REDUCE_DIM) -> np.ndarray:
    """X centered and projected on its top min(dim, d, n - 1) principal components (float32 [n, m], components in
    order of variance). Computed with torch (GPU when there is one): the covariance in float32, its eigenvectors in
    float64."""
    X = np.asarray(X, np.float32)
    n, d = X.shape
    m = max(0, min(dim, d, n - 1))
    if m == 0:
        return np.zeros((n, 0), np.float32)
    Xt = torch.from_numpy(X).to(DEVICE)
    Xt = Xt - Xt.mean(0)
    if n > d:
        _, V = torch.linalg.eigh((Xt.T @ Xt).double())
        V = V[:, -m:].flip(1).float()
    else:  # few rows: the top right singular vectors
        V = torch.linalg.svd(Xt.double(), full_matrices=False)[2][:m].T.float()
    return (Xt @ V).cpu().numpy()


def _kmeans(X: torch.Tensor, k: int, seed: int, iters: int = 50) -> torch.Tensor:
    """Labels [n] (int64 tensor on X's device): Lloyd's k-means with greedy k-means++ init (seeded numpy choices;
    each new center is the best of 2 + log k candidates sampled by k-means++, which avoids most bad starts). A cluster
    that empties keeps its center. Stops early when no label changes."""
    n = X.shape[0]
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    sq = (X * X).sum(1)

    def dist(C):  # squared distances [n, len(C)]
        return (sq[:, None] - 2 * X @ C.T + (C * C).sum(1)[None]).clamp_min(0)

    trials = 2 + int(math.log(k))  # greedy k-means++ (as scikit-learn): keep the best of a few sampled candidates
    idx = [int(rng.integers(n))]
    dmin = dist(X[idx])[:, 0]
    gen_t = torch.Generator(device=X.device).manual_seed(seed) if X.is_cuda else None
    for _ in range(1, k):
        if gen_t is not None:
            s = dmin.sum()
            if s > 0:
                cand_t = torch.multinomial(dmin.double(), trials, replacement=True, generator=gen_t)
            else:
                cand_t = torch.from_numpy(rng.integers(n, size=trials)).to(X.device)
        else:
            p = dmin.double().numpy()
            s = p.sum()
            cand = rng.choice(n, trials, p=p / s) if s > 0 else rng.integers(n, size=trials)
            cand_t = torch.from_numpy(cand)
        D = torch.minimum(dmin[:, None], dist(X[cand_t]))
        best = int(D.sum(0).argmin())
        idx.append(int(cand_t[best]))
        dmin = D[:, best]
    C = X[idx].clone()
    lab = prev = None
    for _ in range(iters):
        lab = dist(C).argmin(1)
        if prev is not None and torch.equal(lab, prev):
            break
        prev = lab
        sums = torch.zeros_like(C).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k)
        full = cnt > 0
        C[full] = sums[full] / cnt[full, None].to(X.dtype)
    return lab


def kmeans(X: np.ndarray, k: int, seed: int, iters: int = 50) -> np.ndarray:
    """Cluster labels [n] (int64) of k-means with greedy k-means++ init (see _kmeans), run with torch (GPU when there
    is one)."""
    X = np.asarray(X, np.float32)
    if len(X) == 0:
        return np.zeros(0, np.int64)
    return _kmeans(torch.from_numpy(X).to(DEVICE), k, seed, iters).cpu().numpy()


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard overlap |a & b| / |a | b| of two boolean masks (0 when both are empty)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 0.0


def _best_overlap(ref: np.ndarray, other: np.ndarray, n_ref: int) -> np.ndarray:
    """Per reference label 0..n_ref-1: the best Jaccard overlap with any `other` label, over the rows given (labels
    with no rows here score 0)."""
    n_other = int(other.max()) + 1 if len(other) else 1
    C = np.bincount(ref * n_other + other, minlength=n_ref * n_other).reshape(n_ref, n_other)
    union = C.sum(1)[:, None] + C.sum(0)[None] - C
    J = np.divide(C, union, out=np.zeros(C.shape), where=union > 0)
    return J.max(1)


def stable_clusters(X: np.ndarray, k: int, runs: np.ndarray, seeds: int = 5,
                    threshold: float = THRESHOLD) -> list[Cluster]:
    """The non-empty clusters of kmeans(X, k, seed=0), largest first (ids 0, 1, ...), each with its stability (mean
    best overlap over `seeds` reruns) and whether it is stable (overlap >= threshold in at least 4 of 5 reruns, that
    is ceil(0.8 * seeds), and in both halves of the runs). See the module docstring."""
    X = np.asarray(X, np.float32)
    runs = np.asarray(runs)
    if len(X) == 0:
        return []
    Xt = torch.from_numpy(X).to(DEVICE)
    ref = _kmeans(Xt, k, 0).cpu().numpy()
    labels, ref = np.unique(ref, return_inverse=True)  # drop empty clusters: labels 0..m-1
    m = len(labels)
    full = np.stack([_best_overlap(ref, _kmeans(Xt, k, s).cpu().numpy(), m) for s in range(1, seeds + 1)])
    ids = np.unique(runs)
    perm = np.random.default_rng(0).permutation(ids)
    halves = []
    for h in (perm[:len(ids) // 2], perm[len(ids) // 2:]):
        rows = np.flatnonzero(np.isin(runs, h))
        if len(rows) == 0:
            halves.append(np.zeros(m))
            continue
        lab = _kmeans(Xt[torch.from_numpy(rows).to(DEVICE)], k, 0).cpu().numpy()
        halves.append(_best_overlap(ref[rows], lab, m))
    need = math.ceil(0.8 * seeds)
    stable = ((full >= threshold).sum(0) >= need) & (np.stack(halves) >= threshold).all(0)
    stability = full.mean(0)
    sizes = np.bincount(ref, minlength=m)
    order = np.argsort(-sizes, kind="stable")
    return [Cluster(i, np.flatnonzero(ref == j), float(stability[j]), bool(stable[j])) for i, j in enumerate(order)]


def depth_flow(layers: list[list[Cluster]]) -> list[dict]:
    """Links between stable clusters of neighboring layers: {"layer": l, "from": a.id, "to": b.id, "share": |a & b| /
    |a|} for a at layer l and b at l + 1 with |a & b| / min(|a|, |b|) >= 0.5. A layer's clusters are disjoint (one
    clustering)."""
    links = []
    for l in range(len(layers) - 1):
        A = [c for c in layers[l] if c.stable]
        B = [c for c in layers[l + 1] if c.stable]
        if not A or not B:
            continue
        size = max(int(c.members.max()) + 1 for c in A + B if len(c.members))
        lab = np.full(size, -1, np.int64)
        for j, b in enumerate(B):
            lab[b.members] = j
        for a in A:
            hit = lab[a.members]
            cnt = np.bincount(hit[hit >= 0], minlength=len(B))
            for j, b in enumerate(B):
                c = int(cnt[j])
                if c and c / min(len(a.members), len(b.members)) >= LINK:
                    links.append({"layer": l, "from": a.id, "to": b.id, "share": c / len(a.members)})
    return links


# the tag rule (see README "Reading the discovery tab"); calibrated on the full discovery starter on Qwen3.5-2B
WORD_STRETCH = 1.5   # word class: typical stretch under this many tokens ...
WORD_SPREAD = 0.35   # ... and spread over prompts at least this
TOPIC_SPREAD = 0.35  # topic: spread under this ...
TOPIC_SETS = 2.5     # ... and fewer effective sets than this
MODE_SETS = 2.5      # mode: at least this many effective sets ...
MODE_STRETCH = 2.0   # ... and a typical stretch of at least this many tokens


def _effective(labels: np.ndarray) -> float:
    """exp(entropy) of the label distribution: the effective number of distinct labels (1 for one label)."""
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def spread(members: np.ndarray, prompt_group: np.ndarray, runs: np.ndarray, pos: np.ndarray, set_ids: np.ndarray,
           base: np.ndarray | None = None) -> dict:
    """Where a cluster's tokens come from, as three numbers and a tag. All arrays are per row; members (and base,
    the rows that make up the dataset, default all) index into them.

    - spread: the effective number of prompts among the members, divided by the effective number of prompts among
      the base rows (1 = spread like the data, small = a few prompts).
    - stretch: members per run of consecutive positions in one run (1 = scattered single tokens).
    - sets: the effective number of sets among the members.
    - tag: "word class" (stretch < WORD_STRETCH and spread >= WORD_SPREAD), else "topic" (spread < TOPIC_SPREAD and
      sets < TOPIC_SETS), else "mode" (sets >= MODE_SETS and stretch >= MODE_STRETCH), else "mixed". A single-set
      experiment can never show a mode."""
    m = np.sort(np.asarray(members, np.int64))
    prompt_group, runs, pos, set_ids = map(np.asarray, (prompt_group, runs, pos, set_ids))
    b = np.arange(len(prompt_group)) if base is None else np.asarray(base, np.int64)
    spread_ = min(1.0, _effective(prompt_group[m]) / _effective(prompt_group[b])) if len(m) else 0.0
    if len(m):
        o = m[np.lexsort((pos[m], runs[m]))]
        breaks = (np.diff(runs[o]) != 0) | (np.diff(pos[o]) != 1)
        stretch = len(o) / (int(breaks.sum()) + 1)
    else:
        stretch = 0.0
    sets = _effective(set_ids[m]) if len(m) else 0.0
    if stretch < WORD_STRETCH and spread_ >= WORD_SPREAD:
        tag = "word class"
    elif spread_ < TOPIC_SPREAD and sets < TOPIC_SETS:
        tag = "topic"
    elif sets >= MODE_SETS and stretch >= MODE_STRETCH:
        tag = "mode"
    else:
        tag = "mixed"
    return {"spread": float(spread_), "stretch": float(stretch), "sets": float(sets),
            "n_prompts": int(len(np.unique(prompt_group[m]))), "tag": tag}


def _spread_fields(s: dict) -> dict:
    """spread()'s result as cluster-document fields."""
    return {"spread": s["spread"], "stretch": s["stretch"], "n_sets": s["sets"], "n_prompts": s["n_prompts"],
            "tag": s["tag"]}


def retag(doc: dict, ds: Dataset) -> bool:
    """Bring a discovery document written before the word-class/topic/mode rule up to date in place: recompute
    spread, stretch, n_sets, n_prompts and tag of every stable cluster from its members (which must still be in the
    document). Returns True when anything changed."""
    stale = [c for layer in doc["layers"] for c in layer if c["stable"] and "stretch" not in c]
    if not stale:
        return False
    t = ds.tokens
    groups, base = ds.group_of_row(), np.flatnonzero(ds.generated())
    for c in stale:
        c.pop("entropy", None)
        c.update(_spread_fields(spread(np.asarray(c["members"], np.int64), groups, t.run, t.pos, t.set, base=base)))
    return True


def describe(members: np.ndarray, ds: Dataset, X: np.ndarray, center: np.ndarray, k_passages: int = 8,
             ctx: int = 12, _run_rows: dict[int, np.ndarray] | None = None) -> dict:
    """{"top_tokens": [[text, lift, count]], "passages": [...]} for a cluster of token rows.

    top_tokens: 15 tokens occurring at least 3 times in the cluster, with their lift (frequency among the members /
    frequency among all generated rows) and count. They are ranked by a smoothed lift, which counts one more
    occurrence of every seen token outside the cluster: (n_in / n_members) / ((n_all + 1) / (n_rows + n_distinct)).
    Raw lift saturates (every token seen only in the cluster has the largest possible lift, whether it occurs 3 times
    or 300); the smoothed one ranks those by how often they occur. Ties go to the more frequent. passages: the
    k_passages members nearest `center` in X (X is indexed by token row; only the members' rows are read), each
    {"run", "pos", "at", "tokens", "hit"}: the tokens of its run from ctx before to ctx after it (prompt tokens
    included), "at" the member's index in that list and "hit" whether each token is in the cluster."""
    t = ds.tokens
    members = np.asarray(members, np.int64)
    if len(members) == 0:
        return {"top_tokens": [], "passages": []}
    inside = np.zeros(len(t), bool)
    inside[members] = True
    base = ds.generated() | inside
    tid = t.token_id.astype(np.int64)
    V = int(tid.max()) + 1
    n_in = np.bincount(tid[members], minlength=V)
    n_all = np.bincount(tid[base], minlength=V)
    cand = np.flatnonzero(n_in >= 3)
    n_rows, n_distinct = int(base.sum()), int((n_all > 0).sum())
    lift = (n_in[cand] / len(members)) / (n_all[cand] / n_rows)
    smoothed = (n_in[cand] / len(members)) / ((n_all[cand] + 1) / (n_rows + n_distinct))
    order = np.lexsort((cand, -n_in[cand], -smoothed))[:15]
    first = dict(zip(*np.unique(tid[members], return_index=True)))
    top = [[t.text[members[first[cand[i]]]], float(lift[i]), int(n_in[cand[i]])] for i in order]

    d = np.linalg.norm(np.asarray(X[members], np.float64) - np.asarray(center, np.float64), axis=1)
    passages = []
    if _run_rows is None:
        _run_rows = {}
    for r in members[np.argsort(d, kind="stable")[:k_passages]]:
        run_id = int(t.run[r])
        rows = _run_rows.get(run_id)
        if rows is None:
            rows = np.flatnonzero(t.run == run_id)
            rows = rows[np.argsort(t.pos[rows], kind="stable")]
            _run_rows[run_id] = rows
        i = int(np.searchsorted(t.pos[rows], t.pos[r]))
        while i < len(rows) and rows[i] != r:
            i += 1
        lo = max(0, i - ctx)
        win = rows[lo:i + ctx + 1]
        passages.append({"run": run_id, "pos": int(t.pos[r]), "at": i - lo,
                         "tokens": [t.text[j] for j in win], "hit": inside[win].tolist()})
    return {"top_tokens": top, "passages": passages}


def nearest_atlas(center_full: np.ndarray, atlas: dict[str, np.ndarray]) -> list[list]:
    """[[atlas group, distance]] for the 3 atlas group centers nearest center_full (Euclidean, in the normalized full
    space; see the module docstring)."""
    if not atlas:
        return []
    names = list(atlas)
    D = np.linalg.norm(np.stack([np.asarray(atlas[n], np.float64) for n in names])
                       - np.asarray(center_full, np.float64), axis=1)
    return [[names[i], float(D[i])] for i in np.argsort(D, kind="stable")[:3]]


def _atlas_dataset(ds: Dataset, store: Store, eid: str, atlas_eid: str | None) -> Dataset | None:
    """The atlas to compare with: atlas_eid, or by default the newest done atlas experiment on the same model other
    than eid itself (None when there is none, or when its readout points do not match ds)."""
    explicit = atlas_eid is not None
    if not explicit:
        cands = [e for e in store.list(include_bytes=False) if e["type"] == "atlas" and e["status"] == "done"
                 and e["model"] == ds.spec.model and e["id"] != eid]
        if not cands:
            return None
        atlas_eid = max(cands, key=lambda e: (e["created"] or "", e["id"]))["id"]
    atlas = Dataset.open(store, atlas_eid)
    if (atlas.n_points, atlas.d_model) != (ds.n_points, ds.d_model):
        if explicit:
            raise ValueError(f"Atlas '{atlas_eid}' has {atlas.n_points} points of size {atlas.d_model}, not "
                             f"{ds.n_points} of size {ds.d_model}.")
        return None
    return atlas


def _atlas_centers(atlas: Dataset, k: int) -> dict[str, np.ndarray]:
    """Per atlas set name: the mean of its generated rows at readout point k after normalize (over the atlas's own
    generated rows)."""
    rows = np.flatnonzero(atlas.generated())
    if len(rows) == 0:
        return {}
    N = normalize(atlas.layer(k)[rows])
    names = np.array([atlas.sets[s].name for s in atlas.tokens.set[rows]], dtype=object)
    return {n: N[names == n].mean(0, dtype=np.float64) for n in dict.fromkeys(names.tolist())}


def discover(ds: Dataset, store: Store, eid: str, ks: tuple[int, ...] = (8, 16, 32),
             variant: Literal["token", "smooth"] = "token", atlas_eid: str | None = None,
             progress: Callable[[int, int], None] = lambda done, total: None) -> None:
    """Cluster the generated rows at every readout point for every k, and write cache/discovery-{variant}-k{k}.json
    = {"layers": [per readout point, [cluster dicts]], "links": depth_flow}. Cluster dict: id, size, stability,
    stable, tag, spread, stretch, n_sets, n_prompts, top_tokens, passages, nearest_atlas (these None for unstable clusters;
    nearest_atlas [] without an atlas), sets ({set name: fraction of members}), labels ({hand label: fraction of
    members}), members (token row indices). progress(done, total) counts readout points."""
    t = ds.tokens
    rows = np.flatnonzero(ds.generated())
    runs, pos = t.run[rows], t.pos[rows]
    groups = ds.group_of_row()
    atlas = _atlas_dataset(ds, store, eid, atlas_eid)
    set_names = [s.name for s in ds.sets]
    label_masks = {lab["name"]: ds.label_mask(lab) for lab in ds.labels}
    found: dict[int, list[list[Cluster]]] = {k: [] for k in ks}
    docs: dict[int, list[list[dict]]] = {k: [] for k in ks}
    run_rows_cache: dict[int, np.ndarray] = {}
    for L in range(ds.n_points):
        X = ds.layer(L)[rows]
        if variant == "smooth":
            X = smooth(X, runs, pos)
        N = normalize(X)
        del X
        R = reduce(N)
        Rfull = np.zeros((len(t), R.shape[1]), np.float32)
        Rfull[rows] = R
        centers = _atlas_centers(atlas, L) if atlas is not None else {}
        for k in ks:
            clusters, dicts = [], []
            for c in stable_clusters(R, k, runs):
                local = c.members
                m = rows[local]
                frac: dict[str, float] = {}
                for s, f in enumerate(np.bincount(t.set[m], minlength=len(set_names)) / len(m)):
                    frac[set_names[s]] = frac.get(set_names[s], 0.0) + float(f)
                d = dict(id=c.id, size=len(m), stability=c.stability, stable=c.stable, tag=None, spread=None,
                         stretch=None, n_sets=None, n_prompts=None, top_tokens=None, passages=None, nearest_atlas=None, sets=frac,
                         labels={n: float(mask[m].mean()) for n, mask in label_masks.items()}, members=m)
                if c.stable:
                    d.update(_spread_fields(spread(m, groups, t.run, t.pos, t.set, base=rows)))
                    d.update(describe(m, ds, Rfull, R[local].mean(0), _run_rows=run_rows_cache))
                    d["nearest_atlas"] = nearest_atlas(N[local].mean(0, dtype=np.float64), centers)
                clusters.append(replace(c, members=m))
                dicts.append(d)
            found[k].append(clusters)
            docs[k].append(dicts)
        del N
        progress(L + 1, ds.n_points)
    cache = store.cache_dir(eid)
    for k in ks:
        for layer in docs[k]:
            for d in layer:
                d["members"] = d["members"].tolist()
        doc = {"layers": docs[k], "links": depth_flow(found[k])}
        _write_atomic(cache / f"discovery-{variant}-k{k}.json", lambda f: f.write(json.dumps(doc).encode()))
