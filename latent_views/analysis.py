"""Per-layer analysis behind the map: PCA with sign alignment, held-out separability with a shuffled control, the
behavior direction, divergence over generated positions, and atlas regions.

Everything is computed on generated tokens only (prompt rows are left out) and in the full space; the 3-D PCA
projection is only for display.

Separability is a logistic regression on standardised features (L2 1e-2, L-BFGS, as in llm_tools/probes) for
tokens, and a difference-of-means classifier for runs and other small fits (see separability), held out
by group: whole prompt texts (atlas: whole items) go to test, in every set that has them, so no run, no other sample of
the same prompt and no twin of the same question in the other set sits on both sides of the split
(Dataset.holdout_of_row). The classes are often unbalanced (one set against many, a short hand label against the
rest), so the loss weights both classes equally and the score is balanced accuracy (the mean of the two classes'
recalls): chance is 0.5 whatever the class sizes. The control fits the same model to shuffled training labels.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from latent_views.dataset import Dataset
from latent_views.store import Store

Mode = Literal["token", "run"]
TEST_SHARE = 0.3
MIN_LOGISTIC_ROWS = 200  # with fewer training rows (and always in run mode) separability uses difference of means
MAX_ROWS = 20_000  # separability subsamples to this many rows (seeded, per class) to stay fast on big experiments
# The fits run on the GPU when there is one (about 20x faster at 20k x 2048; analysis runs after capture, without the
# model lock, while the GPU is otherwise idle).
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def normalize(X: np.ndarray) -> np.ndarray:
    """Subtract the column mean, then scale each row to unit length (rows that become 0 stay 0)."""
    X = np.asarray(X, np.float32)
    Xc = X - X.mean(0, dtype=np.float64).astype(np.float32)
    n = np.linalg.norm(Xc, axis=1, keepdims=True)
    return np.divide(Xc, n, out=np.zeros_like(Xc), where=n > 0)


def pca(X: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(coords [n, k], components [k, d], mean [d], variance ratio [k]), all float32. Components beyond the data's
    rank are zero rows (and their coords and ratios 0). Each component's sign puts its largest entry positive."""
    X = np.asarray(X, np.float32)
    n, d = X.shape
    if n == 0:
        z = np.zeros
        return z((0, k), np.float32), z((k, d), np.float32), z(d, np.float32), z(k, np.float32)
    mean = X.mean(0, dtype=np.float64).astype(np.float32)
    Xc = X - mean
    if n > d and DEVICE != "cpu":
        Xtc = torch.from_numpy(Xc).to(DEVICE)
        eig_t, V_t = torch.linalg.eigh((Xtc.T @ Xtc).double())
        eig = eig_t.flip(0).cpu().numpy()
        V = V_t.flip(1).T.cpu().numpy()
    elif n > d:
        eig, V = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
        eig, V = eig[::-1], V[:, ::-1].T
    else:
        _, S, V = np.linalg.svd(Xc.astype(np.float64), full_matrices=False)
        eig = S ** 2
    eig = np.clip(eig, 0, None)
    total = eig.sum()
    comps = np.zeros((k, d))
    ratio = np.zeros(k)
    m = min(k, len(eig))
    keep = eig[:m] > 1e-9 * max(total, 1e-30)  # directions with no variance carry no information
    comps[:m][keep] = V[:m][keep]
    if total > 0:
        ratio[:m][keep] = eig[:m][keep] / total
    big = np.abs(comps).argmax(1)
    comps *= np.where(comps[np.arange(k), big] < 0, -1, 1)[:, None]
    comps = comps.astype(np.float32)
    return Xc @ comps.T, comps, mean, ratio.astype(np.float32)


def align_signs(prev: np.ndarray | None, comps: np.ndarray) -> np.ndarray:
    """comps with each row flipped where its dot product with the same row of prev is negative."""
    if prev is None:
        return comps
    return comps * np.where((prev * comps).sum(1) < 0, -1, 1).astype(comps.dtype)[:, None]


def run_means(X: np.ndarray, runs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(means [R, d] float32, run ids [R] ascending) over the given rows; runs with no rows are absent."""
    runs = np.asarray(runs)
    if len(runs) == 0:
        return np.zeros((0, X.shape[1]), np.float32), np.zeros(0, np.int64)
    order = np.argsort(runs, kind="stable")
    ids, starts, counts = np.unique(runs[order], return_index=True, return_counts=True)
    sums = np.add.reduceat(np.asarray(X, np.float64)[order], starts)
    return (sums / counts[:, None]).astype(np.float32), ids.astype(np.int64)


def _logistic(X: torch.Tensor, Y: torch.Tensor, M: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
              l2: float = 1e-2, steps: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit m L2-regularised logistic regressions on standardised features at once, with L-BFGS (as llm_tools/probes).

    X [n, d] raw rows; per problem j: labels Y[:, j], row weights M[:, j] (0 off its training rows; each class of its
    training rows weighs 0.5 in total, so both classes count equally), standardisation mu[j], sd[j] (its training
    rows' mean and std). Problem j's weights v_j act on (x - mu_j) / sd_j and are penalised by l2 * |v_j|^2.
    The problems share no parameters, so the minimum of their summed loss is each one's own minimum; fitting them
    together costs one L-BFGS run instead of m. steps is per problem; the joint run gets steps * m iterations at most
    (it stops at L-BFGS's tolerances first). Returns (A [d, m], c [m]): problem j's logit for x is x @ A[:, j] + c[j].
    """
    m = Y.shape[1]
    V = torch.zeros(m, X.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros(m, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([V, b], max_iter=steps * m, line_search_fn="strong_wolfe")

    def affine():
        A = (V / sd).T
        return A, b - ((mu / sd) * V).sum(1)

    def closure():
        opt.zero_grad()
        A, c = affine()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(X @ A + c, Y, weight=M, reduction="sum")
        loss = bce + l2 * (V ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return affine()


def _balanced_acc(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean of the two classes' recalls (chance 0.5 whatever the class sizes)."""
    return 0.5 * float(pred[y].mean() + (~pred[~y]).mean())


def _subsample(y: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices: everything if it fits, else at most max_rows, keeping as many of the smaller class as fit."""
    if len(y) <= max_rows:
        return np.arange(len(y))
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    small, large = (pos, neg) if len(pos) <= len(neg) else (neg, pos)
    k_small = min(len(small), max(max_rows // 2, max_rows - len(large)))
    pick = [rng.choice(small, k_small, replace=False), rng.choice(large, max_rows - k_small, replace=False)]
    return np.sort(np.concatenate(pick))


def _held_groups(pos_g: np.ndarray, neg_g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """About TEST_SHARE of each class's groups (at least 1, never all). A group holding rows of both classes counts
    for both; a negative-only group is only added on top of the positive groups already held."""
    k_pos = min(max(1, round(TEST_SHARE * len(pos_g))), len(pos_g) - 1)
    held = rng.permutation(pos_g)[:k_pos]
    k_neg = min(max(1, round(TEST_SHARE * len(neg_g))), len(neg_g) - 1)
    already = int(np.isin(neg_g, held).sum())
    pure_neg = neg_g[~np.isin(neg_g, pos_g)]
    extra = min(max(0, k_neg - already), len(pure_neg))
    return np.concatenate([held, rng.permutation(pure_neg)[:extra]])


def _none(reason: str, n: int) -> dict:
    return {"acc": None, "std": None, "control": None, "n": n, "method": None, "reason": reason}


def _diff_means(X: np.ndarray, Y: np.ndarray, TR: np.ndarray) -> np.ndarray:
    """Predictions [n, m] of difference-of-means classifiers, one per column: problem j takes the means a, b of its
    training rows (TR[:, j]) with Y[:, j] True and False, and predicts True where x projects onto a - b beyond the
    midpoint (a + b) / 2."""
    Xd = np.asarray(X, np.float64)
    P, N = (Y & TR).astype(np.float64), (~Y & TR).astype(np.float64)
    a, b = (P.T @ Xd) / P.sum(0)[:, None], (N.T @ Xd) / N.sum(0)[:, None]  # [m, d]
    diff = a - b
    return Xd @ diff.T > (((a + b) / 2) * diff).sum(1)


def separability(X: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: int = 10, seed: int = 0,
                 max_rows: int = MAX_ROWS, method: Literal["auto", "logistic", "diff_means"] = "auto",
                 _Xt: torch.Tensor | None = None) -> dict:
    """Held-out balanced accuracy of a linear classifier telling y from ~y, holding out whole groups:
    {"acc", "std" (over splits), "control" (the same classifier on shuffled training labels), "n" (rows used),
    "splits", "method"}. When either class spans fewer than 2 groups, or no split leaves both classes in training and
    test: acc None and a "reason". More than max_rows rows are subsampled (seeded).

    method "logistic": the L2 logistic regression; "diff_means": which side of the midpoint between the two training
    class means a row projects to. "auto" uses logistic unless some split trains on fewer than MIN_LOGISTIC_ROWS rows:
    with few rows in thousands of dimensions the logistic regression memorises its training rows and can score
    exactly chance on a real signal, while the difference of means (one direction, nothing to memorise) keeps it."""
    y = np.asarray(y, bool)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    idx = _subsample(y, max_rows, rng)
    X, y, groups = X[idx], y[idx], groups[idx]
    n = len(y)
    pos_g, neg_g = np.unique(groups[y]), np.unique(groups[~y])
    if len(pos_g) < 2 or len(neg_g) < 2:
        return _none(f"needs at least 2 groups (prompts or items) in each class to hold one out; "
                     f"has {len(pos_g)} and {len(neg_g)}", n)
    held = []
    for _ in range(splits * 5):  # a split must leave both classes in training and in test; retry until `splits` do
        if len(held) == splits:
            break
        te = np.isin(groups, _held_groups(pos_g, neg_g, rng))
        tr = ~te
        if y[tr].any() and (~y[tr]).any() and y[te].any() and (~y[te]).any():
            held.append(te)
    if not held:
        return _none("no held-out split leaves both classes in training and in test", n)
    # one column per split with the true labels, then one per split with training labels shuffled (the control)
    S = len(held)
    TE = np.stack(held, 1)
    Y = np.repeat(y[:, None], 2 * S, 1)
    for j in range(S):
        tr = np.flatnonzero(~TE[:, j])
        Y[tr, S + j] = y[tr][rng.permutation(len(tr))]
    TR = np.concatenate([~TE, ~TE], 1)
    if method == "auto":
        method = "diff_means" if int((~TE).sum(0).min()) < MIN_LOGISTIC_ROWS else "logistic"
    if method == "diff_means":
        return _summary(_diff_means(X, Y, TR), y, TE, n, method)
    M = np.where(TR, np.where(Y, 0.5 / (Y & TR).sum(0), 0.5 / (~Y & TR).sum(0)), 0.0)
    Xt = (_Xt[torch.from_numpy(idx).to(_Xt.device)] if _Xt is not None and len(idx) < len(_Xt)
          else _Xt if _Xt is not None
          else torch.from_numpy(np.ascontiguousarray(X, np.float32)).to(DEVICE))
    trt = torch.from_numpy(~TE).to(DEVICE, torch.float32)
    cnt = trt.sum(0)[:, None]
    shift = Xt.mean(0)  # center first so the moments below do not lose precision to large means
    Xc = Xt - shift
    mu = (trt.T @ Xc) / cnt
    sd = ((trt.T @ Xc ** 2) / cnt - mu ** 2).clamp_min(0).mul(cnt / (cnt - 1)).sqrt().clamp_min(1e-6)
    mu, sd = torch.cat([mu, mu]) + shift, torch.cat([sd, sd])
    A, c = _logistic(Xt, torch.from_numpy(Y.astype(np.float32)).to(DEVICE),
                     torch.from_numpy(M.astype(np.float32)).to(DEVICE), mu, sd)
    return _summary(((Xt @ A + c) > 0).cpu().numpy(), y, TE, n, method)


def _summary(pred: np.ndarray, y: np.ndarray, TE: np.ndarray, n: int, method: str) -> dict:
    """Score dict from predictions [n, 2S] (S true-label columns, then S control columns) on each split's test rows."""
    S = TE.shape[1]
    accs = [_balanced_acc(pred[TE[:, j], j], y[TE[:, j]]) for j in range(S)]
    ctrls = [_balanced_acc(pred[TE[:, j], S + j], y[TE[:, j]]) for j in range(S)]
    return {"acc": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)) if S > 1 else 0.0,
            "control": float(np.mean(ctrls)), "n": n, "splits": S, "method": method}


def _points(ds: Dataset, X: np.ndarray, mode: Mode, gen: np.ndarray | None = None,
            holdout: np.ndarray | None = None) -> dict:
    """The points of one mode at a layer: P [n, d], rows (token row index or run id), set id per point, held-out
    group per point (Dataset.holdout_of_row), and per hand label a bool per point (run mode: True when at least half
    of the run's generated tokens are labelled)."""
    t = ds.tokens
    if gen is None:
        gen = ds.generated()
    rows = np.flatnonzero(gen)
    groups = (ds.holdout_of_row() if holdout is None else holdout)[rows]
    masks = [ds.label_mask(lab)[rows] for lab in ds.labels]
    if mode == "token":
        return dict(P=X[rows], rows=rows, sets=t.set[rows], groups=groups, labels=masks)
    runs = t.run[rows]
    P, ids = run_means(X[rows], runs)
    first = np.unique(runs, return_index=True)[1]  # each run's first generated row, in the order of ids
    at = np.searchsorted(ids, runs)
    labs = [np.bincount(at, weights=m, minlength=len(ids)) >= 0.5 * np.bincount(at, minlength=len(ids))
            for m in masks]
    return dict(P=P, rows=ids, sets=t.set[rows[first]], groups=groups[first], labels=labs)


def _set_scores(ds: Dataset, pts: dict, mode: Mode) -> dict[str, dict]:
    P, sets, groups = pts["P"], pts["sets"], pts["groups"]
    method = "diff_means" if mode == "run" else "auto"
    out: dict[str, dict] = {}
    names = [s.name for s in ds.sets]
    Pt = torch.from_numpy(np.ascontiguousarray(P, np.float32)).to(DEVICE) if (method != "diff_means" and len(P)) else None
    if len(names) == 2 and names[0] != names[1]:
        s = separability(P, sets == 0, groups, method=method, _Xt=Pt)
        out[names[0]], out[names[1]] = s, dict(s)
    else:
        by_name: dict[str, list[int]] = {}
        for i, name in enumerate(names):
            by_name.setdefault(name, []).append(i)
        for name, idxs in by_name.items():
            mask = sets == idxs[0] if len(idxs) == 1 else np.isin(sets, idxs)
            out[name] = separability(P, mask, groups, method=method, _Xt=Pt)
    return out


def _label_scores(ds: Dataset, pts: dict, mode: Mode) -> dict[str, dict]:
    method = "diff_means" if mode == "run" else "auto"
    names = [s.name for s in ds.sets]
    out: dict[str, dict] = {}
    for lab, y in zip(ds.labels, pts["labels"]):
        key = lab["name"] if lab["name"] not in names else f"label: {lab['name']}"
        out[key] = separability(pts["P"], y, pts["groups"], method=method)
    return out


def _scores(ds: Dataset, pts: dict, mode: Mode) -> dict[str, dict]:
    return {**_set_scores(ds, pts, mode), **_label_scores(ds, pts, mode)}


def layer_scores(ds: Dataset, k: int, mode: Mode) -> dict[str, dict]:
    """Separability per set (one-vs-rest; for two sets one score under both names) and per hand label (label vs
    the other generated tokens), on generated rows only, at readout point k, held out by prompt text
    (Dataset.holdout_of_row). Each score's "method" says which classifier was used.

    token mode: one point per generated token; logistic regression, or difference of means when a split trains on
    fewer than MIN_LOGISTIC_ROWS rows. run mode: one point per run (the mean of its generated tokens; runs without
    any are left out), always difference of means (few points in thousands of dimensions). A run counts as carrying
    a hand label when at least half of its generated tokens are labelled. A label whose name is also a set's name
    is keyed "label: <name>"."""
    return _scores(ds, _points(ds, ds.layer(k), mode), mode)


def label_scores(ds: Dataset, k: int, mode: Mode) -> dict[str, dict]:
    """The hand-label part of layer_scores alone (no states are read when there are no labels). The map's geometry
    and set scores do not depend on the labels, so a label change recomputes only these."""
    if not ds.labels:
        return {}
    return _label_scores(ds, _points(ds, ds.layer(k), mode), mode)


def direction(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """(unit vector along mean(X[y]) - mean(X[~y]) [d] float32, projection of the midpoint of the two means)."""
    y = np.asarray(y, bool)
    if not y.any() or y.all():
        return np.zeros(X.shape[1], np.float32), 0.0
    a, b = X[y].mean(0, dtype=np.float64), X[~y].mean(0, dtype=np.float64)
    diff = a - b
    norm = np.linalg.norm(diff)
    unit = diff / norm if norm > 0 else np.zeros_like(diff)
    return unit.astype(np.float32), float(((a + b) / 2) @ unit)


def _generated_positions(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """(generated row indices, their position counted from 0 at each run's first generated token)."""
    t = ds.tokens
    rows = np.flatnonzero(ds.generated())
    if len(rows) == 0:
        return rows, rows
    first = np.full(int(t.run.max()) + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, t.run[rows], t.pos[rows])
    return rows, t.pos[rows] - first[t.run[rows]]


def _divergence_index(ds: Dataset, max_pos: int) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Per generated position: (set-0 rows, set-1 rows) there, or None when either set has fewer than 2 runs."""
    if len(ds.sets) != 2:
        raise ValueError(f"divergence needs exactly 2 sets (this dataset has {len(ds.sets)})")
    rows, gp = _generated_positions(ds)
    s = ds.tokens.set[rows]
    out = []
    for p in range(max_pos):
        a, b = rows[(gp == p) & (s == 0)], rows[(gp == p) & (s == 1)]
        out.append((a, b) if len(a) >= 2 and len(b) >= 2 else None)
    return out


def _divergence_layer(X: np.ndarray, index: list) -> np.ndarray:
    out = np.full(len(index), np.nan, np.float32)
    for p, ab in enumerate(index):
        if ab is None:
            continue
        A, B = X[ab[0]].astype(np.float64), X[ab[1]].astype(np.float64)
        within = (A.var(0, ddof=1).sum() + B.var(0, ddof=1).sum()) / 2
        if within > 0:
            out[p] = np.linalg.norm(A.mean(0) - B.mean(0)) / np.sqrt(within)
    return out


def divergence(ds: Dataset, max_pos: int) -> np.ndarray:
    """[n_points, max_pos]: at generated position p (0 = first generated token; one token per run), the distance
    between the two sets' means over the mean within-set spread, ||mean_A - mean_B|| / sqrt(mean over the two sets
    of the variance across runs summed over dims). NaN where either set has fewer than 2 runs reaching p."""
    index = _divergence_index(ds, max_pos)
    return np.stack([_divergence_layer(ds.layer(k), index) for k in range(ds.n_points)])


def regions(X: np.ndarray, set_ids: np.ndarray, coords: np.ndarray | None = None) -> dict:
    """Per set (in order of first appearance): "centroid" (mean of its points in coords, by default the 3-D PCA of
    X), "spread" (RMS distance to its centroid in the full space), "others" ([[set, distance]] for every other set,
    nearest first, by centroid distance in the full space after normalize; the map recomputes the nearest among the
    sets it shows), "nearest" (the first 3 of "others")."""
    set_ids = np.asarray(set_ids)
    if coords is None:
        coords = pca(X, 3)[0]
    names = [x.item() if hasattr(x, "item") else x for x in set_ids[np.sort(np.unique(set_ids, return_index=True)[1])]]
    N = normalize(X)
    cents = []
    out = {}
    for name in names:
        m = set_ids == name
        c = X[m].mean(0, dtype=np.float64)
        spread = float(np.sqrt(((X[m] - c) ** 2).sum(1).mean()))
        out[name] = {"centroid": coords[m].mean(0, dtype=np.float64).tolist(), "spread": spread}
        cents.append(N[m].mean(0, dtype=np.float64))
    C = np.array(cents)
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    for i, name in enumerate(names):
        order = [j for j in np.argsort(D[i], kind="stable") if j != i]
        out[name]["others"] = [[names[j], float(D[i, j])] for j in order]
        out[name]["nearest"] = out[name]["others"][:3]
    return out


def layer_view(ds: Dataset, k: int, mode: Mode, prev_components: np.ndarray | None,
               gen: np.ndarray | None = None, holdout: np.ndarray | None = None) -> dict:
    """The map at readout point k: "coords" (float32 [3 * n], x y z per point), "rows" (token row indices in token
    mode, run ids in run mode; runs without generated tokens are absent), "var_ratio" [3], "components" [3, d] (sign
    aligned to prev_components), "scores" (the set part of layer_scores: independent of the hand labels, so a label
    change leaves the view valid; see label_scores), "regions" (atlas experiments, else None)."""
    pts = _points(ds, ds.layer(k), mode, gen=gen, holdout=holdout)
    coords, comps, _, var = pca(pts["P"], 3)
    aligned = align_signs(prev_components, comps)
    coords = coords * np.where((aligned * comps).sum(1) < 0, -1, 1).astype(np.float32)
    reg = None
    if ds.spec.type == "atlas":
        reg = regions(pts["P"], np.array([ds.sets[s].name for s in pts["sets"]], dtype=object), coords)
    return dict(coords=coords.reshape(-1).astype(np.float32), rows=pts["rows"].astype(np.int64), var_ratio=var,
                components=aligned, scores=_set_scores(ds, pts, mode), regions=reg)


def _view_path(cache: Path, mode: Mode, k: int) -> Path:
    return Path(cache) / f"view-{mode}-L{k}.npz"


def save_view(cache: Path, mode: Mode, k: int, v: dict) -> None:
    path = _view_path(cache, mode, k)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, coords=v["coords"], rows=v["rows"], var_ratio=v["var_ratio"], components=v["components"],
                 scores=np.array(json.dumps(v["scores"])), regions=np.array(json.dumps(v["regions"])))
    os.replace(tmp, path)


def load_view(cache: Path, mode: Mode, k: int) -> dict:
    with np.load(_view_path(cache, mode, k), allow_pickle=False) as z:
        return dict(coords=z["coords"], rows=z["rows"], var_ratio=z["var_ratio"], components=z["components"],
                    scores=json.loads(str(z["scores"])), regions=json.loads(str(z["regions"])))


def _write_atomic(path: Path, write: Callable[[object], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def analyse(ds: Dataset, store: Store, eid: str,
            progress: Callable[[int, int], None] = lambda done, total: None) -> None:
    """Every layer's view in both modes (signs aligned from point 0 upward) into cache/view-{mode}-L{k}.npz, the
    set scores of every layer into cache/scores.json ({"token": [per layer {set name: score}], "run": [...]}; hand
    label scores are kept apart, see label_scores), and for
    two-set datasets the divergence heatmap into cache/divergence.npy. progress(done, total) counts layers."""
    cache = store.cache_dir(eid)
    prev: dict[str, np.ndarray | None] = {"token": None, "run": None}
    scores: dict[str, list] = {"token": [], "run": []}
    gen = ds.generated()
    holdout = ds.holdout_of_row()
    div = index = None
    if len(ds.sets) == 2:
        _, gp = _generated_positions(ds)
        index = _divergence_index(ds, int(gp.max()) + 1 if len(gp) else 0)
        div = np.full((ds.n_points, len(index)), np.nan, np.float32)
    for k in range(ds.n_points):
        for mode in ("token", "run"):
            v = layer_view(ds, k, mode, prev[mode], gen=gen, holdout=holdout)
            prev[mode] = v["components"]
            scores[mode].append(v["scores"])
            save_view(cache, mode, k, v)
        if index is not None:
            div[k] = _divergence_layer(ds.layer(k), index)
        progress(k + 1, ds.n_points)
    _write_atomic(cache / "scores.json", lambda f: f.write(json.dumps(scores).encode()))
    if div is not None:
        _write_atomic(cache / "divergence.npy", lambda f: np.save(f, div))
