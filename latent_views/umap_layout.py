"""3-D UMAP layouts of the map's points, one per layer, chained so that positions stay continuous across layers.

Per mode (token, run), over the same points as the PCA view (analysis._points): the layer's states are normalized and
reduced to 50 dimensions (as discovery does), then laid out with UMAP. Layer 0 starts from the spectral layout; layer
k starts from layer k-1's final (aligned) layout, and each result is aligned onto the previous layer by a Procrustes
fit (rotation or reflection, one scale, one shift). One center and scale cover all layers, so the camera does not
re-fit per layer. Files: cache/umap-{mode}-L{k}.npy (float32 [n, 3]) and cache/umap-{mode}.json, written last.

cuML (the optional extra "umap") is imported only inside functions: importing it starts CUDA.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from latent_views.analysis import _points, normalize
from latent_views.discovery import reduce

PARAMS = {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "random_state": 0}
MIN_POINTS = 16
MODES = ("token", "run")
VERSION = 1


def available() -> bool:
    """cuML is installed (checked without importing it)."""
    try:
        return find_spec("cuml") is not None
    except (ImportError, ValueError):
        return False


def procrustes(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """cur rotated or reflected, scaled uniformly and shifted onto prev (least squares)."""
    prev, cur = np.asarray(prev, np.float64), np.asarray(cur, np.float64)
    mp, mc = prev.mean(0), cur.mean(0)
    A, B = prev - mp, cur - mc
    denom = (B ** 2).sum()
    if denom == 0:
        return (cur - mc + mp).astype(np.float32)
    U, S, Vt = np.linalg.svd(B.T @ A)
    R = U @ Vt
    return ((B @ R) * (S.sum() / denom) + mp).astype(np.float32)


def _fit(X: np.ndarray, init) -> np.ndarray:
    from cuml.manifold import UMAP
    return np.asarray(UMAP(init=init, **PARAMS).fit_transform(np.ascontiguousarray(X, np.float32)))


def _path(store, eid: str, mode: str, k: int | None = None) -> Path:
    cache = store.cache_dir(eid)
    return cache / (f"umap-{mode}.json" if k is None else f"umap-{mode}-L{k}.npy")


def _write_atomic(path: Path, write: Callable[[object], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _free_gpu_pools() -> None:
    try:
        import cupy
    except ImportError:
        return
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()


def compute_layouts(ds, store, eid: str, progress: Callable[[int, int], None] = lambda d, t: None,
                    fit: Callable[[np.ndarray, object], np.ndarray] | None = None) -> dict[str, bool]:
    """Write the layouts of both modes; {mode: whether one was written} (False below MIN_POINTS points).
    fit(X [n, 50], init) -> [n, 3]; init is "spectral" for layer 0, else the previous layer's written coordinates.
    progress(done, total) counts layer fits over the modes that have enough points."""
    fit = fit or _fit
    n_layers = ds.n_points
    todo = []
    for mode in MODES:
        n = len(_points(ds, ds.layer(0), mode)["rows"]) if n_layers else 0
        todo.append((mode, n))
    total = n_layers * sum(1 for _, n in todo if n >= MIN_POINTS)
    done = 0
    out = {}
    try:
        for mode, n in todo:
            out[mode] = False
            if n < MIN_POINTS or n_layers == 0:
                continue
            prev = None
            written = []
            for k in range(n_layers):
                P = _points(ds, ds.layer(k), mode)["P"]
                Y = np.asarray(fit(reduce(normalize(P)), "spectral" if prev is None else prev), np.float32)
                if prev is not None:
                    Y = procrustes(prev, Y)
                _write_atomic(_path(store, eid, mode, k), lambda f, Y=Y: np.save(f, Y))
                prev = Y
                written.append(Y)
                done += 1
                progress(done, total)
            allp = np.concatenate(written).astype(np.float64)
            center = (allp.min(0) + allp.max(0)) / 2
            scale = float(np.linalg.norm(allp - center, axis=1).max()) or 1.0
            meta = {"layers": n_layers, "center": center.tolist(), "scale": scale, "params": PARAMS,
                    "version": VERSION}
            _write_atomic(_path(store, eid, mode), lambda f: f.write(json.dumps(meta).encode()))
            out[mode] = True
    finally:
        if fit is _fit:
            _free_gpu_pools()
    return out


def _meta(store, eid: str, mode: str) -> dict | None:
    p = _path(store, eid, mode)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def has_layout(store, eid: str, mode: str) -> bool:
    m = _meta(store, eid, mode)
    if m is None:
        return False
    return m.get("layers") == store.meta(eid)["n_points"]


def load_layout(store, eid: str, mode: str, k: int) -> tuple[np.ndarray, list[float], float]:
    m = _meta(store, eid, mode)
    if m is None:
        raise FileNotFoundError(f"no UMAP layout for {mode} mode")
    return np.load(_path(store, eid, mode, k)), list(m["center"]), float(m["scale"])
