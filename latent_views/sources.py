"""Findings (a stable discovery cluster, a hand label or a set, at one layer): their member rows, direction and size,
cache keys, run selection, and save/load of results. CPU only; later tasks compute which components produce them."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from latent_views.analysis import _write_atomic
from latent_views.dataset import Dataset
from latent_views.store import Store, _slug

__all__ = ["Finding", "FindingError", "resolve", "spans_hash", "finding_size", "select_runs", "run_ids", "save", "load"]


class FindingError(Exception):
    """The message is a sentence for the user."""


@dataclass(frozen=True)
class Finding:
    kind: Literal["cluster", "label", "set"]
    layer: int
    name: str
    variant: str | None = None
    k: int | None = None
    cluster: int | None = None
    spans_hash: str | None = None

    def key(self) -> str:
        if self.kind == "cluster":
            return f"cluster-{_slug(self.variant or '')}-k{self.k}-L{self.layer}-c{self.cluster}"
        if self.kind == "label":
            return f"label-L{self.layer}-{_slug(self.name)}-{(self.spans_hash or '')[:10]}"
        return f"set-L{self.layer}-{_slug(self.name)}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Finding:
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


def spans_hash(label: dict) -> str:
    spans = sorted([int(x) for x in s] for s in label["spans"])
    return hashlib.sha256(json.dumps(spans, separators=(",", ":")).encode()).hexdigest()


def resolve(ds: Dataset, store: Store, eid: str, kind: str, layer: int, name: str | None = None,
            variant: str | None = None, k: int | None = None, cluster: int | None = None
            ) -> tuple[Finding, np.ndarray]:
    """The finding and its member rows (generated rows only, ascending)."""
    if layer < 1:
        raise FindingError("At layer 0 the only component is the embedding.")
    if layer >= ds.n_points:
        raise FindingError(f"Layer {layer} does not exist: this experiment has readout points 0 to {ds.n_points - 1}.")
    gen = ds.generated()
    if kind == "set":
        hits = [i for i, s in enumerate(ds.sets) if s.name == name]
        if not hits:
            raise FindingError(f"There is no set named '{name}'.")
        if len(hits) > 1:
            raise FindingError(f"More than one set is named '{name}' (the experiment and its pooled experiments "
                               f"share the name), so it is ambiguous.")
        idx = hits[0]
        finding, mask = Finding("set", layer, name), (ds.tokens.set == idx) & gen
    elif kind == "label":
        label = next((x for x in ds.labels if x.get("name") == name), None)
        if label is None:
            raise FindingError(f"There is no hand label named '{name}'.")
        finding, mask = Finding("label", layer, name, spans_hash=spans_hash(label)), ds.label_mask(label) & gen
    elif kind == "cluster":
        path = store.cache_dir(eid) / f"discovery-{variant}-k{k}.json"
        if variant is None or k is None or cluster is None or not path.exists():
            raise FindingError(f"There is no discovery result for variant '{variant}' with k={k}.")
        layers = json.loads(path.read_text())["layers"]
        c = next((c for c in layers[layer] if c["id"] == cluster), None) if layer < len(layers) else None
        if c is None:
            raise FindingError(f"There is no cluster {cluster} at layer {layer}.")
        if not c["stable"]:
            raise FindingError(f"Cluster {cluster} at layer {layer} is not stable, so it is not a finding.")
        mask = np.zeros(len(ds.tokens), bool)
        mask[np.asarray(c["members"], np.int64)] = True
        mask &= gen
        finding = Finding("cluster", layer, f"{variant} k{k} cluster {cluster}", variant, k, cluster)
    else:
        raise FindingError(f"Unknown finding kind '{kind}'.")
    members = np.flatnonzero(mask)
    if not len(members):
        raise FindingError("This finding has no generated tokens.")
    return finding, members


def finding_size(ds: Dataset, store: Store, members: np.ndarray, layer: int) -> tuple[np.ndarray, float]:
    """(u, F): the unit direction from the mean of all generated states to the members' mean, and the members' mean
    projection minus the generated mean's, both along u (float64)."""
    h = ds.layer(layer)
    gen = np.flatnonzero(ds.generated())
    m_all = h[gen].mean(0, dtype=np.float64)
    m_mem = h[np.asarray(members)].mean(0, dtype=np.float64)
    diff = m_mem - m_all
    n = np.linalg.norm(diff)
    if n == 0:
        raise FindingError("This finding's mean state equals the mean of all generated tokens, so it has no direction.")
    u = diff / n
    return u, float(m_mem @ u - m_all @ u)


def select_runs(ds: Dataset, members: np.ndarray, cap: int = 200, seed: int = 0) -> np.ndarray:
    """Runs with a member first (a seeded random `cap` of them if more), then other runs with generated tokens."""
    t = ds.tokens
    with_member = np.unique(t.run[np.asarray(members)])
    rng = np.random.default_rng(seed)
    if len(with_member) >= cap:
        return np.sort(rng.choice(with_member, cap, replace=False))
    others = np.setdiff1d(np.unique(t.run[ds.generated()]), with_member)
    extra = np.sort(rng.choice(others, min(cap - len(with_member), len(others)), replace=False))
    return np.concatenate([with_member, extra])


def run_ids(ds: Dataset, store: Store, run: int) -> list[int]:
    """The run's token ids, prompt then generated (pooled runs are looked up by their renumbered id)."""
    rows = np.flatnonzero(ds.tokens.run == run)
    if not len(rows):
        raise FindingError(f"There is no run {run}.")
    rows = rows[np.argsort(ds.tokens.pos[rows], kind="stable")]
    return [int(x) for x in ds.tokens.token_id[rows]]


def _path(store: Store, eid: str, key: str):
    return store.cache_dir(eid) / f"sources-{key}.json"


def save(store: Store, eid: str, finding: Finding, result: dict) -> None:
    doc = {"finding": finding.to_dict(), **result}
    _write_atomic(_path(store, eid, finding.key()), lambda f: f.write(json.dumps(doc).encode()))


def load(store: Store, eid: str, key: str) -> dict | None:
    p = _path(store, eid, key)
    return json.loads(p.read_text()) if p.exists() else None
