"""Compare two models' discovery results over the same tokens (the second model replays the first one's text).
Pure functions over stored states and discovery documents; nothing is cached here."""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .analysis import separability
from .dataset import Dataset
from .discovery import overlap

MATCH = 0.5      # best Jaccard at or above this: the replaying model has the cluster
READABLE = 0.8   # held-out accuracy at or above this: the replaying model separates the tokens

_ORDER = {"new": 0, "unscored": 1, "readable": 2, "has": 3}


def _mask(members, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    m[np.asarray(members, np.int64)] = True
    return m


class _Index:
    """Boolean membership of every stable cluster of a discovery document's layers, built once and reused."""

    def __init__(self, layers: list[list[dict]], n: int):
        self.cands = [(l, c) for l, cs in enumerate(layers) for c in cs if c.get("stable")]
        self.M = np.zeros((len(self.cands), n), bool)
        for i, (_, c) in enumerate(self.cands):
            self.M[i, np.asarray(c["members"], np.int64)] = True
        self.sizes = self.M.sum(1)

    def best(self, members: np.ndarray) -> dict | None:
        if not self.cands:
            return None
        members = np.unique(np.asarray(members, np.int64))
        inter = self.M[:, members].sum(1)
        union = len(members) + self.sizes - inter
        j = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        i = int(np.argmax(j))  # first best: the earliest layer and cluster
        l, c = self.cands[i]
        return {"cluster": c["id"], "layer": l, "jaccard": float(j[i]), "tag": c.get("tag"),
                "top_tokens": c.get("top_tokens")}


def _extent(layers: list[list[dict]], *members) -> int:
    top = [int(np.max(c["members"])) for cs in layers for c in cs if len(c["members"])]
    top += [int(np.max(m)) for m in members if len(m)]
    return 1 + max(top, default=0)


def best_match(members: np.ndarray, layers: list[list[dict]]) -> dict | None:
    """The stable cluster of any layer with the highest Jaccard overlap of members (token row indices):
    {"cluster", "layer", "jaccard", "tag", "top_tokens"}; None when there is no stable cluster."""
    members = np.asarray(members, np.int64)
    return _Index(layers, _extent(layers, members)).best(members)


def _readable_many(ds: Dataset, members_list: list[np.ndarray], layers: Iterable[int] | None) -> list[dict]:
    """readable() for several member sets, each layer loaded once. Layer 0 (the embedding: one vector per token id, so
    a cluster of a few words is "readable" there for free) is not swept unless asked for."""
    if not members_list:
        return []
    gen = np.flatnonzero(ds.generated())
    groups = ds.holdout_of_row()[gen]
    ys = [_mask(m, len(ds.tokens))[gen] for m in members_list]
    out = [{"layer": None, "acc": None, "control": None, "reason": None} for _ in members_list]
    for L in (range(1, ds.n_points) if layers is None else layers):
        X = ds.layer(L)[gen]
        for best, y in zip(out, ys):
            r = separability(X, y, groups, method="diff_means")
            if r["acc"] is None:
                best["reason"] = best["reason"] or r.get("reason")
            elif best["acc"] is None or r["acc"] > best["acc"]:
                best.update(layer=L, acc=r["acc"], control=r["control"])
    for best in out:
        if best["acc"] is not None:
            best["reason"] = None
        elif best["reason"] is None:
            best["reason"] = "no layer could be scored"
    return out


def readable(ds_replay: Dataset, members: np.ndarray, layers: Iterable[int] | None = None) -> dict:
    """The replay layer where `members` are best told apart from the other generated rows, held out by prompt
    (diff_means): {"layer", "acc", "control", "reason"}. acc None with a reason when no layer could be scored."""
    return _readable_many(ds_replay, [members], layers)[0]


def verdict(match: dict | None, read: dict | None, source: dict | None = None) -> str:
    """"has" (best match >= MATCH; `read` may be None), else "readable" (acc >= READABLE), "new" (acc below it),
    "unscored" (no acc). With `source` (the source model's own readability of the cluster), "new" needs its acc to be
    >= READABLE too: a cluster the source model barely separates says nothing about the other model, so "unscored"."""
    if match is not None and match["jaccard"] >= MATCH:
        return "has"
    if read is None or read.get("acc") is None:
        return "unscored"
    if read["acc"] >= READABLE:
        return "readable"
    if source is not None and (source.get("acc") is None or source["acc"] < READABLE):
        return "unscored"
    return "new"


def _rank(c: dict):
    if c["verdict"] == "has":
        return (3, c["match"]["jaccard"], 0.0)
    acc = c["readable"]["acc"]
    return (_ORDER[c["verdict"]], acc if acc is not None else 0.0, -c["size"])


def _reason(verdict_: str, read: dict | None, source: dict | None) -> str | None:
    if verdict_ != "unscored":
        return None
    if read is not None and read.get("acc") is None:
        return read.get("reason")
    if source is not None and source.get("acc") is None:
        return f"the source model's own probe could not score this cluster ({source.get('reason')})"
    if source is not None:
        return (f"the source model's own probe barely separates this cluster (best {source['acc']:.2f}), so the "
                "comparison cannot say")
    return None


def compare_clusters(src_doc: dict, rep_doc: dict, ds_rep: Dataset, layer: int, ds_src: Dataset | None = None) -> dict:
    """{"clusters": [...], "strip": [...]}: per stable source cluster at `layer` its best match in the replay's
    discovery, its readability in the replay and a verdict, ranked new, unscored, readable, has (lowest accuracy
    first; has by lowest overlap first). A cluster with match >= MATCH is "has" and its "readable" is None (not
    computed). The others are scored per replay layer (layers 1 and up), each layer loaded once. With `ds_src` (the
    source experiment's dataset, the same token rows) they are also scored in the source model ("source_readable"), and
    "new" needs the source's accuracy >= READABLE as well (else "unscored", with a "reason"); without it
    "source_readable" is None. strip: per source layer the stable
    clusters without ("new") and with ("has") a match >= MATCH, by best match only."""
    rep_layers = rep_doc["layers"]
    stable = [c for c in src_doc["layers"][layer] if c.get("stable")]
    n = _extent(rep_layers + src_doc["layers"])
    n = max(n, len(ds_rep.tokens))
    index = _Index(rep_layers, n)
    matches = [index.best(c["members"]) for c in stable]
    todo = [i for i, m in enumerate(matches) if m is None or m["jaccard"] < MATCH]
    reads = dict(zip(todo, _readable_many(ds_rep, [np.asarray(stable[i]["members"], np.int64) for i in todo],
                                          None)))
    src_reads = {}
    if ds_src is not None:
        src_reads = dict(zip(todo, _readable_many(ds_src, [np.asarray(stable[i]["members"], np.int64) for i in todo],
                                                  None)))
    clusters = []
    for i, c in enumerate(stable):
        read, sread = reads.get(i), src_reads.get(i)
        v = verdict(matches[i], read, sread)
        clusters.append({"id": c["id"], "size": c.get("size", len(c["members"])), "tag": c.get("tag"),
                         "top_tokens": c.get("top_tokens"), "passages": c.get("passages"),
                         "match": matches[i], "readable": read, "source_readable": sread, "verdict": v,
                         "reason": _reason(v, read, sread)})
    clusters.sort(key=_rank)
    strip = []
    for l, cs in enumerate(src_doc["layers"]):
        ms = [index.best(c["members"]) for c in cs if c.get("stable")]
        has = sum(1 for m in ms if m is not None and m["jaccard"] >= MATCH)
        strip.append({"layer": l, "new": len(ms) - has, "has": has})
    return {"clusters": clusters, "strip": strip}
