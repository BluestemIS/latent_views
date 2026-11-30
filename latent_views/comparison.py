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


def best_match(members: np.ndarray, layers: list[list[dict]]) -> dict | None:
    """The stable cluster of any layer with the highest Jaccard overlap of members (token row indices):
    {"cluster", "layer", "jaccard", "tag", "top_tokens"}; None when there is no stable cluster."""
    members = np.asarray(members, np.int64)
    cands = [(l, c) for l, cs in enumerate(layers) for c in cs if c.get("stable")]
    if not cands:
        return None
    n = 1 + max([int(members.max()) if len(members) else 0]
                + [int(np.max(c["members"])) for _, c in cands if len(c["members"])])
    a = _mask(members, n)
    best = None
    for l, c in cands:
        j = overlap(a, _mask(c["members"], n))
        if best is None or j > best[0]:
            best = (j, l, c)
    j, l, c = best
    return {"cluster": c["id"], "layer": l, "jaccard": float(j), "tag": c.get("tag"),
            "top_tokens": c.get("top_tokens")}


def readable(ds_replay: Dataset, members: np.ndarray, layers: Iterable[int] | None = None) -> dict:
    """The replay layer where `members` are best told apart from the other generated rows, held out by prompt
    (diff_means): {"layer", "acc", "control", "reason"}. acc None with a reason when no layer could be scored."""
    gen = np.flatnonzero(ds_replay.generated())
    y = _mask(members, len(ds_replay.tokens))[gen]
    groups = ds_replay.holdout_of_row()[gen]
    best = {"layer": None, "acc": None, "control": None, "reason": None}
    for L in (range(ds_replay.n_points) if layers is None else layers):
        r = separability(ds_replay.layer(L)[gen], y, groups, method="diff_means")
        if r["acc"] is None:
            best["reason"] = best["reason"] or r.get("reason")
        elif best["acc"] is None or r["acc"] > best["acc"]:
            best.update(layer=L, acc=r["acc"], control=r["control"])
    if best["acc"] is not None:
        best["reason"] = None
    elif best["reason"] is None:
        best["reason"] = "no layer could be scored"
    return best


def verdict(match: dict | None, read: dict) -> str:
    """"has" (best match >= MATCH), else "readable" (acc >= READABLE), "new" (acc below it), "unscored" (no acc)."""
    if match is not None and match["jaccard"] >= MATCH:
        return "has"
    if read.get("acc") is None:
        return "unscored"
    return "readable" if read["acc"] >= READABLE else "new"


def _rank(c: dict):
    acc = c["readable"]["acc"]
    if c["verdict"] == "has":
        return (3, c["match"]["jaccard"], 0.0)
    return (_ORDER[c["verdict"]], acc if acc is not None else 0.0, -c["size"])


def compare_clusters(src_doc: dict, rep_doc: dict, ds_rep: Dataset, layer: int) -> dict:
    """{"clusters": [...], "strip": [...]}: per stable source cluster at `layer` its best match in the replay's
    discovery, its readability in the replay and a verdict, ranked new, unscored, readable, has (lowest accuracy
    first; has by lowest overlap first); strip: per source layer the stable clusters without ("new") and with
    ("has") a match >= MATCH, by best match only."""
    rep_layers = rep_doc["layers"]
    clusters = []
    for c in src_doc["layers"][layer]:
        if not c.get("stable"):
            continue
        members = np.asarray(c["members"], np.int64)
        match = best_match(members, rep_layers)
        read = readable(ds_rep, members)
        clusters.append({"id": c["id"], "size": c.get("size", len(members)), "tag": c.get("tag"),
                         "top_tokens": c.get("top_tokens"), "passages": c.get("passages"),
                         "match": match, "readable": read, "verdict": verdict(match, read)})
    clusters.sort(key=_rank)
    strip = []
    for l, cs in enumerate(src_doc["layers"]):
        has = sum(1 for c in cs if c.get("stable")
                  and (m := best_match(c["members"], rep_layers)) is not None and m["jaccard"] >= MATCH)
        strip.append({"layer": l, "new": sum(1 for c in cs if c.get("stable")) - has, "has": has})
    return {"clusters": clusters, "strip": strip}
