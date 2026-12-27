"""Ranked span list from cached anomaly scores (no model). A generated token joins a span when its B peak or its C
score reaches that score's percentile threshold; members merge across gaps of at most one token. Each span carries
text signals (surprisal, repeated 4-grams, template leakage), trust figures (type count, distinct reference units and
borrowed from B, the deciding type's count and borrowed from C, recurrence in other samples) and, in the header,
split-half agreement of the B ranking. Output is JSON-ready."""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable

import numpy as np

from latent_views.dataset import Dataset
from latent_views.depth_profile import DRIVERS

TEMPLATE = {"<think>", "</think>", "<|im_start|>", "<|im_end|>"}
SORTS = ("b", "c", "surprisal", "loop")
RECUR_WINDOW = 8
TOP_N = 100
CAUTION = 0.5
NO_B = "No token has a B score: every token type is too rare outside its own prompt."


def _fnum(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _by_row(ds: Dataset, rows: np.ndarray, values: np.ndarray, dtype=np.float32) -> np.ndarray:
    out = np.full(len(ds.tokens), np.nan, dtype)
    out[rows] = values
    return out


def _threshold(ds: Dataset, by_row: np.ndarray | None, percentile: float) -> float | None:
    if by_row is None:
        return None
    v = by_row[ds.generated()]
    v = v[np.isfinite(v)]
    return float(np.percentile(v, percentile)) if len(v) else None


def _runs(ds: Dataset) -> dict[int, np.ndarray]:
    """Generated rows of each run, ordered by position."""
    t = ds.tokens
    gen = np.flatnonzero(ds.generated())
    gen = gen[np.lexsort((t.pos[gen], t.run[gen]))]
    out: dict[int, np.ndarray] = {}
    if len(gen):
        runs = t.run[gen]
        cuts = np.flatnonzero(np.diff(runs)) + 1
        for part in np.split(gen, cuts):
            out[int(t.run[part[0]])] = part
    return out


def build_spans(ds: Dataset, peak_by_row: np.ndarray, c_by_row: np.ndarray | None, percentile: float) -> list[dict]:
    tb = _threshold(ds, peak_by_row, percentile)
    tc = _threshold(ds, c_by_row, percentile)
    return _spans(ds, peak_by_row, c_by_row, tb, tc)


def _spans(ds, peak, c, tb, tc) -> list[dict]:
    t = ds.tokens
    spans = []
    for run, rows in _runs(ds).items():
        member = np.zeros(len(rows), bool)
        if tb is not None:
            member |= peak[rows] >= tb
        if tc is not None and c is not None:
            member |= c[rows] >= tc
        idx = np.flatnonzero(member)
        if not len(idx):
            continue
        pos = t.pos[rows]
        cuts = np.flatnonzero(pos[idx][1:] - pos[idx][:-1] > 2) + 1
        for part in np.split(idx, cuts):
            lo, hi = int(pos[part[0]]), int(pos[part[-1]])
            inside = rows[(pos >= lo) & (pos <= hi)]
            spans.append({"run": run, "start": lo, "end": hi, "rows": inside, "members": rows[part]})
    return spans


def _loop_share(ids: np.ndarray) -> float:
    grams = [tuple(ids[i:i + 4].tolist()) for i in range(len(ids) - 3)]
    if not grams:
        return 0.0
    cnt = Counter(grams)
    return sum(1 for g in grams if cnt[g] > 1) / len(grams)


def _break_layer(zrows: np.ndarray, tb: float | None) -> int | None:
    if tb is None or zrows.size == 0:
        return None
    with np.errstate(invalid="ignore"):
        hit = (zrows[:, 1:].astype(np.float32) >= tb).any(0)
    return int(np.argmax(hit)) + 1 if hit.any() else None


def _ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    s = a[order]
    i = 0
    while i < len(a):  # average ranks of ties
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def split_half(ds: Dataset, b: dict) -> tuple[float, float]:
    rows = b["rows"]
    h1 = _by_row(ds, rows, b["peak_h1"]); h2 = _by_row(ds, rows, b["peak_h2"])
    lists = []
    for h in (h1, h2):
        th = _threshold(ds, h, 99.0)
        sp = _spans(ds, h, None, th, None)
        for s in sp:
            s["b"] = float(np.nanmax(h[s["rows"]]))
        sp.sort(key=lambda s: -s["b"])
        lists.append(sp[:TOP_N])
    a, c = lists
    n = min(TOP_N, len(a), len(c))
    if not a and not c:
        overlap = float("nan")
    elif n == 0:
        overlap = 0.0
    else:
        short, long_ = (a, c) if len(a) <= len(c) else (c, a)
        used: set[int] = set()
        match = 0
        for x in short:  # one-to-one: each span of the shorter list takes at most one distinct span of the other
            for j, y in enumerate(long_):
                if j not in used and x["run"] == y["run"] and x["start"] <= y["end"] and y["start"] <= x["end"]:
                    used.add(j)
                    match += 1
                    break
        overlap = match / n
    ok = np.isfinite(b["peak_h1"]) & np.isfinite(b["peak_h2"])
    if ok.sum() < 2:
        return overlap, float("nan")
    r1, r2 = _ranks(b["peak_h1"][ok].astype(np.float64)), _ranks(b["peak_h2"][ok].astype(np.float64))
    if r1.std() == 0 or r2.std() == 0:
        return overlap, float("nan")
    return overlap, float(np.corrcoef(r1, r2)[0, 1])


def span_list(ds: Dataset, b: dict, c: dict | None, percentile: float = 99.0, sort: str = "b",
              limit: int = TOP_N) -> dict:
    if sort not in SORTS:
        raise ValueError(f"sort must be one of {SORTS}")
    t = ds.tokens
    peak = _by_row(ds, b["rows"], b["peak"])
    cs = _by_row(ds, c["rows"], c["score"]) if c is not None else None
    tb, tc = _threshold(ds, peak, percentile), _threshold(ds, cs, percentile)
    spans = _spans(ds, peak, cs, tb, tc)
    overlap, rho = split_half(ds, b)

    b_idx = np.full(len(t), -1, np.int64); b_idx[b["rows"]] = np.arange(len(b["rows"]))
    count = _by_row(ds, b["rows"], b["count"], np.float64); borrowed = np.zeros(len(t), bool)
    borrowed[b["rows"]] = b["borrowed"]
    units = _by_row(ds, b["rows"], b["units"], np.float64)
    ent = drv = snt = c_count = c_borrowed = None
    if c is not None:
        ent = _by_row(ds, c["rows"], c["entropy"][:, -1] if c["entropy"].shape[1] else np.full(len(c["rows"]), np.nan))
        drv = np.full(len(t), -1, np.int64); drv[c["rows"]] = c["driver"]
        snt = np.zeros(len(t), bool); snt[c["rows"]] = c["sampled_not_top"]
        c_count = _by_row(ds, c["rows"], c["count"], np.float64)
        c_borrowed = np.zeros(len(t), bool); c_borrowed[c["rows"]] = c["borrowed"]
    with np.errstate(divide="ignore", invalid="ignore"):
        surpr = np.where(t.prob > 0, -np.log(t.prob.astype(np.float64)), np.nan)

    raw_set = np.array([s.kind == "raw" for s in ds.sets])
    runs_rows = _runs(ds)
    loops = {r: _loop_share(t.token_id[rows]) for r, rows in runs_rows.items()}
    npr = np.bincount(t.run[t.is_prompt], minlength=int(t.run.max(initial=-1)) + 1)
    group = ds.group_of_row()
    run_group = {r: int(group[rows[0]]) for r, rows in runs_rows.items()}
    by_group: dict[int, list[int]] = {}
    for r, g in run_group.items():
        by_group.setdefault(g, []).append(r)
    gen_ranges: dict[int, list[tuple[int, int]]] = {}
    for s in spans:
        o = int(npr[s["run"]])
        gen_ranges.setdefault(s["run"], []).append((s["start"] - o, s["end"] - o))

    items = []
    for s in spans:
        rows, mem = s["rows"], s["members"]
        o = int(npr[s["run"]])
        b_mem = mem[peak[mem] >= tb] if tb is not None else np.empty(0, np.int64)
        c_mem = mem[cs[mem] >= tc] if (tc is not None and cs is not None) else np.empty(0, np.int64)
        by_b = len(b_mem) > 0
        by_c = len(c_mem) > 0
        bv = np.nanmax(peak[rows]) if np.isfinite(peak[rows]).any() else np.nan
        bi = b_idx[rows]
        zr = b["z"][bi[bi >= 0]]
        item = {"run": s["run"], "start": s["start"], "end": s["end"],
                "text": "".join(t.text[r] for r in rows),
                "by": "B+C" if by_b and by_c else ("C" if by_c and not by_b else "B"),
                "b": _fnum(bv), "break": _break_layer(zr, tb), "c": None, "c_why": None, "entropy": None,
                "sampled_not_top": False, "c_count": None, "c_borrowed": False}
        if c is not None:
            cv = cs[rows]
            if np.isfinite(cv).any():
                top = rows[int(np.nanargmax(cv))]
                item["c"] = _fnum(cs[top])
                if drv[top] >= 0:
                    item["c_why"] = DRIVERS[int(drv[top])]
            ev = ent[rows]
            item["entropy"] = _fnum(np.nanmax(ev)) if np.isfinite(ev).any() else None
            item["sampled_not_top"] = bool(snt[rows].any())
            c_trust = c_mem if by_c else mem
            cc = c_count[c_trust]
            item["c_count"] = int(np.nanmin(cc)) if np.isfinite(cc).any() else None
            item["c_borrowed"] = bool(c_borrowed[c_trust].any())
        sv = surpr[rows]
        item["surprisal"] = _fnum(np.nanmax(sv)) if np.isfinite(sv).any() else None
        item["loop"] = float(loops[s["run"]])
        kind_raw = bool(raw_set[t.set[rows[0]]]) if len(raw_set) else False
        item["leak"] = bool(kind_raw and any(t.text[r].strip() in TEMPLATE for r in mem))
        b_trust = b_mem if by_b else rows
        bc = count[b_trust]
        item["count"] = int(np.nanmin(bc)) if np.isfinite(bc).any() else None
        item["borrowed"] = bool(borrowed[b_trust].any())
        um = units[b_mem if by_b else mem]
        item["units"] = int(np.nanmin(um)) if np.isfinite(um).any() else None
        others = [r for r in by_group[run_group[s["run"]]] if r != s["run"]]
        if others:
            lo, hi = s["start"] - o - RECUR_WINDOW, s["end"] - o + RECUR_WINDOW
            n = sum(any(a <= hi and lo <= e for a, e in gen_ranges.get(r, [])) for r in others)
            item["recurs"] = f"{n}/{len(others)}"
        else:
            item["recurs"] = None
        items.append(item)

    runs: dict[int, dict] = {}
    for it in items:
        e = runs.setdefault(it["run"], {"n_spans": 0, "top_b": None})
        e["n_spans"] += 1
        if it["b"] is not None and (e["top_b"] is None or it["b"] > e["top_b"]):
            e["top_b"] = it["b"]
    key = {"b": "b", "c": "c", "surprisal": "surprisal", "loop": "loop"}[sort]
    items.sort(key=lambda it: (it[key] is None, -(it[key] or 0.0), it["run"], it["start"]))
    finite_peak = np.isfinite(peak[ds.generated()]).any()
    unknown = bool(items) and not math.isfinite(overlap)
    return {"spans": items[:limit],
            "header": {"overlap": _fnum(overlap), "spearman": _fnum(rho),
                       "caution": bool(unknown or (math.isfinite(overlap) and overlap < CAUTION)),
                       "agreement_unknown": unknown,
                       "thresholds": {"b": tb, "c": tc}, "lens": c["lens"] if c is not None else None,
                       "n_spans": len(items)},
            "runs": runs,
            "reason": None if finite_peak else NO_B}


def span_detail(ds: Dataset, b: dict, c: dict | None, run: int, start: int, end: int,
                lens_text: Callable[[int], str], percentile: float = 99.0) -> dict:
    t = ds.tokens
    peak = _by_row(ds, b["rows"], b["peak"])
    tb = _threshold(ds, peak, percentile)
    b_idx = {int(r): i for i, r in enumerate(b["rows"])}
    c_idx = {int(r): i for i, r in enumerate(c["rows"])} if c is not None else {}
    toks, zs = [], []
    for r in np.flatnonzero((t.run == run) & (t.pos >= start) & (t.pos <= end) & ds.generated()):
        r = int(r)
        i = b_idx.get(r)
        z = b["z"][i] if i is not None else np.full(ds.n_points, np.nan)
        zs.append(z)
        e = {"pos": int(t.pos[r]), "text": t.text[r], "z": [_fnum(v) for v in z],
             "top1": None, "settle": None, "step": None, "norm": None}
        j = c_idx.get(r)
        if j is not None:
            e["top1"] = [lens_text(int(v)) for v in c["top1"][j]]
            e["settle"] = int(c["settle"][j])
            e["step"] = [_fnum(v) for v in c["step"][j]]
            e["norm"] = [_fnum(v) for v in c["norm"][j]]
        toks.append(e)
    zr = np.stack(zs) if zs else np.empty((0, ds.n_points))
    return {"tokens": toks, "break": _break_layer(zr, tb)}
