"""One experiment, plus the experiments it pools, as one token table and per-layer state matrices.

The experiment comes first, then each pooled experiment in `spec.pool` order. Runs and sets are renumbered so they
stay unique across sources: the experiment's own run and set ids are unchanged, a pooled experiment's are offset by
the runs and sets before it. `sets` lists every source's sets in that order. Hand labels are the experiment's own,
so their run ids refer to it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from latent_views.store import ExperimentSpec, SetSpec, Store, Tokens


class DatasetError(Exception):
    pass


@dataclass
class PooledTokens(Tokens):
    source: np.ndarray  # index into Dataset.sources


def _check(store: Store, eid: str, what: str, require_done: bool = True) -> tuple[ExperimentSpec, dict]:
    if not (store.root / eid / "experiment.json").exists():
        raise DatasetError(f"{what} '{eid}' does not exist (it may have been deleted).")
    try:
        spec, meta = store.spec(eid), store.meta(eid)
    except (ValueError, KeyError, TypeError, OSError) as e:
        raise DatasetError(f"{what} '{eid}' is unreadable ({e}).") from e
    if require_done and meta["status"] != "done":
        raise DatasetError(f"{what} '{eid}' is {meta['status']}, not done, so it cannot be analysed.")
    return spec, meta


class Dataset:
    def __init__(self, store: Store, sources: list[str], spec: ExperimentSpec, sets: list[SetSpec],
                 tokens: PooledTokens, n_points: int, d_model: int, set_groups: list[list[str]], labels: list[dict]):
        self.store, self.sources, self.spec, self.sets, self.tokens = store, sources, spec, sets, tokens
        self.n_points, self.d_model, self.labels = n_points, d_model, labels
        self._set_groups = set_groups  # per set, per prompt index: the held-out key (prompt text, or atlas item)
        self._cache: tuple[int, np.ndarray] | None = None

    @classmethod
    def open(cls, store: Store, eid: str, require_done: bool = True) -> Dataset:
        """require_done=False opens the experiment itself whatever its status (the job analyses it before marking
        it done); pooled experiments must always be done."""
        spec, meta = _check(store, eid, "Experiment", require_done)
        specs, metas = [spec], [meta]
        for pid in spec.pool:
            if pid == eid or pid in spec.pool[:spec.pool.index(pid)]:
                raise DatasetError(f"Pooled experiment '{pid}' is listed twice.")
            ps, pm = _check(store, pid, "Pooled experiment")
            if ps.model != spec.model:
                raise DatasetError(f"Pooled experiment '{pid}' ran on {ps.model}, not {spec.model}.")
            if (pm["n_points"], pm["d_model"]) != (meta["n_points"], meta["d_model"]):
                raise DatasetError(f"Pooled experiment '{pid}' has {pm['n_points']} points of size {pm['d_model']}, "
                                   f"not {meta['n_points']} of size {meta['d_model']}.")
            specs.append(ps)
            metas.append(pm)
        sources = [eid] + list(spec.pool)
        parts, sets, set_groups = [], [], []
        run_off = 0
        for i, (sid, s) in enumerate(zip(sources, specs)):
            t = store.tokens(sid)
            if len(t) != metas[i]["n_tokens"]:
                raise DatasetError(f"Experiment '{sid}' has {len(t)} token rows but {metas[i]['n_tokens']} states.")
            n_runs = sum(len(x.prompts) for x in s.sets) * s.samples
            parts.append((t, run_off, len(sets), i))
            for x in s.sets:
                use_items = s.type == "atlas" and x.items is not None
                set_groups.append([x.items[j] if use_items and x.items[j] is not None else p
                                   for j, p in enumerate(x.prompts)])
            sets.extend(s.sets)
            run_off += max(n_runs, int(t.run.max()) + 1 if len(t) else 0)

        def cat(name, f=lambda a, p: a):
            return np.concatenate([f(getattr(t, name), p) for t, *p in parts]) if parts else np.empty(0)
        tokens = PooledTokens(
            run=cat("run", lambda a, p: a + p[0]).astype(np.int32),
            set=cat("set", lambda a, p: a + p[1]).astype(np.int32),
            prompt=cat("prompt"), sample=cat("sample"), pos=cat("pos"), token_id=cat("token_id"),
            is_prompt=cat("is_prompt"), prob=cat("prob"), text=[x for t, *_ in parts for x in t.text],
            source=np.concatenate([np.full(len(t), p[2], np.int32) for t, *p in parts]))
        return cls(store, sources, spec, sets, tokens, meta["n_points"], meta["d_model"], set_groups,
                   store.labels(eid))

    def layer(self, k: int) -> np.ndarray:
        """float32 [n_tokens, d] states at readout point k. The last one read is kept: do not modify it."""
        if self._cache is None or self._cache[0] != k:
            self._cache = None  # free the previous one before reading the next
            X = np.empty((len(self.tokens), self.d_model), np.float32)
            i = 0
            for sid in self.sources:
                L = self.store.layer(sid, k)
                X[i:i + len(L)] = L
                i += len(L)
            self._cache = (k, X)
        return self._cache[1]

    def generated(self) -> np.ndarray:
        return ~self.tokens.is_prompt

    def group_of_row(self) -> np.ndarray:
        """Per row, an int id for (set, prompt text), or (set, item) for atlas sets: one prompt of one set."""
        return self._ids([(s, self._set_groups[s][p]) for s, p in zip(self.tokens.set.tolist(),
                                                                       self.tokens.prompt.tolist())])

    def holdout_of_row(self) -> np.ndarray:
        """Per row, an int id for the prompt text (atlas: the item) alone, whatever the set: the unit a held-out split
        keeps together. A behavior experiment asks the same questions in both sets; holding out a question in one set
        while its twin in the other set trains would let the classifier learn the question and score below chance."""
        return self._ids([self._set_groups[s][p] for s, p in zip(self.tokens.set.tolist(),
                                                                  self.tokens.prompt.tolist())])

    @staticmethod
    def _ids(keys: list) -> np.ndarray:
        ids: dict = {}
        return np.array([ids.setdefault(k, len(ids)) for k in keys], dtype=np.int64)

    def label_mask(self, label: dict) -> np.ndarray:
        """Rows whose (run, pos) fall in any of the label's spans [run, start, end] (end inclusive)."""
        t, m = self.tokens, np.zeros(len(self.tokens), bool)
        for run, start, end in label["spans"]:
            m |= (t.run == run) & (t.pos >= start) & (t.pos <= end)
        return m
