"""Replay: a teacher-forced copy of another model's experiment.

The replaying model reads exactly the tokens the source experiment holds (prompt and generated) in one forward pass per
run, and its residual stream at every readout point is stored like a capture's. Rows keep the source's run, set,
prompt, sample, pos, token_id, is_prompt and text; prob is NaN (this model did not choose the tokens).
"""
from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import torch

from latent_views.capture import REPLACEMENT, d_model, n_points, token_texts
from latent_views.store import RESERVE_BYTES, ExperimentSpec, Store, TokenRow, disk_estimate, free_bytes


def _runs(store: Store, source: str) -> list[tuple[int, np.ndarray]]:
    """[(run id, row indices into the source's token table in pos order)] ascending by run."""
    t = store.tokens(source)
    order = np.lexsort((t.pos, t.run))
    runs = t.run[order]
    cuts = np.flatnonzero(np.diff(runs)) + 1
    return [(int(runs[g[0]]), g) for g in np.split(order, cuts) if len(g)]


def _same_text(stored: str, ours: str) -> bool:
    """A run's stored text against what this tokenizer decodes it to. Experiments captured before token_texts decoded
    whole runs store U+FFFD for a character split over tokens (the server repairs those in memory from its own
    tokenizer), so a run of replacement characters stands for any text."""
    if REPLACEMENT not in stored:
        return stored == ours
    parts = re.split(f"{REPLACEMENT}+", stored)
    first, last, middle = parts[0], parts[-1], parts[1:-1]
    if len(ours) < len(first) + len(last) or not ours.startswith(first) or not ours.endswith(last):
        return False
    pos, end = len(first), len(ours) - len(last)
    for part in middle:  # each part at its leftmost place after the previous one: linear, no backtracking
        i = ours.find(part, pos, end)
        if i < 0:
            return False
        pos = i + len(part)
    return True


def check_replay(rt, store: Store, source: str) -> list[str]:
    """The reasons this server's model cannot replay the source experiment, one sentence each (empty when it can)."""
    spec, meta = store.spec(source), store.meta(source)
    out = []
    if meta["status"] != "done":
        out.append("The source experiment is not done.")
    if spec.replay_of:
        out.append("The source experiment is itself a replay.")
    if spec.pool:
        out.append("The source experiment pools other experiments.")
    if spec.model == rt.name:
        out.append("The source experiment was captured by this server's own model.")
    t = store.tokens(source)
    vocab = len(rt.tok)
    if len(t) and int(t.token_id.max()) >= vocab:
        out.append(f"The source has token ids this model does not have (its vocabulary has {vocab}).")
    elif any(not _same_text("".join(t.text[i] for i in g), "".join(token_texts(rt.tok, [int(x) for x in t.token_id[g]])))
             for _, g in _runs(store, source)):
        out.append("This model's tokenizer decodes some of the source's tokens to different text.")
    need = disk_estimate(meta["n_tokens"], n_points(rt), d_model(rt))
    room = free_bytes(store.root) - RESERVE_BYTES
    if need > room:
        out.append(f"Not enough disk: the replay needs about {need / 1024**3:.1f} GiB and "
                   f"{max(room, 0) / 1024**3:.1f} GiB is free beyond the reserve.")
    return out


def replay_spec(rt, store: Store, source: str) -> ExperimentSpec:
    s = store.spec(source)
    return ExperimentSpec(name="replay: " + s.name, type=s.type, model=rt.name, sets=s.sets, samples=s.samples,
                          max_new_tokens=s.max_new_tokens, temperature=s.temperature, seed=s.seed, pool=[],
                          replay_of=source)


def replay_experiment(rt, store: Store, source: str, eid: str,
                      progress: Callable[[int, int], None] = lambda done, total: None, batch_size: int = 8) -> None:
    t = store.tokens(source)
    runs = _runs(store, source)
    total = len(runs)
    P = n_points(rt)
    cur: list[torch.Tensor | None] = [None] * P

    def hook(k):
        def f(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cur[k] = h.to(torch.float16)
        return f

    with rt.lock, torch.inference_mode():
        w = store.writer(eid)
        pad_id = rt.tok.pad_token_id if rt.tok.pad_token_id is not None else 0
        handles = [rt.model.model.embed_tokens.register_forward_hook(hook(0))]
        handles += [layer.register_forward_hook(hook(l + 1)) for l, layer in enumerate(rt.layers)]
        try:
            for start in range(0, total, max(1, batch_size)):
                batch = runs[start:start + max(1, batch_size)]
                lens = [len(g) for _, g in batch]
                L = max(lens)
                B = len(batch)
                ids = torch.full((B, L), pad_id, dtype=torch.long, device=rt.dev)
                mask = torch.zeros((B, L), dtype=torch.long, device=rt.dev)
                for b, (_, g) in enumerate(batch):
                    n = len(g)
                    ids[b, L - n:] = torch.from_numpy(t.token_id[g].astype(np.int64)).to(rt.dev)
                    mask[b, L - n:] = 1
                pos = (mask.cumsum(-1) - 1).clamp_(min=0)
                rt.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
                stacked = torch.stack(cur).cpu()  # [P, B, L, d]
                cur[:] = [None] * P
                for b, (run, g) in enumerate(batch):
                    n = len(g)
                    states = stacked[:, b, L - n:].numpy()  # [P, n, d] float16
                    rows = [TokenRow(run, int(t.set[i]), int(t.prompt[i]), int(t.sample[i]), int(t.pos[i]),
                                     bool(t.is_prompt[i]), int(t.token_id[i]), t.text[i], float("nan")) for i in g]
                    w.append(rows, states, flush=False)
                w.flush()
                progress(start + B, total)
        finally:
            for h in handles:
                h.remove()
            cur[:] = [None] * P
            w.close()
