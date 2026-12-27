"""Capture the residual stream at every readout point for every token while the model generates.

Readout points: 0 is the embedding output, l + 1 is the output of decoder layer l. The state stored for a token is
the residual stream at that token's position (the forward pass that consumes it), so a generated token's last-layer
state predicts the token after it.

Batches are left-padded and every forward gets explicit position ids (counted over real tokens only), so a padded
row's positions, rotary phases and states match the same prompt run alone. Linear-attention (Gated DeltaNet) layers
zero their padded inputs in the prefill, which leaves their conv and recurrent states exactly as without padding.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from latent_views.experiments import format_prompt
from latent_views.store import Store, TokenRow


@dataclass
class RunCapture:
    token_ids: list[int]  # prompt tokens, then generated tokens (stop token excluded)
    n_prompt: int
    probs: list[float]  # one per generated token, under the untempered softmax
    states: np.ndarray  # [n_points, len(token_ids), d_model] float16


def n_points(rt) -> int:
    return len(rt.layers) + 1


def d_model(rt) -> int:
    cfg = rt.model.config
    return getattr(cfg, "text_config", cfg).hidden_size


REPLACEMENT = "\ufffd"
WINDOW = 8  # tokens of context decoded before each token: more than a character ever spans


def token_texts(tok, ids: list[int]) -> list[str]:
    """The text each token adds to the decoded sequence. A character whose bytes are split over several tokens (an
    emoji, many CJK characters) belongs to the token that completes it; the tokens before it get "" (decoding them
    alone would give the replacement character). The texts join to the decoded sequence."""
    out = []
    prev_with_it: str | None = None
    for i in range(len(ids)):
        j = max(0, i - WINDOW)
        if j == 0 and prev_with_it is not None:
            before = prev_with_it.rstrip(REPLACEMENT)
        else:
            before = tok.decode(ids[j:i]).rstrip(REPLACEMENT)  # an unfinished character at the end is not text yet
        with_it = tok.decode(ids[j:i + 1])
        prev_with_it = with_it if j == 0 else None
        if with_it.startswith(before):
            text = with_it[len(before):]
        else:  # decoding is not prefix-stable here (rare): fall back to the token alone
            text = tok.decode([ids[i]])
        if text.endswith(REPLACEMENT) and i < len(ids) - 1:
            text = text.rstrip(REPLACEMENT)  # unfinished: the token that completes the character carries it
        out.append(text)
    return out


def stop_ids(tok) -> set[int]:
    ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return {i for i in ids if i is not None}


def _sample(logits: torch.Tensor, temperature: float, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """logits [B, V] -> (token ids [B], their probabilities under the untempered softmax [B])."""
    logits = logits.float()
    if temperature == 0:
        t = logits.argmax(-1)
    else:
        t = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator)[:, 0]
    p = torch.softmax(logits, -1).gather(1, t[:, None])[:, 0]
    return t, p


def generate_batch(rt, texts: list[str], max_new_tokens: int, temperature: float,
                   generator: torch.Generator) -> list[RunCapture]:
    tok, model, dev = rt.tok, rt.model, rt.dev
    stops = stop_ids(tok)
    P = n_points(rt)
    cur: list[torch.Tensor | None] = [None] * P

    def hook(k):
        def f(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cur[k] = h.to(torch.float16)
        return f

    with rt.lock, torch.inference_mode():
        old_side = tok.padding_side
        tok.padding_side = "left"
        try:
            enc = tok(texts, return_tensors="pt", padding=True)
        finally:
            tok.padding_side = old_side
        ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        B, L = ids.shape
        n_prompt = mask.sum(1).tolist()
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

        handles = [model.model.embed_tokens.register_forward_hook(hook(0))]
        handles += [layer.register_forward_hook(hook(l + 1)) for l, layer in enumerate(rt.layers)]
        try:
            pos = (mask.long().cumsum(-1) - 1).clamp_(min=0)
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            prefill = torch.stack(cur).cpu()  # [P, B, L, d], offloaded off GPU immediately
            cur[:] = [None] * P
            past, logits = out.past_key_values, out.logits[:, -1]
            next_pos = pos[:, -1:] + 1
            gen: list[list[int]] = [[] for _ in range(B)]
            probs: list[list[float]] = [[] for _ in range(B)]
            done = [False] * B
            steps: list[torch.Tensor] = []  # per decode step [P, B, d] on CPU
            for _ in range(max_new_tokens):
                t, p = _sample(logits, temperature, generator)
                t_l, p_l = t.tolist(), p.tolist()
                for b in range(B):
                    if done[b]:
                        continue
                    if t_l[b] in stops:
                        done[b] = True
                    else:
                        gen[b].append(t_l[b])
                        probs[b].append(p_l[b])
                if all(done):
                    break
                # every live row's new token gets its forward pass, including the last one sampled
                feed = torch.tensor([[pad_id if done[b] else t_l[b]] for b in range(B)], device=dev)
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                out = model(input_ids=feed, attention_mask=mask, position_ids=next_pos, past_key_values=past,
                            use_cache=True)
                steps.append(torch.stack(cur)[:, :, 0].cpu())
                cur[:] = [None] * P
                past, logits = out.past_key_values, out.logits[:, -1]
                next_pos = next_pos + 1
        finally:
            for h in handles:
                h.remove()
            cur[:] = [None] * P

        gen_states = torch.stack(steps, 2) if steps else prefill[:, :, :0]  # [P, B, S, d]
        caps = []
        for b in range(B):
            n, g = n_prompt[b], len(gen[b])
            st = torch.cat([prefill[:, b, L - n:], gen_states[:, b, :g]], 1)
            caps.append(RunCapture(ids[b, L - n:].tolist() + gen[b], n, probs[b], st.numpy()))
        return caps


def capture_experiment(rt, store: Store, eid: str, progress: Callable[[int, int], None] = lambda done, total: None,
                       batch_size: int = 16) -> None:
    spec = store.spec(eid)
    runs = [(si, pi, k, format_prompt(rt.tok, s, p))
            for si, s in enumerate(spec.sets) for pi, p in enumerate(s.prompts) for k in range(spec.samples)]
    total = len(runs)
    with rt.lock:
        generator = torch.Generator(rt.dev).manual_seed(spec.seed)
        w = store.writer(eid)
        try:
            for start in range(0, total, batch_size):
                batch = runs[start:start + batch_size]
                caps = generate_batch(rt, [r[3] for r in batch], spec.max_new_tokens, spec.temperature, generator)
                for j, ((si, pi, k, _), cap) in enumerate(zip(batch, caps)):
                    run = start + j
                    texts = token_texts(rt.tok, cap.token_ids)
                    rows = [TokenRow(run, si, pi, k, i, i < cap.n_prompt, t, texts[i],
                                     float("nan") if i < cap.n_prompt else cap.probs[i - cap.n_prompt])
                            for i, t in enumerate(cap.token_ids)]
                    w.append(rows, cap.states, flush=False)
                w.flush()
                progress(start + len(batch), total)
        finally:
            w.close()
