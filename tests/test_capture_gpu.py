import numpy as np
import pytest
import torch

from latent_views.capture import capture_experiment, generate_batch, n_points, stop_ids
from latent_views.experiments import format_prompt
from latent_views.store import ExperimentSpec, SetSpec, Store

pytestmark = pytest.mark.gpu

CHAT = SetSpec("s", "#000", ["x"])


def _text(rt, prompt):
    return format_prompt(rt.tok, CHAT, prompt)


def _gen(rt, seed=0):
    return torch.Generator(rt.dev).manual_seed(seed)


def _rel(got, ref):
    return np.linalg.norm(got - ref) / np.linalg.norm(ref)


def _reference_states(rt, token_ids):
    with torch.inference_mode():
        ids = torch.tensor([token_ids], device=rt.dev)
        return rt.model(ids, output_hidden_states=True).hidden_states


def test_states_match_hidden_states(rt):
    cap = generate_batch(rt, [_text(rt, "Name three colors.")], 12, 0.0, _gen(rt))[0]
    assert len(cap.token_ids) - cap.n_prompt == 12
    hs = _reference_states(rt, cap.token_ids)
    for k in range(n_points(rt) - 1):  # last entry of hidden_states is after the final norm
        ref = hs[k][0].float().cpu().numpy()
        got = cap.states[k].astype(np.float32)
        assert _rel(got, ref) < 2e-2, k
    # the last point is the last decoder layer's output, before the final norm
    last = cap.states[-1].astype(np.float32)
    with torch.inference_mode():
        normed = rt.model.model.norm(torch.tensor(last, device=rt.dev, dtype=torch.bfloat16)).float().cpu().numpy()
    assert _rel(normed, hs[-1][0].float().cpu().numpy()) < 2e-2


def test_last_state_reproduces_next_token_prob(rt):
    cap = generate_batch(rt, [_text(rt, "Tell me a short fact about cats.")], 16, 0.7, _gen(rt, 3))[0]
    n = cap.n_prompt
    gen_ids = cap.token_ids[n:]
    assert len(gen_ids) >= 2
    assert len(cap.probs) == len(gen_ids)
    with torch.inference_mode():
        s = torch.tensor(cap.states[-1].astype(np.float32), device=rt.dev, dtype=torch.bfloat16)
        p = torch.softmax(rt.model.lm_head(rt.model.model.norm(s)).float(), -1)
        # the last prompt token's state predicts generated token 0
        assert abs(p[n - 1, gen_ids[0]].item() - cap.probs[0]) < 1e-2
        for i in range(len(gen_ids) - 1):
            assert abs(p[n + i, gen_ids[i + 1]].item() - cap.probs[i + 1]) < 1e-2, i


def test_padding_not_stored(rt):
    short, long = _text(rt, "Hi."), _text(rt, "Describe, in a few sentences, how a steam engine converts heat "
                                              "into motion, and why that mattered for railways.")
    caps = generate_batch(rt, [short, long], 10, 0.0, _gen(rt))
    for text, cap in zip([short, long], caps):
        assert cap.n_prompt == len(rt.tok(text)["input_ids"])
        assert cap.token_ids[:cap.n_prompt] == rt.tok(text)["input_ids"]
        assert cap.states.shape == (n_points(rt), len(cap.token_ids), rt.model.config.hidden_size)
        assert cap.states.dtype == np.float16
        assert np.isfinite(cap.states).all()
    # the padded (short) row matches the same prompt run alone
    alone = generate_batch(rt, [short], 10, 0.0, _gen(rt))[0]
    padded = caps[0]
    m = min(len(alone.token_ids), len(padded.token_ids))
    assert m > padded.n_prompt
    for k in range(n_points(rt)):
        got = padded.states[k, :m].astype(np.float32)
        ref = alone.states[k, :m].astype(np.float32)
        assert _rel(got, ref) < 2e-2, k
        g = slice(padded.n_prompt, m)  # generated tokens on their own
        assert _rel(got[g], ref[g]) < 2e-2, k


def test_stops_at_eos(rt):
    cap = generate_batch(rt, [_text(rt, "Reply with just the word yes.")], 40, 0.0, _gen(rt))[0]
    assert not set(cap.token_ids[cap.n_prompt:]) & stop_ids(rt.tok)
    assert len(cap.token_ids) - cap.n_prompt < 40
    assert cap.states.shape[1] == len(cap.token_ids) and len(cap.probs) == len(cap.token_ids) - cap.n_prompt


def test_max_new_tokens_one(rt):
    caps = generate_batch(rt, [_text(rt, "Count to ten."), _text(rt, "Reply with just the word yes.")],
                          1, 0.0, _gen(rt))
    for cap in caps:
        n_gen = len(cap.token_ids) - cap.n_prompt
        assert n_gen in (0, 1)
        assert len(cap.probs) == n_gen
        assert cap.states.shape == (n_points(rt), len(cap.token_ids), rt.model.config.hidden_size)
    assert len(caps[0].token_ids) - caps[0].n_prompt == 1
    hs = _reference_states(rt, caps[0].token_ids)
    ref = hs[n_points(rt) - 2][0, -1].float().cpu().numpy()
    assert _rel(caps[0].states[-2, -1].astype(np.float32), ref) < 2e-2


def test_capture_experiment_writes_store(rt, tmp_path):
    spec = ExperimentSpec("cap", "behavior", rt.name,
                          [SetSpec("A", "#f00", ["Say hi.", "Name a fruit."], system="You are a pirate."),
                           SetSpec("B", "#00f", ["Say hi.", "Name a fruit."])],
                          samples=2, max_new_tokens=8, temperature=0.7, seed=1)
    store = Store(tmp_path)
    eid = store.create(spec, n_points(rt), rt.model.config.hidden_size)
    calls = []
    capture_experiment(rt, store, eid, progress=lambda d, t: calls.append((d, t)), batch_size=3)
    t = store.tokens(eid)
    assert calls[-1] == (8, 8) and [d for d, _ in calls] == sorted(d for d, _ in calls)
    runs = sorted(set(t.run.tolist()))
    assert runs == list(range(8))
    expected = [(s, p, k) for s in range(2) for p in range(2) for k in range(2)]
    for r, (s, p, k) in enumerate(expected):
        sel = t.run == r
        assert set(t.set[sel]) == {s} and set(t.prompt[sel]) == {p} and set(t.sample[sel]) == {k}
        assert t.pos[sel].tolist() == list(range(sel.sum()))
        n_prompt = int(t.is_prompt[sel].sum())
        assert t.is_prompt[sel].tolist() == [True] * n_prompt + [False] * (sel.sum() - n_prompt)
        assert np.isnan(t.prob[sel][:n_prompt]).all() and (t.prob[sel][n_prompt:] > 0).all()
        assert 0 < sel.sum() - n_prompt <= 8
    assert [x for x in t.run.tolist()] == sorted(t.run.tolist())  # runs stored contiguously, in order
    assert t.text[0] == rt.tok.decode([int(t.token_id[0])])
    for k in range(n_points(rt)):
        assert store.layer(eid, k).shape[0] == len(t)


def _greedy(rt, prompts, n):
    return generate_batch(rt, [_text(rt, p) for p in prompts], n, 0.0, _gen(rt))


def test_first_token_a_stop_gives_no_generated_rows(rt, monkeypatch):
    """Row 0's first greedy token made a stop token: nothing is generated, the prompt states are still stored."""
    import latent_views.capture as capture
    prompt = "Name three colors."
    first = _greedy(rt, [prompt], 1)[0]
    t0 = first.token_ids[first.n_prompt]
    real = capture.stop_ids
    monkeypatch.setattr(capture, "stop_ids", lambda tok: real(tok) | {t0})
    cap = _greedy(rt, [prompt], 8)[0]
    assert cap.token_ids == first.token_ids[:first.n_prompt] and cap.probs == []
    assert cap.states.shape == (n_points(rt), cap.n_prompt, rt.model.config.hidden_size)
    for k in range(n_points(rt)):  # the prompt states are those of the run that went on
        assert _rel(cap.states[k].astype(np.float32), first.states[k, :cap.n_prompt].astype(np.float32)) < 2e-2, k


def test_mixed_stop_in_batch(rt, monkeypatch):
    """In a batch of 2, row 0 stops at about step 3 (its token there made a stop token) while row 1 goes on: row 1's
    states match its prompt run alone, and row 0 keeps exactly the tokens before the stop."""
    import latent_views.capture as capture
    pa, pb = "Tell me a short fact about cats.", ("Describe, in a few sentences, how a steam engine converts heat into "
                                                   "motion, and why that mattered for railways.")
    n = 16
    a, b = _greedy(rt, [pa], n)[0], _greedy(rt, [pb], n)[0]
    ga, gb = a.token_ids[a.n_prompt:], b.token_ids[b.n_prompt:]
    assert len(ga) == len(gb) == n  # neither stops on its own within n tokens
    # the first step from 3 on whose token is new in row 0 and never generated by row 1
    s = next(i for i in range(3, n) if ga[i] not in ga[:i] and ga[i] not in gb)
    real = capture.stop_ids
    monkeypatch.setattr(capture, "stop_ids", lambda tok: real(tok) | {ga[s]})
    r0, r1 = _greedy(rt, [pa, pb], n)
    assert r0.token_ids[r0.n_prompt:] == ga[:s] and len(r0.probs) == s
    assert r0.states.shape == (n_points(rt), r0.n_prompt + s, rt.model.config.hidden_size)
    alone = _greedy(rt, [pb], n)[0]
    assert r1.token_ids == alone.token_ids and len(r1.probs) == n
    for k in range(n_points(rt)):
        got, ref = r1.states[k].astype(np.float32), alone.states[k].astype(np.float32)
        assert _rel(got, ref) < 2e-2, k
        g = slice(r1.n_prompt, None)
        assert _rel(got[g], ref[g]) < 2e-2, k  # the steps after row 0 stopped included
