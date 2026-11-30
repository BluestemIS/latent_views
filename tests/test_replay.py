import json
import threading
from types import SimpleNamespace

import pytest

from latent_views import replay
from latent_views.replay import check_replay, replay_spec

MODEL = "unsloth/Qwen3.5-2B"


def _decode(ids):
    return "".join(f"t{i - 100}" for i in ids)


def rt_for(name="other/model", vocab=1000, decode=_decode, d=16, n_layers=3):
    return SimpleNamespace(name=name, lock=threading.RLock(), layers=[None] * n_layers,
                           model=SimpleNamespace(config=SimpleNamespace(hidden_size=d)),
                           tok=_Tok(vocab, decode))


class _Tok:
    def __init__(self, vocab, decode):
        self.vocab, self.decode = vocab, decode

    def __len__(self):
        return self.vocab


def _set(store, eid, **kw):
    doc = store._read(eid)
    for k, v in kw.items():
        (doc["spec"] if k in doc["spec"] else doc["meta"])[k] = v
    store._write(eid, doc)


def test_clean_source_allowed(synthetic_store):
    store, eid, _ = synthetic_store
    assert check_replay(rt_for(), store, eid) == []


@pytest.mark.parametrize("change,rt_kw,phrase", [
    (dict(status="running"), {}, "not done"),
    (dict(replay_of="x"), {}, "itself a replay"),
    (dict(pool=["x"]), {}, "pools"),
    ({}, dict(name=MODEL), "own model"),
    ({}, dict(vocab=105), "token ids"),
    ({}, dict(decode=lambda ids: "zz"), "decodes"),
])
def test_check_replay_refusals(synthetic_store, change, rt_kw, phrase):
    store, eid, _ = synthetic_store
    _set(store, eid, **change)
    got = check_replay(rt_for(**rt_kw), store, eid)
    assert len(got) == 1 and phrase in got[0]


def test_refuses_when_disk_short(synthetic_store, monkeypatch):
    store, eid, _ = synthetic_store
    monkeypatch.setattr(replay, "free_bytes", lambda p: replay.RESERVE_BYTES + 10)
    got = check_replay(rt_for(), store, eid)
    assert len(got) == 1 and "disk" in got[0]


def test_replay_spec_fields(synthetic_store):
    store, eid, _ = synthetic_store
    src = store.spec(eid)
    s = replay_spec(rt_for(), store, eid)
    assert s.name == "replay: " + src.name and s.model == "other/model" and s.replay_of == eid and s.pool == []
    assert (s.type, s.samples, s.max_new_tokens, s.temperature, s.seed) == \
        (src.type, src.samples, src.max_new_tokens, src.temperature, src.seed)
    assert s.sets == src.sets


def test_check_replay_accepts_character_split_stored_as_replacement(synthetic_store):
    """Experiments captured before token_texts decoded runs stored U+FFFD for a character split over tokens; the
    server repairs those in memory, so replaying them must not be refused for it."""
    store, eid, _ = synthetic_store
    path = store.root / eid / "tokens.jsonl"
    docs = [json.loads(x) for x in path.read_text().splitlines()]
    first = [d for d in docs if d["run"] == 0 and d["pos"] in (3, 4)]
    assert len(first) == 2

    def rewrite(texts):
        for d, x in zip(first, texts):
            d["text"] = x
        path.write_text("".join(json.dumps(d) + "\n" for d in docs))

    rewrite(["\ufffd", "\ufffd"])
    assert check_replay(rt_for(), store, eid) == []
    rewrite(["\ufffd", "XX"])  # a real mismatch next to a replacement character is still refused
    got = check_replay(rt_for(), store, eid)
    assert len(got) == 1 and "decodes" in got[0]


def test_same_text_is_linear_and_exact():
    import time
    from latent_views.replay import _same_text
    mid = "x" * 250
    for k in (10, 40):
        stored = "Party " + "� " * k + mid + "end."
        ours = "Party " + "😀 " * k + mid + "end!"  # differs in the last character
        t0 = time.time()
        assert not _same_text(stored, ours)
        assert time.time() - t0 < 0.5
        assert _same_text(stored, "Party " + "😀 " * k + mid + "end.")
        assert not _same_text(stored, "Party " + "😀 " * (k - 1) + mid + "end.")  # a part is missing
    assert _same_text("�", "😀") and _same_text("a��b", "a😀b") and _same_text("a�b", "ab")
    assert not _same_text("ab�", "a") and not _same_text("�ab", "ab"[:1])
