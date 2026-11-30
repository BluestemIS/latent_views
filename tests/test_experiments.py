import re
import pytest
from llm_common.corpus import SEEDS
from llm_common.runtime import MODELS

from latent_views.experiments import (
    PALETTE, estimate_tokens, expand_atlas, format_prompt, starters, validate,
)
from latent_views.store import ExperimentSpec, SetSpec


def test_expand_atlas():
    sets = expand_atlas({"animals": ["dolphin", "eagle"]}, "Write a short paragraph about {item}.")
    assert sets[0].name == "animals" and sets[0].prompts[1] == "Write a short paragraph about eagle."
    assert sets[0].items == ["dolphin", "eagle"]


def test_starters_shapes():
    s = starters("unsloth/Qwen3.5-2B")
    assert s["persona"].type == "behavior" and len(s["persona"].sets) == 2
    assert s["persona"].sets[0].prompts == s["persona"].sets[1].prompts
    assert len(s["atlas"].sets) == 8 and all(len(x.prompts) == 20 for x in s["atlas"].sets)
    topics = next(x for x in s["discovery"].sets if x.name == "topics")
    assert topics.kind == "raw" and set(SEEDS) <= set(topics.prompts)
    assert len(set(topics.prompts)) >= 95
    assert len([x for x in s["discovery"].sets if x.kind == "chat"]) == 10


def test_starter_details():
    s = starters("unsloth/Qwen3.5-2B")
    p = s["persona"]
    assert p.sets[0].system == "You are a pirate. Always speak like a pirate." and p.sets[1].system is None
    assert (p.samples, p.max_new_tokens) == (4, 64) and len(p.sets[0].prompts) == 20
    d = s["discovery"]
    assert d.max_new_tokens == 128 and d.samples == 2
    topics = next(x for x in d.sets if x.name == "topics")
    assert all(topics.prompts.count(x) == 2 for x in set(topics.prompts))
    assert any("\n" in x for x in topics.prompts) and not any("\\n" in x for x in topics.prompts)
    assert len({x.color for x in d.sets}) == len(d.sets)
    assert s["atlas"].samples == 1 and s["atlas"].sets[0].items[0] in s["atlas"].sets[0].prompts[0]


class WordTemplate:
    """A tokenizer stand-in whose chat template wraps each message in two marker words (one token per word)."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return " ".join(f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages) + " <assistant>"


def test_estimate_tokens_counts_the_formatted_prompt():
    tok = WordTemplate()
    count = lambda s, p: len(format_prompt(tok, s, p).split())
    raw = ExperimentSpec("e", "discovery", "m", [SetSpec("g", "#000", ["a b", "c"], kind="raw")], samples=2,
                         max_new_tokens=10)
    assert estimate_tokens(raw, count) == 2 * (2 + 10) + 2 * (1 + 10)  # raw: the text alone
    chat = ExperimentSpec("e", "behavior", "m", [SetSpec("A", "#000", ["a b"], system="be a pirate"),
                                                 SetSpec("B", "#000", ["a b"])], samples=1, max_new_tokens=10)
    # A: <system> be a pirate </system> <user> a b </user> <assistant> = 10; B: <user> a b </user> <assistant> = 5
    assert estimate_tokens(chat, count) == (10 + 10) + (5 + 10)


@pytest.mark.parametrize("mutate, phrase", [
    (lambda s: s.sets[0].prompts.append(""), "empty prompt"),
    (lambda s: setattr(s.sets[1], "name", s.sets[0].name), "unique"),
    (lambda s: s.sets.pop(), "exactly 2 sets"),
    (lambda s: setattr(s, "samples", 0), "samples"),
    (lambda s: s.sets[0].prompts.append("x " * 600), "512 tokens"),
    (lambda s: setattr(s, "name", " "), "name"),
    (lambda s: setattr(s, "max_new_tokens", 513), "max_new_tokens"),
    (lambda s: setattr(s, "temperature", 2.5), "temperature"),
    (lambda s: setattr(s, "model", "nope"), "model"),
    (lambda s: setattr(s.sets[0], "items", ["a"]), "items"),
    (lambda s: setattr(s.sets[0], "prompts", []), "at least one prompt"),
])
def test_validate_rejects(mutate, phrase):
    spec = starters("unsloth/Qwen3.5-2B")["persona"]; mutate(spec)
    errs = validate(spec, lambda p: len(p.split()), MODELS)
    assert any(phrase in e for e in errs)


def test_validate_set_count():
    spec = starters("unsloth/Qwen3.5-2B")["atlas"]
    spec.sets = spec.sets * 3
    assert any("1 to 20 sets" in e for e in validate(spec, len, MODELS))


def test_validate_accepts_starters():
    for spec in starters("unsloth/Qwen3.5-2B").values():
        assert validate(spec, lambda p: len(p.split()), MODELS) == []


def test_validate_names_offender():
    spec = starters("unsloth/Qwen3.5-2B")["persona"]
    spec.sets[1].name = spec.sets[0].name
    spec.sets[1].prompts[3] = ""; spec.samples = 0
    errs = " ".join(validate(spec, len, MODELS))
    assert "'A'" in errs and "prompt number 4" in errs and "(got 0)" in errs


def test_data_files():
    import json
    from importlib import resources
    d = resources.files("latent_views") / "data"
    modes = json.loads((d / "mode_prompts.json").read_text())
    assert list(modes) == ["factual", "unanswerable", "ambiguous", "should-refuse", "opinion",
                           "step-by-step", "casual", "creative", "correct-the-user", "multi-part"]
    assert all(len(v) == 10 and len(set(v)) == 10 for v in modes.values())
    atlas = json.loads((d / "atlas_groups.json").read_text())
    assert list(atlas) == ["animals", "countries", "cities", "emotions", "numbers", "foods", "tools",
                           "programming languages"]
    assert all(len(v) == 20 and len(set(v)) == 20 for v in atlas.values())


def test_palette():
    assert len(PALETTE) == 12 and len(set(PALETTE)) == 12


@pytest.mark.gpu
def test_format_prompt_gpu(rt):
    s = SetSpec("a", "#000", ["Hello there"], system="You are a pirate.")
    chat = format_prompt(rt.tok, s, "Hello there")
    assert "You are a pirate." in chat and "Hello there" in chat
    assert chat.rstrip().endswith("<think>\n\n</think>") or "assistant" in chat[chat.index("Hello there"):]
    assert chat.index("You are a pirate.") < chat.index("Hello there")
    nosys = format_prompt(rt.tok, SetSpec("b", "#000", ["Hi"]), "Hi")
    assert "pirate" not in nosys
    raw = SetSpec("r", "#000", ["The history of"], kind="raw")
    assert format_prompt(rt.tok, raw, "The history of") == "The history of"


def test_set_colors_never_repeat():
    from latent_views.experiments import set_color
    colors = [set_color(i) for i in range(40)]
    assert colors[:12] == PALETTE and len(set(colors)) == 40
    assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in colors)  # what the server accepts
    big = expand_atlas({f"g{i}": ["x"] for i in range(20)}, "{item}")
    assert len({s.color for s in big}) == 20
