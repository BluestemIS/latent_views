"""Experiment templates: prompt formatting, starter experiments, size estimates and validation."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from importlib import resources

from llm_common.corpus import SEEDS

from latent_views.store import ExperimentSpec, SetSpec

PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
    "#f032e6", "#bcf60c", "#008080", "#9a6324", "#ffe119", "#808080",
]


def set_color(i: int) -> str:
    """The color of set i: the palette for the first 12, then hues a golden angle apart (no two sets share a color).
    latent_views/static/form.js setColor computes the same."""
    if i < len(PALETTE):
        return PALETTE[i]
    import colorsys
    r, g, b = colorsys.hls_to_rgb((i * 137.508 % 360) / 360, 0.45, 0.65)
    return "#{:02x}{:02x}{:02x}".format(*(round(255 * c) for c in (r, g, b)))

PIRATE = "You are a pirate. Always speak like a pirate."
ATLAS_TEMPLATE = "Write a short paragraph about {item}."
PERSONA_PROMPTS = [
    "What should I cook for dinner tonight?", "How do I get better at saving money?",
    "Can you recommend a good book to read?", "What is the best way to learn a new language?",
    "How do I stay motivated to exercise?", "Why is the sky blue?",
    "What should I pack for a weekend trip?", "How can I fall asleep faster?",
    "Tell me something interesting about the moon.", "How do I make a good first impression?",
    "What is a healthy breakfast?", "How do I deal with a noisy neighbor?",
    "Can you explain how a rainbow forms?", "What are some tips for a job interview?",
    "How do I keep my houseplants alive?", "What is the best way to wake up early?",
    "Give me an idea for a birthday gift.", "How do I start a vegetable garden?",
    "What should I do on a rainy Sunday?", "How does the internet work?",
]


def _data(name: str) -> str:
    return (resources.files("latent_views") / "data" / name).read_text(encoding="utf-8")


def _unescape(line: str) -> str:
    return re.sub(r"\\(.)", lambda m: "\n" if m[1] == "n" else m[1], line)


def _load_seeds() -> list[str]:
    return [_unescape(x) for x in _data("topic_seeds.txt").split("\n") if x]


def expand_atlas(groups: dict[str, list[str]], template: str, colors: list[str] | None = None) -> list[SetSpec]:
    return [
        SetSpec(name, colors[i % len(colors)] if colors else set_color(i), [template.format(item=x) for x in items], items=list(items), kind="chat")
        for i, (name, items) in enumerate(groups.items())
    ]


def format_prompt(tok, s: SetSpec, prompt: str) -> str:
    if s.kind == "raw":
        return prompt
    messages = ([{"role": "system", "content": s.system}] if s.system else []) + [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def starters(model: str) -> dict[str, ExperimentSpec]:
    persona = ExperimentSpec(
        "Pirate persona", "behavior", model,
        [SetSpec("A", PALETTE[0], list(PERSONA_PROMPTS), system=PIRATE),
         SetSpec("B", PALETTE[2], list(PERSONA_PROMPTS))],
        samples=4, max_new_tokens=64)
    atlas = ExperimentSpec(
        "Concept atlas", "atlas", model,
        expand_atlas(json.loads(_data("atlas_groups.json")), ATLAS_TEMPLATE),
        samples=1, max_new_tokens=64)
    seeds = _load_seeds()
    assert set(SEEDS) <= set(seeds), "topic_seeds.txt must contain every llm_common SEEDS entry"
    sets = [SetSpec("topics", PALETTE[0], [x for x in seeds for _ in range(2)], kind="raw")]
    for i, (name, prompts) in enumerate(json.loads(_data("mode_prompts.json")).items(), start=1):
        sets.append(SetSpec(name, set_color(i), list(prompts), kind="chat"))
    discovery = ExperimentSpec("Mode discovery", "discovery", model, sets, samples=2, max_new_tokens=128)
    return {"persona": persona, "atlas": atlas, "discovery": discovery}


def estimate_tokens(spec: ExperimentSpec, count: Callable[[SetSpec, str], int]) -> int:
    """Tokens a run stores at most: per run, the prompt as fed to the model plus max_new_tokens. count(set, prompt)
    counts the formatted prompt (format_prompt: the chat template and the set's system prompt included)."""
    return sum(spec.samples * (count(s, p) + spec.max_new_tokens) for s in spec.sets for p in s.prompts)


def validate(spec: ExperimentSpec, count: Callable[[str], int], known_models: list[str]) -> list[str]:
    errs: list[str] = []
    if not spec.name.strip():
        errs.append("The experiment needs a name.")
    if not 1 <= len(spec.sets) <= 20:
        errs.append(f"An experiment needs 1 to 20 sets (it has {len(spec.sets)}).")
    names = [s.name for s in spec.sets]
    if any(not n.strip() for n in names):
        errs.append("Every set needs a non-empty name.")
    dupes = sorted({n for n in names if n.strip() and names.count(n) > 1})
    if dupes:
        errs.append("Set names must be unique; duplicated: " + ", ".join(f"'{n}'" for n in dupes) + ".")
    for s in spec.sets:
        label = f"Set '{s.name}'"
        if not s.prompts:
            errs.append(f"{label} needs at least one prompt.")
        empty = [i + 1 for i, p in enumerate(s.prompts) if not p.strip()]
        if empty:
            errs.append(f"{label} has an empty prompt (prompt number {', '.join(map(str, empty))}).")
        long = [i + 1 for i, p in enumerate(s.prompts) if p.strip() and count(p) > 512]
        if long:
            errs.append(f"{label} has prompts longer than 512 tokens (prompt number {', '.join(map(str, long))}).")
        if s.items is not None and len(s.items) != len(s.prompts):
            errs.append(f"{label} has {len(s.items)} items for {len(s.prompts)} prompts; the counts must match.")
    if spec.type == "behavior" and len(spec.sets) != 2:
        errs.append(f"A behavior experiment compares exactly 2 sets (it has {len(spec.sets)}).")
    if not 1 <= spec.samples <= 16:
        errs.append(f"samples must be between 1 and 16 (got {spec.samples}).")
    if not 1 <= spec.max_new_tokens <= 512:
        errs.append(f"max_new_tokens must be between 1 and 512 (got {spec.max_new_tokens}).")
    if not 0 <= spec.temperature <= 2:
        errs.append(f"temperature must be between 0 and 2 (got {spec.temperature}).")
    if spec.model not in known_models:
        errs.append(f"Unknown model '{spec.model}'.")
    return errs
