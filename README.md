# latent_views

A web page for looking at a small LLM's latent space while it writes. It records the residual stream at every layer
for every token of a generation, keeps it on disk, and shows it as a map: each generation is a path of points
through a per-layer projection, with a slider over depth and the text linked both ways.

It answers three kinds of question:

- **Behaviors:** run the same prompts under two conditions (a system prompt against none, say) and see at which
  layers and at which point in the generation the states part ways.
- **Concepts:** run many prompts about named groups (animals, countries, emotions, …) and see where each group sits
  and how cleanly it separates, layer by layer.
- **Discovery:** cluster the states of broad, unaimed generations at every layer, keep only the clusters that
  survive a stability check, follow them through depth, and tag each as a likely topic or a likely mode (a way of
  writing).

It is a companion to [`../llm_tools`](../llm_tools/README.md), which explains single predictions on fixed texts
(logit lens, head atlas, probes, SAE features, …). None of those record states along a generation or lay many
concepts out as a map. latent_views uses the same models and the same loader (`llm_common`), and does not repeat
what those tools do.

## Quick start

    uv sync
    uv run python -m latent_views.server                        # http://localhost:8810
    uv run python -m latent_views.server --model Qwen/Qwen3.5-4B --port 8811 --data-dir ./data-4b

- **Options:** `--model` (`unsloth/Qwen3.5-2B`, the default; `Qwen/Qwen3.5-4B`; `Qwen/Qwen3-1.7B`), `--host`
  (default `127.0.0.1`), `--port` (default `8810`, clear of the llm_tools range 8790–8801), `--data-dir` (default
  `./data`, gitignored).
- **Remote use:** the server binds to localhost and has no authentication. From another machine, use an SSH tunnel,
  `ssh -L 8810:localhost:8810 <your-server>`, then open http://localhost:8810. On a trusted network you can pass
  `--host 0.0.0.0` instead; the server warns that anyone who can reach it can run the model and delete
  experiments.
- **One job at a time:** a capture, its analysis and discovery run in one background job that holds the model's
  lock. Starting a second job while one runs is refused with a message; the page shows the running job's progress.
  The map stays usable while discovery runs.

## Requirements

- An NVIDIA GPU with CUDA. Everything here was measured on an RTX 5070 Ti (16 GB); the 2B model takes about 4.5 GB.
- Python 3.13 or later and [uv](https://docs.astral.sh/uv/).
- The `llm_tools` checkout next to this one (`../llm_tools`): `llm_common` is a path dependency and pins torch and
  transformers.
- The models in the Hugging Face cache (the same ones `llm_tools` uses).
- **Do not install `flash-linear-attention` or `causal-conv1d`.** `llm_common` refuses to start with them.

## Disk cost

Every generated or prompt token stores one float16 state per readout point (the embedding output plus each layer's
output):

| model | readout points × size | per token | 10,000 tokens |
|---|---|---|---|
| `unsloth/Qwen3.5-2B` | 25 × 2048 | about 100 KB | about 1 GB |
| `Qwen/Qwen3.5-4B` | 33 × 2560 | about 170 KB | about 1.7 GB |
| `Qwen/Qwen3-1.7B` | 29 × 2048 | about 120 KB | about 1.2 GB |

The new-experiment form shows the estimate before it starts, and a run that would leave less than 10 GB free is
refused. The estimate counts the prompt text without the chat template, so chat experiments come out somewhat
larger than estimated (the persona starter: estimated 1.19 GB, 1.51 GB on disk). "All experiments" lists every
experiment with its size and deletes them.

## The starters

The form offers three built-in experiments; each can be edited (fewer samples, fewer tokens) before it starts.

- **Pirate persona** (behavior): 20 everyday prompts, set A with the system prompt "You are a pirate. Always speak
  like a pirate." and set B with none, 4 samples each, 64 new tokens. About 11,600 tokens by the estimate, 14,800
  stored, 1.5 GB.
- **Concept atlas** (atlas): 8 groups of 20 items (animals, countries, cities, emotions, numbers, foods, tools,
  programming languages), "Write a short paragraph about {item}.", 1 sample, 64 new tokens. About 13,300 tokens,
  1.3 GB.
- **Mode discovery** (discovery): 106 topic seeds continued as raw text with no chat template (listed twice), and
  100 chat requests in 10 kinds (factual, unanswerable, ambiguous, should-refuse, opinion, step-by-step, casual,
  creative, correct-the-user, multi-part), 2 samples each, 128 new tokens. About 85,000 tokens and 8.7 GB by the
  estimate. With 1 sample and 64 new tokens it is 23,000 tokens and 2.4 GB.

Discovery runs on its own after a discovery experiment's capture (k = 8, 16 and 32). It can also be run on any
finished experiment from the Discovery tab. A cluster's "nearest atlas groups" come from the newest finished atlas
experiment on the same model in the same data directory.

## The page

- **Map:** PCA of the generated tokens' states at the chosen layer (prompt tokens are recorded but not drawn), in 2D
  or 3D, per token (runs drawn as paths) or per run (the mean of a run's tokens). Color by set, label, discovery
  cluster or position in the generation. Hover a point for its token; click it to open its run in the text pane.
  Shift-drag a lasso to label points.
- **Text:** the selected run with its prompt. In a two-set experiment each token is tinted by its position along
  the A–B direction (the difference of the set means at the current layer), and the same prompt under the other
  condition is pinned below.
- **Layer slider:** from the embedding (L0) to the last layer, with each set's held-out separability drawn behind
  it, so you can see where to look.
- **Divergence** (two-set experiments): a layer × generated-position heatmap of the distance between the two sets'
  means at that position, over the spread within the sets. Click a cell to go to that layer and list each run's
  token at that position.
- **Discovery:** a flow diagram over depth (columns are layers, bands are stable clusters, ribbons carry shared
  tokens to the next layer), and the stable clusters at the selected layer: size, stability, spread over prompts
  with a topic/mode/mixed tag, the most over-represented tokens, the passages nearest the center, overlap with sets
  and labels, and the nearest atlas groups. A cluster can be colored on the map or saved as a label.
- **Labels:** select generated text or lasso points to make a label; a label is a group like a set (coloring,
  separability).

## Reading the map honestly

The map is a picture of a 2048-dimensional space in 2 or 3 dimensions. It can show separation that isn't there and
hide separation that is.

- **Variance explained:** the corner readout gives how much of the layer's variance the three axes hold. At 9–14%
  (typical in the middle layers below), most of the structure is off the screen.
- **Separability is the evidence, not the picture:** for each set (against the other, or against the rest) the
  readout gives the held-out accuracy of a linear classifier in the **full** space, split by prompt (by item for an
  atlas) so a run's tokens are never on both sides, and the same score with shuffled labels as a control. Trust a
  gap between the score and its control, not a gap on the screen. With few prompts per set (per-run mode, small
  atlases) the control itself wanders (0.40–0.61 in the atlas below).
- **High separability can be shallow.** If the two sets use different words, the embedding layer (L0) already
  separates them. Compare a layer against L0 before reading meaning into it.
- **Only stable clusters are findings.** k-means always returns k clusters. A cluster is listed only if it is
  found again (member overlap ≥ 0.5) in at least 4 of 5 reruns with other seeds and in both halves of the runs; the
  rest are grey on the map and absent from the flow diagram. The topic/mode tag is a measure of spread over prompts,
  not a verdict, and it depends on run length (see below).

## First results (unsloth/Qwen3.5-2B)

Run on 2026-11-29 through the HTTP API, on an otherwise idle RTX 5070 Ti.

**Pirate persona** (160 runs, 10,240 generated tokens). Capture took 9 s and analysis (projections and scores for
25 readout points, both point modes) 31 s.

Separability of set A (pirate) against B, per token, logistic regression held out by prompt (10 splits):

| readout | L0 | L1 | L2 | L3 | L6 | L9 | L12 | L14–L24 |
|---|---|---|---|---|---|---|---|---|
| accuracy | 0.71 | 0.94 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| control | 0.50 | 0.50 | 0.51 | 0.51 | 0.51 | 0.50 | 0.49 | 0.49–0.51 |

- Separability passes 0.9 at **layer 1** (0.94, control 0.50) and stays at 0.99–1.00 from layer 3 to the end.
- Per run (the mean of a run's tokens, difference of means, 160 runs) it is already 0.98 at the embedding and 1.00
  from layer 3. The pirate text uses different words ("Arr", "matey", "reckon"), so a large part of this is
  vocabulary; the deeper layers add little a token-level classifier can measure.
- The three map axes explain 14% of the variance at layer 12; in the picture the two sets sit side by side with
  some overlap, while the full-space score is 1.00.
- Divergence (distance between the set means over the spread within sets) grows with depth, from 0.21 at L0 to
  0.69 at L24 averaged over positions. Within a layer it is largest at the first generated token (1.19 at L12)
  and falls to about 0.5 by position 10: the condition shows most at the opening of the answer.

**Concept atlas** (160 runs, 1 sample each, from an earlier run). Per token, every group separates from the rest at
0.91–0.97 by layer 4 (0.65–0.69 at L0) and stays there. Per run, countries and cities stay at 0.92 at every layer
while the other groups reach 0.97–1.00: the two place groups are the ones the model keeps closest.

**Mode discovery, reduced** (1 sample, 64 new tokens: 312 runs, 23,072 tokens stored, 19,468 generated, 2.4 GB).
Capture took 16 s, analysis 100 s (11 sets, one-vs-rest at every layer) and discovery at k = 8, 16 and 32 for all
25 readout points 14–17 s.

- **Stable clusters per layer at k = 16:** between 2 and 9 (L0 8, L6 9, L12 3, L13 2, L18 7, L24 5); 146 over all
  layers. At k = 8: 2–7 per layer; at k = 32: 8–19.
- **Topic or mode:** at k = 16, 123 stable clusters are tagged mode, 23 mixed and none topic; at k = 32, 2 are
  topic. With 64 tokens per run a cluster of about 1,000 tokens must come from at least 16 runs, so the spread
  over prompts is high by construction: at this size the tag mostly says "big cluster", and topic clusters only
  appear at larger k or with longer runs.
- **What the clusters are, at layer 12 and 14 (k = 16):** mostly token kinds and text formats, not subject matter.
  - *Code* (L12 cluster 4, 1,411 tokens, stability 0.88, mixed, 28 prompts, 100% topic seeds): ` return`,
    ` VARCHAR`, ` self`, ` print`, `);`, ` def`; passages such as `router.post('/register', …)` and
    `#include <stdio.h>`. It is present at every middle layer.
  - *Chat format leaking into raw text* (L12 cluster 10, 955 tokens, stability 0.73, mode, 108 prompts, 88% topic
    seeds): `<think>`, `alyze`, ` Request`, ` Process`, `Thinking`. Continuing raw openings such as "In 1848,",
    the model often writes an empty `<think></think>` block and starts a "Thinking Process: Analyze the Request"
    passage, as if it were answering a chat turn.
  - *Function words and sentence ends:* clusters of ` the`/`The`/` a` (L12 cluster 12, L14 cluster 6) and of `.`,
    `?`, `."`, `。` (L14 cluster 9), spread over 100–170 prompts.
- **Modes from the chat sets show up deeper and at larger k.** The 10 chat kinds are 3% of the tokens each, but at
  k = 32 the *casual* requests make up 33–54% of a stable cluster at layers 6–20 (` 'd`, ` Could`, ` else`,
  ` If`, ` happy`: offers to help further, "Is there anything else you'd…"), and the *creative* requests 43–56%
  of one at layers 14–23 (` asked`, ` stared`, ` silent`, ` wind`, ` dragon`: narrative prose).
- **Nearest atlas groups are not informative here:** almost every cluster's three nearest groups are foods,
  animals and tools or cities, at similar distances (0.34–0.53); the code cluster has programming languages second.
- Per-set separability (one-vs-rest, per token) peaks in the middle layers: casual 0.95 (L15), step-by-step and
  creative 0.92, opinion 0.90, factual 0.83, multi-part 0.66 (L11), all with controls of 0.48–0.51.

## Tests

    uv run pytest                 # everything but the page tests: under 10 s with the model cached
    uv run pytest -m "not gpu"    # CPU only: storage, analysis and discovery on synthetic data, the API
    uv run pytest -m browser      # the page in headless Chromium: about 35 s

- **What the GPU tests check:** that the recorded last-layer state at each generated step reproduces the sampled
  token's probability (through the final norm and unembedding), that hook capture matches
  `output_hidden_states=True`, that padding is never stored, and a small discovery experiment from capture to
  clusters on the real model.
- **Discovery on synthetic data:** planted clusters are found and marked stable, pure noise gives no stable
  clusters, a planted split between two layers shows in the depth flow, and a cross-prompt cluster ranks above a
  single-prompt one on spread.
- **Page tests** (`tests/test_pages_browser.py`): a small stored experiment in headless Chromium at desktop width
  and at 390 px: the slider changes the map, hover links text and map, labels can be made, renamed and deleted,
  the form validates; no console errors. Playwright is a dev dependency; if its browser is missing, run
  `uv run playwright install chromium` once.
