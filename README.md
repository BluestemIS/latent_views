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
  survive a stability check, follow them through depth, and tag each as a word class, a topic, a mode (a way
  of writing) or mixed.

It is a companion to [`llm_tools`](https://github.com/BluestemIS/llm_tools), which explains single predictions on fixed texts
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

- An NVIDIA GPU with CUDA. Everything here was measured on an RTX 5070 Ti (16 GB). With the 2B model the server holds about 3.9 GB of GPU
  memory idle and peaked at 4.7 GB during the persona capture.
- Python 3.13 or later and [uv](https://docs.astral.sh/uv/).
- A checkout of [`llm_tools`](https://github.com/BluestemIS/llm_tools) next to this one (`../llm_tools`): `llm_common` is a path
  dependency and pins torch and transformers. From this directory:
  `git clone https://github.com/BluestemIS/llm_tools.git ../llm_tools`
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
refused. The estimate counts each prompt as the model reads it (chat template and system prompt included) plus the
maximum of new tokens, so a run stores at most that much (the persona starter: estimated 14,776 tokens, 1.51 GB,
and it stored exactly that: every run used its 64 new tokens). "All experiments" lists every
experiment with its size and deletes them.

## The starters

The form offers three built-in experiments; each can be edited (fewer samples, fewer tokens) before it starts.

- **Pirate persona** (behavior): 20 everyday prompts, set A with the system prompt "You are a pirate. Always speak
  like a pirate." and set B with none, 4 samples each, 64 new tokens. 14,776 tokens by the estimate and stored,
  1.5 GB.
- **Concept atlas** (atlas): 8 groups of 20 items (animals, countries, cities, emotions, numbers, foods, tools,
  programming languages), "Write a short paragraph about {item}.", 1 sample, 64 new tokens. The one run here
  stored 13,314 tokens, 1.3 GB.
- **Mode discovery** (discovery): 106 topic seeds continued as raw text with no chat template (listed twice), and
  100 chat requests in 10 kinds (factual, unanswerable, ambiguous, should-refuse, opinion, step-by-step, casual,
  creative, correct-the-user, multi-part), 2 samples each, 128 new tokens. The form estimates 87,080 tokens and
  8.9 GB, more than the design's ~77,000 tokens and 7.5 GB (the topic seeds are listed twice); runs that stop
  before 128 tokens make the stored size smaller. With 1 sample and 64 new tokens it estimates 23,572 tokens and
  stored 23,072, 2.4 GB.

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
  tokens to the next layer), and the stable clusters at the selected layer: size, stability, where its tokens
  come from (spread over prompts, stretch, sets) with a tag, the most over-represented tokens, the passages nearest the center, overlap with sets
  and labels, and the nearest atlas groups. A cluster can be colored on the map or saved as a label.
- **Labels:** select generated text or lasso points to make a label; a label is a group like a set (coloring,
  separability).
- **Sources:** which heads and MLPs write a finding (a set, a hand label or a stable cluster) at its layer; opened
  from "What produces this?" next to the finding. See [Sources](#sources).
- **Similarity:** which findings point the same way at the selected layer, within the experiment or against a second
  one on the same model. See [Similarity](#similarity).
- **Anomalies:** generated spans whose internal processing is unusual, ranked by deviation from other occurrences
  of the same token (B) or by an unusual path through depth (C), with the split-half agreement that says how far to
  trust the list. See [Anomalies](#anomalies).

## UMAP map

The map's **PCA / UMAP** switch lays the same points out with UMAP, which keeps neighbours together instead of
distances. It needs NVIDIA RAPIDS cuML (Linux only, a few GB from NVIDIA's package index). It is in the `umap`
dependency group, which is installed by default: `uv sync` and `uv run` keep it. To leave it out:

    uv sync --no-group umap

Without it the UMAP button is disabled (its tooltip says so); an experiment whose layouts were computed elsewhere
can still show them. Layouts are computed automatically at the end of a capture or replay when cuML is installed.
For an older experiment, choose UMAP and press **Compute UMAP layout** (a job with progress). A mode with fewer than
16 points (a handful of runs in run mode, say) has no layout and says "too few points for UMAP".

**Positions carry over from layer to layer.** Each layer is fitted starting from the previous layer's layout, then
rotated onto it (Procrustes, no scale) and rescaled to layer 0's spread, so no layer shrinks or swells, and one center and scale cover every layer, so a point that does not move in
the model does not move on the map. Fitted independently, layers do not line up: on the measured experiment the
previous layer's positions explained R² 0.21 of the next layer's, against 0.95 when chained. Moving the layer slider
glides the points from their old positions to the new ones (about 300 ms; PCA glides too; none with the browser's
reduced-motion setting). Computing every layer takes about 0.4 s per layer at 75k points on an RTX 5070 Ti.

The page shows this note under the map while UMAP is on:

> UMAP keeps neighbours, not distances: the space between groups means nothing. Positions carry over from layer to
> layer, so movement is change.

## Reading the map honestly

The map is a picture of a 2048-dimensional space in 2 or 3 dimensions. It can show separation that isn't there and
hide separation that is.

- **Variance explained:** the corner readout gives how much of the layer's variance the three axes hold. At 9–14%
  (typical in the middle layers below), most of the structure is off the screen.
- **Separability is the evidence, not the picture:** for each set (against the other, or against the rest) the
  readout gives the held-out accuracy of a linear classifier in the **full** space, split by prompt (by item for an
  atlas) so a run's tokens are never on both sides, and the same score with shuffled labels as a control. Trust a
  gap between the score and its control, not a gap on the screen. With few prompts per set (per-run mode, small
  atlases) the control itself wanders (0.40–0.63 per run in the atlas below).
- **High separability can be shallow.** If the two sets use different words, the embedding layer (L0) already
  separates them. Compare a layer against L0 before reading meaning into it.
- **Only stable clusters are findings.** k-means always returns k clusters. A cluster is listed only if it is
  found again (member overlap ≥ 0.5) in at least 4 of 5 reruns with other seeds and in both halves of the runs; the
  rest are grey on the map and absent from the flow diagram.
- **The tag is a summary of three numbers, not a verdict.** Each card shows them:
  - *spread*: the cluster's effective number of prompts (exp of the entropy) over the whole run's (1 = everywhere);
  - *stretch*: tokens per run of consecutive tokens (1 = single words scattered through the text);
  - *sets*: the effective number of sets its tokens come from.

  **word class** = stretch < 1.5 and spread ≥ 0.35 (articles, pronouns, punctuation: single tokens everywhere);
  **topic** = spread < 0.35 and sets < 2.5 (stretches of text from a few prompts of one kind: code, math, tables);
  **mode** = sets ≥ 2.5 and stretch ≥ 2 (stretches that recur across different kinds of prompt); otherwise
  **mixed**. The thresholds were set on the full discovery starter below. "Sets" only means something when an
  experiment has several sets of different kinds, as the discovery starter has: a one- or two-set experiment never
  shows a mode. Discovery files written before this rule are re-tagged from their members when first loaded.

## Sources

A finding (a set, a hand label or a stable discovery cluster, at a layer L ≥ 1) is a group of generated tokens whose
states sit apart from the rest. Sources asks which parts of the model put them there. The finding's direction u is
the unit vector from the mean of all generated states to the members' mean at L, and its size F is the members'
mean projection on u minus the average generated token's. Each component before L (the embedding, every attention
head, every MLP) gets a number in the same units. Two methods:

- **Direct contribution.** One teacher-forced replay per stored run records what each head and MLP writes into the
  residual stream. A component's share is its mean write along u over the member tokens minus its mean over the
  baseline tokens. The residual at L is the sum of these writes, so the shares of all components add up to F; the
  page shows the remainder ("rounding", from bf16 in the replay). This is exact bookkeeping, not a causal claim: a
  head's write can depend on what earlier components wrote, and a component that only feeds later ones gets no
  direct credit.
- **Mean ablation** of the top components by |direct share|. Each one in turn is replaced at every position by its
  mean over the baseline tokens, and the run is replayed to L. The effect is how much the members' projection on u
  drops, minus how much the other tokens' projection drops (the non-member tokens of the tested runs plus up to 16
  runs without members), so a component that moves every token alike removes nothing of the finding. Effects are
  given as fractions of the finding's size on the tested runs (F_clean). A component is flagged "direct ≠ ablation"
  when the two fractions differ by more than half of the larger, and the larger is at least 3% of the finding.
  The embedding is not ablated.

**Caps.** Direct replays every run if the experiment has at most 200. With more, it uses at most 200 member runs
(seeded) and 100 baseline runs (a seeded sample of all runs with generated tokens), so up to about 300 distinct
runs; the page then shows the sampled F next to the whole finding's (F_all) and warns if they are far apart (a ratio
outside 0.5–2). Ablation tests the top 20 by default (1–60) on up to 32 of those member runs (seeded). Both run as a
job holding the model's lock, like a capture.

**Reading the page.** The head gives F, the runs used and how much of F the shares account for. The depth chart has
one row per layer, attention and MLP shares as fractions of F, positive to the right of zero and negative to the
left. The list is every component by |direct share|, with its atlas label from llm_tools where there is one, and
after an ablation a second bar with its effect. Things to keep in mind:

- A share is a contribution to the difference from the average token along one direction, not to the members'
  states as such. Negative shares are components that pull the members back toward the average.
- Ablation is one intervention (a mean, not zero or a resample) on a few dozen runs with one seed. It moves
  everything downstream, and the replaced activation can be unlike anything the model saw; subtracting the other
  tokens' shift removes uniform shifts, not shifts specific to member tokens. Effects of different components do not
  add up.
- A flag says the two measures disagree, not which one is right. A large ablation effect with a small direct share
  can mean the component acts through later components.
- "Look closer in llm_tools" copies the component and a member run's prompt, for the llm_tools view that fits its
  kind: DeltaNet memory for a linear-attention head, the head atlas for a full-attention head, minimal pairs for an
  MLP.

## Similarity

Which findings point the same way? At a layer L ≥ 1 the tab takes every finding of the open experiment (its stable
discovery clusters for the Discovery tab's variant and k, its hand labels, and its sets: only the first when the
experiment has exactly two, since the second is then roughly the first's mirror image) and compares their directions.
Optionally "Compare with" adds the findings of a second done experiment on the same model (same layers and state
size; not one that pools the open experiment, that it pools, or that pools an experiment it pools too, since their findings would overlap). Nothing runs on
the model: everything comes from the stored states.

- **Direction.** The same as in Sources: the unit vector from the mean of all generated states to the finding's mean
  at L, in the raw residual space. The grid shows the cosine of each pair, from -1 to 1, ordered so that similar
  findings sit together (average-linkage clustering on 1 - cosine).
- **Reliability.** The finding's runs are split into two random halves (seeded), and the reliability is the cosine
  between the two halves' directions, each against the same all-generated mean. A finding in fewer than two runs has
  none. Below 0.5 (or none) the direction is called unreliable: its row and column are faded and it never appears in
  the surprising pairs. A high cosine with an unreliable finding says little.
- **Surprising pairs.** Pairs where both findings are reliable and their tokens do not overlap (inside one
  experiment, the shared tokens are under half of the smaller finding, and a finding paired with a set does not lie half in the
  hidden second set of a two-set experiment; across experiments there is no overlap to test), ranked by the size of
  the cosine, strongly negative ones included, top 15. Pairs that overlap are similar for a trivial reason. A set
  against a set inside one experiment, and two sets with the same name across experiments, are not listed either
  (they stay in the grid).
- **Reading a pair.** Click a cell or a pair to see both findings: size, reliability, tag, top tokens and passages,
  and "What produces this?" for the open experiment's findings (open the other experiment for the second one's).

Similar directions mean the residual stream moves the same way for both findings at this layer; it does not mean the
same components produce them.

## Anomalies

Discovery finds what recurs; the Anomalies tab looks for the opposite on purpose: generated tokens whose internal
processing is unusual, merged into spans and ranked. It has two internal scores, both computed from the stored states
and both judged against other occurrences of the same token type, so that vocabulary alone does not make a token
stand out.

- **B, deviation given the token.** At each readout point the states are normalized as for discovery (centred on the
  column means, rows at unit length). A token's distance is taken to the mean of the other generated occurrences of
  its type, leaving out every occurrence in its own prompt, so a loop that repeats one token cannot set its own
  baseline. Prompt tokens are not references: templates repeat the same tokens at the same positions, which made a
  type's occurrences look like one context repeated. The score is a robust z: (distance − the type's median
  distance) / (1.4826 × the type's median absolute deviation of distances), with the spread floored at 0.1 × the
  median spread over all types at that layer.
  A token's **B** is its largest z over layers 1 and up (at L0 every occurrence of a type is the same embedding), and
  its **break** the first layer where z reaches the span threshold. B needs no model; it runs after every capture and
  replay.
- **C, depth-profile oddity.** Generated token j is described by the states at position j − 1, the decision that
  produced it. Per readout point: the step ‖h_k+1 − h_k‖ / ‖h_k‖, the norm, and a lens readout (top-1, its
  probability, the rank of the final top-1, entropy) through the tuned lens from llm_tools when
  `../llm_tools/cache/<model>/tuned-lens.pt` exists, else the plain logit lens; the header says which. From these:
  the **settle** layer (the first from which the final top-1 stays top-1), the **flips** of top-1 before settling,
  and the largest step and norm z over layers, leaving out readout point 0 (the norm at the embedding, and the step
  from point 0 to 1: at L0 a type's norm is fixed, as B also leaves it out). Each of the four is a robust z against
  the deciding token's type (centre: the leave-one-prompt-out mean of that type), and **C** is the largest of them;
  "why" names which. References are the deciding rows whose own token is generated; the first generated token's
  deciding row is the last prompt token, which is scored but is not a reference. C runs the model: start it with
  "Compute depth profiles".
- **Rare types borrow.** Rarity counts distinct prompts, not just occurrences. A type is rare when, with its largest
  prompt removed, fewer than 10 reference occurrences remain, or when fewer than 5 other distinct prompts hold one
  (`MIN_COUNT` 10, `MIN_UNITS` 5). A rare type takes its statistics from a pool with its nearest types by embedding
  (cosine at least 0.5, type vectors from all rows at L0), nearest first, until both hold. The count is then marked
  **b**. When the close neighbours run out first, the type keeps the pool it reached, which can still be 2
  occurrences in 2 prompts (marked **b** if it merged anything, unmarked if it had no close neighbour); a type with
  no other occurrence at all gets no score ("–"). The API also returns **units**, the distinct reference prompts
  outside the token's own.
- **Spans.** A token joins a span when its B or its C reaches that score's percentile threshold (p99 by default;
  one control sets both), and members merge across gaps of at most one token. A span's B, C and break are those of
  its tokens; **by** says which threshold its members crossed.

**Reading the tab.** The header gives the split-half agreement and the lens. Each row is a span: run, text, by, B,
break, C (why), surprisal, loop (the share of its run's 4-grams that occur more than once), leak (a chat-template
token in a raw run), count (reference occurrences of the token's type outside its prompt, the smallest in the span;
**b** for borrowed; when C drove the span, followed by "· C n", the count of the deciding token's type that C's
score rests on) and recurs (in how many other samples of the same prompt a span lies within ±8 positions; empty
with one sample). Selecting a row draws B's z per layer for each token of the span, with the break marked, and the
last token's lens top-1 per layer. **Open run** shows the run with the span highlighted at the break layer; **Save as
label** saves it as a hand label, which then offers "What produces this?" (Sources).

Things to keep in mind:

- **A ranking always has a top.** The tab sorts whatever it is given; a span at the top is the least ordinary by this
  measure, not a finding. Read B and C with the count beside them: a score resting on a handful of occurrences, or on
  borrowed ones, says as much about the reference as about the token.
- **Split-half agreement.** The prompts are split into two seeded halves; every generated token is scored twice, once
  against each half's occurrences only (centre, spread and floor from that half). The headline is the overlap of the
  two top-100 span lists (one-to-one matches of overlapping spans in the same run, over 100); the Spearman of B over
  all tokens is shown next to it. Below 0.5, or when it cannot be computed, the tab says to treat spans with
  caution. The halves are not fully independent: both use the same column-mean centring of the normalized states.
- **C's count is the deciding token's.** C keys on the type of the deciding token (the one before the span's token),
  so for a C-driven row read "· C n" rather than the first count: a C score can rest on a rare or borrowed deciding
  token while the span's own token is common.
- **Plain and tuned lens** give different settle layers and flips: the plain logit lens reads early layers badly, so
  with it settle and flips mostly measure when the residual stream becomes readable. C from one lens is not
  comparable with C from the other.
- Spread is a median absolute deviation, so a type whose reference is a few occurrences, or occurrences in nearly
  the same context, has a tiny spread and turns any other context into a large z. Counting distinct prompts and
  dropping prompt tokens removed the repeated-template case, but a type that cannot borrow enough is still scored on
  what it has, and at the size of the first results such types still fill the top (see there).
- z values and norms are clipped to ±60,000 before they are stored as float16 (B's z at point 0, which never enters
  B, reaches the clip).
- Scores are cached per experiment, so reopening shows the same list. Recomputing B gives the same ranking but not
  bit-identical numbers (the GPU sums in a different order; differences of about 0.001).

The API: `POST /api/experiments/{id}/anomalies` with `{"what": "b"}` or `{"what": "c"}` starts a job;
`GET /api/experiments/{id}/anomalies?percentile=&sort=&limit=` returns the spans and header;
`GET /api/experiments/{id}/anomalies/span?run=&start=&end=` one span's tokens with their depth curves.

## Comparing models

An experiment captured by one model can be replayed through another: the second model reads exactly the tokens the
first one produced (prompt and generated, one forward pass per run), and its residual stream at every readout point is
stored like a capture's. The replay is a new experiment of its own (named `replay: ...`, with `replay_of` pointing at
the source), analysed and given discovery like any other, so every tab works on it. Its token probabilities are
empty: the replaying model did not choose those tokens.

1. Capture the experiment with the model whose clusters you want to examine (here the larger one, whose own text is
   replayed): run a server for it on its own port, in the same data directory so both servers see the same
   experiments, for example (the 2B server keeps running on 8810), and run the experiment there (for instance the
   mode discovery):

       uv run python -m latent_views.server --model Qwen/Qwen3.5-4B --port 8811 --data-dir ./data

2. On the other model's server (the 2B, port 8810) open that 4B experiment and click **Replay through
   Qwen/Qwen3.5-2B** in the header. The button shows only for a done experiment that this server's model did not
   capture, that is not itself a replay, and that pools nothing. When the replay cannot run (the tokenizer decodes the
   tokens differently, or the disk estimate does not fit) the server answers with the reasons and the page shows them
   next to the button. `GET /api/experiments/{id}/replays` lists the replays of an experiment.

3. Open the source experiment (on either server). When it has a done replay, the **What the other model does not
   group** tab appears next to Similarity (a picker chooses between several replays; the newest is the default). It
   compares, at the map's layer and the Discovery tab's variant and k, each stable cluster of the source experiment
   with what the replaying model groups over the same tokens (both discovery files must exist). Per cluster:

   - **best match**: over every layer and stable cluster of the replay, the highest Jaccard overlap of members (the
     same tokens counted in both). From 0.5 up the verdict is **has it too**, and only the match is shown.
   - **readability**: below that, the replay's states are tested at every layer from 1 up (not the embedding, where a
     few words are separable for free) for telling the cluster's tokens from the other generated tokens, held out by
     prompt, with a shuffled control. This is a difference-of-means probe, which is more conservative than the map's
     score (the map uses a fitted classifier; this one fits no weights). From 0.8 balanced accuracy the verdict is
     **readable, not clustered**. Below it the same probe is run on the source model's own states: if the source's
     best accuracy is 0.8 or more the verdict is **new**, shown with both accuracies; if not, the cluster is only
     weakly separable even in the model it came from, so the verdict is **not scored** ("the source model's own
     probe barely separates this cluster ..."). It is also **not scored** when no layer can be scored (for example
     only one prompt, so nothing can be held out), with the reason shown.

   The list is ranked new first (lowest accuracy first), then not scored, readable, and has it too. The depth strip
   above it counts, for every layer of the source, the clusters with and without a match; it uses the best match
   only (readability for every layer is too slow), and a click moves the map to that layer.

   What **new** means: no cluster of the other model overlaps this one by half, a simple linear probe reads the cluster
   in the source model (0.8 or more), and the same probe cannot separate its tokens in any layer of the other model. It does not mean the other model lacks the concept: a richer
   probe could still find it, and 0.5 and 0.8 are judgment calls, not tested thresholds. Clustering also depends on k
   and on discovery's own randomness, so a cluster the other model "has" or "does not have" at one k can change at
   another. Both models read exactly the same text, which is one model's own answers, so a difference can also come
   from the text being unnatural for the replaying model. The comparison needs no model on the server: it is
   computed from the stored states and cached until a discovery file changes
   (`GET /api/experiments/{id}/comparison?replay=R&layer=L&variant=V&k=K`).

Two servers must not run jobs on the same GPU at once; a replay holds the model like a capture does, and a delete of
an experiment that another server is still writing is refused until it finishes.

## First results (unsloth/Qwen3.5-2B)

Run on 2026-11-29 through the HTTP API, on an otherwise idle RTX 5070 Ti.

**Pirate persona** (160 runs, 10,240 generated tokens). Capture took 9 s and analysis (projections and scores for
25 readout points, both point modes) 31 s.

Separability of set A (pirate) against B, per token, logistic regression held out by prompt (10 splits):

| readout | L0 | L1 | L2 | L3 | L6 | L9 | L12 | L14–L24 |
|---|---|---|---|---|---|---|---|---|
| accuracy | 0.71 | 0.94 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| control | 0.50 | 0.50 | 0.51 | 0.51 | 0.51 | 0.50 | 0.49 | 0.48–0.51 |

- Separability passes 0.9 at **layer 1** (0.94, control 0.50) and stays at 0.99–1.00 from layer 3 to the end.
- Per run (the mean of a run's tokens, difference of means, 160 runs) it is already 0.98 at the embedding and 1.00
  from layer 3. The pirate text uses different words ("tricorne", "shiver", "reckon"), so a large part of this is
  vocabulary; the deeper layers add little a token-level classifier can measure.
- The three map axes explain 14% of the variance at layer 12; in the picture the two sets sit side by side with
  some overlap, while the full-space score is 1.00.
- Divergence (distance between the set means over the spread within sets) grows with depth, from 0.21 at L0 to
  0.69 at L24 averaged over positions. Within a layer it is largest at the first generated token (1.19 at L12)
  and falls to about 0.5 by position 10: the condition shows most at the opening of the answer.

**Concept atlas** (160 runs, 1 sample each; captured earlier the same day, before this run, so no timings). Per
token, every group separates from the rest at 0.65–0.69 at L0, 0.91–0.97 at L4 and 0.96–1.00 from L6 to L14, then
eases to 0.93–0.99 at L24. Per run, countries stay at 0.88–0.93 and cities at 0.92–0.93 at every layer, while the
other groups are at 0.93–1.00 by L4. Numbers is the slowest of those (0.93 at L4, 0.93–0.96 through L13, 0.97 or
more from L14); the two place groups never get past 0.93, so they are the ones the model keeps closest.

**Mode discovery, reduced** (1 sample, 64 new tokens: 312 runs, 23,072 tokens stored, 19,468 generated, 2.4 GB).
Capture took 16 s, analysis 100 s (11 sets, one-vs-rest at every layer) and discovery at k = 8, 16 and 32 for all
25 readout points 14–17 s.

- **Stable clusters per layer at k = 16:** between 2 and 9 (L0 8, L6 9, L12 3, L13 2, L18 7, L24 5); 146 over all
  layers. At k = 8: 2–7 per layer; at k = 32: 8–19.
- **Tags at k = 16:** 84 word class, 30 topic, 14 mode, 18 mixed.
- **What the clusters are, at layer 12 and 14 (k = 16):** mostly token kinds and text formats, not subject matter.
  - *Code* (L12 cluster 4, 1,411 tokens, stability 0.88, topic, 28 prompts, 100% topic seeds): ` return`,
    ` VARCHAR`, ` self`, ` print`, `);`, ` def`; passages such as `router.post('/register', …)` and
    `#include <stdio.h>`. A cluster like it (` return`, ` def` or ` self` among its top tokens) is stable at
    every layer from L6 to L24, and at L4.
  - *Chat format leaking into raw text* (L12 cluster 10, 955 tokens, stability 0.73, topic, 108 prompts, 88% topic
    seeds): `<think>`, `alyze`, ` Request`, ` Process`, `Thinking`. Continuing raw openings such as "In 1848,",
    the model often writes an empty `<think></think>` block and starts a "Thinking Process: Analyze the Request"
    passage, as if it were answering a chat turn.
  - *Function words and sentence ends:* clusters of ` the`/`The` (L12 cluster 12, 900 tokens, 168 prompts; L14
    cluster 6, 1,196 tokens, 170 prompts) and of `.`, `?"`, `."`, `。` (L14 cluster 9, 1,118 tokens, 101 prompts).
  - This run's lists were ranked by raw lift (share in the cluster against share overall), which ties every token
    seen only inside the cluster at the maximum (×13.8 for all of the code cluster's top tokens). Discovery now ranks
    by a lift that smooths the overall count, so more frequent tokens come first among those ties; raw lift and the
    count are still shown. Files written before that keep their old order.
- **Modes from the chat sets show up deeper and at larger k.** The 10 chat kinds are 3% of the tokens each, but at
  k = 32 the *casual* requests make up 33–54% of a stable cluster at layers 6–20 (` 'd`, ` Could`, ` else`,
  ` If`, ` happy`; nearest passages such as "If you ever have another question or need assistance with
  something else" and "Is there anything specific you'd like to chat about"), and the *creative* requests 43–56%
  of one at layers 14–23 (` asked`, ` stared`, ` silent`, ` wind`, ` dragon`: narrative prose).
- **Nearest atlas groups are not informative here:** for the five clusters above, the nearest groups are foods,
  animals and cities at 0.42–0.53, close together; the code cluster has programming languages only second (0.42,
  tied with foods). Over all layers at k = 16 the nearest group is spread over every atlas group (numbers 38
  times, animals 30, foods 30, …) at distances 0.25–1.00.
- Per-set separability (one-vs-rest, per token) peaks in the middle layers: casual 0.95 (L15), step-by-step and
  creative 0.92, opinion 0.90, factual 0.83, multi-part 0.66 (L11), all with controls of 0.48–0.51.

**Mode discovery, full** (the starter as shipped: 2 samples, 128 new tokens, 624 runs, 81,823 tokens stored, 8.5 GB;
estimated at 87,080 tokens and 8.9 GB). Clusters at k = 32, layers 12 and 18:

- **Tags at k = 32 over all layers:** 218 word class, 92 topic, 34 mode, 11 mixed (k = 16: 95, 37, 16, 21).
- **Word classes from early on, across languages:** articles (` the`, ` le`, ` der`, ` el`), conjunctions (` or`,
  ` и`, `和`), forms of "to be" (` am`, ` is`, ` suis`); spread 0.65–0.80, stretch 1.0–1.1.
- **Topics:** code splits into identifiers and keywords (` import`, ` self`, ` print`) and closing syntax (`);`,
  `'))`); math (` sin`, `(x`, ` formula`); tables and recipes; spread 0.06–0.30, about one set.
- **Modes:**
  - *Addressing the user* (L12 cluster 21, L18 cluster 15): ` ask`, `Hey`, ` please`, ` unable`; *casual*,
    *ambiguous* and *should-refuse* answers about equally (21–24% each). Refusals sit with offers of help and requests
    for clarification.
  - *Poetic register* (L18 cluster 12): ` rain`, ` softly`, ` magical`; 52% *creative*, the rest topic seeds that
    drifted into verse.
  - *Science facts* (L18 cluster 9): ` orbit`, ` Sun`, ` oxygen`; *factual* 22%, *correct-the-user* 17%, topic seeds
    37%. Arguably a topic; it is tagged mode because it spans sets.
- **Repetition loops have their own clusters** (tagged topic, as they come from a few runs each): "Error: The username
  must be a string." repeated, "Can you help me write a futaba?" repeated, "Chapter 1: The Introduction" repeated.

**Sources of two modes** (run on 2026-11-30 on the full discovery experiment above through the code the server's
jobs use, on an otherwise idle RTX 5070 Ti; results are in the experiment's cache as `sources-cluster-token-k32-*.json`
and show in its Sources tab). Both findings are k = 32 clusters. With 624 runs the direct pass is sampled, but each
cluster has fewer than 200 member runs, so every member token is counted; the baseline is a sample of 100 runs
(12,186 generated tokens). Percentages are fractions of F (ablation effects: of F_clean, the finding's size on the
tested runs).

| | addressing the user (L12 cluster 21) | poetic register (L18 cluster 12) |
|---|---|---|
| members, member runs | 1,942 tokens, 141 runs | 2,624 tokens, 86 runs |
| F (whole finding F_all) | 1.98 (1.97) | 5.66 (5.66) |
| shares sum to F within | 0.02% | 0.01% |
| components | 181 | 275 |
| embedding | 1.0% | 0.2% |
| attention, MLP: layers 0–5 | 38.9%, 10.7% | 12.9%, −0.4% |
| attention, MLP: layers 6–11 | 29.2%, 20.3% | 9.0%, −0.2% |
| attention, MLP: layers 12–17 | | 51.8%, 26.7% |
| largest single share | 7.2% (L11.H6, negative) | 7.5% (L17.MLP and L17.H1) |
| top 10 by size, net | 24.8% | 44.2% |
| positive, negative shares | 123.7%, −23.7% | 107.9%, −7.9% |
| direct pass | 219 runs, 6.4 s (includes model warm-up) | 172 runs, 4.4 s |
| ablation, top 20 | 32 member + 16 other runs, 8.3 s (includes model warm-up) | 32 member + 16 other runs, 4.8 s |
| F on the ablation's runs (F_clean) | 1.76 | 4.70 |
| flagged direct ≠ ablation | 5 of 20 | 0 of 20 |

- **Addressing the user is written everywhere below L12.** No component has more than 7.2% of it. Attention does two
  thirds (68.1%), MLPs a third (31.0%), and layers 0–5 already give half of F (49.6%); the embedding, though the top
  tokens are words like `Hey` and ` please`, gives 1.0%. The top 10: L11.H6 −7.2%, L11.MLP 6.6%, L11.H7 5.6%,
  L7.H0 −5.6% (atlas: current token), L10.MLP 5.4%, L5.H15 4.6%, L9.MLP 4.2%, L11.H4 4.1%, L0.MLP 3.8%, L7.H2 3.2%
  (atlas: duplicate token). Two of the largest, L11.H6 and L7.H0, push the members back toward the average token.
- **Its ablation disagrees for 5 of the top 20: four MLPs (three of them in layers 0–6) and one head.** L0.MLP
  has a direct share of 3.8% and an ablation effect of 12.0%; replacing it moves the members by 0.31 along u and
  the other tokens by 0.10, and the effect is the difference, 0.21. L2.MLP: 2.7% direct, 7.9% ablation (members
  0.21, others 0.07). L6.MLP: 2.9% and 7.0%. These may act on the finding mostly through later components, or the
  ablation's out-of-range input does more than their normal role; this run cannot tell the two apart. The other way
  round, L9.MLP writes 4.2% directly but ablating it changes the finding by −1.1% (perhaps made up for later), and
  L5.H15 writes 4.6% against 1.3% by ablation. The layer-11 components agree in sign, and within the flag threshold (L11.H6 −7.2% and −12.9%, L11.H7
  5.6% and 9.4%, L11.MLP 6.6% and 6.3%).
- **The poetic register is written late, and the two methods agree.** Layers 12–17 give 78.5% of F (attention 51.8%,
  MLP 26.7%), layers 0–11 21.3%, and early MLPs nothing (−0.6% over layers 0–11). The top 10 are the MLPs of
  layers 14–17 (4.8–7.5% each) and heads in layers 13–17, mostly linear attention (L17.H1 7.5%, L16.H9 5.7%), with
  one full-attention head against it, L15.H3 −2.3% (atlas: copy suppression). No ablation of the top 20 is flagged;
  ablation effects are close to the direct shares, mostly a little larger (L17.MLP 7.5% and 8.1%, L16.MLP 6.3% and
  8.0%). Netting out the other tokens matters here: ablating L14.MLP moves the members by 0.67 and every other token
  by 0.38, so its effect is 6.2% (direct 4.8%), not the 14% the members' shift alone would give.
- **What this does and does not show.** For these two clusters it shows where in depth the members' difference from
  the average token is written, exactly, and that for the poetic register the largest direct writers are also what
  the finding depends on under mean ablation. It does not show what any of these heads or MLPs compute (only three
  of the top 10s have an atlas label), that the same components carry the mode in other prompts or at other layers,
  or that the disagreements at L12 are indirect effects rather than artifacts of the ablation. Ablation used 32
  member runs, one seed and no error bars; F on those runs (1.76 and 4.70) is 89% and 83% of the direct pass's F.

**Anomalies on the reduced mode discovery** (run on 2026-12-03 through the HTTP API on a fresh capture of the reduced
starter, 1 sample and 64 new tokens: 312 runs, 23,072 tokens stored, 19,468 generated, the same counts as above;
tuned lens from llm_tools; on an RTX 5070 Ti shared with another idle latent_views server). B gives a score to 17,837
of the generated tokens (the other 1,631 have no occurrence of their type outside their own prompt and no close neighbour); the p99 thresholds are B 16.3
and C 6.9, and they give 303 spans (163 by B, 126 by C, 14 by both). The scores were then recomputed on the same
capture with the amended method (described above); the first run's results come first, unchanged, and the re-run
follows.

*First run (method before the amendment: prompt tokens as references, rarity by occurrences only, C with point 0).*

| # | span (run, set) | by | B | break | C (why) | count |
|---|---|---|---|---|---|---|
| 1 | `plain` (299, correct-the-user) | B | 233.1 | L1 | – | 4 |
| 2 | `What` (240, ambiguous) | B | 207.5 | L1 | 2.9 step | 23 |
| 3 | `Once` (232, ambiguous) | B | 196.4 | L1 | 1.3 flips | 4 |
| 4 | `What the hell` (124, topics) | B+C | 177.2 | L1 | 8.8 norm | 0 |
| 5 | `What` (123, topics) | B | 176.7 | L1 | 1.7 step | 23 |
| 6 | `What` (5, topics) | B | 163.7 | L1 | 1.6 norm | 23 |
| 7 | `What` (149, topics) | B | 148.1 | L1 | 2.5 step | 23 |
| 8 | `on` (38, topics) | B | 121.7 | L1 | 2.9 norm | 2 |
| 9 | `per` (311, multi-part) | B | 100.1 | L2 | – | 2b |
| 10 | ` arguments` (248, should-refuse) | B | 88.3 | L21 | – | 4b |
| 11 | ` hi` (281, casual) | B | 86.3 | L7 | 3.7 step | 8b |
| 12 | ` yeast` (263, step-by-step) | B | 81.5 | L1 | 2.0 step | 4b |
| 13 | `Hello` (281, casual) | B | 78.5 | L7 | 4.3 step | 8b |
| 14 | ` Own` (43, topics) | B | 77.5 | L1 | 2.1 step | 4b |
| 15 | ` else` (276, casual) | B | 77.0 | L1 | 4.0 step | 2 |
| 16 | `conduct` (38, topics) | B | 77.0 | L4 | 0.7 step | 2b |
| 17 | ` flour` (263, step-by-step) | B | 76.6 | L21 | 2.3 step | 4 |
| 18 | ` benefits` (254, opinion) | B | 74.5 | L1 | 1.8 step | 2b |
| 19 | ` window` (298, correct-the-user) | B | 69.6 | L7 | 2.2 step | 2b |
| 20 | `_odd` (6, topics) | B | 69.2 | L1 | 0.9 norm | 2b |

- **Split-half agreement is 0.01** (the halves give 157 and 160 spans at their own p99; 1 of the top 100 is in both), Spearman 0.59 over all tokens. The
  tab shows the caution line, as it should. Restricted to tokens whose type has at least 30 occurrences, the overlap
  is 0.28 and the Spearman 0.76; for the tokens under 30 the Spearman is 0.28. The bulk of the B ranking is
  reproducible; its top is not.
- **The top of the B list is a ranking of rare words, which the design names as failure.** All 20 of the top 20
  spans rest on fewer than 30 occurrences (median 4), 10 of them borrowed; of the top 100, 84 are under 30 and 72
  borrowed. Over all generated tokens the shares are 40% under 30 and 30% borrowed. By token, 143 of the top 195
  have a count under 10, against 19% of all scored tokens. 13 of the top 20 break at L1.
- **Why:** the spread of a type is small when its occurrences sit in one context. `What` has 24 occurrences, 19 of
  them prompt tokens at position 3 (the chat requests that open "What ..."), so its reference is one context
  repeated; a `What` that opens a line of dialogue in a story ("What the hell do ...", "What if the only ...") is
  then 150–200 spreads away already at L1. The count says 23, but the occurrences are close to one. Raising the
  spread floor from 0.1 to 1 × the layer's median spread (tried offline, not adopted) lowers the scores to 15–23 but
  leaves the top 20 15 under 30 and the overlap at 0.19, so the floor alone does not fix it.
- **With the rare types set aside** (count at least 30), the top 20 are 15 `Assistant` tokens in two raw-text runs
  (32 and 33, count 100, borrowed) that ended in a loop of empty "Assistant:" lines, `</think>` in two raw runs, then
  `A`, a double space and `Wie`, all breaking at L1. Chat format leaking into raw text is a real oddity, but the
  discovery clusters already show it.
- **C picks other spans and is driven by the embedding.** C and B correlate weakly (Spearman 0.11 over tokens), and
  only 14 spans are found by both. 15 of the top 20 spans by C are driven by the norm, and for all 15 the largest
  norm z is at readout point 0 (the embedding) and the deciding token's type is borrowed (for example `opy` after
  `-can`, ` install` after `-get`, `("\` after `print`). These are rare-token embedding norms compared with the
  norms of their neighbour types, not unusual processing. The other 5 are steps: 4 from L22 to L23 in one raw run (68), where
  the model writes "able to (state human) answer questions that you've been asking me", and `,1` (L14 to L15). The count column shows the
  span token's type, so it does not reveal that the C scores rest on borrowed deciding tokens. Leaving point 0 out
  of the norm and step z (computed offline) would change 38 of the top 195 tokens by C.
- **No span driven by B lacks a break layer** (the float16 rounding of stored z did not misfire here). 15 spans have
  no B at all (C-only spans on tokens with no B score).
- **Point 0 of B overflows float16:** z at the embedding reaches 6,144 and is infinite for 2 tokens (shown as –).
  It never enters B or the break; it shows only in the depth curve.
- **The 0.5 caution cutoff was left as it is.** Nothing measured here comes near it (0.01, and 0.28 with only common
  types), so this run shows the line appearing when the ranking is unreliable but cannot test whether 0.5 is the
  right place for a ranking that is reliable.
- **Cost.** Capture 24 s, analysis 97 s, discovery 19 s, B 65 s (66 s when run again from the tab), C 64 s, UMAP
  35 s. Peak host memory of the server process: 4.0 GB during B and 4.2 GB during C, against 3.5 GB idle after the
  capture. GPU memory of the process (the model takes 3.9 GB, the rest is PyTorch's cache, so these are upper
  bounds): at most 5.3 GB during B and 7.5 GB during C.
- **What this shows.** At this scale (one sample, 23k tokens) B's top spans are mostly tokens whose reference is a
  handful of occurrences or one repeated context, and C's top spans are mostly rare-token embedding norms. The list
  is usable as a pointer to raw-text runs that turned into dialogue or chat format, but neither score yet finds
  "ordinary-looking text with unusual internals" above the rare-type noise. A larger experiment (the full starter has
  about four times the tokens) would give more occurrences per type; whether that is enough is untested.

*Re-run with the amended method* (2026-12-03, same capture, B and C recomputed through the HTTP API on a server of
its own). The `What` effect is gone and C is no longer driven by the embedding, but **the anti-goal still fails: the
top of the B list is still a ranking of rare words**, and split-half agreement is unchanged.

| measure | first run | re-run |
|---|---|---|
| generated tokens with a B score | 17,837 | 17,776 |
| p99 thresholds B / C | 16.3 / 6.9 | 15.0 / 6.7 |
| spans (by B / C / both) | 303 (163 / 126 / 14) | 302 (164 / 127 / 11) |
| top 20 spans by B: count under 30 / borrowed | 20 / 10 (median count 4) | 20 / 15 (median count 2, 2 prompts) |
| top 100 spans by B: count under 30 / borrowed | 84 / 72 | 100 / 69 |
| base rate over generated tokens: count under 30 / borrowed | 40% / 30% | 41% / 31% |
| top 20 spans by B breaking at L1 | 13 | 15 |
| top-100 split-half overlap / Spearman | 0.01 / 0.59 | 0.02 / 0.59 |
| same, types with count at least 30 | 0.28 / 0.76 | 0.13 / 0.75 |
| same, types with count at least 100 | 0.32 / 0.86 | 0.32 / 0.86 |
| top 20 spans by C driven by norm / step | 15 / 5 (15 norm at point 0) | 3 / 17 |
| top 20 spans by C whose deciding type is under 30 / borrowed | 11 / 15 | 16 / 14 |
| B vs C Spearman over tokens | 0.11 | 0.11 |
| generated tokens with no C score (first generated tokens) | not measured | 1,720 (14 of 312) |
| B / C time | 65 s / 64 s | 67 s / 66 s |
| GPU memory of the process, max during B / C | 5.3 / 7.5 GB | 5.1 / 7.3 GB |

| # | span (run, set) | by | B | break | C (why) | count (units) |
|---|---|---|---|---|---|---|
| 1 | `on` (38, topics) | B | 131.3 | L1 | 3.0 norm | 2 (2) |
| 2 | ` table` (179, topics) | B | 111.6 | L2 | 1.1 norm | 2b (2) |
| 3 | `per` (311, multi-part) | B | 107.2 | L2 | – | 2b (2) |
| 4 | ` Tell` (151, topics) | B | 101.8 | L1 | 3.1 step | 2b (2) |
| 5 | ` old` (3, topics) | B | 100.6 | L1 | 3.3 step | 2 (2) |
| 6 | `age` (218, factual) | B | 90.7 | L1 | – | 6b (4) |
| 7 | ` yeast` (263, step-by-step) | B | 86.4 | L1 | 2.0 step | 4b (2) |
| 8 | `conduct` (38, topics) | B | 81.5 | L4 | 0.7 step | 2b (2) |
| 9 | ` benefits` (254, opinion) | B | 80.0 | L1 | 1.8 step | 2b (2) |
| 10 | ` else` (276, casual) | B | 77.0 | L1 | 4.0 step | 2 (2) |
| 11 | ` window` (298, correct-the-user) | B | 70.5 | L6 | 2.2 step | 2b (2) |
| 12 | ` meant` (195, topics) | B | 70.2 | L1 | 1.3 step | 2b (2) |
| 13 | `\Request;` (105, topics) | B+C | 68.9 | L1 | 10.0 norm | 19b (16) · C 0b |
| 14 | ` Gear` (285, creative) | B | 68.3 | L1 | 3.1 step | 4b (3) |
| 15 | ` salt` (205, topics) | B | 67.6 | L1 | 2.1 norm | 2 (2) |
| 16 | ` break` (265, step-by-step) | B | 65.8 | L1 | – | 14b (14) |
| 17 | `d` (9, topics) | B | 65.5 | L5 | 1.6 norm | 6 (2) |
| 18 | ` break` (280, casual) | B | 62.4 | L1 | 2.4 step | 14b (14) |
| 19 | ` perform` (177, topics) | B | 60.5 | L1 | 1.9 norm | 4b (2) |
| 20 | `Prerequisites` (266, step-by-step) | B | 60.0 | L1 | 2.8 step | 2b (2) |

- **The anti-goal still fails.** All 20 of the top 20 spans by B rest on fewer than 30 occurrences, and now all 100
  of the top 100 (84 before), against a base rate of 41%; 15 of the top 20 are borrowed. 7 of the top 20 tokens and
  55 of the top 100 are the same as in the first run (Spearman 0.92 between the two B's over all tokens).
- **Why it still fails:** the amendment removed the repeated-template case (`What` and `Once` are gone), but it did
  not stop scoring types that stay rare. Using only generated references makes more types rare, and borrowing often
  runs out of close neighbours (cosine at least 0.5) before 10 occurrences in 5 prompts are reached; such a type is
  still scored on what it has. 28% of generated tokens are scored on statistics below those minimums, and they are
  17 of the top 20 tokens by B and 83 of the top 100. Typical top rows are an ordinary word with 2 reference
  occurrences in 2 other prompts (`on`, ` old`, ` else`, ` salt`), whose spread from 3 points is meaningless.
- **Agreement did not improve:** top-100 overlap 0.02 (Spearman 0.59). With common types only it got worse at count
  30 (0.13 against 0.28) and stayed the same at count 100 (0.32, Spearman 0.86): the reproducible part of B is still
  the types with at least about 100 occurrences.
- **Setting the still-rare types aside does not fix it either** (tried offline, not adopted: tokens below 10
  occurrences or 5 prompts left unscored). The overlap rises only to 0.06 (Spearman 0.67), and the top 20 are then
  types with mostly 10–19 occurrences, 18 borrowed (` request`/` requests`, ` break`, `There`, `\Request`, `</think>`,
  `そして`). The data say the top of a max-over-layers z is set by the smallest reference pools that are allowed, at
  any cut-off in this range; at this size (19,468 generated tokens, one sample per prompt) only types with about 100
  occurrences or more give a ranking that reproduces. The options this suggests are a larger experiment (more
  samples per prompt), a much higher minimum, or shrinking a small pool's spread toward the layer's typical spread
  instead of a hard cut-off; none is implemented.
- **C changed as intended but rests on rare deciding types.** Leaving point 0 out turned C's top 20 from 15 norm
  (all at point 0) into 17 step and 3 norm. The top two are a newline in runs 30 and 31 at C 260 (norm) whose
  deciding type has 1 reference occurrence; 16 of the top 20 have a deciding type under 30 occurrences and 14 are
  borrowed, which the page now shows as "· C n". Setting still-rare deciding types aside (offline) leaves a top 20 of
  17 step-driven spans, 6 of them in run 68, where the model starts answering as a human ("able to (state human)
  answer questions"); that run was already in the first run's C list.
- **No C for 1,720 generated tokens** (their deciding type has no reference outside their prompt); 14 of them are
  first generated tokens, whose deciding row is the last prompt token and is not itself a reference.
- **No float16 overflow:** stored z reaches the ±60,000 clip at point 0 for 2 tokens (never part of B); nothing is
  infinite. No span driven by B lacks a break layer.
- **The 0.5 caution cutoff was left as it is.** The overlap is 0.02 and the caution shows, correctly; nothing
  measured comes near 0.5, so the run still cannot test the cutoff's upper side.
- **Cost.** B 67 s, C 66 s on a freshly started server (dataset loaded by the B job). Peak host memory of the server
  process 2.1 GB during B and 2.9 GB during C, from 1.2 GB idle with the model loaded (the first run measured from
  3.5 GB after a capture, so the levels differ but the per-job cost is similar: about +0.5–0.9 GB for B, +0.7–1.4 GB
  for C). GPU memory as before: at most 5.1 GB during B and 7.3 GB during C, model 3.9 GB, the rest PyTorch's cache.
- **What this shows.** The amendment fixed the two specific faults it targeted (repeated template contexts in B, the
  embedding norm in C) and made C's reliance on rare deciding types visible, but at this scale neither ranking meets
  the design's anti-goal: the B list is led by words with two occurrences elsewhere, and its top does not reproduce
  across halves. Treat the tab's top rows as pointers only, read the count beside every score, and prefer spans
  whose count is in the hundreds.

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
