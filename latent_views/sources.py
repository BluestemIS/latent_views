"""Findings (a stable discovery cluster, a hand label or a set, at one layer): their member rows, direction and size,
cache keys, run selection, and save/load of results; and the direct contribution of the embedding and of every head and
MLP before the finding's layer to its size (one teacher-forced replay per stored run, on the GPU); and mean ablation of
the top components by direct share, to show where direct credit and causal effect disagree."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Literal

import numpy as np
import torch
from llm_common.atlas import atlas_labels
from llm_common.nodes import Node, all_nodes, forward, head_acts, node_kind

from latent_views.analysis import _write_atomic
from latent_views.dataset import Dataset
from latent_views.store import Store, _slug

__all__ = ["Finding", "FindingError", "resolve", "spans_hash", "members_hash", "finding_size", "select_runs", "run_ids",
           "save", "load", "sample_rows", "sample_warning", "direct", "means_path", "component_means", "disagree",
           "DISAGREE_FLOOR", "ABLATION_OTHER_RUNS", "ablation_effects", "ablation_other_runs", "ablate"]


class FindingError(Exception):
    """The message is a sentence for the user."""


@dataclass(frozen=True)
class Finding:
    kind: Literal["cluster", "label", "set"]
    layer: int
    name: str
    variant: str | None = None
    k: int | None = None
    cluster: int | None = None
    spans_hash: str | None = None
    members_hash: str | None = None  # clusters: a re-run discovery that changes the members gives a new key

    def key(self) -> str:
        if self.kind == "cluster":
            return (f"cluster-{_slug(self.variant or '')}-k{self.k}-L{self.layer}-c{self.cluster}-"
                    f"{(self.members_hash or '')[:10]}")
        # the slug loses case, punctuation and non-ASCII names; a hash of the exact name keeps them apart
        name = f"{_slug(self.name)}-{hashlib.sha256(self.name.encode()).hexdigest()[:8]}"
        if self.kind == "label":
            return f"label-L{self.layer}-{name}-{(self.spans_hash or '')[:10]}"
        return f"set-L{self.layer}-{name}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Finding:
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


def spans_hash(label: dict) -> str:
    spans = sorted([int(x) for x in s] for s in label["spans"])
    return hashlib.sha256(json.dumps(spans, separators=(",", ":")).encode()).hexdigest()


def members_hash(members: np.ndarray) -> str:
    rows = sorted(int(x) for x in members)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def resolve(ds: Dataset, store: Store, eid: str, kind: str, layer: int, name: str | None = None,
            variant: str | None = None, k: int | None = None, cluster: int | None = None, layers: list | None = None
            ) -> tuple[Finding, np.ndarray]:
    """The finding and its member rows (generated rows only, ascending). layers: the parsed "layers" of the
    discovery file, when the caller has read it already (a cluster is then not read from disk again)."""
    if layer < 1:
        raise FindingError("At layer 0 the only component is the embedding.")
    if layer >= ds.n_points:
        raise FindingError(f"Layer {layer} does not exist: this experiment has readout points 0 to {ds.n_points - 1}.")
    gen = ds.generated()
    if kind == "set":
        hits = [i for i, s in enumerate(ds.sets) if s.name == name]
        if not hits:
            raise FindingError(f"There is no set named '{name}'.")
        if len(hits) > 1:
            raise FindingError(f"More than one set is named '{name}' (the experiment and its pooled experiments "
                               f"share the name), so it is ambiguous.")
        idx = hits[0]
        finding, mask = Finding("set", layer, name), (ds.tokens.set == idx) & gen
    elif kind == "label":
        label = next((x for x in ds.labels if x.get("name") == name), None)
        if label is None:
            raise FindingError(f"There is no hand label named '{name}'.")
        finding, mask = Finding("label", layer, name, spans_hash=spans_hash(label)), ds.label_mask(label) & gen
    elif kind == "cluster":
        path = store.cache_dir(eid) / f"discovery-{variant}-k{k}.json"
        if variant is None or k is None or cluster is None or not path.exists():
            raise FindingError(f"There is no discovery result for variant '{variant}' with k={k}.")
        if layers is None:
            layers = json.loads(path.read_text())["layers"]
        c = next((c for c in layers[layer] if c["id"] == cluster), None) if layer < len(layers) else None
        if c is None:
            raise FindingError(f"There is no cluster {cluster} at layer {layer}.")
        if not c["stable"]:
            raise FindingError(f"Cluster {cluster} at layer {layer} is not stable, so it is not a finding.")
        mask = np.zeros(len(ds.tokens), bool)
        mask[np.asarray(c["members"], np.int64)] = True
        mask &= gen
        finding = Finding("cluster", layer, f"{variant} k{k} cluster {cluster}", variant, k, cluster)
    else:
        raise FindingError(f"Unknown finding kind '{kind}'.")
    members = np.flatnonzero(mask)
    if not len(members):
        raise FindingError("This finding has no generated tokens.")
    if kind == "cluster":
        finding = replace(finding, members_hash=members_hash(members))
    return finding, members


def finding_size(ds: Dataset, store: Store, members: np.ndarray, layer: int, m_all: np.ndarray | None = None
                 ) -> tuple[np.ndarray, float]:
    """(u, F): the unit direction from the mean of all generated states to the members' mean, and the members' mean
    projection minus the generated mean's, both along u (float64).
    m_all: the mean of all generated states at the layer, when the caller has it already."""
    h = ds.layer(layer)
    if m_all is None:
        m_all = h[np.flatnonzero(ds.generated())].mean(0, dtype=np.float64)
    m_mem = h[np.asarray(members)].mean(0, dtype=np.float64)
    diff = m_mem - m_all
    n = np.linalg.norm(diff)
    if n == 0:
        raise FindingError("This finding's mean state equals the mean of all generated tokens, so it has no direction.")
    u = diff / n
    return u, float(m_mem @ u - m_all @ u)


def select_runs(ds: Dataset, members: np.ndarray, cap: int = 200, seed: int = 0) -> np.ndarray:
    """Runs with a member first (a seeded random `cap` of them if more), then other runs with generated tokens."""
    t = ds.tokens
    with_member = np.unique(t.run[np.asarray(members)])
    rng = np.random.default_rng(seed)
    if len(with_member) >= cap:
        return np.sort(rng.choice(with_member, cap, replace=False))
    others = np.setdiff1d(np.unique(t.run[ds.generated()]), with_member)
    extra = np.sort(rng.choice(others, min(cap - len(with_member), len(others)), replace=False))
    return np.concatenate([with_member, extra])


def sample_rows(ds: Dataset, members: np.ndarray, cap: int = 200, baseline_cap: int = 100, seed: int = 0
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """(member runs, baseline runs, member rows, baseline rows, sampled). With at most `cap` runs with generated
    tokens, every run serves both sides (exact for the whole finding). Otherwise the member side is up to `cap` member
    runs (seeded) and the baseline is a uniform seeded sample of `baseline_cap` runs from every run with generated
    tokens, members or not, so it stays the average token. Member rows are the members in the member runs; baseline
    rows are all generated rows of the baseline runs."""
    t, gen = ds.tokens, ds.generated()
    members = np.asarray(members)
    all_runs = np.unique(t.run[gen])
    with_member = np.unique(t.run[members])
    sampled = len(all_runs) > cap
    if not sampled:
        rm, rb = with_member, all_runs
    else:
        rm = np.sort(select_runs(ds, members, cap, seed)[:min(cap, len(with_member))])
        rng = np.random.default_rng([seed, 1])
        rb = np.sort(rng.choice(all_runs, min(baseline_cap, len(all_runs)), replace=False))
    mem = members[np.isin(t.run[members], rm)]
    base = np.flatnonzero(np.isin(t.run, rb) & gen)
    return rm, rb, mem, base, sampled


def run_ids(ds: Dataset, store: Store, run: int) -> list[int]:
    """The run's token ids, prompt then generated (pooled runs are looked up by their renumbered id)."""
    rows = np.flatnonzero(ds.tokens.run == run)
    if not len(rows):
        raise FindingError(f"There is no run {run}.")
    rows = rows[np.argsort(ds.tokens.pos[rows], kind="stable")]
    return [int(x) for x in ds.tokens.token_id[rows]]


def _path(store: Store, eid: str, key: str):
    return store.cache_dir(eid) / f"sources-{key}.json"


def save(store: Store, eid: str, finding: Finding, result: dict) -> None:
    doc = {"finding": finding.to_dict(), **result}
    _write_atomic(_path(store, eid, finding.key()), lambda f: f.write(json.dumps(doc).encode()))


def load(store: Store, eid: str, key: str) -> dict | None:
    p = _path(store, eid, key)
    return json.loads(p.read_text()) if p.exists() else None


EMBEDDING = "embed"  # the embedding's component key


def means_path(store: Store, eid: str, key: str):
    return store.cache_dir(eid) / f"sources-{key}-means.npz"


def component_means(store: Store, eid: str, key: str) -> dict[str, np.ndarray] | None:
    """Node key -> the node's mean activation over the direct pass's baseline rows (sample_rows: the generated tokens
    of its baseline runs), the ablation baseline; None before the direct pass ran."""
    p = means_path(store, eid, key)
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def _head_vectors(rt, u: np.ndarray, L: int) -> tuple[list[Node], dict[int, torch.Tensor], torch.Tensor]:
    """The nodes of decoder layers < L, per layer the heads' read-out vectors W_O[:, slice]^T u as [n_heads, width]
    (so a head's write along u is x . v), and u as a float32 tensor on the model's device."""
    u_t = torch.tensor(u, dtype=torch.float32, device=rt.dev)
    nodes = [n for n in all_nodes(rt) if n.layer < L]
    V = {l: (rt.o_proj(l).weight.float().T @ u_t).view(rt.n_heads(l), rt.head_width(l)) for l in range(L)}
    return nodes, V, u_t


def _project(rt, cap, nodes: list[Node], V: dict[int, torch.Tensor], u_t: torch.Tensor,
             acts: dict[Node, torch.Tensor] | None = None) -> torch.Tensor:
    """[T, len(nodes)] float32: each node's write to the residual stream along u, per position, in `nodes` order.
    An o_proj bias (none in Qwen3 or Qwen3.5) would add the same write at every position, which cancels in a share."""
    if acts is None:
        acts = head_acts(rt, cap)
    cols, l_done = [], set()
    for n in nodes:
        if n.kind == "mlp":
            cols.append((acts[n].float() @ u_t)[:, None])
        elif n.layer not in l_done:  # all heads of a layer at once
            l_done.add(n.layer)
            x = torch.stack([acts[Node(n.layer, "head", h)] for h in range(rt.n_heads(n.layer))], 1).float()
            cols.append((x * V[n.layer]).sum(-1))  # [T, n_heads]
    return torch.cat(cols, 1)


def sample_warning(F: float, F_all: float, sampled: bool) -> str | None:
    """A sentence when the sampled runs give a finding size far from the whole finding's (F / F_all outside [0.5, 2],
    which includes the opposite sign); None when not sampled or close enough."""
    if not sampled:
        return None
    ratio = F / F_all if F_all else float("nan")
    if 0.5 <= ratio <= 2:
        return None
    return (f"The sampled runs give a finding size far from the whole finding's (F = {F:.3g}, whole: {F_all:.3g}); "
            f"read the shares with care.")


def direct(rt, ds: Dataset, store: Store, eid: str, finding: Finding, members: np.ndarray, cap: int = 200,
           baseline_cap: int = 100, progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """Each component's share of F: its mean write along u over the member rows minus over the baseline rows
    (sample_rows). The shares sum to F computed from the stored states over the same two row sets, which is the F
    reported (the whole finding's is F_all; they are equal when not sampled; "warning" is sample_warning's sentence
    when a sample gives an F far from F_all, else None). Also writes each counted node's mean
    activation over the baseline rows to means_path (the ablation baseline)."""
    L = finding.layer
    u, F_all = finding_size(ds, store, members, L)
    t = ds.tokens
    rm, rb, used_mem, used_gen, sampled = sample_rows(ds, members, cap, baseline_cap)
    runs = np.union1d(rm, rb)
    in_mem = np.zeros(len(t), bool)
    in_mem[used_mem] = True
    in_base = np.zeros(len(t), bool)
    in_base[used_gen] = True
    nodes, V, u_t = _head_vectors(rt, u, L)
    C = len(nodes)
    mem_sum = torch.zeros(C, dtype=torch.float64, device=rt.dev)
    gen_sum = torch.zeros(C, dtype=torch.float64, device=rt.dev)
    act_sum = {n: None for n in nodes}
    with rt.lock, torch.inference_mode():
        for i, run in enumerate(runs):
            rows = np.flatnonzero(t.run == run)
            rows = rows[np.argsort(t.pos[rows], kind="stable")]
            ids = [int(x) for x in t.token_id[rows]]
            g, m = in_base[rows], in_mem[rows]
            c = forward(rt, ids, keep=True, positions=[len(ids) - 1])
            acts = head_acts(rt, c)
            proj = _project(rt, c, nodes, V, u_t, acts=acts)
            gm, mm = torch.from_numpy(g).to(rt.dev), torch.from_numpy(m).to(rt.dev)
            if g.any():
                gen_sum += proj[gm].double().sum(0)
                for n, x in acts.items():
                    if n.layer < L:
                        s = x[gm].double().sum(0)
                        act_sum[n] = s if act_sum[n] is None else act_sum[n] + s
            if m.any():
                mem_sum += proj[mm].double().sum(0)
            del c, proj, acts
            progress(i + 1, len(runs))
    n_mem, n_gen = len(used_mem), len(used_gen)
    node_shares = (mem_sum / n_mem - gen_sum / n_gen).cpu().numpy()

    def centered(k: int) -> float:  # members' mean minus all generated tokens' mean, along u, at stored point k
        h = ds.layer(k)
        return float(h[used_mem].mean(0, dtype=np.float64) @ u - h[used_gen].mean(0, dtype=np.float64) @ u)

    emb, F = centered(0), centered(L)
    if F == 0:
        raise FindingError(f"The sampled runs give this finding zero size at layer {L} (whole finding: "
                           f"{F_all:.4g}), so direct shares cannot be expressed as fractions of it.")
    atlas = atlas_labels(rt)
    comps = [{"key": EMBEDDING, "kind": "embedding", "layer": -1, "share": emb}]
    comps += [{"key": n.key(), "kind": node_kind(rt, n), "layer": n.layer, "share": float(s)}
              for n, s in zip(nodes, node_shares)]
    for c in comps:
        c.update(frac=c["share"] / F, atlas=atlas.get(c["key"]) or None, ablation=None)
    total = float(sum(c["share"] for c in comps))
    by_layer = [{"layer": l, "attn": float(sum(c["share"] for c in comps if c["layer"] == l and c["kind"] != "mlp")),
                 "mlp": float(sum(c["share"] for c in comps if c["layer"] == l and c["kind"] == "mlp"))}
                for l in range(L)]
    comps.sort(key=lambda c: -abs(c["share"]))

    means = {n.key(): (s / n_gen).float().cpu().numpy() for n, s in act_sum.items()}
    _write_atomic(means_path(store, eid, finding.key()), lambda f: np.savez(f, **means))
    return {"finding": finding.to_dict(), "layer": L, "F": F, "F_all": F_all, "cap": cap, "baseline_cap": baseline_cap,
            "runs_used": len(runs),
            "runs_total": len(np.unique(t.run[ds.generated()])), "runs_members": len(rm), "runs_baseline": len(rb),
            "sampled": sampled, "warning": sample_warning(F, F_all, sampled), "members_used": n_mem,
            "generated_used": n_gen, "sum_shares": total, "rounding": abs(total - F) / abs(F),
            "components": comps, "by_layer": by_layer}


ABLATION_MAX_TOP = 60
ABLATION_CHUNK = 16  # tested nodes per forward pass (plus the clean row), bounding GPU memory
DISAGREE_FLOOR = 0.03  # fractions of F: below this, both numbers are too small to call a disagreement


def disagree(d: float, a: float) -> bool:
    """Direct share and ablation effect (both fractions of F) differ by more than half of the larger one, and the
    larger one is at least DISAGREE_FLOOR."""
    big = max(abs(d), abs(a))
    return big >= DISAGREE_FLOOR and abs(d - a) > 0.5 * big


def ablation_effects(clean_M: float, clean_N: float | None, abl_M, abl_N) -> dict:
    """Per ablated component (abl_M, abl_N: arrays over components, the mean h_L . u over the member rows and over the
    non-member generated rows of the tested runs; clean_M, clean_N: the same without ablation): member_shift =
    clean_M - abl_M, baseline_shift = clean_N - abl_N, and effect = member_shift - baseline_shift, so a component
    that moves every token alike removes nothing of the finding. Without non-member rows (clean_N None),
    baseline_shift is None and effect = member_shift. Returns {"effect", "member_shift", "baseline_shift"} (float64
    arrays, or None)."""
    member_shift = clean_M - np.asarray(abl_M, np.float64)
    if clean_N is None:
        return {"effect": member_shift, "member_shift": member_shift, "baseline_shift": None}
    baseline_shift = clean_N - np.asarray(abl_N, np.float64)
    return {"effect": member_shift - baseline_shift, "member_shift": member_shift, "baseline_shift": baseline_shift}


def _ablation_rows(ds: Dataset, members: np.ndarray, result: dict, max_runs: int = 32, seed: int = 0
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(runs, member rows, baseline rows) of an ablation: up to `max_runs` of the direct pass's member runs (seeded),
    the members in them, and the direct pass's baseline rows (the same sample_rows call, from its stored caps)."""
    rm, _, mem, base, _ = sample_rows(ds, members, result["cap"], result["baseline_cap"])
    if len(rm) > max_runs:
        rm = np.sort(np.random.default_rng([seed, 2]).choice(rm, max_runs, replace=False))
    mem = mem[np.isin(ds.tokens.run[mem], rm)]
    return rm, mem, base


ABLATION_OTHER_RUNS = 16
NO_OTHER_TOKENS = "No other tokens to compare against: effects may include shifts of every token."


def ablation_other_runs(ds: Dataset, members: np.ndarray, result: dict, cap: int = ABLATION_OTHER_RUNS,
                        seed: int = 0) -> np.ndarray:
    """Up to `cap` runs (seeded, ascending) of the direct pass's baseline runs (sample_rows, from its stored caps) that
    contain no member row: their generated rows join the non-member side of an ablation."""
    _, rb, _, _, _ = sample_rows(ds, members, result["cap"], result["baseline_cap"])
    free = np.setdiff1d(rb, np.unique(ds.tokens.run[np.asarray(members)]))
    if len(free) > cap:
        free = np.sort(np.random.default_rng([seed, 3]).choice(free, cap, replace=False))
    return free


def ablate(rt, ds: Dataset, store: Store, eid: str, finding: Finding, members: np.ndarray, top: int = 20,
           max_runs: int = 32, progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """Mean ablation of the `top` nodes by |direct share| (the embedding is not a node and is never ablated; the result
    says so in ablation_skipped). Each is replaced at every position by its mean over the direct pass's baseline rows
    (component_means), on up to `max_runs` of the direct pass's member runs (seeded), one batch per run with one row
    per tested node plus a clean row. The residual at L is read with a hook on decoder layer L-1.

    The same batches run on up to ABLATION_OTHER_RUNS member-free runs of the direct pass's baseline sample
    (ablation_other_runs). Per batch row, two means of h_L . u (weighted by tokens): M over the member rows of the
    member runs, and N over the other tokens: the non-member generated rows of the member runs plus every generated
    row of the member-free runs. An ablation that shifts every token moves N as much as M, which is not a loss of the
    finding, so
        effect_c = [M_clean - M_ablated] - [N_clean - N_ablated]   (member_shift - baseline_shift)
    (ablation_effects), and F_clean = M_clean - N_clean. Only when N is empty (every run has members) is effect_c the
    member shift alone, baseline_shift null, F_clean M_clean minus the direct pass's baseline from the stored states,
    and the result's ablation_warning says so. An ablation's frac is effect / F_clean, compared with the direct frac for the
    disagree flag. A clean replay that gives the finding no size or the opposite sign to the direct pass's F raises
    FindingError. Each tested component gets {"effect", "frac", "disagree", "member_shift", "baseline_shift"}. Saves
    and returns the updated result (ablation_top: the number of nodes tested; ablation_runs: the member runs;
    ablation_other_runs: the member-free runs; ablation_nonmembers_used: the N rows, 0 for the fallback;
    ablation_warning: a sentence or None)."""
    if not 1 <= top <= ABLATION_MAX_TOP:
        raise ValueError(f"top must be 1 to {ABLATION_MAX_TOP}, not {top}")
    result = load(store, eid, finding.key())
    means = component_means(store, eid, finding.key())
    if result is None or means is None or "cap" not in result or "baseline_cap" not in result:
        raise FindingError("Run direct contribution first.")
    L = finding.layer
    u, _ = finding_size(ds, store, members, L)
    rm, mem, base = _ablation_rows(ds, members, result, max_runs)
    h = ds.layer(L)
    base_proj = float(h[base].mean(0, dtype=np.float64) @ u)
    comps = result["components"]
    tested = [c for c in comps if c["kind"] != "embedding"][:top]
    tested_nodes = [Node.parse(c["key"]) for c in tested]
    t = ds.tokens
    in_mem = np.zeros(len(t), bool)
    in_mem[mem] = True
    ro = ablation_other_runs(ds, members, result)
    runs = np.concatenate([rm, ro])
    in_non = np.isin(t.run, runs) & ds.generated() & ~in_mem  # the other tokens: N
    n_non = int(in_non.sum())
    u_t = torch.tensor(u, dtype=torch.float32, device=rt.dev)
    rows = [{}] + [{n: (torch.from_numpy(means[n.key()]).to(rt.dev), 0.0)} for n in tested_nodes]
    sums_M = torch.zeros(len(rows), dtype=torch.float64, device=rt.dev)
    sums_N = torch.zeros(len(rows), dtype=torch.float64, device=rt.dev)
    got = {}

    def grab(mod, args, out):
        got["h"] = out[0] if isinstance(out, tuple) else out

    with rt.lock, torch.inference_mode():
        for i, run in enumerate(runs):
            r_rows = np.flatnonzero(t.run == run)
            r_rows = r_rows[np.argsort(t.pos[r_rows], kind="stable")]
            ids = [int(x) for x in t.token_id[r_rows]]
            mm = torch.from_numpy(in_mem[r_rows]).to(rt.dev)
            nn = torch.from_numpy(in_non[r_rows]).to(rt.dev)
            for c0 in range(1, max(len(rows), 2), ABLATION_CHUNK):  # tested rows in chunks, the clean row first
                chunk = [rows[0]] + rows[c0:c0 + ABLATION_CHUNK]
                handle = rt.layers[L - 1].register_forward_hook(grab)
                try:
                    forward(rt, ids, chunk, positions=[len(ids) - 1])
                finally:
                    handle.remove()
                x = got.pop("h")
                if x.shape[:2] != (len(chunk), len(ids)):
                    raise RuntimeError(f"residual at layer {L} has shape {tuple(x.shape)}, expected "
                                       f"({len(chunk)}, {len(ids)}, d)")
                p = (x.float() @ u_t).double()  # [rows, T]
                pm, pn = p[:, mm].sum(1), p[:, nn].sum(1)
                if c0 == 1:  # the clean row is the same in every chunk: count it once
                    sums_M[0] += pm[0]
                    sums_N[0] += pn[0]
                sums_M[c0:c0 + len(chunk) - 1] += pm[1:]
                sums_N[c0:c0 + len(chunk) - 1] += pn[1:]
                del x, p
            progress(i + 1, len(runs))
    proj_M = (sums_M / len(mem)).cpu().numpy()  # mean h_L . u per row: clean, then each ablated node
    proj_N = (sums_N / n_non).cpu().numpy() if n_non else None
    F_clean = float(proj_M[0] - (proj_N[0] if n_non else base_proj))
    F = result["F"]
    if abs(F_clean) <= 1e-3 * abs(F):
        raise FindingError(f"Replaying the tested runs gives the finding no size at layer {L} (direct contribution "
                           f"measured {F:.4g}), so ablation effects cannot be expressed as fractions of it.")
    if (F_clean > 0) != (F > 0):
        raise FindingError(f"Replaying the tested runs gives the finding the opposite sign at layer {L} "
                           f"({F_clean:.4g}; direct contribution measured {F:.4g}), so ablation effects cannot be "
                           f"compared with direct shares.")
    e = ablation_effects(proj_M[0], proj_N[0] if n_non else None, proj_M[1:], proj_N[1:] if n_non else None)
    for c in comps:
        c["ablation"] = None
    for j, c in enumerate(tested):
        effect = float(e["effect"][j])
        frac = effect / F_clean
        c["ablation"] = {"effect": effect, "frac": frac, "disagree": disagree(c["frac"], frac),
                         "member_shift": float(e["member_shift"][j]),
                         "baseline_shift": None if e["baseline_shift"] is None else float(e["baseline_shift"][j])}
    result.pop("finding", None)
    result.update(F_clean=F_clean, ablation_top=len(tested), ablation_runs=len(rm), ablation_members_used=len(mem),
                  ablation_other_runs=len(ro), ablation_nonmembers_used=n_non,
                  ablation_warning=None if n_non else NO_OTHER_TOKENS, ablation_skipped=[EMBEDDING])
    save(store, eid, finding, result)
    return {"finding": finding.to_dict(), **result}
