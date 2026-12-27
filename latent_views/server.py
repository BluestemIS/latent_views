"""HTTP server for latent_views: experiments, the background job, maps, scores, divergence, discovery, labels and
finding sources.

    uv run python -m latent_views.server [--model unsloth/Qwen3.5-2B] [--host 127.0.0.1] [--port 8810] [--data-dir ./data]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from llm_common.runtime import DEFAULT_MODEL, MODELS
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from latent_views import comparison, similarity, sources
from latent_views.anomaly import load_b
from latent_views.anomaly_spans import SORTS, span_detail, span_list
from latent_views.depth_profile import load_c
from latent_views.analysis import direction, divergence, label_scores, layer_view, load_view, save_view
from latent_views.capture import REPLACEMENT, d_model, n_points, token_texts
from latent_views.dataset import Dataset, DatasetError
from latent_views.discovery import retag
from latent_views.experiments import estimate_tokens, format_prompt, starters, validate
from latent_views import umap_layout
from latent_views.jobs import JobBusy, Jobs, Pooled
from latent_views.replay import check_replay
from latent_views.store import RESERVE_BYTES, ExperimentSpec, Store, disk_estimate, free_bytes

STATIC = Path(__file__).parent / "static"
COMPUTE_WAIT = 30  # seconds a request waits for the GPU held by another request before answering 409
DISCOVERY_CACHE = 4  # parsed discovery files kept in memory
DATASET_CACHE = 8  # opened experiments (token tables) kept in memory, least recently used dropped first
DIRECTION_CACHE = 64  # behavior directions (one per experiment and layer, d_model floats each)
MAX_K = 256
DISCOVERY_FILE = re.compile(r"^discovery-(token|smooth)-k(\d+)\.json$")
SOURCES_KEY = re.compile(r"^[A-Za-z0-9-]+$")  # what Finding.key() gives; never a path separator or a dot
VARIANTS = ("token", "smooth")
KINDS = ("cluster", "label", "set")


COLOR = r"^#[0-9a-fA-F]{6}$"


class SetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    color: str = Field(pattern=COLOR)
    prompts: list[str]
    items: list[str | None] | None = None
    system: str | None = None
    kind: Literal["chat", "raw"] = "chat"


class SpecIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    type: Literal["behavior", "atlas", "discovery"]
    model: str
    sets: list[SetIn]
    samples: int = 1
    max_new_tokens: int = 64
    temperature: float = 0.7
    seed: int = 0
    pool: list[str] = []
    replay_of: str | None = None  # accepted so a spec round-trips; a capture request never sets it (see create)


class LabelIn(BaseModel):
    name: str
    color: str = Field(pattern=COLOR)
    spans: list[tuple[int, int, int]]


class DiscoveryReq(BaseModel):
    variant: str = "token"
    ks: list[int] = [8, 16, 32]


class SourcesReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    layer: int
    name: str | None = None
    variant: str | None = None
    k: int | None = None
    cluster: int | None = None


class AblateReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top: int = 20


LABELS = TypeAdapter(list[LabelIn])


def _sentences(errors, what: str) -> list[str]:
    return [f"The {what} field {'.'.join(map(str, x['loc'])) or '(top level)'} is invalid: {x['msg']}."
            for x in errors]


def _gb(n: float) -> str:
    return f"{n / 1024 ** 3:.1f} GB"


def jsonable(x: Any) -> Any:
    """x with numpy arrays and scalars as lists and numbers, and NaN or infinite floats as None."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind == "f":
            bad = ~np.isfinite(x)
            if bad.any():
                o = x.astype(object)
                o[bad] = None
                return [jsonable(v) for v in o] if x.ndim > 1 else o.tolist()
        return x.tolist()
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def float32_list(x: np.ndarray) -> list:
    """x as a list of floats rounded to about float32 precision relative to its largest magnitude (short JSON);
    NaN and infinities as None."""
    x = np.asarray(x, np.float64)
    finite = np.isfinite(x)
    m = float(np.abs(x[finite]).max()) if finite.any() else 0.0
    if m > 0:
        x = np.round(x, 6 - int(np.floor(np.log10(m))))
    return jsonable(x) if not finite.all() else x.tolist()


def make_app(rt, store: Store, jobs: Jobs | None = None) -> FastAPI:
    """The app. At creation, experiments left `running` by a previous process are marked `interrupted`.

    rt is a loaded llm_common Runtime. Endpoints that do not run the model use only: rt.name, rt.lock (an RLock),
    rt.encode(text) -> list of token ids (only its length is used), rt.tok.apply_chat_template (through
    experiments.format_prompt, for the size estimate), len(rt.layers) and
    rt.model.config.hidden_size (for n_points and d_model); a stub with those is enough for tests."""
    app = FastAPI(title="latent_views")

    @app.exception_handler(RequestValidationError)
    async def bad_request(_req: Request, e: RequestValidationError):
        return JSONResponse({"detail": _sentences(e.errors(), "request")}, status_code=400)
    jobs = jobs or Jobs(rt, store)
    store.mark_interrupted()
    P, D = n_points(rt), d_model(rt)
    datasets: OrderedDict[str, Dataset] = OrderedDict()  # token tables only: never call .layer on these
    directions: OrderedDict[tuple[str, int], tuple[np.ndarray, float]] = OrderedDict()
    discovery_cache: OrderedDict[tuple[str, str, int], tuple[int, dict, list[dict]]] = OrderedDict()
    gens: dict[str, int] = {}  # bumped when an experiment's labels change (its cached label scores go stale); a
    # label-score compute that started before a bump does not save its (stale) result. Entries are never removed (a
    # reset would re-validate old computes). Views and set scores do not depend on the labels and are kept.
    state = threading.RLock()  # guards the four dicts above, and makes check-and-save / invalidate one step each

    # ---- helpers ----------------------------------------------------------------------------------------------

    def known(eid: str) -> str:
        """eid if it is an experiment in the store, else 404 (no path outside store.root is ever touched)."""
        if not eid or eid in (".", "..") or "/" in eid or "\\" in eid or "\x00" in eid:
            raise HTTPException(404, f"There is no experiment '{eid}'.")
        if not (store.root / eid / "experiment.json").is_file():
            raise HTTPException(404, f"There is no experiment '{eid}'.")
        return eid

    def meta(eid: str) -> dict:
        try:
            return store.meta(eid)
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(409, f"Experiment '{eid}' is unreadable ({e}).")

    def require_done(eid: str) -> None:
        known(eid)
        m = meta(eid)
        if m["status"] != "done":
            why = f" ({m['error']})" if m.get("error") else ""
            raise HTTPException(409, f"Experiment '{eid}' is {m['status']}, not done{why}, so it has no map.")

    def dataset(eid: str) -> Dataset:
        require_done(eid)
        with state:
            ds = datasets.get(eid)
            if ds is not None:
                datasets.move_to_end(eid)
        if ds is None:
            ds = fresh(eid)
            repair_texts(ds)
            with state:
                ds = datasets.setdefault(eid, ds)
                datasets.move_to_end(eid)
                while len(datasets) > DATASET_CACHE:
                    datasets.popitem(last=False)
        return ds

    def repair_texts(ds: Dataset) -> None:
        """Experiments captured before token_texts decoded each token alone, so a character split over tokens shows
        as replacement characters: rebuild those runs' texts from their token ids (in memory; the store is not
        changed). Needs the real tokenizer; a stub runtime has none."""
        if not hasattr(getattr(rt, "tok", None), "decode"):
            return
        t = ds.tokens
        bad = {int(t.run[i]) for i, x in enumerate(t.text) if REPLACEMENT in x}
        for run in bad:
            rows = np.flatnonzero(t.run == run)
            rows = rows[np.argsort(t.pos[rows], kind="stable")]
            for r, x in zip(rows, token_texts(rt.tok, t.token_id[rows].tolist())):
                t.text[r] = x

    def fresh(eid: str) -> Dataset:
        try:
            return Dataset.open(store, eid)
        except DatasetError as e:
            raise HTTPException(409, str(e))

    def gen_of(eid: str) -> int:
        with state:
            return gens.get(eid, 0)

    @contextmanager
    def gpu() -> Iterator[None]:
        """Hold rt.lock for an on-demand computation (it uses the GPU, as a running job does). While a job runs,
        answer 409 at once; wait only for another request's computation."""
        def busy():
            s = jobs.status()
            return HTTPException(409, f"A job is running (experiment '{s['eid']}', {s['stage']}) and holds the GPU; "
                                      f"this needs computing and will be available when the job finishes.")
        if jobs.busy:
            raise busy()
        if not rt.lock.acquire(timeout=COMPUTE_WAIT):
            if jobs.busy:
                raise busy()
            raise HTTPException(409, "Another request is computing on the GPU; try again shortly.")
        try:
            yield
        finally:
            rt.lock.release()

    def save_if_current(eid: str, gen: int, save) -> None:
        with state:
            if gens.get(eid, 0) == gen:
                save()

    def write_atomic(path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def check_layer(k: int) -> None:
        if not 0 <= k < P:
            raise HTTPException(400, f"layer must be between 0 and {P - 1} (got {k}).")

    def check_mode(mode: str) -> None:
        if mode not in ("token", "run"):
            raise HTTPException(400, f"mode is token or run (got '{mode}').")

    def views(eid: str, mode: str, upto: int) -> list[dict]:
        """The cached views of points 0..upto, computing the missing ones (signs aligned from point 0 up). Views do
        not depend on the labels."""
        cache = store.cache_dir(eid)
        out = []
        try:
            for k in range(upto + 1):
                out.append(load_view(cache, mode, k))
            return out
        except FileNotFoundError:
            pass
        with gpu():
            ds, prev, out = fresh(eid), None, []
            for k in range(upto + 1):
                try:
                    v = load_view(cache, mode, k)
                except FileNotFoundError:
                    v = layer_view(ds, k, mode, prev)
                    save_view(cache, mode, k, v)
                prev = v["components"]
                out.append(v)
        return out

    def set_only(sc: dict, names: set[str]) -> dict:
        """sc without hand-label entries (caches written before label scores were kept apart embed them)."""
        return {k: v for k, v in sc.items() if k in names}

    def set_names(eid: str) -> set[str]:
        return {x.name for x in dataset(eid).sets}

    def set_scores(eid: str) -> dict:
        """{mode: [per layer {set name: score}]}: from cache/scores.json, else from the views (computing them)."""
        path = store.cache_dir(eid) / "scores.json"
        try:
            doc = json.loads(path.read_text())
        except FileNotFoundError:
            doc = {mode: [v["scores"] for v in views(eid, mode, P - 1)] for mode in ("token", "run")}
            write_atomic(path, json.dumps(doc).encode())
        names = set_names(eid)
        return {mode: [set_only(sc, names) for sc in doc[mode]] for mode in ("token", "run")}

    def label_path(eid: str, mode: str) -> Path:
        return store.cache_dir(eid) / f"label-scores-{mode}.json"

    def cached_label_scores(eid: str, mode: str) -> dict[str, dict]:
        """{str(layer): {label key: score}} for the layers computed since the labels last changed."""
        with state:
            try:
                return json.loads(label_path(eid, mode).read_text())
            except FileNotFoundError:
                return {}

    def layer_label_scores(eid: str, mode: str, k: int) -> dict:
        """The hand-label scores at point k: cached in cache/label-scores-{mode}.json, else computed for this layer
        alone (with the GPU) and cached unless the labels changed meanwhile."""
        if not store.labels(eid):
            return {}
        hit = cached_label_scores(eid, mode).get(str(k))
        if hit is not None:
            return hit
        with gpu():
            gen = gen_of(eid)  # before the labels are read: a change after this refuses the save below
            hit = cached_label_scores(eid, mode).get(str(k))  # another request may have computed it meanwhile
            if hit is not None:
                return hit
            sc = label_scores(fresh(eid), k, mode)

            def save():
                doc = cached_label_scores(eid, mode)
                doc[str(k)] = sc
                write_atomic(label_path(eid, mode), json.dumps(doc).encode())
            save_if_current(eid, gen, save)
        return sc

    def run_sets(ds: Dataset) -> np.ndarray:
        t = ds.tokens
        out = np.zeros(int(t.run.max()) + 1 if len(t) else 0, np.int64)
        out[t.run] = t.set
        return out

    def check_spec(body: Any) -> tuple[ExperimentSpec | None, list[str], int, int, int]:
        """(spec or None, error sentences, estimated tokens, bytes, free bytes)."""
        free = free_bytes(store.root)
        try:
            spec = ExperimentSpec.from_dict({**SpecIn.model_validate(body).model_dump(), "replay_of": None})
        except ValidationError as e:
            return None, _sentences(e.errors(), "experiment"), 0, 0, free
        count = lambda text: len(rt.encode(text))
        errs = validate(spec, count, MODELS)
        formatted = lambda s, text: len(rt.encode(format_prompt(rt.tok, s, text)))  # with chat template and system
        if spec.model in MODELS and spec.model != rt.name:
            errs.append(f"This server runs {rt.name}, not {spec.model}; restart it with --model {spec.model} to "
                        f"use that model.")
        rows = {e["id"]: e for e in store.list(include_bytes=False)}
        for i, pid in enumerate(spec.pool):
            e = rows.get(pid)
            if pid in spec.pool[:i]:
                errs.append(f"Pooled experiment '{pid}' is listed twice.")
            elif e is None:
                errs.append(f"Pooled experiment '{pid}' does not exist (it may have been deleted).")
            elif e["status"] != "done":
                errs.append(f"Pooled experiment '{pid}' is {e['status']}, not done.")
            elif e["model"] != spec.model:
                errs.append(f"Pooled experiment '{pid}' ran on {e['model']}, not {spec.model}.")
            elif (store.meta(pid)["n_points"], store.meta(pid)["d_model"]) != (P, D):
                errs.append(f"Pooled experiment '{pid}' has different readout points or state size.")
        tokens = estimate_tokens(spec, formatted)
        size = disk_estimate(tokens, P, D)
        if size > free - RESERVE_BYTES:
            errs.append(f"Not enough disk space: this run needs about {_gb(size)}, {_gb(free)} is free and "
                        f"{_gb(RESERVE_BYTES)} is kept in reserve. Make the run smaller or free some disk.")
        return spec, errs, tokens, size, free

    def discovery_doc(eid: str, variant: str, k: int) -> tuple[dict, list[dict]]:
        """(the discovery file without members, per layer {cluster id: member rows}), parsed once per file version."""
        known(eid)
        if variant not in ("token", "smooth"):
            raise HTTPException(400, f"variant is token or smooth (got '{variant}').")
        path = store.cache_dir(eid) / f"discovery-{variant}-k{k}.json"
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            raise HTTPException(404, "not run")
        key = (eid, variant, k)
        with state:
            hit = discovery_cache.get(key)
        if hit is None or hit[0] != mtime:
            doc = json.loads(path.read_text())
            if retag(doc, dataset(eid)):  # written before the word-class/topic/mode rule: re-tag and save once
                write_atomic(path, json.dumps(doc).encode())
                mtime = path.stat().st_mtime_ns
            members = [{str(c["id"]): np.asarray(c.pop("members"), np.int64) for c in layer}
                       for layer in doc["layers"]]
            hit = (mtime, doc, members)
        with state:
            discovery_cache[key] = hit
            discovery_cache.move_to_end(key)
            while len(discovery_cache) > DISCOVERY_CACHE:
                discovery_cache.popitem(last=False)
        return hit[1], hit[2]

    # ---- endpoints ---------------------------------------------------------------------------------------------

    @app.get("/api/info")
    def info():
        return {"model": rt.name, "n_points": P, "d_model": D, "free_bytes": free_bytes(store.root), "models": MODELS,
                "umap": umap_layout.available()}

    @app.get("/api/starters")
    def get_starters():
        return {k: v.to_dict() for k, v in starters(rt.name).items()}

    @app.post("/api/estimate")
    def estimate(body: Any = Body(...)):
        spec, errs, tokens, size, free = check_spec(body)
        return {"tokens": tokens, "bytes": size, "free_bytes": free, "ok": spec is not None and not errs,
                "errors": errs}

    @app.post("/api/experiments")
    def create(body: Any = Body(...)):
        spec, errs, *_ = check_spec(body)
        if errs:
            raise HTTPException(400, errs)
        try:
            return {"id": jobs.start(spec)}
        except JobBusy as e:
            raise HTTPException(409, str(e))

    @app.post("/api/experiments/{eid}/replay")
    def replay(eid: str):
        known(eid)
        meta(eid)
        try:
            errs = check_replay(rt, store, eid)
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise HTTPException(409, f"Experiment '{eid}' is unreadable ({e}).")
        if errs:
            raise HTTPException(400, errs)
        try:
            return {"id": jobs.start_replay(eid)}
        except JobBusy as e:
            raise HTTPException(409, str(e))

    @app.get("/api/experiments/{eid}/replays")
    def replays(eid: str):
        known(eid)
        rows = [e for e in store.list(include_bytes=False) if e["replay_of"] == eid]
        return [{"id": e["id"], "model": e["model"], "status": e["status"], "n_tokens": e["n_tokens"]}
                for e in sorted(rows, key=lambda e: (e["created"] or "", e["id"]), reverse=True)]

    @app.get("/api/experiments")
    def list_experiments():
        return store.list()

    @app.get("/api/experiments/{eid}")
    def detail(eid: str):
        known(eid)
        m = meta(eid)
        try:
            spec = store.spec(eid)
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(409, f"Experiment '{eid}' is unreadable ({e}).")
        sets, sources = spec.sets, [eid]
        if m["status"] == "done":
            ds = dataset(eid)
            t, sets, sources, source = ds.tokens, ds.sets, ds.sources, ds.tokens.source
        else:  # partial or failed data: its own token table only (never pooled, never analysed)
            t = store.tokens(eid)
            source = np.zeros(len(t), np.int32)
        runs = []
        if len(t):
            ids, first, n = np.unique(t.run, return_index=True, return_counts=True)
            gen = np.bincount(t.run, weights=~t.is_prompt, minlength=int(ids.max()) + 1)
            for r, f, c in zip(ids.tolist(), first.tolist(), n.tolist()):
                runs.append({"run": r, "set": int(t.set[f]), "prompt": int(t.prompt[f]), "sample": int(t.sample[f]),
                             "n_generated": int(gen[r]), "first_row": f, "n_rows": c, "source": int(source[f])})
        found = [DISCOVERY_FILE.match(p.name) for p in store.cache_dir(eid).iterdir()]
        discovery = sorted(({"variant": f[1], "k": int(f[2])} for f in found if f),
                           key=lambda d: (d["variant"], d["k"]))
        return {"id": eid, "spec": spec.to_dict(), "meta": m, "sets": [asdict(s) for s in sets], "sources": sources,
                "runs": runs, "discovery": discovery,
                "umap": {m: umap_layout.has_layout(store, eid, m) for m in umap_layout.MODES}}

    @app.delete("/api/experiments/{eid}")
    def delete(eid: str):
        known(eid)
        try:
            jobs.delete(eid)
        except (JobBusy, Pooled) as e:
            raise HTTPException(409, str(e))
        with state:  # pooled datasets may have read it; gens stay (see above)
            datasets.clear()
            directions.clear()
            discovery_cache.clear()
            similarity_cache.clear()
            comparison_cache.clear()
            stale_memo.clear()
        return {"deleted": eid}

    @app.get("/api/job")
    def job():
        return jobs.status()

    @app.get("/api/experiments/{eid}/view")
    def view(eid: str, layer: int, mode: str = "token", projection: str = "pca"):
        check_mode(mode)
        check_layer(layer)
        if projection not in ("pca", "umap"):
            raise HTTPException(400, f"projection is pca or umap (got '{projection}').")
        ds = dataset(eid)
        layout = None
        if projection == "umap":
            if not umap_layout.has_layout(store, eid, mode):
                raise HTTPException(404, "No UMAP layout yet.")
            try:
                layout = umap_layout.load_layout(store, eid, mode, layer)
            except (OSError, ValueError, KeyError) as e:
                raise HTTPException(404, f"No UMAP layout yet ({e}).")
        try:  # a cached view is already sign-aligned (written in order from point 0): load only this one
            v = load_view(store.cache_dir(eid), mode, layer)
        except FileNotFoundError:
            v = views(eid, mode, layer)[-1]
        rows = v["rows"]
        # the geometry and set scores never wait for the GPU once cached; label scores not yet computed for this layer
        # do, so while a job (or another request) holds it the view comes back without them and says why
        try:
            labels, pending = layer_label_scores(eid, mode, layer), None
        except HTTPException as e:
            if e.status_code != 409:
                raise
            labels, pending = {}, e.detail
        scores = {**set_only(v["scores"], {s.name for s in ds.sets}), **labels}
        if mode == "token":
            sets, runs = ds.tokens.set[rows], ds.tokens.run[rows]
        else:
            sets, runs = run_sets(ds)[rows], rows
        # built here rather than by FastAPI's encoder, which walks every number again (slow at ~77k points);
        # "components" is left out (the page does not use it)
        doc = {"layer": layer, "mode": mode, "coords": float32_list(v["coords"]), "rows": rows.tolist(),
               "var_ratio": jsonable(v["var_ratio"]), "scores": jsonable(scores),
               "regions": jsonable(v["regions"]), "sets": sets.tolist(), "runs": runs.tolist(),
               "labels_pending": pending}
        if layout is not None:  # the PCA view's rows, laid out by UMAP
            coords, center, scale = layout
            if len(coords) != len(rows):
                raise HTTPException(409, "The UMAP layout does not match this view's points; compute it again.")
            xyz = np.asarray(coords, np.float64).reshape(-1, 3)
            point_set = np.array([x.name for x in ds.sets], dtype=object)[np.asarray(sets)]
            for name, r in (doc["regions"] or {}).items():  # centroids of the points as laid out here
                members = point_set == name
                if members.any():
                    r["centroid"] = xyz[members].mean(0).tolist()
            doc.update(coords=float32_list(np.asarray(coords).reshape(-1)), center=center, scale=scale, projection="umap")
        return Response(json.dumps(doc, allow_nan=False), media_type="application/json")

    @app.get("/api/experiments/{eid}/scores")
    def get_scores(eid: str):
        """Set scores at every layer, plus the hand-label scores of the layers computed since the labels last
        changed (a view computes its layer's; this never computes label scores, so it never holds the GPU long)."""
        dataset(eid)
        doc = set_scores(eid)
        for mode in ("token", "run"):
            labs = cached_label_scores(eid, mode) if store.labels(eid) else {}
            doc[mode] = [{**sc, **labs.get(str(k), {})} for k, sc in enumerate(doc[mode])]
        return jsonable(doc)

    @app.get("/api/experiments/{eid}/runs/{run}")
    def run_tokens(eid: str, run: int, layer: int | None = None):
        ds = dataset(eid)
        t = ds.tokens
        rows = np.flatnonzero(t.run == run)
        if len(rows) == 0:
            raise HTTPException(404, f"Experiment '{eid}' has no run {run}.")
        out = [{"row": int(r), "pos": int(t.pos[r]), "text": t.text[r], "prob": t.prob[r], "is_prompt": t.is_prompt[r]}
               for r in rows]
        if layer is not None:
            check_layer(layer)
        if layer is not None and len(ds.sets) == 2:
            with state:
                d = directions.get((eid, layer))
                if d is not None:
                    directions.move_to_end((eid, layer))
            if d is None:
                X = np.concatenate([store.layer(sid, layer) for sid in ds.sources])  # a float16 copy of the layer
                gen = ds.generated()
                d = direction(X[gen], t.set[gen] == 0)
                with state:
                    directions[(eid, layer)] = d
                    while len(directions) > DIRECTION_CACHE:
                        directions.popitem(last=False)
            unit, mid = d
            src = int(t.source[rows[0]])  # a run's rows are contiguous, in one source
            start = int(np.searchsorted(t.source, src))
            X = store.layer(ds.sources[src], layer)[rows - start]
            proj = X.astype(np.float32) @ unit - mid
            for d, p in zip(out, proj.tolist()):
                d["proj"] = p
        return jsonable({"run": run, "layer": layer, "tokens": out})

    @app.get("/api/experiments/{eid}/tokens-at")
    def tokens_at(eid: str, pos: int):
        """Every run's generated token at generated position pos (0 = the first generated token), in one request:
        {"pos", "runs": [{"run", "row", "text"} or {"run", "ended": number of generated tokens}]}, by run id."""
        if pos < 0:
            raise HTTPException(400, f"pos must be 0 or more (got {pos}).")
        t = dataset(eid).tokens
        gen = np.flatnonzero(~t.is_prompt)
        gen = gen[np.lexsort((t.pos[gen], t.run[gen]))]  # generated rows by run, then position
        runs, first, count = np.unique(t.run[gen], return_index=True, return_counts=True)
        out = []
        all_runs = np.unique(t.run)
        idx = {int(r): i for i, r in enumerate(runs)}
        for r in all_runs.tolist():
            i = idx.get(r)
            n = int(count[i]) if i is not None else 0
            if pos < n:
                row = int(gen[first[i] + pos])
                out.append({"run": r, "row": row, "text": t.text[row]})
            else:
                out.append({"run": r, "ended": n})
        return {"pos": pos, "runs": out}

    @app.get("/api/experiments/{eid}/divergence")
    def get_divergence(eid: str):
        ds = dataset(eid)
        if len(ds.sets) != 2:
            raise HTTPException(404, f"Divergence compares 2 sets; experiment '{eid}' has {len(ds.sets)}.")
        path = store.cache_dir(eid) / "divergence.npy"
        if not path.exists():
            with gpu():
                gen = ds.generated()
                runs = ds.tokens.run[gen]
                max_pos = int(np.bincount(runs).max()) if len(runs) else 0
                div = divergence(fresh(eid), max_pos)
                tmp = path.with_name(path.name + ".tmp")
                with open(tmp, "wb") as f:
                    np.save(f, div)
                os.replace(tmp, path)
        return {"values": jsonable(np.load(path))}

    @app.get("/api/experiments/{eid}/discovery")
    def get_discovery(eid: str, variant: str = "token", k: int = 8):
        doc, _ = discovery_doc(eid, variant, k)
        return jsonable(doc)

    @app.get("/api/experiments/{eid}/discovery/members")
    def get_members(eid: str, layer: int, variant: str = "token", k: int = 8):
        _, members = discovery_doc(eid, variant, k)
        if not 0 <= layer < len(members):
            raise HTTPException(400, f"layer must be between 0 and {len(members) - 1} (got {layer}).")
        return jsonable(members[layer])

    @app.post("/api/experiments/{eid}/discovery")
    def run_discovery(eid: str, req: DiscoveryReq):
        known(eid)
        if req.variant not in ("token", "smooth"):
            raise HTTPException(400, f"variant is token or smooth (got '{req.variant}').")
        if not req.ks or any(not 2 <= k <= MAX_K for k in req.ks):
            raise HTTPException(400, f"ks must list cluster counts between 2 and {MAX_K}.")
        dataset(eid)
        try:
            jobs.start_discovery(eid, req.variant, tuple(dict.fromkeys(req.ks)))
        except JobBusy as e:
            raise HTTPException(409, str(e))
        return jobs.status()

    @app.post("/api/experiments/{eid}/umap")
    def run_umap(eid: str):
        known(eid)
        if not umap_layout.available():
            raise HTTPException(400, "UMAP needs cuML (the umap dependency group): run uv sync, then restart the server")
        dataset(eid)
        try:
            jobs.start_umap(eid)
        except JobBusy as e:
            raise HTTPException(409, str(e))
        return jobs.status()

    def same_model(ds: Dataset) -> None:
        """409 unless the experiment and every pooled one were captured with the model this server runs (replays
        must use the model that wrote the states)."""
        for sid in ds.sources:
            model = store.spec(sid).model
            if model != rt.name:
                raise HTTPException(409, f"This experiment was captured with {model}; the server runs {rt.name}.")

    @app.post("/api/experiments/{eid}/anomalies")
    def run_anomalies(eid: str, body: dict = Body(...)):
        known(eid)
        what = body.get("what")
        if what not in ("b", "c"):
            raise HTTPException(400, f"what is b or c (got '{what}').")
        ds = dataset(eid)
        if what == "c":
            same_model(ds)
        try:
            jobs.start_anomaly(eid, what)
        except JobBusy as e:
            raise HTTPException(409, str(e))
        return jobs.status()

    def check_percentile(percentile: float) -> None:
        if not 0 < percentile < 100:
            raise HTTPException(400, f"percentile must be above 0 and below 100 (got {percentile}).")

    @app.get("/api/experiments/{eid}/anomalies")
    def get_anomalies(eid: str, percentile: float = 99.0, sort: str = "b", limit: int = 100):
        known(eid)
        check_percentile(percentile)
        if sort not in SORTS:
            raise HTTPException(400, f"sort is one of {', '.join(SORTS)} (got '{sort}').")
        if not 1 <= limit <= 1000:
            raise HTTPException(400, f"limit must be between 1 and 1000 (got {limit}).")
        ds = dataset(eid)
        b_status, b = load_b(store, eid, ds)
        c_status, c = load_c(store, eid, ds, rt)
        if c_status != "ok":
            c = None
        if b_status != "ok":
            return {"b_status": b_status, "c_status": c_status, "header": {}, "spans": []}
        try:
            out = span_list(ds, b, c, percentile, sort, limit)
        except ValueError as e:
            raise HTTPException(400, f"{e}.")
        return jsonable({"b_status": b_status, "c_status": c_status, **out})

    @app.get("/api/experiments/{eid}/anomalies/span")
    def get_anomaly_span(eid: str, run: int, start: int, end: int, percentile: float = 99.0):
        known(eid)
        check_percentile(percentile)
        ds = dataset(eid)
        b_status, b = load_b(store, eid, ds)
        if b_status != "ok":
            raise HTTPException(404, "Anomaly scores are not computed for this experiment.")
        n = int((ds.tokens.run == run).sum())
        if n == 0:
            raise HTTPException(400, f"There is no run {run}.")
        if not 0 <= start <= end < n:
            raise HTTPException(400, f"The span must satisfy 0 <= start <= end < {n} (the length of run {run}).")
        c_status, c = load_c(store, eid, ds, rt)
        if c_status != "ok":
            c = None
        return jsonable(span_detail(ds, b, c, run, start, end, lambda i: rt.tok.decode([int(i)]), percentile))

    def sources_key(key: str) -> str:
        if not SOURCES_KEY.match(key):
            raise HTTPException(404, "not run")
        return key

    @app.post("/api/experiments/{eid}/sources")
    def run_sources(eid: str, req: SourcesReq):
        """Resolve the finding; its result if already computed ({"key", "cached": true}), else start the direct
        contribution job (202 {"key"})."""
        known(eid)
        if req.kind not in KINDS:
            raise HTTPException(400, f"kind is cluster, label or set (got '{req.kind}').")
        if req.variant is not None and req.variant not in VARIANTS:
            raise HTTPException(400, f"variant is token or smooth (got '{req.variant}').")
        ds = dataset(eid)
        same_model(ds)
        try:
            finding, members = sources.resolve(ds, store, eid, req.kind, req.layer, req.name, req.variant, req.k,
                                               req.cluster)
        except sources.FindingError as e:
            raise HTTPException(400, str(e))
        key = finding.key()
        hit = sources.load(store, eid, key)
        # another finding stored under this key would be a key collision: recompute rather than serve it
        if hit is not None and hit.get("finding") == finding.to_dict():
            return {"key": key, "cached": True}
        try:
            jobs.start_sources(eid, finding, members, "direct")
        except JobBusy as e:
            raise HTTPException(409, str(e))
        return JSONResponse({"key": key}, status_code=202)

    @app.post("/api/experiments/{eid}/sources/{key}/ablate")
    def run_ablation(eid: str, key: str, req: AblateReq):
        """Start mean ablation of the result's top components by direct share (202 {"key"})."""
        known(eid)
        if not 1 <= req.top <= sources.ABLATION_MAX_TOP:
            raise HTTPException(400, f"top must be between 1 and {sources.ABLATION_MAX_TOP} (got {req.top}).")
        result = sources.load(store, eid, sources_key(key))
        if (result is None or "cap" not in result or "baseline_cap" not in result
                or not sources.means_path(store, eid, key).exists()):
            raise HTTPException(409, "Run direct contribution first.")
        ds = dataset(eid)
        same_model(ds)
        f = sources.Finding.from_dict(result["finding"])
        try:
            finding, members = sources.resolve(ds, store, eid, f.kind, f.layer, f.name, f.variant, f.k, f.cluster)
        except sources.FindingError as e:
            raise HTTPException(409, f"This result's finding no longer resolves: {e}")
        if finding.key() != key:
            what = f"The label '{f.name}'" if f.kind == "label" else "This finding"
            raise HTTPException(409, f"{what} has changed since this result was computed; run direct contribution "
                                     f"for it again.")
        try:
            jobs.start_sources(eid, finding, members, "ablate", req.top)
        except JobBusy as e:
            raise HTTPException(409, str(e))
        return JSONResponse({"key": key}, status_code=202)

    @app.get("/api/experiments/{eid}/sources/{key}")
    def get_sources(eid: str, key: str):
        result = sources.load(store, known(eid), sources_key(key))
        if result is None:
            raise HTTPException(404, "not run")
        return jsonable(result)

    similarity_cache: OrderedDict = OrderedDict()
    SIMILARITY_CACHE_MAX = 32

    @app.get("/api/experiments/{eid}/similarity")
    def get_similarity(eid: str, layer: int, variant: str = "token", k: int = 8, other: str | None = None):
        """The findings of the experiment at a layer (and of `other`, if given) with their direction cosines,
        within-experiment overlap and the surprising pairs (similarity.compare)."""
        require_done(eid)
        if variant not in VARIANTS:
            raise HTTPException(400, f"variant is token or smooth (got '{variant}').")
        P = meta(eid)["n_points"]
        if not 1 <= layer <= P - 1:
            raise HTTPException(400, f"layer must be between 1 and {P - 1} (got {layer}).")
        ds_b = None
        if other is not None:
            if other == eid:
                raise HTTPException(400, "Choose a different experiment to compare with.")
            known(other)
            if meta(other)["status"] != "done":
                raise HTTPException(400, f"Experiment '{other}' is {meta(other)['status']}, not done.")
            spec_a, spec_b = store.spec(eid), store.spec(other)
            if spec_b.model != spec_a.model:
                raise HTTPException(400, f"Experiment '{other}' was captured with {spec_b.model}, not {spec_a.model}, "
                                         "so the two cannot be compared.")
            if meta(other)["n_points"] != P:
                raise HTTPException(400, f"Experiment '{other}' has {meta(other)['n_points'] - 1} layers, not "
                                         f"{P - 1}.")
            if meta(other)["d_model"] != meta(eid)["d_model"]:
                raise HTTPException(400, "The two experiments have different state sizes, so their directions "
                                         "cannot be compared.")
            if other in spec_a.pool or eid in spec_b.pool:
                raise HTTPException(400, "One experiment pools the other, so their findings overlap and cannot be "
                                         "compared.")
            if set(spec_a.pool) & set(spec_b.pool):
                raise HTTPException(400, "The two experiments pool a common experiment, so their findings overlap and "
                                         "cannot be compared.")
        key = (eid, other, layer, variant, k)

        def mtime(path: Path):
            try:
                return path.stat().st_mtime_ns
            except OSError:
                return None

        sig = tuple(mtime(p) for e in (eid, other) if e is not None
                    for p in (store.cache_dir(e).parent / "labels.json",
                              store.cache_dir(e) / f"discovery-{variant}-k{k}.json"))
        with state:
            hit = similarity_cache.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
        ds = fresh(eid)  # use fresh Dataset instances because similarity.compare calls .layer()
        if other is not None:
            ds_b = fresh(other)
        try:
            doc = jsonable(similarity.compare(store, (ds, eid), (ds_b, other) if ds_b is not None else None,
                                              layer, variant, k))
        except sources.FindingError as e:
            raise HTTPException(400, str(e))
        with state:
            similarity_cache[key] = (sig, doc)
            similarity_cache.move_to_end(key)
            while len(similarity_cache) > SIMILARITY_CACHE_MAX:
                similarity_cache.popitem(last=False)
        return doc

    comparison_cache: OrderedDict = OrderedDict()
    COMPARISON_CACHE_MAX = 16
    comparison_flights: dict = {}  # cache key -> Event set when the request computing it ends

    @app.get("/api/experiments/{eid}/comparison")
    def get_comparison(eid: str, replay: str, layer: int, variant: str = "token", k: int = 8):
        """The stable clusters of the experiment at a layer against what the replaying model (a done replay of it)
        groups over the same tokens: best match, readability and a verdict per cluster, and the depth strip
        (comparison.compare_clusters)."""
        dataset(eid)
        known(replay)
        if variant not in VARIANTS:
            raise HTTPException(400, f"variant is token or smooth (got '{variant}').")
        P = meta(eid)["n_points"]
        if layer == 0:
            raise HTTPException(400, "Pick a layer above 0: layer 0 is the embedding, which no model reads differently.")
        if not 1 <= layer <= P - 1:
            raise HTTPException(400, f"layer must be between 1 and {P - 1} (got {layer}).")
        rspec = store.spec(replay)
        if rspec.replay_of != eid:
            raise HTTPException(400, f"Experiment '{replay}' is not a replay of '{eid}'.")
        if meta(replay)["status"] != "done":
            raise HTTPException(400, f"The replay '{replay}' is {meta(replay)['status']}, not done.")
        paths = {}
        for role, e in (("source", eid), ("replay", replay)):
            paths[e] = store.cache_dir(e) / f"discovery-{variant}-k{k}.json"
            if not paths[e].is_file():
                raise HTTPException(400, f"The {role} experiment '{e}' has no discovery for {variant}, k {k}; run "
                                         "discovery there first.")
        ds_rep, ds_src = fresh(replay), fresh(eid)  # fresh instances: compare_clusters calls .layer()
        key = (eid, replay, layer, variant, k)
        while True:  # single flight: identical cold requests share one compute
            sig = tuple(p.stat().st_mtime_ns for p in paths.values())
            with state:
                hit = comparison_cache.get(key)
                if hit is not None and hit[0] == sig:
                    return hit[1]
                flight = comparison_flights.get(key)
                leader = flight is None
                if leader:
                    comparison_flights[key] = flight = threading.Event()
            if leader:
                break
            flight.wait()  # the leader is done (or failed): look at the cache again

        def with_members(e: str) -> dict:
            doc, members = discovery_doc(e, variant, k)
            return {"layers": [[{**c, "members": members[l][str(c["id"])]} for c in cs]
                               for l, cs in enumerate(doc["layers"])]}
        try:
            try:
                out = comparison.compare_clusters(with_members(eid), with_members(replay), ds_rep, layer, ds_src)
            except (KeyError, IndexError) as e:
                raise HTTPException(409, f"The discovery files of '{eid}' and '{replay}' do not match their layers "
                                         f"({e}).")
            notes = ["The strip counts clusters by best match only; the list also tests whether the other model can "
                     "read each cluster apart.",
                     "Readability uses a difference-of-means probe held out by prompt (layers 1 and up), which is "
                     "more conservative than the map's score. A cluster counts as new only when the source model's "
                     "own probe reads it (0.8 or more) and the other model's does not."]
            if not out["clusters"]:
                notes.append("This layer has no stable clusters in the source experiment.")
            doc = jsonable({"replay": replay, "replay_model": rspec.model, "layer": layer, **out, "notes": notes})
            with state:
                comparison_cache[key] = (sig, doc)
                comparison_cache.move_to_end(key)
                while len(comparison_cache) > COMPARISON_CACHE_MAX:
                    comparison_cache.popitem(last=False)
            return doc
        finally:
            with state:
                comparison_flights.pop(key, None)
            flight.set()

    stale_memo: OrderedDict = OrderedDict()
    STALE_MEMO_MAX = 256

    @app.get("/api/experiments/{eid}/sources")
    def list_sources(eid: str):
        """[{key, finding, has_ablation, stale}] for every computed result, by key. stale: its finding no longer
        resolves to this key (a label edited or deleted, a cluster changed by a discovery re-run), so a POST for
        that finding would not return it."""
        cache = store.cache_dir(known(eid))
        paths = sorted(cache.glob("sources-*.json"))
        ds = dataset(eid) if paths else None
        # staleness depends on the labels and the discovery files: re-resolve only when one of them changed
        sig = tuple((q.name, q.stat().st_mtime_ns)
                    for q in [cache.parent / "labels.json", *sorted(cache.glob("discovery-*.json"))] if q.exists())
        out = []
        for p in paths:
            key = p.name[len("sources-"):-len(".json")]
            try:
                doc = json.loads(p.read_text())
                f = sources.Finding.from_dict(doc["finding"])
                pmtime = p.stat().st_mtime_ns
            except (OSError, ValueError, KeyError, TypeError):
                continue
            with state:
                memo = stale_memo.get((eid, key))
                if memo and memo[0] == (sig, pmtime):
                    stale = memo[1]
                    stale_memo.move_to_end((eid, key))
                else:
                    memo = None
            if memo is None:
                try:
                    current, _ = sources.resolve(ds, store, eid, f.kind, f.layer, f.name, f.variant, f.k, f.cluster)
                    stale = current.key() != key or current.to_dict() != doc["finding"]
                except sources.FindingError:
                    stale = True
                with state:
                    stale_memo[(eid, key)] = ((sig, pmtime), stale)
                    stale_memo.move_to_end((eid, key))
                    while len(stale_memo) > STALE_MEMO_MAX:
                        stale_memo.popitem(last=False)
            out.append({"key": key, "finding": doc["finding"], "has_ablation": "F_clean" in doc, "stale": stale})
        return out

    @app.get("/api/experiments/{eid}/labels")
    def get_labels(eid: str):
        return store.labels(known(eid))

    @app.put("/api/experiments/{eid}/labels")
    def put_labels(eid: str, body: Any = Body(...)):
        ds = dataset(eid)
        try:
            labels = LABELS.validate_python(body)
        except ValidationError as e:
            raise HTTPException(400, _sentences(e.errors(), "labels"))
        t = ds.tokens
        n_pos = np.zeros(int(t.run.max()) + 1 if len(t) else 0, np.int64)
        np.maximum.at(n_pos, t.run, t.pos + 1)
        errs, names = [], [lab.name for lab in labels]
        for lab in labels:
            if not lab.name.strip():
                errs.append("Every label needs a non-empty name.")
            for run, start, end in lab.spans:
                if not 0 <= run < len(n_pos) or n_pos[run] == 0:
                    errs.append(f"Label '{lab.name}': there is no run {run}.")
                elif not 0 <= start <= end < n_pos[run]:
                    errs.append(f"Label '{lab.name}': span [{run}, {start}, {end}] is outside run {run} "
                                f"(positions 0 to {n_pos[run] - 1}, start before end).")
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            errs.append("Label names must be unique; duplicated: " + ", ".join(f"'{n}'" for n in dupes) + ".")
        if errs:
            raise HTTPException(400, errs)
        def merge_spans(spans: list[tuple[int, int, int]]) -> list[list[int]]:
            by_run: dict[int, list[tuple[int, int]]] = {}
            for run, s0, s1 in spans:
                by_run.setdefault(run, []).append((s0, s1))
            merged: list[list[int]] = []
            for run in sorted(by_run):
                intervals = sorted(by_run[run])
                cur_s, cur_e = intervals[0]
                for s0, s1 in intervals[1:]:
                    if s0 <= cur_e + 1:
                        cur_e = max(cur_e, s1)
                    else:
                        merged.append([run, cur_s, cur_e])
                        cur_s, cur_e = s0, s1
                merged.append([run, cur_s, cur_e])
            return merged

        out = [{"name": lab.name, "color": lab.color, "spans": merge_spans(lab.spans)} for lab in labels]
        with state:  # only the label scores depend on the labels: views and set scores stay
            store.save_labels(eid, out)
            gens[eid] = gens.get(eid, 0) + 1
            for mode in ("token", "run"):
                label_path(eid, mode).unlink(missing_ok=True)
            datasets.pop(eid, None)
        return out

    @app.get("/")
    def index():
        page = STATIC / "index.html"
        if not page.is_file():
            raise HTTPException(404, "The page is not built yet.")
        return FileResponse(page)

    app.mount("/static", StaticFiles(directory=STATIC, check_dir=False), name="static")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument("--data-dir", default="./data")
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: binding to {a.host}; anyone who can reach it can run the model and read or delete "
              f"experiments (there is no auth)")
    import uvicorn
    from llm_common.runtime import Runtime
    rt = Runtime(a.model, attn="sdpa").load()
    store = Store(Path(a.data_dir))
    print(f"latent_views: http://{a.host}:{a.port}  ({rt.name})")
    uvicorn.run(make_app(rt, store), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
