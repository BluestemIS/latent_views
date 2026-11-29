"""On-disk experiment store.

Layout: <root>/<id>/experiment.json (spec + meta), tokens.jsonl, states/L{k}.bin (raw float16, row-major,
appended), labels.json, cache/.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

RESERVE_BYTES = 10 * 1024**3
Status = Literal["running", "done", "failed", "interrupted"]


@dataclass
class SetSpec:
    name: str
    color: str
    prompts: list[str]
    items: list[str | None] | None = None  # one entry per prompt, when given
    system: str | None = None
    kind: Literal["chat", "raw"] = "chat"


@dataclass
class ExperimentSpec:
    name: str
    type: Literal["behavior", "atlas", "discovery"]
    model: str
    sets: list[SetSpec]
    samples: int = 1
    max_new_tokens: int = 64
    temperature: float = 0.7
    seed: int = 0
    pool: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentSpec:
        d = dict(d)
        d["sets"] = [SetSpec(**s) for s in d["sets"]]
        return cls(**d)


@dataclass
class TokenRow:
    run: int
    set: int
    prompt: int
    sample: int
    pos: int
    is_prompt: bool
    token_id: int
    text: str
    prob: float  # NaN for prompt tokens


@dataclass
class Tokens:
    run: np.ndarray
    set: np.ndarray
    prompt: np.ndarray
    sample: np.ndarray
    pos: np.ndarray
    token_id: np.ndarray
    is_prompt: np.ndarray
    prob: np.ndarray
    text: list[str]

    def __len__(self) -> int:
        return len(self.text)


def disk_estimate(n_tokens: int, n_points: int, d_model: int) -> int:
    return n_tokens * n_points * d_model * 2


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "experiment"


class StateWriter:
    def __init__(self, store: Store, eid: str):
        self._store, self._eid = store, eid
        d = store.root / eid
        self._tokens = open(d / "tokens.jsonl", "a", encoding="utf-8")
        self._files = [open(d / "states" / f"L{k}.bin", "ab") for k in range(store.meta(eid)["n_points"])]
        self._n = store.meta(eid)["n_tokens"]

    def append(self, rows: list[TokenRow], states: np.ndarray) -> None:
        if states.shape[:2] != (len(self._files), len(rows)) or states.dtype != np.float16:
            raise ValueError(f"states must be float16 [{len(self._files)}, {len(rows)}, d_model], got "
                             f"{states.dtype} {states.shape}")
        for r in rows:
            d = asdict(r)
            d["prob"] = None if np.isnan(r.prob) else r.prob
            self._tokens.write(json.dumps(d) + "\n")
        for k, f in enumerate(self._files):
            f.write(np.ascontiguousarray(states[k]).tobytes())
        self._n += len(rows)

    def close(self) -> None:
        self._tokens.close()
        for f in self._files:
            f.close()
        self._store._update_meta(self._eid, n_tokens=self._n)


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _read(self, eid: str) -> dict:
        return json.loads((self.root / eid / "experiment.json").read_text())

    def _write(self, eid: str, doc: dict) -> None:
        (self.root / eid / "experiment.json").write_text(json.dumps(doc))

    def _update_meta(self, eid: str, **kw) -> None:
        doc = self._read(eid)
        doc["meta"].update(kw)
        self._write(eid, doc)

    def create(self, spec: ExperimentSpec, n_points: int, d_model: int) -> str:
        now = datetime.now()
        base = f"{now:%Y%m%d-%H%M%S}-{_slug(spec.name)}"
        eid, i = base, 1
        while (self.root / eid).exists():
            i += 1
            eid = f"{base}-{i}"
        (self.root / eid / "states").mkdir(parents=True)
        (self.root / eid / "cache").mkdir()
        meta = dict(status="running", n_points=n_points, d_model=d_model, n_tokens=0, error=None,
                    created=now.isoformat(timespec="seconds"))
        self._write(eid, {"spec": spec.to_dict(), "meta": meta})
        return eid

    def spec(self, eid: str) -> ExperimentSpec:
        return ExperimentSpec.from_dict(self._read(eid)["spec"])

    def meta(self, eid: str) -> dict:
        return self._read(eid)["meta"]

    def list(self) -> list[dict]:
        out = []
        for d in sorted(p for p in self.root.iterdir() if (p / "experiment.json").exists()):
            doc = self._read(d.name)
            s, m = doc["spec"], doc["meta"]
            out.append(dict(id=d.name, name=s["name"], type=s["type"], model=s["model"], status=m["status"],
                            n_tokens=m["n_tokens"], bytes=sum(f.stat().st_size for f in d.rglob("*") if f.is_file()),
                            created=m["created"], error=m["error"]))
        return out

    def set_status(self, eid: str, status: Status, error: str | None = None) -> None:
        self._update_meta(eid, status=status, error=error)

    def mark_interrupted(self) -> list[str]:
        ids = [e["id"] for e in self.list() if e["status"] == "running"]
        for eid in ids:
            self.set_status(eid, "interrupted")
        return ids

    def delete(self, eid: str) -> None:
        shutil.rmtree(self.root / eid)

    def writer(self, eid: str) -> StateWriter:
        return StateWriter(self, eid)

    def tokens(self, eid: str) -> Tokens:
        lines = (self.root / eid / "tokens.jsonl")
        recs = [json.loads(l) for l in lines.read_text(encoding="utf-8").splitlines()] if lines.exists() else []

        def col(key, dtype):
            return np.array([r[key] for r in recs], dtype=dtype)
        return Tokens(run=col("run", np.int32), set=col("set", np.int32), prompt=col("prompt", np.int32),
                      sample=col("sample", np.int32), pos=col("pos", np.int32), token_id=col("token_id", np.int32),
                      is_prompt=col("is_prompt", bool),
                      prob=np.array([np.nan if r["prob"] is None else r["prob"] for r in recs], dtype=np.float32),
                      text=[r["text"] for r in recs])

    def layer(self, eid: str, k: int) -> np.memmap:
        m = self.meta(eid)
        return np.memmap(self.root / eid / "states" / f"L{k}.bin", np.float16, "r",
                         shape=(m["n_tokens"], m["d_model"]))

    def labels(self, eid: str) -> list[dict]:
        p = self.root / eid / "labels.json"
        return json.loads(p.read_text()) if p.exists() else []

    def save_labels(self, eid: str, labels: list[dict]) -> None:
        (self.root / eid / "labels.json").write_text(json.dumps(labels))

    def cache_dir(self, eid: str) -> Path:
        p = self.root / eid / "cache"
        p.mkdir(exist_ok=True)
        return p
