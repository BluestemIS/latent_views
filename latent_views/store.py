"""On-disk experiment store.

Layout: <root>/<id>/experiment.json (spec + meta), tokens.jsonl, states/L{k}.bin (raw float16, row-major,
appended), labels.json, cache/.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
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


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def _proc_start(pid: int) -> str | None:
    """Field 22 of /proc/<pid>/stat (the process's start time in clock ticks since boot); None when unreadable."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rindex(")") + 2:].split()[19]  # after the command name, which may hold spaces
    except (OSError, ValueError, IndexError):
        return None


def _owner_alive(o: dict) -> bool:
    """The owner process (on this host) still runs: its pid exists and, where the record and /proc allow the check,
    it is the same boot and the same process (a reused pid has another start time)."""
    pid = o.get("pid")
    if not _pid_alive(pid):
        return False
    if o.get("boot_id") and _boot_id() and o["boot_id"] != _boot_id():
        return False
    if o.get("proc_start") and _proc_start(pid) and o["proc_start"] != _proc_start(pid):
        return False
    return True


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
    replay_of: str | None = None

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

    def append(self, rows: list[TokenRow], states: np.ndarray, flush: bool = True) -> None:
        if states.shape[:2] != (len(self._files), len(rows)) or states.dtype != np.float16:
            raise ValueError(f"states must be float16 [{len(self._files)}, {len(rows)}, d_model], got "
                             f"{states.dtype} {states.shape}")
        for r in rows:
            d = asdict(r)
            d.update(run=int(r.run), set=int(r.set), prompt=int(r.prompt), sample=int(r.sample), pos=int(r.pos),
                     is_prompt=bool(r.is_prompt), token_id=int(r.token_id),
                     prob=None if np.isnan(r.prob) else float(r.prob))
            self._tokens.write(json.dumps(d) + "\n")
        for k, f in enumerate(self._files):
            f.write(np.ascontiguousarray(states[k]).tobytes())
        self._n += len(rows)
        if flush:
            self.flush()

    def flush(self) -> None:
        self._tokens.flush()
        for f in self._files:
            f.flush()
        self._store._update_meta(self._eid, n_tokens=self._n)  # stays current if the process dies mid-capture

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
        path = self.root / eid / "experiment.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, path)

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
                    created=now.isoformat(timespec="seconds"),
                    owner=dict(pid=os.getpid(), host=socket.gethostname(), started=now.isoformat(timespec="seconds"),
                               boot_id=_boot_id(), proc_start=_proc_start(os.getpid())))
        self._write(eid, {"spec": spec.to_dict(), "meta": meta})
        return eid

    def spec(self, eid: str) -> ExperimentSpec:
        return ExperimentSpec.from_dict(self._read(eid)["spec"])

    def meta(self, eid: str) -> dict:
        return self._read(eid)["meta"]

    def list(self, include_bytes: bool = True) -> list[dict]:
        out = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "experiment.json").exists()):
            try:
                doc = self._read(d.name)
                s, m = doc["spec"], doc["meta"]
                row = dict(name=s["name"], type=s["type"], model=s["model"], status=m["status"],
                           n_tokens=m["n_tokens"], created=m["created"], error=m["error"],
                           replay_of=s.get("replay_of"))
            except (ValueError, KeyError, OSError):  # unreadable: still listed, so it can be deleted
                row = dict(name=d.name, type=None, model=None, status="corrupt", n_tokens=0, created=None,
                           error="experiment.json is unreadable", replay_of=None)
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if include_bytes else 0
            out.append(dict(id=d.name, bytes=size, **row))
        return out

    def set_status(self, eid: str, status: Status, error: str | None = None) -> None:
        self._update_meta(eid, status=status, error=error)

    def mark_interrupted(self) -> list[str]:
        ids = []
        for e in self.list(include_bytes=False):
            if e["status"] != "running":
                continue
            o = self.live_owner(e["id"])
            # an owner with this very pid is a run left by an earlier process that had the same pid
            if o is not None and not (o.get("host") == socket.gethostname() and o.get("pid") == os.getpid()):
                continue
            ids.append(e["id"])
        for eid in ids:
            self._reconcile(eid)
            self.set_status(eid, "interrupted")
        return ids

    def live_owner(self, eid: str) -> dict | None:
        """The owner of a running experiment when it may still be alive: on this host its process exists; on
        another host it is unknown, so counted alive. None when not running, no owner is recorded, or it is dead."""
        try:
            m = self.meta(eid)
        except (ValueError, KeyError, OSError):
            return None
        o = m.get("owner")
        if m.get("status") != "running" or not o:
            return None
        if o.get("host") != socket.gethostname():
            return o
        return o if _owner_alive(o) else None

    def _reconcile(self, eid: str) -> None:
        """After a crash, cut tokens.jsonl and every L{k}.bin back to the rows all of them hold completely."""
        d, m = self.root / eid, self.meta(eid)
        row_bytes = m["d_model"] * 2
        tok = d / "tokens.jsonl"
        data = tok.read_bytes() if tok.exists() else b""
        lines = data[:data.rfind(b"\n") + 1].splitlines(keepends=True)  # drop a truncated last line
        good = 0
        for line in lines:
            try:
                json.loads(line)
            except ValueError:
                break
            good += 1
        paths = [d / "states" / f"L{k}.bin" for k in range(m["n_points"])]
        n = min([good] + [(p.stat().st_size if p.exists() else 0) // row_bytes for p in paths])
        if tok.exists():
            tok.write_bytes(b"".join(lines[:n]))
        for p in paths:
            if p.exists():
                os.truncate(p, n * row_bytes)
        self._update_meta(eid, n_tokens=n)

    def pooled_by(self, eid: str) -> list[tuple[str, str]]:
        """[(id, name)] of the other experiments whose spec pools eid (unreadable ones are skipped)."""
        out = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "experiment.json").exists()):
            if d.name == eid:
                continue
            try:
                s = self._read(d.name)["spec"]
                if eid in s.get("pool", []):
                    out.append((d.name, s["name"]))
            except (ValueError, KeyError, TypeError, OSError):
                continue
        return out

    def delete(self, eid: str) -> None:
        shutil.rmtree(self.root / eid)

    def writer(self, eid: str) -> StateWriter:
        return StateWriter(self, eid)

    def tokens(self, eid: str) -> Tokens:
        lines = (self.root / eid / "tokens.jsonl")
        text = lines.read_text(encoding="utf-8") if lines.exists() else ""
        # a writer may be mid-line (a running capture): only newline-terminated lines are complete
        recs = [json.loads(l) for l in text[:text.rfind("\n") + 1].splitlines()]

        def col(key, dtype):
            return np.array([r[key] for r in recs], dtype=dtype)
        return Tokens(run=col("run", np.int32), set=col("set", np.int32), prompt=col("prompt", np.int32),
                      sample=col("sample", np.int32), pos=col("pos", np.int32), token_id=col("token_id", np.int32),
                      is_prompt=col("is_prompt", bool),
                      prob=np.array([np.nan if r["prob"] is None else r["prob"] for r in recs], dtype=np.float32),
                      text=[r["text"] for r in recs])

    def layer(self, eid: str, k: int) -> np.memmap:
        m = self.meta(eid)
        if m["n_tokens"] == 0:  # np.memmap rejects an empty file
            return np.empty((0, m["d_model"]), np.float16)
        return np.memmap(self.root / eid / "states" / f"L{k}.bin", np.float16, "r",
                         shape=(m["n_tokens"], m["d_model"]))

    def labels(self, eid: str) -> list[dict]:
        p = self.root / eid / "labels.json"
        return json.loads(p.read_text()) if p.exists() else []

    def save_labels(self, eid: str, labels: list[dict]) -> None:
        path = self.root / eid / "labels.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(labels))
        os.replace(tmp, path)

    def cache_dir(self, eid: str) -> Path:
        p = self.root / eid / "cache"
        p.mkdir(exist_ok=True)
        return p
