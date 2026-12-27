"""The single background job: capture -> analysis -> discovery for a new experiment, or discovery alone for a done one,
or a finding's sources (direct contribution, or ablation of its top components) on a done one.

One job runs at a time, in a daemon thread that holds rt.lock for the whole job: capture runs the model, and analysis
and discovery use the GPU (without the model) right after it, so nothing else should run the model meanwhile.
"""
from __future__ import annotations

import os
import socket
import threading
from collections.abc import Callable
from typing import Literal

import numpy as np

from latent_views import sources, umap_layout
from latent_views.analysis import analyse
from latent_views.anomaly import save_b, score_b
from latent_views.capture import capture_experiment, d_model, n_points
from latent_views.dataset import Dataset
from latent_views.depth_profile import Lens, save_c, score_c
from latent_views.discovery import discover
from latent_views.replay import replay_experiment, replay_spec
from latent_views.store import ExperimentSpec, Store

Stage = Literal["capture", "analysis", "discovery", "umap", "sources", "anomaly"]
DEFAULT_KS = (8, 16, 32)
DISCOVERY_FAILED = "Discovery failed: "
UMAP_FAILED = "UMAP failed: "
ANOMALY_FAILED = "Anomaly scoring failed: "


class JobBusy(Exception):
    pass


class Pooled(Exception):
    """An experiment that other experiments pool cannot be deleted (they could no longer be opened)."""


class Jobs:
    def __init__(self, rt, store: Store):
        self.rt, self.store = rt, store
        self._guard = threading.Lock()  # makes the busy check and the start one step
        self._status_lock = threading.Lock()  # prevents torn reads/writes of _status
        self._thread: threading.Thread | None = None
        self._status = dict(eid=None, stage=None, done=0, total=0, error=None)
        self._spec: ExperimentSpec | None = None

    @property
    def busy(self) -> bool:
        with self._status_lock:
            return self._status["stage"] is not None  # the thread clears it as its last step

    def status(self) -> dict:
        """{"eid", "stage" (None when idle), "done", "total" (progress within the stage), "error" (the last job's
        error, or None)}. After a job ends, eid and error stay until the next one starts."""
        with self._status_lock:
            return dict(self._status)

    def running(self) -> tuple[str | None, ExperimentSpec | None]:
        """(eid, spec) of the running job, or (None, None)."""
        with self._status_lock:
            return (self._status["eid"], self._spec) if self._status["stage"] is not None else (None, None)

    def start(self, spec: ExperimentSpec) -> str:
        """Create the experiment and run capture, analysis and (discovery experiments) discovery. Status `done` is
        set after analysis, so the map is usable while discovery runs; any exception before that sets `failed`."""
        with self._guard:
            self._check_idle()
            eid = self.store.create(spec, n_points(self.rt), d_model(self.rt))
            self._launch(eid, spec, "capture", lambda: self._full(eid, spec))
        return eid

    def start_replay(self, source: str) -> str:
        """Create a replay of `source` (this server's model reading its tokens), then capture, analyse, and run
        discovery like `start` does for a discovery experiment. The caller has checked check_replay."""
        with self._guard:
            self._check_idle()
            spec = replay_spec(self.rt, self.store, source)
            eid = self.store.create(spec, n_points(self.rt), d_model(self.rt))
            self._launch(eid, spec, "capture", lambda: self._full(eid, spec, source))
        return eid

    def start_discovery(self, eid: str, variant: Literal["token", "smooth"], ks: tuple[int, ...]) -> None:
        """Run discovery on a done experiment (its status is left as it is)."""
        with self._guard:
            self._check_idle()
            spec = self.store.spec(eid)
            self._launch(eid, spec, "discovery", lambda: self._discover(eid, variant, tuple(ks)))

    def start_umap(self, eid: str) -> None:
        """Compute the UMAP layouts of a done experiment (its status is left as it is)."""
        with self._guard:
            self._check_idle()
            spec = self.store.spec(eid)
            self._launch(eid, spec, "umap", lambda: self._umap(eid, Dataset.open(self.store, eid)))

    def start_sources(self, eid: str, finding: sources.Finding, members: np.ndarray,
                      what: Literal["direct", "ablate"], top: int = 20) -> None:
        """Direct contribution of every component to a resolved finding (saved as its result), or mean ablation of
        its top `top` components by direct share (which updates that result), on a done experiment."""
        if what not in ("direct", "ablate"):
            raise ValueError(f"what is direct or ablate, not {what!r}")
        with self._guard:
            self._check_idle()
            spec = self.store.spec(eid)
            self._launch(eid, spec, "sources", lambda: self._sources(eid, finding, members, what, top))

    def start_anomaly(self, eid: str, what: Literal["b", "c"]) -> None:
        """Score a done experiment's tokens: B (no model) or C (depth profiles through the lens, which runs the model)."""
        if what not in ("b", "c"):
            raise ValueError(f"what is b or c, not {what!r}")
        with self._guard:
            self._check_idle()
            spec = self.store.spec(eid)
            self._launch(eid, spec, "anomaly", lambda: self._anomaly(eid, what))

    def delete(self, eid: str) -> None:
        """Delete an experiment unless the running job uses it (raises JobBusy) or another experiment pools it
        (raises Pooled, naming them); the checks and the delete are one step, so a job cannot start on it in
        between."""
        with self._guard:
            running, spec = self.running()
            if eid == running:
                raise JobBusy(f"Experiment '{eid}' is the running job; wait for it to finish.")
            if spec is not None and eid in spec.pool:
                raise JobBusy(f"The running job pools experiment '{eid}'; wait for it to finish.")
            if spec is not None and spec.replay_of == eid:
                raise JobBusy(f"The running job replays experiment '{eid}'; wait for it to finish.")
            owner = self.store.live_owner(eid)
            if owner is not None and (owner.get("host"), owner.get("pid")) != (socket.gethostname(), os.getpid()):
                raise JobBusy(f"Experiment '{eid}' is running under another server (process {owner.get('pid')}); "
                              f"wait for it to finish.")
            users = self.store.pooled_by(eid)
            if users:
                try:
                    name = self.store.spec(eid).name
                except (ValueError, KeyError, TypeError, OSError):
                    name = eid
                raise Pooled(f"'{name}' is pooled by: {', '.join(f'{n!r} ({i})' for i, n in users)}. "
                             f"Delete those first.")
            self.store.delete(eid)

    def _check_idle(self) -> None:
        s = self.status()
        if s["stage"] is not None:
            raise JobBusy(f"A job is already running (experiment '{s['eid']}', "
                          f"{s['stage']}). Wait for it to finish.")

    def _launch(self, eid: str, spec: ExperimentSpec, first: Stage, body: Callable[[], None]) -> None:
        self._spec = spec
        with self._status_lock:
            self._status = dict(eid=eid, stage=first, done=0, total=0, error=None)  # busy from here on

        def run():
            try:
                with self.rt.lock:
                    body()
            except Exception as e:  # reported through status(); the experiment's status is set by body
                with self._status_lock:
                    self._status = {**self._status, "error": str(e) or type(e).__name__}
            finally:
                with self._status_lock:
                    self._status = {**self._status, "stage": None}
        self._thread = threading.Thread(target=run, daemon=True, name=f"latent_views job {eid}")
        self._thread.start()

    def _stage(self, stage: Stage) -> Callable[[int, int], None]:
        with self._status_lock:
            self._status = {**self._status, "stage": stage, "done": 0, "total": 0}

        def progress(done: int, total: int) -> None:
            with self._status_lock:
                self._status = {**self._status, "done": done, "total": total}
        return progress

    def _full(self, eid: str, spec: ExperimentSpec, replay_of: str | None = None) -> None:
        try:
            if replay_of is None:
                capture_experiment(self.rt, self.store, eid, self._stage("capture"))
            else:
                replay_experiment(self.rt, self.store, replay_of, eid, self._stage("capture"))
            ds = Dataset.open(self.store, eid, require_done=False)
            analyse(ds, self.store, eid, self._stage("analysis"))
        except Exception as e:
            self.store.set_status(eid, "failed", str(e) or type(e).__name__)
            raise
        self.store.set_status(eid, "done")
        failure = None
        if spec.type == "discovery" or replay_of is not None:
            try:
                self._run_discovery(eid, ds, "token", DEFAULT_KS)
            except Exception as e:  # the map is usable without discovery: still lay it out
                failure = e
        try:
            self._anomaly_b(eid, ds)
        except Exception as e:
            failure = failure or e
        if umap_layout.available():
            try:
                self._umap(eid, ds)
            except Exception as e:
                failure = failure or e
        if failure is not None:
            raise failure

    def _anomaly_b(self, eid: str, ds: Dataset) -> None:
        """B scores of a done experiment. A failure keeps it `done` and only reaches the job status."""
        try:
            save_b(self.store, eid, score_b(ds, self._stage("anomaly")), ds)
        except Exception as e:
            raise RuntimeError(f"{ANOMALY_FAILED}{str(e) or type(e).__name__}") from e

    def _anomaly(self, eid: str, what: Literal["b", "c"]) -> None:
        ds = Dataset.open(self.store, eid)
        if what == "b":
            self._anomaly_b(eid, ds)
        else:
            lens = Lens.load(self.rt)
            save_c(self.store, eid, score_c(self.rt, ds, lens, self._stage("anomaly")), ds, self.rt, lens)

    def _umap(self, eid: str, ds: Dataset) -> None:
        """UMAP layouts of a done experiment. A failure keeps it `done` and only reaches the job status."""
        try:
            umap_layout.compute_layouts(ds, self.store, eid, progress=self._stage("umap"))
        except Exception as e:
            raise RuntimeError(f"{UMAP_FAILED}{str(e) or type(e).__name__}") from e

    def _discover(self, eid: str, variant: Literal["token", "smooth"], ks: tuple[int, ...]) -> None:
        self._run_discovery(eid, Dataset.open(self.store, eid), variant, ks)

    def _run_discovery(self, eid: str, ds: Dataset, variant: Literal["token", "smooth"], ks: tuple[int, ...]) -> None:
        """Discovery on a done experiment. A failure keeps it `done` (the map stays usable) with the error in
        meta.error; a later success clears that error."""
        try:
            discover(ds, self.store, eid, ks, variant, progress=self._stage("discovery"))
        except Exception as e:
            self.store.set_status(eid, "done", f"{DISCOVERY_FAILED}{str(e) or type(e).__name__}")
            raise
        if (self.store.meta(eid).get("error") or "").startswith(DISCOVERY_FAILED):
            self.store.set_status(eid, "done")

    def _sources(self, eid: str, finding: sources.Finding, members: np.ndarray, what: Literal["direct", "ablate"],
                 top: int) -> None:
        ds = Dataset.open(self.store, eid)
        progress = self._stage("sources")
        if what == "direct":
            try:
                result = sources.direct(self.rt, ds, self.store, eid, finding, members, progress=progress)
                sources.save(self.store, eid, finding, result)
            except BaseException:
                sources.means_path(self.store, eid, finding.key()).unlink(missing_ok=True)  # no result, no baseline
                raise
        else:
            sources.ablate(self.rt, ds, self.store, eid, finding, members, top=top, progress=progress)
