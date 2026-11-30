"""Shared fixtures: one model for the whole test session (GPU test modules share it; loading one per module runs
out of memory), and synthetic experiments in a temporary store."""
import numpy as np
import pytest
import torch

from latent_views.store import ExperimentSpec, SetSpec, Store, TokenRow


@pytest.fixture(autouse=True)
def cpu_unless_gpu(request, monkeypatch):
    """Tests not marked gpu run analysis and discovery on the CPU (safe while another process uses the GPU), and
    fail if they start CUDA anyway."""
    if request.node.get_closest_marker("gpu"):
        yield
        return
    from latent_views import analysis, discovery
    monkeypatch.setattr(analysis, "DEVICE", "cpu")
    monkeypatch.setattr(discovery, "DEVICE", "cpu")
    before = torch.cuda.is_initialized()
    yield
    assert before or not torch.cuda.is_initialized(), "a test not marked gpu started CUDA"


@pytest.fixture(scope="session")
def rt():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from llm_common.runtime import Runtime
    return Runtime(attn="sdpa").load()


MODEL = "unsloth/Qwen3.5-2B"


def _make_experiment(store: Store, *, name="synthetic", type="behavior", model=MODEL, sets=None, samples=2,
                     n_points=4, d=16, n_prompt=3, n_gen=6, gen_lens=None, offset=3.0, offset_from=2,
                     direction=None, status="done", pool=(), items=None, seed=0, noise=0.3, prompt_sd=0.3):
    """A store experiment with Gaussian states. sets: {name: [prompts]} (default A and B, 4 prompts each).
    Each prompt text has its own random mean (shared by sets that ask it); tokens add N(0, noise^2) per dim. Set 0's
    generated states move by `offset` along `direction` at points >= offset_from. gen_lens: {run: n} overrides
    n_gen for those runs (0 gives a run with prompt rows only). Returns (eid, direction)."""
    rng = np.random.default_rng(seed)
    sets = sets or {"A": [f"question {i}" for i in range(4)], "B": [f"question {i}" for i in range(4)]}
    if direction is None:
        direction = rng.normal(size=d)
    direction = (direction / np.linalg.norm(direction)).astype(np.float32)
    set_specs = [SetSpec(n, "#888888", list(p), items=(items or {}).get(n)) for n, p in sets.items()]
    spec = ExperimentSpec(name, type, model, set_specs, samples=samples, max_new_tokens=n_gen, pool=list(pool))
    eid = store.create(spec, n_points=n_points, d_model=d)
    texts = list(dict.fromkeys(p for ps in sets.values() for p in ps))
    prompt_means = dict(zip(texts, rng.normal(scale=prompt_sd, size=(len(texts), n_points, d))))
    w = store.writer(eid)
    run = 0
    for si, prompts in enumerate(sets.values()):
        for pi, text in enumerate(prompts):
            for k in range(samples):
                g = (gen_lens or {}).get(run, n_gen)
                n = n_prompt + g
                states = prompt_means[text][:, None, :] + rng.normal(scale=noise, size=(n_points, n, d))
                if si == 0:
                    states[offset_from:, n_prompt:] += offset * direction
                rows = [TokenRow(run, si, pi, k, i, i < n_prompt, 100 + i, f"t{i}",
                                 float("nan") if i < n_prompt else 0.5) for i in range(n)]
                w.append(rows, states.astype(np.float16))
                run += 1
    w.close()
    store.set_status(eid, status)
    return eid, direction


@pytest.fixture
def make_experiment():
    return _make_experiment


@pytest.fixture
def synthetic_store(tmp_path):
    """A done two-set behavior experiment: n_points=4, d=16, 2 sets x 4 prompts x 2 samples, 3 prompt + 6
    generated tokens per run; set A's generated states sit +3 along a fixed unit vector from point 2 on."""
    store = Store(tmp_path / "data")
    eid, direction = _make_experiment(store)
    return store, eid, direction


@pytest.fixture
def discovery_store(synthetic_store):
    """synthetic_store with discovery results for variant token, k 8 and 16 (from discovery.discover; ~0.5 s), and
    none for k 32. Returns (store, eid)."""
    from latent_views.dataset import Dataset
    from latent_views.discovery import discover
    store, eid, _ = synthetic_store
    discover(Dataset.open(store, eid), store, eid, ks=(8, 16), variant="token")
    return store, eid


@pytest.fixture(autouse=True)
def no_umap_by_default(monkeypatch):
    """Jobs lay the map out with UMAP when cuML is installed; tests opt in with a fake fit (see test_server.py)."""
    from latent_views import umap_layout
    monkeypatch.setattr(umap_layout, "available", lambda: False)
