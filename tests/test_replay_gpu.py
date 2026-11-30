import numpy as np
import pytest

from latent_views.capture import capture_experiment, d_model, n_points
from latent_views.replay import replay_experiment, replay_spec
from latent_views.store import ExperimentSpec, SetSpec, Store

pytestmark = pytest.mark.gpu


def test_replay_reproduces_capture(rt, tmp_path):
    store = Store(tmp_path)
    spec = ExperimentSpec("tiny", "behavior", rt.name, [SetSpec("s", "#000", ["Name three colors.", "Say hi."])],
                          samples=1, max_new_tokens=8, temperature=0.0)
    src = store.create(spec, n_points(rt), d_model(rt))
    capture_experiment(rt, store, src)
    store.set_status(src, "done")
    rep = store.create(replay_spec(rt, store, src), n_points(rt), d_model(rt))
    replay_experiment(rt, store, src, rep)

    a, b = store.tokens(src), store.tokens(rep)
    for f in ("run", "set", "prompt", "sample", "pos", "token_id", "is_prompt"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), f)
    assert a.text == b.text
    assert np.isnan(b.prob).all()
    assert store.meta(rep)["n_tokens"] == len(a)
    for k in range(n_points(rt)):
        got, ref = store.layer(rep, k).astype(np.float32), store.layer(src, k).astype(np.float32)
        # the capture tests' tolerance (relative norm); a few elements differ by one bf16 step because the capture
        # decodes token by token and the replay reads the whole run at once
        assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 2e-2, k
