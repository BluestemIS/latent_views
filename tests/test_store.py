import numpy as np

from latent_views.store import ExperimentSpec, SetSpec, Store, TokenRow, disk_estimate


def _spec(name="demo"):
    return ExperimentSpec(name, "behavior", "unsloth/Qwen3.5-2B",
                          [SetSpec("A", "#e07b39", ["hi"], system="be a pirate"), SetSpec("B", "#3b8fd9", ["hi"])])


def _rows(start, n):
    return [TokenRow(0, 0, 0, 0, start + i, start + i < 1, 10 + start + i, f"t{start + i}",
                     float("nan") if start + i < 1 else 0.5) for i in range(n)]


def test_roundtrip(tmp_path):
    st = Store(tmp_path)
    spec = _spec()
    eid = st.create(spec, n_points=3, d_model=4)
    w = st.writer(eid)
    rows = _rows(0, 3)
    states = np.arange(3 * 3 * 4, dtype=np.float16).reshape(3, 3, 4)
    w.append(rows, states); w.close()
    st.set_status(eid, "done")
    assert st.spec(eid) == spec
    t = st.tokens(eid)
    assert len(t) == 3 and t.is_prompt.tolist() == [True, False, False] and t.text == ["t0", "t1", "t2"]
    assert np.isnan(t.prob[0]) and t.prob[1] == 0.5 and t.token_id.tolist() == [10, 11, 12]
    assert np.array_equal(st.layer(eid, 2), states[2])
    row = st.list()[0]
    assert row["n_tokens"] == 3 and row["status"] == "done" and row["bytes"] > 3 * 3 * 4 * 2
    assert eid.endswith("-demo") and st.meta(eid)["n_points"] == 3


def test_append_twice_concatenates(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), n_points=2, d_model=4)
    w = st.writer(eid)
    a = np.arange(2 * 2 * 4, dtype=np.float16).reshape(2, 2, 4)
    b = np.arange(2 * 3 * 4, dtype=np.float16).reshape(2, 3, 4) + 100
    w.append(_rows(0, 2), a); w.append(_rows(2, 3), b); w.close()
    assert len(st.tokens(eid)) == 5 and st.meta(eid)["n_tokens"] == 5
    for k in range(2):
        assert np.array_equal(st.layer(eid, k), np.concatenate([a[k], b[k]]))
    assert st.tokens(eid).pos.tolist() == [0, 1, 2, 3, 4]


def test_mark_interrupted(tmp_path):
    st = Store(tmp_path)
    running_id = st.create(_spec("run"), 1, 2)
    done_id = st.create(_spec("fin"), 1, 2)
    st.set_status(done_id, "done")
    assert st.mark_interrupted() == [running_id]
    assert st.meta(running_id)["status"] == "interrupted"
    assert st.meta(done_id)["status"] == "done"


def test_failed_status_keeps_error(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), 1, 2)
    st.set_status(eid, "failed", "boom")
    assert st.meta(eid)["error"] == "boom" and st.list()[0]["error"] == "boom"


def test_same_name_same_second_gets_distinct_ids(tmp_path):
    st = Store(tmp_path)
    assert st.create(_spec(), 1, 2) != st.create(_spec(), 1, 2)


def test_labels_roundtrip(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), 1, 2)
    assert st.labels(eid) == []
    labels = [{"name": "x", "color": "#fff", "spans": [[0, 1, 4], [2, 0, 0]]}]
    st.save_labels(eid, labels)
    assert st.labels(eid) == labels


def test_cache_dir(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), 1, 2)
    assert st.cache_dir(eid).is_dir()


def test_delete(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), 1, 2)
    st.delete(eid)
    assert not (tmp_path / eid).exists() and st.list() == []


def test_spec_dict_roundtrip():
    spec = ExperimentSpec("n", "atlas", "m", [SetSpec("S", "#000", ["a", "b"], items=["x", None], kind="raw")],
                          samples=2, pool=["p"])
    assert ExperimentSpec.from_dict(spec.to_dict()) == spec


def test_disk_estimate():
    assert disk_estimate(10_000, 25, 2048) == 10_000 * 25 * 2048 * 2
