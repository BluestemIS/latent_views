import os

import numpy as np
import pytest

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


def test_save_labels_is_atomic(tmp_path, monkeypatch):
    """A save that dies before the rename leaves the previous labels whole (written to a temporary, then renamed)."""
    import latent_views.store as store_mod
    st = Store(tmp_path)
    eid = st.create(_spec(), 1, 2)
    old = [{"name": "x", "color": "#fff", "spans": [[0, 1, 4]]}]
    st.save_labels(eid, old)

    def crash(src, dst):
        raise OSError("disk pulled")
    monkeypatch.setattr(store_mod.os, "replace", crash)
    with pytest.raises(OSError):
        st.save_labels(eid, [{"name": "y", "color": "#000", "spans": [[0, 0, 0]] * 1000}])
    assert st.labels(eid) == old
    monkeypatch.undo()
    st.save_labels(eid, [])
    assert st.labels(eid) == [] and not list((tmp_path / eid).glob("*.tmp"))


def test_pooled_by(tmp_path):
    st = Store(tmp_path)
    base = st.create(_spec("base"), 1, 2)
    user = st.create(ExperimentSpec("user", "discovery", "m", [SetSpec("t", "#000", ["x"])], pool=[base]), 1, 2)
    st.create(_spec("unrelated"), 1, 2)
    assert st.pooled_by(base) == [(user, "user")] and st.pooled_by(user) == []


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


def test_unclosed_writer_is_reconciled_on_interrupt(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), n_points=2, d_model=4)
    w = st.writer(eid)
    states = np.arange(2 * 3 * 4, dtype=np.float16).reshape(2, 3, 4)
    w.append(_rows(0, 3), states)  # no close(): the process "dies" here
    assert st.mark_interrupted() == [eid]
    row = st.list()[0]
    assert row["status"] == "interrupted" and row["n_tokens"] == 3
    assert len(st.tokens(eid)) == len(st.layer(eid, 0)) == len(st.layer(eid, 1)) == 3
    assert np.array_equal(st.layer(eid, 1), states[1])
    st.delete(eid)
    assert st.list() == []


def test_truncated_tail_is_cut_on_interrupt(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), n_points=2, d_model=4)
    w = st.writer(eid)
    w.append(_rows(0, 3), np.ones((2, 3, 4), np.float16))
    w.append(_rows(3, 1), np.ones((2, 1, 4), np.float16))
    # crash mid-append: half a line in tokens.jsonl, layer 1 one row short
    tok = tmp_path / eid / "tokens.jsonl"
    tok.write_bytes(tok.read_bytes()[:-10])
    import os
    os.truncate(tmp_path / eid / "states" / "L1.bin", 3 * 4 * 2 + 5)
    st.mark_interrupted()
    assert st.meta(eid)["n_tokens"] == 3
    assert len(st.tokens(eid)) == len(st.layer(eid, 0)) == len(st.layer(eid, 1)) == 3
    assert (tmp_path / eid / "states" / "L0.bin").stat().st_size == 3 * 4 * 2


def test_corrupt_experiment_json_is_listed_and_deletable(tmp_path):
    st = Store(tmp_path)
    good = st.create(_spec("ok"), 1, 2)
    bad = st.create(_spec("bad"), 1, 2)
    (tmp_path / bad / "experiment.json").write_text("{not json")
    rows = {e["id"]: e for e in st.list()}
    assert rows[bad]["status"] == "corrupt" and rows[good]["status"] == "running"
    assert st.mark_interrupted() == [good]
    st.delete(bad)
    assert [e["id"] for e in st.list()] == [good]


def test_empty_layer_and_numpy_scalars(tmp_path):
    st = Store(tmp_path)
    eid = st.create(_spec(), 1, 4)
    assert st.layer(eid, 0).shape == (0, 4) and len(st.tokens(eid)) == 0
    w = st.writer(eid)
    row = TokenRow(np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.True_, np.int64(5), "a",
                   np.float32(0.25))
    w.append([row], np.zeros((1, 1, 4), np.float16)); w.close()
    assert st.tokens(eid).token_id.tolist() == [5] and st.tokens(eid).prob[0] == 0.25


def test_replay_of_roundtrip_and_old_files():
    d = ExperimentSpec(**{**_spec().__dict__, "replay_of": "x"}).to_dict()
    assert ExperimentSpec.from_dict(d).replay_of == "x"
    del d["replay_of"]
    assert ExperimentSpec.from_dict(d).replay_of is None


def test_create_records_owner(tmp_path):
    import socket
    st = Store(tmp_path)
    eid = st.create(_spec(), n_points=2, d_model=4)
    o = st.meta(eid)["owner"]
    assert o["pid"] == os.getpid() and o["host"] == socket.gethostname() and o["started"]
    assert st.live_owner(eid) == o
    st.set_status(eid, "done")
    assert st.live_owner(eid) is None


def test_list_has_replay_of(tmp_path):
    st = Store(tmp_path)
    st.create(ExperimentSpec(**{**_spec().__dict__, "replay_of": "src"}), 2, 4)
    assert st.list()[0]["replay_of"] == "src"


def test_mark_interrupted_leaves_live_foreign_owner(tmp_path):
    import socket
    import subprocess
    st = Store(tmp_path)
    live, other_host, no_owner = (st.create(_spec(n), n_points=2, d_model=4) for n in ("live", "far", "old"))
    proc = subprocess.Popen(["sleep", "30"])
    try:
        st._update_meta(live, owner=dict(pid=proc.pid, host=socket.gethostname(), started="t"))
        st._update_meta(other_host, owner=dict(pid=1, host="elsewhere.invalid", started="t"))
        doc = st._read(no_owner)
        del doc["meta"]["owner"]
        st._write(no_owner, doc)
        before = (st.root / live / "experiment.json").read_bytes()
        assert st.mark_interrupted() == [no_owner]
        assert st.meta(live)["status"] == "running" and st.meta(other_host)["status"] == "running"
        assert (st.root / live / "experiment.json").read_bytes() == before
        assert st.live_owner(other_host)["host"] == "elsewhere.invalid"
    finally:
        proc.terminate()
        proc.wait()
    assert st.live_owner(live) is None
    assert st.mark_interrupted() == [live]
    assert st.meta(live)["status"] == "interrupted" and st.meta(other_host)["status"] == "running"


def test_create_records_boot_id_and_process_start(tmp_path):
    o = Store(tmp_path).meta(Store(tmp_path).create(_spec(), 2, 4))["owner"]
    assert o["boot_id"] and o["proc_start"]


@pytest.mark.parametrize("field", ["proc_start", "boot_id"])
def test_reused_pid_is_not_a_live_owner(tmp_path, field):
    import socket
    import subprocess
    from latent_views.store import _boot_id, _proc_start
    st = Store(tmp_path)
    eid = st.create(_spec(), 2, 4)
    proc = subprocess.Popen(["sleep", "30"])
    try:
        o = dict(pid=proc.pid, host=socket.gethostname(), started="t", boot_id=_boot_id(),
                 proc_start=_proc_start(proc.pid))
        st._update_meta(eid, owner=o)
        assert st.live_owner(eid) == o and st.mark_interrupted() == []  # the real process: alive
        st._update_meta(eid, owner={**o, field: "something else"})  # the pid now belongs to another process
        assert st.live_owner(eid) is None
        assert st.mark_interrupted() == [eid] and st.meta(eid)["status"] == "interrupted"
    finally:
        proc.terminate()
        proc.wait()


def test_owner_without_start_records_falls_back_to_the_pid(tmp_path):
    import socket
    import subprocess
    st = Store(tmp_path)
    eid = st.create(_spec(), 2, 4)
    proc = subprocess.Popen(["sleep", "30"])
    try:
        st._update_meta(eid, owner=dict(pid=proc.pid, host=socket.gethostname(), started="t"))
        assert st.live_owner(eid) is not None
    finally:
        proc.terminate()
        proc.wait()
