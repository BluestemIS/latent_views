import numpy as np
import pytest

from latent_views.dataset import Dataset
from latent_views.similarity import (
    compare, containment, cosines, findings, leaf_order, reliability, surprising,
)


def test_cosines_diagonal_and_symmetry():
    U = np.eye(3)[:, :3]; U[2] = [0.6, 0.8, 0]
    C = cosines(U)
    assert np.allclose(np.diag(C), 1) and np.allclose(C, C.T) and C[0, 2] == pytest.approx(0.6)


def test_containment():
    C = containment([np.array([1, 2, 3, 4]), np.array([3, 4]), np.array([9])])
    assert C[0, 1] == 1.0 and C[0, 2] == 0.0 and C[1, 0] == 1.0


def test_reliability_planted_and_noise():
    rng = np.random.default_rng(0)
    runs = np.repeat(np.arange(20), 10)
    h = rng.normal(0, 0.5, size=(200, 32))
    gen_mean = np.zeros(32)
    members = np.flatnonzero(runs < 10)
    planted = h.copy()
    planted[members, 0] += 2
    assert reliability(planted, gen_mean, members, runs) > 0.9
    assert reliability(h, gen_mean, members, runs) < 0.5
    one_run = np.flatnonzero(runs == 3)
    assert reliability(planted, gen_mean, one_run, runs) is None


def test_leaf_order_groups_similar():
    U = np.array([[1, 0.1], [0.1, 1], [1, -0.1], [-0.1, 1]], float)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    order = leaf_order(cosines(U))
    assert sorted(order) == [0, 1, 2, 3]
    pos = {v: i for i, v in enumerate(order)}
    assert abs(pos[0] - pos[2]) == 1 and abs(pos[1] - pos[3]) == 1
    assert leaf_order(np.ones((1, 1))) == [0] and leaf_order(np.eye(2)) == [0, 1]


def test_surprising_filters_and_ranks():
    C = np.array([[1, .9, -.8, .1], [.9, 1, .2, .3], [-.8, .2, 1, .4], [.1, .3, .4, 1]])
    ov = np.zeros((4, 4)); ov[0, 1] = ov[1, 0] = 0.7
    got = surprising(C, ov, [True, True, True, False])
    assert [(p["a"], p["b"]) for p in got] == [(0, 2), (1, 2)]   # (0,1) overlaps; 3 unreliable
    assert got[0]["cos"] == pytest.approx(-0.8)
    assert surprising(np.ones((1, 1)), None, [True]) == []
    assert len(surprising(np.zeros((30, 30)) + np.eye(30), None, [True] * 30)) == 15


def test_findings_kinds(discovery_store):
    store, eid = discovery_store
    ds = Dataset.open(store, eid)
    store.save_labels(eid, [{"name": "lab", "spans": [[0, 3, 7], [1, 3, 7]]}])
    ds = Dataset.open(store, eid)
    info, members, U, notes = findings(ds, store, eid, 3, "token", 8)
    kinds = [f["kind"] for f in info]
    assert kinds.count("set") == 1 and info[kinds.index("set")]["name"] == "A"
    assert "label" in kinds and all(f["kind"] != "cluster" or f["tag"] is not None for f in info)
    assert U.shape == (len(info), ds.d_model) and np.allclose(np.linalg.norm(U, axis=1), 1)
    assert all(len(f["passages"]) <= 3 for f in info) and notes == []
    assert len(members) == len(info)


def test_findings_without_discovery_notes(synthetic_store):
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    info, _, _, notes = findings(ds, store, eid, 3, "token", 8)
    assert {f["kind"] for f in info} == {"set"}
    assert notes == ["synthetic has no discovery for token k=8: only its sets and labels are compared."]


def test_bad_label_is_skipped(synthetic_store):
    store, eid, _ = synthetic_store
    store.save_labels(eid, [{"name": "p", "spans": [[0, 0, 2]]}])
    ds = Dataset.open(store, eid)
    info, _, _, notes = findings(ds, store, eid, 3, "token", 8)
    assert all(f["kind"] != "label" for f in info) and any(n.startswith("label 'p' skipped:") for n in notes)


def test_compare_planted_cross_experiment(tmp_path, make_experiment):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    e1, direction = make_experiment(store, name="one", seed=1)
    e2, _ = make_experiment(store, name="two", seed=2, direction=direction)
    ds1, ds2 = Dataset.open(store, e1), Dataset.open(store, e2)
    doc = compare(store, (ds1, e1), (ds2, e2), 3, "token", 8)
    names = [(f["exp"], f["name"]) for f in doc["findings"]]
    assert doc["pairs"][0]["cos"] > 0.8
    assert {names[doc["pairs"][0]["a"]], names[doc["pairs"][0]["b"]]} == {(e1, "A"), (e2, "A")}
    assert doc["overlap"][0][1] is None and sorted(doc["order"]) == list(range(len(names)))


def test_compare_single_experiment(discovery_store):
    store, eid = discovery_store
    ds = Dataset.open(store, eid)
    doc = compare(store, (ds, eid), None, 3, "token", 8)
    n = len(doc["findings"])
    assert len(doc["cos"]) == n and all(doc["overlap"][i][i] == 1.0 for i in range(n))


def test_findings_three_sets_all_taken(tmp_path, make_experiment):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    P = [f"question {i}" for i in range(4)]
    eid, _ = make_experiment(store, sets={"A": P, "B": P, "C": P})
    info, _, _, _ = findings(Dataset.open(store, eid), store, eid, 3, "token", 8)
    assert [f["name"] for f in info if f["kind"] == "set"] == ["A", "B", "C"]


def test_compare_one_set(tmp_path, make_experiment):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store, sets={"A": [f"question {i}" for i in range(4)]})
    # the only set is every generated row, so it has no direction and is skipped; one label remains
    store.save_labels(eid, [{"name": "lab", "spans": [[0, 3, 6], [1, 3, 6]]}])
    doc = compare(store, (Dataset.open(store, eid), eid), None, 3, "token", 8)
    assert [f["kind"] for f in doc["findings"]] == ["label"] and doc["pairs"] == [] and doc["order"] == [0]
    assert any(n.startswith("set 'A' skipped:") for n in doc["notes"])
