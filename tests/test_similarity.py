import numpy as np
import pytest

from latent_views.similarity import (
    containment, cosines, leaf_order, reliability, surprising,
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
