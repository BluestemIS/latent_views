import numpy as np
import torch

from latent_views.anomaly_stats import MAD, loo_means, robust_z, stat_keys


def test_common_type_keeps_own_key():
    types = np.array([5] * 30); units = np.repeat(np.arange(6), 5)
    k = stat_keys(types, units, {5: np.ones(4)})
    assert (k.key == k.key[0]).all() and not k.borrowed.any() and (k.count == 25).all()


def test_rare_type_borrows_nearest_by_cosine():
    types = np.array([1] * 3 + [2] * 20 + [3] * 20); units = np.arange(43)
    vecs = {1: np.array([1., 0]), 2: np.array([.9, .1]), 3: np.array([0., 1])}
    k = stat_keys(types, units, vecs)
    assert k.borrowed[:3].all() and k.key[0] == k.key[3] and k.key[0] != k.key[23]


def test_rare_type_without_neighbour_keeps_own_key_and_low_count():
    types = np.array([1] * 3 + [3] * 20); units = np.arange(23)
    k = stat_keys(types, units, {1: np.array([1., 0]), 3: np.array([0., 1])})
    assert k.count[:3].tolist() == [2, 2, 2] and not k.borrowed[:3].any() and k.key[0] != k.key[3]


def test_ref_mask_restricts_counts_but_every_row_gets_a_key():
    types = np.array([5] * 30); units = np.repeat(np.arange(6), 5)
    ref = np.arange(30) < 15  # units 0-2 only
    k = stat_keys(types, units, {5: np.ones(4)}, ref=ref)
    assert (k.key == k.key[0]).all() and k.count[:5].tolist() == [10] * 5 and k.count[20:].tolist() == [15] * 10


def test_loo_mean_excludes_own_unit():
    X = torch.tensor([[0.], [0.], [10.], [10.]]); keys = np.zeros(4, int); units = np.array([0, 0, 1, 1])
    m, ok = loo_means(X, keys, units, np.ones(4, bool))
    assert m[:, 0].tolist() == [10., 10., 0., 0.] and ok.all()


def test_loo_mean_single_unit_not_ok():
    m, ok = loo_means(torch.zeros(3, 2), np.zeros(3, int), np.zeros(3, int), np.ones(3, bool))
    assert not ok.any()


def test_loo_mean_scalar_and_ref():
    X = torch.tensor([1., 2., 3., 100.]); keys = np.zeros(4, int); units = np.array([0, 1, 2, 3])
    m, ok = loo_means(X, keys, units, np.array([True, True, True, False]))
    assert m.shape == (4,) and m[:3].tolist() == [2.5, 2.0, 1.5] and m[3].item() == 2.0 and ok.all()


def test_robust_z_floor_prevents_blowup():
    v = np.array([1.0] * 20 + [1.001] + list(np.linspace(0, 10, 20)))
    keys = np.array([0] * 21 + [1] * 20)
    z = robust_z(v, keys)
    assert np.isfinite(z).all() and abs(z[20]) < 5


def test_robust_z_nan_stays_nan_and_center_used():
    v = np.array([1., 2., 3., np.nan, 5.]); keys = np.zeros(5, int)
    z = robust_z(v, keys)
    assert np.isnan(z[3]) and np.isfinite(z[[0, 1, 2, 4]]).all()
    z2 = robust_z(v, keys, center=v.copy() - 1.0)
    assert np.isnan(z2[3]) and np.isfinite(z2[[0, 1, 2, 4]]).all() and z2[0] > 0


def test_rare_type_pools_two_neighbours_to_reach_min_count():
    # type 1: 3 rows; neighbours 2 and 3 have 8 rows each (worst-case 7), so both are needed
    types = np.array([1] * 3 + [2] * 8 + [3] * 8 + [4] * 20); units = np.arange(39)
    vecs = {1: np.array([1., 0]), 2: np.array([.95, .05]), 3: np.array([.9, .1]), 4: np.array([0., 1])}
    k = stat_keys(types, units, vecs)
    assert len({k.key[0], k.key[3], k.key[11]}) == 1 and k.key[0] != k.key[19]
    assert k.borrowed[:3].all() and (k.count[:3] >= 10).all() and k.count[0] == 18


def test_rare_neighbour_that_itself_borrows_chains_into_one_key():
    # 1 is rare and nearest to 2 (rare); 2 is nearest to 3 (common) -> all three pool
    types = np.array([1] * 3 + [2] * 3 + [3] * 20); units = np.arange(26)
    vecs = {1: np.array([1., 0.3]), 2: np.array([1., 0.]), 3: np.array([1., -0.3])}
    k = stat_keys(types, units, vecs)
    assert len({k.key[0], k.key[3], k.key[6]}) == 1


def test_mutual_rare_pair_shares_one_key():
    types = np.array([1] * 3 + [2] * 3 + [3] * 20); units = np.arange(26)
    vecs = {1: np.array([1., 0]), 2: np.array([1., .01]), 3: np.array([0., 1])}
    k = stat_keys(types, units, vecs)
    assert k.key[0] == k.key[3] and k.key[0] != k.key[6] and k.borrowed[:6].all()
    assert (k.count[:6] == 5).all()


def test_loo_means_sparse_pairs_at_scale():
    # dense (key, unit) sums would need 50_000 * 2_000 * 16 * 4 bytes = 6.4 GB
    rng = np.random.default_rng(0)
    n = 100_000
    keys = rng.integers(0, 50_000, n); units = rng.integers(0, 2_000, n)
    ref = rng.random(n) < 0.8
    X = torch.from_numpy(rng.normal(size=(n, 16)).astype(np.float32))
    mean, ok = loo_means(X, keys, units, ref)
    for i in rng.choice(n, 200, replace=False):
        sel = ref & (keys == keys[i]) & (units != units[i])
        assert ok[i] == sel.any()
        if sel.any():
            np.testing.assert_allclose(mean[i].numpy(), X[torch.from_numpy(sel)].mean(0).numpy(), atol=1e-5)
        else:
            assert torch.isnan(mean[i]).all()


def test_robust_z_ref_sets_centre_spread_and_floor_from_ref_rows_only():
    keys = np.zeros(8, int)
    v = np.array([1., 2., 3., 4., 5., 100., -50., 70.])
    ref = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    z = robust_z(v, keys, ref=ref)
    np.testing.assert_allclose(z, robust_z(v[:5], keys[:5]).tolist() + [(x - 3) / (MAD * 1.0) for x in v[5:]])
    assert np.allclose(robust_z(v, keys), robust_z(v, keys, ref=np.ones(8, bool)))


def test_one_context_type_borrows():
    # type 1: 30 occurrences, 25 in unit 0, the other 5 over units 1-4; type 2 is its neighbour over units 10-29
    units1 = [0] * 25 + [1, 1, 2, 3, 4]
    types = np.array([1] * 30 + [2] * 20); units = np.array(units1 + list(range(10, 30)))
    vecs = {1: np.array([1., 0]), 2: np.array([.9, .1])}
    k = stat_keys(types, units, vecs)
    assert k.borrowed[:30].all() and k.key[0] == k.key[30]
    assert k.units[0] == 24 and k.units[25] == 24   # units 0-4 and 10-29, less the row's own
    alone = stat_keys(types[:30], units[:30], {1: np.array([1., 0])})
    assert not alone.borrowed.any() and alone.units[0] == 4 and alone.units[25] == 4


def test_few_units_type_borrows_although_count_is_enough():
    # type 1: 30 occurrences, 10 in each of 3 units: worst-case count 20 >= MIN_COUNT, but only 2 other units
    types = np.array([1] * 30 + [2] * 20); units = np.array([0] * 10 + [1] * 10 + [2] * 10 + list(range(10, 30)))
    vecs = {1: np.array([1., 0]), 2: np.array([.9, .1])}
    k = stat_keys(types, units, vecs)
    assert k.borrowed[:30].all() and k.key[0] == k.key[30] and not k.borrowed[30:].any()


def test_units_reported():
    types = np.array([5] * 30); units = np.repeat(np.arange(6), 5)
    k = stat_keys(types, units, {5: np.ones(4)})
    assert k.units.dtype == np.int64 and (k.units == 5).all()
    k = stat_keys(types, units, {5: np.ones(4)}, ref=np.arange(30) < 15)   # units 0-2 only
    assert k.units[:5].tolist() == [2] * 5 and k.units[20:].tolist() == [3] * 10
