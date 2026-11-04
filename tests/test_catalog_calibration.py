import numpy as np
import pytest
from scipy import sparse

from wellworld.events.catalog_calibration import probability_map, randomized_rank, spatial_scores


def test_uniform_pseudocount_preserves_all_events_and_support():
    counts = sparse.csr_matrix([[2, 0, 0], [0, 0, 0]])
    density = probability_map(counts)
    np.testing.assert_allclose(density, [7 / 9, 1 / 9, 1 / 9])
    scores, sizes = spatial_scores(counts, density)
    assert sizes.tolist() == [2, 0]
    assert scores[0] == pytest.approx(np.log(7 / 9))
    assert np.isnan(scores[1])
    observation = sparse.csr_matrix([[0, 1, 1]])
    observed, count = spatial_scores(observation, density)
    assert count.tolist() == [2] and observed[0] == pytest.approx(np.log(1 / 9))


def test_rank_with_ties_and_no_calibration_catalogs():
    assert randomized_rank([1, 2, 2, 3], 2, .5) == .5
    assert randomized_rank([2, 2], 2, .25) == .25
    assert randomized_rank([1, 2, 3], 0, .5) == .125
    assert randomized_rank([], 1, .5) is None
    with pytest.raises(ValueError, match='finite'):
        randomized_rank([1, np.nan], 0, .5)


def test_randomized_rank_is_uniform_over_exchangeable_label_and_tie_draw():
    values = np.array([1., 1., 2., 3.])
    ranks = []
    for i, value in enumerate(values):
        calibration = np.delete(values, i)
        ranks.extend(randomized_rank(calibration, value, u) for u in np.linspace(.0005, .9995, 1000))
    counts, _ = np.histogram(ranks, bins=np.linspace(0, 1, 11))
    np.testing.assert_array_equal(counts, np.full(10, 400))


def test_native_csep_catalog_roundtrip_and_actual_spatial_call():
    pytest.importorskip('csep', reason='native check runs in the isolated EarthquakeNPP environment')
    from csep.core import regions
    from wellworld.events.catalog_calibration import make_catalogs, native_spatial

    region = regions.CartesianGrid2D.from_origins(np.array([[0., 0.], [1., 0.]]), dh=1.)
    region = regions.create_space_magnitude_region(region, np.array([2.5]))
    counts = sparse.csr_matrix([[1, 0], [0, 0], [0, 2]])
    catalogs = make_catalogs(counts, region, np.random.default_rng(21))
    assert [c.event_count for c in catalogs] == [1, 0, 2]
    for i, catalog in enumerate(catalogs):
        np.testing.assert_array_equal(catalog.spatial_counts(), counts.getrow(i).toarray()[0])
    result = native_spatial(counts, sparse.csr_matrix([[0, 1]]), region, np.random.default_rng(22))
    assert result['status'] == 'normal'
    assert result['calibration_nonempty'] == 2
    assert result['p'] == 1.
    assert result['removed_observation_events'] == 0


@pytest.mark.parametrize('observation,status,removed,valid', [
    ([[1, 1]], 'undersampled', 1, True),
    ([[0, 2]], 'not-valid', 2, False),
])
def test_native_zero_rate_events_remain_visible_in_the_audit(observation, status, removed, valid):
    pytest.importorskip('csep', reason='native check runs in the isolated EarthquakeNPP environment')
    from csep.core import regions
    from wellworld.events.catalog_calibration import native_spatial

    region = regions.CartesianGrid2D.from_origins(np.array([[0., 0.], [1., 0.]]), dh=1.)
    region = regions.create_space_magnitude_region(region, np.array([2.5]))
    result = native_spatial(sparse.csr_matrix([[1, 0], [2, 0], [0, 0]]),
                            sparse.csr_matrix(observation), region, np.random.default_rng(23))
    assert result['status'] == status
    assert result['removed_observation_events'] == removed
    assert (result['p'] is not None) == valid
