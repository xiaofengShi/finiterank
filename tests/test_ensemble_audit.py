import numpy as np
import pytest
from scipy import sparse

from wellworld.events.ensemble_audit import (
    fixed_density_rank, fixed_exponential_audit, mark_ensemble_audit, spatial_ensemble_audit,
    vector_ensemble_audit,
)


def test_spatial_tinycase_scores_and_randomized_denominators():
    result = spatial_ensemble_audit(
        sparse.csr_matrix([[1, 0], [0, 1]]), sparse.csr_matrix([[2, 0]]),
        sparse.csr_matrix([[0, 2]]), [.25, .5, .25, .75], pseudocount=2)
    assert result['support']['cells'] == 2
    assert result['support']['observed_events'] == 2
    assert result['reuse']['calibration_scores'] == pytest.approx([np.log(.5)] * 2)
    assert result['reuse']['p'] == pytest.approx(.25)
    assert result['independent']['calibration_n'] == 1
    assert result['independent']['p'] == pytest.approx(.5)
    assert result['reuse_pooled']['calibration_n'] == 3
    assert result['reuse_pooled']['reference_total'] == 3
    assert result['reuse_pooled']['calibration_scores'] == pytest.approx(
        [np.log(2 / 3), np.log(1 / 3), np.log(2 / 3)])
    assert result['reuse_pooled']['observed_score'] == pytest.approx(np.log(1 / 3))
    assert result['reuse_pooled']['p'] == pytest.approx(.75 * 2 / 4)
    assert result['symmetric']['catalog_scores'] == pytest.approx(
        [np.log(3 / 7), np.log(3 / 7), np.log(1 / 3), np.log(1 / 3)])
    assert result['symmetric']['calibration_n'] == 3
    assert result['symmetric']['p'] == pytest.approx(.125)


def test_spatial_empty_catalogs_are_conditioned_out_with_visible_denominator():
    a = sparse.csr_matrix([[0, 0, 0], [1, 0, 0]])
    b = sparse.csr_matrix([[0, 0, 0]])
    obs = sparse.csr_matrix([[0, 1, 0]])
    result = spatial_ensemble_audit(a, b, obs, [.5] * 4)
    assert result['support']['zero_a'] == 1
    assert result['support']['zero_b'] == 1
    assert result['support']['condition'] == 'nonempty_catalogs_only'
    assert result['reuse']['calibration_n'] == 1
    assert result['reuse']['reference_total'] == 2
    assert result['reuse']['excluded_reference'] == 1
    assert result['independent']['valid'] is False
    assert result['independent']['reason'] == 'no_applicable_reference'
    assert result['symmetric']['calibration_n'] == 1
    assert result['reuse_pooled']['calibration_n'] == 1
    assert result['symmetric']['catalog_scores'][0] is None
    assert result['symmetric']['catalog_scores'][2] is None
    empty_observation = spatial_ensemble_audit(a, b, sparse.csr_matrix([[0, 0, 0]]), [.5] * 4)
    assert all(empty_observation[arm]['reason'] == 'empty_observation'
               for arm in ('reuse', 'independent', 'reuse_pooled', 'symmetric'))


def test_spatial_symmetric_scores_follow_catalog_permutations_not_ab_partition():
    catalogs = sparse.csr_matrix([[2, 0, 1], [0, 3, 0], [1, 0, 0], [0, 1, 2]])
    first = spatial_ensemble_audit(catalogs[:1], catalogs[1:3], catalogs[3], [.37] * 4)
    permutation = [2, 0, 1, 3]
    second = spatial_ensemble_audit(catalogs[permutation[:2]], catalogs[permutation[2:3]],
                                    catalogs[3], [.37] * 4)
    np.testing.assert_allclose(second['symmetric']['catalog_scores'],
                               np.asarray(first['symmetric']['catalog_scores'])[permutation])
    assert second['symmetric']['p'] == first['symmetric']['p']
    assert second['reuse']['calibration_n'] == 2
    assert second['independent']['calibration_n'] == 1


def test_spatial_symmetric_score_survives_every_observation_role_including_empty():
    catalogs = sparse.csr_matrix([[2, 0, 1], [0, 0, 0], [0, 3, 0], [1, 0, 2]])
    baseline = spatial_ensemble_audit(catalogs[:1], catalogs[1:3], catalogs[3], [.3] * 4)
    all_scores = baseline['symmetric']['catalog_scores']
    for observed_index in range(catalogs.shape[0]):
        others = [i for i in range(catalogs.shape[0]) if i != observed_index]
        audit = spatial_ensemble_audit(catalogs[others[:1]], catalogs[others[1:]],
                                       catalogs[observed_index], [.3] * 4)
        scores = audit['symmetric']['catalog_scores']
        assert scores[-1] == all_scores[observed_index]
        for position, original_index in enumerate(others):
            assert scores[position] == all_scores[original_index]
        assert audit['symmetric']['calibration_n'] == sum(
            all_scores[i] is not None for i in others)
        if observed_index == 1:
            assert audit['symmetric']['reason'] == 'empty_observation'
        else:
            assert audit['symmetric']['valid']


def test_mark_reflection_and_extreme_tail_keep_finite_log_scores():
    at_zero = mark_ensemble_audit([0.], [1.], 0., [.5] * 4, bandwidth=1.)
    assert at_zero['reuse']['observed_score'] == pytest.approx(np.log(2 / np.sqrt(2 * np.pi)))
    result = mark_ensemble_audit([0., .2], [1_000.], 1_000., [.2, .4, .6, .8], bandwidth=.2)
    for arm in ('reuse', 'independent', 'reuse_pooled', 'symmetric'):
        assert np.isfinite(result[arm]['observed_score'])
        assert np.isfinite(result[arm]['calibration_scores']).all()
        assert 0 <= result[arm]['p'] < 1


def test_mark_symmetric_loo_is_permutation_equivariant():
    first = mark_ensemble_audit([0., .5], [2.], 1., [.2] * 4, bandwidth=.4)
    second = mark_ensemble_audit([2.], [0., .5], 1., [.2] * 4, bandwidth=.4)
    np.testing.assert_allclose(first['symmetric']['catalog_scores'],
                               np.asarray(second['symmetric']['catalog_scores'])[[1, 2, 0, 3]])
    assert first['symmetric']['p'] == second['symmetric']['p']
    assert first['symmetric']['calibration_n'] == 3


@pytest.mark.parametrize('audit,items', [
    (lambda a, b, o: mark_ensemble_audit(a, b, o, [.3] * 4, bandwidth=.5),
     np.array([0., .5, 2., 1.])),
    (lambda a, b, o: vector_ensemble_audit(a, b, o, [.3] * 4, bandwidth=.5),
     np.array([[0., 1.], [.5, .2], [2., 0.], [1., 1.]])),
])
def test_continuous_symmetric_score_survives_every_observation_role(audit, items):
    baseline = audit(items[:1], items[1:3], items[3])['symmetric']['catalog_scores']
    for observed_index in range(len(items)):
        others = [i for i in range(len(items)) if i != observed_index]
        scores = audit(items[others[:1]], items[others[1:]],
                       items[observed_index])['symmetric']['catalog_scores']
        np.testing.assert_allclose(scores[:-1], np.asarray(baseline)[others])
        assert scores[-1] == pytest.approx(baseline[observed_index])


def test_vector_task_is_multivariate_and_supports_unequal_reference_sizes():
    result = vector_ensemble_audit([[0., 0.]], [[1., 0.], [0., 2.]], [0., 0.],
                                   [.2, .4, .6, .8], bandwidth=1.)
    assert result['task'] == 'continuous_vector'
    assert result['reuse']['observed_score'] == pytest.approx(-np.log(2 * np.pi))
    assert result['reuse']['calibration_n'] == 1
    assert result['independent']['calibration_n'] == 2
    assert result['reuse_pooled']['calibration_n'] == 3
    assert result['symmetric']['calibration_n'] == 3
    assert result['symmetric']['catalog_scores'][-1] == result['symmetric']['observed_score']
    extreme = vector_ensemble_audit([[0., 0.], [1., 1.]], [[1000., 1000.]],
                                    [1000., 1000.], [.5] * 4, bandwidth=.5)
    assert np.isfinite(extreme['reuse']['observed_score'])
    assert np.isfinite(extreme['symmetric']['catalog_scores']).all()


def test_fixed_exponential_negative_control_uses_true_scores_without_a_fit():
    result = fixed_exponential_audit([0., 1.], [2.], .5, [.25, .75], rate=2.)
    assert result['reuse']['calibration_scores'] == pytest.approx([np.log(2), np.log(2) - 2])
    assert result['reuse']['observed_score'] == pytest.approx(np.log(2) - 1)
    assert result['reuse']['p'] == pytest.approx(1.25 / 3)
    assert result['independent']['p'] == pytest.approx(1.75 / 2)
    assert result['reuse']['calibration_n'] == 2
    assert result['independent']['calibration_n'] == 1


def test_fixed_density_rank_accepts_external_true_scores():
    result = fixed_density_rank([-3., -1.], [-2., -4., -5.], -2.5, [.4, .6])
    assert result['reuse']['p'] == pytest.approx(1.4 / 3)
    assert result['independent']['p'] == pytest.approx(2.6 / 4)
    assert result['reuse']['calibration_n'] == 2
    assert result['independent']['calibration_n'] == 3


@pytest.mark.parametrize('call,match', [
    (lambda: spatial_ensemble_audit([[1, 0]], [[0, 1]], [[1, 0]], [.5] * 4,
                                    pseudocount=0), 'pseudocount'),
    (lambda: spatial_ensemble_audit([[1, -1]], [[0, 1]], [[1, 0]], [.5] * 4),
     'nonnegative integer'),
    (lambda: mark_ensemble_audit([0.], [1.], -1., [.5] * 4, 1.), 'nonnegative'),
    (lambda: vector_ensemble_audit([[0., 1.]], [[0.]], [0., 1.], [.5] * 4, 1.),
     'same finite feature'),
    (lambda: mark_ensemble_audit([0.], [1.], 1., [0., 1., .5], 1.), 'uniforms'),
])
def test_invalid_external_inputs_fail_explicitly(call, match):
    with pytest.raises(ValueError, match=match):
        call()
