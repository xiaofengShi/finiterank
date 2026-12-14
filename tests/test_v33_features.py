"""Regression tests for FiniteRank v0.3.0 diagnostics, feasibility bins, pointwise ECOD/COPOD, and exactness."""

from fractions import Fraction
import numpy as np
import pytest
from scipy import sparse

from finiterank import (
    catalog_singleton_diagnostics,
    classify_abstention_cause,
    classify_three_valued,
    copod_single_point_scores,
    ecod_single_point_scores,
    feasibility_hybrid_bins,
    loo_brier_scores,
    loo_scores,
    split_rank,
    stratified_rank,
)


def test_singleton_diagnostics_matches_direct_leave_one_out():
    mat = np.array(
        [
            [2, 0, 0, 1],
            [0, 3, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 2],
        ],
        dtype=int,
    )
    diag_dense = catalog_singleton_diagnostics(mat)
    diag_sparse = catalog_singleton_diagnostics(sparse.csr_matrix(mat))
    for key in (
        "n_catalogs",
        "n_nonempty",
        "reference_budget",
        "total_events",
        "singleton_events",
        "rho_catalog",
        "rho_event",
        "invalidity_rate",
        "any_unsampled_rate",
        "budget_warning",
    ):
        assert diag_dense[key] == diag_sparse[key]
    for arr_key in ("occupancy_counts", "catalog_sizes", "singleton_events_per_catalog"):
        np.testing.assert_array_equal(diag_dense[arr_key], diag_sparse[arr_key])
    assert diag_dense["n_catalogs"] == 4
    assert diag_dense["invalidity_rate"] == pytest.approx(1 / 4)
    assert diag_dense["rho_catalog"] == pytest.approx((2 / 3 + 1.0 + 1 / 2 + 0.0) / 4)
    assert diag_dense["any_unsampled_rate"] == pytest.approx(3 / 4)
    assert diag_dense["budget_warning"] is True


def test_feasibility_hybrid_bins_contiguous_and_permutation_invariant():
    rng = np.random.default_rng(2026)
    sizes = [1] * 25 + [2] * 25 + [3] * 8 + [4] * 12 + [5] * 30
    bins_a = feasibility_hybrid_bins(sizes, cutoff=0.05)
    perm = rng.permutation(len(sizes))
    bins_perm = feasibility_hybrid_bins([sizes[i] for i in perm], cutoff=0.05)
    assert bins_a == bins_perm
    assert bins_a[1] == 1 and bins_a[2] == 2 and bins_a[5] == 5
    assert bins_a[3] == bins_a[4]


def test_empty_observation_structured_abstention():
    catalogs = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=int)
    scores, sizes = loo_scores(catalogs, tau=1.0)
    rank = stratified_rank(scores, sizes, uniform=0.5, m_min=1)
    assert rank["abstain_reason"] == "empty_observation"
    assert classify_three_valued(rank, 0.05) == "abstain"
    assert classify_abstention_cause(rank, 0.05) == "empty_observation"


def test_loo_brier_exact_rational_preserves_order():
    catalogs = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=int)
    exact_scores, sizes = loo_brier_scores(catalogs, return_exact=True)
    assert all(isinstance(s, Fraction) for s in exact_scores)
    assert sizes.tolist() == [1, 1, 1, 1]
    assert exact_scores[0] == exact_scores[1]
    assert exact_scores[2] == exact_scores[3]


@pytest.mark.parametrize("scorer", [ecod_single_point_scores, copod_single_point_scores])
def test_pointwise_scorers_are_query_batch_invariant(scorer):
    rng = np.random.default_rng(7)
    fit_x = rng.normal(size=(80, 6))
    q_norm = rng.normal(size=(15, 6))
    q_anom = rng.normal(loc=6.0, size=(15, 6))

    s_pure = scorer(fit_x, q_norm)
    s_mix = scorer(fit_x, np.vstack([q_norm, q_anom]))[: len(q_norm)]
    s_dup = scorer(fit_x, np.vstack([q_norm, q_norm]))[: len(q_norm)]
    s_single = np.array([scorer(fit_x, q_norm[i : i + 1])[0] for i in range(len(q_norm))])

    np.testing.assert_allclose(s_pure, s_mix, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(s_pure, s_dup, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(s_pure, s_single, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("invalid", [np.zeros((2, 3)), [[1.0, 2.0]], np.array(1.0), 1.0])
@pytest.mark.parametrize("argument", ["cal_scores", "test_scores"])
def test_split_rank_requires_1d_scores(invalid, argument):
    kwargs = dict(cal_scores=[0.0], test_scores=[0.0])
    kwargs[argument] = invalid
    with pytest.raises(ValueError, match=r"^cal_scores and test_scores must be 1D sequences$"):
        split_rank(**kwargs)


def test_split_rank_randomized_exact_intervals():
    out = split_rank([1.0, 2.0, 3.0], [2.0, 4.0], alpha=0.25, uniform=[0.5, 0.5])
    assert out["p_intervals_exact"] == ((Fraction(1, 4), Fraction(3, 4)), (Fraction(0, 4), Fraction(1, 4)))
    assert out["p_values_exact"] == (Fraction(1, 2), Fraction(1, 8))
    np.testing.assert_array_equal(out["rejected"], [False, True])


def test_boolean_inputs_rejected():
    with pytest.raises(ValueError):
        loo_scores(np.array([[True, False], [False, True]]))
    with pytest.raises(ValueError):
        ecod_single_point_scores(np.ones((5, 2), dtype=bool), np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        copod_single_point_scores(np.ones((5, 2), dtype=bool), np.ones((2, 2), dtype=bool))
