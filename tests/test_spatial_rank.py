"""Tests for the self-contained top-level spatial_rank module."""

from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

import finiterank.spatial_rank as sr

ROOT = Path(__file__).resolve().parents[1]
def test_top_level_spatial_rank_imports_strictly_stdlib():
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "import finiterank.spatial_rank as sr; "
        "assert 'numpy' not in sys.modules; "
        "assert sr.classify_three_valued({'b': 351, 'e': 8, 'm': 359}, 0.025, two_sided=True, inclusive=True) == 'reject'; "
        "assert sr.classify_three_valued({'b': 351, 'e': 8, 'm': 359}, 0.025, two_sided=True, inclusive=False) == 'abstain'; "
        "assert sr.classify_three_valued({'b': 1, 'e': 0, 'm': 2}, 0.5, two_sided=True, inclusive=True) == 'reject'; "
        "assert sr.classify_three_valued({'b': 1, 'e': 0, 'm': 2}, 0.5, two_sided=True, inclusive=False) == 'abstain'; "
        "assert sr.min_stratum_for_rejection(0.025, inclusive=True) == 39; "
        "assert sr.min_stratum_for_rejection(0.025, inclusive=False) == 40; "
        "assert sr.min_stratum_for_rejection(0.05, inclusive=True) == 19; "
        "assert sr.classify_abstention_cause({'b': 0, 'e': 0, 'm': 0}, 0.025, two_sided=True) == 'empty_stratum'; "
        "assert sr.classify_abstention_cause({'b': 0, 'e': 0, 'm': 12}, 0.025, two_sided=True) == 'underpowered_stratum'; "
        "assert sr.classify_abstention_cause({'b': 0, 'e': 2, 'm': 50}, 0.025, two_sided=True) == 'tie_or_straddle'; "
        "assert 'numpy' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-S", "-c", code], check=True)


def test_two_sided_half_cutoff_boundary_and_input_validation():
    # At a = 1/2 inclusive, every p in [0, 1] satisfies min(p, 1 - p) <= 1/2.
    assert sr.classify_three_valued({"b": 1, "e": 0, "m": 2}, 0.5, two_sided=True, inclusive=True) == "reject"
    assert sr.classify_three_valued({"b": 0, "e": 1, "m": 1}, Fraction(1, 2), two_sided=True, inclusive=True) == "reject"
    assert sr.classify_three_valued({"b": 1, "e": 0, "m": 2}, 0.5, two_sided=True, inclusive=False) == "abstain"
    assert sr.classify_three_valued({"b": 0, "e": 0, "m": 2}, 0.5, two_sided=True, inclusive=False) == "reject"
    # Empty stratum still abstains even at a = 1/2
    assert sr.classify_three_valued({"b": 0, "e": 0, "m": 0}, 0.5, two_sided=True, inclusive=True) == "abstain"

    # Cutoff bounds validation
    with pytest.raises(ValueError):
        sr.min_stratum_for_rejection(1.5)
    with pytest.raises(ValueError):
        sr.min_stratum_for_rejection(-0.01)
    assert sr.min_stratum_for_rejection(0.0) is None
    assert sr.classify_abstention_cause({"b": 0, "e": 0, "m": 10}, 0.0, inclusive=True) == "underpowered_stratum"

    # Interval validation
    with pytest.raises(ValueError):
        sr.classify_three_valued({"low_interval": (0.8, 0.2)}, 0.05)
    with pytest.raises(ValueError):
        sr.classify_three_valued({"low_interval": (0.0, 0.2, 0.5)}, 0.05)
    with pytest.raises(ValueError):
        sr.classify_three_valued(
            {"low_interval_exact": (Fraction(1, 10), Fraction(2, 10)), "high_interval_exact": (Fraction(1, 10), Fraction(2, 10))},
            0.05,
            two_sided=True,
        )

    # Consistent key precedence between _extract_exact_intervals and classify_abstention_cause
    rec = {"below": 0, "ties": 0, "stratum_n": 10, "b": 0, "e": 0, "m": 100}
    assert sr.classify_abstention_cause(rec, 0.025, two_sided=True) == "underpowered_stratum"


def test_italy_day_5019_and_abstention_causes():
    day5019 = {"b": 351, "e": 8, "m": 359}
    for cutoff in (0.025, Decimal("0.025"), Fraction(1, 40), "0.025", "1/40"):
        assert sr.classify_three_valued(day5019, cutoff, two_sided=True, inclusive=True) == "reject"
        assert sr.classify_three_valued(day5019, cutoff, two_sided=True, inclusive=False) == "abstain"
    assert sr.classify_abstention_cause(day5019, 0.025, two_sided=True, inclusive=True) is None
    assert sr.classify_abstention_cause(day5019, 0.025, two_sided=True, inclusive=False) == "tie_or_straddle"
    assert sr.classify_abstention_cause(None, 0.025, two_sided=True) == "empty_stratum"


def test_loo_scores_dense_sparse_duplicates_and_validation():
    dense = np.array(
        [
            [2, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 0, 1],
        ],
        dtype=np.int64,
    )
    csr = sparse.csr_matrix(dense)
    # Construct COO with duplicate entries and explicit zeros
    coo = sparse.coo_matrix(
        (
            np.array([1, 1, 1, 1, 0, 1, 1, 1]),
            (np.array([0, 0, 0, 1, 1, 3, 3, 3]), np.array([0, 0, 2, 1, 3, 0, 1, 3])),
        ),
        shape=dense.shape,
    )
    s_dense, n_dense = sr.loo_scores(dense, tau=1.0)
    s_csr, n_csr = sr.loo_scores(csr, tau=1.0)
    s_coo, n_coo = sr.loo_scores(coo, tau=1.0)
    assert np.array_equal(n_dense, n_csr)
    assert np.array_equal(n_dense, n_coo)
    assert s_dense[2] is None and s_csr[2] is None and s_coo[2] is None
    for i in (0, 1, 3):
        assert np.isclose(s_dense[i], s_csr[i], rtol=0, atol=1e-14)
        assert np.isclose(s_dense[i], s_coo[i], rtol=0, atol=1e-14)

    with pytest.raises(ValueError):
        sr.loo_scores(dense, tau=0.0)
    with pytest.raises(ValueError):
        sr.loo_scores(dense, tau=-1.0)
    with pytest.raises(ValueError):
        sr.loo_scores(np.array([[-1, 2]]), tau=1.0)


def test_loo_brier_scores_exact_and_permutation_equivariant():
    dense = np.array(
        [
            [2, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 0, 1],
        ],
        dtype=np.int64,
    )
    csr = sparse.csr_matrix(dense)
    b_dense, n_dense = sr.loo_brier_scores(dense)
    b_csr, n_csr = sr.loo_brier_scores(csr)
    assert np.array_equal(n_dense, n_csr)
    assert b_dense[2] is None and b_csr[2] is None
    # Explicit reference calculation
    total = dense.sum(axis=0).astype(float)
    for i in (0, 1, 3):
        q = (total - dense[i]) / (total.sum() - dense[i].sum())
        expected = float(2.0 * np.dot(dense[i], q) / dense[i].sum() - np.dot(q, q))
        assert np.isclose(b_dense[i], expected, rtol=0, atol=1e-14)
        assert np.isclose(b_csr[i], expected, rtol=0, atol=1e-14)
    # Permutation equivariance
    perm = [3, 0, 2, 1]
    b_perm, _ = sr.loo_brier_scores(dense[perm])
    for new_i, old_i in enumerate(perm):
        if b_dense[old_i] is None:
            assert b_perm[new_i] is None
        else:
            assert np.isclose(b_perm[new_i], b_dense[old_i], rtol=0, atol=1e-14)


def test_stratified_rank_list_sizes_hybrid_and_validation():
    scores = [-1.0, -2.0, -3.0, -0.5, -1.5]
    sizes = [1, 1, 3, 4, 3]  # plain Python list
    out_pooled = sr.stratified_rank(scores, sizes, 0.5, m_min=None)
    assert out_pooled["stratum_n"] == 4
    out_hybrid = sr.stratified_rank(scores, sizes, 0.5, m_min=None, hybrid_exact_max=2)
    # obs has size 3 > 2, so it compares against refs with size > 2 (indices 2 and 3)
    assert out_hybrid["stratum_n"] == 2
    assert out_hybrid["below"] == 1
    out_hybrid_small = sr.stratified_rank(scores[:-1] + [-1.5], [1, 1, 3, 4, 1], 0.5, m_min=None, hybrid_exact_max=2)
    assert out_hybrid_small["stratum_n"] == 2

    assert sr.stratified_rank(scores, sizes, 1.0, m_min=None)["p"] == 0.6
    for uniform in (-0.01, 1.01):
        with pytest.raises(ValueError, match="uniform"):
            sr.stratified_rank(scores, sizes, uniform, m_min=None)
    with pytest.raises(ValueError):
        sr.stratified_rank(scores, sizes[:-1], 0.5, m_min=None)
    with pytest.raises(ValueError):
        sr.min_stratum_for_rejection(0.6, two_sided=True)
    assert sr.min_stratum_for_rejection(0.5, two_sided=True, inclusive=True) == 1
    assert sr.min_stratum_for_rejection(0.5, two_sided=True, inclusive=False) == 2


def test_split_rank_conformal_calibration_and_direction():
    cal = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    test = np.array([10.0, 9.0, 0.5])
    out = sr.split_rank(cal, test, alpha=0.1, lower_is_extreme=False)
    assert np.allclose(out["p_values"], [0.1, 0.2, 1.0])
    assert out["rejected"].tolist() == [True, False, False]
    assert np.isclose(out["reject_rate"], 1.0 / 3.0)

    out_low = sr.split_rank(cal, np.array([0.5, 1.0, 10.0]), alpha=0.1, lower_is_extreme=True)
    assert np.allclose(out_low["p_values"], [0.1, 0.2, 1.0])
    assert out_low["rejected"].tolist() == [True, False, False]

    with pytest.raises(ValueError):
        sr.split_rank([], [1.0], alpha=0.05)
    with pytest.raises(ValueError):
        sr.split_rank(cal, [1.0], alpha=1.5)


from finiterank.calibration import draw_counts


def test_empty_stratum_abstains_with_none_p_and_intervals():
    scores = [-1.0, -2.0, -1.5]
    sizes = np.array([1, 1, 3])
    out = sr.stratified_rank(scores, sizes, 0.37, 1)
    assert out["empty_stratum"] is True
    assert out["stratum_n"] == 0
    assert out["p"] is None
    assert out["low_interval"] == (0.0, 1.0)
    assert out["high_interval"] == (0.0, 1.0)
    assert out["low_interval_exact"] is None
    assert out["high_interval_exact"] is None
    assert sr.classify_three_valued(out, 0.05) == "abstain"
    assert sr.classify_three_valued(out, 0.025, two_sided=True) == "abstain"
    assert sr.classify_three_valued(None, 0.025, two_sided=True) == "abstain"
    assert sr.classify_three_valued({"b": 0, "e": 0, "m": 0}, 0.025, two_sided=True) == "abstain"


@pytest.mark.parametrize("m_min", [None, 1, 3, 100])
def test_nonempty_stratum_conditional_exactness(m_min):
    rng = np.random.default_rng(11)
    for case in range(8):
        counts = draw_counts(rng, 25, 1.5 if case % 2 else 4, np.array([0.5, 0.3, 0.2]))
        scores, sizes = sr.loo_scores(counts, 1.0)
        picks = [i for i, s in enumerate(scores) if s is not None]
        for alpha in (0.05, 0.2):
            probs = []
            for i in picks:
                order = [j for j in range(counts.shape[0]) if j != i] + [i]
                rank = sr.stratified_rank([scores[j] for j in order], sizes[order], 0.5, m_min)
                if rank["p"] is not None:
                    l_m, h_m = rank["low_interval_exact"]
                    assert float(l_m) <= rank["p"] <= float(h_m)
                    cut = (alpha * (rank["stratum_n"] + 1) - rank["below"]) / (rank["ties"] + 1)
                    probs.append(float(np.clip(cut, 0.0, 1.0)))
            assert np.mean(probs) == pytest.approx(alpha, abs=1e-12)


@pytest.mark.parametrize(
    "rec,two_sided,cutoff,exp_inc,exp_strict",
    [
        ({"b": 8, "e": 0, "m": 359}, True, 0.025, "reject", "abstain"),
        ({"b": 8, "e": 0, "m": 359}, False, 0.025, "reject", "abstain"),
        ({"b": 9, "e": 0, "m": 359}, True, 0.025, "abstain", "pass"),
        ({"b": 9, "e": 0, "m": 359}, False, 0.025, "abstain", "pass"),
        ({"b": 350, "e": 0, "m": 359}, True, 0.025, "abstain", "pass"),
        ({"b": 351, "e": 0, "m": 359}, True, 0.025, "reject", "abstain"),
        ({"b": 5, "e": 6, "m": 359}, True, 0.025, "abstain", "abstain"),
        ({"b": 0, "e": 7, "m": 359}, True, 0.025, "reject", "reject"),
        ({"b": 100, "e": 5, "m": 359}, True, 0.025, "pass", "pass"),
        ({"b": 0, "e": 2, "m": 99}, True, 0.03, "reject", "abstain"),
        ({"b": 3, "e": 0, "m": 99}, True, 0.03, "abstain", "pass"),
        ({"b": 96, "e": 0, "m": 99}, True, 0.03, "abstain", "pass"),
        ({"b": 97, "e": 2, "m": 99}, True, 0.03, "reject", "abstain"),
    ],
)
def test_exact_endpoint_and_non_boundary_classifications(rec, two_sided, cutoff, exp_inc, exp_strict):
    assert sr.classify_three_valued(rec, cutoff, two_sided=two_sided, inclusive=True) == exp_inc
    assert sr.classify_three_valued(rec, cutoff, two_sided=two_sided, inclusive=False) == exp_strict


def test_three_valued_endpoint_conventions_and_invalid_cutoffs():
    rank = dict(empty_stratum=False, low_interval=(0.05, 0.10), high_interval=(0.90, 0.95))
    assert sr.classify_three_valued(rank, 0.05, two_sided=False, inclusive=False) == "pass"
    assert sr.classify_three_valued(rank, 0.05, two_sided=False, inclusive=True) == "abstain"
    rank_rej = dict(empty_stratum=False, low_interval=(0.0, 0.05), high_interval=(0.95, 1.0))
    assert sr.classify_three_valued(rank_rej, 0.05, two_sided=False, inclusive=True) == "reject"
    assert sr.classify_three_valued(rank_rej, 0.05, two_sided=False, inclusive=False) == "abstain"

    rec = {"b": 10, "e": 0, "m": 99}
    with pytest.raises(ValueError):
        sr.classify_three_valued(rec, -0.01)
    with pytest.raises(ValueError):
        sr.classify_three_valued(rec, 0.6, two_sided=True)
    with pytest.raises(ValueError):
        sr.classify_three_valued(rec, float("nan"))
    with pytest.raises(TypeError):
        sr.classify_three_valued(rec, True)


@pytest.mark.parametrize("bad_m_min", [0, -1, True, 1.5, "100"])
@pytest.mark.parametrize("obs_size", [1, 4])
def test_hybrid_rejects_invalid_m_min(bad_m_min, obs_size):
    scores = [-1.0, -2.0, -3.0, -0.5, -1.5]
    sizes = [1, 2, 3, 4, obs_size]
    with pytest.raises(ValueError, match="hybrid mode"):
        sr.stratified_rank(scores, sizes, 0.5, m_min=bad_m_min, hybrid_exact_max=2)


def test_hybrid_exact_max2_mondrian_m_min_100_vs_pooled_none():
    ref_sizes = [1] * 50 + [2] * 50 + [3] * 120 + [4] * 120
    ref_scores = [-float(i) for i in range(len(ref_sizes))]

    out_n1 = sr.stratified_rank(ref_scores + [-10.0], ref_sizes + [1], 0.5, m_min=100, hybrid_exact_max=2)
    assert out_n1["stratum_n"] == 50

    out_n2 = sr.stratified_rank(ref_scores + [-60.0], ref_sizes + [2], 0.5, m_min=100, hybrid_exact_max=2)
    assert out_n2["stratum_n"] == 50

    out_n3_bin = sr.stratified_rank(ref_scores + [-150.0], ref_sizes + [3], 0.5, m_min=100, hybrid_exact_max=2)
    assert out_n3_bin["stratum_n"] == 120

    out_n4_bin = sr.stratified_rank(ref_scores + [-250.0], ref_sizes + [4], 0.5, m_min=100, hybrid_exact_max=2)
    assert out_n4_bin["stratum_n"] == 120

    out_n3_pool = sr.stratified_rank(ref_scores + [-150.0], ref_sizes + [3], 0.5, m_min=None, hybrid_exact_max=2)
    assert out_n3_pool["stratum_n"] == 240


def test_split_rank_exact_rational_boundaries():
    cal19 = np.arange(1.0, 20.0)
    test19 = np.array([20.0, 19.0, 18.0])
    for alpha in (0.05, Decimal("0.05"), Fraction(1, 20), "0.05", "1/20"):
        out = sr.split_rank(cal19, test19, alpha=alpha, lower_is_extreme=False)
        assert out["rejected"].tolist() == [True, False, False]

    cal48 = np.arange(1.0, 49.0)
    out_seventh = sr.split_rank(cal48, np.array([43.0, 42.0]), alpha=Fraction(1, 7), lower_is_extreme=False)
    assert out_seventh["rejected"].tolist() == [True, False]

    cal29 = np.arange(1.0, 30.0)
    out_third = sr.split_rank(cal29, np.array([21.0, 20.0, 19.0]), alpha=Fraction(1, 3), lower_is_extreme=False)
    assert out_third["rejected"].tolist() == [True, False, False]

    cal39 = np.arange(1.0, 40.0)
    out_low = sr.split_rank(cal39, np.array([0.5, 1.0]), alpha="1/40", lower_is_extreme=True)
    assert out_low["rejected"].tolist() == [True, False]

    assert sr.split_rank(cal19, test19, alpha=0.0)["rejected"].tolist() == [False, False, False]
    assert sr.split_rank(cal19, test19, alpha=1.0)["rejected"].tolist() == [True, True, True]

    with pytest.raises(TypeError):
        sr.split_rank(cal19, test19, alpha=True)
    with pytest.raises(ValueError):
        sr.split_rank(cal19, test19, alpha=-0.01)
    with pytest.raises(ValueError):
        sr.split_rank(cal19, test19, alpha=float("nan"))
