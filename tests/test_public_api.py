"""Public API and pure-stdlib isolation checks for finiterank."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import finiterank
from finiterank import (
    catalog_singleton_diagnostics,
    classify_abstention_cause,
    classify_three_valued,
    copod_single_point_scores,
    ecod_single_point_scores,
    feasibility_hybrid_bins,
    loo_brier_scores,
    loo_scores,
    min_stratum_for_rejection,
    size_bins,
    spatial_ensemble_audit,
    split_rank,
    stratified_rank,
)
import finiterank.spatial_rank as sr

ROOT = Path(__file__).resolve().parents[1]


def test_public_exports_match_spatial_rank_and_audit():
    for name in sr.__all__:
        assert name in finiterank.__all__
        assert getattr(finiterank, name) is getattr(sr, name)
    assert "spatial_ensemble_audit" in finiterank.__all__


def test_pure_stdlib_import_under_python_dash_S():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    cmd = [
        sys.executable,
        "-S",
        "-c",
        (
            "import sys, finiterank, finiterank.spatial_rank as spatial_rank; "
            "assert 'numpy' not in sys.modules and 'scipy' not in sys.modules; "
            "assert spatial_rank.classify_three_valued({'b': 0, 'e': 0, 'm': 19}, '1/20') == 'reject'; "
            "assert spatial_rank.min_stratum_for_rejection(0.025, two_sided=True) == 39; "
            "bins = spatial_rank.feasibility_hybrid_bins([1]*45 + [2]*10 + [3]*35, 0.05); "
            "assert set(bins) == {1, 2, 3}"
        ),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pure-stdlib -S import failed: {proc.stderr}"


def test_public_spatial_rank_workflow():
    catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=int)
    log_scores, sizes = loo_scores(catalogs, tau=1.0)
    brier_scores, brier_sizes = loo_brier_scores(catalogs)
    assert len(log_scores) == len(brier_scores) == 4
    assert np.array_equal(sizes, brier_sizes)

    diag = catalog_singleton_diagnostics(catalogs)
    assert diag["n_catalogs"] == 4
    assert 0.0 <= diag["invalidity_rate"] <= 1.0

    bins = size_bins(sizes, m_min=2)
    assert set(bins) == {1, 2, 3}
    hbins = feasibility_hybrid_bins(sizes.tolist(), cutoff=0.05)
    assert set(hbins) == {1, 2, 3}

    rank = stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)
    verdict = classify_three_valued(rank, cutoff=0.025, two_sided=True, inclusive=True)
    cause = classify_abstention_cause(rank, cutoff=0.025, two_sided=True, inclusive=True)
    assert verdict == "abstain"
    assert cause == "underpowered_stratum"
    assert min_stratum_for_rejection(0.025, two_sided=True) == 39

    cal = split_rank(cal_scores=[0.1, 0.4, 0.9], test_scores=[1.2, 0.2], alpha=0.05)
    assert cal["n_cal"] == 3
    assert cal["p_values"].shape == (2,)

    rng = np.random.default_rng(0)
    fit_x = rng.normal(size=(40, 4))
    query_x = rng.normal(size=(5, 4))
    ecod_s = ecod_single_point_scores(fit_x, query_x)
    copod_s = copod_single_point_scores(fit_x, query_x)
    assert ecod_s.shape == copod_s.shape == (5,)
    assert np.all(np.isfinite(ecod_s)) and np.all(np.isfinite(copod_s))


def test_public_import_returns_both_repairs():
    rng = np.random.default_rng(0)
    a, b = rng.poisson(0.5, size=(2, 16, 40))
    observed = rng.poisson(0.5, size=(1, 40))
    result = spatial_ensemble_audit(a, b, observed, uniforms=rng.random(4))
    assert 0 <= result["symmetric"]["p"] <= 1
    assert 0 <= result["independent"]["p"] <= 1
