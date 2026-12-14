"""FiniteRank: calibrated finite-sample rank tests, support diagnostics, and conformal cutoffs."""

from .spatial_rank import (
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
    split_rank,
    stratified_rank,
)

__all__ = [
    "loo_scores",
    "loo_brier_scores",
    "size_bins",
    "stratified_rank",
    "split_rank",
    "ecod_single_point_scores",
    "copod_single_point_scores",
    "catalog_singleton_diagnostics",
    "feasibility_hybrid_bins",
    "classify_three_valued",
    "classify_abstention_cause",
    "min_stratum_for_rejection",
    "spatial_ensemble_audit",
]


def __getattr__(name: str):
    if name == "spatial_ensemble_audit":
        from .ensemble_audit import spatial_ensemble_audit

        return spatial_ensemble_audit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
