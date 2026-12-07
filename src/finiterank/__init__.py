"""FiniteRank: calibrated finite-sample rank tests and conformal cutoffs."""

from .spatial_rank import (
    classify_abstention_cause,
    classify_three_valued,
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
