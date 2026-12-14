"""End-to-end walkthrough of the FiniteRank v0.3.0 core spatial rank API.

Demonstrates:
1. Permutation-equivariant leave-one-catalog-out (LOO) log and bounded Brier scores.
2. Theorem 2 catalog-singleton missing-mass and invalidity diagnostics.
3. Proposition 6 feasibility-driven hybrid bins, stratified randomized ranks, and
   exact-rational three-valued verdicts (reject / pass / abstain) with abstention causes.
4. Synthetic pure count-shift control on a sparse 7,682-cell grid (Proposition 5):
   pooled LOO Brier false spatial rejection vs. exact-count LOO calibration.
"""

from __future__ import annotations

import argparse
from fractions import Fraction

import numpy as np
from scipy import sparse

import finiterank as fr


def run_minimal_walkthrough() -> None:
    print("=== 1. Core API Walkthrough ===")
    catalogs = np.array(
        [
            [2, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 2, 0],
            [0, 1, 1, 0],
        ],
        dtype=int,
    )
    log_scores, sizes = fr.loo_scores(catalogs, tau=1.0)
    brier_scores, _ = fr.loo_brier_scores(catalogs)
    diag = fr.catalog_singleton_diagnostics(catalogs)
    print(f"Catalog sizes:      {sizes.tolist()}")
    print(f"LOO log scores:     {[round(s, 4) for s in log_scores]}")
    print(f"LOO Brier scores:   {[round(s, 4) for s in brier_scores]}")
    print(
        f"Singleton diag:     invalidity={100*diag['invalidity_rate']:.1f}%, "
        f"event_removal={100*diag['rho_catalog']:.1f}%, "
        f"any_removal={100*diag['any_unsampled_rate']:.1f}%"
    )

    sample_sizes = [1] * 45 + [2] * 12 + [3] * 30 + [4] * 45
    hbins = fr.feasibility_hybrid_bins(sample_sizes, cutoff=0.05)
    print(f"Hybrid feasible bins (alpha=0.05): {len(set(hbins.values()))} contiguous strata for sizes 1..4")

    rank_exact = fr.stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)
    verdict = fr.classify_three_valued(rank_exact, cutoff=0.025, two_sided=True, inclusive=True)
    cause = fr.classify_abstention_cause(rank_exact, cutoff=0.025, two_sided=True, inclusive=True)
    min_m = fr.min_stratum_for_rejection(0.025, two_sided=True, inclusive=True)
    print(f"Exact-count rank:   stratum_n={rank_exact['stratum_n']}, verdict={verdict}, cause={cause}")
    print(f"Min stratum size for two-sided 0.025 rejection: {min_m}")

    boundary = {"b": 351, "e": 8, "m": 359}
    v_inc = fr.classify_three_valued(boundary, Fraction(1, 40), two_sided=True, inclusive=True)
    v_str = fr.classify_three_valued(boundary, Fraction(1, 40), two_sided=True, inclusive=False)
    print(f"Boundary [0, 1/40]: inclusive={v_inc}, strict={v_str}")


def run_count_shift_control(panels: int, refs: int, cells: int, seed: int) -> None:
    print(f"\n=== 2. Pure Count-Shift Control (Uniform lambda=2 -> 4, {panels} panels, 2K={refs}, J={cells}) ===")
    rng = np.random.default_rng(seed)
    pooled_rand = pooled_3v = exact_rand = exact_3v = exact_abs = 0
    nonempty = 0

    for _ in range(panels):
        ref_n = rng.poisson(2.0, size=refs)
        obs_n = int(rng.poisson(4.0))
        if obs_n == 0:
            continue
        nonempty += 1
        all_n = np.append(ref_n, obs_n)
        total_events = int(all_n.sum())
        rows = np.repeat(np.arange(refs + 1, dtype=int), all_n)
        cols = rng.integers(0, cells, size=total_events)
        counts = sparse.csr_matrix(
            (np.ones(total_events, dtype=int), (rows, cols)),
            shape=(refs + 1, cells),
        )
        counts.sum_duplicates()

        scores, sizes = fr.loo_brier_scores(counts)
        u = float(rng.random())

        r_pool = fr.stratified_rank(scores, sizes, uniform=u, m_min=None)
        if r_pool["p"] is not None and r_pool["p"] <= 0.05:
            pooled_rand += 1
        if fr.classify_three_valued(r_pool, 0.05, two_sided=False) == "reject":
            pooled_3v += 1

        r_exact = fr.stratified_rank(scores, sizes, uniform=u, m_min=1)
        if r_exact["p"] is not None and r_exact["p"] <= 0.05:
            exact_rand += 1
        v_ex = fr.classify_three_valued(r_exact, 0.05, two_sided=False)
        if v_ex == "reject":
            exact_3v += 1
        elif v_ex == "abstain":
            exact_abs += 1

    print(f"Nonempty panels:    {nonempty}/{panels} (spatial distribution unchanged; nominal 5% lower tail)")
    print(f"Pooled LOO Brier:   rand={100*pooled_rand/nonempty:5.2f}%  3-val reject={100*pooled_3v/nonempty:5.2f}%")
    print(
        f"Exact-count Brier:  rand={100*exact_rand/nonempty:5.2f}%  3-val reject={100*exact_3v/nonempty:5.2f}%  "
        f"abstain={100*exact_abs/nonempty:5.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FiniteRank core spatial rank walkthrough.")
    parser.add_argument("--panels", type=int, default=150, help="Panels for the count-shift control (default: 150)")
    parser.add_argument("--refs", type=int, default=512, help="Simulated reference catalogs per panel (default: 512)")
    parser.add_argument("--cells", type=int, default=7682, help="Number of spatial grid cells (default: 7682)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    run_minimal_walkthrough()
    run_count_shift_control(args.panels, args.refs, args.cells, args.seed)


if __name__ == "__main__":
    main()
