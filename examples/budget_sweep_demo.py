"""Demonstrate reference reuse, event removal, and ties vs. FiniteRank repairs.

Runs purely on NumPy/SciPy (no pyCSEP installation needed) by re-implementing the
exact native S-test scoring mechanics (in-sample pooled empirical density + silent
removal of events in zero-count cells + inclusive unrandomized ties) and comparing
against FiniteRank's independent-split and symmetric LOO repairs.
"""

from __future__ import annotations

import argparse

import numpy as np

import finiterank as fr
from finiterank.calibration import draw_counts


def native_s_test_panel(ref_counts: np.ndarray, obs_counts: np.ndarray) -> tuple[float | None, bool]:
    """Return (native_quantile, is_valid) matching pyCSEP spatial_test mechanics."""
    pooled = ref_counts.sum(axis=0).astype(float)
    total = pooled.sum()
    if total == 0:
        return None, False
    probs = pooled / total
    log_p = np.zeros_like(probs)
    pos = probs > 0
    log_p[pos] = np.log(probs[pos])

    # Native reference scores: in-sample reuse on nonempty simulated catalogs
    ref_sizes = ref_counts.sum(axis=1)
    nonempty = ref_sizes > 0
    if not np.any(nonempty):
        return None, False
    ref_scores = (ref_counts[nonempty] @ log_p) / ref_sizes[nonempty]

    # Native observed score: silently removes events landing in unsampled cells (probs == 0)
    supported_n = int(obs_counts[pos].sum())
    if supported_n == 0:
        return None, False
    obs_score = float(obs_counts[pos] @ log_p[pos]) / supported_n

    # Inclusive unrandomized lower-tail quantile
    q = float(np.mean(ref_scores <= obs_score))
    return q, True


def evaluate_budget(panels: int, budget: int, rate: float, cells: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    probs = np.full(cells, 1.0 / cells, dtype=float)
    half = budget // 2

    native_valid = native_rej = 0
    sym_nonempty = sym_rej = split_nonempty = split_rej = 0

    for _ in range(panels):
        counts = draw_counts(rng, budget + 1, rate, probs).toarray()
        refs, obs = counts[:budget], counts[budget]
        obs_n = int(obs.sum())
        if obs_n == 0:
            continue

        q_nat, valid = native_s_test_panel(refs, obs)
        if valid:
            native_valid += 1
            if q_nat is not None and q_nat <= 0.05:
                native_rej += 1

        # FiniteRank symmetric LOO repair (pooled, tau=1)
        scores, sizes = fr.loo_scores(counts, tau=1.0)
        r_sym = fr.stratified_rank(scores, sizes, uniform=float(rng.random()), m_min=None)
        if r_sym["p"] is not None:
            sym_nonempty += 1
            if r_sym["p"] <= 0.05:
                sym_rej += 1

        # FiniteRank independent-split repair via spatial_ensemble_audit
        audit = fr.spatial_ensemble_audit(refs[:half], refs[half:], obs[None, :], uniforms=rng.random(4))
        p_ind = audit["independent"]["p"]
        if p_ind is not None:
            split_nonempty += 1
            if p_ind <= 0.05:
                split_rej += 1

    nonempty_obs = max(sym_nonempty, 1)
    return {
        "native_invalid": 100.0 * (nonempty_obs - native_valid) / nonempty_obs,
        "native_rej": 100.0 * native_rej / max(native_valid, 1),
        "split_rej": 100.0 * split_rej / max(split_nonempty, 1),
        "loo_rej": 100.0 * sym_rej / nonempty_obs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget-sweep comparison: native S-test vs. FiniteRank.")
    parser.add_argument("--panels", type=int, default=150, help="Panels per budget (default: 150)")
    parser.add_argument("--rate", type=float, default=20.0, help="Poisson rate per catalog (default: 20.0)")
    parser.add_argument("--cells", type=int, default=1000, help="Number of grid cells (default: 1000)")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    args = parser.parse_args()

    print(f"Correct uniform forecast (rate={args.rate}, cells={args.cells}, nominal=5.0%, panels={args.panels})")
    print(f"{'Budget 2K':>10} | {'Native invalid':>14} | {'Native rej':>10} | {'Split rej':>10} | {'LOO rej':>10}")
    print("-" * 66)
    for k_idx, budget in enumerate((64, 256, 1024)):
        res = evaluate_budget(args.panels, budget, args.rate, args.cells, args.seed + k_idx)
        print(
            f"{budget:>10d} | {res['native_invalid']:>13.1f}% | {res['native_rej']:>9.1f}% | "
            f"{res['split_rej']:>9.1f}% | {res['loo_rej']:>9.1f}%"
        )


if __name__ == "__main__":
    main()
