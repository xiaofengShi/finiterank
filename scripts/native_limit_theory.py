"""Evaluate the proportional-limit law of the native pyCSEP spatial test and compare it with
the frozen same-panel null cells (configs/catalog_same_panel_repair_round18_v6.json).

Under Poisson cells the pooled count at a reference catalog's own cell is c_j plus an
independent Poisson((2K-1) lambda p_j) count, and at an observed event's cell an independent
Poisson(2K lambda p_j) count. Both marginals are therefore exact; the theorem replaces the
empirical reference distribution by its expectation G, which becomes exact as J and K grow
together. `finite` uses these exact finite-grid marginals (collisions included); `limit` uses
the type limit (no collisions, Poisson(mu_t)); `binomial` adds the finite reference size m.
Scores are compared in exact arithmetic (rounded to 12 digits), so ties are those of the law.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import scenario_probabilities  # noqa: E402

ALPHA = 0.05
RULES = ['native', 'native_strict', 'native_midrank']


def grid_scores(rng, n, rate, p, extra_mean, reference):
    """Mean log pooled count of n nonempty catalogs (reference) or observations (not reference).

    Returns scores (nan when every observed event is removed)."""
    sizes = rng.poisson(rate, 3 * n)
    sizes = sizes[sizes > 0][:n]
    if len(sizes) < n:
        raise ValueError('increase oversampling')
    rows = np.repeat(np.arange(n), sizes)
    cells = rng.choice(len(p), size=int(sizes.sum()), p=p)
    keys, counts = np.unique(rows.astype(np.int64) * len(p) + cells, return_counts=True)
    rows, cells = keys // len(p), keys % len(p)
    pooled = rng.poisson(extra_mean * p[cells]) + (counts if reference else 0)
    kept = pooled > 0
    numerator = np.bincount(rows[kept], weights=counts[kept] * np.log(pooled[kept]), minlength=n)
    denominator = np.bincount(rows[kept], weights=counts[kept], minlength=n)
    with np.errstate(invalid='ignore', divide='ignore'):
        return numerator / denominator


def limit_scores(rng, n, rate, types, reference):
    """Type limit: events of a catalog lie in distinct cells; cell count Poisson(mu_t)."""
    weights, means = types
    sizes = rng.poisson(rate, 3 * n)
    sizes = sizes[sizes > 0][:n]
    rows = np.repeat(np.arange(n), sizes)
    kinds = rng.choice(len(weights), size=len(rows), p=weights)
    pooled = rng.poisson(means[kinds]) + (1 if reference else 0)
    kept = pooled > 0
    numerator = np.bincount(rows[kept], weights=np.log(pooled[kept]), minlength=n)
    denominator = np.bincount(rows[kept], minlength=n).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return numerator / denominator


def predict(ref, obs, m_sampler, rng):
    ref = np.sort(np.round(ref, 12))
    valid = ~np.isnan(obs)
    o = np.round(obs[valid], 12)
    le = np.searchsorted(ref, o, side='right') / len(ref)
    lt = np.searchsorted(ref, o, side='left') / len(ref)
    out = dict(invalid=float(1 - valid.mean()),
               limit=dict(native=float(np.mean(le < ALPHA)), native_strict=float(np.mean(lt < ALPHA)),
                          native_midrank=float(np.mean((le + lt) / 2 < ALPHA))))
    m = m_sampler(len(o))
    below = rng.binomial(m, lt)
    eq = np.clip(le - lt, 0, None)
    ties = rng.binomial(m - below, np.where(lt < 1, eq / np.maximum(1 - lt, 1e-300), 0))
    out['binomial'] = dict(native=float(np.mean((below + ties) / m < ALPHA)),
                           native_strict=float(np.mean(below / m < ALPHA)),
                           native_midrank=float(np.mean((below + ties / 2) / m < ALPHA)))
    out['median_tie_fraction'] = float(np.median(eq))
    return out


def normal_approximation(rate, p, k2):
    j = len(p)
    v = float(np.sum(p * np.log(p) ** 2) - np.sum(p * np.log(p)) ** 2)
    gap = j / (k2 * rate)
    return float(stats.norm.cdf(-stats.norm.ppf(1 - ALPHA) + gap / np.sqrt((v + gap) / rate)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--references', type=int, default=2_000_000)
    parser.add_argument('--observations', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=261101)
    args = parser.parse_args()
    from csep.core import regions
    region = regions.california_relm_region()
    config = json.loads((ROOT / 'configs/catalog_same_panel_repair_round18_v6.json').read_text())
    observed = json.loads((ROOT / 'results/runs/catalog_same_panel_repair_20261030_v1/summary.json').read_text())['cells']
    rng = np.random.default_rng(args.seed)
    rows = []
    for scenario in config['null_scenarios']:
        p = scenario_probabilities(region, scenario['spatial'])
        rate = scenario['rate']
        levels, inverse = np.unique(p, return_inverse=True)
        weights = np.bincount(inverse, weights=p)
        for k in config['budgets_k']:
            k2 = 2 * k

            def m_sampler(size):
                return np.maximum(rng.binomial(k2, 1 - np.exp(-rate), size), 1)

            row = dict(scenario=scenario['id'], k=k, catalogs=k2, cells=len(p), mu_mean=k2 * rate / len(p))
            ref = grid_scores(rng, args.references, rate, p, (k2 - 1) * rate, True)
            obs = grid_scores(rng, args.observations, rate, p, k2 * rate, False)
            row['finite'] = predict(ref, obs, m_sampler, rng)
            types = (weights, k2 * rate * levels)
            ref = limit_scores(rng, args.references, rate, types, True)
            obs = limit_scores(rng, args.observations, rate, types, False)
            row['type_limit'] = predict(ref, obs, m_sampler, rng)
            row['normal_approximation'] = normal_approximation(rate, p, k2)
            row['observed'] = {}
            for cell in observed:
                if cell['scenario'] == scenario['id'] and cell['k'] == k and cell['arm'] in RULES:
                    row['observed'][cell['arm']] = dict(rejected=cell['rejected'], valid=cell['valid'],
                                                        rate=cell['rejection_rate_valid'],
                                                        invalid=cell['invalid'] / cell['total'])
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'predictions.json').write_text(json.dumps(dict(seed=args.seed, references=args.references,
                                                                  observations=args.observations, rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
