"""Stage-0 shape estimator of docs/r18_final_optimization_plan_20261103.md, protocol
configs/benchmark_shape_prediction_round18_v1.json.

Reads the already generated ETAS (benchmark scale) and SMASH catalogs in place, rebuilds
their 0.1-degree occupancy densities and feeds them to native_limit_theory's exact
finite-grid marginals to estimate, without any GPU or new catalog, the native randomized-rank
rejection and invalid rates of the pyCSEP spatial test. Everything this script writes is a
shape estimate, not an application of thm:limit and not a measurement (config "nature").
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_limit_theory import grid_scores, predict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def occupancy(files, lat_key, lon_key):
    """Occupancy counts per (round(lat, 1), round(lon, 1)) cell and the catalog count.

    Catalog ids restart inside each chunk file, so catalogs are counted per file."""
    counts, catalogs = {}, 0
    for path in files:
        ids = set()
        with open(path, newline='') as handle:
            for row in csv.DictReader(handle):
                key = (round(float(row[lat_key]), 1), round(float(row[lon_key]), 1))
                counts[key] = counts.get(key, 0) + 1
                ids.add(row['catalog_id'])
        catalogs += len(ids)
    return counts, catalogs


def density(counts, j):
    """Occupancy counts as a j-cell probability vector; empty cells keep exact zero (no floor)."""
    cells = np.array([value for _, value in sorted(counts.items())], float)
    used = min(len(cells), j)
    p = np.zeros(j)
    p[:used] = cells[:used]
    p /= p.sum()
    return p, dict(occupied_cells=len(counts), used_cells=used, min_positive_mass=float(1 / cells.sum()))


def predict_density(counts, catalogs, j, k, seed, references, observations):
    """Estimated native rejection (randomized rank, 2K catalogs) and invalid rate for one density."""
    p, shape = density(counts, j)
    lam = sum(counts.values()) / catalogs
    k2 = 2 * k
    rng = np.random.default_rng(seed)
    ref = grid_scores(rng, references, lam, p, (k2 - 1) * lam, True)
    obs = grid_scores(rng, observations, lam, p, k2 * lam, False)
    m = lambda size: np.maximum(rng.binomial(k2, 1 - np.exp(-lam), size), 1)
    scores = predict(ref, obs, m, rng)
    row = dict(lam=lam, events=int(sum(counts.values())), catalogs=catalogs, J=j, k=k, seed=seed,
               invalid=scores['invalid'], native=scores['binomial']['native'],
               native_strict=scores['binomial']['native_strict'],
               native_midrank=scores['binomial']['native_midrank'],
               median_tie_fraction=scores['median_tie_fraction'])
    row.update(shape)
    return row


def decide_d1(rates, invalids, thresholds):
    """Ordered rules of decision_gate_D1 over the 28 per-day-bank K = 5000 estimates."""
    rate, invalid = float(np.median(rates)), float(np.median(invalids))
    if invalid > thresholds['invalid_limit']:
        branch = 'coverage_first'
    elif rate >= thresholds['proceed_rate'] and invalid <= thresholds['proceed_invalid']:
        branch = 'proceed'
    elif rate <= thresholds['near_nominal_rate'] and invalid <= thresholds['invalid_limit']:
        branch = 'no_gpu'
    else:
        branch = 'inconclusive'
    return dict(median_native=rate, median_invalid=invalid, thresholds=thresholds, branch=branch)


def calibration_verdict(rates, invalids, measured):
    """Stage 0.3: compare the per-day ETAS estimates with the measured benchmark calibration."""
    lo, hi = float(min(rates)), float(max(rates))
    point = measured['rate']
    ci = measured['day_bootstrap_95']
    inside = bool(ci[0] <= lo and hi <= ci[1])
    return dict(predicted_min=lo, predicted_max=hi, predicted_mean=float(np.mean(rates)),
                predicted_invalid_mean=float(np.mean(invalids)),
                measured_rate=point, measured_ci=ci,
                measured_invalid=measured['invalid_share'],
                predicted_inside_measured_ci=inside,
                predicted_covers_measured_point=bool(lo <= point <= hi),
                intervals_overlap=bool(not (hi < ci[0] or lo > ci[1])),
                direction_consistent=inside)


def smash_measured(daily_path):
    """Measured native S-test validity per (day, k) from the frozen scoring run.

    Inapplicable days carry no 'valid' key in their S block."""
    out = {}
    for entry in json.loads(Path(daily_path).read_text()):
        s = entry['native']['S']
        applicable = s.get('applicable', entry['spatial_applicable'])
        out[(entry['day_number'], entry['k'])] = dict(applicable=applicable,
                                                      valid=s.get('valid') if applicable else None)
    return out


def etas_files(config, day_dir, chunks):
    run = ROOT / config['inputs']['etas_run']
    return [run / day_dir / f'chunk_{i:02d}' / 'catalogs.csv' for i in range(chunks)]


def smash_banks(config):
    """(day_number, bank, file) triples from the formal SMASH run, in deterministic order."""
    run = ROOT / config['inputs']['smash_run']
    banks = []
    for path in sorted(run.glob('formal/worker_*/day_*_*/SMASH/SMASH_daily_forecasts/ComCat/CSEP_day_*.csv')):
        day_part = path.parents[3].name  # day_XX_A
        _, number, bank = day_part.split('_')
        banks.append((int(number), bank, path))
    return sorted(banks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/benchmark_shape_prediction_round18_v1.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    mc = config['prediction']['monte_carlo']
    sweep = config['prediction']['grid_J_sweep']
    budgets = config['prediction']['budgets_K']
    seeds = config['prediction']['seeds']
    scale_k = budgets['smash_per_day_bank'][-1]

    etas_days = sorted((ROOT / config['inputs']['etas_run']).glob('day_*'))
    pooled_counts, pooled_catalogs = {}, 0
    for day in config['densities']['etas_pooled_days']:
        counts, catalogs = occupancy(etas_files(config, f'day_{day}', config['densities']['etas_pooled_chunks']),
                                     'latitude', 'longitude')
        for key, value in counts.items():
            pooled_counts[key] = pooled_counts.get(key, 0) + value
        pooled_catalogs += catalogs
    etas_pooled = [predict_density(pooled_counts, pooled_catalogs, j, budgets['etas_pooled_sweep'][0],
                                   seeds['etas_pooled_sweep_by_J'][str(j)], mc['references'], mc['observations'])
                   for j in sweep]

    etas_daily = []
    for position, day in enumerate(etas_days):
        counts, catalogs = occupancy(etas_files(config, day.name, config['densities']['etas_reference_chunks']),
                                     'latitude', 'longitude')
        row = predict_density(counts, catalogs, config['prediction']['headline_J'],
                              budgets['etas_per_day'][0],
                              seeds['etas_per_day_base'] + position, mc['references'], mc['observations'])
        row['day'] = day.name
        etas_daily.append(row)

    banks = smash_banks(config)
    pooled_days = set(config['densities']['smash_pooled_days'])
    pooled_counts, pooled_catalogs = occupancy([path for number, _, path in banks if number in pooled_days],
                                               'lat', 'lon')
    smash_pooled = [predict_density(pooled_counts, pooled_catalogs, j, k, seeds['smash_pooled_sweep_by_J'][str(j)],
                                    mc['references'], mc['observations'])
                    for j in sweep for k in budgets['smash_pooled_sweep']]

    measured = smash_measured(ROOT / config['inputs']['smash_scoring_daily'])
    smash_daily = []
    for day_number, bank, path in banks:
        counts, catalogs = occupancy([path], 'lat', 'lon')
        seed = seeds['smash_per_day_bank_base'] + 2 * day_number + (0 if bank == 'A' else 1)
        row = dict(day=day_number, bank=bank)
        for k in budgets['smash_per_day_bank']:
            estimate = predict_density(counts, catalogs, config['prediction']['headline_J'], k, seed,
                                       mc['references'], mc['observations'])
            row[f'k{k}'] = {key: estimate[key] for key in ('lam', 'occupied_cells', 'invalid', 'native')}
        for k in budgets['smash_per_day_bank']:
            entry = measured.get((day_number, k))
            row[f'measured_k{k}'] = None if entry is None or not entry['applicable'] else entry['valid']
        row['events'], row['catalogs'] = int(sum(counts.values())), catalogs
        smash_daily.append(row)

    scoring = json.loads((ROOT / config['inputs']['etas_scoring_summary']).read_text())
    native = scoring['calibration']['native']
    measured_invalid = scoring['calibration']['native_not_valid'] / scoring['calibration']['applicable']
    calibration = calibration_verdict([row['native'] for row in etas_daily],
                                      [row['invalid'] for row in etas_daily],
                                      dict(rate=native['rate'], day_bootstrap_95=native['day_bootstrap_95'],
                                           invalid_share=measured_invalid))
    calibration['per_day'] = [{key: row[key] for key in ('day', 'lam', 'occupied_cells', 'invalid', 'native')}
                              for row in etas_daily]
    calibration['measured_counts'] = dict(rejected=native['rejected'], valid=native['valid'])

    rates = [row[f'k{scale_k}']['native'] for row in smash_daily]
    invalids = [row[f'k{scale_k}']['invalid'] for row in smash_daily]
    receipt = decide_d1(rates, invalids, config['decision_gate_D1']['thresholds'])
    rule = next(rule for rule in config['decision_gate_D1']['rules_in_order'] if rule['id'] == receipt['branch'])
    receipt['rule'] = rule
    receipt['per_day_bank_k5000'] = [dict(day=row['day'], bank=row['bank'], native=row[f'k{scale_k}']['native'],
                                          invalid=row[f'k{scale_k}']['invalid']) for row in smash_daily]
    receipt['context'] = dict(
        etas_calibration_direction_consistent=calibration['direction_consistent'],
        smash_pooled_k5000_j7682=next(row for row in smash_pooled
                                      if row['J'] == config['prediction']['headline_J'] and row['k'] == scale_k),
        note='estimates only; a stage-1 protocol would still be frozen separately before any GPU run')

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'predictions.json').write_text(json.dumps(dict(
        protocol=config['protocol'], config=str(args.config), etas_pooled_sweep=etas_pooled,
        etas_per_day=etas_daily, smash_pooled_sweep=smash_pooled, smash_per_day_bank=smash_daily), indent=1) + '\n')
    (args.output / 'etas_calibration.json').write_text(json.dumps(calibration, indent=1) + '\n')
    (args.output / 'decision.json').write_text(json.dumps(receipt, indent=1) + '\n')
    with open(args.output / 'smash_daily.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['day', 'bank', 'events', 'catalogs'] +
                        [f'{field}_k{k}' for k in budgets['smash_per_day_bank'] for field in ('lam', 'occupied', 'invalid', 'native')] +
                        [f'measured_valid_2k{2 * k}' for k in budgets['smash_per_day_bank']])
        for row in smash_daily:
            writer.writerow([row['day'], row['bank'], row['events'], row['catalogs']] +
                            [row[f'k{k}'][field] for k in budgets['smash_per_day_bank']
                             for field in ('lam', 'occupied_cells', 'invalid', 'native')] +
                            ['' if row[f'measured_k{k}'] is None else row[f'measured_k{k}']
                             for k in budgets['smash_per_day_bank']])
    print(json.dumps(dict(etas_calibration={k: v for k, v in calibration.items() if k != 'per_day'},
                          d1={k: receipt[k] for k in ('branch', 'median_native', 'median_invalid')}), indent=1))


if __name__ == '__main__':
    main()
