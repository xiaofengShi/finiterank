"""Score the benchmark-scale ETAS banks: pyCSEP spatial_test on 10,000 catalogs (the benchmark's verdict) and the repairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import timedelta
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402
from check_native_reimplementation import native_reimplementation  # noqa: E402

ARMS = ['native', 'reuse_pooled', 'independent', 'symmetric']
STATE = {}


def init(run, config):
    from csep.core import regions
    STATE.update(run=run, config=config, obs=pd.read_csv(ROOT / config['observations']),
                 region=regions.create_space_magnitude_region(regions.california_relm_region(),
                                                              regions.magnitude_bins(2.5, 7.65, .1)))


def load_bank(folder, expected, region):
    """evaluate_native_catalogs.load_bank with times parsed once as ISO 8601.

    The shared loader parses each catalog's times separately, and pandas infers the format from
    the first event; a catalog whose later event lacks fractional seconds then fails. At 10,000
    catalogs per day this occurs; the checks below are those of the shared loader.
    """
    from evaluate_native_catalogs import catalog, sha
    done = json.loads((folder / 'completed.json').read_text())
    if done['catalogs'] != expected or (folder / 'failure.json').exists():
        raise ValueError('Native bank incomplete or failed')
    if sha(folder / 'catalogs.csv') != done['catalog_sha256'] or sha(folder / 'catalog_manifest.json') != done['manifest_sha256']:
        raise ValueError('Native bank artifact mismatch')
    manifest = json.loads((folder / 'catalog_manifest.json').read_text())
    if [r['catalog_id'] for r in manifest] != list(range(expected)) or not all(r['complete'] for r in manifest):
        raise ValueError('Native bank lacks an explicit complete manifest including empty catalogs')
    frame = pd.read_csv(folder / 'catalogs.csv')
    frame['time'] = pd.to_datetime(frame['time'], utc=True, format='ISO8601')
    groups = {int(i): f for i, f in frame.groupby('catalog_id')}
    empty = frame.iloc[:0]
    catalogs = []
    for row in manifest:
        subset = groups.get(row['catalog_id'], empty)
        if len(subset) != row['events']:
            raise ValueError('Manifest event count mismatch')
        catalogs.append(catalog(subset, row['catalog_id'], region))
    counts = sparse.vstack([sparse.csr_matrix(c.spatial_counts().reshape(1, -1)) for c in catalogs], format='csr')
    return catalogs, counts, None


def arms(a, b, obs, seed):
    native = native_reimplementation(sparse.vstack([a, b], format='csr'), obs)
    audit = spatial_ensemble_audit(a, b, obs, np.random.default_rng(seed).random(4))
    valid = native['p'] is not None
    return native, dict(native=native['p'], native_status=native['status'], removed=native['removed'],
                        tie_fraction=native['ties'] / native['m'] if valid else None,
                        **{arm: audit[arm]['p'] for arm in ARMS[1:]})


def score(day):
    from csep.core.catalog_evaluations import spatial_test
    from csep.core.forecasts import CatalogForecast
    from evaluate_native_catalogs import catalog
    config, region = STATE['config'], STATE['region']
    banks = [load_bank(STATE['run'] / f'day_{day:04d}/chunk_{c:02d}', n, region) for c, n in
             [(c, 500) for c in range(20)] + [(20, 10)]]
    catalogs = [c for bank in banks[:20] for c in bank[0]]
    a = sparse.vstack([bank[1] for bank in banks[:10]], format='csr')
    b = sparse.vstack([bank[1] for bank in banks[10:20]], format='csr')
    pseudo = banks[20][1]
    base = dict(day=day, stratum='sequence' if day >= 4568 else 'weekly',
                mean_events=float((a.sum() + b.sum()) / (a.shape[0] + b.shape[0])))
    rows = []
    for i in range(pseudo.shape[0]):
        obs = pseudo[i]
        row = dict(base, kind='pseudo', index=i, events=int(obs.sum()))
        if obs.sum() > 0:
            row.update(arms(a, b, obs, [config['score_seed'], day, i])[1])
        rows.append(row)
    start = pd.Timestamp(config['day_origin']) + pd.Timedelta(days=day)
    times = pd.to_datetime(STATE['obs']['time'], utc=True)
    observed = catalog(STATE['obs'][(times >= start) & (times < start + pd.Timedelta(days=1))], -1, region)
    obs = sparse.csr_matrix(observed.spatial_counts().reshape(1, -1))
    row = dict(base, kind='real', events=int(obs.sum()))
    if obs.sum() > 0:
        native, values = arms(a, b, obs, [config['score_seed'], day, 99])
        begin = start.to_pydatetime()
        forecast = CatalogForecast(catalogs=catalogs, n_cat=len(catalogs), region=region, name='etas',
                                   start_time=begin, end_time=begin + timedelta(days=1))
        with redirect_stdout(io.StringIO()):
            result = spatial_test(forecast, observed, verbose=False)
        p = None if result.status == 'not-valid' else float(result.quantile[1])
        # Amendment 2026-11-02: at 10,000 catalogs pyCSEP's floating-point sums can break an exact tie
        # differently from the re-implementation, so the native verdict on real days is pyCSEP's own
        # result (the benchmark's verdict) and the re-implementation's value is kept beside it.
        row.update(values, native=p, native_status=result.status, native_reimplementation=native['p'],
                   native_reimplementation_status=native['status'])
        if result.status != 'not-valid' and native['p'] is not None:
            row['native_tie_count_pycsep'] = int(round(p * native['m'])) - native['below']
            row['native_tie_count_reimplementation'] = native['ties']
    rows.append(row)
    return rows


def rate(rows, arm, days, draws, alpha):
    by_day = {d: [r[arm] < alpha for r in rows if r['day'] == d and r.get(arm) is not None] for d in days}
    rejected = np.array([sum(by_day[d]) for d in days])
    valid = np.array([len(by_day[d]) for d in days])
    boot = rejected[draws].sum(axis=1) / np.maximum(valid[draws].sum(axis=1), 1)
    return dict(rejected=int(rejected.sum()), valid=int(valid.sum()), rate=float(rejected.sum() / max(valid.sum(), 1)),
                day_bootstrap_95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))])


def verdict(p, alpha):
    return 'not valid' if p is None else 'reject' if p < alpha else 'pass'


def summarize(rows, config, small_rows):
    alpha = config['alpha']
    days = sorted({r['day'] for r in rows})
    draws = np.random.default_rng(config['score_seed'] + 1).integers(0, len(days), size=(2000, len(days)))
    pseudo = [r for r in rows if r['kind'] == 'pseudo' and r['events'] > 0]
    calibration = {arm: rate(pseudo, arm, days, draws, alpha) for arm in ARMS}
    calibration['native_not_valid'] = sum(r['native_status'] == 'not-valid' for r in pseudo)
    calibration['applicable'] = len(pseudo)
    repairs_calibrated = all(lo <= alpha <= hi for lo, hi in (calibration[a]['day_bootstrap_95'] for a in ['independent', 'symmetric']))
    real = [r for r in rows if r['kind'] == 'real' and r['events'] > 0]
    transitions = {}
    for r in real:
        key = f"{verdict(r['native'], alpha)} -> {verdict(r['symmetric'], alpha)}"
        transitions[key] = transitions.get(key, 0) + 1
    disagreements = [dict(day=r['day'], events=r['events'], native=r['native'], native_status=r['native_status'],
                          removed=r['removed'], tie_fraction=r['tie_fraction'], reuse_pooled=r['reuse_pooled'],
                          symmetric=r['symmetric'])
                     for r in real if verdict(r['native'], alpha) != verdict(r['symmetric'], alpha)]
    small = {r['day']: r for r in small_rows if r['kind'] == 'real' and r['events'] > 0}
    budget = {}
    for arm in ['native', 'symmetric']:
        changes = {}
        for r in real:
            if r['day'] in small:
                key = f"{verdict(small[r['day']][arm], alpha)} (512) -> {verdict(r[arm], alpha)} (10,000)"
                changes[key] = changes.get(key, 0) + 1
        budget[arm] = changes
    real_rates = {arm: rate(real, arm, days, draws, alpha) for arm in ARMS}
    differ = [r for r in real if r['native'] != r['native_reimplementation'] or r['native_status'] != r['native_reimplementation_status']]
    pycsep_check = dict(real_days=len(real), differ=len(differ),
                        status_differs=sum(r['native_status'] != r['native_reimplementation_status'] for r in differ),
                        verdict_differs=sum(verdict(r['native'], alpha) != verdict(r['native_reimplementation'], alpha) for r in differ),
                        max_abs_p_difference=max((abs(r['native'] - r['native_reimplementation']) for r in differ
                                                  if r['native'] is not None and r['native_reimplementation'] is not None), default=0.),
                        days=[r['day'] for r in differ])
    return dict(days=len(days), calibration=calibration, repairs_calibrated=bool(repairs_calibrated),
                real_applicable=len(real), real_rates=real_rates, pycsep_versus_reimplementation=pycsep_check, real_native_not_valid=sum(r['native'] is None for r in real),
                real_transitions=transitions, real_disagreements=disagreements, budget_512_vs_10000=budget,
                pseudo_native_tie_fraction_median=float(np.median([r['tie_fraction'] for r in pseudo if r['tie_fraction'] is not None])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--small-rows', type=Path, default=ROOT / 'results/runs/long_window_etas_scoring_20261031_v1/rows.jsonl')
    args = parser.parse_args()
    config = json.loads((args.run / 'config.json').read_text())
    days = [d for d in config['days'] if all((args.run / f'day_{d:04d}/chunk_{c:02d}/completed.json').exists() for c in range(21))]
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.run, config)) as pool:
        rows = [r for result in pool.map(score, days) for r in result]
    (args.output / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    small_rows = [json.loads(line) for line in args.small_rows.read_text().splitlines()]
    summary = dict(protocol=config['protocol'], registered_days=len(config['days']), scored_days=len(days),
                   excluded_days=[d for d in config['days'] if d not in days],
                   amendment='real-day native verdict is pyCSEP spatial_test itself; re-implementation kept beside it '
                             '(floating-point tie breaking differs at 10,000 catalogs; first seen on day 2058)',
                   **summarize(rows, config, small_rows))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'real_disagreements'}, indent=1))


if __name__ == '__main__':
    main()
