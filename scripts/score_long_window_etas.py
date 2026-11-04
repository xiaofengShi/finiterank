"""Score a frozen long-window ETAS run (configs/long_window_etas_20261030.json by default;
--config selects the second-region protocol, whose region, origin and observations it names).

Primary: every arm on the ten correct-model pseudo-observations of each day (native by the
re-implementation). Secondary: the real ComCat observation of each day, where pyCSEP 0.6.3
spatial_test is called and must equal the re-implementation. Intervals bootstrap over days.
"""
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

CONFIG_PATH = ROOT / 'configs/long_window_etas_20261030.json'
CONFIG = None
ARMS = ['native', 'reuse_pooled', 'independent', 'symmetric']
RUN = None
OBS = None


def arms(a, b, obs, seed):
    pooled = sparse.vstack([a, b], format='csr')
    audit = spatial_ensemble_audit(a, b, obs, np.random.default_rng(seed).random(4))
    native = native_reimplementation(pooled, obs)
    return native, dict(native=native['p'], native_status=native['status'],
                        **{arm: audit[arm]['p'] for arm in ARMS[1:]})


def score(day):
    from csep.core import regions
    from csep.core.catalog_evaluations import spatial_test
    from csep.core.forecasts import CatalogForecast
    from evaluate_native_catalogs import catalog, load_bank
    def day_start(d):
        return pd.Timestamp(CONFIG['day_origin']) + pd.Timedelta(days=d)
    region = regions.create_space_magnitude_region(getattr(regions, CONFIG.get('region', 'california_relm_region'))(),
                                                   regions.magnitude_bins(*CONFIG.get('magnitude_bins', [2.5, 7.65, .1])))
    k, n = CONFIG['k'], CONFIG['catalogs_per_day']
    catalogs, counts, _ = load_bank(RUN / f'day_{day:04d}', n, region)
    a, b = counts[:k], counts[k:2 * k]
    stratum = 'sequence' if day in CONFIG['strata']['sequence']['days'] else 'weekly'
    base = dict(day=day, stratum=stratum, weekly=day in CONFIG['strata']['weekly']['days'],
                mean_events=float(counts[:2 * k].sum() / (2 * k)))
    rows = []
    for i in range(CONFIG['pseudo_observations_per_day']):
        obs = counts[2 * k + i]
        row = dict(base, kind='pseudo', index=i, events=int(obs.sum()))
        if obs.sum() > 0:
            row.update(arms(a, b, obs, [CONFIG['score_seed'], day, i])[1])
        rows.append(row)
    times = pd.to_datetime(OBS['time'], utc=True)
    observed = catalog(OBS[(times >= day_start(day)) & (times < day_start(day + 1))], -1, region)
    obs = sparse.csr_matrix(observed.spatial_counts().reshape(1, -1))
    row = dict(base, kind='real', events=int(obs.sum()))
    if obs.sum() > 0:
        native, values = arms(a, b, obs, [CONFIG['score_seed'], day, 99])
        start = day_start(day).to_pydatetime()
        forecast = CatalogForecast(catalogs=catalogs[:2 * k], n_cat=2 * k, region=region, name='etas',
                                   start_time=start, end_time=start + timedelta(days=1))
        with redirect_stdout(io.StringIO()):
            result = spatial_test(forecast, observed, verbose=False)
        p = None if result.status == 'not-valid' else float(result.quantile[1])
        if result.status != native['status'] or p != native['p']:
            raise ValueError(f'pyCSEP and re-implementation differ on real day {day}')
        row.update(values, removed=native['removed'])
    rows.append(row)
    return rows


def init(run, observations, config):
    global RUN, OBS, CONFIG
    RUN, OBS, CONFIG = run, pd.read_csv(observations), json.loads(Path(config).read_text())


def rate(rows, arm, days, draws):
    by_day = {d: [r[arm] < CONFIG['alpha'] for r in rows if r['day'] == d and r.get(arm) is not None] for d in days}
    rejected = np.array([sum(by_day[d]) for d in days])
    valid = np.array([len(by_day[d]) for d in days])
    if valid.sum() == 0:
        return dict(rejected=0, valid=0)
    boot = rejected[draws].sum(axis=1) / np.maximum(valid[draws].sum(axis=1), 1)
    return dict(rejected=int(rejected.sum()), valid=int(valid.sum()), rate=float(rejected.sum() / valid.sum()),
                day_bootstrap_95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))])


def summarize(rows):
    rng = np.random.default_rng(CONFIG['score_seed'] + 1)
    days = sorted({r['day'] for r in rows})
    means = {r['day']: r['mean_events'] for r in rows}
    cuts = np.quantile([means[d] for d in days], [1 / 3, 2 / 3])
    groups = {'all': days, 'weekly': [d for d in days if d in CONFIG['strata']['weekly']['days']],
              'sequence': [d for d in days if d in CONFIG['strata']['sequence']['days']],
              'low_activity': [d for d in days if means[d] <= cuts[0]],
              'mid_activity': [d for d in days if cuts[0] < means[d] <= cuts[1]],
              'high_activity': [d for d in days if means[d] > cuts[1]]}
    out = dict(activity_tercile_cuts=cuts.tolist())
    for kind in ['pseudo', 'real']:
        subset = [r for r in rows if r['kind'] == kind]
        out[kind] = {}
        for name, group in groups.items():
            members = set(group)
            part = [r for r in subset if r['day'] in members]
            draws = rng.integers(0, len(group), size=(2000, len(group)))
            applicable = [r for r in part if r['events'] > 0]
            cell = dict(days=len(group), observations=len(part), applicable=len(applicable),
                        native_not_valid=sum(r.get('native_status') == 'not-valid' for r in applicable),
                        native_undersampled=sum(r.get('native_status') == 'undersampled' for r in applicable),
                        median_events=float(np.median([r['events'] for r in part])) if part else None)
            cell.update({arm: rate(part, arm, group, draws) for arm in ARMS})
            out[kind][name] = cell
    real = [r for r in rows if r['kind'] == 'real' and r['events'] > 0]
    both = [r for r in real if r.get('native') is not None]
    out['real_disagreement'] = dict(
        native_valid=len(both),
        native_reject_symmetric_accept=sum(r['native'] < .05 <= r['symmetric'] for r in both),
        native_accept_symmetric_reject=sum(r['symmetric'] < .05 <= r['native'] for r in both),
        both_reject=sum(r['native'] < .05 and r['symmetric'] < .05 for r in both),
        native_invalid_symmetric_reject=sum(r.get('native') is None and r['symmetric'] < .05 for r in real))
    out['real_symmetric_p_histogram'] = np.histogram([r['symmetric'] for r in real], bins=10, range=(0, 1))[0].tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    global CONFIG
    CONFIG = json.loads(args.config.read_text())
    done = json.loads((args.run / 'completed.json').read_text()) if not args.limit else None
    days = [d for d in CONFIG['days'] if (args.run / f'day_{d:04d}' / 'completed.json').exists()]
    days = days[:args.limit] if args.limit else days
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.run, ROOT / CONFIG['observations'], args.config)) as pool:
        rows = [r for result in pool.map(score, days) for r in result]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    summary = dict(protocol=CONFIG['protocol'], registered_days=len(CONFIG['days']), scored_days=len(days),
                   failed_days=done['failed'] if done else None, real_native_checked_against_pycsep=True,
                   **summarize(rows))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
