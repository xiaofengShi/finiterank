"""Score every registered real-observation day in a complete native supplement."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from csep.core import catalog_evaluations, regions
from csep.core.forecasts import CatalogForecast

from evaluate_native_catalogs import catalog, load_bank, native_result
from run_native_daily_forecast import ROOT, day_start, sha, write
from run_native_daily_matrix import checked_bank
from wellworld.events.catalog_calibration import probability_map, randomized_rank, spatial_scores


def daily_forecast(catalogs, region, name, day):
    return CatalogForecast(catalogs=catalogs, n_cat=len(catalogs), region=region, name=name,
                           start_time=day_start(day).to_pydatetime(), end_time=day_start(day + 1).to_pydatetime())


def selected_observation(frame, day):
    times = pd.to_datetime(frame['time'], utc=True)
    return frame[(times >= day_start(day)) & (times < day_start(day + 1))]


def score_day(model, day, k, banks, counts, observed, grid):
    forecast = daily_forecast(banks['A'][:k] + banks['B'][:k], grid, model, day)
    with redirect_stdout(io.StringIO()):
        forecast.get_expected_rates(verbose=False)
    results = {label: (native_result(function, forecast, observed) if label == 'N' or observed.event_count > 0
                      else dict(applicable=False, native_called=False, reason='zero observed events'))
               for label, function in [('N', catalog_evaluations.number_test), ('S', catalog_evaluations.spatial_test),
                                       ('PL', catalog_evaluations.pseudolikelihood_test), ('M', catalog_evaluations.magnitude_test)]}
    q = probability_map(counts['A'][:k])
    scores_a, n_a = spatial_scores(counts['A'][:k], q)
    scores_b, n_b = spatial_scores(counts['B'][:k], q)
    obs = sparse.csr_matrix(observed.spatial_counts().reshape(1, -1))
    scores_o, n_o = spatial_scores(obs, q)
    rng = np.random.default_rng(np.random.SeedSequence([1702910000, int(model == 'smash'), day, k]))
    reuse = randomized_rank(scores_a[n_a > 0], scores_o[0], rng.random()) if n_o[0] else None
    independent = randomized_rank(scores_b[n_b > 0], scores_o[0], rng.random()) if n_o[0] else None
    total = np.asarray((counts['A'][:k] + counts['B'][:k]).sum(axis=0)).ravel()
    native_s = results['S']
    return dict(day_number=day, day_start_utc=day_start(day).isoformat(), k=k,
                observed_events=observed.event_count, spatial_applicable=observed.event_count > 0,
                native=results, native_s_reject=(native_s['result']['quantile'][1] < .05) if native_s.get('valid') else None,
                native_s_calibration_size=len(native_s.get('result', {}).get('test_distribution', [])),
                zero_support_observed_events=int(obs[:, total == 0].sum()),
                matched_reuse_p=reuse, independent_p=independent,
                matched_reuse_reject=reuse < .05 if reuse is not None else None,
                independent_reject=independent < .05 if independent is not None else None,
                calibration_nonempty_a=int((n_a > 0).sum()), calibration_nonempty_b=int((n_b > 0).sum()))


def summarize(rows, ks):
    summaries = []
    for k in ks:
        subset = [r for r in rows if r['k'] == k]
        for arm, key in [('native_s', 'native_s_reject'), ('matched_reuse', 'matched_reuse_reject'),
                         ('independent', 'independent_reject')]:
            applicable = [r for r in subset if r['spatial_applicable']]
            valid = [r for r in applicable if r[key] is not None]
            summaries.append(dict(k=k, arm=arm, days=len(subset), applicable=len(applicable),
                                  inapplicable=len(subset)-len(applicable), invalid=len(applicable)-len(valid),
                                  valid=len(valid), rejected=sum(r[key] for r in valid)))
    return summaries


def run(args):
    complete = json.loads((args.matrix / 'completed.json').read_text())
    registration = json.loads((args.matrix / 'registration.json').read_text())
    config, model = registration['protocol'], registration['model']
    if (args.matrix / 'failure.json').exists() or sha(args.matrix / 'registration.json') != complete['registration_sha256']:
        raise ValueError('Incomplete or changed daily matrix')
    if len(complete['tasks']) != 28 or {(t['day'], t['bank']) for t in complete['tasks']} != {
            (d, b) for d in config['days'] for b in config['banks']}:
        raise ValueError('All fourteen dates and both banks are required')
    if datetime.fromisoformat(complete['finished_utc']) >= datetime.fromisoformat(config['generation_deadline_utc']):
        raise ValueError('Daily generation exceeded its original deadline')
    deadline = datetime.fromisoformat(config['scoring_deadline_utc']).timestamp()
    if time.time() >= deadline:
        raise TimeoutError('Registered daily scoring deadline passed')
    args.output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/evaluate_native_catalogs.py',
                    ROOT / 'scripts/run_native_daily_matrix.py', ROOT / 'scripts/run_native_daily_forecast.py',
                    ROOT / 'src/wellworld/events/catalog_calibration.py', Path(catalog_evaluations.__file__),
                    args.matrix / 'completed.json', args.matrix / 'registration.json', args.observations]
    bound = {str(p): sha(p) for p in source_files}
    write(args.output / 'execution.json', dict(identity=bound, protocol=config, model=model,
          start_utc=datetime.now(timezone.utc).isoformat(), scope='All fixed dates; correlated retrospective observations; descriptive only'))
    started = time.monotonic()
    grid = regions.create_space_magnitude_region(regions.california_relm_region(), regions.magnitude_bins(2.5, 7.65, .1))
    observations = pd.read_csv(args.observations)
    task_map = {(t['day'], t['bank']): t for t in complete['tasks']}
    rows, bank_info = [], []
    try:
        for day in config['days']:
            banks, counts = {}, {}
            for bank in config['banks']:
                task = task_map[(day, bank)]
                folder = Path(task['folder'])
                if sha(folder / 'completed.json') != task['completed_sha256']:
                    raise ValueError('Daily matrix bank receipt changed')
                checked_bank(folder, config, model, day, bank, config['catalogs_per_bank'], registration['identity'])
                banks[bank], counts[bank], info = load_bank(folder, config['catalogs_per_bank'], grid)
                bank_info.append(dict(day_number=day, bank=bank, **info))
            observed = catalog(selected_observation(observations, day), -1, grid)
            for k in config['scoring_k']:
                if time.time() >= deadline:
                    raise TimeoutError('Daily scoring deadline reached')
                rows.append(score_day(model, day, k, banks, counts, observed, grid))
            write(args.output / 'progress.json', dict(completed_days=day + 1, total_days=14))
        if time.time() >= deadline or bound != {str(p): sha(p) for p in source_files}:
            raise ValueError('Daily scoring deadline or identity changed')
        write(args.output / 'daily_results.json', rows)
        write(args.output / 'summary.json', dict(model=model, cells=summarize(rows, config['scoring_k']),
              bank_info=bank_info, wall_seconds=time.monotonic()-started,
              scope='Descriptive real observations; no independent-day confidence intervals or model ranking'))
        write(args.output / 'completed.json', dict(summary_sha256=sha(args.output / 'summary.json'),
              daily_results_sha256=sha(args.output / 'daily_results.json'), finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        write(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args)
