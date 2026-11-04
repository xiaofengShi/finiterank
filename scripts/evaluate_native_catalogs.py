"""Score complete native banks with original CSEP and independent calibration."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from csep.core import catalog_evaluations, regions
from csep.core.catalogs import CSEPCatalog
from csep.core.forecasts import CatalogForecast

from run_native_forecast import ROOT, sha, write
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import probability_map, randomized_rank, spatial_scores

START = datetime(2007, 1, 1, tzinfo=timezone.utc)
END = START + timedelta(days=1)
KS = [64, 256, 1024]
ALPHA = .05


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def catalog(frame, identifier, region):
    data = np.zeros(len(frame), dtype=CSEPCatalog.dtype)
    data['id'] = np.arange(len(frame)).astype(str)
    data['origin_time'] = pd.to_datetime(frame['time'], utc=True).astype('int64').to_numpy() // 1000000
    for name in ['latitude', 'longitude', 'magnitude']:
        data[name] = frame[name].to_numpy()
    result = CSEPCatalog(data=data, catalog_id=identifier, region=region, compute_stats=False,
                         name=f'catalog_{identifier}')
    result = result.filter_spatial(region)
    return result.filter('magnitude >= 2.5')


def load_bank(folder, expected, region):
    done = json.loads((folder / 'completed.json').read_text())
    if done['catalogs'] != expected or (folder / 'failure.json').exists():
        raise ValueError('Native bank incomplete or failed')
    if sha(folder / 'catalogs.csv') != done['catalog_sha256'] or sha(folder / 'catalog_manifest.json') != done['manifest_sha256']:
        raise ValueError('Native bank artifact mismatch')
    manifest = json.loads((folder / 'catalog_manifest.json').read_text())
    if [r['catalog_id'] for r in manifest] != list(range(expected)) or not all(r['complete'] for r in manifest):
        raise ValueError('Native bank lacks an explicit complete manifest including empty catalogs')
    frame = pd.read_csv(folder / 'catalogs.csv')
    groups = {int(i): f for i, f in frame.groupby('catalog_id')}
    empty = frame.iloc[:0]
    catalogs = []
    for row in manifest:
        subset = groups.get(row['catalog_id'], empty)
        if len(subset) != row['events']:
            raise ValueError('Manifest event count mismatch')
        catalogs.append(catalog(subset, row['catalog_id'], region))
    counts = sparse.vstack([sparse.csr_matrix(c.spatial_counts().reshape(1, -1)) for c in catalogs], format='csr')
    return catalogs, counts, dict(raw_events=len(frame), retained_events=int(counts.sum()),
                                 empty_after_filters=sum(c.event_count == 0 for c in catalogs),
                                 completed_sha256=sha(folder / 'completed.json'))


def forecast(catalogs, region, name):
    return CatalogForecast(catalogs=catalogs, n_cat=len(catalogs), region=region,
                           name=name, start_time=START, end_time=END)


def native_result(function, prediction, observed):
    # Unexpected execution errors abort scoring; native abstention is a separate outcome.
    with redirect_stdout(io.StringIO()):
        result = function(prediction, observed, verbose=False)
    if result is None:
        return dict(returned_none=True, valid=False)
    detail = clean(result.to_dict())
    quantiles = np.asarray(result.quantile, dtype=float)
    valid = result.status != 'not-valid' and np.isfinite(quantiles).all() and ((quantiles >= 0) & (quantiles <= 1)).all()
    return dict(valid=bool(valid), result=detail)


def summary(values):
    valid = [v for v in values if v is not None]
    rejected = sum(v < ALPHA for v in valid)
    n, m = len(values), len(valid)
    return dict(total_applicable=n, valid=m, rejected=rejected, invalid=n - m,
                rejection_rate_valid=rejected / m if m else None,
                all_applicable_bounds=[rejected / n, (rejected + n - m) / n] if n else None)


def run(args):
    started = time.monotonic()
    deadline = min(time.time() + 10800, datetime.fromisoformat(args.deadline).timestamp())
    if time.time() >= deadline:
        raise ValueError('Scoring deadline has already passed')
    execution = json.loads((args.matrix / 'execution.json').read_text())
    complete = json.loads((args.matrix / 'completed.json').read_text())
    if complete['banks'] != ['A', 'B', 'C'] or (args.matrix / 'failure.json').exists():
        raise ValueError('Complete A/B/C matrix required for scoring')
    model = complete['model']
    expected = execution['protocol']['catalogs_per_bank']
    if expected != 1024 or execution['protocol']['day_start_utc'] != '2007-01-01T00:00:00Z':
        raise ValueError('Unexpected registered native experiment')
    region = regions.create_space_magnitude_region(regions.california_relm_region(), regions.magnitude_bins(2.5, 7.65, .1))
    banks, counts, info = {}, {}, {}
    for name in ['A', 'B', 'C']:
        if sha(args.matrix / name / 'completed.json') != complete['bank_receipts'][name]:
            raise ValueError('Matrix bank receipt mismatch')
        bank_execution = json.loads((args.matrix / name / 'execution.json').read_text())
        runners = [digest for path, digest in execution['identity']['code'].items()
                   if Path(path).name.startswith('run_native_forecast')]
        if (bank_execution['seed'] != execution['protocol']['models'][model][name]
                or bank_execution['runtime_sha256'] != execution['identity']['runtime_sha256']
                or bank_execution['model'] != model or bank_execution['catalogs'] != expected
                or bank_execution['day_start_utc'] != execution['protocol']['day_start_utc']
                or bank_execution['duration_hours'] != execution['protocol']['duration_hours']
                or runners != [bank_execution['runner_sha256']]):
            raise ValueError('Bank seed or runtime identity mismatch')
        banks[name], counts[name], info[name] = load_bank(args.matrix / name, expected, region)
    observed_frame = pd.read_csv(args.observations)
    dates = pd.to_datetime(observed_frame['time'], utc=True)
    observed_frame = observed_frame[(dates >= START) & (dates < END)]
    observed = catalog(observed_frame, -1, region)
    args.output.mkdir(parents=True, exist_ok=False)
    bound = dict(scorer_sha256=sha(__file__), calibration_module_sha256=sha(ROOT / 'src/wellworld/events/catalog_calibration.py'),
                 native_source_sha256=sha(catalog_evaluations.__file__), matrix_complete_sha256=sha(args.matrix / 'completed.json'),
                 observations_sha256=sha(args.observations))
    write(args.output / 'execution.json', dict(identity=bound, k=KS, alpha=ALPHA, model=model, bank_info=info,
          observed_events=observed.event_count, deadline_epoch=deadline,
          scope='single fixed day; shared-bank conditional pseudo-observation diagnostic, not independent panels'))
    observed_results, cells, diagnostic = [], [], []
    try:
        for k in KS:
            native = forecast(banks['A'][:k] + banks['B'][:k], region, model)
            with redirect_stdout(io.StringIO()):
                native.get_expected_rates(verbose=False)
            scores = {label: (native_result(fn, native, observed) if label == 'N' or observed.event_count > 0
                             else dict(applicable=False, native_called=False, reason='zero observed events')) for label, fn in [
                ('N', catalog_evaluations.number_test), ('S', catalog_evaluations.spatial_test),
                ('PL', catalog_evaluations.pseudolikelihood_test), ('M', catalog_evaluations.magnitude_test)]}
            density = probability_map(counts['A'][:k])
            sa, na = spatial_scores(counts['A'][:k], density)
            sb, nb = spatial_scores(counts['B'][:k], density)
            sc, nc = spatial_scores(counts['C'], density)
            obs_counts = sparse.csr_matrix(observed.spatial_counts().reshape(1, -1))
            so, no = spatial_scores(obs_counts, density)
            rng = np.random.default_rng(np.random.SeedSequence([60261027, 0 if model == 'etas' else 1, k]))
            observed_results.append(dict(k=k, observed_events=observed.event_count, native=scores,
                spatial_applicable=bool(no[0] > 0),
                independent_p=randomized_rank(sb[nb > 0], so[0], rng.random()) if no[0] > 0 else None,
                matched_reuse_p=randomized_rank(sa[na > 0], so[0], rng.random()) if no[0] > 0 else None))
            pooled_totals = np.asarray((counts['A'][:k] + counts['B'][:k]).sum(axis=0)).ravel()
            native_p, reuse_p, independent_p = [], [], []
            native_sizes = []
            for index, c in enumerate(banks['C']):
                if time.time() >= deadline:
                    raise TimeoutError('Native scoring deadline reached')
                if nc[index] == 0:
                    continue
                value = native_result(catalog_evaluations.spatial_test, native, c)
                p = float(value['result']['quantile'][1]) if value['valid'] else None
                native_size = len(value.get('result', {}).get('test_distribution', []))
                native_sizes.append(native_size)
                reused = randomized_rank(sa[na > 0], sc[index], rng.random())
                split = randomized_rank(sb[nb > 0], sc[index], rng.random())
                native_p.append(p); reuse_p.append(reused); independent_p.append(split)
                diagnostic.append(dict(k=k, catalog_id=index, observed_events=int(nc[index]), native_p=p,
                    native_status=value.get('result', {}).get('status'), native_exception=value.get('exception'),
                    native_calibration_distribution_size=native_size,
                    removed_observation_events=int(counts['C'][index, pooled_totals == 0].sum()),
                    matched_reuse_p=reused, independent_p=split))
            cells.append(dict(k=k, pseudo_observations=expected, spatial_applicable=int((nc > 0).sum()),
                              m_a=int((na > 0).sum()), m_b=int((nb > 0).sum()),
                              native_calibration_distribution_sizes=sorted(set(native_sizes)),
                              spatial_inapplicable_empty=int((nc == 0).sum()), native_2k=summary(native_p),
                              matched_reuse_k=summary(reuse_p), independent_k_plus_k=summary(independent_p)))
            write(args.output / 'progress.json', dict(completed_k=k, elapsed_seconds=time.monotonic() - started))
        final_bound = dict(scorer_sha256=sha(__file__), calibration_module_sha256=sha(ROOT / 'src/wellworld/events/catalog_calibration.py'),
                           native_source_sha256=sha(catalog_evaluations.__file__), matrix_complete_sha256=sha(args.matrix / 'completed.json'),
                           observations_sha256=sha(args.observations))
        if time.time() >= deadline or bound != final_bound:
            raise ValueError('Scoring deadline or source identity changed')
        write(args.output / 'observed_results.json', observed_results)
        write(args.output / 'conditional_diagnostics.json', diagnostic)
        write(args.output / 'summary.json', dict(model=model, cells=cells, observed_events=observed.event_count,
              bank_info=info, wall_seconds=time.monotonic() - started,
              scope='conditional on realized A/B banks; no independent-binomial confidence interval or model ranking'))
        write(args.output / 'completed.json', dict(summary_sha256=sha(args.output / 'summary.json'),
              diagnostic_sha256=sha(args.output / 'conditional_diagnostics.json'), observed_sha256=sha(args.output / 'observed_results.json')))
    except Exception as error:
        write(args.output / 'failure.json', dict(error_type=type(error).__name__, error=str(error), completed_cells=len(cells)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', default='2026-10-27T00:36:00+00:00',
                        help='Registered absolute scoring deadline, including UTC offset')
    args = parser.parse_args()
    run(args)
