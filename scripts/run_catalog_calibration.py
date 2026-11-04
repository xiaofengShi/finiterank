"""Qualify and execute the registered native catalog-CSEP calibration matrix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import panel

REGION = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def identity(config_path):
    import csep.core.catalog_evaluations
    import csep.utils.calc
    import csep.utils.stats
    return dict(config_sha256=sha(config_path), code={str(p.relative_to(ROOT)): sha(p) for p in
                [Path(__file__).resolve(), ROOT / 'src/wellworld/events/catalog_calibration.py']},
                native_source={m.__name__: sha(m.__file__) for m in
                               [csep.core.catalog_evaluations, csep.utils.calc, csep.utils.stats]},
                environment={name: importlib.metadata.version(name)
                             for name in ['numpy', 'scipy', 'pandas', 'pycsep']})


def region():
    global REGION
    if REGION is None:
        from csep.core import regions
        REGION = regions.create_space_magnitude_region(regions.california_relm_region(), np.array([2.5]))
    return REGION


def tasks(config):
    result = []
    for index, scenario in enumerate(config['scenarios']):
        settings = [(config['primary_k'], config['primary_null_panels_per_scenario'])]
        if scenario['kind'] == 'null':
            settings += [(k, config['sensitivity_panels_per_scenario']) for k in config['sensitivity_k']]
        else:
            settings = [(config['primary_k'], config['alternative_panels_per_scenario'])]
        for k, count in settings:
            for repetition in range(count):
                seed = int(np.random.SeedSequence([config['formal_seed_base'], index, k, repetition]).generate_state(1, dtype=np.uint64)[0])
                result.append(dict(scenario=scenario, k=k, repetition=repetition, seed=seed))
    return result


def run_chunk(payload):
    chunk, deadline, pseudocount = payload
    rows = []
    for task in chunk:
        if time.time() >= deadline:
            raise TimeoutError('Frozen calibration compute deadline reached')
        started = time.monotonic()
        value = panel(region(), task['scenario'], task['k'], task['seed'], pseudocount)
        if time.time() >= deadline:
            raise TimeoutError('Native panel exceeded the frozen calibration compute deadline')
        value.update(scenario_id=task['scenario']['id'], repetition=task['repetition'],
                     wall_seconds=time.monotonic() - started)
        rows.append(value)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(rows=rows, pid=os.getpid(), process_cpu_seconds=usage.ru_utime + usage.ru_stime)


def qualify(config, config_path, output):
    bound = identity(config_path)
    if bound['environment']['pycsep'] != config['pycsep_version']:
        raise ValueError('Native pyCSEP version differs from registered design')
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / 'region_midpoints.npy', region().midpoints(), allow_pickle=False)
    design_tasks = tasks(config)
    counts = {}
    for task in design_tasks:
        key = (task['scenario']['id'], task['k'])
        counts[key] = counts.get(key, 0) + 1
    rows = []
    deadline = time.time() + config['maximum_qualification_wall_seconds']
    for index, scenario in enumerate(config['scenarios']):
        for k in sorted({task['k'] for task in design_tasks if task['scenario']['id'] == scenario['id']}):
            seed = int(np.random.SeedSequence([config['engineering_seed_base'], index, k]).generate_state(1, dtype=np.uint64)[0])
            task = dict(scenario=scenario, k=k, repetition=0, seed=seed)
            rows += run_chunk(([task], deadline, config['pseudocount_total_events']))['rows']
    projected = sum(row['wall_seconds'] * counts[row['scenario_id'], row['k']] for row in rows)
    projected *= config['cost_projection_multiplier'] / config['workers']
    available = min(config['maximum_formal_wall_seconds'],
                    datetime.fromisoformat(config['formal_compute_deadline_utc']).timestamp() - time.time())
    result = dict(identity=bound, created_utc=datetime.now(timezone.utc).isoformat(),
                  formal_panels=len(design_tasks), qualification_panels=len(rows),
                  projected_formal_wall_seconds=projected, available_wall_seconds=available,
                  region_cells=len(region().midpoints()),
                  region_sha256=sha(output / 'region_midpoints.npy'),
                  passed=projected <= available,
                  scope='engineering runtime and actual native calls; no inferential aggregate from pilot')
    dump(output / 'qualification_panels.json', rows)
    dump(output / 'qualification.json', result)
    print(json.dumps(result))
    if not result['passed']:
        raise RuntimeError('Registered calibration matrix exceeds the available compute budget')


def summarize(rows, config):
    cells = []
    gate = config['primary_calibration_gate']
    family_error = (1 - gate['simultaneous_confidence']) / gate['family_size']
    power_error = 1 - config['power_gate']['one_sided_confidence']
    for scenario in config['scenarios']:
        for k in sorted({row['k'] for row in rows if row['scenario_id'] == scenario['id']}):
            group = [r for r in rows if r['scenario_id'] == scenario['id'] and r['k'] == k]
            for arm, values in [('native_2k', [r['native']['p'] for r in group]),
                                ('matched_smoothed_reuse_k', [r['matched_reuse_p'] for r in group]),
                                ('independent_smoothed_k_plus_k', [r['independent_p'] for r in group])]:
                valid = [v for v in values if v is not None]
                rejected = sum(v < config['alpha'] for v in valid)
                total, available = len(group), len(valid)
                is_primary = scenario['kind'] == 'null' and k == config['primary_k'] and arm == 'independent_smoothed_k_plus_k'
                upper = float(beta.ppf(1 - family_error, rejected + 1, total - rejected)) if rejected < total else 1.
                lower = float(beta.ppf(power_error, rejected, total - rejected + 1)) if rejected else 0.
                calibration_sizes = ([r['native']['calibration_nonempty'] for r in group] if arm == 'native_2k'
                                     else [r['m_a' if arm == 'matched_smoothed_reuse_k' else 'm_b'] for r in group])
                cells.append(dict(scenario=scenario['id'], kind=scenario['kind'], k=k, arm=arm,
                                  total=total, valid=available, rejected=rejected, abstained=total - available,
                                  conditional_rejection_rate=rejected / available if available else None,
                                  all_panel_rejection_bounds=[rejected / total, (rejected + total - available) / total],
                                  primary_family_member=is_primary,
                                  simultaneous_one_sided_95_upper=upper if available == total and is_primary else None,
                                  one_sided_95_lower=lower if available == total else None,
                                  native_undersampled=sum(r['native']['status'] == 'undersampled' for r in group),
                                  native_removed_events=sum(r['native']['removed_observation_events'] for r in group),
                                  original_observed_events=sum(r['observed_events'] for r in group),
                                  min_calibration_nonempty=min(calibration_sizes)))
    primary = [c for c in cells if c['kind'] == 'null' and c['k'] == config['primary_k'] and c['arm'] == 'independent_smoothed_k_plus_k']
    power = next(c for c in cells if c['scenario'] == config['power_gate']['scenario'] and c['arm'] == 'independent_smoothed_k_plus_k')
    calibration_ok = len(primary) == gate['family_size'] and all(
        c['abstained'] == gate['required_invalid_panels'] and
        c['simultaneous_one_sided_95_upper'] <= gate['maximum_rejection_probability_upper_bound'] for c in primary)
    power_ok = power['abstained'] == 0 and power['one_sided_95_lower'] > config['power_gate']['minimum_rejection_probability_lower_bound']
    count_rows = [r for r in rows if r['kind'] == 'count_shift']
    number_rejected = sum(min(r['native']['number_quantile']) < config['alpha'] / 2 for r in count_rows)
    return dict(cells=cells, calibration_gate_passed=calibration_ok, spatial_power_gate_passed=power_ok,
                native_number_count_shift=dict(total=len(count_rows), rejected=number_rejected,
                                                rule='min(two native tail quantiles) < alpha/2'),
                alpha=config['alpha'], claim_scope=config['claim_scope'])


def run(config, config_path, output, qualification):
    receipt = json.loads(qualification.read_text())
    if not receipt['passed'] or receipt['identity'] != identity(config_path):
        raise ValueError('Qualification or implementation identity mismatch')
    work = tasks(config)
    deadline = min(time.time() + config['maximum_formal_wall_seconds'],
                   datetime.fromisoformat(config['formal_compute_deadline_utc']).timestamp())
    if time.time() + receipt['projected_formal_wall_seconds'] > deadline:
        raise ValueError('Remaining wall time is below qualified projection')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    dump(output / 'execution.json', dict(protocol=config, identity=receipt['identity'], qualification_sha256=sha(qualification),
                                       total=len(work), deadline_epoch=deadline, started_utc=datetime.now(timezone.utc).isoformat()))
    chunks = [(work[i:i + 16], deadline, config['pseudocount_total_events']) for i in range(0, len(work), 16)]
    rows, cpu = [], {}
    try:
        with (output / 'panels.jsonl').open('x') as stream, ProcessPoolExecutor(max_workers=config['workers']) as pool:
            for chunk in pool.map(run_chunk, chunks, chunksize=1):
                for row in chunk['rows']:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                rows.extend(chunk['rows'])
                cpu[chunk['pid']] = chunk['process_cpu_seconds']
                dump(output / 'progress.json', dict(completed=len(rows), total=len(work), state='running',
                                                  updated_utc=datetime.now(timezone.utc).isoformat()))
        if receipt['identity'] != identity(config_path):
            raise ValueError('Implementation changed during execution')
        if len(rows) != len(work):
            raise ValueError('Incomplete matrix')
        if time.time() >= deadline:
            raise TimeoutError('Frozen calibration compute deadline reached before completion')
        summary = summarize(rows, config)
        summary.update(total_panels=len(rows), actual_wall_seconds=time.monotonic() - started,
                       worker_cpu_seconds=sum(cpu.values()), panels_sha256=sha(output / 'panels.jsonl'))
        dump(output / 'summary.json', summary)
        dump(output / 'completed.json', dict(total=len(rows), summary_sha256=sha(output / 'summary.json'),
                                            finished_utc=datetime.now(timezone.utc).isoformat()))
        dump(output / 'progress.json', dict(completed=len(rows), total=len(work), state='complete'))
        print(json.dumps({k: v for k, v in summary.items() if k != 'cells'}))
    except Exception as error:
        dump(output / 'failure.json', dict(error_type=type(error).__name__, error=str(error), completed=len(rows)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['qualify', 'run'])
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/csep_calibration_round18_v1.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qualification', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.mode == 'qualify':
        qualify(config, args.config, args.output)
    else:
        if args.qualification is None:
            parser.error('run requires --qualification')
        run(config, args.config, args.output, args.qualification)
