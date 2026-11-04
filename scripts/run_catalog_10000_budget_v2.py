"""One cost-only CPU resource amendment of the 10,000-catalog diagnostic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from scipy.stats import beta

from run_catalog_calibration import dump, identity, region, run_chunk, sha, tasks as primary_tasks
from run_catalog_power_curve import tasks as power_tasks


def tasks(config, pilot=False):
    base = config['engineering_seed_base'] if pilot else config['formal_seed_base']
    count = config['pilot_panels_per_cell'] if pilot else config['panels_per_cell']
    return [dict(scenario=scenario, k=config['primary_k'], repetition=repetition,
                 seed=int(np.random.SeedSequence([base, index, config['primary_k'], repetition])
                          .generate_state(1, dtype=np.uint64)[0]))
            for index, scenario in enumerate(config['scenarios']) for repetition in range(count)]


def bound(config_path, primary_path, power_path):
    grid = np.asarray(region().midpoints(), dtype='<f8')
    return dict(core=identity(config_path), budget_script_sha256=sha(__file__),
                power_seed_helper_sha256=sha(Path(__file__).with_name('run_catalog_power_curve.py')),
                primary_config_sha256=sha(primary_path), power_config_sha256=sha(power_path),
                region_cells=len(grid), region_sha256=__import__('hashlib').sha256(grid.tobytes()).hexdigest())


def check_seeds(config, primary, power):
    current = [t['seed'] for t in tasks(config) + tasks(config, True)]
    earlier = {t['seed'] for t in primary_tasks(primary)}
    for index in range(len(config['scenarios'])):
        earlier.add(int(np.random.SeedSequence([config['superseded_engineering_seed_base'], index, config['primary_k'], 0])
                        .generate_state(1, dtype=np.uint64)[0]))
    earlier.update(t['seed'] for t in power_tasks(power) + power_tasks(power, True))
    for index, scenario in enumerate(primary['scenarios']):
        ks = [primary['primary_k']] + (primary['sensitivity_k'] if scenario['kind'] == 'null' else [])
        for k in ks:
            earlier.add(int(np.random.SeedSequence([primary['engineering_seed_base'], index, k])
                            .generate_state(1, dtype=np.uint64)[0]))
    if len(current) != len(set(current)) or set(current) & earlier:
        raise ValueError('Budget diagnostic seeds collide internally or with prior formal/pilot seeds')
    return dict(current_formal_and_pilot_seeds=len(current), prior_seeds_checked=len(earlier), disjoint=True)


def summarize(rows, config):
    cells = []
    for scenario in config['scenarios']:
        group = [r for r in rows if r['scenario_id'] == scenario['id']]
        for arm in ['native', 'matched_reuse', 'independent']:
            values = [r['native']['p'] if arm == 'native' else r[arm + '_p'] for r in group]
            valid = [p for p in values if p is not None]
            n, rejected = len(valid), sum(p < config['alpha'] for p in valid)
            interval = ([float(beta.ppf(.025, rejected, n-rejected+1)) if rejected else 0.,
                         float(beta.ppf(.975, rejected+1, n-rejected)) if rejected < n else 1.] if n else None)
            cells.append(dict(scenario=scenario['id'], k=config['primary_k'], arm=arm, total=len(group),
                              valid=n, invalid=len(group)-n, rejected=rejected,
                              rejection_rate_valid=rejected/n if n else None,
                              pointwise_descriptive_95_interval=interval,
                              all_panel_rejection_bounds=[rejected/len(group), (rejected+len(group)-n)/len(group)]))
    return cells


def run(args, config):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = min(started + config['maximum_wall_seconds'],
                   datetime.fromisoformat(config['compute_deadline_utc']).timestamp())
    frozen = bound(args.config, args.primary_config, args.power_config)
    if frozen['core']['environment']['pycsep'] != config['pycsep_version']:
        raise ValueError('Budget diagnostic requires the registered native pyCSEP version')
    seed_receipt = check_seeds(config, json.loads(args.primary_config.read_text()),
                               json.loads(args.power_config.read_text()))
    formal, pilots = tasks(config), tasks(config, True)
    dump(args.output / 'execution.json', dict(protocol=config, identity=frozen, seed_check=seed_receipt,
         started_utc=datetime.now(timezone.utc).isoformat(), deadline_epoch=deadline))
    rows, cpu = [], {}
    try:
        pilot_started = time.time()
        pilot_deadline = min(deadline, pilot_started + config['maximum_qualification_wall_seconds'])
        with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(run_chunk, [([t], pilot_deadline, config['pseudocount_total_events']) for t in pilots]))
        pilot_rows = [r for result in results for r in result['rows']]
        projected = (sum(r['wall_seconds'] for r in pilot_rows) / config['pilot_panels_per_cell'] * config['panels_per_cell']
                     / config['workers'] * config['cost_projection_multiplier'])
        passed = time.time() < pilot_deadline and projected <= deadline-time.time()
        dump(args.output / 'qualification.json', dict(passed=passed, pilot_wall_seconds=time.time()-pilot_started,
             projected_formal_seconds=projected, remaining_seconds=deadline-time.time(),
             pilot_worker_cpu_seconds=sum(max(r['process_cpu_seconds'] for r in results if r['pid'] == pid)
                                          for pid in {r['pid'] for r in results}),
             distinct_pilot_workers=len({r['pid'] for r in results}),
             pilot_panels=pilot_rows))
        if not passed:
            raise ValueError('Full 4,000-panel budget diagnostic does not fit the frozen cost limit')
        payloads = [(formal[i:i+16], deadline, config['pseudocount_total_events']) for i in range(0, len(formal), 16)]
        with (args.output / 'panels.jsonl').open('x') as stream:
            with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
                for result in pool.map(run_chunk, payloads):
                    cpu[result['pid']] = result['process_cpu_seconds']
                    for row in result['rows']:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    rows.extend(result['rows'])
                    dump(args.output / 'progress.json', dict(completed=len(rows), total=len(formal)))
        if len(rows) != len(formal) or time.time() >= deadline or frozen != bound(args.config, args.primary_config, args.power_config):
            raise ValueError('Budget matrix completeness, deadline or identity failed')
        dump(args.output / 'summary.json', dict(cells=summarize(rows, config), total_panels=len(rows),
             wall_seconds=time.time()-started, worker_cpu_seconds=sum(cpu.values()),
             panels_sha256=sha(args.output / 'panels.jsonl'),
             scope=config['claim_scope']))
        dump(args.output / 'completed.json', dict(summary_sha256=sha(args.output / 'summary.json'),
             execution_sha256=sha(args.output / 'execution.json'), qualification_sha256=sha(args.output / 'qualification.json'),
             finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        dump(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error), completed=len(rows)))
        raise


def verify(args, config):
    execution = json.loads((args.input / 'execution.json').read_text())
    completion = json.loads((args.input / 'completed.json').read_text())
    summary = json.loads((args.input / 'summary.json').read_text())
    if (args.input / 'failure.json').exists() or execution['protocol'] != config:
        raise ValueError('Budget run failed or changed protocol')
    for name in ['summary', 'execution', 'qualification']:
        if sha(args.input / (name + '.json')) != completion[name + '_sha256']:
            raise ValueError('Budget artifact hash mismatch: ' + name)
    if execution['identity'] != bound(args.config, args.primary_config, args.power_config):
        raise ValueError('Budget implementation identity mismatch')
    if datetime.fromisoformat(completion['finished_utc']).timestamp() >= execution['deadline_epoch']:
        raise ValueError('Budget result exceeded deadline')
    check_seeds(config, json.loads(args.primary_config.read_text()), json.loads(args.power_config.read_text()))
    rows = [json.loads(line) for line in (args.input / 'panels.jsonl').read_text().splitlines()]
    if sha(args.input / 'panels.jsonl') != summary['panels_sha256'] or len(rows) != len(tasks(config)):
        raise ValueError('Budget panel matrix hash or size mismatch')
    for task, row in zip(tasks(config), rows, strict=True):
        if any(row[key] != task[key] for key in ['seed', 'k', 'repetition']) or row['scenario_id'] != task['scenario']['id'] or row['observed_events'] < 1:
            raise ValueError('Budget panel assignment mismatch')
    if summary['total_panels'] != len(rows) or summary['cells'] != summarize(rows, config):
        raise ValueError('Budget aggregates differ from raw panels')
    with args.output.open('x') as stream:
        json.dump(dict(verified_utc=datetime.now(timezone.utc).isoformat(), panels=len(rows),
                       all_aggregates_match=True, disjoint_prior_and_engineering_seeds=True,
                       completed_sha256=sha(args.input / 'completed.json'), summary_sha256=completion['summary_sha256']), stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run', 'verify'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--primary-config', type=Path, required=True)
    parser.add_argument('--power-config', type=Path, required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    (run if args.mode == 'run' else verify)(args, config)
