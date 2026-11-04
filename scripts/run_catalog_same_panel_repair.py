"""Qualify and execute the same-panel comparison of native, tie-variant, reuse and repair arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.stats import beta, binomtest

from run_catalog_calibration import dump, identity, region, sha
from check_native_reimplementation import native_reimplementation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import draw_counts, native_spatial, scenario_probabilities  # noqa: E402
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402

ARMS = ['native', 'native_strict', 'native_midrank', 'reuse_pooled', 'reuse_a', 'independent', 'symmetric']
PRIOR_RUNS = ['catalog_calibration_formal_20261027_v2', 'catalog_10000_budget_20261027_v2',
              'catalog_power_curve_20261027_v1']


def scenarios(config):
    return config['null_scenarios'] + config['alternative_scenarios']


def tasks(config, pilot=False):
    result = []
    for index, scenario in enumerate(scenarios(config)):
        if pilot and scenario['kind'] != 'null':
            continue
        count = (config['pilot_panels_per_cell'] if pilot else
                 config['null_panels_per_cell'] if scenario['kind'] == 'null' else config['alternative_panels_per_cell'])
        base = config['engineering_seed_base'] if pilot else config['formal_seed_base']
        for k in config['budgets_k']:
            for repetition in range(count):
                seed = int(np.random.SeedSequence([base, index, k, repetition]).generate_state(1, dtype=np.uint64)[0])
                result.append(dict(scenario=scenario, k=k, repetition=repetition, seed=seed))
    return result


def check_seeds(config):
    current = [t['seed'] for t in tasks(config) + tasks(config, True)]
    earlier = set()
    for run in PRIOR_RUNS:
        for line in (ROOT / 'results/runs' / run / 'panels.jsonl').read_text().splitlines():
            earlier.add(json.loads(line)['seed'])
    if len(current) != len(set(current)) or set(current) & earlier:
        raise ValueError('Same-panel seeds collide internally or with prior formal panels')
    return dict(current_formal_and_pilot_seeds=len(current), prior_formal_seeds_checked=len(earlier), disjoint=True)


def panel(scenario, k, seed, pseudocount):
    grid = region()
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7)]
    probabilities = scenario_probabilities(grid, scenario['spatial'])
    a = draw_counts(streams[0], k, scenario['rate'], probabilities)
    b = draw_counts(streams[1], k, scenario['rate'], probabilities)
    obs_probabilities = (scenario_probabilities(grid, 'hotspot', scenario['observed_hotspot_mass'])
                         if scenario['kind'] == 'spatial_shift' else probabilities)
    obs_rate = scenario.get('observed_rate', scenario['rate'])
    observation = draw_counts(streams[2], 1, obs_rate, obs_probabilities)
    while observation.sum() == 0:
        observation = draw_counts(streams[2], 1, obs_rate, obs_probabilities)
    pooled = sparse.vstack([a, b], format='csr')
    started = time.monotonic()
    native = native_spatial(pooled, observation, grid, streams[3],
                            include_number=scenario['kind'] == 'count_shift')
    native_seconds = time.monotonic() - started
    mine = native_reimplementation(pooled, observation)
    if (mine['status'] != native['status'] or mine['p'] != native['p'] or mine['m'] != native['calibration_nonempty']
            or mine['removed'] != native['removed_observation_events']):
        raise ValueError(f'Native re-implementation differs from pyCSEP on seed {seed}')
    started = time.monotonic()
    audit = spatial_ensemble_audit(a, b, observation, streams[4].random(4), pseudocount)
    repair_seconds = time.monotonic() - started
    valid = mine['p'] is not None
    p = dict(native=native['p'],
             native_strict=mine['below'] / mine['m'] if valid else None,
             native_midrank=(mine['below'] + .5 * mine['ties']) / mine['m'] if valid else None,
             reuse_pooled=audit['reuse_pooled']['p'], reuse_a=audit['reuse']['p'],
             independent=audit['independent']['p'], symmetric=audit['symmetric']['p'])
    return dict(seed=int(seed), k=int(k), kind=scenario['kind'], observed_events=int(observation.sum()),
                native=native, native_below=mine['below'], native_ties=mine['ties'], p=p,
                calibration_n={arm: audit[arm]['calibration_n']
                               for arm in ['reuse_pooled', 'reuse', 'independent', 'symmetric']},
                native_seconds=native_seconds, repair_seconds=repair_seconds)


def run_chunk(payload):
    chunk, deadline, pseudocount = payload
    import os
    import resource
    rows = []
    for task in chunk:
        if time.time() >= deadline:
            raise TimeoutError('Frozen same-panel compute deadline reached')
        started = time.monotonic()
        value = panel(task['scenario'], task['k'], task['seed'], pseudocount)
        value.update(scenario_id=task['scenario']['id'], repetition=task['repetition'],
                     wall_seconds=time.monotonic() - started)
        rows.append(value)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(rows=rows, pid=os.getpid(), process_cpu_seconds=usage.ru_utime + usage.ru_stime)


def bound(config_path):
    grid = np.asarray(region().midpoints(), dtype='<f8')
    core = identity(config_path)
    core['code'].update({str(p.relative_to(ROOT)): sha(p) for p in
                         [Path(__file__).resolve(), ROOT / 'scripts/check_native_reimplementation.py',
                          ROOT / 'src/wellworld/events/ensemble_audit.py']})
    return dict(core=core, region_cells=len(grid),
                region_sha256=__import__('hashlib').sha256(grid.tobytes()).hexdigest())


def cost_proxy(scenario, config):
    # Alternatives cost like the null with the same spatial law and forecast rate.
    if scenario['kind'] == 'null':
        return scenario['id']
    return next(s['id'] for s in config['null_scenarios']
                if s['spatial'] == scenario['spatial'] and s['rate'] == scenario['rate'])


def qualify(args, config):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    frozen = bound(args.config)
    if frozen['core']['environment']['pycsep'] != config['pycsep_version']:
        raise ValueError('Same-panel run requires the registered native pyCSEP version')
    seed_receipt = check_seeds(config)
    deadline = started + config['maximum_qualification_wall_seconds']
    pilots = tasks(config, True)
    with ProcessPoolExecutor(max_workers=config['qualification_workers'],
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(run_chunk, [([t], deadline, config['pseudocount_total_events']) for t in pilots]))
    rows = [r for result in results for r in result['rows']]
    mean_seconds = {}
    for row in rows:
        mean_seconds.setdefault((row['scenario_id'], row['k']), []).append(row['wall_seconds'])
    mean_seconds = {key: float(np.mean(values)) for key, values in mean_seconds.items()}
    projected = sum(mean_seconds[cost_proxy(t['scenario'], config), t['k']] for t in tasks(config))
    projected *= config['cost_projection_multiplier'] / config['workers']
    available = min(config['maximum_formal_wall_seconds'],
                    datetime.fromisoformat(config['formal_compute_deadline_utc']).timestamp() - time.time())
    result = dict(identity=frozen, seed_check=seed_receipt, created_utc=datetime.now(timezone.utc).isoformat(),
                  qualification_wall_seconds=time.time() - started, qualification_panels=len(rows),
                  within_qualification_limit=time.time() < deadline,
                  native_reimplementation_identical=len(rows),
                  mean_panel_seconds={f'{s}|k={k}': v for (s, k), v in sorted(mean_seconds.items())},
                  mean_native_seconds={f'k={k}': float(np.mean([r['native_seconds'] for r in rows if r['k'] == k]))
                                       for k in config['budgets_k']},
                  mean_repair_seconds={f'k={k}': float(np.mean([r['repair_seconds'] for r in rows if r['k'] == k]))
                                       for k in config['budgets_k']},
                  formal_panels=len(tasks(config)), projected_formal_wall_seconds=projected,
                  available_wall_seconds=available, passed=time.time() < deadline and projected <= available,
                  scope='engineering cost and correctness only; no rejection aggregate is computed from pilots')
    dump(args.output / 'qualification_panels.json', rows)
    dump(args.output / 'qualification.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ['identity']}, indent=1))
    if not result['passed']:
        raise RuntimeError('Same-panel matrix does not fit the frozen compute budget')


def summarize(rows, config):
    gate = config['calibration_gate']
    error = (1 - gate['confidence']) / gate['family_size']
    cells, gate_members = [], []
    for scenario in scenarios(config):
        for k in config['budgets_k']:
            group = [r for r in rows if r['scenario_id'] == scenario['id'] and r['k'] == k]
            for arm in ARMS:
                values = [r['p'][arm] for r in group]
                valid = [v for v in values if v is not None]
                n, rejected = len(valid), sum(v < config['alpha'] for v in valid)
                interval = ([float(beta.ppf(error / 2, rejected, n - rejected + 1)) if rejected else 0.,
                             float(beta.ppf(1 - error / 2, rejected + 1, n - rejected)) if rejected < n else 1.]
                            if n else None)
                cell = dict(scenario=scenario['id'], kind=scenario['kind'], k=k, arm=arm, total=len(group),
                            valid=n, invalid=len(group) - n, rejected=rejected,
                            rejection_rate_valid=rejected / n if n else None, bonferroni_interval=interval)
                cells.append(cell)
                if scenario['kind'] == 'null' and arm in ['independent', 'symmetric']:
                    gate_members.append(cell)
    passed = all(c['invalid'] == 0 and c['bonferroni_interval'][0] >= gate['lower']
                 and c['bonferroni_interval'][1] <= gate['upper'] for c in gate_members)
    comparisons = []
    if passed:
        for scenario in config['alternative_scenarios']:
            for k in config['budgets_k']:
                group = [r for r in rows if r['scenario_id'] == scenario['id'] and r['k'] == k]
                s = [r['p']['symmetric'] < config['alpha'] for r in group]
                i = [r['p']['independent'] < config['alpha'] for r in group]
                only_s = sum(a and not b for a, b in zip(s, i))
                only_i = sum(b and not a for a, b in zip(s, i))
                p = binomtest(only_s, only_s + only_i, .5).pvalue if only_s + only_i else 1.
                comparisons.append(dict(scenario=scenario['id'], k=k, symmetric_only=only_s,
                                        independent_only=only_i, mcnemar_p=float(p)))
        order = sorted(range(len(comparisons)), key=lambda j: comparisons[j]['mcnemar_p'])
        running = 0.
        for rank, j in enumerate(order):
            running = max(running, min(1., (len(comparisons) - rank) * comparisons[j]['mcnemar_p']))
            comparisons[j]['holm_p'] = running
    return dict(cells=cells, calibration_gate_passed=passed, paired_power=comparisons)


def run(args, config):
    args.output.mkdir(parents=True, exist_ok=False)
    qualification = json.loads((args.qualification / 'qualification.json').read_text())
    frozen = bound(args.config)
    if not qualification['passed'] or qualification['identity'] != frozen:
        raise ValueError('Formal run requires a passed qualification with the same frozen identity')
    started = time.time()
    deadline = min(started + config['maximum_formal_wall_seconds'],
                   datetime.fromisoformat(config['formal_compute_deadline_utc']).timestamp())
    formal = tasks(config)
    # Large panels first so the pool finishes evenly; rows are re-sorted before writing the summary.
    formal.sort(key=lambda t: -t['k'])
    dump(args.output / 'execution.json', dict(protocol=config, identity=frozen,
         qualification_sha256=sha(args.qualification / 'qualification.json'),
         started_utc=datetime.now(timezone.utc).isoformat(), deadline_epoch=deadline))
    rows, cpu = [], {}
    try:
        payloads = [(formal[i:i + 8], deadline, config['pseudocount_total_events']) for i in range(0, len(formal), 8)]
        with (args.output / 'panels.jsonl').open('x') as stream:
            with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
                for result in pool.map(run_chunk, payloads):
                    cpu[result['pid']] = result['process_cpu_seconds']
                    for row in result['rows']:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    rows.extend(result['rows'])
                    dump(args.output / 'progress.json', dict(completed=len(rows), total=len(formal)))
        if len(rows) != len(formal) or time.time() >= deadline or frozen != bound(args.config):
            raise ValueError('Same-panel matrix completeness, deadline or identity failed')
        dump(args.output / 'summary.json', dict(summarize(rows, config), total_panels=len(rows),
             wall_seconds=time.time() - started, worker_cpu_seconds=sum(cpu.values()),
             panels_sha256=sha(args.output / 'panels.jsonl'), scope=config['claim_scope']))
        dump(args.output / 'completed.json', dict(summary_sha256=sha(args.output / 'summary.json'),
             execution_sha256=sha(args.output / 'execution.json'), finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        dump(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error), completed=len(rows)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['qualify', 'run'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--qualification', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    (qualify if args.mode == 'qualify' else run)(args, config)
