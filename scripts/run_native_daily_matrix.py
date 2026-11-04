"""Qualify and execute a fixed daily supplement on four explicitly assigned workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from run_native_daily_forecast import ROOT, day_start, sha, verify, write

RUNNER = ROOT / 'scripts/run_native_daily_forecast.py'


def seed(config, model, day, bank):
    return config['seed_base'][model] + 100 * day + {'pilot': 0, 'A': 10, 'B': 11}[bank]


def identity(config, runtime):
    return dict(config_sha256=sha(config), runtime_sha256=verify(runtime),
                code={str(p.relative_to(ROOT)): sha(p) for p in [RUNNER, Path(__file__)]})


def checked_bank(folder, config, model, day, bank, count, bound):
    execution = json.loads((folder / 'execution.json').read_text())
    done = json.loads((folder / 'completed.json').read_text())
    history = json.loads((folder / 'history_audit.json').read_text())
    if (folder / 'failure.json').exists() or done['catalogs'] != count:
        raise ValueError('Incomplete daily bank')
    expected = dict(model=model, day_number=day, seed=seed(config, model, day, bank), catalogs=count,
                    runtime_sha256=bound['runtime_sha256'], runner_sha256=bound['code'][str(RUNNER.relative_to(ROOT))],
                    day_start_utc=day_start(day).isoformat(), duration_hours=24)
    if any(execution[k] != v for k, v in expected.items()):
        raise ValueError('Daily bank execution identity mismatch')
    for filename, key in [('catalogs.csv', 'catalog_sha256'), ('catalog_manifest.json', 'manifest_sha256'),
                          ('history_audit.json', 'history_sha256')]:
        if sha(folder / filename) != done[key]:
            raise ValueError('Daily bank artifact mismatch: ' + filename)
    if (history['forecast_start'] != expected['day_start_utc']
            or history['forecast_end'] != day_start(day + 1).isoformat()
            or datetime.fromisoformat(history['maximum_time']) >= day_start(day).to_pydatetime()):
        raise ValueError('Daily history cutoff mismatch')
    return done


def worker(args):
    config = json.loads(args.config.read_text())
    registration = json.loads((args.output / 'registration.json').read_text())
    bound = registration['identity']
    if identity(args.config, args.runtime) != bound:
        raise ValueError('Daily frozen source identity changed')
    worker_root = args.output / args.phase / f'worker_{args.worker}'
    worker_root.mkdir(parents=True, exist_ok=False)
    days = [d for d in config['days'] if d % config['workers'] == args.worker]
    tasks = [(d, 'pilot', config['pilot_catalogs'], False) for d in days] if args.phase == 'qualification' else [
        (d, b, config['catalogs_per_bank'], False) for d in days for b in config['banks']]
    if args.phase == 'qualification':
        tasks.insert(1, (days[0], 'pilot', config['pilot_catalogs'], True))
    receipts = []
    try:
        for day, bank, count, replay in tasks:
            name = f'day_{day:02d}_{bank}' + ('_replay' if replay else '')
            folder = worker_root / name
            write(worker_root / 'progress.json', dict(active=name, completed=len(receipts), total=len(tasks)))
            remaining = min(config['maximum_single_forecast_seconds'], args.deadline - time.time())
            if remaining <= 0:
                raise TimeoutError('Daily worker deadline reached')
            command = [sys.executable, str(RUNNER), '--model', args.model, '--runtime', str(args.runtime),
                       '--output', str(folder), '--day', str(day), '--seed', str(seed(config, args.model, day, bank)),
                       '--catalogs', str(count)]
            if args.torch_site:
                command += ['--torch-site', str(args.torch_site)]
            with (worker_root / (name + '.log')).open('x') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining)
            done = checked_bank(folder, config, args.model, day, bank, count, bound)
            receipts.append(dict(day=day, bank=bank, replay=replay, folder=str(folder),
                                 completed_sha256=sha(folder / 'completed.json'), seconds=done['wall_seconds']))
            if args.model == 'smash':
                gpu = json.loads((folder / 'gpu_environment.json').read_text())
                expected_gpu = registration['workers'][args.worker]['gpu'].removeprefix('GPU-')
                if gpu['device_uuid'].removeprefix('GPU-') != expected_gpu:
                    raise ValueError('Daily GPU identity mismatch')
        if time.time() >= args.deadline or identity(args.config, args.runtime) != bound:
            raise ValueError('Daily worker deadline or source changed')
        write(worker_root / 'completed.json', dict(tasks=receipts, finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        write(worker_root / 'failure.json', dict(type=type(error).__name__, message=str(error)))
        raise


def run_phase(args, config, endpoints, phase, deadline):
    processes = []
    def launch(index):
        endpoint = endpoints[index]
        command = [sys.executable, str(Path(__file__).resolve()), 'worker', '--config', str(args.config),
                   '--runtime', str(args.runtime), '--output', str(args.output), '--model', args.model,
                   '--phase', phase, '--worker', str(index), '--deadline', str(deadline)]
        if args.torch_site:
            command += ['--torch-site', str(args.torch_site)]
        # timeout owns the worker and all of its descendants on the execution host.
        seconds = max(1, int(deadline - time.time()))
        command = ['timeout', '--signal=INT', '--kill-after=10s', str(seconds), *command]
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        if args.model == 'smash':
            env['CUDA_VISIBLE_DEVICES'] = endpoint['gpu']
        if endpoint['host'] != 'local':
            assignments = ['OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1']
            if args.model == 'smash':
                assignments += ['CUDA_VISIBLE_DEVICES=' + endpoint['gpu']]
            remote = shlex.join(['env', *assignments, *command])
            command = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                       '-o', 'ConnectTimeout=15', endpoint['host'], remote]
        with (args.output / f'{phase}_worker_{index}.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            processes.append(process)
            try:
                code = process.wait(timeout=max(1, deadline - time.time()) + 20)
                if code:
                    raise RuntimeError(f'{phase} worker {index} exited {code}')
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
        return json.loads((args.output / phase / f'worker_{index}' / 'completed.json').read_text())
    with ThreadPoolExecutor(max_workers=config['workers']) as pool:
        futures = [pool.submit(launch, i) for i in range(config['workers'])]
        return [future.result() for future in futures]


def run(args):
    config = json.loads(args.config.read_text())
    endpoints = json.loads(args.workers.read_text())
    if len(endpoints) != config['workers']:
        raise ValueError('Exactly four fixed workers required')
    if args.model == 'smash' and len({e['gpu'] for e in endpoints}) != 4:
        raise ValueError('Four distinct qualified GPU assignments required')
    seeds = [seed(config, m, d, b) for m in config['models'] for d in config['days'] for b in ['pilot', 'A', 'B']]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Non-replay daily seed collision')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    absolute = datetime.fromisoformat(config['generation_deadline_utc']).timestamp()
    bound = identity(args.config, args.runtime)
    write(args.output / 'registration.json', dict(protocol=config, model=args.model, workers=endpoints, identity=bound,
          start_utc=datetime.now(timezone.utc).isoformat(),
          policy='All dates and both banks required; no effect-based selection; qualification costs excluded from formal cap but reported'))
    try:
        qualified = run_phase(args, config, endpoints, 'qualification', min(started + config['maximum_qualification_seconds'], absolute))
        projections = []
        for result in qualified:
            tasks = result['tasks']
            replay = next(t for t in tasks if t['replay'])
            original = next(t for t in tasks if t['day'] == replay['day'] and not t['replay'])
            original_done = json.loads((Path(original['folder']) / 'completed.json').read_text())
            replay_done = json.loads((Path(replay['folder']) / 'completed.json').read_text())
            if any(original_done[k] != replay_done[k] for k in ['raw_sha256', 'catalog_sha256', 'manifest_sha256', 'history_sha256']):
                raise ValueError('Daily same-seed replay failed')
            projections.append(sum(t['seconds'] for t in tasks if not t['replay']) * 4 * config['cost_projection_multiplier'])
        remaining = min(config['maximum_formal_seconds'], absolute - time.time())
        passed = max(projections) <= remaining and time.time() - started <= config['maximum_qualification_seconds']
        write(args.output / 'qualification.json', dict(passed=passed, projected_worker_seconds=projections,
              available_seconds=remaining, qualification_wall_seconds=time.time() - started,
              pilot_tasks=sum(len(r['tasks']) for r in qualified), identity=bound))
        if not passed:
            raise ValueError('Daily qualification cost gate failed')
        formal_started = time.time()
        results = run_phase(args, config, endpoints, 'formal', min(formal_started + config['maximum_formal_seconds'], absolute))
        tasks = [task for result in results for task in result['tasks']]
        if {(t['day'], t['bank']) for t in tasks} != {(d, b) for d in config['days'] for b in config['banks']}:
            raise ValueError('Daily formal set incomplete')
        if time.time() >= absolute or identity(args.config, args.runtime) != bound:
            raise ValueError('Daily source or deadline changed')
        write(args.output / 'completed.json', dict(model=args.model, tasks=tasks, catalogs=28*256,
              qualification_wall_seconds=formal_started-started, formal_wall_seconds=time.time()-formal_started,
              finished_utc=datetime.now(timezone.utc).isoformat(), registration_sha256=sha(args.output / 'registration.json')))
    except BaseException as error:
        write(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'worker'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['etas', 'smash'], required=True)
    parser.add_argument('--workers', type=Path)
    parser.add_argument('--torch-site', type=Path)
    parser.add_argument('--phase', choices=['qualification', 'formal'])
    parser.add_argument('--worker', type=int)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    for name in ['config', 'runtime', 'output', 'workers', 'torch_site']:
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    (run if args.command == 'run' else worker)(args)
