"""Generate the frozen long-window ETAS forecasts: one 522-catalog run per registered day.

`generate` launches one subprocess per day (`one`), which reuses the audited daily runner
without its 14-day restriction. A day that fails or times out keeps its failure record.
`resume` re-runs days without completed.json with the same registered seed, after moving the
failed attempt to failed_attempts/; it exists because the first pass hit the container memory limit.
With --shards n, n hosts on the shared filesystem split the days by registered index; a final
single-shard resume writes completed.json. --config selects another frozen protocol (the second
region); its `one_command` and `seed_base` replace this script's `one` and 261030300.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/long_window_etas_20261030.json'


def one(args):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import run_native_daily_forecast as daily
    daily.run(argparse.Namespace(model='etas', runtime=ROOT / args.runtime, output=args.output, day=args.day,
                                 seed=args.seed, catalogs=args.catalogs, torch_site=None))


def generate(args):
    config = json.loads(args.config.read_text())
    if args.mode == 'resume':
        if (args.output / 'config.json').read_text() != args.config.read_text():
            raise ValueError('Frozen config changed since the first pass')
        days = [d for i, d in enumerate(config['days'])
                if i % args.shards == args.shard and not (args.output / f'day_{d:04d}/completed.json').exists()]
        attempts = args.output / 'failed_attempts'
        attempts.mkdir(exist_ok=True)
        for day in days:
            folder = args.output / f'day_{day:04d}'
            if folder.exists():
                folder.rename(attempts / f'{folder.name}_{len(list(attempts.glob(folder.name + "_*"))) + 1}')
        if args.shards == 1 and (args.output / 'completed.json').exists():
            (args.output / 'completed.json').rename(args.output / f'completed_pass{len(list(args.output.glob("completed_pass*"))) + 1}.json')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(args.config.read_text())
        days = config['days'][:args.limit] if args.limit else config['days']

    def launch(day):
        folder = args.output / f'day_{day:04d}'
        started = time.monotonic()
        script = ROOT / config['one_command'] if 'one_command' in config else __file__
        command = [sys.executable, str(script), 'one', '--day', str(day), '--seed', str(config.get('seed_base', 261030300) + day),
                   '--catalogs', str(config['catalogs_per_day']), '--runtime', config['runtime'], '--output', str(folder)]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=config['per_day_timeout_seconds'])
            status = 'completed' if done.returncode == 0 else f'failed (return code {done.returncode})'
            tail = done.stderr[-2000:]
        except subprocess.TimeoutExpired:
            status, tail = 'timeout', ''
        record = dict(day=day, status=status, mode=args.mode, host=__import__('socket').gethostname(), seconds=time.monotonic() - started, stderr_tail=tail)
        name = f'progress_shard{args.shard}of{args.shards}.jsonl' if args.mode == 'resume' and args.shards > 1 else 'progress.jsonl'
        with open(args.output / name, 'a') as handle:
            handle.write(json.dumps(record) + '\n')
        return record

    # Longest-running days first: the two aftershock sequences.
    order = sorted(days, key=lambda d: d not in config['strata']['sequence']['days'])
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(launch, order))
    if args.mode == 'resume' and args.shards > 1:
        return
    (args.output / 'completed.json').write_text(json.dumps(dict(
        days=len(config['days']), attempted=len(records),
        completed=sum((args.output / f'day_{d:04d}/completed.json').exists() for d in config['days']),
        failed=[d for d in config['days'] if not (args.output / f'day_{d:04d}/completed.json').exists()]), indent=1) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--output', type=Path, required=True)
    g.add_argument('--config', type=Path, default=CONFIG)
    g.add_argument('--workers', type=int, default=100)
    g.add_argument('--limit', type=int)
    r = sub.add_parser('resume')
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--config', type=Path, default=CONFIG)
    r.add_argument('--workers', type=int, required=True)
    r.add_argument('--shard', type=int, default=0)
    r.add_argument('--shards', type=int, default=1, help='hosts sharing the shared filesystem; run shards=1 last to finalize')
    o = sub.add_parser('one')
    for name, kind in [('--day', int), ('--seed', int), ('--catalogs', int), ('--runtime', Path), ('--output', Path)]:
        o.add_argument(name, type=kind, required=True)
    args = parser.parse_args()
    (one if args.mode == 'one' else generate)(args)
