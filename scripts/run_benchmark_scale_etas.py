"""Generate the benchmark-scale ETAS banks: 10,000 catalogs per day in 20 chunks of 500, plus 10 pseudo-observations.

Each chunk is one call of `run_long_window_etas.py one` (unchanged) with its registered seed.
`resume` re-runs chunks without completed.json once, after moving the failed attempt aside.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = [(c, 500) for c in range(20)] + [(20, 10)]


def registered_days(config):
    window = json.loads((ROOT / 'configs/long_window_etas_20261030.json').read_text())
    sequence = window['strata']['sequence']['days']
    weekly = [d for d in window['days'] if d % 49 == 0 and d not in sequence]
    return weekly + list(range(4568, 4575))


def jobs(days):
    # Aftershock days first: they run longest.
    return [(d, c, n) for d in sorted(days, key=lambda d: d < 4568) for c, n in CHUNKS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['generate', 'resume'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='first n days only (engineering run)')
    parser.add_argument('--workers', type=int, help='concurrent chunk jobs; the container memory limit (200 GB, '
                        'about 4 GB per job) caps it below the configured value')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    workers = args.workers or config['workers']
    days = registered_days(config)[:args.limit] if args.limit else registered_days(config)
    if args.mode == 'generate':
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(dict(config, days=days), indent=1) + '\n')
        todo = jobs(days)
    else:
        if json.loads((args.output / 'config.json').read_text())['days'] != days:
            raise ValueError('Registered days differ from the first pass')
        todo = [j for j in jobs(days) if not (args.output / f'day_{j[0]:04d}/chunk_{j[1]:02d}/completed.json').exists()]
        attempts = args.output / 'failed_attempts'
        attempts.mkdir(exist_ok=True)
        for d, c, _ in todo:
            folder = args.output / f'day_{d:04d}/chunk_{c:02d}'
            if folder.exists():
                folder.rename(attempts / f'day_{d:04d}_chunk_{c:02d}_{len(list(attempts.glob(f"day_{d:04d}_chunk_{c:02d}_*"))) + 1}')

    def launch(job):
        day, chunk, catalogs = job
        folder = args.output / f'day_{day:04d}/chunk_{chunk:02d}'
        folder.parent.mkdir(exist_ok=True)
        command = [sys.executable, str(ROOT / 'scripts/run_long_window_etas.py'), 'one', '--day', str(day),
                   '--seed', str(261102000 + 100 * day + chunk), '--catalogs', str(catalogs),
                   '--runtime', config['runtime'], '--output', str(folder)]
        started = time.monotonic()
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=config['per_job_timeout_seconds'])
            status, tail = ('completed' if done.returncode == 0 else f'failed ({done.returncode})'), done.stderr[-2000:]
        except subprocess.TimeoutExpired:
            status, tail = 'timeout', ''
        record = dict(day=day, chunk=chunk, status=status, mode=args.mode, workers=workers,
                      seconds=time.monotonic() - started, stderr_tail=tail)
        with open(args.output / 'progress.jsonl', 'a') as handle:
            handle.write(json.dumps(record) + '\n')
        return record

    with ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(launch, todo))
    missing = [[d, c] for d, c, _ in jobs(days) if not (args.output / f'day_{d:04d}/chunk_{c:02d}/completed.json').exists()]
    (args.output / f'completed_{args.mode}.json').write_text(json.dumps(dict(
        days=len(days), jobs=len(jobs(days)), attempted=len(records), missing=missing), indent=1) + '\n')


if __name__ == '__main__':
    main()
