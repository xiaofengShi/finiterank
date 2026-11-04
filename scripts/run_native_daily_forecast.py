"""Run one registered daily native forecast with an audited history cutoff."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify(runtime):
    receipt = json.loads((runtime / 'runtime.json').read_text())
    for relative, record in receipt['files'].items():
        if sha(runtime / relative) != record['runtime_sha256']:
            raise ValueError(f'Runtime source changed: {relative}')
    return sha(runtime / 'runtime.json')


def day_start(day):
    return pd.Timestamp('2007-01-01', tz='UTC') + pd.Timedelta(days=day)


def record_history(args, frame, policy):
    times = pd.to_datetime(frame['time'], utc=True)
    if times.empty or times.isna().any() or not (times < day_start(args.day)).all():
        raise ValueError('Actual history contains missing dates or events at/after forecast origin')
    write(args.output / 'history_audit.json', dict(day_number=args.day, events=len(frame),
          minimum_time=times.min().isoformat(), maximum_time=times.max().isoformat(),
          forecast_start=day_start(args.day).isoformat(), forecast_end=day_start(args.day + 1).isoformat(),
          history_sha256=hashlib.sha256(frame.to_csv(index=True).encode()).hexdigest(), policy=policy))


def smash(args):
    if args.torch_site:
        # Local pinned numerical packages retain priority over the existing CUDA runtime.
        sys.path.append(str(args.torch_site))
    import torch
    if torch.__version__.split('+')[0] != '2.6.0':
        raise ValueError('The native checkpoint replay requires torch 2.6.0')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one approved GPU through CUDA_VISIBLE_DEVICES')
    properties = torch.cuda.get_device_properties(0)
    write(args.output / 'gpu_environment.json', dict(torch=torch.__version__, torch_source=sha(torch.__file__),
          cuda=torch.version.cuda, visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'),
          device_name=properties.name, device_uuid=str(properties.uuid),
          packages={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'torch']}))
    workspace = args.output / 'SMASH'
    workspace.mkdir()
    (workspace / 'dataset/ComCat').mkdir(parents=True)
    (workspace / 'model').symlink_to(args.runtime / 'SMASH/model', target_is_directory=True)
    (workspace / 'ModelSave').symlink_to(args.runtime / 'SMASH/ModelSave', target_is_directory=True)
    weights = next((args.runtime / 'SMASH/ModelSave').glob('*/model_best.pkl'))
    native = args.runtime / 'SMASH/app.py'
    os.chdir(workspace)
    sys.path.insert(0, str(args.runtime / 'SMASH'))
    sys.argv = [str(native), '--day_number', str(args.day), '--batch_size', '128', '--num_catalogs', str(args.catalogs),
                '--loss_lambda', '0.5', '--cond_dim', '16', '--save_path', str(weights.parent) + '/',
                '--seed', str(args.seed), '--dim', '3', '--log_normalization', '1', '--dataset', 'ComCat',
                '--mode', 'sample', '--model', 'SMASH', '--langevin_step', '0.005', '--samplingsteps', '2000',
                '--n_samples', '1', '--per_step', '250', '--sigma_time', '0.2', '--sigma_loc', '0.25',
                '--seq_len', '150', '--catalog_path', str(args.runtime / 'EarthquakeNPP/Datasets/ComCat/ComCat_catalog.csv'),
                '--Mcut', '2.5', '--auxiliary_start', '1971-01-01:00:00:00',
                '--train_nll_start', '1981-01-01:00:00:00', '--val_nll_start', '1998-01-01:00:00:00',
                '--test_nll_start', '2007-01-01:00:00:00', '--test_nll_end', '2020-01-17:00:00:00',
                '--marked_output', '1', '--weight_path', str(weights), '--cuda_id', '0']
    write(args.output / 'native_arguments.json', sys.argv)
    source = pd.read_csv(args.runtime / 'EarthquakeNPP/Datasets/ComCat/ComCat_catalog.csv')
    dates = pd.to_datetime(source['time'], utc=True)
    source['time'] = dates
    history = source[(source['magnitude'] >= 2.5) & (dates < day_start(args.day))].sort_values('time').tail(150)
    record_history(args, history, 'last 150 events above threshold; inherited full-catalog normalization and projection center')
    runpy.run_path(str(native), run_name='__main__')
    path = workspace / f'SMASH_daily_forecasts/ComCat/CSEP_day_{args.day}.csv'
    data = pd.read_csv(path).rename(columns={'lon': 'longitude', 'lat': 'latitude', 'mag': 'magnitude', 'time_string': 'time'})
    return data, path


def etas(args):
    sys.path.insert(0, str(args.runtime / 'etas'))
    from etas.inversion import ETASParameterCalculation
    from etas.simulation import ETASSimulation
    source = args.runtime / 'EarthquakeNPP/Experiments/ETAS'
    metadata = json.loads((source / 'output_data_ComCat_25/parameters_0.json').read_text())
    metadata['fn_catalog'] = str(args.runtime / 'EarthquakeNPP/Datasets/ComCat/ComCat_catalog.csv')
    metadata['fn_src'] = str(source / metadata['fn_src'])
    metadata['fn_ip'] = str(source / metadata['fn_ip'])
    metadata['timewindow_end'] = day_start(args.day).strftime('%Y-%m-%d %H:%M:%S')
    metadata['three_dim'] = False
    metadata['space_unit_in_meters'] = False
    write(args.output / 'resolved_parameters.json', metadata)
    np.random.seed(args.seed)
    simulation = ETASSimulation(ETASParameterCalculation.load_calculation(metadata))
    simulation.prepare()
    record_history(args, simulation.catalog, 'prepared ETAS sources including events since original fit; fixed fitted parameters')
    path = args.output / 'native_catalogs.csv'
    simulation.simulate_to_csv(str(path), 1, n_simulations=args.catalogs, i_start=0)
    return pd.read_csv(path), path


def run(args):
    args.runtime, args.output = args.runtime.resolve(), args.output.resolve()
    runtime_hash = verify(args.runtime)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write(args.output / 'execution.json', dict(model=args.model, seed=args.seed, catalogs=args.catalogs,
          runtime_sha256=runtime_hash, runner_sha256=sha(__file__), start_utc=datetime.now(timezone.utc).isoformat(),
          day_start_utc=day_start(args.day).isoformat(), day_number=args.day, duration_hours=24, frozen_model=True, training=False))
    try:
        data, raw_path = (smash(args) if args.model == 'smash' else etas(args))
        ids = data['catalog_id'].to_numpy(dtype=float)
        if not np.isfinite(ids).all() or not np.equal(ids, ids.astype(int)).all() or np.any(ids < 0) or np.any(ids >= args.catalogs):
            raise ValueError('Native output contains invalid catalog identifiers')
        data['catalog_id'] = ids.astype(int)
        dates = pd.to_datetime(data['time'], utc=True)
        if not ((dates >= day_start(args.day)) & (dates < day_start(args.day + 1))).all():
            raise ValueError('Native output contains events outside the complete forecast day')
        if not np.isfinite(data[['latitude', 'longitude', 'magnitude']].to_numpy()).all():
            raise ValueError('Native output contains nonfinite events')
        data['time'] = dates
        data = data.sort_values(['catalog_id', 'time'], kind='stable')
        data[['catalog_id', 'time', 'latitude', 'longitude', 'magnitude']].to_csv(args.output / 'catalogs.csv', index=False)
        sizes = data.groupby('catalog_id').size().reindex(range(args.catalogs), fill_value=0)
        write(args.output / 'catalog_manifest.json', [dict(catalog_id=i, events=int(n), complete=True) for i, n in sizes.items()])
        if verify(args.runtime) != runtime_hash:
            raise ValueError('Runtime identity changed during sampling')
        write(args.output / 'completed.json', dict(catalogs=args.catalogs, events=len(data), empty_catalogs=int((sizes == 0).sum()),
              raw_sha256=sha(raw_path), catalog_sha256=sha(args.output / 'catalogs.csv'), manifest_sha256=sha(args.output / 'catalog_manifest.json'),
              history_sha256=sha(args.output / 'history_audit.json'),
              wall_seconds=time.monotonic() - started, finished_utc=datetime.now(timezone.utc).isoformat()))
    except Exception as error:
        write(args.output / 'failure.json', dict(error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['etas', 'smash'], required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--day', type=int, required=True, choices=range(14))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--catalogs', type=int, required=True)
    parser.add_argument('--torch-site', type=Path)
    args = parser.parse_args()
    if args.catalogs < 2:
        parser.error('Use at least two catalogs to preserve native catalog_id output')
    run(args)
