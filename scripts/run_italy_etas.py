"""Second-region ETAS forecasts (configs/second_region_italy_etas_20261031.json).

`download` fetches the INGV catalog month by month and hashes it; `invert` fits the published
ETAS package once on the frozen fit window; `one` simulates one forecast day from the fixed fit,
conditioning on every event before the origin. `run_long_window_etas.py --config` drives `one`.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/second_region_italy_etas_20261031.json').read_text())
sys.path.insert(0, str(ROOT / 'scripts'))
from run_native_daily_forecast import sha, verify, write  # noqa: E402


def day_start(day):
    return pd.Timestamp(CONFIG['day_origin']) + pd.Timedelta(days=day)


def download(args):
    source = CONFIG['catalog_source']
    output = ROOT / CONFIG['catalog_file']
    if output.exists():
        raise ValueError(f'{output} exists; the catalog is downloaded once')
    edges = pd.DatetimeIndex([source['start'], source['end']]).union(pd.date_range(source['start'], source['end'], freq='MS'))
    frames, queries = [], []
    for begin, end in zip(edges[:-1], edges[1:]):
        query = dict(source['parameters'], starttime=begin.strftime('%Y-%m-%dT%H:%M:%S'),
                     endtime=end.strftime('%Y-%m-%dT%H:%M:%S'))
        url = source['service'] + '?' + urllib.parse.urlencode(query)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    text = response.read().decode()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))
        frame = pd.read_csv(io.StringIO(text), sep='|') if text.strip() else pd.DataFrame()
        queries.append(dict(url=url, rows=len(frame)))
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    raw.columns = [c.lstrip('#') for c in raw.columns]
    raw = raw[raw['EventType'] == 'earthquake'].drop_duplicates('EventID')
    out = pd.DataFrame({'id': raw['EventID'].astype(int),
                        'time': pd.to_datetime(raw['Time'], utc=True, format='ISO8601').dt.tz_localize(None),
                        'longitude': raw['Longitude'], 'latitude': raw['Latitude'],
                        'magnitude': raw['Magnitude'], 'depth': raw['Depth/Km'], 'magtype': raw['MagType']})
    out = out[(out['time'] >= source['start']) & (out['time'] < source['end'])].sort_values('time', kind='stable')
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False, date_format='%Y-%m-%d %H:%M:%S.%f')
    write(output.with_suffix('.receipt.json'), dict(
        retrieved_utc=datetime.now(timezone.utc).isoformat(), events=len(out), sha256=sha(output),
        magnitude_types=out['magtype'].value_counts().to_dict(), requests=len(queries), queries=queries))
    print(len(out), sha(output))


def invert(args):
    from csep.core import regions
    sys.path.insert(0, str(ROOT / CONFIG['runtime'] / 'etas'))
    from etas.inversion import ETASParameterCalculation
    verify(ROOT / CONFIG['runtime'])
    output = ROOT / CONFIG['inversion_output']
    output.mkdir(parents=True, exist_ok=False)
    shape = regions.italy_csep_region().tight_bbox()[:, ::-1]
    np.save(output / 'italy_shape.npy', shape)
    settings = CONFIG['inversion']
    metadata = dict(fn_catalog=str(ROOT / CONFIG['catalog_file']), data_path=str(output) + '/',
                    shape_coords=str(output / 'italy_shape.npy'), testwindow_end=str(day_start(CONFIG['last_complete_day'] + 1)),
                    **{k: v for k, v in settings.items() if k not in ['shape', 'theta_0_note']})
    write(output / 'inversion_config.json', metadata)
    started = time.monotonic()
    calculation = ETASParameterCalculation(metadata)
    calculation.prepare()
    calculation.invert()
    calculation.store_results(metadata['data_path'])
    write(output / 'inversion_receipt.json', dict(catalog_sha256=sha(ROOT / CONFIG['catalog_file']),
          config_sha256=sha(ROOT / 'configs/second_region_italy_etas_20261031.json'), runner_sha256=sha(__file__),
          parameters_sha256=sha(output / 'parameters_italy.json'), wall_seconds=time.monotonic() - started))


def one(args):
    runtime = (ROOT / args.runtime).resolve()
    sys.path.insert(0, str(runtime / 'etas'))
    from etas.inversion import ETASParameterCalculation
    from etas.simulation import ETASSimulation
    runtime_hash = verify(runtime)
    fit = ROOT / CONFIG['inversion_output']
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write(args.output / 'execution.json', dict(model='etas-italy', seed=args.seed, catalogs=args.catalogs,
          runtime_sha256=runtime_hash, runner_sha256=sha(__file__), parameters_sha256=sha(fit / 'parameters_italy.json'),
          start_utc=datetime.now(timezone.utc).isoformat(), day_start_utc=day_start(args.day).isoformat(),
          day_number=args.day, duration_hours=24, frozen_model=True, training=False))
    try:
        metadata = json.loads((fit / 'parameters_italy.json').read_text())
        metadata['timewindow_end'] = day_start(args.day).tz_localize(None).strftime('%Y-%m-%d %H:%M:%S')
        metadata['three_dim'] = False
        metadata['space_unit_in_meters'] = False
        write(args.output / 'resolved_parameters.json', metadata)
        np.random.seed(args.seed)
        simulation = ETASSimulation(ETASParameterCalculation.load_calculation(metadata))
        simulation.prepare()
        history = simulation.catalog
        times = pd.to_datetime(history['time'], utc=True)
        if times.empty or not (times < day_start(args.day)).all():
            raise ValueError('History contains events at/after forecast origin')
        write(args.output / 'history_audit.json', dict(day_number=args.day, events=len(history),
              minimum_time=times.min().isoformat(), maximum_time=times.max().isoformat(),
              forecast_start=day_start(args.day).isoformat(), forecast_end=day_start(args.day + 1).isoformat(),
              history_sha256=hashlib.sha256(history.to_csv(index=True).encode()).hexdigest(),
              policy='prepared ETAS sources including events since the fit; fixed fitted parameters'))
        raw_path = args.output / 'native_catalogs.csv'
        simulation.simulate_to_csv(str(raw_path), 1, n_simulations=args.catalogs, i_start=0)
        data = pd.read_csv(raw_path)
        ids = data['catalog_id'].to_numpy(dtype=float)
        if not np.isfinite(ids).all() or not np.equal(ids, ids.astype(int)).all() or np.any(ids < 0) or np.any(ids >= args.catalogs):
            raise ValueError('Output contains invalid catalog identifiers')
        data['catalog_id'] = ids.astype(int)
        dates = pd.to_datetime(data['time'], utc=True)
        if not ((dates >= day_start(args.day)) & (dates < day_start(args.day + 1))).all():
            raise ValueError('Output contains events outside the forecast day')
        if not np.isfinite(data[['latitude', 'longitude', 'magnitude']].to_numpy()).all():
            raise ValueError('Output contains nonfinite events')
        data['time'] = dates
        data = data.sort_values(['catalog_id', 'time'], kind='stable')
        data[['catalog_id', 'time', 'latitude', 'longitude', 'magnitude']].to_csv(args.output / 'catalogs.csv', index=False)
        sizes = data.groupby('catalog_id').size().reindex(range(args.catalogs), fill_value=0)
        write(args.output / 'catalog_manifest.json', [dict(catalog_id=i, events=int(n), complete=True) for i, n in sizes.items()])
        if verify(runtime) != runtime_hash:
            raise ValueError('Runtime identity changed during sampling')
        write(args.output / 'completed.json', dict(catalogs=args.catalogs, events=len(data), empty_catalogs=int((sizes == 0).sum()),
              raw_sha256=sha(raw_path), catalog_sha256=sha(args.output / 'catalogs.csv'),
              manifest_sha256=sha(args.output / 'catalog_manifest.json'), history_sha256=sha(args.output / 'history_audit.json'),
              wall_seconds=time.monotonic() - started, finished_utc=datetime.now(timezone.utc).isoformat()))
    except Exception as error:
        write(args.output / 'failure.json', dict(error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('download')
    sub.add_parser('invert')
    o = sub.add_parser('one')
    for name, kind in [('--day', int), ('--seed', int), ('--catalogs', int), ('--runtime', Path), ('--output', Path)]:
        o.add_argument(name, type=kind, required=True)
    args = parser.parse_args()
    dict(download=download, invert=invert, one=one)[args.mode](args)
