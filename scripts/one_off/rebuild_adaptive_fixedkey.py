#!/usr/bin/env python
"""Isolate the registered s44/s49 rerun; never adopt or overwrite an older map.
Run stages through _run_adaptive_fixedkey.sh and the shared memory gate.
Incomplete stages are recomputed; only this runner's completion receipts allow skips.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
os.environ['PLACE_UNITS'] = 'partition'
sys.path.insert(0, str(REPO / 'graph_pipeline'))
import s44_content_regions as S44
from interrogation import io as iio

ROOT = Path(iio.out_dir('7b_v2')) / 'content_regions_P_fixedkey_20260922'
S44.out_root = lambda: str(ROOT)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def identity():
    import s38_environment_axes as S38
    files = [Path(__file__), REPO / 'config/element_atlas_registration.yaml']
    files += [REPO / 'graph_pipeline' / p for p in (
        's44_content_regions.py', 's49_persistence_stl.py', 's38_environment_axes.py',
        'element_atlas/ea_common.py', 'element_atlas/ea02_fields.py', 'interrogation/io.py')]
    files += [REPO / 'v2/partition' / p for p in
              ('units.py', 'build_partition.py', 'meta.json', 'PARTITION_REGISTERED.marker')]
    for fr in ('F3', 'FD'):
        files += list((Path(S38.out_root()) / fr).glob('axes_*.npy'))
        files += list((Path(S38.out_root()) / fr).glob('mu_*.npy'))
        files += [Path(S38.out_root()) / fr / 'score_sd_7b.npy']
    unitdir = Path(iio.out_dir('7b_v2')) / 'regional_atoms_P/units'
    files += [unitdir / 'units_meta.json']
    large = [unitdir / 'frame_units.parquet', REPO / 'v2/partition/cells.parquet',
             REPO / 'v2/partition/frame_cell.npy']
    return dict(code_sha=S44.code_sha(), rungs=S44.KS, n_null=S44.N_NULL, seed=0,
                hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                file_stats={str(p): dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in large})


def preflight():
    if S44.code_sha() != '549b504c4e02' or not S44.marker_valid():
        raise RuntimeError('Expected certified F19 s44 generation is not present')
    from units import Partition
    Partition.load()
    marker = json.loads((REPO / 'v2/partition/UNITS_BATTERY_CERTIFIED.marker').read_text())
    if marker['verdict'] != 'PASS':
        raise RuntimeError('Partition units battery not certified')
    base = Path(iio.out_dir('7b_v2'))
    old = json.loads((base / 'regional_atoms/units/units_meta.json').read_text())
    new = json.loads((base / 'regional_atoms_P/units/units_meta.json').read_text())
    if old['layers']['canton']['levels'] != new['layers']['canton']['levels']:
        raise RuntimeError('s49 legacy canton lookup differs from adaptive levels')
    import pandas as pd
    parsed = S44._parse_day(pd.Series(['2019-08-09 13:15:39', '2020-09-01T09:45:31Z', '2020-09']))
    assert parsed.iloc[0] == '2019-08-09' and parsed.iloc[1] == '2020-09-01'
    assert pd.isna(parsed.iloc[2]) or parsed.iloc[2] is None
    current = identity()
    ROOT.mkdir(parents=True, exist_ok=True)
    pin = ROOT / 'run_inputs.json'
    if pin.exists():
        if json.loads(pin.read_text()) != current:
            raise RuntimeError('Pinned inputs changed; do not mix generations')
    else:
        write_json(pin, current)
    return current


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['preflight', 'fields', 'regions', 'persist'])
    ap.add_argument('--frame', choices=['F3', 'FD', 'RAW'])
    a = ap.parse_args()
    # make_units normally adds this path; preflight needs Partition before that call.
    sys.path.insert(0, str(REPO / 'v2/partition'))
    pin = preflight()
    if a.stage == 'preflight':
        print(f'PREFLIGHT PASS: {ROOT}', flush=True)
        return
    if a.stage != 'persist' and not a.frame:
        ap.error('--frame is required for fields and regions')
    key = a.stage + ('_' + a.frame if a.frame else '')
    receipt = ROOT / (key + '.done.json')
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if all(Path(p).exists() and Path(p).stat().st_size == n for p, n in saved['outputs'].items()):
            print(f'SKIP completed {key}', flush=True)
            return
        raise RuntimeError(f'Completed output missing or changed: {key}')
    args = SimpleNamespace(frame=a.frame, frames='F3,FD,RAW', force=True, seed=0, n_null=S44.N_NULL)
    print(f'START {key}', flush=True)
    if a.stage in ('fields', 'regions'):
        if a.stage == 'regions' and not (ROOT / f'fields_{a.frame}.done.json').exists():
            raise RuntimeError('Fields completion receipt missing')
        getattr(S44, 'cmd_' + a.stage)(args)
        names = (['fields.npz', 'fields_meta.json', 'cell_layers.parquet', 'frame_draw.parquet']
                 if a.stage == 'fields' else ['regions.parquet', 'ladder.parquet', 'cells.parquet', 'null_bc.npz', 'meta.json', 'report.md'])
        outputs = [ROOT / a.frame / name for name in names]
    else:
        if not all((ROOT / f'regions_{fr}.done.json').exists() for fr in S44.FRAMES):
            raise RuntimeError('All region stages must complete before persistence')
        import s49_persistence_stl as S49
        S49.cmd_persist(args)
        outputs = list((ROOT / 'persistence').rglob('*'))
        outputs = [p for p in outputs if p.is_file()]
    if identity() != pin:
        raise RuntimeError('Inputs changed during stage; withholding completion receipt')
    write_json(receipt, {'stage': key, 'code_sha': S44.code_sha(),
                         'outputs': {str(p): p.stat().st_size for p in outputs}})
    print(f'DONE {key}', flush=True)


if __name__ == '__main__':
    main()
