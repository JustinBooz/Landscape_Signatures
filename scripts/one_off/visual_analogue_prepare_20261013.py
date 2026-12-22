#!/usr/bin/env python3
"""Prepare original observed captures and a geographically sampled reference bank.

The geographic grid selects photographs only. Profiles are never averaged,
truncated, whitened or replaced by geographic predictions. Mask support remains
descriptive metadata and never changes admission or similarity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely.geometry import shape
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DISK = Path('/media/jubooz/DISK_4')
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
PLAN = DISK / 'multilevel_axis_display_50m_20261011/observed/PLAN.json'
BOUNDARY = DISK / 'plonk_localizability_20261012/swiss_support.geojson'
OUT = DISK / 'visual_analogue_dispersion_20261013/prepared'
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def record(path, *, hashed=True):
    p = Path(path)
    s = p.stat()
    d = dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns)
    if hashed:
        d['sha256'] = sha(p)
    return d


def writej(path, value):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def readj(path):
    return json.loads(Path(path).read_text())


def statok(path, identity):
    s = Path(path).stat()
    if s.st_size != identity['bytes'] or s.st_mtime_ns != identity['mtime_ns']:
        raise ValueError(f'Previously bound input changed: {path}')


def log(event, **kwargs):
    print(json.dumps(dict(event=event, **kwargs)), flush=True)


def hashed_ids(ids, seed):
    a = np.asarray(ids, dtype=np.uint64).copy() ^ np.uint64(seed)
    with np.errstate(over='ignore'):
        a += np.uint64(0x9e3779b97f4a7c15)
        a = (a ^ (a >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        a = (a ^ (a >> 27)) * np.uint64(0x94d049bb133111eb)
        a ^= a >> 31
    return a


def counts(values):
    u, c = np.unique(np.asarray(values), return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(u, c)}


def boundary(path):
    j = readj(path)
    if j['type'] == 'FeatureCollection':
        poly = shapely.union_all([shape(f['geometry']) for f in j['features']])
    elif j['type'] == 'Feature':
        poly = shape(j['geometry'])
    else:
        poly = shape(j)
    if not poly.is_valid:
        raise ValueError('Invalid official Swiss boundary')
    return poly


def prepare_metadata(args, binding):
    out = args.output
    receipt = out / 'METADATA.json'
    target = out / 'metadata.parquet'
    if receipt.exists():
        saved = readj(receipt)
        if saved['inputs_sha256'] != sha(out / 'INPUTS.json') or sha(target) != saved['output']['sha256']:
            raise ValueError('Metadata checkpoint differs from this generation')
        return pd.read_parquet(target), saved
    cols = ['capture_id', 'capture_e', 'capture_n', 'source_code', 'group_id',
            'n_supported_views', 'n_canonical_views']
    m = pd.read_parquet(binding['metadata'], columns=cols).sort_values('capture_id').reset_index(drop=True)
    ids = m.capture_id.to_numpy(np.int64)
    if len(m) != binding['observed_captures'] or np.any(np.diff(ids) <= 0) or ids[0] < 0:
        raise ValueError('Scored capture metadata is missing or duplicated')
    if not np.isfinite(m[['capture_e', 'capture_n']].to_numpy()).all():
        raise ValueError('Nonfinite coordinates')
    if not m.n_supported_views.isin([1, 2, 3, 4]).all():
        raise ValueError('Unexpected supported-view stratum')
    size = int(ids[-1]) + 1
    cells = np.zeros(size, np.uint16)
    views = np.zeros(size, np.uint8)
    intact = np.zeros(size, np.uint8)
    source = pq.ParquetFile(args.release / 'views.parquet')
    bit_counts = np.asarray([i.bit_count() for i in range(256)], np.uint8)
    for batch in source.iter_batches(batch_size=1 << 20, columns=['capture_id', 'n_usable', 'usable_bits']):
        cid = batch.column(0).to_numpy()
        usable = batch.column(1).to_numpy()
        bits = batch.column(2).to_numpy()
        if np.any(cid < 0) or np.any(cid >= size) or np.any(usable <= 0) or np.any(usable > 64):
            raise ValueError('View ledger has invalid capture/support')
        actual = bit_counts[np.ascontiguousarray(bits).view(np.uint8).reshape(-1, 8)].sum(axis=1)
        if not np.array_equal(actual, usable):
            raise ValueError('Usable-bit mask differs from n_usable')
        np.add.at(cells, cid, usable.astype(np.uint16))
        np.add.at(views, cid, np.uint8(1))
        np.add.at(intact, cid, (usable == 64).astype(np.uint8))
    if not np.array_equal(views[ids], m.n_supported_views.to_numpy()):
        raise ValueError('Scored supported-view counts disagree with view ledger')
    if np.count_nonzero(views) != len(m):
        raise ValueError('View ledger contains an unscored supported capture')
    nv = m.n_supported_views.to_numpy(np.float32)
    nc = m.n_canonical_views.to_numpy(np.float32)
    if np.any(nc < nv):
        raise ValueError('Canonical counts smaller than supported counts')
    m['supported_cell_count'] = cells[ids]
    m['support_fraction'] = cells[ids] / (64 * nv)
    m['intact_fraction'] = intact[ids] / nv
    m['canonical_fraction'] = nv / nc
    m['canonical_cell_fraction'] = cells[ids] / (64 * nc)
    del cells, views, intact
    poly = boundary(args.boundary)
    inside = np.empty(len(m), bool)
    e, n = m.capture_e.to_numpy(), m.capture_n.to_numpy()
    for start in range(0, len(m), 1 << 20):
        stop = min(start + (1 << 20), len(m))
        inside[start:stop] = shapely.intersects_xy(poly, e[start:stop], n[start:stop])
    m['inside_swiss'] = inside
    tmp = target.with_suffix('.tmp')
    m.to_parquet(tmp, index=False, compression='zstd')
    tmp.replace(target)
    saved = dict(complete=True, inputs_sha256=sha(out / 'INPUTS.json'), rows=len(m),
                 inside_swiss=int(inside.sum()), supported_view_counts=counts(m.n_supported_views),
                 swiss_supported_view_counts=counts(m.loc[inside, 'n_supported_views']),
                 output=record(target), checks=dict(usable_bits_count=True, scored_view_counts=True,
                 unique_scored_capture_ids=True, all_supported_views_accounted_for=True))
    writej(receipt, saved)
    log('metadata_complete', rows=len(m), inside_swiss=saved['inside_swiss'])
    return m, saved


def proportional_counts(available, budget):
    """Hamilton allocation; remainder ties resolve by integer view count."""
    total = sum(available.values())
    if budget >= total:
        return dict(available)
    if total == 0:
        return {k: 0 for k in available}
    quotas = {k: budget * v / total for k, v in available.items()}
    result = {k: int(np.floor(v)) for k, v in quotas.items()}
    for k in sorted(available, key=lambda k: (-(quotas[k] - result[k]), k))[:budget - sum(result.values())]:
        result[k] += 1
    return result


def select_reference(m, args):
    r = m.loc[m.inside_swiss].copy()
    r['sampling_e'] = np.floor(r.capture_e.to_numpy() / args.stratum_m).astype(np.int32)
    r['sampling_n'] = np.floor(r.capture_n.to_numpy() / args.stratum_m).astype(np.int32)
    r['selection_hash'] = hashed_ids(r.capture_id.to_numpy(), args.seed)
    # Hash ties resolve by capture ID, independently of input row order.
    r = r.sort_values(['sampling_e', 'sampling_n', 'n_supported_views', 'selection_hash', 'capture_id'])
    r = r.drop_duplicates(['sampling_e', 'sampling_n', 'n_supported_views'], keep='first')
    # An independent hash of the geographic key controls the cap. Reusing a
    # minimum capture hash would favor locations with more photographs.
    r['sampling_hash'] = (hashed_ids(r.sampling_e.to_numpy(), args.seed ^ 0x61b9) ^
                          hashed_ids(r.sampling_n.to_numpy(), args.seed ^ 0xb027) ^
                          hashed_ids(r.n_supported_views.to_numpy(), args.seed ^ 0xf49d))
    available = {k: int((r.n_supported_views == k).sum()) for k in range(1, 5)}
    protected = {k: available[k] for k in (2, 3) if available[k] <= 16384}
    protected_total = sum(protected.values())
    if args.bank_cap < protected_total:
        raise ValueError(f'Bank cap must retain all {protected_total} protected rare-stratum representatives')
    rest = {k: v for k, v in available.items() if k not in protected}
    allocation = dict(protected, **{})
    allocation.update(proportional_counts(rest, args.bank_cap - protected_total))
    selected = []
    for k in range(1, 5):
        part = r.loc[r.n_supported_views == k].sort_values(['sampling_hash', 'sampling_e', 'sampling_n', 'capture_id'])
        selected.append(part.iloc[:allocation.get(k, 0)])
    result = pd.concat(selected).sort_values('capture_id').reset_index(drop=True)
    if len(result) > args.bank_cap or result.capture_id.duplicated().any():
        raise AssertionError('Reference cap or identity invariant failed')
    info = dict(available_representatives={str(k): v for k, v in available.items()},
                selected_representatives=counts(result.n_supported_views), protected_rare_strata=protected,
                selected_source_counts=counts(result.source_code),
                selected_distinct_known_groups=int(result.loc[result.group_id >= 0, 'group_id'].nunique()),
                distinct_sampling_locations=int(result[['sampling_e', 'sampling_n']].drop_duplicates().shape[0]),
                group_caveat='Selection balances location and view count, not acquisition groups. Known query-group exclusions and reference-group diagnostics belong to the scorer.')
    return result, info


def recover_profiles(args, binding, m, reference):
    ids = reference.capture_id.to_numpy(np.int64)
    m_ids = m.capture_id.to_numpy(np.int64)
    seen = np.zeros(len(m), bool)
    found = np.zeros(len(ids), bool)
    target = args.output / 'profiles.npy'
    partial = args.output / 'profiles.partial.npy'
    values = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(ids), binding['axes']))
    bindings = []
    for si, s in enumerate(binding['shards']):
        statok(s['shard'], s['shard_identity'])
        statok(s['mean'], s['mean_identity'])
        if sha(s['shard']) != s['shard_sha256'] or sha(s['receipt']) != s['receipt_sha256']:
            raise ValueError(f'Capture-ID shard/receipt hash changed: {si}')
        with np.load(s['shard']) as z:
            sid = z['capture_id'].astype(np.int64)
            nviews = z['n_views']
        if len(sid) != s['rows'] or np.any(np.diff(sid) <= 0) or np.any(sid % 256 != si):
            raise ValueError('Shard identity/order differs')
        mp = np.searchsorted(m_ids, sid)
        if np.any(mp >= len(m_ids)) or not np.array_equal(m_ids[mp], sid) or seen[mp].any():
            raise ValueError('Scored metadata differs from shard IDs')
        if not np.array_equal(m.n_supported_views.to_numpy()[mp], nviews):
            raise ValueError('Shard view counts differ from supported view ledger')
        seen[mp] = True
        ri = np.flatnonzero(ids % 256 == si)
        p = np.searchsorted(sid, ids[ri])
        if np.any(p >= len(sid)) or not np.array_equal(sid[p], ids[ri]):
            raise ValueError('Reference capture absent from expected shard')
        array = np.load(s['mean'], mmap_mode='r')
        if array.dtype != np.float32 or array.shape != (len(sid), binding['axes']):
            raise ValueError('Full native array shape/dtype differs')
        selected = np.asarray(array[p])
        if not np.isfinite(selected).all():
            raise ValueError('Reference native profile is nonfinite')
        values[ri] = selected
        found[ri] = True
        bindings.append(dict(shard_index=si, selected=len(ri), mean_sha256=s['mean_sha256'],
                             id_sha256=s['shard_sha256'], receipt_sha256=s['receipt_sha256']))
        del array, selected
        if (si + 1) % 32 == 0:
            values.flush()
            log('profile_shards', complete=si + 1, total=len(binding['shards']))
    if not seen.all() or not found.all():
        raise ValueError('Incomplete scored population/reference identity')
    values.flush()
    del values
    partial.replace(target)
    return bindings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=PLAN)
    p.add_argument('--release', type=Path, default=REL)
    p.add_argument('--boundary', type=Path, default=BOUNDARY)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--bank-cap', type=int, default=262144)
    p.add_argument('--stratum-m', type=float, default=250.)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    if args.bank_cap < 1 or args.stratum_m <= 0 or not 1 <= args.threads <= 8:
        p.error('Positive cap/stratum size and 1–8 threads required')
    pa.set_cpu_count(args.threads)
    pa.set_io_thread_count(2)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    plan = readj(args.plan)
    b = plan['binding']
    actual = hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if actual != plan['binding_sha256'] or b['model'] != MODEL or b['axes'] != 2112 or b['mode'] != 'observed':
        raise ValueError('Wrong or inconsistent observed score plan')
    statok(b['metadata'], b['metadata_identity'])
    for s in b['shards']:
        statok(s['shard'], s['shard_identity'])
        statok(s['mean'], s['mean_identity'])
    config = dict(seed=args.seed, bank_cap=args.bank_cap, sampling_stratum_m=args.stratum_m,
                  crs='EPSG:2056', stratum_origin=[0, 0], hash='splitmix64(capture_id XOR seed)',
                  rare_strata_keep_all_max=16384, boundary_rule='official polygon intersects point, including boundary',
                  cap_hash='splitmix64(e_key XOR(seed XOR0x61b9)) XOR splitmix64(n_key XOR(seed XOR0xb027)) XOR splitmix64(n_views XOR(seed XOR0xf49d))',
                  selection='Lowest seeded ID hash per sampling stratum × supported-view count; protect rare2/3; Hamilton proportional cap allocation to remaining strata; lowest independent geographic-key hash within each view count.',
                  values='All2112 original observed raw unwhitened coordinates; no profile averaging or feature transform.')
    inputs = dict(schema='visual-analogue-preparation-inputs-v1', config=config, model=b['model'],
                  plan=record(args.plan), binding_sha256=actual, metadata={**record(b['metadata'], hashed=False), 'bound_sha256': b['metadata_sha256']},
                  views=record(args.release / 'views.parquet'), captures=record(args.release / 'captures.parquet'),
                  release_inputs=record(args.release / 'inputs.json'), boundary=record(args.boundary),
                  producer=record(__file__))
    ip = args.output / 'INPUTS.json'
    if ip.exists():
        if readj(ip) != inputs:
            raise ValueError('Different preparation generation; preserve prior output and choose another directory')
    else:
        writej(ip, inputs)
    complete = args.output / 'PREPARED.json'
    if complete.exists():
        saved = readj(complete)
        if saved['inputs_sha256'] != sha(ip):
            raise ValueError('Completion receipt differs')
        for value in saved['artifacts'].values():
            if sha(value['path']) != value['sha256']:
                raise ValueError('Completed artifact changed')
        log('already_complete', reference_count=saved['reference_count'])
        return
    if shutil.disk_usage(args.output).free - args.bank_cap * 2112 * 4 - (1 << 30) < 40 * (1 << 30):
        raise RuntimeError('Insufficient space to preserve40GiB reserve')
    with threadpool_limits(args.threads):
        m, ms = prepare_metadata(args, b)
        reference, selection = select_reference(m, args)
        rp = args.output / 'reference.parquet'
        reference.to_parquet(rp.with_suffix('.tmp'), index=False, compression='zstd')
        rp.with_suffix('.tmp').replace(rp)
        writej(args.output / 'REFERENCE.json', dict(complete=True, inputs_sha256=sha(ip),
               count=len(reference), selection=selection, output=record(rp)))
        log('reference_selected', count=len(reference), **selection)
        source_bindings = recover_profiles(args, b, m, reference)
    for key in ['views', 'captures', 'release_inputs', 'boundary', 'metadata']:
        statok(inputs[key]['path'], inputs[key])
    result = dict(schema='visual-analogue-prepared-v1', complete=True, inputs_sha256=sha(ip),
                  observed_count=len(m), inside_swiss=ms['inside_swiss'], reference_count=len(reference), axes=2112,
                  config=config, model=b['model'], selection=selection,
                  supported_view_counts=ms['supported_view_counts'], swiss_supported_view_counts=ms['swiss_supported_view_counts'],
                  artifacts={k: record(args.output / name) for k, name in [('metadata', 'metadata.parquet'),
                              ('reference', 'reference.parquet'), ('profiles', 'profiles.npy')]},
                  profile_row_order='reference.parquet ascending capture_id', source_shards=source_bindings,
                  support_definitions=dict(support_fraction='usable cells/(64*supported views)',
                  intact_fraction='supported views with64 usable cells/supported views',
                  canonical_fraction='supported views/canonical views',
                  canonical_cell_fraction='usable cells/(64*canonical views)'),
                  checks=dict(all_scored_ids_exact=True, shard_supported_view_counts_exact=True,
                  mask_bit_counts_exact=True, selected_profiles_finite=True, all2112_original_coordinates=True,
                  no_profile_averaging=True), seconds=time.monotonic()-started)
    writej(complete, result)
    log('complete', reference_count=len(reference), seconds=result['seconds'], output=str(complete))


if __name__ == '__main__':
    main()
