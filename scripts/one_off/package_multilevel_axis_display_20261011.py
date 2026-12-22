#!/usr/bin/env python3
"""Losslessly compressed, range-readable display columns from fresh 50 m means.

Aggregation is a separate, checkpointed instrument. Float16 is a documented
display encoding; original float32 means and all source scores stay local.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

DEFAULT_ROOT = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011')
STYLE = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/STYLED_MAPS.json')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES = 2112


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))
    temp.replace(path)


def frame(values, limit):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1 or not len(values) or not np.isfinite(limit) or limit <= 0:
        raise ValueError('Nonempty score vector and positive finite colour limit required')
    if not np.isfinite(values).all():
        raise ValueError('Non-finite 50 m mean')
    encoded = values.astype('<f2')
    decoded = encoded.astype(np.float32)
    if not np.isfinite(decoded).all():
        raise ValueError('Float16 overflow')
    error = np.abs(decoded.astype(np.float64) - values)
    # These integer bins reproduce matplotlib's 256-entry coolwarm lookup.
    def bins(x):
        return np.minimum(255, np.floor(np.clip(.5 + x.astype(np.float64) / (2 * limit), 0, 1) * 256)).astype(np.int16)
    raw = encoded.tobytes()
    compressed = gzip.compress(raw, compresslevel=1, mtime=0)
    assert gzip.decompress(compressed) == raw
    delta = np.abs(bins(decoded) - bins(values))
    return compressed, {
        'raw_bytes': len(raw), 'sha256': hashlib.sha256(compressed).hexdigest(),
        'decoded_sha256': hashlib.sha256(raw).hexdigest(),
        'valid_cells': len(values), 'missing_cells': 0,
        'min': float(values.min()), 'max': float(values.max()),
        'clipped_cells': int((np.abs(values) > limit).sum()),
        'clipped_fraction': float((np.abs(values) > limit).mean()),
        'float16_max_absolute_error': float(error.max()),
        'float16_max_error_over_colour_limit': float(error.max() / limit),
        'max_palette_bin_difference': int(delta.max()),
        'changed_palette_bins': int((delta != 0).sum()),
    }


def pack_columns(values, first_axis, limits, path, workers=4):
    """One independent gzip member per axis, exactly addressable by HTTP Range."""
    path = Path(path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda j: frame(values[:, j], limits[first_axis+j]), range(values.shape[1])))
    temp = path.with_suffix('.tmp')
    rows = []
    offset = 0
    with temp.open('wb') as stream:
        for j, (compressed, metrics) in enumerate(results):
            stream.write(compressed)
            rows.append(dict(axis=first_axis+j+1, axis_zero_based=first_axis+j,
                             offset=offset, bytes=len(compressed), **metrics))
            offset += len(compressed)
    assert offset < 24 * 1024 * 1024, 'Container exceeds the agreed hosting bound'
    temp.replace(path)
    with path.open('rb') as stream:
        for j, row in enumerate(rows):
            stream.seek(row['offset']); data = stream.read(row['bytes'])
            assert hashlib.sha256(data).hexdigest() == row['sha256']
            actual = np.frombuffer(gzip.decompress(data), dtype='<f2')
            assert np.array_equal(actual, values[:, j].astype('<f2'))
    return {'file': 'scores/' + path.name, 'bytes': offset, 'sha256': sha(path), 'frames': rows}


def geometry(root, public):
    names = ['cell_ids', 'capture_counts', 'mean_e', 'mean_n']
    arrays = [np.load(root / (name + '.npy'), mmap_mode='r') for name in names]
    count = len(arrays[0])
    assert all(len(a) == count for a in arrays)
    assert np.all(np.diff(arrays[0].astype(np.int64)) > 0)
    assert (arrays[1] > 0).all()
    assert int(arrays[1].sum()) == 9570939
    arrays = [np.asarray(arrays[0], dtype='<u4'), np.asarray(arrays[1], dtype='<u4'),
              np.asarray(arrays[2], dtype='<f4'), np.asarray(arrays[3], dtype='<f4')]
    target = public / 'geometry.bin.gz'; temp = target.with_suffix('.tmp')
    with temp.open('wb') as stream:
        with gzip.GzipFile(filename='', fileobj=stream, mode='wb', compresslevel=5, mtime=0) as z:
            for a in arrays:
                z.write(a.tobytes())
    temp.replace(target)
    raw = gzip.decompress(target.read_bytes())
    assert len(raw) == count * 16
    for i, array in enumerate(arrays):
        assert raw[i*count*4:(i+1)*count*4] == array.tobytes()
    assert target.stat().st_size < 24 * 1024 * 1024
    return {'file': target.name, 'bytes': target.stat().st_size, 'sha256': sha(target),
            'raw_bytes': len(raw), 'cells': count, 'layout': {
                name: {'offset': i*count*4, 'dtype': '<u4' if i < 2 else '<f4', 'length': count}
                for i, name in enumerate(names)},
            'source_arrays': {name: {'path': str(root/(name+'.npy')), 'sha256': sha(root/(name+'.npy'))} for name in names},
            'coordinate_rounding_max_m': max(float(np.max(np.abs(np.load(root/(name+'.npy'), mmap_mode='r')-arrays[i]))) for i, name in enumerate(names) if i >= 2)}


def verified_sidecars(root, public, base):
    source = root/'point_indices'/'POINT_INDICES.json'
    sidecar = json.loads(source.read_text())
    for key in ['model', 'cells', 'captures']:
        if sidecar[key] != base[key]:
            raise ValueError('Point-index identity mismatch: '+key)
    if sidecar.get('complete') is not True or sidecar['dtype'] != 'little-endian uint32; no header; one cell-array index per source XY record':
        raise ValueError('Incomplete point-index sidecars or wrong dtype')
    cell_ids = np.load(root/'cell_ids.npy', mmap_mode='r')
    cell_sha = hashlib.sha256(np.asarray(cell_ids, dtype='<u4').tobytes()).hexdigest()
    if sidecar['cell_order_sha256'] != cell_sha:
        raise ValueError('Point-index cell order differs from packaged geometry')
    counts = np.zeros(base['cells'], dtype=np.int64)
    target_dir = public/'point_indices'; target_dir.mkdir(exist_ok=True)
    names = set()
    for part in sidecar['parts']:
        name = part['file']
        if name != Path(name).name or name in names:
            raise ValueError('Invalid or duplicate point-index filename')
        names.add(name)
        path = source.parent/name
        if path.stat().st_size != part['bytes'] or sha(path) != part['sha256']:
            raise ValueError('Point-index payload identity mismatch')
        raw = gzip.decompress(path.read_bytes())
        if len(raw) != part['points']*4 or hashlib.sha256(raw).hexdigest() != part['uncompressed_sha256']:
            raise ValueError('Decoded point-index identity mismatch')
        values = np.frombuffer(raw, dtype='<u4')
        if not len(values) or values.max() >= base['cells']:
            raise ValueError('Point-index outside occupied cell array')
        counts += np.bincount(values, minlength=base['cells'])
        target = target_dir/name
        if not target.exists() or sha(target) != part['sha256']:
            temp=target.with_suffix('.tmp'); shutil.copyfile(path,temp); temp.replace(target)
    if counts.sum() != base['captures'] or not np.array_equal(counts,np.load(root/'capture_counts.npy')):
        raise ValueError('Point-index memberships do not conserve cell counts')
    sidecar['public_base'] = 'point_indices/'
    return sidecar, sha(source)


def aggregation_source(root, mode, base, source_sha):
    ready_path=root/mode/'READY.json'; plan_path=root/mode/'PLAN.json'
    ready=json.loads(ready_path.read_text()); plan=json.loads(plan_path.read_text())
    if not ready.get('complete') or ready['mode'] != mode or ready['model'] != base['model']:
        raise ValueError('Aggregation receipt incomplete or wrong identity')
    if ready['axes'] != base['axis_count'] or ready['occupied_cells'] != base['cells'] or ready['recorded_captures_in_means'] != base['captures']:
        raise ValueError('Aggregation coverage differs from display')
    binding_hash=hashlib.sha256(json.dumps(plan['binding'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if binding_hash != ready['binding_sha256'] or binding_hash != plan['binding_sha256']:
        raise ValueError('Aggregation source binding differs')
    for name, expected_sha in [('PLAN.json',sha(plan_path)),('../'+mode+'.npy',source_sha),('../GEOMETRY.json',sha(root/'GEOMETRY.json'))]:
        if ready['files'][name]['sha256'] != expected_sha:
            raise ValueError('Aggregation receipt hash mismatch: '+name)
    return {'mean_path':str(root/(mode+'.npy')), 'mean_sha256':source_sha,
            'ready_path':str(ready_path),'ready_sha256':sha(ready_path),
            'plan_path':str(plan_path),'plan_sha256':sha(plan_path),
            'binding_sha256':binding_hash,'builder_code_sha256':plan['binding']['code_sha256'],
            'geometry_receipt_sha256':sha(root/'GEOMETRY.json')}


def manifest_base(root):
    style = json.loads(STYLE.read_text())
    assert style['model'] == MODEL and len(style['axes']) == AXES
    from matplotlib import colormaps
    palette = (colormaps['coolwarm'](np.arange(256))[:, :3] * 255).round().astype(np.uint8).tolist()
    return {
        'schema': 'axis-field-50m-v1', 'complete': False, 'model': MODEL,
        'axis_count': AXES, 'cells': 1345937, 'captures': 9570939,
        'crs': 'EPSG:2056', 'bounds': [2480000,1070000,2840000,1310000],
        'spacing_m': 50, 'width': 7200, 'height': 4800,
        'cell_key': '(floor(n/50)-21400)*7200+(floor(e/50)-49600)',
        'cell_order': 'ascending cell_key; south-up row-major grid',
        'score_dtype': '<f2', 'score_order': 'one score per occupied cell in geometry order',
        'axis_numbering': 'axis is 1-based; axis_zero_based is 0-based',
        'compression': 'independent gzip frame per axis; containers have no Content-Encoding; HTTP Range uses offset and bytes',
        'limits': [a['limit_abs'] for a in style['axes']], 'palette': palette,
        'colour_rule': 'coolwarm[ min(255, floor(256*clip(0.5+score/(2*limit),0,1))) ]',
        'colour_source': {'path': str(STYLE), 'sha256': sha(STYLE)},
        'observed': [], 'predicted': [], 'sources': {},
        'qualification': [
            'Fresh 50 m equal-recorded-capture means from all 2,112 released raw axes; no model refit or axis truncation.',
            'Painted only at actual recorded photograph positions using explicit cell-index sidecars; point size adapts to viewport.',
            'A point inherits its 50 m cell mean; this is not its individual capture score or evidence of 50 m prediction accuracy.',
            'Predicted values are means of the exact released intact-image-reference geographic predictions at recorded capture coordinates.',
            'Float16 is display encoding with per-axis error and clipping recorded; local float32 means and original scores are retained.',
            'Existing signed limits are fixed across measured/predicted modes and viewports; they came from the earlier 500 m display.',
            'Unsupported cells are absent. Current 500 m direction ranking remains a separate, explicitly labelled calculation.',
        ], 'code_sha256': sha(Path(__file__)),
    }


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--mode', choices=['observed','predicted','both'], default='both')
    p.add_argument('--workers', type=int, default=4); p.add_argument('--limit-bundles', type=int)
    args = p.parse_args(); root=args.root; public=root/'public'; (public/'scores').mkdir(parents=True,exist_ok=True)
    lock=(root/'.packager.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipts=root/'package_checkpoints'; receipts.mkdir(exist_ok=True)
    base=manifest_base(root); base['geometry']=geometry(root,public)
    mpath=public/'AXIS_FIELD.json'
    if mpath.exists():
        prior=json.loads(mpath.read_text())
        for key in ['model','code_sha256','colour_source','geometry']:
            assert prior[key]==base[key], 'Package binding changed: '+key
        base['observed']=prior['observed'];base['predicted']=prior['predicted'];base['sources']=prior['sources']
    base['point_indices'],base['point_indices_source_sha256']=verified_sidecars(root,public,base)
    limits=np.array(base['limits'])
    modes=['observed','predicted'] if args.mode=='both' else [args.mode]
    for mode in modes:
        source=root/(mode+'.npy'); x=np.load(source,mmap_mode='r')
        assert x.shape==(base['cells'],AXES) and x.dtype==np.float32
        source_sha=sha(source)
        base['sources'][mode]=aggregation_source(root,mode,base,source_sha)
        binding={'source_sha256':source_sha,'code_sha256':base['code_sha256'],'limits_sha256':base['colour_source']['sha256']}
        retained={c['file']:c for c in base[mode]};output=[]
        # Read 64 adjacent axes together; avoid 2,112 full row-major disk scans.
        for slab_start in range(0,AXES,64):
            block=None
            for first in range(slab_start,min(AXES,slab_start+64),8):
                if args.limit_bundles is not None and first//8>=args.limit_bundles:break
                name=f'{mode}_{first//8:04d}.bin'; path=public/'scores'/name; cp=receipts/(name+'.json')
                if cp.exists():
                    row=json.loads(cp.read_text()); assert row['binding']==binding
                    assert path.exists() and sha(path)==row['container']['sha256']
                    output.append(row['container']);continue
                if block is None:block=np.array(x[:,slab_start:min(AXES,slab_start+64)],dtype=np.float32,order='F')
                container=pack_columns(block[:,first-slab_start:first-slab_start+8],first,limits,path,args.workers)
                save_json(cp,{'binding':binding,'container':container});output.append(container)
                retained.update({c['file']:c for c in output})
                base[mode]=[retained[k] for k in sorted(retained)];save_json(mpath,base)
                print(json.dumps({'mode':mode,'axes_complete':first+8,'bytes':container['bytes'],'unix':time.time()}),flush=True)
            if args.limit_bundles is not None and len(output)>=args.limit_bundles:break
        retained.update({c['file']:c for c in output})
        base[mode]=[retained[k] for k in sorted(retained)];save_json(mpath,base)
    base['complete']=all(sum(len(c['frames']) for c in base[m])==AXES for m in ['observed','predicted']) and 'point_indices' in base
    save_json(mpath,base)
    print(json.dumps({'complete':base['complete'],'manifest':str(mpath),'sha256':sha(mpath)}),flush=True)


if __name__=='__main__':main()
