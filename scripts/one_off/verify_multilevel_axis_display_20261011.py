#!/usr/bin/env python3
"""Independent acceptance of the 50 m all-axis display export.

This verifier imports no producer implementation. It reconstructs geometry and
point ordering from released float64 metadata and capture IDs, compares every
display value against the local float32 means, and recomputes a deterministic
spatial/density/boundary panel from ORIGINAL released score rows on every axis.
Source file SHA bindings and identities are audited; rehashing the 120 GB raw
score source is optional because the reducer already hashed every source when
consumed. The independent panel reads original score files, never a producer
accumulator or checkpoint. Nothing is declared complete before all checks pass.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd

ROOT = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES, CAPTURES, CELLS = 2112, 9570939, 1345937
WEST, SOUTH, WIDTH, HEIGHT, SPACING = 2480000, 1070000, 7200, 4800, 50
GEOMETRY_ATOL_M = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def identity(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def check_file(path, row):
    require(Path(path).stat().st_size == row['bytes'], f'Wrong byte length: {path}')
    require(sha(path) == row['sha256'], f'Wrong SHA256: {path}')


def log(event, **fields):
    print(json.dumps(dict(event=event, unix=time.time(), **fields)), flush=True)


def safe_child(base, relative):
    p = (base / relative).resolve()
    require(p.is_relative_to(base.resolve()), 'Public path escapes export root')
    return p


def stored_npz_array(path, member):
    """Memory-map one stored NPY member without inflating/reading a whole shard."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member + '.npy')
        require(info.compress_type == zipfile.ZIP_STORED, 'Sample reader requires stored NPZ member')
        require(not info.flag_bits & 1, 'Encrypted archive is unsupported')
    with Path(path).open('rb') as f:
        f.seek(info.header_offset)
        local = f.read(30)
        require(local[:4] == b'PK\x03\x04', 'Bad ZIP local header')
        name_len, extra_len = struct.unpack_from('<HH', local, 26)
        start = info.header_offset + 30 + name_len + extra_len
        f.seek(start)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError('Unsupported embedded NPY version')
        offset = f.tell()
        require(not fortran, 'Expected row-major scores')
        require(offset + int(np.prod(shape)) * dtype.itemsize == start + info.file_size,
                'Embedded NPY byte length mismatch')
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape)


def reconstruct_geometry(metadata_path):
    table = pd.read_parquet(metadata_path, columns=['capture_id', 'capture_e', 'capture_n', 'capture_supported'])
    require(table.capture_id.is_unique and table.capture_id.notna().all(), 'Duplicate or missing metadata IDs')
    require(table.capture_supported.notna().all(), 'Missing metadata support')
    ids = table.capture_id.to_numpy()
    east, north = table.capture_e.to_numpy(), table.capture_n.to_numpy()
    require(ids.dtype == np.int64 and east.dtype == north.dtype == np.float64,
            'Unexpected original metadata dtypes')
    require(ids.min() >= 0, 'Negative metadata capture ID')
    size = int(ids.max()) + 1
    valid = table.capture_supported.to_numpy() & np.isfinite(east) & np.isfinite(north)
    ids, east, north = ids[valid], east[valid], north[valid]
    require(len(ids) == CAPTURES and ids.min() >= 0, 'Wrong supported capture population')
    # Independent origin-relative calculation; no float32 display coordinates.
    columns = np.floor((east - WEST) / SPACING).astype(np.int64)
    rows = np.floor((north - SOUTH) / SPACING).astype(np.int64)
    require(((columns >= 0) & (columns < WIDTH) & (rows >= 0) & (rows < HEIGHT)).all(), 'Coordinate outside grid')
    keys = (rows * WIDTH + columns).astype(np.uint32)
    unique, group, counts = np.unique(keys, return_inverse=True, return_counts=True)
    require(len(unique) == CELLS, 'Wrong occupied-cell population')
    mean_e = np.bincount(group, weights=east, minlength=len(unique)) / counts
    mean_n = np.bincount(group, weights=north, minlength=len(unique)) / counts
    id_group = np.full(size, np.iinfo(np.uint32).max, np.uint32)
    id_e, id_n = np.full(size, np.nan), np.full(size, np.nan)
    id_group[ids], id_e[ids], id_n[ids] = group, east, north
    rounded_keys = (np.floor((north.astype(np.float32).astype(np.float64)-SOUTH)/SPACING).astype(np.int64)*WIDTH
                    + np.floor((east.astype(np.float32).astype(np.float64)-WEST)/SPACING).astype(np.int64))
    boundary_groups = np.unique(group[keys != rounded_keys])
    return dict(ids=ids, keys=unique, group=group, counts=counts, mean_e=mean_e, mean_n=mean_n,
                id_group=id_group, id_e=id_e, id_n=id_n, boundary_groups=boundary_groups,
                float32_assignment_changes=int(np.count_nonzero(keys != rounded_keys)))


def verify_geometry(root, manifest, original):
    receipt = json.loads((root / 'GEOMETRY.json').read_text())
    require(receipt['binding']['model'] == MODEL and receipt['binding']['axes'] == AXES, 'Geometry model mismatch')
    expected = dict(cell_ids=original['keys'], capture_counts=original['counts'],
                    mean_e=original['mean_e'], mean_n=original['mean_n'],
                    capture_id_to_cellindex=original['id_group'])
    errors = {}
    for name, value in expected.items():
        path = root / (name + '.npy')
        check_file(path, receipt['files'][name])
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        require(array.shape == value.shape, f'Geometry shape mismatch: {name}')
        if name in ('mean_e', 'mean_n'):
            errors[name] = float(np.max(np.abs(array-value)))
            require(errors[name] <= GEOMETRY_ATOL_M, f'Centroid mismatch: {name}')
        else:
            require(np.array_equal(array, value), f'Geometry reconstruction mismatch: {name}')
    packed = manifest['geometry']; path = safe_child(root/'public', packed['file'])
    check_file(path, packed)
    raw = gzip.decompress(path.read_bytes())
    require(len(raw) == packed['raw_bytes'] == CELLS * 16, 'Packed geometry byte count mismatch')
    for i, name in enumerate(('cell_ids', 'capture_counts', 'mean_e', 'mean_n')):
        layout = packed['layout'][name]
        dtype = '<u4' if i < 2 else '<f4'
        require(layout == dict(offset=i*CELLS*4, dtype=dtype, length=CELLS), 'Wrong geometry layout')
        local = np.load(root/(name+'.npy'), mmap_mode='r')
        require(raw[i*CELLS*4:(i+1)*CELLS*4] == np.asarray(local, dtype=dtype).tobytes(),
                'Packed geometry differs from local source')
        require(sha(packed['source_arrays'][name]['path']) == packed['source_arrays'][name]['sha256'],
                'Packed geometry source SHA mismatch')
    return dict(all_original_capture_membership=True, all_cell_counts=True,
                all_centroids=True, centroid_tolerance_m=GEOMETRY_ATOL_M,
                maximum_centroid_difference_m=errors, all_encoded_geometry_bytes=True,
                float32_assignment_changes=original['float32_assignment_changes'])


def select_panel(original):
    """Spatial strata plus count extremes/quantiles and coordinate-boundary cases."""
    keys, counts = original['keys'], original['counts']
    c, r = keys.astype(np.int64) % WIDTH, keys.astype(np.int64) // WIDTH
    selected, reasons = set(), {}
    def add(i, reason):
        i = int(i); selected.add(i); reasons.setdefault(i, []).append(reason)
    for row in range(8):
        for col in range(8):
            candidates = np.flatnonzero((r*8//HEIGHT == row) & (c*8//WIDTH == col))
            if len(candidates):
                dist = (r[candidates]-(row+.5)*HEIGHT/8)**2 + (c[candidates]-(col+.5)*WIDTH/8)**2
                add(candidates[np.argmin(dist)], f'spatial_8x8_{row}_{col}')
    order = np.lexsort((keys, counts))
    for q in (0, .10, .25, .50, .75, .90, .95, .99, .999, 1):
        add(order[int(q*(len(order)-1))], f'capture_count_quantile_{q}')
    boundary = original['boundary_groups']
    for i in np.linspace(0, len(boundary)-1, min(16, len(boundary))).astype(int):
        add(boundary[i], 'float32_boundary_assignment')
    panel = np.array(sorted(selected), np.int64)
    return panel, [{'cell_index': int(i), 'cell_id': int(keys[i]), 'captures': int(counts[i]),
                    'reasons': reasons[int(i)]} for i in panel]


def verify_sources(root, manifest, rehash_all=False):
    plans, summaries = {}, {}
    for mode in ('observed', 'predicted'):
        directory = root / mode
        plan_path, ready_path = directory/'PLAN.json', directory/'READY.json'
        plan, ready = json.loads(plan_path.read_text()), json.loads(ready_path.read_text())
        binding = plan['binding']
        require(canonical_sha(binding) == plan['binding_sha256'] == ready['binding_sha256'], 'Broken source binding')
        require(ready['complete'] and ready['model'] == binding['model'] == MODEL, 'Source aggregation incomplete')
        require(binding['mode'] == ready['mode'] == mode and binding['axes'] == AXES, 'Wrong source mode/axes')
        require(ready['occupied_cells'] == CELLS and ready['recorded_captures_in_means'] == CAPTURES,
                'Source aggregation population mismatch')
        require(binding['code_sha256'] == sha(Path(__file__).with_name('build_multilevel_axis_display_50m_20261011.py')),
                'Producer code differs from bound code')
        for key in ('manifest', 'metadata', 'styled_maps'):
            require(sha(binding[key]) == binding[key+'_sha256'], 'Original release binding changed: '+key)
        for relative, row in ready['files'].items():
            check_file(directory / relative, row)
        expected_source = dict(mean_path=str(root/(mode+'.npy')),
                               mean_sha256=ready['files']['../'+mode+'.npy']['sha256'],
                               ready_path=str(ready_path), ready_sha256=sha(ready_path),
                               plan_path=str(plan_path), plan_sha256=sha(plan_path),
                               binding_sha256=plan['binding_sha256'],
                               builder_code_sha256=binding['code_sha256'],
                               geometry_receipt_sha256=sha(root/'GEOMETRY.json'))
        require(manifest['sources'][mode] == expected_source, 'Public manifest source binding mismatch')
        for entry in binding['shards']:
            require(identity(entry['shard']) == entry['shard_identity'], 'Capture shard identity changed')
            require(sha(entry['shard']) == entry['shard_sha256'], 'Capture shard SHA changed')
            if mode == 'observed':
                require(identity(entry['mean']) == entry['mean_identity'], 'Observed cache identity changed')
                require(sha(entry['receipt']) == entry['receipt_sha256'], 'Observed cache receipt changed')
                cache = json.loads(Path(entry['receipt']).read_text())
                require(cache['sha256'] == entry['mean_sha256'], 'Cached mean full-SHA binding mismatch')
                require(Path(entry['original_mean']).resolve() == Path(cache['source']['path']).resolve(),
                        'Original mean differs from cache binding')
                require(identity(entry['original_mean']) == {k: cache['source'][k] for k in ('bytes','mtime_ns')},
                        'Original mean identity changed')
                if rehash_all:
                    require(sha(entry['original_mean']) == entry['mean_sha256'], 'Original mean full SHA mismatch')
            else:
                require(identity(entry['prediction']) == entry['prediction_identity'], 'Prediction source identity changed')
                require(len(entry['prediction_sha256']) == 64, 'Unbound prediction source')
                if rehash_all:
                    require(sha(entry['prediction']) == entry['prediction_sha256'], 'Prediction full SHA mismatch')
        plans[mode] = plan
        summaries[mode] = dict(plan_sha256=sha(plan_path), ready_sha256=sha(ready_path),
                               binding_sha256=plan['binding_sha256'],
                               mean_sha256=ready['files']['../'+mode+'.npy']['sha256'],
                               shards=len(binding['shards']))
    require(plans['observed']['binding']['metadata_sha256'] == plans['predicted']['binding']['metadata_sha256'],
            'Different observed/predicted metadata')
    return plans, dict(modes=summaries, all_producer_output_hashes=True,
                       all_small_release_hashes=True, all_raw_source_identities=True,
                       all_raw_source_full_hash_bindings=True,
                       raw_source_full_sha256_recomputed=rehash_all,
                       qualification=('Producer verified full raw source hashes on consumption; independent verifier '
                                      'checks these bindings and identities, then reads selected ORIGINAL raw rows. '
                                      'Optional --rehash-all-sources repeats every original source hash.'))


def verify_numeric_panel(root, plans, original):
    panel, descriptions = select_panel(original)
    index = np.full(CELLS, -1, np.int32); index[panel] = np.arange(len(panel))
    captured_ids = []
    results = {}
    for mode in ('observed', 'predicted'):
        sums = np.zeros((len(panel), AXES), np.float64)
        count = np.zeros(len(panel), np.int64)
        touched, rows_read = 0, 0
        for shard in plans[mode]['binding']['shards']:
            with np.load(shard['shard'], allow_pickle=False) as z:
                ids = z['capture_id']
            groups = original['id_group'][ids]
            require((groups < CELLS).all(), 'Original score row absent from metadata')
            assigned = index[groups]
            rows = np.flatnonzero(assigned >= 0)
            if not len(rows):
                continue
            if mode == 'observed':
                source = shard['original_mean']; scores = np.load(source, mmap_mode='r', allow_pickle=False)
                expected_dtype = np.float32
                captured_ids.append(ids[rows])
            else:
                source = shard['prediction']; scores = stored_npz_array(source, 'scores')
                with np.load(source, allow_pickle=False) as z:
                    require(np.array_equal(z['capture_id'], ids), 'Original predicted capture order mismatch')
                expected_dtype = np.float16
            before = identity(source)
            require(scores.shape == (len(ids), AXES) and scores.dtype == expected_dtype, 'Original score shape/dtype mismatch')
            chosen = np.asarray(scores[rows], dtype=np.float64)
            require(np.isfinite(chosen).all(), 'Nonfinite original selected scores')
            # Independent direct indexed summation, no CSR producer reduction.
            np.add.at(sums, assigned[rows], chosen)
            np.add.at(count, assigned[rows], 1)
            rows_read += len(rows); touched += 1
            del scores, chosen
            require(identity(source) == before, 'Original source changed during panel read')
        require(np.array_equal(count, original['counts'][panel]), 'Panel capture counts differ')
        expected64 = sums/count[:, None]
        expected = expected64.astype(np.float32)
        actual = np.load(root/(mode+'.npy'), mmap_mode='r')[panel]
        error = np.abs(actual.astype(np.float64)-expected64)
        # Float64 reductions of bounded float32/float16 scores are exact here;
        # final float32 rounding should match bit for bit.
        require(np.array_equal(actual, expected), f'{mode} means fail original-row recomputation')
        results[mode] = dict(cells=len(panel), axes=AXES, original_rows_read=rows_read,
                             original_shards_touched=touched, all_float32_means_bit_exact=True,
                             max_float32_rounding_error=float(error.max()))
        log('original_row_panel_verified', mode=mode, **results[mode])
    return dict(selector='deterministic 8x8 spatial strata + capture-count quantiles/extremes + 16 float32 boundary cells',
                selected_cells=descriptions, selected_capture_ids_sha256=digest_bytes(np.sort(np.concatenate(captured_ids)).astype('<i8').tobytes()),
                modes=results, qualification='Independent numerical reconstruction is a stated panel; every packaged value is separately checked against full local means.')


def verify_point_indices(root, manifest, original, plans):
    receipt = manifest['point_indices']
    require(receipt['complete'] and receipt['model'] == MODEL, 'Point index manifest incomplete/wrong model')
    require(sha(root/'point_indices/POINT_INDICES.json') == manifest['point_indices_source_sha256'], 'Point index receipt SHA mismatch')
    original_receipt = json.loads((root/'point_indices/POINT_INDICES.json').read_text())
    require(receipt == dict(original_receipt, public_base='point_indices/'), 'Embedded point receipt differs')
    require(digest_bytes(original['keys'].astype('<u4').tobytes()) == receipt['cell_order_sha256'], 'Point index cell order mismatch')
    points_path = Path(receipt['source_xy_receipt'])
    require(sha(points_path) == receipt['source_xy_receipt_sha256'], 'Source XY receipt changed')
    source = json.loads(points_path.read_text()); source_root = points_path.parent.parent
    xy_parts = {x['file']: x for x in source['parts']}
    ordered_ids = []
    for shard in plans['observed']['binding']['shards']:
        with np.load(shard['shard'], allow_pickle=False) as z:
            ordered_ids.append(z['capture_id'])
    ids = np.concatenate(ordered_ids); del ordered_ids
    require(len(ids) == CAPTURES and len(np.unique(ids)) == CAPTURES, 'Capture ordering is not a permutation')
    require(digest_bytes(ids.astype('<i8').tobytes()) == receipt['native_capture_order_sha256'], 'Capture order digest mismatch')
    east, north = original['id_e'][ids].astype('<f4'), original['id_n'][ids].astype('<f4')
    strip = np.floor((east-WEST)/2500).astype(np.int64)
    require(((strip >= 0) & (strip < 144)).all(), 'Point strip outside extent')
    # Select each strip from original append order; no reuse of producer's sort.
    manifest_parts = {r['source_xy_file']: r for r in receipt['parts']}
    counts = np.zeros(CELLS, np.int64)
    processed = set()
    for strip_id in range(144):
        rows = np.flatnonzero(strip == strip_id)
        if len(rows) > 250000:
            rows = rows[np.argsort(north[rows], kind='stable')]
        for part, start in enumerate(range(0, len(rows), 250000)):
            chosen = rows[start:start+250000]
            name = f'points/xy_{strip_id:03}_{part:02}.bin.gz'
            row = manifest_parts[name]; source_row = xy_parts[name]
            path = source_root/name
            check_file(path, source_row)
            require(row['source_xy_sha256'] == source_row['sha256'], 'Point source SHA does not match sidecar')
            raw_xy = gzip.decompress(path.read_bytes())
            expected_xy = np.column_stack((east[chosen], north[chosen])).astype('<f4').tobytes()
            require(raw_xy == expected_xy, 'Point coordinate/order reconstruction differs')
            sidecar = root/'point_indices'/row['file']
            check_file(sidecar, row)
            check_file(safe_child(root/'public', receipt['public_base']+row['file']), row)
            raw = gzip.decompress(sidecar.read_bytes())
            require(len(raw) == len(chosen)*4, 'Point sidecar size mismatch')
            require(digest_bytes(raw) == row['uncompressed_sha256'], 'Point sidecar decoded SHA mismatch')
            expected = original['id_group'][ids[chosen]].astype('<u4')
            require(raw == expected.tobytes(), 'Point sidecar index differs from original coordinate grouping')
            require(row['capture_ids_sha256'] == digest_bytes(ids[chosen].astype('<i8').tobytes()), 'Part capture IDs hash mismatch')
            require(row['points'] == source_row['points'] == len(chosen), 'Part count mismatch')
            counts += np.bincount(expected, minlength=CELLS)
            processed.add(name)
    require(processed == set(manifest_parts) == set(xy_parts), 'Point parts incomplete/duplicated')
    require(np.array_equal(counts, original['counts']), 'Point sidecars fail cell count conservation')
    return dict(parts=len(processed), captures=int(counts.sum()), all_compressed_hashes=True,
                all_XY_bytes_reconstructed=True, all_cell_index_bytes_reconstructed=True,
                all_cell_counts_conserved=True, assignment_source='original float64 capture metadata')


def verify_payload(root, manifest):
    public = root/'public'; limits = np.asarray(manifest['limits'])
    require(limits.shape == (AXES,) and (limits > 0).all() and np.isfinite(limits).all(), 'Invalid signed colour limits')
    style = json.loads(Path(manifest['colour_source']['path']).read_text())
    require(sha(manifest['colour_source']['path']) == manifest['colour_source']['sha256'], 'Colour source SHA changed')
    require(style['model'] == MODEL and limits.tolist() == [a['limit_abs'] for a in style['axes']], 'Original limits changed')
    from matplotlib import colormaps
    require(manifest['palette'] == (colormaps['coolwarm'](np.arange(256))[:,:3]*255).round().astype(np.uint8).tolist(), 'Palette changed')
    results = {}
    for mode in ('observed','predicted'):
        means = np.load(root/(mode+'.npy'), mmap_mode='r')
        require(means.shape == (CELLS,AXES) and means.dtype == np.float32, 'Wrong local means shape/dtype')
        axis_seen = []; maximum_error = 0.; maximum_ratio = 0.; max_bins = 0; total_bytes = 0
        # Slab traversal avoids rescanning a 11.4 GB row-major source for each axis.
        slab_start, slab = -1, None
        for container in manifest[mode]:
            path = safe_child(public, container['file']); check_file(path,container)
            require(path.stat().st_size < 24 * 1024**2, 'Host-size limit exceeded')
            require(1 <= len(container['frames']) <= 8, 'Invalid container axis count')
            previous_end = 0
            with path.open('rb') as f:
                for frame in container['frames']:
                    j = frame['axis_zero_based']; axis_seen.append(j)
                    require(frame['axis'] == j+1 and 0 <= j < AXES, 'Axis numbering mismatch')
                    require(frame['offset'] == previous_end and frame['bytes'] > 0, 'Range gap/overlap')
                    previous_end += frame['bytes']
                    require(previous_end <= container['bytes'], 'Range exceeds container')
                    f.seek(frame['offset']); compressed=f.read(frame['bytes'])
                    require(digest_bytes(compressed) == frame['sha256'], 'Compressed frame SHA mismatch')
                    raw=gzip.decompress(compressed)
                    require(len(raw) == frame['raw_bytes'] == CELLS*2, 'Raw score byte length mismatch')
                    require(digest_bytes(raw) == frame['decoded_sha256'], 'Decoded frame SHA mismatch')
                    if j//64*64 != slab_start:
                        slab_start=j//64*64
                        slab=np.array(means[:,slab_start:min(AXES,slab_start+64)], order='F')
                    original=slab[:,j-slab_start]
                    require(np.isfinite(original).all(), 'Nonfinite source mean')
                    encoded=np.frombuffer(raw,dtype='<f2'); decoded=encoded.astype(np.float32)
                    require(np.isfinite(decoded).all() and raw == original.astype('<f2').tobytes(), 'Encoded score differs from source mean')
                    error=np.abs(decoded.astype(np.float64)-original)
                    limit=limits[j]
                    def bins(x):
                        return np.clip(np.floor((np.clip(x.astype(np.float64)/limit,-1,1)+1)*128),0,255).astype(np.int16)
                    delta=np.abs(bins(decoded)-bins(original)); maximum_error=max(maximum_error,float(error.max()))
                    maximum_ratio=max(maximum_ratio,float(error.max()/limit)); max_bins=max(max_bins,int(delta.max()))
                    expected=dict(valid_cells=CELLS,missing_cells=0,min=float(original.min()),max=float(original.max()),
                                  clipped_cells=int(np.count_nonzero(np.abs(original)>limit)),
                                  clipped_fraction=float(np.mean(np.abs(original)>limit)),
                                  float16_max_absolute_error=float(error.max()),
                                  float16_max_error_over_colour_limit=float(error.max()/limit),
                                  max_palette_bin_difference=int(delta.max()),changed_palette_bins=int(np.count_nonzero(delta)))
                    for key,value in expected.items():
                        require(frame[key] == value, f'Frame metric mismatch: {mode} axis {j} {key}')
            require(previous_end == container['bytes'], 'Unaccounted container bytes')
            total_bytes+=container['bytes']
            if len(axis_seen)%128==0:
                log('display_frames_verified',mode=mode,axes=len(axis_seen),total=AXES)
        require(axis_seen == list(range(AXES)), 'Axes missing, duplicated or out of order')
        results[mode]=dict(axes=AXES,cells_per_axis=CELLS,containers=len(manifest[mode]),compressed_bytes=total_bytes,
                           all_range_frames_decoded=True,all_float16_values_exactly_match_local_means=True,
                           all_frame_metrics_recomputed=True,float16_max_absolute_error=maximum_error,
                           float16_max_error_over_colour_limit=maximum_ratio,max_palette_bin_difference=max_bins)
    return dict(modes=results,fixed_original_signed_limits=True,shared_coolwarm_palette=True)


def self_test():
    global AXES, CELLS
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'source.npz'
        values=np.arange(36,dtype=np.float16).reshape(6,6)
        np.savez(path,scores=values,other=np.ones(2))
        mapped=stored_npz_array(path,'scores')
        require(np.array_equal(mapped[[0,3,5]],values[[0,3,5]]),'Stored NPZ row seek failed')
        del mapped
        payload=gzip.compress(np.array([-1,0,1],dtype='<f2').tobytes(),mtime=0)
        combined=payload+gzip.compress(np.array([2,3,4],dtype='<f2').tobytes(),mtime=0)
        require(gzip.decompress(combined[:len(payload)])==np.array([-1,0,1],dtype='<f2').tobytes(),'Frame range failed')
        require(np.floor((np.array([2480049.99,2480050.])-WEST)/50).tolist()==[0,1],'Native boundary check failed')
        try:
            safe_child(Path(td),'../escape')
        except ValueError:
            pass
        else:
            raise AssertionError('Path traversal accepted')
        # A small complete two-mode payload exercises acceptance and ensures
        # self-consistent manifests cannot hide a range shift or wrong means.
        from matplotlib import colormaps
        fixture=Path(td)/'fixture'; (fixture/'public').mkdir(parents=True)
        limits=[1.,.25]; values=np.array([[-2.,-.253],[0.,0.],[.008,.12],[2.,.7]],np.float32)
        style=fixture/'style.json'; style.write_text(json.dumps(dict(model=MODEL,axes=[dict(limit_abs=x) for x in limits])))
        manifest=dict(limits=limits,colour_source=dict(path=str(style),sha256=sha(style)),
                      palette=(colormaps['coolwarm'](np.arange(256))[:,:3]*255).round().astype(np.uint8).tolist())
        for mode in ('observed','predicted'):
            np.save(fixture/(mode+'.npy'),values)
            data=bytearray();frames=[]
            for j in range(2):
                v=values[:,j]; raw=v.astype('<f2').tobytes(); packed=gzip.compress(raw,mtime=0)
                back=np.frombuffer(raw,dtype='<f2').astype(np.float32)
                error=np.abs(back.astype(np.float64)-v)
                def bins(x):
                    return np.minimum(255,np.floor(256*np.clip(.5+x.astype(np.float64)/(2*limits[j]),0,1))).astype(np.int16)
                delta=np.abs(bins(v)-bins(back))
                frames.append(dict(axis=j+1,axis_zero_based=j,offset=len(data),bytes=len(packed),
                                   raw_bytes=len(raw),sha256=digest_bytes(packed),decoded_sha256=digest_bytes(raw),
                                   valid_cells=4,missing_cells=0,min=float(v.min()),max=float(v.max()),
                                   clipped_cells=int((np.abs(v)>limits[j]).sum()),clipped_fraction=float((np.abs(v)>limits[j]).mean()),
                                   float16_max_absolute_error=float(error.max()),float16_max_error_over_colour_limit=float(error.max()/limits[j]),
                                   max_palette_bin_difference=int(delta.max()),changed_palette_bins=int((delta!=0).sum())))
                data.extend(packed)
            container=fixture/'public'/(mode+'.bin');container.write_bytes(data)
            manifest[mode]=[dict(file=container.name,bytes=len(data),sha256=sha(container),frames=frames)]
        old_axes,old_cells=AXES,CELLS
        try:
            AXES,CELLS=2,4
            accepted=verify_payload(fixture,manifest)
            require(accepted['modes']['observed']['axes']==2,'Complete fixture not verified')
            manifest['observed'][0]['frames'][1]['offset']+=1
            try:
                verify_payload(fixture,manifest)
            except ValueError as exc:
                require('Range gap/overlap' in str(exc),'Wrong failure for shifted frame')
            else:
                raise AssertionError('Shifted byte range accepted')
            manifest['observed'][0]['frames'][1]['offset']-=1
            changed=values.copy();changed[0,0]=-1.5;np.save(fixture/'observed.npy',changed)
            try:
                verify_payload(fixture,manifest)
            except ValueError as exc:
                require('Encoded score differs' in str(exc),'Wrong failure for corrupted mean')
            else:
                raise AssertionError('Wrong display mean accepted')
        finally:
            AXES,CELLS=old_axes,old_cells
    print('PASS verifier known answers: ZIP/NPY row seek, isolated gzip range, native boundary, path containment; valid two-mode payload accepted, shifted range and wrong mean rejected',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--rehash-all-sources',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    started=time.monotonic(); root=args.root; manifest_path=root/'public/AXIS_FIELD.json'
    manifest_bytes=manifest_path.read_bytes(); manifest=json.loads(manifest_bytes)
    require(manifest['complete'] and manifest['model']==MODEL,'Public export incomplete/wrong model')
    require(manifest['axis_count']==AXES and manifest['cells']==CELLS and manifest['captures']==CAPTURES,'Public export population mismatch')
    require(manifest['code_sha256']==sha(Path(__file__).with_name('package_multilevel_axis_display_20261011.py')),'Packager code changed')
    verifier_sha=sha(__file__)
    frozen_paths=[root/(name+'.npy') for name in ('observed','predicted','cell_ids','capture_counts','mean_e','mean_n','capture_id_to_cellindex')]
    frozen_paths += [root/'GEOMETRY.json',root/'AXIS_STYLE.json',root/'point_indices/POINT_INDICES.json']
    frozen_paths += [root/mode/name for mode in ('observed','predicted') for name in ('PLAN.json','READY.json')]
    frozen_paths += [safe_child(root/'public',manifest['geometry']['file'])]
    frozen_paths += [safe_child(root/'public',c['file']) for mode in ('observed','predicted') for c in manifest[mode]]
    frozen_paths += [safe_child(root/'public',manifest['point_indices']['public_base']+p['file']) for p in manifest['point_indices']['parts']]
    frozen_identities={str(path):identity(path) for path in frozen_paths}
    plans,sources=verify_sources(root,manifest,args.rehash_all_sources)
    log('source_bindings_verified')
    original=reconstruct_geometry(plans['observed']['binding']['metadata'])
    geometry=verify_geometry(root,manifest,original); log('geometry_verified',**geometry)
    panel=verify_numeric_panel(root,plans,original)
    points=verify_point_indices(root,manifest,original,plans); log('point_indices_verified',**points)
    del original
    payload=verify_payload(root,manifest)
    require(manifest_path.read_bytes()==manifest_bytes,'Manifest changed during verification')
    require(sha(__file__)==verifier_sha,'Verifier code changed during verification')
    for path, frozen in frozen_identities.items():
        require(identity(path)==frozen,'Verified artifact changed during acceptance: '+path)
    for mode,plan in plans.items():
        binding=plan['binding']
        require(identity(binding['metadata'])==binding['metadata_identity'],'Original metadata changed during verification')
        for entry in binding['shards']:
            if mode=='observed':
                require(identity(entry['original_mean'])=={k:entry['source'][k] for k in ('bytes','mtime_ns')},'Original observed source changed during verification')
            else:
                require(identity(entry['prediction'])==entry['prediction_identity'],'Original predicted source changed during verification')
    receipt=dict(schema='axis-display-independent-acceptance-v1',complete=True,model=MODEL,
                  manifest_sha256=digest_bytes(manifest_bytes),manifest_bytes=len(manifest_bytes),
                  verifier_code_sha256=verifier_sha,finished_unix=time.time(),seconds=time.monotonic()-started,
                  scope='All geometry, point mappings, encoded display values, frame ranges, metrics and artifact hashes; independent original-row means on a deterministic spatial/density/boundary panel across every axis.',
                  checks=dict(source_bindings=sources,geometry=geometry,original_row_panel=panel,point_indices=points,payload=payload),
                  limitations=['Numerical raw-score reconstruction is a stated panel, not a second complete national reduction.',
                               'Receipt validates numerical/display data; independent browser integration and visual acceptance remain downstream.',
                               '50 m is display aggregation support, not a claim of model inference accuracy or landscape meaning.'])
    target=root/'public/VERIFIED.json'; temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n'); temporary.replace(target)
    log('accepted',receipt=str(target),sha256=sha(target),manifest_sha256=receipt['manifest_sha256'],seconds=receipt['seconds'])


if __name__=='__main__':
    main()
