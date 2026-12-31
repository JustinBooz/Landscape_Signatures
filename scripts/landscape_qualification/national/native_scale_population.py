#!/usr/bin/env python3
"""Metadata-only bridge from the admitted H/Q captures to three native image banks.

No feature value is read.  A complete positional identity check is the fast path;
an exact image_uid join is used if any native manifest differs in row order.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path('/home/jubooz/landscape_signatures')
GP = ROOT / 'graph_pipeline'
OLD = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231/population')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_remaining_families_20261231/native_population')
ROWS = GP / 'outputs_v2_vitl_multilevel_axes_20261002/rows.parquet'
VITL = GP / 'outputs_v2_vitl/manifest.parquet'
INPUTS = GP / 'outputs_v2_vitl_multilevel_axes_20261002/inputs.json'
INVENTORY_RECEIPT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/receipts/inventory.done.json')
BANKS = {
    '7b_v2': (GP / 'outputs_v2_7b', 4096),
    'aim_v2': (GP / 'outputs_v2_aim', 4096),
    'vjepa2_v2': (GP / 'outputs_v2_vjepa2', 1664),
}
NROWS = 16_576_564
NCAPTURES = 2_829_796
NVIEWS = 5_047_131
MAX_READ = 18_000_000_000
MAX_RSS = 24 << 30
MAX_OUTPUT = 1 << 30
MIN_FREE = 40 << 30
MAX_WALL = 20 * 60
M_COLS = ['global_index', 'image_uid', 'sample_key', 'image_type', 'source_dataset', 'spatial_split']
R_COLS = ['global_index', 'capture_id', 'source_code', 'row_role', 'support_status', 'canonical_row', 'legacy_split']


def stamp(p):
    s = p.stat()
    return dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns, device=s.st_dev, inode=s.st_ino)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def guard(start, reads, additional=0):
    if reads + additional > MAX_READ:
        raise RuntimeError(f'metadata logical-read ceiling: {reads + additional} > {MAX_READ}')
    if time.monotonic() - start > MAX_WALL:
        raise RuntimeError('20-minute practical wall allowance reached')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 >= MAX_RSS:
        raise RuntimeError('24 GiB peak RSS ceiling reached')
    fs = os.statvfs(OUT)
    if fs.f_bavail * fs.f_frsize <= MIN_FREE:
        raise RuntimeError('40 GiB output-filesystem headroom floor reached')


def npcol(t, name, dtype=None):
    a = t[name].combine_chunks().to_numpy(zero_copy_only=False)
    return a.astype(dtype, copy=False) if dtype else a


def check_sources(old, start):
    assert old['status'] == 'safe_fit_descriptive_eligible_verified'
    assert old['strengthening']['status'] == 'passed'
    assert old['eligible']['rows'] == NCAPTURES and old['eligible']['views'] == NVIEWS
    for key in ('rows', 'capture_partition', 'captures', 'territory', 'c0', 'places', 'plan'):
        previous = old['identities'][key]
        now = stamp(Path(previous['path']))
        assert all(now[k] == previous[k] for k in ('bytes', 'mtime_ns', 'device', 'inode')), key
    assert old['protection']['native_track_rule'] == 'fit=0'
    assert old['protection']['territory_rule'] == 'train only'
    assert old['protection']['legacy_rule'] == 'every national native row legacy_split=0'
    production = json.loads(INVENTORY_RECEIPT.read_text())
    assert production['counts']['supported_views'] == 16_031_413
    for module in ('identity', 'schema'):
        assert sha(GP / f'explanatory_axes/multilevel/{module}.py') == production['code'][module]
    inp = json.loads(INPUTS.read_text())['manifest']
    assert stamp(VITL)['bytes'] == inp['bytes'] and stamp(VITL)['mtime_ns'] == inp['mtime_ns']
    bindings = {}
    for name, (directory, dim) in BANKS.items():
        man = directory / 'manifest.parquet'
        mmap = directory / 'embeddings_normed.mmap'
        side = directory / 'embeddings_normed_shape.json'
        marker = directory / 'V2_ALIGNMENT_ATTESTED.marker'
        m = json.loads(marker.read_text())
        shape = json.loads(side.read_text())
        assert m['schema'] == 'v2_alignment_attestation/v1' and m['variant'] == name
        assert m['n_rows'] == NROWS and m['manifest_size'] == man.stat().st_size
        assert m['manifest_mtime_ns'] == man.stat().st_mtime_ns
        assert shape == {'shape': [NROWS, dim], 'dtype': 'float16', 'complete': True}
        assert mmap.stat().st_size == NROWS * dim * 2
        bindings[name] = dict(manifest=stamp(man), marker=stamp(marker), marker_sha256=sha(marker),
                              shape_sidecar=stamp(side), shape_sha256=sha(side), feature=stamp(mmap))
    for path in (ROWS, VITL, *(v[0] / 'manifest.parquet' for v in BANKS.values())):
        f = pq.ParquetFile(path)
        assert f.metadata.num_rows == NROWS and f.metadata.num_row_groups == 16
    guard(start, 0)
    return bindings


def selected_view_mask(rows, capture_id):
    cid = npcol(rows, 'capture_id', np.int64)
    pos = np.searchsorted(capture_id, cid)
    ok = pos < len(capture_id)
    ok[ok] &= capture_id[pos[ok]] == cid[ok]
    good = ok & (npcol(rows, 'row_role', np.int8) == 0) & (npcol(rows, 'support_status', np.int8) == 0)
    if np.any(good):
        g = npcol(rows, 'global_index', np.int64)
        assert np.array_equal(npcol(rows, 'canonical_row', np.int64)[good], g[good])
        assert np.all(npcol(rows, 'legacy_split', np.int8)[good] == 0)
    return good, pos


def exact_same(a, b, col):
    x, y = a[col].combine_chunks(), b[col].combine_chunks()
    if x.null_count != y.null_count or x.null_count:
        return False
    return bool(pc.all(pc.equal(x, y)).as_py())


def positional_scan(capture_id, start, reads):
    """Compare every row of all four manifests; collect only admitted canonical views."""
    files = [pq.ParquetFile(p) for p in (ROWS, VITL, *(x[0] / 'manifest.parquet' for x in BANKS.values()))]
    positions, global_rows = [], []
    total_rows = 0
    selected = 0
    for group in range(16):
        tables = [files[0].read_row_group(group, columns=R_COLS),
                  *(f.read_row_group(group, columns=M_COLS) for f in files[1:])]
        rows, vitl, *native = tables
        n = rows.num_rows
        assert all(t.num_rows == n for t in tables)
        gid = npcol(rows, 'global_index', np.int64)
        assert np.array_equal(gid, np.arange(total_rows, total_rows + n, dtype=np.int64))
        for t in (vitl, *native):
            assert np.array_equal(npcol(t, 'global_index', np.int64), gid)
        for t in native:
            if not all(exact_same(vitl, t, c) for c in M_COLS[1:]):
                return None, dict(first_different_group=group, completed_rows=total_rows,
                                  selected_before_difference=selected), reads
        mask, pos = selected_view_mask(rows, capture_id)
        positions.append(pos[mask].astype(np.int32))
        global_rows.append(gid[mask].copy())
        selected += int(mask.sum())
        total_rows += n
        reads += sum(p.stat().st_size // 16 + 1 for p in (ROWS, VITL, *(x[0] / 'manifest.parquet' for x in BANKS.values())))
        guard(start, reads)
        print(json.dumps(dict(phase='positional_manifest', group=group + 1, rows=total_rows,
                              selected=selected, charged_logical_bytes=reads)), flush=True)
    assert total_rows == NROWS
    return (np.concatenate(positions), np.concatenate(global_rows)), None, reads


def fallback_join(capture_id, start, reads):
    """Exact image_uid join when positional equality fails; reject duplicates/missing rows.

    The source row scan is repeated only after a diagnosed positional mismatch.
    This retains selected canonical rows, never a silent common intersection.
    """
    additional = ROWS.stat().st_size + VITL.stat().st_size + sum((d / 'manifest.parquet').stat().st_size for d, _ in BANKS.values())
    guard(start, reads, additional)
    rf = pq.ParquetFile(ROWS)
    vf = pq.ParquetFile(VITL)
    cp, vg, keys, metadata = [], [], [], []
    offset = 0
    for group in range(16):
        rt = rf.read_row_group(group, columns=R_COLS)
        vt = vf.read_row_group(group, columns=M_COLS)
        assert rt.num_rows == vt.num_rows
        gids = npcol(rt, 'global_index', np.int64)
        assert np.array_equal(gids, np.arange(offset, offset + len(gids), dtype=np.int64))
        assert np.array_equal(npcol(vt, 'global_index', np.int64), gids)
        mask, pos = selected_view_mask(rt, capture_id)
        ix = np.flatnonzero(mask)
        cp.extend(pos[ix].tolist())
        vg.extend(gids[ix].tolist())
        cols = [vt[c].combine_chunks().take(pa.array(ix)).to_pylist() for c in M_COLS[1:]]
        keys.extend(cols[0])
        metadata.extend(zip(*cols[1:]))
        offset += len(gids)
        reads += (ROWS.stat().st_size + VITL.stat().st_size) // 16 + 2
        guard(start, reads)
    if len(keys) != NVIEWS or any(k is None for k in keys):
        raise RuntimeError(f'fallback source view count/null identity mismatch: {len(keys)}')
    lookup = {}
    for i, key in enumerate(keys):
        if key in lookup:
            raise RuntimeError(f'duplicate admitted ViT-L image_uid at views {lookup[key]}, {i}')
        lookup[key] = i
    mapped = {}
    for name, (directory, _) in BANKS.items():
        seen = np.zeros(len(keys), np.int8)
        dest = np.full(len(keys), -1, np.int64)
        f = pq.ParquetFile(directory / 'manifest.parquet')
        offset = 0
        for group in range(16):
            t = f.read_row_group(group, columns=M_COLS)
            gid = npcol(t, 'global_index', np.int64)
            assert np.array_equal(gid, np.arange(offset, offset + len(gid), dtype=np.int64))
            k = t['image_uid'].combine_chunks().to_pylist()
            other = [t[c].combine_chunks().to_pylist() for c in M_COLS[2:]]
            for j, uid in enumerate(k):
                at = lookup.get(uid)
                if at is None:
                    continue
                if seen[at]:
                    raise RuntimeError(f'{name} duplicate admitted image_uid at native row {gid[j]}')
                if tuple(a[j] for a in other) != metadata[at]:
                    raise RuntimeError(f'{name} admitted image_uid source/legacy metadata mismatch at row {gid[j]}')
                seen[at] = 1
                dest[at] = gid[j]
            offset += len(gid)
            reads += (directory / 'manifest.parquet').stat().st_size // 16 + 1
            guard(start, reads)
        if np.any(seen != 1):
            raise RuntimeError(f'{name} missing {int(np.count_nonzero(seen != 1))} admitted image_uid rows')
        mapped[name] = dest
        print(json.dumps(dict(phase='keyed_manifest', variant=name, matched=int(seen.sum()),
                              charged_logical_bytes=reads)), flush=True)
    return np.asarray(cp, np.int32), np.asarray(vg, np.int64), mapped, reads


def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / 'mapping.npz'
    receipt_path = OUT / 'receipt.json'
    if result_path.exists() or receipt_path.exists():
        if not (result_path.exists() and receipt_path.exists()):
            raise RuntimeError('partial authoritative output exists; inspect before retry')
        r = json.loads(receipt_path.read_text())
        if sha(result_path) != r['output']['sha256']:
            raise RuntimeError('existing mapping hash mismatch')
        print(json.dumps(dict(status='existing_verified', output=str(result_path))), flush=True)
        return
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['schema'] == 'native_scale_population_plan/1'
    old_path = OLD / 'admitted_population.json'
    old = json.loads(old_path.read_text())
    bindings = check_sources(old, start)
    roster_path = OLD / 'eligible.npz'
    assert all(stamp(roster_path)[k] == old['eligible'][k] for k in ('bytes', 'mtime_ns', 'device', 'inode'))
    assert sha(roster_path) == old['eligible']['sha256']
    with np.load(roster_path, allow_pickle=False) as z:
        eligible = {k: z[k].copy() for k in ('capture_id', 'cell_col', 'cell_row', 'source_code', 'block_id', 'n_views', 'dev_sample')}
    cid = eligible['capture_id']
    assert len(cid) == NCAPTURES and np.all(np.diff(cid) > 0)
    assert np.all(eligible['n_views'] > 0) and int(eligible['n_views'].sum()) == NVIEWS
    reads = roster_path.stat().st_size + INPUTS.stat().st_size + old_path.stat().st_size
    guard(start, reads)
    fast, different, reads = positional_scan(cid, start, reads)
    if fast is not None:
        cap_pos, vitl_row = fast
        native_rows = {k: vitl_row for k in BANKS}
        join = 'full positional equality: image_uid, sample_key, image_type, source_dataset, spatial_split'
    else:
        print(json.dumps(dict(phase='positional_difference', details=different)), flush=True)
        cap_pos, vitl_row, native_rows, reads = fallback_join(cid, start, reads)
        join = 'exact image_uid keyed join, with source and legacy metadata equality'
    assert len(cap_pos) == NVIEWS
    order = np.lexsort((vitl_row, cap_pos))
    cap_pos = cap_pos[order]
    vitl_row = vitl_row[order]
    counts = np.bincount(cap_pos, minlength=NCAPTURES)
    if not np.array_equal(counts, eligible['n_views']):
        bad = np.flatnonzero(counts != eligible['n_views'])
        raise RuntimeError(f'eligible capture view closure mismatch: {len(bad)} captures; first={bad[:10].tolist()}')
    offsets = np.empty(NCAPTURES + 1, np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    assert int(offsets[-1]) == NVIEWS and len(np.unique(vitl_row)) == NVIEWS
    arrays = dict(capture_id=cid, offsets=offsets, vitl_row=vitl_row,
                  cell_col=eligible['cell_col'], cell_row=eligible['cell_row'],
                  source_code=eligible['source_code'], block_id=eligible['block_id'],
                  n_views=eligible['n_views'], dev_sample=eligible['dev_sample'])
    for key, rows in native_rows.items():
        ordered = rows[order]
        assert len(ordered) == NVIEWS and len(np.unique(ordered)) == NVIEWS
        arrays['row_' + key] = ordered
    projected = sum(v.nbytes + 1024 for v in arrays.values())
    if projected > MAX_OUTPUT:
        raise RuntimeError(f'output estimate over 1 GiB: {projected}')
    tmp = OUT / 'mapping.npz.tmp'
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.stat().st_size < MAX_OUTPUT
    with np.load(tmp, allow_pickle=False) as z:
        assert len(z['capture_id']) == NCAPTURES and len(z['vitl_row']) == NVIEWS
        assert np.array_equal(z['offsets'][1:] - z['offsets'][:-1], z['n_views'])
        assert np.array_equal(z['capture_id'], cid)
        for key in BANKS:
            assert len(z['row_' + key]) == NVIEWS
    assert all(stamp(ROWS)[k] == old['identities']['rows'][k] for k in ('bytes', 'mtime_ns', 'device', 'inode'))
    assert all(stamp(VITL)[k] == json.loads(INPUTS.read_text())['manifest'][k]
               for k in ('bytes', 'mtime_ns'))
    for name, (directory, _) in BANKS.items():
        assert stamp(directory / 'manifest.parquet') == bindings[name]['manifest']
        assert stamp(directory / 'embeddings_normed.mmap') == bindings[name]['feature']
    guard(start, reads)
    os.replace(tmp, result_path)
    elapsed = time.monotonic() - start
    receipt = dict(schema='native_scale_population_receipt/1', status='metadata_admitted_feature_access_closed',
                   join=join, positional_difference=different,
                   population=dict(captures=NCAPTURES, views=NVIEWS,
                                   dev_sample_captures=int(np.count_nonzero(eligible['dev_sample'])),
                                   source_counts={str(i):int(np.count_nonzero(eligible['source_code'] == i)) for i in range(8)},
                                   min_views=int(counts.min()), max_views=int(counts.max())),
                   old_population=dict(receipt=stamp(old_path), eligible=old['eligible'], protection=old['protection'],
                                       reused_source_hashes={k:v['sha256'] for k,v in old['identities'].items()}),
                   bindings=dict(rows=stamp(ROWS), vitl_manifest=stamp(VITL), native=bindings),
                   output=dict(stamp(result_path), sha256=sha(result_path)),
                   resources=dict(elapsed_s=elapsed, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                  charged_logical_source_bytes=reads, logical_read_ceiling_bytes=MAX_READ,
                                  output_ceiling_bytes=MAX_OUTPUT, output_filesystem_free_bytes=os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize,
                                  physical_io_bytes='unmeasured'),
                   methods='No native feature values opened. Producer canonical supported rows are row_role=0, support_status=0; all eligible capture view counts reconciled. Feature access awaits root review.')
    save_json(receipt_path, receipt)
    print(json.dumps(dict(status=receipt['status'], captures=NCAPTURES, views=NVIEWS,
                          elapsed_s=elapsed, charged_logical_bytes=reads, output_bytes=result_path.stat().st_size)), flush=True)


if __name__ == '__main__':
    main()
