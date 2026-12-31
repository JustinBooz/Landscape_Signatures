#!/usr/bin/env python3
"""Independent small-fixture arithmetic review for the native scale companion.

The default path opens the admitted mapping, saved fixtures and work moments.
The explicitly admitted --raw-crossbatch option rereads only the exact shared
group source rows, within its cumulative 100 MiB allowance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

E = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_remaining_families_20261231')
W = Path('/media/jubooz/DISK_1/landscape_native_scale_work_20261231')
OUT = E / 'independent'
VARIANTS = ('7b_v2', 'aim_v2', 'vjepa2_v2')
MAX_INPUT_BYTES = 750_000_000
MAX_CUMULATIVE_RAW_BYTES = 100 * 1024 * 1024
_mapping_cache = None
_mapping_digest = None


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require_small(paths):
    sizes = {str(p): p.stat().st_size for p in paths}
    if sum(sizes.values()) > MAX_INPUT_BYTES:
        raise RuntimeError(f'Input extent exceeds review allowance: {sum(sizes.values())} bytes')
    return sizes


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def mapping_once(path):
    global _mapping_cache, _mapping_digest
    if _mapping_cache is None:
        _mapping_digest = sha(path)
        _mapping_cache = load_npz(path)
    return _mapping_cache, _mapping_digest


def error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError(f'shape mismatch: {a.shape} != {b.shape}')
    d = np.abs(a - b)
    return {'max_abs': float(np.max(d)) if d.size else 0.,
            'max_rel': float(np.max(d / np.maximum(np.abs(a), 1e-15))) if d.size else 0.}


def check_close(a, b, atol, rtol, label):
    metrics = error(a, b)
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        raise AssertionError(f'{label} mismatch: {metrics}')
    return metrics


def encoded_key(mapping, z):
    return ((((mapping['cell_row'][z].astype(np.int64) * 702 +
               mapping['cell_col'][z].astype(np.int64)) * 8 +
              mapping['source_code'][z].astype(np.int64)) * 100_000_000 +
             mapping['block_id'][z].astype(np.int64)) * 2 +
            (mapping['n_views'][z] == 1))


def main(variant, raw_crossbatch):
    if variant not in VARIANTS:
        raise ValueError(variant)
    mpath = E / 'native_population/mapping.npz'
    rpath = E / 'native_population/receipt.json'
    f0 = E / 'native_run' / variant / 'first_batch_oracle.npz'
    c0 = E / 'native_run' / variant / 'crossbatch_0000.npz'
    c1 = E / 'native_run' / variant / 'crossbatch_0001.npz'
    npath, meanpath, m2path = (W / variant / x for x in ('n.npy', 'mean.npy', 'm2.npy'))
    # NPY moments are memmapped, so their full extents are excluded from source-read charging.
    extents = require_small((mpath, rpath, f0, c0, c1))
    receipt = json.loads(rpath.read_text())
    mapping, mapping_digest = mapping_once(mpath)
    assert mapping_digest == receipt['output']['sha256']
    f = load_npz(f0)
    a, b = load_npz(c0), load_npz(c1)
    cid, offsets = mapping['capture_id'], mapping['offsets']
    assert len(cid) == 2_829_796 and len(offsets) == len(cid) + 1
    assert int(offsets[-1]) == 5_047_131
    assert np.all(np.diff(cid) > 0)
    assert np.array_equal(np.diff(offsets), mapping['n_views'])
    row = mapping['row_' + variant]
    assert len(row) == 5_047_131
    first = np.minimum.reduceat(mapping['row_7b_v2'], offsets[:-1])
    order = np.lexsort((cid, first))
    q = order[:64]
    assert np.array_equal(f['capture_id'], cid[q])
    assert np.array_equal(f['ends'], np.cumsum(mapping['n_views'][q]))
    view_pos = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in q])
    assert np.array_equal(f['rows'], row[view_pos])
    raw = f['raw_views']
    assert raw.dtype == np.float16 and raw.shape[0] == int(f['ends'][-1])
    assert np.isfinite(raw).all() and np.all(np.any(raw != 0, axis=1))
    ends = f['ends']
    starts = np.r_[0, ends[:-1]]
    # Deliberately use a simple per-capture loop, independent of the producer's reduceat.
    oracle = np.stack([raw[int(lo):int(hi)].astype(np.float64).mean(axis=0)
                       for lo, hi in zip(starts, ends)])
    first_mean_error = check_close(oracle, f['means'], 2e-16, 2e-14, 'first-64 means')
    if not np.array_equal(a['group_index'], b['group_index']):
        raise AssertionError('Crossbatch fixtures target different group indices')
    if not np.array_equal(a['group_key'], b['group_key']):
        raise AssertionError('Crossbatch fixtures target different group keys')
    g = int(a['group_index'][0])
    key = int(a['group_key'][0])
    sample_captures = []
    for name, piece in (('batch0', a), ('batch1', b)):
        idx = piece['capture_index']
        assert len(idx) == len(np.unique(idx)) == len(piece['capture_mean'])
        assert np.array_equal(piece['capture_id'], cid[idx])
        assert np.array_equal(np.diff(piece['view_offsets']), mapping['n_views'][idx])
        pos = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in idx])
        assert np.array_equal(piece['native_rows'], row[pos])
        assert np.all(np.isfinite(piece['capture_mean']))
        assert np.all(np.any(piece['capture_mean'] != 0, axis=1))
        batch_captures = order[:8192] if name == 'batch0' else order[8192:16384]
        # Equality proves no shared-group capture was omitted from either batch.
        assert np.array_equal(idx, batch_captures[encoded_key(mapping, batch_captures) == key])
        sample_captures.append(idx)
    idx = np.concatenate(sample_captures)
    assert len(idx) == len(np.unique(idx))
    # Encoded grouping formula independently reconstructed from registered fields.
    expected_key = encoded_key(mapping, idx)
    assert np.all(expected_key == key)
    all_means = np.concatenate([a['capture_mean'], b['capture_mean']], axis=0)
    raw_group_error = None
    raw_read_bytes = 0
    if raw_crossbatch:
        admission = json.loads((E / 'numerical_admission.json').read_text())
        binding = json.loads((E / 'native_source_binding.json').read_text())['banks'][variant]
        assert admission['admitted'] is True and admission['feature_access_admitted'] is True
        assert admission['variant'] in (variant, 'all')
        assert mapping_digest == admission['mapping_sha256']
        assert sha(E / 'native_source_binding.json') == admission['binding_sha256']
        source = Path(binding['feature_path'])
        st = source.stat()
        assert admission['source_stats'][variant] == dict(size=st.st_size, mtime_ns=st.st_mtime_ns,
                                                           dev=st.st_dev, ino=st.st_ino)
        prior = 0
        for other in VARIANTS:
            saved = OUT / f'{other}_pilot_review.json'
            if other != variant and saved.exists():
                prior += int(json.loads(saved.read_text()).get('raw_crossbatch_read_bytes', 0))
        raw_read_bytes = sum(int(p['native_rows'].size) for p in (a, b)) * int(binding['shape'][1]) * 2
        if prior + raw_read_bytes > MAX_CUMULATIVE_RAW_BYTES:
            raise RuntimeError(f'Crossbatch raw read exceeds cumulative 100 MiB: {prior + raw_read_bytes}')
        bank = np.memmap(source, dtype='<f2', mode='r', shape=tuple(binding['shape']))
        recovered = []
        for piece in (a, b):
            views = np.asarray(bank[piece['native_rows']], dtype=np.float16)
            assert np.isfinite(views).all() and np.all(np.any(views != 0, axis=1))
            vo = piece['view_offsets']
            recovered.append(np.stack([views[int(lo):int(hi)].astype(np.float64).mean(axis=0)
                                       for lo, hi in zip(vo[:-1], vo[1:])]))
        raw_group_error = check_close(np.concatenate(recovered), all_means,
                                      2e-16, 2e-14, 'crossbatch source-row means')
        del bank
    first_overlap = np.flatnonzero(np.isin(idx, q))
    overlap_error = None
    if len(first_overlap):
        where = np.searchsorted(q[np.argsort(q)], idx[first_overlap])
        sorted_q = np.argsort(q)
        overlap_error = check_close(all_means[first_overlap], oracle[sorted_q[where]],
                                    2e-16, 2e-14, 'crossbatch-to-raw overlap')
    n = len(all_means)
    direct_mean = np.mean(all_means, axis=0, dtype=np.float64)
    residual = all_means - direct_mean
    direct_m2 = np.sum(residual * residual, axis=0, dtype=np.float64)
    saved_n = np.load(npath, mmap_mode='r')
    saved_mean = np.load(meanpath, mmap_mode='r')
    saved_m2 = np.load(m2path, mmap_mode='r')
    assert int(saved_n[g]) == n
    group_mean_error = check_close(saved_mean[g], direct_mean, 2e-14, 2e-12, 'two-batch group mean')
    group_m2_error = check_close(saved_m2[g], direct_m2, 2e-12, 2e-10, 'two-batch group centered M2')
    result = {'schema': 'native_scale_independent_pilot_review/1', 'variant': variant,
              'status': 'passed', 'input_extents_bytes': extents,
              'population': {'captures': len(cid), 'views': int(offsets[-1]),
                             'first_batch_oracle_captures': len(q),
                             'crossbatch_group_index': g, 'crossbatch_group_key': key,
                             'crossbatch_group_captures': n,
                             'crossbatch_batch0': len(a['capture_mean']),
                             'crossbatch_batch1': len(b['capture_mean']),
                             'raw_overlap_captures': len(first_overlap)},
              'errors': {'first_mean': first_mean_error,
                         'raw_crossbatch_overlap': overlap_error,
                         'raw_crossbatch_source': raw_group_error,
                         'group_mean': group_mean_error,
                         'group_centered_m2': group_m2_error},
              'raw_crossbatch_read_bytes': raw_read_bytes,
              'limits': 'The first 64 views are checked from the saved raw fixture. The shared crossbatch group is additionally recomputed from exact source rows only when admitted and within the 100 MiB cumulative independent-read allowance.'}
    path = OUT / f'{variant}_pilot_review.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'variant': variant, 'status': 'passed', 'crossbatch_group_n': n,
                      'raw_overlap': len(first_overlap)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=VARIANTS + ('all',))
    parser.add_argument('--raw-crossbatch', action='store_true')
    args = parser.parse_args()
    for variant in (VARIANTS if args.variant == 'all' else (args.variant,)):
        main(variant, args.raw_crossbatch)
