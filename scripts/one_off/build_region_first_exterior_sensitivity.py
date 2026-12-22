#!/usr/bin/env python3
"""Checkpointed region-first ViT-L sensitivity vectors in exact global-row order."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from isolated_signal_reconstruction import load_decoder
from reconstruct_tunnel_filtered_vitl import read_masks

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
PART = BASE / 'full_corpus_region_evidence/part_index'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
POOL = GP / 'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
PARAMS = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
SPEC = ROOT / 'v2/region_first_exterior_sensitivity_20260924.md'
OUT = BASE / 'region_first_exterior_sensitivity'
N, D, M = 16576564, 1024, 32768


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def csr(path, rows):
    with np.load(path, allow_pickle=False) as z:
        x = sparse.csr_matrix((z['data'].astype(np.float32),
            z['indices'].astype(np.int32), z['indptr'].astype(np.int32)),
            shape=(rows, M))
    return x


def unpack(capture_bits, tunnel_bits):
    bits = np.bitwise_or(np.asarray(capture_bits, np.uint64),
                         np.asarray(tunnel_bits, np.uint64))
    return np.unpackbits(bits.view(np.uint8).reshape(-1, 8),
                         axis=1, bitorder='little').astype(bool)


def corrected_codes(P, R, flagged, affected, kept):
    """Mean over unmarked regions, from the exact 64-region pooled code."""
    local = np.flatnonzero(affected)
    if not len(local):
        return sparse.csr_matrix((0, M), dtype=np.float32)
    region_rows = np.flatnonzero((flagged & affected[:, None]).reshape(-1))
    owners = np.repeat(np.arange(len(affected)), 64)[region_rows]
    selector = sparse.csr_matrix((np.ones(len(region_rows), np.float32),
        (owners, region_rows)), shape=(len(affected), R.shape[0]))
    removed = (selector @ R)[local]
    result = P[local].multiply(np.float32(64)) - removed
    result = result.multiply((1.0 / kept[local]).astype(np.float32)[:, None]).tocsr()
    # Sparse subtraction of nonnegative codes may leave tiny roundoff.
    if len(result.data):
        assert result.data.min() > -1e-4
        result.data = np.maximum(result.data, 0)
        result.eliminate_zeros()
    return result


def compute(stem, baseline, W, b, atom_keep):
    code_rows = np.load(CODES / f'{stem}.global_index.npy')
    n = len(code_rows)
    p = pd.read_parquet(PART / 'parts' / f'{stem}.parquet')
    assert len(p) == n and np.array_equal(p.global_index.to_numpy(), code_rows)
    assert np.array_equal(code_rows, np.arange(code_rows[0], code_rows[0] + n))
    f = unpack(p.capture_bits.to_numpy(), p.tunnel_bits.to_numpy())
    valid = p.valid_regions.to_numpy() == 64
    marked = f.sum(axis=1).astype(np.uint8)
    kept = np.where(valid, 64 - marked.astype(np.int16), 0).astype(np.uint8)
    base = np.asarray(baseline[code_rows[0]:code_rows[-1]+1])
    eligible = valid & (p.tunnel_cells.to_numpy() < 8) & (kept >= 48)
    eligible &= np.any(base != 0, axis=1)
    out = base.copy()
    out[~eligible] = 0
    affected = eligible & (marked > 0)
    if affected.any():
        P = csr(POOL / f'{stem}.means.npz', n)
        R = csr(CODES / f'{stem}.codes.npz', n * 64)
        corrected = corrected_codes(P, R, f, affected, kept)
        z = np.asarray(corrected[:, atom_keep] @ W[atom_keep], np.float32) + b
        norm = np.linalg.norm(z, axis=1)
        assert np.isfinite(z).all() and (norm > 0).all()
        z /= norm[:, None]
        out[affected] = z.astype(np.float16)
    assert np.array_equal(out[eligible & (marked == 0)],
                          base[eligible & (marked == 0)])
    assert not np.any(out[~eligible])
    return code_rows, out, eligible.astype(np.uint8), kept, f, affected


def battery():
    bits = unpack(np.array([1, 0], np.uint64),
                  np.array([np.uint64(1) << np.uint64(63), 0], np.uint64))
    assert bits.shape == (2, 64) and bits[0, 0] and bits[0, 63]
    assert bits[0].sum() == 2 and not bits[1].any()
    P = sparse.csr_matrix([[.5, .5, 0], [1, 0, 0]], dtype=np.float32)
    R = sparse.csr_matrix([[1, 0, 0], [0, 1, 0],
                           [2, 0, 0], [0, 0, 0]], dtype=np.float32)
    # Two regions per toy image; pad the 64-region contract with zeros.
    RR = sparse.vstack([R[:2], sparse.csr_matrix((62, 3)),
                        R[2:], sparse.csr_matrix((62, 3))], format='csr')
    PP = sparse.csr_matrix([[1/64, 1/64, 0], [2/64, 0, 0]], dtype=np.float32)
    ff = np.zeros((2, 64), bool); ff[0, 1] = True
    got = corrected_codes(PP, RR, ff, np.array([True, False]),
                          np.array([63, 64]))
    assert np.allclose(got.toarray(), [[1/63, 0, 0]])
    assert np.array_equal(P.toarray()[1], [1, 0, 0])
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=7,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('battery PASS 7')


def contract():
    assert json.loads((PART / 'complete.json').read_text())['complete']
    assert json.loads((BASE / 'complete.json').read_text())['complete']
    return dict(n=N, d=D, method='region-first sensitivity, not certified exterior',
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), PARAMS,
            PART / 'complete.json', BASE / 'complete.json',
            INDEX / 'inventory.json')})


def pilot():
    c = json.loads((OUT / 'battery.json').read_text())
    assert c['complete'] and c['inputs'] == {str(p): sha(p) for p in (SPEC, Path(__file__))}
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    choices = [next(x for x in inventory if x['stem'] == stem) for stem in (
        'fov_capped__corrected-apple-000001',
        'fov90__corrected-google-000001',
        'native_corrected__expansion-mapillary_expansion-000000')]
    baseline = np.memmap(BASE / 'iso_embeddings_normed.mmap',
        dtype=np.float16, mode='r', shape=(N, D))
    W, b = load_decoder(PARAMS);atom_keep, _ = read_masks()
    records = []
    for item in choices:
        stem = item['stem']
        gi, out, eligible, kept, f, affected = compute(stem, baseline, W, b, atom_keep)
        assert len(gi) == item['frames']
        if affected.any():
            R = csr(CODES / f'{stem}.codes.npz', len(gi) * 64)
            for j in np.flatnonzero(affected)[:5]:
                direct = R[np.arange(j*64, (j+1)*64)[~f[j]]].mean(axis=0)
                z = np.asarray(sparse.csr_matrix(direct)[:, atom_keep] @ W[atom_keep],
                               np.float32).reshape(-1) + b
                z /= np.linalg.norm(z)
                assert np.max(np.abs(out[j].astype(np.float32) - z)) < .002
        records.append(dict(stem=stem, frames=len(gi), eligible=int(eligible.sum()),
            affected=int(affected.sum()), exact_unmarked=True,
            direct_marked_checked=min(5, int(affected.sum()))))
        print('pilot', records[-1], flush=True)
    assert all(x['affected'] > 0 and x['direct_marked_checked'] == 5 for x in records)
    write_json(OUT / 'pilot.json', dict(complete=True, records=records,
        inputs=contract()))


def run():
    pilot_report = json.loads((OUT / 'pilot.json').read_text())
    assert pilot_report['complete'] and pilot_report['inputs'] == contract()
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    assert len(inventory) == 2028
    OUT.mkdir(exist_ok=True);(OUT / 'parts').mkdir(exist_ok=True)
    ct = contract();cp = OUT / 'contract.json'
    if cp.exists(): assert json.loads(cp.read_text()) == ct
    else: write_json(cp, ct)
    path = OUT / 'embeddings_normed.mmap'
    if not path.exists():
        mm = np.memmap(path, dtype=np.float16, mode='w+', shape=(N, D));mm.flush();del mm
    assert path.stat().st_size == N * D * 2
    mm = np.memmap(path, dtype=np.float16, mode='r+', shape=(N, D))
    for name in ('eligible.npy', 'retained_regions.npy'):
        q = OUT / name
        if not q.exists():
            a = np.lib.format.open_memmap(q, mode='w+', dtype=np.uint8, shape=(N,))
            a.flush();del a
    elig = np.load(OUT / 'eligible.npy', mmap_mode='r+')
    retained = np.load(OUT / 'retained_regions.npy', mmap_mode='r+')
    baseline = np.memmap(BASE / 'iso_embeddings_normed.mmap',
        dtype=np.float16, mode='r', shape=(N, D))
    W, b = load_decoder(PARAMS);atom_keep, _ = read_masks()
    totals = []
    for i, item in enumerate(inventory, 1):
        stem = item['stem'];rp = OUT / 'parts' / f'{stem}.json'
        code = CODES / f'{stem}.codes.npz'
        pooled = POOL / f'{stem}.means.npz'
        part_receipt = PART / 'parts' / f'{stem}.done.json'
        key = dict(contract_sha256=sha(cp),
            code_size=code.stat().st_size, code_mtime_ns=code.stat().st_mtime_ns,
            pooled_size=pooled.stat().st_size, pooled_mtime_ns=pooled.stat().st_mtime_ns,
            part_receipt_sha256=sha(part_receipt))
        gi0 = int(np.load(CODES / f'{stem}.global_index.npy', mmap_mode='r')[0])
        n = int(item['frames'])
        gi = slice(gi0, gi0+n)
        if rp.exists():
            r = json.loads(rp.read_text())
            assert r['key'] == key and r['frames'] == n
            assert r['output_sha256'] == sha_bytes(mm[gi], elig[gi], retained[gi])
            totals.append(r)
            continue
        rows, vec, e, k, _, affected = compute(stem, baseline, W, b, atom_keep)
        assert len(rows) == n and rows[0] == gi0
        mm[gi] = vec;elig[gi] = e;retained[gi] = k
        mm.flush();elig.flush();retained.flush()
        r = dict(key=key, stem=stem, frames=n, eligible=int(e.sum()),
            affected=int(affected.sum()), output_sha256=sha_bytes(vec, e, k))
        write_json(rp, r);totals.append(r)
        if i % 25 == 0 or i == len(inventory):
            write_json(OUT / 'progress.json', dict(shards=i, total=2028,
                frames=sum(x['frames'] for x in totals),
                eligible=sum(x['eligible'] for x in totals)))
            print(f'{i}/2028 region-first shards', flush=True)
    assert len(totals) == 2028
    assert sum(x['frames'] for x in totals) == N
    write_json(OUT / 'complete.json', dict(complete=True, rows=N, shards=2028,
        eligible=sum(x['eligible'] for x in totals),
        affected=sum(x['affected'] for x in totals),
        contract_sha256=sha(cp),
        scope='Initial region-first axis sensitivity arm; not a certified clean exterior corpus.'))


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'pilot', 'run')
    {'battery': battery, 'pilot': pilot, 'run': run}[sys.argv[1]]()
