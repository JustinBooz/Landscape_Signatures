#!/usr/bin/env python3
"""Bounded Task-9 replay of existing 8x8 regional SAE codes on frozen city rows.

This performs no image or vision-backbone inference. It reuses quantized region
tokens, the retained seed-0 checkpoint, and the certified flat sparse transport.
The selection and acceptance rule are fixed before reading numerical outputs.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/jubooz/landscape_signatures')
SYS = ROOT/'graph_pipeline'
sys.path[:0] = [str(SYS), str(ROOT/'scripts/archive_ingestion')]
import s36_region_sae as S36
from interrogation import sae as SAE
import extract_vitl_patch_stream as PATCH

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_family_qualification_20261230')
FLAT = Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
PARAMS = SYS/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
SCORE = Path('/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv')
CITY = SYS/'outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929/store'
MASK = SYS/'outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy'
RECEIPT = Path('/media/jubooz/EXTERNAL_2/storage_reclamation_20261223/sparse')
CONTRACT = 'task9_existing_region_dictionary_consistency_v1'
MAX_IMAGES = 3128
MAX_BATCHES = 300
MAX_SOURCE_BYTES = 48 * 2**30
MAX_CITY_BYTES = 2 * 2**30
MAX_SECONDS = 1800
EXPECTED_PARAMS_SHA256 = 'cbefebb697eb2a4f00faeda2333825db54773cccf4aba0a18afcca2aac1ebcca'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def json_sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def stamp(path):
    s=path.stat()
    return dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def proc_metrics():
    status=Path('/proc/self/status').read_text().splitlines()
    io=Path('/proc/self/io').read_text().splitlines()
    vm={k.strip(':'):v.strip() for k,v in (s.split(None,1) for s in status if s.startswith(('VmHWM:', 'VmRSS:')))}
    iod={k.strip(':'):int(v.strip()) for k,v in (s.split(None,1) for s in io)}
    return dict(**vm, **{k:iod.get(k) for k in ('rchar','read_bytes','wchar','write_bytes')})


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write('\n')


def selected():
    roster_path = BASE/'roster.json'
    roster = json.loads(roster_path.read_text())
    assert roster['schema'] == 'task9_fit_family_qualification_roster_v1'
    im_file = BASE/'images.jsonl'
    assert sha(im_file) == roster['files']['images.jsonl']['sha256']
    assert im_file.stat().st_size == roster['files']['images.jsonl']['bytes']
    rows = [json.loads(line) for line in im_file.open()]
    assert len(rows) == roster['image_count'] <= MAX_IMAGES
    ids = [int(x['global_index']) for x in rows]
    assert len(ids) == len(set(ids))
    grouped = collections.defaultdict(list)
    for x in rows:
        stem = str(x['embedding_file']).removesuffix('.pt')
        assert stem.startswith('fov90__') and '/' not in stem and '..' not in stem
        grouped[stem].append(x)
    assert len(grouped) == roster['shards']
    return roster, grouped, {'roster_sha256': sha(roster_path), 'images_sha256': sha(im_file)}


def preflight(grouped):
    layout_path = FLAT/'layout.json'
    layout = json.loads(layout_path.read_text())
    complete = json.loads((FLAT/'complete.json').read_text())
    assert complete['complete'] and complete['layout_sha256'] == sha(layout_path)
    assert layout['rows'] == 16_576_564 and layout['tokens'] == layout['rows']*64
    by_stem = {p['stem']:p for p in layout['parts']}
    index = PATCH.load_index()
    plans = []
    total_source = total_city = 0
    total_batches = 0
    for stem, rows in sorted(grouped.items()):
        part = by_stem[stem]
        n = part['row_end'] - part['row_start']
        offsets = [int(r['row_index_in_file']) for r in rows]
        assert len(set(offsets)) == len(offsets) and all(0 <= x < n for x in offsets)
        batch_starts = sorted({(x//128)*128 for x in offsets})
        src = Path(index[stem])/(stem+PATCH.PATCH_SUFFIX)
        assert src.is_file()
        ci = CITY/(stem+'.sidecar.parquet')
        cr = CITY/(stem+'.receipt.json')
        assert ci.is_file() and cr.is_file()
        gi = SCORE/(stem+'.global_index.npy')
        assert gi.is_file()
        part_receipt = FLAT/'parts'/(stem+'.json')
        assert part_receipt.is_file()
        total_source += src.stat().st_size
        total_city += ci.stat().st_size
        total_batches += len(batch_starts)
        plans.append(dict(stem=stem, rows=len(rows), shard_frames=n, original_batch_starts=batch_starts,
                          source=str(src), source_bytes=src.stat().st_size, city_sidecar=str(ci),
                          city_bytes=ci.stat().st_size, global_index=str(gi), flat_part=part,
                          flat_receipt=str(part_receipt)))
    assert total_source <= MAX_SOURCE_BYTES, (total_source, MAX_SOURCE_BYTES)
    assert total_city <= MAX_CITY_BYTES, (total_city, MAX_CITY_BYTES)
    assert total_batches <= MAX_BATCHES, (total_batches, MAX_BATCHES)
    return layout, complete, plans, dict(source_bytes=total_source, city_bytes=total_city,
                                          original_batches=total_batches, selected_images=sum(len(x) for x in grouped.values()),
                                          selected_tokens=sum(len(x) for x in grouped.values())*64,
                                          source_limit_bytes=MAX_SOURCE_BYTES, batch_limit=MAX_BATCHES)


def city_hash(row, ptr, ix, val, mask):
    i = int(row['global_index'])
    cells = {}
    bits = int(mask[i])
    for c in range(64):
        if (bits >> c) & 1:
            t = i*64+c
            lo, hi = int(ptr[t]), int(ptr[t+1])
            if hi > lo:
                ids = np.asarray(ix[lo:hi]).astype(np.int64)
                acts = np.asarray(val[lo:hi]).view(np.float16).astype(np.float32)
                cells[str(c)] = [ids.tolist(), acts.tolist()]
    return json_sha(cells)


def run(plan, grouped, layout, complete, bindings, device, out):
    import pandas as pd
    import torch
    start = time.monotonic()
    params_hash = sha(PARAMS)
    assert params_hash == EXPECTED_PARAMS_SHA256, 'Retained checkpoint changed'
    p = S36.load_params(PARAMS, device)
    assert p['_meta']['dict_size'] == 32768 and p['_meta']['k'] == 64
    assert p['_meta']['selector'] == 'batchtopk' and p['_meta']['thresh_ema']
    ptr = np.load(FLAT/'indptr.npy', mmap_mode='r')
    ix = np.memmap(FLAT/'indices_uint16.mmap', dtype=np.uint16, mode='r', shape=(layout['nnz'],))
    val = np.memmap(FLAT/'values_uint16.mmap', dtype=np.uint16, mode='r', shape=(layout['nnz'],))
    mask = np.load(MASK, mmap_mode='r')
    assert not torch.backends.cuda.matmul.allow_tf32, 'Producer-default matmul TF32 was not disabled'
    counts = collections.Counter()
    examples = []
    source_bindings = []
    errors = dict(overlap_coefficients=0, absolute_sum=0.0, relative_sum=0.0,
                  absolute_max=0.0, relative_max=0.0, quantized_absolute_max=0.0,
                  near_threshold_produced=0, near_threshold_stored=0,
                  topk_cap_produced=0, topk_cap_stored=0)
    thr = float(p['_meta']['thresh_ema'])
    # One fp16 representable step at the scoring threshold is a fixed
    # numerical-boundary diagnostic, not a pass tolerance.
    threshold_step = float(np.spacing(np.float16(thr)))
    for item in plan:
        assert time.monotonic()-start < MAX_SECONDS, '30-minute execution deadline reached'
        stem = item['stem']
        shard_start=time.monotonic()
        counts_before=counts.copy()
        errors_before=errors.copy()
        example_start=len(examples)
        io_before=proc_metrics()
        rows = grouped[stem]
        part = item['flat_part']
        src = Path(item['source'])
        src_before=stamp(src)
        ci = Path(item['city_sidecar'])
        receipt = json.loads((CITY/(stem+'.receipt.json')).read_text())
        assert receipt['complete'] and sha(ci) == receipt['sidecar_sha256']
        sc = pd.read_parquet(ci, columns=['global_index','row_index_in_file','status','E_bits_hex','atom_codes_sha256'])
        sc = sc.set_index('global_index', verify_integrity=True)
        gids = np.load(item['global_index'], mmap_mode='r')
        assert len(gids) == item['shard_frames']
        flat_rec = json.loads(Path(item['flat_receipt']).read_text())
        assert flat_rec['token_start'] == part['token_start'] and flat_rec['nnz_start'] == part['nnz_start']
        source_bindings.append(dict(stem=stem, source_sha256=sha(src), source_bytes=src.stat().st_size,
                                    global_index_sha256=sha(item['global_index']), city_sidecar_sha256=receipt['sidecar_sha256'],
                                    city_receipt_sha256=sha(CITY/(stem+'.receipt.json')),
                                    flat_receipt_sha256=sha(item['flat_receipt']), flat_source_sha256=flat_rec['source_sha256']))
        for r in rows:
            i = int(r['global_index']); off = int(r['row_index_in_file'])
            assert int(gids[off]) == i
            assert i in sc.index and int(sc.at[i,'row_index_in_file']) == off and sc.at[i,'status'] == 'ok'
            assert str(sc.at[i,'E_bits_hex']) == str(r['E_bits_hex'])
            if int(mask[i]) != int(str(r['E_bits_hex']),16):
                counts['city_mask_mismatch'] += 1
                if len(examples) < 20: examples.append(dict(stem=stem, global_index=i, kind='city_mask'))
            h = city_hash(r, ptr, ix, val, mask)
            counts['city_checks'] += 1
            if h != sc.at[i,'atom_codes_sha256']:
                counts['city_hash_mismatch'] += 1
                if len(examples) < 20: examples.append(dict(stem=stem, global_index=i, kind='city_hash'))
        shard = torch.load(src, map_location='cpu', weights_only=False)
        q, scales = shard['q'].numpy(), shard['scale'].numpy()
        assert len(q) == item['shard_frames'] and q.shape[1:] == (64, 1024)
        assert scales.shape == q.shape[:2]
        by_batch = collections.defaultdict(list)
        for r in rows: by_batch[(int(r['row_index_in_file'])//128)*128].append(r)
        for first in item['original_batch_starts']:
            assert time.monotonic()-start < MAX_SECONDS, '30-minute execution deadline reached'
            stop = min(first+128, len(q))
            # Reproduce the producer's GEMM shape/slot without evaluating any
            # nonselected real row. The SAE map has no across-row operation:
            # normalization is per token; affine, ReLU, threshold and topk are
            # per token. Unselected positions are synthetic zero placeholders.
            X = np.zeros(((stop-first)*64, 1024), np.float32)
            for r in by_batch[first]:
                off = int(r['row_index_in_file'])
                tokens = PATCH.dequantize_np(q[off:off+1], scales[off:off+1]).reshape(64,1024)
                X[(off-first)*64:(off-first+1)*64] = S36.l2(tokens)
            A = SAE.encode_csr(p, (X,), len(X), batch=8192)
            for r in by_batch[first]:
                i = int(r['global_index']); off = int(r['row_index_in_file'])
                for c in range(64):
                    local = (off-first)*64+c
                    alo, ahi = int(A.indptr[local]), int(A.indptr[local+1])
                    t = i*64+c
                    flo, fhi = int(ptr[t]), int(ptr[t+1])
                    ai = A.indices[alo:ahi].astype(np.uint16)
                    av = A.data[alo:ahi].astype(np.float16).view(np.uint16)
                    fi = np.asarray(ix[flo:fhi]); fv = np.asarray(val[flo:fhi])
                    counts['cells_checked'] += 1
                    counts['codes_checked'] += len(ai)
                    if set(ai.tolist()) != set(fi.tolist()):
                        counts['id_set_mismatch_cells'] += 1
                        counts['missing_ids'] += len(set(fi.tolist())-set(ai.tolist()))
                        counts['extra_ids'] += len(set(ai.tolist())-set(fi.tolist()))
                    if not np.array_equal(ai, fi):
                        counts['id_order_mismatch_cells'] += 1
                        if len(examples) < 20: examples.append(dict(stem=stem, global_index=i, cell=c,
                                                                   kind='atom_ids', produced=len(ai), stored=len(fi)))
                    if not np.array_equal(av, fv):
                        counts['activation_bit_mismatch_cells'] += 1
                        if len(examples) < 20: examples.append(dict(stem=stem, global_index=i, cell=c,
                                                                   kind='activation_fp16_bits', produced=len(av), stored=len(fv)))
                    errors['near_threshold_produced'] += int(np.count_nonzero(np.abs(A.data[alo:ahi]-thr) <= threshold_step))
                    errors['near_threshold_stored'] += int(np.count_nonzero(np.abs(fv.view(np.float16).astype(np.float32)-thr) <= threshold_step))
                    errors['topk_cap_produced'] += int(len(ai) == 256)
                    errors['topk_cap_stored'] += int(len(fi) == 256)
                    if len(ai) and len(fi):
                        produced = {int(k):float(v) for k,v in zip(ai,A.data[alo:ahi])}
                        stored = {int(k):float(v) for k,v in zip(fi,fv.view(np.float16).astype(np.float32))}
                        common = set(produced)&set(stored)
                        if common:
                            pp = np.array([produced[k] for k in common], np.float32)
                            ss = np.array([stored[k] for k in common], np.float32)
                            ae = np.abs(pp-ss)
                            re = ae/np.maximum(np.abs(ss), 1e-6)
                            qe = np.abs(pp.astype(np.float16).astype(np.float32)-ss)
                            errors['overlap_coefficients'] += len(common)
                            errors['absolute_sum'] += float(ae.sum(dtype=np.float64))
                            errors['relative_sum'] += float(re.sum(dtype=np.float64))
                            errors['absolute_max'] = max(errors['absolute_max'],float(ae.max()))
                            errors['relative_max'] = max(errors['relative_max'],float(re.max()))
                            errors['quantized_absolute_max'] = max(errors['quantized_absolute_max'],float(qe.max()))
            counts['original_batches_scored'] += 1
        del shard, q, scales
        src_after=stamp(src)
        assert src_after == src_before, 'Source shard changed during replay'
        save_new(out/'shards'/(stem+'.json'), dict(schema=CONTRACT,stem=stem,
                counts={k:counts[k]-counts_before[k] for k in counts},
                coefficient_error_deltas={k:errors[k]-errors_before[k] for k in
                                          ('overlap_coefficients','absolute_sum','relative_sum')},
                cumulative_coefficient_max={k:errors[k] for k in
                                            ('absolute_max','relative_max','quantized_absolute_max')},
                mismatch_examples=examples[example_start:],
                source_binding=source_bindings[-1],source_before=src_before,source_after=src_after,
                process_io_before=io_before,process_io_after=proc_metrics(),
                cuda_max_memory_allocated_bytes=torch.cuda.max_memory_allocated(device),
                seconds=time.monotonic()-shard_start))
    assert counts['cells_checked'] == sum(len(x) for x in grouped.values())*64
    result = dict(schema=CONTRACT, status='pass' if not any(counts[k] for k in
                  ('city_hash_mismatch','city_mask_mismatch','id_order_mismatch_cells','activation_bit_mismatch_cells')) else 'unresolved_numerical_compatibility',
                  acceptance='Every selected cell has identical ordered atom IDs and fp16 activation bits; every selected city atom checksum equals its canonical flat-bank input.',
                  counts=dict(counts), numerical_diagnostics={**errors,
                        'absolute_mean':errors['absolute_sum']/max(1,errors['overlap_coefficients']),
                        'relative_mean':errors['relative_sum']/max(1,errors['overlap_coefficients']),
                        'threshold_step_fp16':threshold_step,
                        'relative_denominator_floor':1e-6},
                  mismatch_examples=examples, source_bindings=source_bindings,
                  bindings={**bindings,'params_sha256':params_hash,'s36_sha256':sha(SYS/'s36_region_sae.py'),
                            'sae_sha256':sha(SYS/'interrogation/sae.py'),
                            'patch_sha256':sha(ROOT/'scripts/archive_ingestion/extract_vitl_patch_stream.py'),
                            'flat_layout_sha256':sha(FLAT/'layout.json'), 'flat_complete_sha256':sha(FLAT/'complete.json'),
                            'primary_bits_sha256':sha(MASK)},
                  precision={'device':device,'torch_version':torch.__version__,
                             'allow_tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
                             'allow_tf32_cudnn':torch.backends.cudnn.allow_tf32,
                             'batch_tokens':8192,'original_shard_batch_boundaries':True,
                             'nonselected_rows':'synthetic zero placeholders; no real nonselected token encoded',
                             'activation_comparison':'exact fp16 bit equality after producer cast'},
                  scope='Functional equivalence on frozen existing city rows, not a historical checkpoint receipt or whole-corpus proof.',
                  seconds=time.monotonic()-start,process_metrics=proc_metrics(),
                  cuda_max_memory_allocated_bytes=torch.cuda.max_memory_allocated(device))
    save_new(out/'result.json', result)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--output', type=Path, default=BASE/'dictionary')
    args=ap.parse_args()
    roster, grouped, bindings = selected()
    layout, complete, plan, cost = preflight(grouped)
    params_sha=sha(PARAMS)
    assert params_sha == EXPECTED_PARAMS_SHA256
    design = dict(schema=CONTRACT, roster=bindings, cost=cost,
                  selected_shards=[{k:v for k,v in x.items() if k not in ('original_batch_starts','flat_part')}
                                   for x in plan],
                  scoring='Original 128-frame/8192-token shard batch shape and positions, with synthetic zero placeholders for nonselected rows; selected int8 x fp16-scale dequantize to float32, token L2, retained threshold BatchTopK, ordered IDs and fp16 bits. Per-token scoring has no across-row operation.',
                  acceptance='Exact ordered IDs and fp16 activation bits for every cell; exact canonical-to-city selected checksum. Report ID-set/order separately, producer-fp32 versus stored-fp16 absolute and relative coefficient errors on intersecting IDs, fp16-quantized max error, one-fp16-step threshold proximity, and 4k cap counts. Mismatches remain unresolved without posthoc tolerance.',
                  bindings={'checker_sha256':sha(Path(__file__)),'params_sha256':params_sha,
                            's36_sha256':sha(SYS/'s36_region_sae.py'),
                            'sae_sha256':sha(SYS/'interrogation/sae.py'),
                            'patch_sha256':sha(ROOT/'scripts/archive_ingestion/extract_vitl_patch_stream.py'),
                            'flat_layout_sha256':sha(FLAT/'layout.json'),
                            'flat_complete_sha256':sha(FLAT/'complete.json')},
                  limits='One run plus at most one diagnosed targeted retry. 30-minute execution deadline, 2 GiB output cap, 48 GiB source-read cap, 300 original batch slots. No photograph decode or new vision inference.')
    if args.plan_only:
        save_new(args.output/'design.json', design)
        print(json.dumps({'cost':cost, 'shards':len(plan), 'design':str(args.output/'design.json')}))
        return
    assert (args.output/'design.json').is_file(), 'First freeze design with --plan-only'
    assert json.loads((args.output/'design.json').read_text()) == design, 'Plan changed since freeze'
    result=run(plan, grouped, layout, complete, bindings, args.device, args.output)
    print(json.dumps({'status':result['status'],'counts':result['counts'],'seconds':result['seconds']}))
    if result['status'] != 'pass': raise SystemExit(2)

if __name__=='__main__': main()
