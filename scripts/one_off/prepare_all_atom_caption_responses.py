#!/usr/bin/env python
"""Fixed-caption-population extraction from certified full-dictionary responses.

No associations, labels, atom selection or new pooling. Reads each selected
source NPZ once into bytes, verifies its complete SHA, then extracts CSR rows.
"""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
import argparse
import hashlib
import io
import json
from pathlib import Path
import resource
import tempfile
import time
import numpy as np
import pandas as pd
from scipy import sparse
import index_landscape_signal as I

ROOT = I.BASE / 'landscape_content_separation_20260923'
EVIDENCE = ROOT / 'caption_evidence'
POOL = ROOT / 'pooled_region_responses'
OUT = EVIDENCE / 'all_atom_responses'
SPEC = I.REPO / 'v2/atom_evidence_extension_prereg.md'
M = 32768
ATOMS = [1314, 2615, 2985, 3077, 2148, 3496, 13760, 31096]
CONTRACT = {
    'version': 1, 'atoms': M, 'primary_rows': 13374, 'caption_selection_rows': 35825,
    'population': 'Exactly corrected pilot physical-ID-deduplicated native Mapillary population. Lowest global_index per known physical ID first, then decode-valid, physical-ID-valid, known actual sequence and creator. No geography, season, response-strength, atom, or language selection.',
    'row_order': 'Primary rows sorted by native global_index; metadata.row_index is CSR row index. image_uid and global_index independently cross-checked against original caption selector and source-shard row mapping.',
    'mean': 'Copy certified float32 mean of positive region coefficients over all valid regions, including zeros in denominator. No new normalization or atom truncation.',
    'maximum': 'Copy certified float16 maximum over valid regions, stored as exactly equivalent float32 for SciPy arithmetic compatibility.',
    'missing': 'Decode-invalid or no-valid-region frames are missing, never observed zeros. Primary population is decode-valid; unexpected missing responses cause failure, never implicit zero or silent population change. Observation flags and valid-region counts are retained.',
    'interface': 'metadata.parquet rows align with mean.npz and max.npz, both standard SciPy CSR shape [13374,32768]. selection_metadata.parquet retains all35825 original selector rows and all original columns, with explicit primary inclusion/row mapping.',
    'provenance': 'Full compressed pooled source file SHA checked against original pooling receipt before array use; original region blobs are not reread. Historical upstream region-code identity limitations remain in the referenced pooling contract.',
    'resume': 'Atomic per-source-shard extracts plus keyed content-hash receipts; interrupted outputs without receipt are incomplete; script, contract, upstream receipt, selection and row-map drift refuse resume.'}


def ident(path):
    return I.ident(path, True)


def same_file(path, recorded):
    actual = ident(path)
    assert actual == recorded, f'Identity drift: {path}'
    return actual


def atomic_parquet(path, d):
    temp = path.with_suffix('.parquet.tmp'); d.to_parquet(temp, index=False); temp.replace(path)


def atomic_sparse(path, x):
    temp = path.with_suffix('.tmp.npz'); sparse.save_npz(temp, x, compressed=True); temp.replace(path)


def done(path, key):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    assert record['key'] == key, f'Resume key drift: {path}'
    for p, old in record['products'].items():
        same_file(p, old)
    return record


def select_primary(original):
    physical = original.physical_image_id.notna() & original.physical_image_id.ne('')
    d = original.loc[physical].sort_values('global_index', kind='stable').drop_duplicates('physical_image_id', keep='first')
    d = d.loc[d.patch_decode_valid & d.physical_id_valid & d.sequence_valid & d.creator_valid].sort_values('global_index').reset_index(drop=True)
    assert d.global_index.is_unique and d.image_uid.is_unique and d.physical_image_id.is_unique
    assert d.source.isin(['mapillary_expansion', 'mapillary_sequence']).all()
    assert (d.groupby('sequence_id').creator_id.nunique() == 1).all()
    return d


def check_uid_join(primary, selection):
    selected = selection.set_index('image_uid').reindex(primary.image_uid)
    assert not selected.native_7b_row.isna().any(), 'UID absent from original caption selector'
    assert np.array_equal(selected.native_7b_row.to_numpy(), primary.global_index.to_numpy()), 'UID/native row mismatch'
    assert np.array_equal(selected.source.to_numpy(), primary.source.to_numpy()), 'UID/source mismatch'


def extract_rows(arrays, local, expected_global):
    shape = arrays['shape']; ip = arrays['indptr']; ix = arrays['indices']
    mean = arrays['data']; maximum = arrays['maximum']; gi = arrays['global_index']
    decoded = arrays['decode_valid']; valid = arrays['valid_regions']; observed = arrays['response_observed']
    n = len(gi)
    assert np.array_equal(shape, [n, M]) and len(ip) == n+1 and ip[0] == 0
    assert np.all(np.diff(ip) >= 0) and ip[-1] == len(ix) == len(mean) == len(maximum)
    assert mean.dtype == np.float32 and maximum.dtype == np.float16
    assert np.all((local >= 0) & (local < n)) and len(np.unique(local)) == len(local)
    assert np.array_equal(gi[local], expected_global), 'Selected global/native local mismatch'
    assert len(decoded) == len(valid) == len(observed) == n
    assert np.array_equal(observed, decoded & (valid > 0)) and (valid <= 64).all()
    lengths = np.diff(ip)[local]; ptr = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    atoms = np.empty(ptr[-1], np.int32); means = np.empty(ptr[-1], np.float32); maxima = np.empty(ptr[-1], np.float32)
    for row, native in enumerate(local):
        lo, hi = ip[native:native+2]; a, b = ptr[row:row+2]
        atoms[a:b] = ix[lo:hi]; means[a:b] = mean[lo:hi]; maxima[a:b] = maximum[lo:hi]
        assert not len(atoms[a:b]) or ((atoms[a:b] >= 0).all() and (atoms[a:b] < M).all())
        assert (np.diff(atoms[a:b]) > 0).all(), 'Expected certified sorted unique atom IDs'
        if not observed[native]:
            assert lo == hi, 'Missing frame must have empty CSR row'
    assert np.isfinite(means).all() and np.isfinite(maxima).all()
    assert (means > 0).all() and (maxima > 0).all() and (means <= maxima).all()
    return dict(format=np.array(b'csr'), shape=np.array([len(local), M], np.int64), indptr=ptr, indices=atoms,
                data=means, maximum=maxima, global_index=gi[local], decode_valid=decoded[local],
                valid_regions=valid[local], response_observed=observed[local])


def csr(a, key):
    return sparse.csr_matrix((a[key], a['indices'], a['indptr']), shape=tuple(a['shape']))


def battery():
    names = []
    def yes(name, condition):
        assert condition, name; names.append(name)
    def refuse(name, fn):
        failed = False
        try: fn()
        except (AssertionError, ValueError): failed = True
        yes(name, failed)
    arr = dict(shape=np.array([4, M]), indptr=np.array([0, 2, 2, 2, 3]), indices=np.array([7, 32767, 100], np.uint16),
        data=np.array([.5, 2., 1.], np.float32), maximum=np.array([4., 8., 2.], np.float16), global_index=np.array([9, 4, 12, 17]),
        decode_valid=np.array([True, False, True, True]), valid_regions=np.array([64, 0, 64, 32], np.uint8), response_observed=np.array([True, False, True, True]))
    x = extract_rows(arr, np.array([3, 0, 2, 1]), np.array([17, 9, 12, 4]))
    yes('exact reordered rows and all32768 columns', x['shape'].tolist() == [4, M] and x['indices'].tolist() == [100, 7, 32767])
    yes('maxima losslessly promoted fromfloat16', np.array_equal(x['maximum'], np.array([2, 4, 8], np.float32)))
    yes('missing versus observed sparsezero retained', x['response_observed'].tolist() == [True, True, True, False] and x['indptr'][2] == x['indptr'][3] == x['indptr'][4])
    yes('partial valid denominator metadata retained without recomputation', x['valid_regions'][0] == 32 and x['data'][0] == 1.)
    refuse('native row mismatch refused', lambda: extract_rows(arr, np.array([0]), np.array([4])))
    refuse('duplicate requested row refused', lambda: extract_rows(arr, np.array([0, 0]), np.array([9, 9])))
    bad = dict(arr); bad['indices'] = np.array([32767, 7, 100], np.uint16)
    refuse('unsorted pooled CSR refused', lambda: extract_rows(bad, np.array([0]), np.array([9])))
    bad = dict(arr); bad['response_observed'] = np.array([True, True, True, True])
    refuse('missingness inconsistency refused', lambda: extract_rows(bad, np.array([1]), np.array([4])))
    d = pd.DataFrame(dict(global_index=[9, 4], image_uid=['x', 'y'], source=['mapillary_expansion']*2))
    selection = pd.DataFrame(dict(native_7b_row=[9, 4], image_uid=['x', 'y'], source=['mapillary_expansion']*2))
    check_uid_join(d, selection); yes('UID exact join accepts matching identity', True)
    selection.native_7b_row = [4, 9]; refuse('UID mismatch explicitly refused', lambda: check_uid_join(d, selection))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/'x.npz'; atomic_sparse(p, csr(x, 'maximum'))
        yes('standard SciPy CSR loads exact float32 maximum', np.array_equal(sparse.load_npz(p).toarray(), csr(x, 'maximum').toarray()))
        r = Path(td)/'done.json'; yes('interrupted output without receipt is incomplete', done(r, 'a') is None)
        I.atomic_json(r, dict(key='a', products={str(p): ident(p)})); yes('valid receipt resumes', done(r, 'a') is not None)
        refuse('resume key drift refused', lambda: done(r, 'b'))
        with p.open('ab') as f: f.write(b'changed')
        refuse('output content drift refused', lambda: done(r, 'a'))
    return dict(status='PASS', checks=len(names), tests=names, script=ident(__file__))


def prepare(out):
    out.mkdir(parents=True, exist_ok=True); (out/'parts').mkdir(exist_ok=True)
    evidence = json.loads((EVIDENCE/'evidence.json').read_text()); protocol_path = EVIDENCE/'contrast_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    inputs = {str(protocol_path): ident(protocol_path), str(SPEC): ident(SPEC), str(Path(__file__)): ident(__file__), str(Path(I.__file__)): ident(I.__file__)}
    for old in protocol['inputs']:
        inputs[old['path']] = same_file(old['path'], old)
    for p in [I.PILOT/'pool.parquet', I.REPO/'v2_data/caption_campaign/frames.parquet']:
        inputs[str(p)] = same_file(p, evidence['inputs'][str(p)])
    for p in [POOL/'complete.json', POOL/'prepare.done.json', POOL/'contract.json', EVIDENCE/'creator_balanced_corrected/complete.json', EVIDENCE/'creator_balanced_corrected/summary.json']:
        inputs[str(p)] = ident(p)
    pool_complete = json.loads((POOL/'complete.json').read_text()); assert pool_complete['complete']
    same_file(pool_complete['summary']['path'], pool_complete['summary'])
    pool_prepare = json.loads((POOL/'prepare.done.json').read_text()); same_file(POOL/'contract.json', pool_prepare['contract_identity'])
    assert pool_prepare['key'] == pool_complete['key']
    source_contract = json.loads((POOL/'contract.json').read_text()); assert source_contract['include_max']
    for p in [I.OUT/'native_shard.npy', I.OUT/'native_local.npy', I.OUT/'patch_decode_valid.npy']:
        inputs[str(p)] = same_file(p, source_contract['inputs'][str(p)])
    inventory = {}
    for path, old in pool_complete['receipts'].items():
        same_file(path, old); rec = json.loads(Path(path).read_text()); shard = rec['counts']['shard']
        inventory[shard] = dict(shard=shard, stem=rec['counts']['stem'], receipt=old, output=rec['output'])
    original = pd.read_parquet(ROOT/'within_capture_pilot/joined_rows.parquet'); d = select_primary(original)
    assert len(d) == CONTRACT['primary_rows']
    y = d[[f'atom_{a}' for a in ATOMS]].to_numpy(); assert np.isfinite(y).all() and (y >= 0).all()
    selection = pd.read_parquet(I.PILOT/'pool.parquet'); assert len(selection) == 35825 and selection.image_uid.is_unique
    check_uid_join(d, selection)
    frames = pd.read_parquet(I.REPO/'v2_data/caption_campaign/frames.parquet').set_index('image_uid').reindex(selection.image_uid)
    assert np.array_equal(frames.row.to_numpy(), selection.native_7b_row.to_numpy())
    assert np.array_equal(frames.source.to_numpy(), selection.source.to_numpy())
    for column in frames.columns:
        selection['campaign_'+column] = frames[column].to_numpy()
    d.insert(0, 'row_index', np.arange(len(d), dtype=np.int64))
    mapping = d.set_index('image_uid').row_index
    selection['primary_row'] = selection.image_uid.map(mapping).astype('Int64'); selection['primary_eligible'] = selection.primary_row.notna()
    native_shard = np.load(I.OUT/'native_shard.npy', mmap_mode='r'); native_local = np.load(I.OUT/'native_local.npy', mmap_mode='r')
    decode = np.load(I.OUT/'patch_decode_valid.npy', mmap_mode='r'); gi = d.global_index.to_numpy()
    assert decode[gi].all() and np.array_equal(decode[gi], d.patch_decode_valid.to_numpy())
    d['native_shard'] = native_shard[gi]; d['native_local'] = native_local[gi]
    shards = sorted(map(int, d.native_shard.unique())); chosen = {str(s): inventory[s] for s in shards}
    config = dict(contract=CONTRACT, inputs=inputs, upstream_pool_key=pool_complete['key'], sources=chosen)
    key = I.digest(config)
    path = out/'prepare.done.json'; existing = done(path, key)
    if not existing:
        I.atomic_json(out/'contract.json', config); atomic_parquet(out/'selection_metadata.parquet', selection); atomic_parquet(out/'selected_metadata.parquet', d)
        I.atomic_json(out/'certificate.json', battery())
        products = [out/n for n in ['contract.json', 'selection_metadata.parquet', 'selected_metadata.parquet', 'certificate.json']]
        I.atomic_json(path, dict(key=key, products={str(p): ident(p) for p in products}))
    return d, chosen, key, native_shard, native_local


def extract_shard(out, d, source, key, native_shard, native_local):
    begin = time.perf_counter(); shard = source['shard']; selected = d[d.native_shard == shard]
    local = selected.native_local.to_numpy(); expected_global = selected.global_index.to_numpy(); positions = selected.row_index.to_numpy()
    block_key = I.digest([key, source, positions.tolist()]); path = out/'parts'/f'{shard:04d}.npz'; receipt = path.with_suffix('.done.json')
    prior = done(receipt, block_key)
    if prior: return dict(prior['counts'], resumed=True)
    same_file(source['receipt']['path'], source['receipt'])
    p = Path(source['output']['path']); before = I.ident(p, False)
    assert {k: v for k, v in source['output'].items() if k != 'sha256'} == before
    raw = p.read_bytes(); assert hashlib.sha256(raw).hexdigest() == source['output']['sha256'], f'Pooled source SHA drift {p}'
    assert I.ident(p, False) == before
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        arrays = {k: z[k] for k in ['shape', 'indptr', 'indices', 'data', 'maximum', 'global_index', 'decode_valid', 'valid_regions', 'response_observed']}
    del raw
    I.check_rows(arrays['global_index'], native_shard, native_local, shard)
    x = extract_rows(arrays, local, expected_global); del arrays
    assert x['response_observed'].all(), 'Primary population unexpectedly contains missing response'
    expected = selected[[f'atom_{a}' for a in ATOMS]].to_numpy(np.float32)
    actual = csr(x, 'maximum')[:, ATOMS].toarray()
    assert np.array_equal(actual, expected), f'Original eight-atom MAX mismatch in shard {shard}'
    x['row_index'] = positions; I.atomic_npz(path, **x)
    counts = dict(shard=shard, images=len(selected), nnz=len(x['data']), source_bytes=source['output']['bytes'],
        output_bytes=path.stat().st_size, seconds=time.perf_counter()-begin, eight_atom_max_exact=True,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    I.atomic_json(receipt, dict(key=block_key, source=source, products={str(path): ident(path)}, counts=counts))
    return dict(counts, resumed=False)


def assemble(out, d, sources, key):
    means=[]; maxima=[]; rows=[]; observed=[]; valid=[]; decoded=[]; receipts={}
    for shard in sorted(map(int, sources)):
        source=sources[str(shard)]; positions=d.loc[d.native_shard==shard,'row_index'].tolist()
        r=out/'parts'/f'{shard:04d}.done.json'; rec=done(r,I.digest([key,source,positions])); assert rec
        receipts[str(r)]=ident(r)
        with np.load(out/'parts'/f'{shard:04d}.npz') as z:
            a={k:z[k] for k in z.files}
        means.append(csr(a,'data')); maxima.append(csr(a,'maximum')); rows.append(a['row_index'])
        observed.append(a['response_observed']); valid.append(a['valid_regions']); decoded.append(a['decode_valid'])
    row=np.concatenate(rows); assert np.array_equal(np.sort(row),np.arange(len(d)))
    order=np.argsort(row); mean=sparse.vstack(means,format='csr')[order]; maximum=sparse.vstack(maxima,format='csr')[order]
    assert mean.shape==maximum.shape==(13374,M) and np.array_equal(mean.indptr,maximum.indptr) and np.array_equal(mean.indices,maximum.indices)
    assert np.array_equal(maximum[:,ATOMS].toarray(),d[[f'atom_{a}' for a in ATOMS]].to_numpy(np.float32))
    d=d.copy();d['response_observed']=np.concatenate(observed)[order];d['valid_regions']=np.concatenate(valid)[order];d['response_decode_valid']=np.concatenate(decoded)[order]
    assert d.response_observed.all()
    atomic_sparse(out/'mean.npz',mean);atomic_sparse(out/'max.npz',maximum);atomic_parquet(out/'metadata.parquet',d)
    summary=dict(key=key,shape=list(mean.shape),nnz=mean.nnz,observed_images=int(d.response_observed.sum()),
        missing_images=int((~d.response_observed).sum()),valid_region_counts=d.valid_regions.value_counts().sort_index().to_dict(),
        source_counts=d.source.value_counts().to_dict(),creator_count=int(d.creator_id.nunique()),sequence_count=int(d.sequence_id.nunique()),
        source_shards=len(sources),source_compressed_bytes=sum(s['output']['bytes'] for s in sources.values()),
        eight_atom_max_exact=True,all_atoms_retained=True,scope=CONTRACT['population'],parts=receipts)
    I.atomic_json(out/'summary.json',summary)
    products=[out/n for n in ['mean.npz','max.npz','metadata.parquet','summary.json','contract.json','selection_metadata.parquet','selected_metadata.parquet','certificate.json']]
    I.atomic_json(out/'complete.json',dict(key=key,products={str(p):ident(p) for p in products}))
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--test',action='store_true');parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--pilot',action='store_true');parser.add_argument('--all',action='store_true');parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    if args.test: print(json.dumps(battery(),indent=2));return
    assert sum([args.prepare_only,args.pilot,args.all])==1,'Choose --prepare-only, --pilot, or --all'
    start=time.perf_counter();d,sources,key,ns,nl=prepare(args.output)
    inventory=dict(key=key,images=len(d),atoms=M,source_shards=len(sources),source_compressed_bytes=sum(s['output']['bytes'] for s in sources.values()),largest_source_bytes=max(s['output']['bytes'] for s in sources.values()))
    if args.prepare_only: print(json.dumps(inventory,indent=2));return
    if args.all and done(args.output/'complete.json',key): print('Already complete',args.output);return
    shards=sorted(map(int,sources))
    if args.pilot:
        chosen=[]
        for route in ['mapillary_expansion','mapillary_sequence']:
            available=d.loc[d.source==route,'native_shard'].unique()
            chosen.append(max(map(int,available),key=lambda s:(sources[str(s)]['output']['bytes'],-s)))
        chosen.append(min(shards,key=lambda s:(sources[str(s)]['output']['bytes'],s)))
        shards=sorted(set(chosen))
    records=[]
    for shard in shards:
        record=extract_shard(args.output,d,sources[str(shard)],key,ns,nl);records.append(record)
        I.atomic_json(args.output/'progress.json',dict(mode='pilot' if args.pilot else 'all',completed=len(records),target=len(shards),images=sum(r['images'] for r in records),seconds=time.perf_counter()-start))
    report=dict(inventory,mode='pilot' if args.pilot else 'all',completed=len(records),counts=records,seconds=time.perf_counter()-start)
    if args.pilot:
        source_bytes=sum(r['source_bytes'] for r in records);seconds=sum(r['seconds'] for r in records)
        report['full_seconds_by_source_bytes']=seconds*inventory['source_compressed_bytes']/source_bytes
        report['full_output_bytes_by_selected_images']=sum(r['output_bytes'] for r in records)*len(d)/sum(r['images'] for r in records)
        I.atomic_json(args.output/'pilot_summary.json',report)
    else:
        report['result']=assemble(args.output,d,sources,key);report['total_seconds_including_assembly']=time.perf_counter()-start
        I.atomic_json(args.output/'run_summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['counts','result']},indent=2),flush=True)


if __name__=='__main__':main()
