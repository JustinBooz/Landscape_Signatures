#!/usr/bin/env python3
"""Independent metadata-only integrity/readback check for the national domain."""
from __future__ import annotations
import hashlib, json, resource, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/domain')
SOURCE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/places/capture_locations.parquet')
N_EXPECTED = 9_570_939
COLS = ('capture_id','capture_e','capture_n','capture_track','group_id','source_code')
STATUS = {'unique':1,'multiple':2,'vertical_ambiguous':3,'latent_connector':4,'nonfinite_coordinate':5}
CONNECTED = (1,2,3)

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def fail(msg): raise RuntimeError(msg)

def main():
    started=time.monotonic()
    complete_path=D/'complete.json'
    if not complete_path.is_file(): fail('complete.json absent; verifier is ready but must only run after domain completion')
    complete=json.loads(complete_path.read_text())
    if complete.get('status')!='complete' or complete.get('rows')!=N_EXPECTED: fail('completion marker population/status mismatch')
    binding=complete['binding']
    if binding.get('columns')!=list(COLS): fail('completion binding columns mismatch')
    if binding.get('source',{}).get('path')!=str(SOURCE): fail('completion source binding mismatch')
    pf=pq.ParquetFile(SOURCE)
    if pf.metadata.num_rows!=N_EXPECTED: fail('source row count mismatch')
    chunks=int(complete['chunks'])
    if chunks<=0: fail('invalid chunk count')
    expected_names=[f'chunk_{i:05d}' for i in range(chunks)]
    chunk_rows_total=0; candidate_total=0; candidate_max=0; saved_bytes=0
    status_total=Counter(); split_track=Counter(); source_codes=Counter(); source_groups=set()
    row_start=0
    source_batches=iter(pf.iter_batches(batch_size=int(binding['chunk_rows']),columns=list(COLS)))
    for i,name in enumerate(expected_names):
        npz_path=D/(name+'.npz'); receipt_path=D/(name+'.json')
        if not npz_path.is_file() or not receipt_path.is_file(): fail(f'missing chunk/receipt {name}')
        rec=json.loads(receipt_path.read_text())
        if rec.get('binding')!=binding or rec.get('row_start')!=row_start: fail(f'binding/row start mismatch {name}')
        n=int(rec['rows'])
        try: batch=next(source_batches)
        except StopIteration: fail('source ended before chunks')
        if batch.num_rows!=n: fail(f'source/chunk row count mismatch {name}')
        size=npz_path.stat().st_size
        if rec.get('bytes')!=size: fail(f'byte size mismatch {name}')
        if sha256(npz_path)!=rec.get('sha256'): fail(f'SHA256 mismatch {name}')
        saved_bytes+=size
        src={c:batch[c].to_numpy(zero_copy_only=False) for c in COLS}
        with np.load(npz_path,allow_pickle=False) as z:
            for c in COLS:
                if c not in z.files: fail(f'{name}: missing metadata {c}')
                a=z[c]
                if a.dtype!=src[c].dtype or a.shape!=src[c].shape: fail(f'{name}: dtype/shape mismatch {c}')
                if not np.array_equal(a,src[c],equal_nan=True): fail(f'{name}: source readback mismatch {c}')
            needed=('edge_index','measure_m','offset_m','status','radius_used_m','candidate_ptr','candidate_edge_index','candidate_offset_m','candidate_measure_m')
            if any(k not in z.files for k in needed): fail(f'{name}: attachment arrays absent')
            edge=z['edge_index']; measure=z['measure_m']; offset=z['offset_m']; status=z['status']
            ptr=z['candidate_ptr']; ce=z['candidate_edge_index']; co=z['candidate_offset_m']; cm=z['candidate_measure_m']
            if edge.shape!=(n,) or status.shape!=(n,) or measure.shape!=(n,) or offset.shape!=(n,): fail(f'{name}: row array shape mismatch')
            if ptr.shape!=(n+1,) or ptr.dtype!=np.dtype('int64') or ptr[0]!=0 or np.any(ptr[1:]<ptr[:-1]) or int(ptr[-1])!=len(ce): fail(f'{name}: invalid candidate pointer')
            if len(ce)!=len(co) or len(ce)!=len(cm): fail(f'{name}: ragged candidate arrays disagree')
            if np.any(ce < 0) or np.any(ce >= 17_907_903): fail(f'{name}: candidate edge ID outside bound national graph')
            if co.dtype!=np.dtype('float64') or cm.dtype!=np.dtype('float64'): fail(f'{name}: candidate precision changed')
            if not np.isfinite(co).all() or not np.isfinite(cm).all() or np.any(co<0) or np.any(cm<0): fail(f'{name}: invalid candidate offset/measure')
            if np.any(~np.isin(status,list(STATUS.values()))): fail(f'{name}: unknown status')
            for code in CONNECTED:
                ix=np.flatnonzero(status==code)
                if len(ix) and np.any(ptr[ix+1]<=ptr[ix]): fail(f'{name}: connected row has no candidate')
                if len(ix) and not np.array_equal(edge[ix],ce[ptr[ix]]): fail(f'{name}: selected edge differs from first candidate')
                if len(ix) and (not np.array_equal(offset[ix],co[ptr[ix]]) or not np.array_equal(measure[ix],cm[ptr[ix]])): fail(f'{name}: closest projection differs from first candidate')
            unresolved=np.isin(status,[STATUS['latent_connector'],STATUS['nonfinite_coordinate']])
            if np.any(np.diff(ptr)[unresolved] != 0): fail(f'{name}: unresolved row has candidates')
            lengths=np.diff(ptr)
            if np.any(lengths):
                best=np.repeat(offset,lengths)
                # Per-candidate admissible upper bound max(10 m, best offset + 1 m), plus numeric tolerance.
                lim=np.repeat(np.maximum(10.,offset+1.),lengths)+1e-9
                if np.any(co>lim): fail(f'{name}: candidate exceeds registered offset bound')
            chunk_counts={k:int(np.count_nonzero(status==v)) for k,v in STATUS.items()}
            if rec.get('status_counts')!=chunk_counts: fail(f'{name}: receipt status counts mismatch')
            status_total.update(chunk_counts)
            candidate_total+=len(ce); candidate_max=max(candidate_max,int(lengths.max(initial=0)))
        if int(src['capture_id'][0])!=rec.get('first_capture_id') or int(src['capture_id'][-1])!=rec.get('last_capture_id'): fail(f'{name}: receipt endpoint IDs mismatch')
        split_track.update(map(str,src['capture_track'].tolist()))
        source_codes.update(map(str,src['source_code'].tolist()))
        source_groups.update(map(str,src['group_id'].tolist()))
        row_start+=n; chunk_rows_total+=n
    try: next(source_batches); fail('source has rows beyond chunk coverage')
    except StopIteration: pass
    if row_start!=N_EXPECTED or chunk_rows_total!=N_EXPECTED: fail('noncontiguous/incomplete national coverage')
    if dict(status_total)!=complete.get('status_counts'): fail('aggregate status counts mismatch completion marker')
    if sum(status_total.values())!=N_EXPECTED: fail('status total differs from national population')
    report={'schema':'national_bodily_network_domain_readback/1','status':'verified','source_rows':N_EXPECTED,'chunks':chunks,
            'source_code_counts':dict(sorted(source_codes.items())),'capture_track_counts':dict(sorted(split_track.items())),
            'group_id_distinct_count':len(source_groups),'status_counts':dict(status_total),
            'candidate_total':candidate_total,'candidate_max_per_capture':candidate_max,'saved_npz_bytes':saved_bytes,
            'verification_seconds':round(time.monotonic()-started,3),'peak_rss_kib':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            'visual_scores_or_images_read':False,'protected_outcomes_opened':False}
    out=D/'verification.json'
    payload=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if len(payload.encode())>10_000: fail('verification output exceeds 10 KB')
    out.write_text(payload)
    print(payload,end='')

if __name__=='__main__': main()
