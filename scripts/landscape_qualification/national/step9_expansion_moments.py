#!/usr/bin/env python3
"""Streaming, source-bound native-7B moments for the expanded Step 9 layouts.

Uses the qualified 9T1 numerical operator without changing dimensionality,
precision or within-ring geometry. Layout B uses its own relative azimuth origin.
No quartet effects or population selection occur here.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import step9_native7b_analysis as instrument

sha=instrument.sha_file
write=instrument.write_new
encode=instrument.encoded
PHASES={'A':(0.,45.),'B':(22.5,67.5)}

def verify_json_binding(obj):
    p=Path(obj['path'])
    if sha(p)!=obj['sha256']:raise ValueError(f'Bound evidence changed: {p}')
    return json.loads(p.read_bytes())

def build(extraction:Path,out:Path):
    inter_path=extraction/'interface.json';index_path=extraction/'manifest.json';done_path=extraction/'run_receipt.json'
    inter=json.loads(inter_path.read_bytes());index=json.loads(index_path.read_bytes());done=json.loads(done_path.read_bytes())
    ih=sha(inter_path)
    if done.get('status')!='complete' or done.get('interface_sha256')!=ih:raise ValueError('Complete bound extraction required')
    if sha(index_path)!=inter['population']['rows_sha256']:raise ValueError('Frozen extraction index differs')
    rows=index['rows'];groups=defaultdict(list)
    for row in rows:groups[(row['capture_key'],row['layout'],row['treatment'])].append(row)
    for (key,layout,treatment),rr in groups.items():
        if layout not in PHASES or treatment not in ('authentic','horizon_context25'):raise ValueError('Unknown measurement arm')
        if len(rr)!=8 or {(float(r['phase_deg']),r['slot']) for r in rr}!={(p,s) for p in PHASES[layout] for s in range(4)}:raise ValueError('Incomplete or duplicated eight-view field')
    keys={r['capture_key'] for r in rows}
    if len(groups)!=4*len(keys) or done['face_count']!=len(rows):raise ValueError('Each capture requires both layouts and treatments')
    binding={'schema':'step9_expansion_moments_binding/1','interface_sha256':ih,'index_sha256':sha(index_path),'run_receipt_sha256':sha(done_path),'adapter_sha256':sha(Path(__file__)),'instrument_sha256':sha(Path(instrument.__file__)),'relative_basis':'A:0,45; B:0,45 with origin22.5; common m-specific phase cancels in K2 kernel','capture_count':len(keys),'block_count':len(groups)}
    out.mkdir(parents=True,exist_ok=True);write(out/'bindings.json',encode(binding))
    if (out/'receipt.json').exists():raise FileExistsError('Completed moments already exist; no duplicate replay')
    started=time.monotonic();records=[];read_bytes=0;new_bytes=0
    for (key,layout,treatment),rr in sorted(groups.items()):
        ident=instrument.sha(encode([key,layout,treatment]));dest=out/'blocks'/ident;dest.mkdir(parents=True,exist_ok=True)
        block_path=dest/'moments.npz';rec_path=dest/'receipt.json'
        if rec_path.exists():
            old=json.loads(rec_path.read_bytes())
            if old['bindings']!=binding or old['block_sha256']!=sha(block_path):raise ValueError('Saved moment block differs')
            records.append(old);continue
        if block_path.exists():raise RuntimeError('Incomplete block needs diagnosed repair')
        slots={(float(r['phase_deg']),r['slot']):r for r in rr};fields=[];sources=[]
        for phase in PHASES[layout]:
            ring=[]
            for slot in range(4):
                row=slots[(phase,slot)];rp=Path(row['receipt_path']);rec=json.loads(rp.read_bytes());read_bytes+=rp.stat().st_size
                if rec.get('status')!='complete' or rec.get('capture_key')!=key or float(rec['phase_deg'])!=phase or rec.get('slot')!=slot:raise ValueError('Face identity differs')
                if row.get('reused'):
                    if layout!='A' or treatment!='authentic' or sha(rp)!=row['original_receipt_sha256']:raise ValueError('Reused receipt identity differs')
                elif any(rec.get(k)!=row[k] for k in ('provider','layout','treatment')):raise ValueError('Face provider or measurement arm differs')
                if rec.get('source',{}).get('rgb_sha256')!=row['rgb_sha256']:raise ValueError('Face pixels differ')
                expected_interface=row.get('original_interface_sha256',ih) if row.get('reused') else ih
                if rec.get('interface_sha256')!=expected_interface:raise ValueError('Face measurement interface differs')
                p=Path(row['regional_path']);raw=p.read_bytes();read_bytes+=len(raw)
                if instrument.sha(raw)!=rec['regional_sha256']:raise ValueError('Regional field hash differs')
                value=np.load(BytesIO(raw),allow_pickle=False)
                if value.shape!=(64,4096) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('Native regional shape/precision differs')
                ring.append(value);sources.append({'receipt_path':str(rp),'receipt_sha256':sha(rp),'regional_path':str(p),'regional_sha256':rec['regional_sha256'],'phase_deg':phase,'slot':slot,'reused':bool(row.get('reused'))})
            fields.append(np.stack(ring))
        block=instrument.block_from_fields(fields)
        tmp=block_path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**block);os.replace(tmp,block_path)
        record={'schema':'step9_expansion_moments/1','capture_key':key,'layout':layout,'treatment':treatment,'origin_deg':PHASES[layout][0],'block_path':str(block_path),'block_sha256':sha(block_path),'block_bytes':block_path.stat().st_size,'bindings':binding,'sources':sources}
        write(rec_path,encode(record));records.append(record);new_bytes+=block_path.stat().st_size+rec_path.stat().st_size
    result={'status':'complete','bindings':binding,'capture_count':len(keys),'block_count':len(records),'records':records,'regional_and_receipt_bytes_read':read_bytes,'new_output_bytes':new_bytes,'elapsed_seconds':time.monotonic()-started,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write(out/'receipt.json',encode(result));print(json.dumps({k:v for k,v in result.items() if k not in ('records','bindings')}))

def fixture():
    rng=np.random.default_rng(20261230)
    a={f'dense_m{m}':rng.normal(size=(8,9))+1j*rng.normal(size=(8,9)) for m in (1,2)};a['m0_content']=rng.normal(size=3)
    b={k:v.copy() for k,v in a.items()}
    for m in (1,2):b[f'dense_m{m}']*=np.exp(-1j*m*np.deg2rad(22.5))
    aa=instrument.kernel_terms(a,a);ab=instrument.kernel_terms(a,b)
    error=max(abs(aa[v][f]-ab[v][f]) for v in aa for f in aa[v])
    if error>1e-9:raise AssertionError('Independent azimuth-origin phase did not cancel')
    print(json.dumps({'status':'pass','origin_phase_kernel_max_abs_error':error,'interpretation':'Algebraic origin invariance only; no physicalcrop or empiricalrecurrence conclusion'}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['fixture','build']);p.add_argument('--extraction',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.command=='fixture':fixture()
    elif a.extraction is None or a.out is None:p.error('--extraction and --out required')
    else:build(a.extraction,a.out)
