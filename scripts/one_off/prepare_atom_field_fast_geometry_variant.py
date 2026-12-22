#!/usr/bin/env python3
"""Compact the masked region-mean field into an exact-UID geometry variant."""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B

GP=ROOT/'graph_pipeline'
SOURCE=GP/'outputs_v2_vitl_maskaware_regionmean_v1_20260925'
BASE=GP/'outputs_v2_vitl_exterior_v1_geometry'
OUT=GP/'outputs_v2_vitl_maskaware_regionmean_geometry'
K=127

def run():
    src=json.loads((SOURCE/'complete.json').read_text())
    old=json.loads((BASE/'complete.json').read_text())
    assert src['complete'] and old['complete']
    rows=np.load(BASE/'original_row.npy',mmap_mode='r')
    n=len(rows)
    assert n==src['eligible']==old['rows']
    counts=np.load(SOURCE/'retained_cells.npy',mmap_mode='r')
    assert counts.shape==(B.N,) and (counts[rows]>=8).all()
    assert np.array_equal(np.flatnonzero(counts>=8),rows)
    OUT.mkdir(parents=True,exist_ok=True)
    cp=OUT/'contract.json'
    ct=dict(source_sha256=M.sha(SOURCE/'complete.json'),
        rows_sha256=M.sha(BASE/'original_row.npy'),
        base_sha256=M.sha(BASE/'complete.json'),
        rows=n,dimension=K,original_rows=B.N,
        variant='vitl_maskaware_regionmean_v2')
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'complete.json').exists():
        done=json.loads((OUT/'complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('mask-aware compact geometry checkpoint verified');return
    srcvec=np.memmap(SOURCE/'region_mean_normed.mmap',dtype=np.float16,mode='r',shape=(B.N,K))
    destpath=OUT/'embeddings_normed.mmap'
    dst=np.memmap(destpath,dtype=np.float16,mode='r+' if destpath.exists() else 'w+',shape=(n,K))
    parts=OUT/'vector_parts';parts.mkdir(exist_ok=True)
    for a in range(0,n,200000):
        e=min(a+200000,n);rp=parts/f'{a:08d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text());assert rec['start']==a and rec['end']==e
            assert rec['sha256']==B.sha_bytes(dst[a:e])
        else:
            dst[a:e]=srcvec[rows[a:e]];dst.flush()
            assert np.isfinite(dst[a:e]).all()
            rec=dict(start=a,end=e,sha256=B.sha_bytes(dst[a:e]))
            M.save(rp,rec)
        if a%2000000==0:print('compact region mean',e,'/',n,flush=True)
    for name in ['manifest.parquet','geodata_enriched.parquet','original_row.npy']:
        p=OUT/name
        if not p.exists():p.symlink_to(BASE/name)
    M.save(OUT/'embeddings_normed_shape.json',dict(shape=[n,K],dtype='float16',
        complete=True,variant='vitl_maskaware_regionmean_v2',
        original_rows=B.N,original_row_sha256=ct['rows_sha256'],
        source_receipt_sha256=ct['source_sha256']))
    M.save(OUT/'V2_ALIGNMENT_ATTESTED.marker',dict(
        schema='v2_alignment_attestation/v1',variant='vitl_maskaware_regionmean_v2',
        rows=n,original_rows=B.N,original_row_sha256=ct['rows_sha256'],
        source_receipt_sha256=ct['source_sha256']))
    M.save(OUT/'complete.json',dict(complete=True,rows=n,dimension=K,
        original_rows=B.N,contract_sha256=M.sha(cp),
        vector_sha256=M.sha(destpath),
        scope='Mask-aware observed-region-mean geometry, exact same UID selection as exterior-v1'))
    print('mask-aware compact variant complete',n,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1]=='run'
    run()
