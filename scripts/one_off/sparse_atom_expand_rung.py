#!/usr/bin/env python3
"""Expand a converged full atom-space search basis without dropping its span."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925'

def run(previous,rank):
    previous=Path(previous).resolve()
    complete=json.loads((previous.parent/'complete.json').read_text())
    assert complete['complete'] and complete['residual_relative']<=.01
    with np.load(previous) as z:base=z['atom_loadings'].astype(np.float64)
    assert base.shape[0]==B.M and rank>base.shape[1]
    target=OUT/f'full_q_k{rank}_iter0.npy'
    if target.exists():
        x=np.load(target,mmap_mode='r')
        assert x.shape==(B.M,rank)
        print('expanded search basis already exists');return
    rng=np.random.default_rng(20260925+rank)
    new=rng.standard_normal((B.M,rank-base.shape[1]))
    new-=base@(base.T@new)
    new=np.linalg.qr(new,mode='reduced')[0]
    q=np.concatenate([base,new],axis=1)
    q=np.linalg.qr(q,mode='reduced')[0].astype(np.float32)
    np.save(target,q)
    M.save(OUT/f'full_q_k{rank}_origin.json',dict(previous=str(previous),
        previous_sha256=M.sha(previous),new_rank_search_rung=rank,
        q_sha256=M.sha(target),
        note='Numerical search expansion only; no axis count selected'))
    print('expanded full atom-space basis',base.shape[1],'to',rank,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True)
    p.add_argument('--rank',type=int,required=True)
    a=p.parse_args();run(a.previous,a.rank)
