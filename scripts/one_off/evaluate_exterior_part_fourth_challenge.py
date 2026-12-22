#!/usr/bin/env python3
"""Prospective ranking test on frozen fourth-panel visual labels."""
import hashlib
import json
from pathlib import Path
import sys

import torch  # Load CUDA runtime before FAISS in the pinned conda environment.
import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import probe_label_free_exterior_reference as P
import build_region_first_exterior_sensitivity as B
from isolated_signal_reconstruction import load_decoder

BASE=P.PANELROOT/'exterior_part_fourth_challenge'
OUT=BASE/'frozen_score_evaluation'
LEDGER=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_part_evidence_20260925'
FEATURES={'four_source_reference':'E','eight_source_reference':'E',
          'landscape_mass_share':'E','capture_tunnel_mass_share':'C'}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def ref_scores(rm,rv,qm,qv):
    result=np.full(len(qm),np.nan,np.float32)
    faiss.omp_set_num_threads(8)
    resource=faiss.StandardGpuResources()
    for src in sorted(qm.source.unique()):
        rp=np.flatnonzero(rm.source.to_numpy()!=src)
        qp=np.flatnonzero(qm.source.to_numpy()==src)
        index=faiss.index_cpu_to_gpu(resource,1,faiss.IndexFlatIP(P.D))
        index.add(np.ascontiguousarray(rv[rp]))
        dist,where=index.search(np.ascontiguousarray(qv[qp]),P.SEARCH_K)
        photo=rm.global_index.to_numpy(np.int64)[rp]
        for i,pos in enumerate(qp):
            seen=set();scores=[]
            for similarity,j in zip(dist[i],where[i]):
                if j<0:continue
                g=int(photo[j])
                if g in seen:continue
                seen.add(g);scores.append(float(similarity))
                if len(scores)==P.K:break
            assert len(scores)==P.K,(src,int(pos),len(scores))
            result[pos]=np.mean(scores)
        del index
        print('reference source',src,'cells',len(qp),'refphotos',len(rp)//64,flush=True)
    assert np.isfinite(result).all()
    return result


def atom_scores(selected):
    meta=[];inputs=[]
    for row in selected.itertuples():
        stem=row.embedding_stem
        index_path=P.E.CODES/f'{stem}.global_index.npy'
        gi=np.load(index_path,mmap_mode='r')
        j=int(np.searchsorted(gi,row.global_index));assert gi[j]==row.global_index
        path=LEDGER/'parts'/f'{stem}.scores.npy'
        values=np.load(path,mmap_mode='r')
        assert values.shape==(len(gi),64,2)
        a=np.asarray(values[j],np.float32)
        meta.append(pd.DataFrame(dict(global_index=int(row.global_index),
            cell=np.arange(64),capture_tunnel_mass_share=a[:,0],
            landscape_mass_share=a[:,1])))
        inputs.append(dict(stem=stem,index_sha256=sha(index_path),
                           ledger_sha256=sha(path)))
    return pd.concat(meta,ignore_index=True),inputs


def main():
    selection=json.loads((BASE/'selection_complete.json').read_text())
    labels=json.loads((BASE/'cell_labels/complete.json').read_text())
    refreceipt=json.loads((P.OUT/'selection_complete.json').read_text())
    assert selection['complete'] and selection['photos']==80
    assert labels['complete'] and labels['cells']==5120
    assert refreceipt['complete'] and refreceipt['photos']==400
    q=pd.read_parquet(BASE/'selected.parquet')
    ref=pd.read_parquet(P.OUT/'reference_selected.parquet')
    assert len(q)==80 and len(ref)==400
    assert not (set(q.global_index)&set(ref.global_index))
    W,b=load_decoder(B.PARAMS)
    assert W.shape==(32768,P.D) and b.shape==(P.D,)
    rm,rv,ri=P.vectors(ref,W,b)
    qm,qv,qi=P.vectors(q,W,b)
    assert len(qm)==len(qv)==5120 and len(rm)==len(rv)==25600
    qm['eight_source_reference']=ref_scores(rm,rv,qm,qv)
    keep=rm.source.isin(['apple','commons','flickr','google']).to_numpy()
    assert len(ref)==400 and int(keep.sum())==200*64
    qm['four_source_reference']=ref_scores(rm[keep].reset_index(drop=True),rv[keep],qm,qv)
    atoms,ai=atom_scores(q)
    qm=qm.merge(atoms,on=['global_index','cell'],validate='one_to_one')
    labels=pd.read_parquet(BASE/'cell_labels/cells.parquet')
    qm=qm.merge(labels,on=['global_index','cell'],validate='one_to_one')
    assert len(qm)==5120
    per=[]
    for (g,src),x in qm.groupby(['global_index','source']):
        z=x[x.visual_label.isin(['E','C'])]
        if z.visual_label.nunique()!=2:continue
        y=z.visual_label.eq('E')
        row=dict(global_index=int(g),source=src,E=int(y.sum()),C=int((~y).sum()))
        for feature,positive in FEATURES.items():
            target=y if positive=='E' else ~y
            row[feature+'_auc']=float(roc_auc_score(target,z[feature]))
        per.append(row)
    p=pd.DataFrame(per)
    assert len(p)==27
    summaries={feature:dict(mean_auc=float(p[feature+'_auc'].mean()),
                            median_auc=float(p[feature+'_auc'].median()),
                            below_half=int((p[feature+'_auc']<.5).sum()))
               for feature in FEATURES}
    per_source={src:dict(count=int(len(x)),
        four_source_auc=float(x.four_source_reference_auc.mean()),
        eight_source_auc=float(x.eight_source_reference_auc.mean()),
        landscape_atom_auc=float(x.landscape_mass_share_auc.mean()),
        nuisance_atom_auc=float(x.capture_tunnel_mass_share_auc.mean()))
        for src,x in p.groupby('source')}
    uncertain=qm[qm.visual_label.eq('U')]
    OUT.mkdir(exist_ok=True)
    qm.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'mixed_photo_auc.csv',index=False)
    result=dict(complete=True,query_photos=80,query_cells=5120,mixed_EC_photos=27,
        reference_photos=400,restricted_reference_photos=200,
        visual_label_counts={k:int((qm.visual_label==k).sum()) for k in 'ECU'},
        feature_summary=summaries,source_summary=per_source,
        uncertain_cells=len(uncertain),reference_inputs=ri,query_inputs=qi,
        atom_inputs=ai,
        inputs={str(x):sha(x) for x in [Path(__file__),B.PARAMS,
            BASE/'selected.parquet',BASE/'selection_complete.json',
            BASE/'cell_labels/cells.parquet',BASE/'cell_labels/complete.json',
            P.OUT/'reference_selected.parquet',P.OUT/'selection_complete.json',
            LEDGER/'complete.json']},
        products={name:sha(OUT/name) for name in ['cells.parquet','mixed_photo_auc.csv']},
        scope='Frozen fourth challenge ranking only; no threshold fit or production mask')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('fourth ranking',summaries,flush=True)


if __name__=='__main__':main()
