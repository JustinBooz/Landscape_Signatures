#!/usr/bin/env python3
"""Unlabeled, source-excluded regional reference support on reviewed cells."""
import hashlib
import json
import sys
from pathlib import Path

# Load torch's CUDA runtime before FAISS in this pinned environment.
import torch
import faiss
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import select_within_image_atom_validation as V
import evaluate_within_image_atom_validation as E
import build_region_first_exterior_sensitivity as B
from isolated_signal_reconstruction import load_decoder
from summarize_full_corpus_region_evidence import source

INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
SUMMARY=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary/parts'
PART=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index/parts'
PANELROOT=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
PANEL1=PANELROOT/'within_image_atom_validation'
PANEL2=PANELROOT/'within_image_joint_nuisance_holdout'
PANEL3=PANELROOT/'exterior_part_third_challenge'
OUT=PANELROOT/'label_free_exterior_reference_probe'
SPEC=ROOT/'v2/label_free_exterior_reference_probe_20260925.md'
SALT=np.uint64(int.from_bytes(hashlib.sha256(b'label-free-exterior-reference-20260925-v1').digest()[:8],'little'))
NREF=50
K=8
SEARCH_K=1024
D=1024


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def hash64(a):
    with np.errstate(over='ignore'):
        z=np.asarray(a,np.uint64)^SALT
        z=z+np.uint64(0x9e3779b97f4a7c15)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return z^(z>>np.uint64(31))


def battery():
    assert len(np.unique(hash64(np.arange(10000))))==10000
    x=np.eye(3,dtype=np.float32);index=faiss.IndexFlatIP(3);index.add(x)
    dist,where=index.search(x[:1],2)
    assert where[0,0]==0 and dist[0,0]==1
    OUT.mkdir(exist_ok=True)
    save(OUT/'battery.json',dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('label-free regional reference battery PASS 2')


def select():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={str(p):sha(p) for p in [SPEC,Path(__file__)]}
    selector=json.loads((PANEL3/'selection_complete.json').read_text())
    assert selector['complete'] and selector['photos']==80
    limits=selector['source_quantiles'];assert len(limits)==8
    prior,paths=V.N.exclusions()
    extra=[*V.EXTRA,PANEL1/'selected.parquet',PANEL2/'selected.parquet',PANEL3/'selected.parquet']
    for p in extra:
        assert p.exists();prior.update(pd.read_parquet(p,columns=['global_index']).global_index.astype(int))
    previous=np.fromiter(sorted(prior),dtype=np.int64)
    inventory=json.loads((INDEX/'inventory.json').read_text())
    valid=np.load(INDEX/'patch_decode_valid.npy',mmap_mode='r')
    candidates=[];counts={s:0 for s in limits}
    for no,item in enumerate(inventory,1):
        stem=item['stem'];src=source(stem);t=limits[src]
        cols=['global_index','valid_regions','mean_landscape','mean_uncertain','mean_tunnel']
        q=pd.read_parquet(SUMMARY/f'{stem}.parquet',columns=cols)
        p=pd.read_parquet(PART/f'{stem}.parquet',columns=['global_index','capture_bits','tunnel_bits'])
        g=q.global_index.to_numpy(np.int64)
        assert len(q)==len(p)==item['frames'] and np.array_equal(g,p.global_index.to_numpy())
        assert np.array_equal(g,np.load(E.CODES/f'{stem}.global_index.npy',mmap_mode='r'))
        use=(q.valid_regions.to_numpy()==64)&valid[g]&V.distant(g,previous,10)
        use &= (p.capture_bits.to_numpy(np.uint64)|p.tunnel_bits.to_numpy(np.uint64))==0
        use &= q.mean_landscape.to_numpy()>=t['landscape_p50']
        use &= q.mean_uncertain.to_numpy()<=t['uncertain_p25']
        use &= q.mean_tunnel.to_numpy()<=t['tunnel_p25']
        rows=g[use];counts[src]+=len(rows)
        if len(rows):
            key=hash64(rows);k=min(100,len(rows));ix=np.argpartition(key,k-1)[:k]
            candidates.append(pd.DataFrame(dict(global_index=rows[ix],hash_key=key[ix],
                source=src,embedding_stem=stem)))
        if no%250==0:print('reference candidate scan',no,'/2028',flush=True)
    pool=pd.concat(candidates,ignore_index=True)
    preliminary=pd.concat([q.sort_values(['hash_key','global_index']).head(200)
                           for _,q in pool.groupby('source')],ignore_index=True)
    wanted=set(preliminary.global_index.astype(int))
    blocks=sorted({g//131072 for g in wanted})
    cols=['global_index','image_uid','sample_key','embedding_file','source']
    m=pd.concat([pd.read_parquet(INDEX/'metadata'/f'{i:04d}.parquet',columns=cols)
                 for i in blocks],ignore_index=True)
    m=m[m.global_index.isin(wanted)]
    pool=preliminary.merge(m,on=['global_index','source'],validate='one_to_one')
    chosen=[]
    for src,q in pool.groupby('source'):
        used=set()
        for row in q.sort_values(['hash_key','global_index']).itertuples():
            if row.sample_key in used:continue
            chosen.append(row._asdict());used.add(row.sample_key)
            if len(used)==NREF:break
        assert len(used)==NREF,(src,len(used),counts[src])
    s=pd.DataFrame(chosen).sort_values(['source','hash_key']).reset_index(drop=True)
    assert len(s)==8*NREF and s.global_index.is_unique and s.image_uid.is_unique
    assert (s.embedding_file.str.removesuffix('.pt')==s.embedding_stem).all()
    target=OUT/'reference_selected.parquet'
    if target.exists():pd.testing.assert_frame_equal(pd.read_parquet(target),s,check_exact=True)
    else:s.to_parquet(target,index=False)
    save(OUT/'selection_complete.json',dict(complete=True,photos=len(s),per_source=NREF,
        shards=s.embedding_stem.nunique(),candidate_counts=counts,
        salt_hex=f'{int(SALT):016x}',
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__),B.PARAMS,
            PANEL3/'selection_complete.json',INDEX/'inventory.json',*paths,*extra]},
        selected_sha256=sha(target),scope='Unlabeled numeric exterior reference; photo content not certified'))
    print('label-free reference selected',len(s),'photos',s.embedding_stem.nunique(),'shards')


def vectors(selected,W,b):
    meta=[];data=[];inputs=[]
    for stem,q in selected.groupby('embedding_stem',sort=True):
        idx=E.CODES/f'{stem}.global_index.npy';path=E.CODES/f'{stem}.codes.npz'
        gi=np.load(idx,mmap_mode='r')
        with np.load(path,allow_pickle=False) as z:
            R=sparse.csr_matrix((z['data'].astype(np.float32),z['indices'],z['indptr']),
                                shape=tuple(z['shape']))
        assert R.shape==(len(gi)*64,32768)
        for row in q.itertuples():
            j=int(np.searchsorted(gi,row.global_index));assert gi[j]==row.global_index
            v=np.asarray(R[j*64:(j+1)*64]@W,np.float32)+b
            norm=np.linalg.norm(v,axis=1)
            assert np.all(norm>0) and np.isfinite(v).all()
            data.append(np.ascontiguousarray(v/norm[:,None],np.float32))
            info=dict(global_index=int(row.global_index),image_uid=row.image_uid,
                      source=row.source,cell=np.arange(64))
            if 'panel' in selected.columns:info['panel']=row.panel
            meta.append(pd.DataFrame(info))
        inputs.append(dict(stem=stem,index_sha256=sha(idx),code_sha256=sha(path)))
    m=pd.concat(meta,ignore_index=True);v=np.vstack(data)
    assert len(m)==len(v)==len(selected)*64 and m[['global_index','cell']].duplicated().sum()==0
    return m,v,inputs


def run():
    cert=json.loads((OUT/'selection_complete.json').read_text())
    assert cert['complete'] and cert['photos']==400
    ref=pd.read_parquet(OUT/'reference_selected.parquet')
    assert sha(OUT/'reference_selected.parquet')==cert['selected_sha256']
    selected=[];labels=[]
    for name,base in [('first',PANEL1),('second',PANEL2),('third',PANEL3)]:
        s=pd.read_parquet(base/'selected.parquet');l=pd.read_parquet(base/'cell_labels/cells.parquet')
        assert len(s)==(80 if name=='third' else 96)
        s=s[['global_index','image_uid','source','embedding_stem']].copy();s['panel']=name
        l=l[['global_index','cell','visual_label']].copy();l['panel']=name
        selected.append(s);labels.append(l)
    query=pd.concat(selected,ignore_index=True)
    assert len(query)==272 and not (set(query.global_index)&set(ref.global_index))
    W,b=load_decoder(B.PARAMS)
    assert W.shape==(32768,D) and b.shape==(D,)
    rm,rv,ri=vectors(ref,W,b)
    qm,qv,qi=vectors(query,W,b)
    qm=qm.merge(pd.concat(labels,ignore_index=True),on=['panel','global_index','cell'],
                validate='one_to_one')
    assert len(qm)==len(qv)==272*64
    faiss.omp_set_num_threads(8)
    # One exact GPU index per excluded query source. GPU 1 is the idle 4090.
    resource=faiss.StandardGpuResources()
    scores=np.full(len(qm),np.nan,np.float32)
    for src in sorted(qm.source.unique()):
        rp=np.flatnonzero(rm.source.to_numpy()!=src)
        qp=np.flatnonzero(qm.source.to_numpy()==src)
        cpu=faiss.IndexFlatIP(D)
        gpu=faiss.index_cpu_to_gpu(resource,1,cpu)
        gpu.add(np.ascontiguousarray(rv[rp]))
        dist,where=gpu.search(np.ascontiguousarray(qv[qp]),SEARCH_K)
        photos=rm.global_index.to_numpy(np.int64)[rp]
        for i,pos in enumerate(qp):
            seen=set();values=[]
            for similarity,j in zip(dist[i],where[i]):
                if j<0:continue
                photo=int(photos[j])
                if photo in seen:continue
                seen.add(photo);values.append(float(similarity))
                if len(values)==K:break
            assert len(values)==K,(src,int(pos),len(values))
            scores[pos]=np.mean(values)
        del gpu,cpu
        print('cross-source reference',src,len(qp),'cells',flush=True)
    assert np.isfinite(scores).all()
    qm['exterior_reference_cosine']=scores
    per=[]
    for (panel,g,src),q in qm.groupby(['panel','global_index','source']):
        k=q[q.visual_label.isin(['E','C'])]
        if k.visual_label.nunique()!=2:continue
        per.append(dict(panel=panel,global_index=int(g),source=src,
            E=int(k.visual_label.eq('E').sum()),C=int(k.visual_label.eq('C').sum()),
            reference_auc_E=float(roc_auc_score(k.visual_label.eq('E'),
                                                 k.exterior_reference_cosine))))
    p=pd.DataFrame(per)
    assert len(p)==100
    examples={}
    for g in [1226164,4976544,9767227,8879669,12295294,12721670,9807279,
              14251684,6950956,3196022]:
        q=qm[qm.global_index.eq(g)]
        if len(q):
            examples[str(g)]=dict(median=float(q.exterior_reference_cosine.median()),
                top16_median=float(q.exterior_reference_cosine.nlargest(16).median()),
                E_median=(float(q[q.visual_label=='E'].exterior_reference_cosine.median())
                          if q.visual_label.eq('E').any() else None),
                C_median=(float(q[q.visual_label=='C'].exterior_reference_cosine.median())
                          if q.visual_label.eq('C').any() else None),
                grid=q.sort_values('cell').exterior_reference_cosine.to_numpy().reshape(8,8).round(3).tolist())
    OUT.mkdir(exist_ok=True)
    qm.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    save(OUT/'complete.json',dict(complete=True,reference_photos=400,query_photos=272,
        mean_auc_E=float(p.reference_auc_E.mean()),
        panel_means=p.groupby('panel').reference_auc_E.agg(['count','mean']).to_dict('index'),
        source_means=p.groupby('source').reference_auc_E.agg(['count','mean']).to_dict('index'),
        examples=examples,reference_inputs=ri,query_inputs=qi,
        inputs={str(path):sha(path) for path in [SPEC,Path(__file__),B.PARAMS,
            OUT/'reference_selected.parquet',OUT/'selection_complete.json',
            PANEL1/'cell_labels/cells.parquet',PANEL2/'cell_labels/cells.parquet',
            PANEL3/'cell_labels/cells.parquet']},
        products={name:sha(OUT/name) for name in ['cells.parquet','per_photo.csv']},
        scope='Unlabeled reference diagnostic on three reviewed panels; no mask threshold or national error rate'))
    print('label-free reference complete',len(p),'mixed photos',
          'mean E AUC',round(p.reference_auc_E.mean(),4))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','select','run')
    {'battery':battery,'select':select,'run':run}[sys.argv[1]]()
