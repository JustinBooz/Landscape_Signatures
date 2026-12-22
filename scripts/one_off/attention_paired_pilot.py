#!/usr/bin/env python3
"""Attention scene-graph campaign, stage 2: paired input pilot on 1,000 identical photographs (Goal 8; registration
v2/attention_campaign_eligibility_and_pilot_registration_20260927.md). Arm A = original image + E filter; arm B = covered
pixels (four fills) with the same E support; shared MoGe-3 depth. Calibration and held-out halves separated by place and
capture. This file holds the sample stage; extraction and measurement stages follow the attention-lane interfaces.
Modes: battery | sample
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
ELIG=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/eligibility_20260927';MASK=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925'
META=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata';OUT=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/pilot_paired_20260927'
N_TOTAL=1000;U_LEVELS=[(0,0),(1,2),(3,4),(5,8)];E_LEVELS=[(8,23),(24,47),(48,63),(64,64)];SEED=20260927;STEMS_PER_SOURCE=5   # archives are streamed whole: 5 per source keeps the read at ~40 tars
def receipt(stage):return OUT/f'{stage}_complete.json'
def done(stage):return receipt(stage).exists() and json.loads(receipt(stage).read_text()).get('complete')

def unpack(bits):return np.unpackbits(np.asarray(bits,dtype='<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little').astype(bool)

def n_components(mask8):
    """Number of 4-connected components of True cells on an 8×8 grid (row-major cells 0..63)."""
    from scipy import ndimage
    lab,n=ndimage.label(mask8.reshape(8,8));return int(n)

def hash_rank(uids):
    return np.array([int(hashlib.sha1(u.encode()).hexdigest()[:12],16) for u in uids],dtype=np.int64)

def sample():
    """1,000 rows: 125 per source, stratified by U level × E level with quotas for fragmented masks and real mixed scenes;
    deterministic hash order; calibration / held-out halves by place, captures never straddling."""
    if done('sample'):print('sample done');return
    import pyarrow.parquet as pq,glob
    t0=time.time();OUT.mkdir(parents=True,exist_ok=True);z=np.load(ELIG/'rows.npz',allow_pickle=True)
    E=z['E'];U=z['U'];C=z['C'];place=z['place'];src=z['source'];cap=z['capture'];dom=z['in_domain'];src_names=list(z['source_names'])
    pool=np.flatnonzero((E>=8)&(U<=8)&dom&(place>=0));print('pool',len(pool),flush=True)
    # archive (embedding_file stem) per row: the pilot reads whole archives, so the sample is drawn inside a few stems per source
    fs=sorted(glob.glob(str(META/'*.parquet')));stem_of=np.empty(len(E),dtype=object)
    for f in fs:
        t=pq.read_table(f,columns=['global_index','embedding_file']).to_pandas();stem_of[t.global_index.to_numpy()]=t.embedding_file.str.replace('.pt','',regex=False).to_numpy()
    stems_src={}
    for s_i,s_name in enumerate(src_names):
        rows_s=pool[src[pool]==s_i]
        if len(rows_s)==0:continue
        st=pd.Series(stem_of[rows_s]);cnt=st.value_counts();cand_st=cnt[cnt>=200].index.tolist() or cnt.index.tolist()
        h=sorted(cand_st,key=lambda x:hashlib.sha1((x+str(SEED)).encode()).hexdigest());stems_src[s_i]=h[:STEMS_PER_SOURCE]
        keep=np.isin(stem_of[rows_s],stems_src[s_i]);print(s_name,'stems',stems_src[s_i],'rows in stems',int(keep.sum()),flush=True)
    stem_ok=np.zeros(len(E),bool)
    for s_i,sts in stems_src.items():
        rows_s=pool[src[pool]==s_i];stem_ok[rows_s[np.isin(stem_of[rows_s],sts)]]=True
    pool=pool[stem_ok[pool]];print('pool within stems',len(pool),flush=True)
    rng=np.random.default_rng(SEED);pick=[]
    for s_i,s_name in enumerate(src_names):
        if s_name=='unknown':continue
        rows_s=pool[src[pool]==s_i]
        if len(rows_s)==0:print('no rows for source',s_name);continue
        # oversample 40 candidates per (U level × E level) cell by a deterministic hash of the row index, then fill quotas
        cand=[]
        for (ul,uh) in U_LEVELS:
            for (el,eh) in E_LEVELS:
                m=rows_s[(U[rows_s]>=ul)&(U[rows_s]<=uh)&(E[rows_s]>=el)&(E[rows_s]<=eh)]
                if len(m)==0:continue
                h=(m.astype(np.int64)*2654435761+SEED)%(2**31);o=np.argsort(h);cand.extend(m[o[:60]].tolist())
        cand=np.array(sorted(set(cand)));pb=unpack(np.load(MASK/'primary_bits.npy',mmap_mode='r')[cand]);comp=np.array([n_components(pb[i]) for i in range(len(cand))])
        frag=comp>1;mixed=C[cand]>=8
        # quotas: 125 per source; per (U level × E level) cell round-robin, ensuring >= 20 fragmented and >= 20 mixed where available
        chosen=[];cells=[(ul,uh,el,eh) for (ul,uh) in U_LEVELS for (el,eh) in E_LEVELS];per_cell={c:[] for c in cells}
        for i,r in enumerate(cand):
            for c in cells:
                if c[0]<=U[r]<=c[1] and c[2]<=E[r]<=c[3]:per_cell[c].append(i);break
        want_frag=[i for i in range(len(cand)) if frag[i]][:20];want_mixed=[i for i in range(len(cand)) if mixed[i]][:20]
        chosen=list(dict.fromkeys(want_frag+want_mixed))
        while len(chosen)<125:
            added=False
            for c in cells:
                for i in per_cell[c]:
                    if i not in chosen:chosen.append(i);added=True;break
                if len(chosen)>=125:break
            if not added:break
        chosen=chosen[:125]
        for i in chosen:pick.append(dict(global_index=int(cand[i]),source=s_name,U=int(U[cand[i]]),E=int(E[cand[i]]),C=int(C[cand[i]]),components=int(comp[i]),fragmented=bool(frag[i]),mixed=bool(mixed[i]),place=int(place[cand[i]]),capture=int(cap[cand[i]]),E_bits=np.packbits(pb[i],bitorder='little').tobytes().hex()))
        print(s_name,'chosen',len(chosen),'fragmented',int(frag[chosen].sum()),'mixed',int(mixed[chosen].sum()),flush=True)
    df=pd.DataFrame(pick)
    # halves by place hash; captures spanning both halves move to their majority half; report residual place straddles
    ph=(df.place.to_numpy().astype(np.int64)*40503+SEED)%2;df['half']=np.where(ph==0,'calibration','heldout')
    for c_,g in df.groupby('capture'):
        if g.half.nunique()>1:df.loc[g.index,'half']=g.half.mode().iloc[0]
    straddle=int(sum(1 for _,g in df.groupby('place') if g.half.nunique()>1))
    # identity for image resolution (embedding_file + sample_key + image_type, never row index)
    fs=sorted(glob.glob(str(META/'*.parquet')));need=set(df.global_index);ids=[]
    for f in fs:
        t=pq.read_table(f,columns=['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type','lv95_easting','lv95_northing','capture_date','camera_model','stl_type']).to_pandas();t=t[t.global_index.isin(need)]
        if len(t):ids.append(t)
    ids=pd.concat(ids);df=df.merge(ids,on='global_index',how='left');assert df.image_uid.notna().all()
    df=df.sort_values(['source','global_index']).reset_index(drop=True);df.to_parquet(OUT/'sample.parquet',index=False)
    M.save(receipt('sample'),dict(complete=True,rows=int(len(df)),stems=int(df.embedding_file.nunique()),by_source=df.source.value_counts().to_dict(),by_U_level={f'{a}-{b}':int(((df.U>=a)&(df.U<=b)).sum()) for a,b in U_LEVELS},by_E_level={f'{a}-{b}':int(((df.E>=a)&(df.E<=b)).sum()) for a,b in E_LEVELS},fragmented=int(df.fragmented.sum()),mixed=int(df.mixed.sum()),intact=int((df.E==64).sum()),halves=df.half.value_counts().to_dict(),places=int(df.place.nunique()),captures=int(df.capture.nunique()),place_straddles=straddle,seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('sample',len(df),df.half.value_counts().to_dict(),'straddles',straddle,f'{time.time()-t0:.0f}s',flush=True)

def battery():
    m=np.zeros(64,bool);m[[0,1,2,63]]=True;assert n_components(m)==2;m[:]=True;assert n_components(m)==1
    b=np.packbits(np.arange(64)%2==0,bitorder='little').view('<u8');assert unpack(b)[0][:4].tolist()==[True,False,True,False]
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=2,script_sha256=M.sha(__file__)));print('pilot battery PASS 2',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','sample']);a=ap.parse_args()
    dict(battery=battery,sample=sample)[a.mode]()
