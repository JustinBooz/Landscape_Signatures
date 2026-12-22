#!/usr/bin/env python3
"""Stream every frozen scored capture through every discovered conjunction.

No refit, pixel decode, all-pairs distances, semantic shortlist, or geographic
spacing exclusion. Reservoirs are explicitly computational candidate budgets.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4'
import argparse, hashlib, json, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pyarrow.parquet as pq
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits
import human_study_reselection_context_20261013 as context

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/full_population_20261014'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_full_population_20261014')
NAT=Path('/media/jubooz/DISK_4/study_panel_20261010/national')
INDEX=Path('/home/jubooz/.cache/landscape-signatures/national-structure-20261013/CANDIDATE_INDEX.parquet')
MAX=np.iinfo(np.uint64).max

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p); tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def h64(a,seed):
    a=np.asarray(a,np.uint64).copy()^np.uint64(seed)
    with np.errstate(over='ignore'):
        a+=np.uint64(0x9e3779b97f4a7c15);a=(a^(a>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        a=(a^(a>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return a^(a>>np.uint64(31))

@njit(parallel=True)
def scan(xt,ids,eligible,complete,aa,bb,ta,tb,ha,hb,seeds):
    m=len(aa);keys=np.full((m,4,3),np.uint64(18446744073709551615));rows=np.full((m,4,3),-1,np.int64)
    counts=np.zeros((m,3,4),np.int64)
    for p in prange(m):
        for i in range(len(ids)):
            av=xt[aa[p],i]>=ta[p] if ha[p] else xt[aa[p],i]<=ta[p]
            bv=xt[bb[p],i]>=tb[p] if hb[p] else xt[bb[p],i]<=tb[p]
            role=0 if av and bv else (1 if av else (2 if bv else 3))
            counts[p,0,role]+=1
            if not eligible[i]:continue
            counts[p,1,role]+=1
            if complete[i]:counts[p,2,role]+=1
            v=np.uint64(ids[i])^seeds[p]
            v+=np.uint64(0x9e3779b97f4a7c15);v=(v^(v>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
            v=(v^(v>>np.uint64(27)))*np.uint64(0x94d049bb133111eb);v^=v>>np.uint64(31)
            if complete[i]:
                if v<keys[p,role,0]:
                    keys[p,role,1]=keys[p,role,0];rows[p,role,1]=rows[p,role,0]
                    keys[p,role,0]=v;rows[p,role,0]=i
                elif v<keys[p,role,1]:keys[p,role,1]=v;rows[p,role,1]=i
            elif v<keys[p,role,2]:keys[p,role,2]=v;rows[p,role,2]=i
    return keys,rows,counts

def extras(ids,env,eligible,source):
    """Every environmental decile × observed source has candidate access."""
    complete=eligible&np.isfinite(env).all(1);key=h64(ids,20261014)
    records=[];quantiles=[]
    for j in range(10):
        finite=eligible&np.isfinite(env[:,j]);q=np.quantile(env[finite,j],np.linspace(0,1,11));quantiles.append(q.tolist())
        bins=np.searchsorted(q[1:-1],env[:,j],side='right')
        for source_id in np.unique(source[eligible]):
            for b in range(10):
                ix=np.flatnonzero(complete&(source==source_id)&(bins==b))
                if not len(ix):continue
                take=ix[np.argsort(key[ix],kind='stable')[:2]]
                records.append(dict(kind='environment_decile_source',field=j,decile=b,source=int(source_id),population=len(ix),capture_ids=ids[take].tolist()))
    ix=np.flatnonzero(complete);take=ix[np.argpartition(key[ix],min(2047,len(ix)-1))[:2048]]
    records.append(dict(kind='uniform_complete_environment_baseline',population=len(ix),capture_ids=ids[take].tolist()))
    old=json.loads((ROOT/'outputs/human_study_20261001/urban_revision_20261014/assets/ASSETS.json').read_text())
    records.append(dict(kind='preserved_previous_comparators',capture_ids=[s['capture_id'] for s in old['singles']]))
    return records,quantiles

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--test',action='store_true');ap.add_argument('--threads',type=int,default=6);args=ap.parse_args()
    set_num_threads(args.threads);OUT.mkdir(exist_ok=True);DATA.mkdir(exist_ok=True)
    patterns=pq.read_table(INDEX).to_pandas().sort_values('candidate_id').reset_index(drop=True)
    aa=patterns.axis_a_zero_based.to_numpy();bb=patterns.axis_b_zero_based.to_numpy();ta=patterns.threshold_a.to_numpy();tb=patterns.threshold_b.to_numpy();ha=(patterns.pole_a=='high').to_numpy();hb=(patterns.pole_b=='high').to_numpy()
    seeds=h64(np.arange(len(patterns)),20261014)
    if args.test:
        rng=np.random.default_rng(14);x=rng.normal(size=(71,2112)).astype('float32');ids=np.arange(71,dtype=np.int64)
        elig=ids%3!=0;comp=ids%5!=0
        k,r,c=scan(x.T.copy(),ids,elig,comp,aa[:11],bb[:11],ta[:11],tb[:11],ha[:11],hb[:11],seeds[:11])
        for p in range(11):
            av=x[:,aa[p]]>=ta[p] if ha[p] else x[:,aa[p]]<=ta[p];bv=x[:,bb[p]]>=tb[p] if hb[p] else x[:,bb[p]]<=tb[p]
            masks=[av&bv,av&~bv,~av&bv,~av&~bv];hk=h64(ids,int(seeds[p]))
            for role,mask in enumerate(masks):
                assert c[p,0,role]==mask.sum() and c[p,1,role]==(mask&elig).sum() and c[p,2,role]==(mask&elig&comp).sum()
                for keep,slots in [(mask&elig&comp,[0,1]),(mask&elig&~comp,[2])]:
                    ix=np.flatnonzero(keep);want=ix[np.argsort(hk[ix])[:len(slots)]]
                    assert np.array_equal(r[p,role,slots][:len(want)],want)
        save(OUT/'SCANNER_TESTS.json',dict(passed=True,checks=['all_four_role_counts_against_independent_numpy','reservoir_identity_against_independent_hash_sort','complete_and_missing_environment_separation'],code_sha256=sha(__file__)))
        print('SCANNER_TESTS passed');return
    t=time.monotonic();ids=np.load(NAT/'capture_id.npy');env=np.load(NAT/'env10.npy');source=np.load(NAT/'source.npy')
    border=np.load(NAT/'border.npz');eligible=border['inside']&(border['border_distance_m']>=1024)
    complete=np.isfinite(env).all(1);lookup=np.full(9945391,-1,np.int32);lookup[ids]=np.arange(len(ids),dtype=np.int32)
    config=dict(pattern_index_sha256=sha(INDEX),code_sha256=sha(__file__),model=context.MODEL,scored_captures=len(ids),patterns=len(patterns),seed=20261014,roles=['joint','a_only','b_only','neither'],reservoir_complete_per_role=2,reservoir_missing_per_role=1,primary_minimum_separation_m=0,eligible_scored_captures=int(eligible.sum()),eligible_with_complete_environment=int((eligible&complete).sum()),eligibility='Scored capture, inside Swiss polygon and existing >=1024m boundary screen; exact polygon/window checks for finalists. No source, season, support threshold, motorway, or model-norm exclusion. Missing environment retained separately without imputation.',scope='All released capture means, not new image inference; all3461 discovered reference-bank patterns with original thresholds, not new full-corpus pattern discovery or confirmation.')
    save(OUT/'SCREEN_REGISTRATION.json',config)
    extra_path=DATA/'EXTRA_NOMINATIONS.json'
    if extra_path.exists():ex=json.loads(extra_path.read_text());assert ex['config']==config
    else:
        records,quantiles=extras(ids,env,eligible,source);ex=dict(config=config,records=records,environment_decile_edges=quantiles);save(extra_path,ex)
    extra_ids=np.array(sorted({v for r in ex['records'] for v in r['capture_ids']}),np.int64)
    m=len(patterns);keys=np.full((m,4,3),MAX,np.uint64);bestids=np.full((m,4,3),-1,np.int64);profiles=np.zeros((m,4,3,2112),np.float32);counts=np.zeros((m,3,4),np.int64);extra_profiles=np.full((len(extra_ids),2112),np.nan,np.float32)
    checkpoint=DATA/'CHECKPOINT.npz';start=0;bindings=[]
    if checkpoint.exists():
        with np.load(checkpoint) as z:
            assert str(z['config_sha'])==hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
            keys=z['keys'];bestids=z['ids'];profiles=z['profiles'];counts=z['counts'];extra_profiles=z['extras'];start=int(z['next_shard'])
        bindings=json.loads((DATA/'SHARD_BINDINGS.json').read_text())[:start]
    config_sha=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    for shard in range(start,256):
        p=context.SHARDS/f'captures_{shard:03d}.npz';receipt=json.loads(p.with_suffix('.json').read_text())
        with np.load(p) as z:cid=z['capture_id']
        ni=lookup[cid];assert (ni>=0).all() and np.array_equal(ids[ni],cid)
        mp=p.with_suffix('.mean.npy');before=mp.stat();x=np.load(mp);assert x.shape==(len(cid),2112) and x.dtype==np.float32 and np.isfinite(x).all()
        expected=next(r for r in receipt['arrays'] if Path(r['path']).name==mp.name)
        binding=context.sampled_identity(mp,expected);assert (before.st_size,before.st_mtime_ns)==(mp.stat().st_size,mp.stat().st_mtime_ns)
        lk,lr,lc=scan(x.T.copy(),cid,eligible[ni],complete[ni],aa,bb,ta,tb,ha,hb,seeds);counts+=lc
        # Merge two complete-record priorities without copying the full reservoir.
        allk=np.concatenate([keys[:,:,:2],lk[:,:,:2]],axis=2);choice=np.argsort(allk,axis=2,kind='stable')[:,:,:2]
        move=choice[:,:,1]==0;profiles[:,:,1][move]=profiles[:,:,0][move];bestids[:,:,1][move]=bestids[:,:,0][move]
        for slot in [0,1]:
            for local in [0,1]:
                take=(choice[:,:,slot]==local+2)&(lr[:,:,local]>=0)
                rows=lr[:,:,local][take];profiles[:,:,slot][take]=x[rows];bestids[:,:,slot][take]=cid[rows]
        keys[:,:,:2]=np.take_along_axis(allk,choice,axis=2)
        take=lk[:,:,2]<keys[:,:,2];rows=lr[:,:,2][take];profiles[:,:,2][take]=x[rows];bestids[:,:,2][take]=cid[rows];keys[:,:,2][take]=lk[:,:,2][take]
        wanted=np.flatnonzero(extra_ids%256==shard)
        if len(wanted):
            pos=np.searchsorted(cid,extra_ids[wanted]);assert np.array_equal(cid[pos],extra_ids[wanted]);extra_profiles[wanted]=x[pos]
        bindings.append(dict(shard=shard,rows=len(cid),profile=binding,receipt_sha256=sha(p.with_suffix('.json'))))
        if (shard+1)%8==0 or shard==255:
            tmp=checkpoint.with_suffix('.tmp.npz');np.savez(tmp,keys=keys,ids=bestids,profiles=profiles,counts=counts,extras=extra_profiles,next_shard=shard+1,config_sha=config_sha);tmp.replace(checkpoint);save(DATA/'SHARD_BINDINGS.json',bindings)
        status=dict(complete=False,shards_done=shard+1,shards_total=256,scored_captures_processed=sum(b['rows'] for b in bindings),patterns=m,seconds=round(time.monotonic()-t,1),checkpoint_next_shard=((shard+1)//8)*8)
        save(OUT/'STATUS.json',status);print(json.dumps(status),flush=True)
        del x
    assert np.all(counts[:,0,:].sum(1)==len(ids));assert np.all(counts[:,1,:].sum(1)==eligible.sum());assert np.isfinite(extra_profiles).all()
    flatids=bestids.ravel();valid=flatids>=0;allids=np.r_[flatids[valid],extra_ids];allprofiles=np.concatenate([profiles.reshape(-1,2112)[valid],extra_profiles]);unique,first=np.unique(allids,return_index=True);chosen=allprofiles[first];ni=lookup[unique]
    arrays={'capture_id':unique,'profiles':chosen,'environment_raw10':env[ni],'geographic8':np.load(NAT/'geo8.npy',mmap_mode='r')[ni],'xy':np.c_[np.load(NAT/'e.npy',mmap_mode='r')[ni],np.load(NAT/'n.npy',mmap_mode='r')[ni]],'source':source[ni],'year':np.load(NAT/'year.npy',mmap_mode='r')[ni],'n_views':np.load(NAT/'n_views.npy',mmap_mode='r')[ni],'usable':np.load(NAT/'usable.npy',mmap_mode='r')[ni],'environment_complete':complete[ni],'pattern_counts':counts,'pattern_reservoir_ids':bestids}
    with np.load(context.AXES) as z:arrays['configuration64']=context.configuration(chosen,z['scene_V'],z['scene_mean'])
    bindings_out={}
    for name,a in arrays.items():
        path=DATA/(name+'.npy');np.save(path,a,allow_pickle=False);bindings_out[name]=dict(path=str(path),sha256=sha(path),shape=list(a.shape))
    records=[]
    for j,p in patterns.iterrows():
        records.append(dict(pattern_id=p.candidate_id,category=p.category,conditions=[dict(axis=int(p.axis_a_zero_based),pole=p.pole_a,threshold=float(p.threshold_a)),dict(axis=int(p.axis_b_zero_based),pole=p.pole_b,threshold=float(p.threshold_b))],counts_all_scored=counts[j,0].tolist(),counts_eligible=counts[j,1].tolist(),counts_complete_environment=counts[j,2].tolist(),nominee_ids=bestids[j].tolist()))
    save(OUT/'ALL_PATTERN_SCREEN.json',dict(complete=True,roles=config['roles'],records=records,index_sha256=sha(INDEX)))
    result=dict(complete=True,config=config,arrays=bindings_out,nominees=len(unique),nominees_complete_environment=int(complete[ni].sum()),extra_nominations=str(extra_path),all_pattern_screen_sha256=sha(OUT/'ALL_PATTERN_SCREEN.json'),seconds=time.monotonic()-t,no_model_fit=True,no_gpu=True,no_new_image_inference=True,scientific_boundary='Reservoir depth and environment bins are compression choices, not eligibility or validated scientific thresholds; depth and scoring sensitivities follow. Every eligible capture was considered in every pattern role.')
    save(OUT/'SCREEN_COMPLETE.json',result);save(OUT/'STATUS.json',dict(complete=True,stage='screen_complete',nominees=len(unique),scored_captures=len(ids),patterns=m));print(json.dumps(dict(complete=True,nominees=len(unique),seconds=time.monotonic()-t)),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):main()
