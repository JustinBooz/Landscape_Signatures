#!/usr/bin/env python3
"""Full eligible-population geographic exchanges of a preferred six-single set.

No fitting, no new-image inference, and no old temporal endpoints in the score.
Every eligible row is cached once. Every free slot sees every cached candidate;
only an independently checked eigenvalue upper bound may skip exact scoring.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HS_RUN']=''
os.environ['HS_ELIGIBILITY']='T3_quality_vehicle_pano_summer'
os.environ['HS_URBAN_PROXY']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import sys,json,time,argparse,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v2_data/engineering/human_study_finish_20261014'))
import human_study_database_search_20261014 as s
from human_study_database_metric_20261014 import ExchangeMetric,nuisance
from human_study_whole_sets_10_20261013 import incidence,precision,information

OUT=ROOT/'outputs/human_study_20261001/geographic_options_20261018'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_geographic_options_20261018')
BASE=[99345,404345,7586,416675,425120,350834]
RATIOS=(0.,.3,1.)
FLOORS=(1.,.9,.8)

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp.json')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)

def direct(d,source,year):
    groups=list(range(6));i,j,_,_=incidence(groups);q=nuisance(source,year,groups)
    vals=[max(0.,float(np.linalg.eigvalsh(information(d[i,j],q,precision(groups,r)))[0])) for r in RATIOS]
    return min(vals)

class SixMetric(ExchangeMetric):
    def __init__(self,d,source,years):
        self.distances=np.asarray(d,float);self.source=np.asarray(source);self.years=np.asarray(years,float)
        self.cache={};self.scenarios=[];nodes=np.arange(6);groups=list(range(6));i,j,_,_=incidence(groups)
        q=nuisance(self.source,self.years,groups)
        for r in RATIOS:
            w=precision(groups,r);h=information(d[i,j],q,w);vals,vec=np.linalg.eigh(h)
            self.scenarios.append(dict(nodes=nodes,groups=groups,i=i,j=j,d=d[i,j],w=w,value=float(vals[0]),vector=vec[:,0]))
        self.scenarios.sort(key=lambda v:v['value']);self.base=max(0.,min(v['value'] for v in self.scenarios))

def geodata(xy):
    dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)/1000
    diameter=float(dist.max());np.fill_diagonal(dist,np.inf);nn=dist.min(1)
    return dict(mean_nearest_km=float(nn.mean()),median_nearest_km=float(np.median(nn)),minimum_nearest_km=float(nn.min()),maximum_nearest_km=float(nn.max()),diameter_km=diameter,nearest_km=nn.tolist())

def geoswap(xy,candidates,slot):
    dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)/1000
    full=np.broadcast_to(dist,(len(candidates),6,6)).copy()
    v=np.linalg.norm(candidates[:,None,:]-xy[None,:,:],axis=-1)/1000
    full[:,slot,:]=v;full[:,:,slot]=v;full[:,np.arange(6),np.arange(6)]=np.inf
    return full.min(2).mean(1)

def tests():
    rng=np.random.default_rng(20261018);n=58
    blocks=[rng.normal(size=(n,k)) for k in (24,8,10,8)]
    d=np.stack([np.linalg.norm(v[:,None,:]-v[None,:,:],axis=-1) for v in blocks],axis=-1)
    src=rng.integers(0,4,n);yr=rng.choice([2013,2021,2024,np.nan],n);m=SixMetric(d[:6,:6],src[:6],yr[:6]);err=0.;count=0
    for slot in range(6):
        calc=m.score(d[6:,:6],src[6:],yr[6:],slot,prune=False)
        for k in range(12):
            ix=list(range(6));ix[slot]=6+k;ref=direct(d[np.ix_(ix,ix)],src[ix],yr[ix]);err=max(err,abs(calc[k]-ref));assert abs(calc[k]-ref)<1e-8;count+=1
        floor=float(np.median(calc));bounded=m.score(d[6:,:6],src[6:],yr[6:],slot,floor=floor)
        assert np.isfinite(bounded[calc>floor+1e-8]).all()
        np.testing.assert_allclose(bounded[np.isfinite(bounded)],calc[np.isfinite(bounded)],rtol=1e-8,atol=1e-9)
    xy=rng.normal(size=(6,2))*10000;cand=rng.normal(size=(21,2))*10000
    for slot in range(6):
        v=geoswap(xy,cand,slot)
        for k in range(len(cand)):
            xx=xy.copy();xx[slot]=cand[k];assert abs(v[k]-geodata(xx)['mean_nearest_km'])<1e-10
    return dict(passed=True,scalar_checks=count,geography_checks=126,pruning_checks=312,max_error=err)

def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    if (OUT/'CACHE_COMPLETE.json').exists():return
    db=s.Database()
    # Reuse exact scene reviews completed since the original search.
    review=read(ROOT/'outputs/human_study_20261001/scene_alternatives_20261016/VISUAL_REVIEW.json')
    for rec in review['records']:
        row=int(db.lookup[rec['capture_id']])
        if row<0:continue
        if not rec['include']:db.valid[row]=False
        db.urban[row]='U' in rec['tags'];db.peri[row]='E' in rec['tags']
    rows=np.flatnonzero(db.valid);ids=np.asarray(db.ids[rows]);n=len(rows)
    bindings=dict(database_rules=db.rule_bindings,review_sha256=sha(ROOT/'outputs/human_study_20261001/scene_alternatives_20261016/VISUAL_REVIEW.json'),registration_sha256=sha(OUT/'REGISTRATION.json'),code_sha256=sha(__file__))
    cp=read(OUT/'CACHE_PROGRESS.json') if (OUT/'CACHE_PROGRESS.json').exists() else None
    if cp:assert cp['bindings']==bindings
    else:
        for name,value in dict(ids=ids,rows=rows,q=np.asarray(db.q[rows]),e=np.asarray(db.e[rows]),g=np.asarray(db.g[rows]),xy=db.xy[rows],source=db.source[rows],year=db.year[rows],urban=db.urban[rows],peri=db.peri[rows]).items():np.save(DATA/f'{name}.npy',value)
    p=np.lib.format.open_memmap(DATA/'p.npy',mode='r+' if cp else 'w+',dtype=np.float32,shape=(n,2112))
    lu=np.full(len(db.lookup),-1,np.int32);lu[ids]=np.arange(n)
    start=cp['next_shard'] if cp else 0;all_rows=cp['scored_rows'] if cp else 0;copied=cp['eligible_rows'] if cp else 0
    for shard in range(start,256):
        path=s.SHARDS/f'captures_{shard:03d}.npz';stat=path.with_suffix('.mean.npy').stat()
        with np.load(path) as z:cid=z['capture_id']
        ni=db.lookup[cid];assert np.array_equal(db.ids[ni],cid)
        dst=lu[cid];ok=np.flatnonzero(dst>=0);arr=np.load(path.with_suffix('.mean.npy'),mmap_mode='r')
        p[dst[ok]]=arr[ok];p.flush();all_rows+=len(cid);copied+=len(ok)
        assert (stat.st_size,stat.st_mtime_ns)==(path.with_suffix('.mean.npy').stat().st_size,path.with_suffix('.mean.npy').stat().st_mtime_ns)
        write(OUT/'cache_shards'/f'{shard:03d}.json',dict(shard=shard,scored_rows=len(cid),eligible_rows=len(ok),path=str(path),receipt_sha256=sha(path.with_suffix('.json')),mean_size=stat.st_size,mean_mtime_ns=stat.st_mtime_ns))
        write(OUT/'CACHE_PROGRESS.json',dict(bindings=bindings,next_shard=shard+1,scored_rows=all_rows,eligible_rows=copied))
        if shard%16==15:print('CACHE',shard+1,all_rows,copied,flush=True)
    assert copied==n and all_rows==len(db.ids)==9570939
    assert np.unique(ids).size==n
    for begin in range(0,n,8192):assert np.isfinite(p[begin:begin+8192]).all()
    np.testing.assert_allclose(p[lu[BASE]]@db.vq,db.q[db.lookup[BASE]],atol=2e-6,rtol=2e-5)
    write(OUT/'CACHE_COMPLETE.json',dict(complete=True,bindings=bindings,all_scored_captures=all_rows,eligible_captures=n,retained_all_eligible=True,full_profile_bytes=p.nbytes,source_shards=256,array_files={f.name:dict(bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f in DATA.glob('*.npy')}))

class Cache:
    def __init__(self):
        receipt=read(OUT/'CACHE_COMPLETE.json');assert receipt['complete']
        for name in ['ids','p','q','e','g','xy','source','year','urban','peri']:setattr(self,name,np.load(DATA/f'{name}.npy',mmap_mode='r'))
        self.lookup=np.full(9945391,-1,np.int32);self.lookup[self.ids]=np.arange(len(self.ids))
    def rows(self,state):
        ix=self.lookup[state];assert (ix>=0).all();return ix
    def arrays(self,rows):return [np.asarray(getattr(self,k)[rows],dtype=float) for k in ['p','q','e','g']]
    def score(self,state):
        ix=self.rows(state);a=self.arrays(ix);d=s.distances(*a,*a);np.fill_diagonal(d[:,:,0],0)
        d[np.arange(6),np.arange(6)]=0
        return direct(d,self.source[ix],self.year[ix])

def scan(stage,states):
    c=Cache();folder=OUT/stage;folder.mkdir(exist_ok=True);dest=DATA/stage;dest.mkdir(exist_ok=True)
    spec=dict(states=states,registration=sha(OUT/'REGISTRATION.json'),code=sha(__file__),cache=sha(OUT/'CACHE_COMPLETE.json'))
    if (folder/'COMPLETE.json').exists():assert read(folder/'COMPLETE.json')['spec']==spec;return
    signature=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest();n=len(c.ids)
    base_score=c.score(BASE);models=[]
    for st in states:
        ix=c.rows(st);a=c.arrays(ix);d=s.distances(*a,*a);d[np.arange(6),np.arange(6)]=0
        models.append(dict(state=st,ix=ix,arrays=a,metric=SixMetric(d,c.source[ix],c.year[ix]),xy=np.array(c.xy[ix])))
    cp=read(folder/'PROGRESS.json') if (folder/'PROGRESS.json').exists() else None
    if cp:assert cp['signature']==signature
    mode='r+' if cp else 'w+'
    scores=np.lib.format.open_memmap(dest/'scores.npy',mode=mode,dtype=np.float64,shape=(len(states),6,n))
    geo=np.lib.format.open_memmap(dest/'geography.npy',mode=mode,dtype=np.float64,shape=(len(states),6,n))
    if not cp:scores[:]=-np.inf;geo[:]=np.nan;scores.flush();geo.flush()
    start=cp['next_row'] if cp else 0;counts=cp['slot_considerations'] if cp else 0;beg=time.monotonic()
    for begin in range(start,n,4096):
        end=min(n,begin+4096);rows=np.arange(begin,end);a=c.arrays(rows);xy=c.xy[rows]
        for si,m in enumerate(models):
            dd=s.distances(*a,*m['arrays'])
            for slot in range(6):
                # Erstfeld is the user-approved anchor. A second pass changes
                # a different original position, keeping the first edit intact.
                if m['state'][slot]==404345 or (stage!='one_swap' and m['state'][slot]!=BASE[slot]):continue
                ok=np.ones(len(rows),bool)
                if c.urban[m['ix']].sum()-c.urban[m['ix'][slot]]==0:ok &= c.urban[rows]
                if c.peri[m['ix']].sum()-c.peri[m['ix'][slot]]==0:ok &= c.peri[rows]
                others=[k for k in range(6) if k!=slot]
                ok &= (np.square(xy[:,None,:]-m['xy'][others][None,:,:]).sum(2)>0).all(1)
                valid=np.flatnonzero(ok);counts+=len(rows)
                values=np.full(len(rows),-np.inf)
                if len(valid):values[valid]=m['metric'].score(dd[valid],c.source[rows[valid]],c.year[rows[valid]],slot,floor=.8*base_score)
                scores[si,slot,begin:end]=values;geo[si,slot,begin:end]=geoswap(m['xy'],xy,slot)
        scores.flush();geo.flush()
        write(folder/'PROGRESS.json',dict(signature=signature,next_row=end,total=n,slot_considerations=counts,seconds_this_invocation=time.monotonic()-beg))
        if (begin//4096)%16==15:print('SCAN',stage,end,'/',n,flush=True)
    write(folder/'COMPLETE.json',dict(complete=True,spec=spec,total_eligible_captures=n,all_scored_captures=9570939,slot_considerations=counts,base_score=base_score,baseline_geography=geodata(c.xy[c.rows(BASE)]),scores_path=str(dest/'scores.npy'),geography_path=str(dest/'geography.npy'),below_80_percent_safely_pruned=True,seconds_this_invocation=time.monotonic()-beg))
    select(stage)

def select(stage):
    c=Cache();folder=OUT/stage;rec=read(folder/'COMPLETE.json');scores=np.load(rec['scores_path'],mmap_mode='r');geo=np.load(rec['geography_path'],mmap_mode='r')
    exclusions=read(OUT/'PHOTO_REVIEW.json') if (OUT/'PHOTO_REVIEW.json').exists() else dict(excluded=[],coverage={})
    allowed=np.ones(len(c.ids),bool)
    for cid in exclusions['excluded']:
        k=int(c.lookup[cid])
        if k>=0:allowed[k]=False
    options=[]
    for si,st in enumerate(rec['spec']['states']):
        for ratio in FLOORS:
            pool=[]
            for slot in range(6):
                ok=allowed & (scores[si,slot]>=ratio*rec['base_score']-1e-10)
                # Apply completed exact-photo coverage review to every saved
                # alternative consistently; original full scan remains bound.
                for key,flags in exclusions['coverage'].items():
                    cid=int(key);row=int(c.lookup[cid])
                    if row<0 or not ok[row]:continue
                    state=st.copy();state[slot]=cid;ix=c.rows(state)
                    u=np.array(c.urban[ix]);p=np.array(c.peri[ix])
                    for k,x in enumerate(state):
                        if str(x) in exclusions['coverage']:u[k]=exclusions['coverage'][str(x)]['urban'];p[k]=exclusions['coverage'][str(x)]['peri']
                    if not u.any() or not p.any():ok[row]=False
                rows=np.flatnonzero(ok)
                if not len(rows):continue
                order=np.lexsort((c.ids[rows],-scores[si,slot,rows],-geo[si,slot,rows]))[:8]
                for row in rows[order]:
                    state=st.copy();state[slot]=int(c.ids[row]);ix=c.rows(state)
                    pool.append(dict(state=state,slot=slot,candidate=int(c.ids[row]),replaced=st[slot],score=float(scores[si,slot,row]),score_ratio=float(scores[si,slot,row]/rec['base_score']),geography=geodata(c.xy[ix])))
            pool.sort(key=lambda x:(-x['geography']['mean_nearest_km'],-x['score'],x['candidate'],x['slot']))
            if pool:options.append(dict(start=si,retention_floor=ratio,winner=pool[0],alternatives=pool[:8]))
    write(folder/'OPTIONS.json',dict(complete=True,options=options,scope='Outputs of the full eligible-population scan, pending exact-photo review. Retained alternatives do not restrict later population passes.',photo_review_sha256=sha(OUT/'PHOTO_REVIEW.json') if (OUT/'PHOTO_REVIEW.json').exists() else None))
    print(json.dumps([dict(floor=x['retention_floor'],start=x['start'],**x['winner']) for x in options],ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['test','prepare','one','two','select']);parser.add_argument('--stage',default='one_swap');a=parser.parse_args();OUT.mkdir(exist_ok=True)
    with threadpool_limits(4):
        if a.action=='test':r=tests();write(OUT/'ENGINEERING_CHECKS.json',r);print(r)
        elif a.action=='prepare':prepare()
        elif a.action=='one':scan('one_swap',[BASE])
        elif a.action=='two':scan('two_swaps',read(OUT/'SECOND_STAGE_STARTS.json')['states'])
        else:select(a.stage)
