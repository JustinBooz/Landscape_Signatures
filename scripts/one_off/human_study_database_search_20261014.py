#!/usr/bin/env python3
"""Checkpointed all-capture complete-set exchange search, CPU only.

Each pass reads every frozen profile shard once for all current starts. All six
single positions are free. Retained exchange lists are outputs of the complete
scan, never inputs defining eligibility. Existing representation is not refit.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='4'
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from human_study_database_prepare_20261014 import OUT, DATA
from human_study_full_population_20261014 import ROOT, NAT, save, sha
from human_study_reselection_context_20261013 import SHARDS, AXES
from human_study_database_metric_20261014 import ExchangeMetric, direct, test

OLD=ROOT/'outputs/human_study_20261001/image_discovery_reselection_20261014'
SCALE=np.array(json.loads((OLD/'SET_SEARCH_REGISTRATION_ROUND1.json').read_text())['distance_scaling'])
KEEP=16

def profiles(captures):
    captures=np.array(captures,dtype=np.int64); values=np.empty((len(captures),2112),np.float64)
    for shard in np.unique(captures%256):
        ix=np.flatnonzero(captures%256==shard)
        path=SHARDS/f'captures_{shard:03d}.npz'
        with np.load(path) as z:ids=z['capture_id']
        pos=np.searchsorted(ids,captures[ix]);assert np.array_equal(ids[pos],captures[ix])
        values[ix]=np.load(path.with_suffix('.mean.npy'),mmap_mode='r')[pos]
    return values

class Database:
    def __init__(self):
        assert json.loads((OUT/'PREPARED.json').read_text())['complete']
        self.ids=np.load(NAT/'capture_id.npy',mmap_mode='r');self.lookup=np.load(DATA/'capture_to_national_row.npy',mmap_mode='r')
        self.e=np.load(DATA/'environment_rank10.npy',mmap_mode='r');self.g=np.load(NAT/'geo8.npy',mmap_mode='r');self.q=np.load(NAT/'q64.npy',mmap_mode='r')
        self.xy=np.column_stack((np.load(NAT/'e.npy'),np.load(NAT/'n.npy')))
        self.source=np.load(NAT/'source.npy');self.year=np.load(NAT/'year.npy').astype(float);self.year[self.year<=0]=np.nan
        self.types=np.load(DATA/'municipality_type9.npy');self.urban=np.isin(self.types,[11,12,13]);self.peri=np.isin(self.types,[21,22,23])
        self.valid=np.load(DATA/'swiss_window_eligible.npy')&np.load(DATA/'environment_complete.npy')&np.isfinite(self.g).all(1)
        excluded=json.loads((OLD/'PHOTO_EXCLUSIONS.json').read_text())['records']
        excluded+=json.loads((OLD/'SET_SEARCH_REGISTRATION_ROUND1.json').read_text())['known_photo_exclusions']
        if (OUT/'PHOTO_EXCLUSIONS.json').exists():
            excluded+=json.loads((OUT/'PHOTO_EXCLUSIONS.json').read_text())['records']
        # Exact previously reviewed black/night capture; no inferred population filter.
        excluded.append(dict(capture_id=607268,reasons=['exact photograph reviewed: dark night sky, no discernible field landscape']))
        self.exclusions={int(x['capture_id']):x for x in excluded}
        excluded_rows=self.lookup[list(self.exclusions)];self.valid[excluded_rows[excluded_rows>=0]]=False
        if (OUT/'PHOTO_COVERAGE_REVIEW.json').exists():
            for record in json.loads((OUT/'PHOTO_COVERAGE_REVIEW.json').read_text())['records']:
                row=int(self.lookup[record['capture_id']])
                if row>=0:
                    self.urban[row]=record['visible_urban'];self.peri[row]=record['visible_periurban']
        self.rule_bindings={name:sha(OUT/name) for name in ['PREPARED.json','PHOTO_EXCLUSIONS.json','PHOTO_COVERAGE_REVIEW.json'] if (OUT/name).exists()}
        self.rule_sha=hashlib.sha256(json.dumps(self.rule_bindings,sort_keys=True).encode()).hexdigest()
        with np.load(AXES) as z:self.vq=z['scene_V'][2048:,:].T.copy();self.mq=z['scene_mean'][2048:].copy()
        old=json.loads((ROOT/'outputs/human_study_20261001/urban_revision_20261014/assets/ASSETS.json').read_text());rows=[119,120,406,407]
        self.tp=np.load(old['arrays']['profiles.npy']['path'])[rows].astype(float)
        self.tq=np.load(old['arrays']['configuration64.npy']['path'])[rows].astype(float)-self.mq
        self.te=np.load('/media/jubooz/EXTERNAL_2/human_study_image_discovery_reselection_20261014/search_environment_rank10.npy')[-4:].astype(float)
        self.tg=np.load(ROOT/'outputs/human_study_20261001/urban_revision_20261014/assets/geographic_complete8.npy')[rows].astype(float)
        self.txy=np.load(old['arrays']['site_xy.npy']['path'])[rows]

    def anchors(self, ids):
        ix=self.lookup[ids];assert (ix>=0).all()
        p=np.concatenate((profiles(ids),self.tp));q=np.concatenate((self.q[ix].astype(float),self.tq))
        # Check full-basis configuration projection against the cached national block.
        np.testing.assert_allclose(q[:len(ids)],p[:len(ids)]@self.vq,atol=2e-6,rtol=2e-5)
        e=np.concatenate((self.e[ix].astype(float),self.te));g=np.concatenate((self.g[ix].astype(float),self.tg))
        src=np.r_[self.source[ix],[3]*4];year=np.r_[self.year[ix],[2021,2026,2021,2026]]
        xy=np.concatenate((self.xy[ix],self.txy))
        return p,q,e,g,src,year,xy

def distances(p,q,e,g,ap,aq,ae,ag):
    full=np.einsum('ij,ij->i',p,p)[:,None]+np.einsum('ij,ij->i',ap,ap)[None,:]-2*p@ap.T
    cfg=np.einsum('ij,ij->i',q,q)[:,None]+np.einsum('ij,ij->i',aq,aq)[None,:]-2*q@aq.T
    cfg=np.maximum(0,cfg)
    ed=np.square(e[:,None,:]-ae[None,:,:]).mean(-1);gd=np.square(g[:,None,:]-ag[None,:,:]).sum(-1)
    return np.stack((np.sqrt(np.maximum(0,full-cfg)),np.sqrt(cfg),np.sqrt(ed),np.sqrt(gd)),axis=-1)/SCALE

def initial_states(db):
    # Old reviewed sets are starts only: no identities are fixed or quotas themed.
    states=[[90751,36842,84876,125063,355548,263116], [325946,355548,400709,68991,284392,455330]]
    rng=np.random.default_rng(202610146)
    urban=np.flatnonzero(db.valid&db.urban);peri=np.flatnonzero(db.valid&db.peri);pool=np.flatnonzero(db.valid)
    trials=[]
    for _ in range(32):
        rows=np.r_[rng.choice(urban),rng.choice(peri),rng.choice(pool,4,replace=False)]
        if len(set(rows))==6:trials.append(db.ids[rows].tolist())
    best=(-np.inf,None)
    # This finite random design sample supplies a starting point, not a site pool.
    allids=sorted({x for s in trials for x in s});a=db.anchors(allids);index={cid:i for i,cid in enumerate(allids)}
    for st in trials:
        ix=np.r_[[index[x] for x in st],np.arange(len(allids),len(allids)+4)]
        p,q,e,g,src,year,xy=[x[ix] for x in a];d=distances(p,q,e,g,p,q,e,g)
        score=direct(d,src,year)
        if score>best[0]:best=(score,st)
    states.append(best[1]);return states

def run_pass(db, states, pass_no, max_shards=None):
    directory=OUT/f'pass_{pass_no:02d}';directory.mkdir(exist_ok=True)
    ids=sorted({x for st in states for x in st});a=db.anchors(ids);ap,aq,ae,ag,src,year,axy=a
    index={cid:i for i,cid in enumerate(ids)};sets=[]
    for state in states:
        ix=np.r_[[index[x] for x in state],np.arange(len(ids),len(ids)+4)]
        dd=distances(ap[ix],aq[ix],ae[ix],ag[ix],ap[ix],aq[ix],ae[ix],ag[ix]);dd[np.arange(10),np.arange(10)]=0
        metric=ExchangeMetric(dd,src[ix],year[ix]);rows=db.lookup[state]
        sets.append(dict(ids=state,index=ix,metric=metric,urban=db.urban[rows],peri=db.peri[rows],xy=axy[ix]))
    signature=hashlib.sha256(json.dumps(states).encode()).hexdigest()
    progress_path=directory/'PROGRESS.json';start=0;lists=[[[] for _ in range(6)] for __ in states];counts=dict(scored_rows=0,eligible_rows=0,slot_eligible_comparisons=0)
    if progress_path.exists():
        cp=json.loads(progress_path.read_text());assert cp['states_sha256']==signature
        assert cp['code_sha256']==sha(__file__)
        assert cp['rules_sha256']==db.rule_sha
        start=cp['next_shard'];lists=cp['exchange_lists'];counts=cp['counts']
    started=time.monotonic();bindings=[]
    for shard in range(start,256 if max_shards is None else min(256,start+max_shards)):
        path=SHARDS/f'captures_{shard:03d}.npz'
        with np.load(path) as z:cid=z['capture_id']
        ni=db.lookup[cid];assert np.array_equal(db.ids[ni],cid)
        counts['scored_rows']+=len(cid);valid=np.flatnonzero(db.valid[ni]);counts['eligible_rows']+=len(valid)
        mp=path.with_suffix('.mean.npy');stat=mp.stat();pall=np.load(mp,mmap_mode='r')
        for begin in range(0,len(valid),4096):
            rows=valid[begin:begin+4096];national=ni[rows];p=np.asarray(pall[rows],np.float64)
            assert np.isfinite(p).all()
            dd=distances(p,db.q[national].astype(float),db.e[national].astype(float),db.g[national].astype(float),ap,aq,ae,ag)
            for si,s in enumerate(sets):
                cd=dd[:,s['index'],:];xy=db.xy[national]
                for slot in range(6):
                    # Requested urban/periurban coverage, provisionally screened by
                    # official municipal context. Final photo review is mandatory.
                    ok=np.ones(len(rows),bool)
                    if s['urban'].sum()-s['urban'][slot]==0:ok&=db.urban[national]
                    if s['peri'].sum()-s['peri'][slot]==0:ok&=db.peri[national]
                    core=[i for i in range(6) if i!=slot]+[7,9]
                    ok&=(np.square(xy[:,None,:]-s['xy'][core][None,:,:]).sum(-1)>0).all(1)
                    ix=np.flatnonzero(ok);counts['slot_eligible_comparisons']+=len(ix)
                    if not len(ix):continue
                    current=lists[si][slot];floor=current[-1]['balanced'] if len(current)>=KEEP else -np.inf
                    values=s['metric'].score(cd[ix],db.source[national[ix]],db.year[national[ix]],slot,floor=floor)
                    good=np.flatnonzero(np.isfinite(values));rank=good[np.argsort(values[good])[-KEEP:]]
                    candidates=[dict(capture_id=int(cid[rows[ix[k]]]),balanced=float(values[k])) for k in rank]
                    merged={r['capture_id']:r for r in current+candidates}
                    lists[si][slot]=sorted(merged.values(),key=lambda r:(-r['balanced'],r['capture_id']))[:KEEP]
        assert (stat.st_size,stat.st_mtime_ns)==(mp.stat().st_size,mp.stat().st_mtime_ns)
        bindings.append(dict(shard=shard,path=str(mp),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,rows=len(cid),receipt_sha256=sha(path.with_suffix('.json'))))
        cp=dict(complete=False,states=states,states_sha256=signature,code_sha256=sha(__file__),rules_sha256=db.rule_sha,rule_bindings=db.rule_bindings,next_shard=shard+1,counts=counts,exchange_lists=lists,
            base_scores=[s['metric'].base for s in sets],seconds_this_invocation=time.monotonic()-started)
        save(progress_path,cp);save(directory/f'shard_{shard:03d}.json',bindings[-1])
        save(OUT/'STATUS.json',dict(stage='full_database_exchange',pass_no=pass_no,shards_done=shard+1,shards_total=256,counts=counts,ready_for_recommendation=False))
        print(json.dumps(dict(pass_no=pass_no,shards=shard+1,rows=counts['scored_rows'],seconds=round(time.monotonic()-started,1))),flush=True)
    if cp['next_shard']<256:return None
    assert counts['scored_rows']==len(db.ids)
    next_states=[];proposals=[]
    for si,s in enumerate(sets):
        best=(s['metric'].base,None,None)
        for slot in range(6):
            for record in lists[si][slot]:
                if record['balanced']>best[0]+1e-8:best=(record['balanced'],slot,record['capture_id'])
                st=s['ids'].copy();st[slot]=record['capture_id'];proposals.append(dict(start=si,slot=slot,single_capture_ids=st,balanced=record['balanced']))
        state=s['ids'].copy()
        if best[1] is not None:state[best[1]]=best[2]
        next_states.append(state)
    cp.update(complete=True,next_states=next_states,locally_stationary=states==next_states,proposals=proposals)
    save(directory/'COMPLETE.json',cp);save(OUT/'LATEST_NUMERICAL_PROPOSALS.json',dict(complete_population_pass=True,pass_no=pass_no,ready_for_recommendation=False,proposals=proposals))
    return next_states

def state_feasibility(db, state):
    ix=db.lookup[state]; reasons=[]
    if (ix<0).any():return ['Capture absent from the frozen scored population']
    if not db.valid[ix].all():reasons.append('Exact previously reviewed unsuitable capture in provisional start')
    if not db.urban[ix].any():reasons.append('No retained evidence for required urban coverage')
    if not db.peri[ix].any():reasons.append('No retained evidence for required periurban coverage')
    if len(set(state))!=6:reasons.append('Repeated single-capture identity')
    xy=np.concatenate((db.xy[ix],db.txy[[1,3]]))
    if len(np.unique(xy,axis=0))!=8:reasons.append('Repeated place coordinates')
    return reasons

def repair_starting_states(db, states, pass_no):
    """Keep the most recent feasible state when its proposed replacement fails review.

    If the trajectory has no feasible historical state, initialize it again
    from the full population. Neither fallback fixes any later single slot.
    """
    path=OUT/f'pass_{pass_no:02d}_START_REVIEW.json'
    if path.exists():
        saved=json.loads(path.read_text());assert saved['rules_sha256']==db.rule_sha
        assert saved['incoming_states']==states
        return saved['states']
    reviewed=OUT/f'pass_{pass_no:02d}_REVIEWED_INITIALIZATION.json'
    if reviewed.exists():
        selected=json.loads(reviewed.read_text())
        assert selected['complete'] and selected['all_photos_reviewed']
        assert selected['rules_sha256']==db.rule_sha and selected['incoming_states']==states
        assert selected['source_pass_no']==pass_no-1
        assert selected['source_pass_sha256']==sha(OUT/f'pass_{pass_no-1:02d}/COMPLETE.json')
        for name,digest in selected.get('review_bindings',{}).items():assert sha(OUT/name)==digest
        assert len(selected['states'])==len(states)
        for state in selected['states']:assert not state_feasibility(db,state)
        save(path,dict(incoming_states=states,states=selected['states'],rules_sha256=db.rule_sha,rule_bindings=db.rule_bindings,
            reviewed_initialization_sha256=sha(reviewed),scope='Reviewed complete-set proposals from an earlier full scan are initialization only; all six slots remain free across the full population'))
        return selected['states']
    repaired=[];records=[]
    for i,state in enumerate(states):
        reasons=state_feasibility(db,state);new=state;fallback='none';historical_pass=None
        if reasons:
            new=None
            for previous in range(pass_no-1,-1,-1):
                receipt=OUT/f'pass_{previous:02d}/COMPLETE.json'
                if not receipt.exists():continue
                history=json.loads(receipt.read_text())
                for key in ('next_states','states'):
                    candidate=history[key][i]
                    if not state_feasibility(db,candidate):
                        new=candidate;fallback='previous_feasible_state';historical_pass=previous;break
                if new is not None:break
            if new is None:
                new=initial_states(db)[2];fallback='seeded_full_population_start'
            assert not state_feasibility(db,new)
        repaired.append(new);records.append(dict(start=i,reasons=reasons,reinitialized=bool(reasons),fallback=fallback,historical_pass=historical_pass))
    save(path,dict(incoming_states=states,states=repaired,records=records,rules_sha256=db.rule_sha,rule_bindings=db.rule_bindings,
        scope='Starting-state feasibility repair only; all six positions remain free across the full eligible database'))
    return repaired

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--benchmark-shards',type=int);ap.add_argument('--passes',type=int,default=12);args=ap.parse_args()
    db=Database();tests=test();save(OUT/'METRIC_TESTS.json',tests);assert tests['passed']
    init=OUT/'INITIAL_STATES.json'
    if init.exists():states=json.loads(init.read_text())['states']
    else:
        states=initial_states(db);save(init,dict(states=states,seed_only=True,all_six_slots_free=True,random_design_starts=32))
    save(OUT/'SEARCH_REGISTRATION.json',dict(universe=len(db.ids),eligible_with_required_measurements=int(db.valid.sum()),
        full_population_every_pass=True,all_six_slots_free=True,nomination_filter=False,thematic_partition=False,
        single_site_anchors=[],fixed_pairs=['Hombrechtikon','Worben'],scale=SCALE.tolist(),
        source_support_season_exclusions=False,known_exact_photo_exclusions=list(db.exclusions.values()),
        urban_periurban_rule='At least one urban and one periurban municipality among six singles, using official BFS nine-type codes 11–13 and 21–23 as provisional context; exact photographed morphology must subsequently establish coverage. Other municipality types unrestricted. Missing classifications remain available for other slots.',
        exact_photo_coverage_overrides='Reviewed photographs override municipal proxies for coverage, without excluding otherwise usable captures from other slots',
        rule_bindings=db.rule_bindings,rules_sha256=db.rule_sha,
        nuisance_adjustments=['source mismatch','year gap','missing year','within-place dyad','mixed single/temporal dyad'],
        objective='Same minimum eigenvalue of four-distance information, worst of ten-image/eight-place core and covariance ratios 0/.3/1; no human power claim',
        algorithm='Three starts, every eligible capture considered for each free slot; exact score or safe Rayleigh upper bound; one best improving exchange per full pass; checkpoint per shard; maximum12passes reported if reached',
        retained_exchanges_per_slot=KEEP,retained_list_is_output_not_eligibility=True,
        reviewed_initialization='An explicitly bound photographic review may supply feasible complete-set starts from previous full-scan outputs; it never restricts the next full-population exchange universe',
        code_sha256=sha(__file__),metric_sha256=sha(Path(__file__).with_name('human_study_database_metric_20261014.py'))))
    for pass_no in range(args.passes):
        receipt=OUT/f'pass_{pass_no:02d}/COMPLETE.json'
        if receipt.exists():
            completed=json.loads(receipt.read_text());next_states=completed['next_states']
            stationary=completed['locally_stationary'] and completed['rules_sha256']==db.rule_sha
        else:
            states=repair_starting_states(db,states,pass_no)
            next_states=run_pass(db,states,pass_no,args.benchmark_shards)
            stationary=next_states==states
        if next_states is None:return
        if stationary:
            save(OUT/'NUMERICAL_SEARCH_COMPLETE.json',dict(complete=True,all_population_passes=pass_no+1,one_exchange_stationary=True,states=states,global_optimum_proven=False,ready_for_recommendation=False));return
        states=next_states
    save(OUT/'NUMERICAL_SEARCH_LIMIT.json',dict(complete=False,passes=args.passes,states=states,reason='Computation budget reached before one-exchange stationarity; do not report complete selection'))

if __name__=='__main__':
    with threadpool_limits(4):main()
