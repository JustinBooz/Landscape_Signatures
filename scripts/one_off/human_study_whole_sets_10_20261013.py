#!/usr/bin/env python3
"""Bounded CPU whole-set search: six single locations plus two temporal bundles.

Scores are conditional linear-design proxies, not measured information, power,
perceptual validation, or an optimization of EEG/affect. No new model is fitted.
All ten archived endpoints enter the distance design. A separate eight-place
design uses the two AFTER endpoints. Publication requires explicit photographic
approval of every temporal pair. Inputs and the complete searched pool are bound.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "outputs/human_study_20261001/reselection_20261013/sets_10images/ASSETS.json"
DEFAULT_OUT = ROOT / "outputs/human_study_20261001/set_design_10_20261013/sets"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(p)


def incidence(groups):
    i, j = np.triu_indices(len(groups), 1)
    image = np.zeros((len(i), len(groups)))
    image[np.arange(len(i)), i] = image[np.arange(len(i)), j] = 1
    labels = sorted(set(groups)); place = np.zeros((len(groups), len(labels)))
    place[np.arange(len(groups)), [labels.index(g) for g in groups]] = 1
    return i, j, image, image @ place


def precision(groups, ratio):
    _, _, b, p = incidence(groups)
    # Keep marginal variance fixed, so covariance sensitivity is not a hidden
    # increase in overall noise. Within-place rows have a doubled place loading.
    v = np.eye(len(b)) + ratio * (b @ b.T + p @ p.T)
    sd = np.sqrt(np.diag(v)); v = v / sd[:, None] / sd[None, :]
    return np.linalg.inv(v)


def information(d, nuisance, w):
    wd = w @ d; wq = w @ nuisance
    h = d.T @ wd - (d.T @ wq) @ np.linalg.pinv(nuisance.T @ wq, rcond=1e-10) @ (nuisance.T @ wd)
    return (h + h.T) * 0.5 / len(d)


def info_metrics(h):
    e = np.linalg.eigvalsh(h)
    vals = []
    for j in range(len(h)):
        k = [q for q in range(len(h)) if q != j]
        vals.append(max(0.0, float(h[j, j] - h[j, k] @ np.linalg.pinv(h[np.ix_(k, k)], rcond=1e-10) @ h[k, j])))
    return {'minimum_eigenvalue': max(0.0, float(e[0])), 'unique_information': vals,
            'eigenvalues': e.tolist(), 'condition_number': float(e[-1] / max(e[0], 1e-15))}


def get_year(date):
    try: return float(str(date)[:4])
    except (ValueError, TypeError): return np.nan


class Engine:
    def __init__(self, args):
        self.args = args; self.assets = json.loads(args.assets.read_text())
        self.arrays = {}
        for name, rec in self.assets['arrays'].items():
            assert sha(rec['path']) == rec['sha256'], f'Changed input: {name}'
            self.arrays[name] = np.load(rec['path'])
        self.singles = self.assets['singles']; self.original_single_count = len(self.singles)
        # Only entire unusable photographs are exclusions. A capture-average
        # conjunction role is not a promised individual view or a site quota.
        self.single_exclusions = []
        eligible = []
        for s in self.singles:
            reasons = [k for k in ('entire_capture_unusable', 'enclosed_interior', 'night_or_black',
                                  'missing_photograph', 'rail_vehicle_visible') if s['flags'].get(k, False)]
            if s['capture_id'] == 1007572:
                reasons.append('Arth partial viaduct enclosure: explicit deliverable exclusion')
            if reasons: self.single_exclusions.append({'id':s['id'],'reasons':reasons})
            else: eligible.append(s)
        self.singles = eligible
        approval = json.loads(args.approved_pairs.read_text())
        approved = set(approval['approved_pair_ids'])
        self.pairs = [p for p in self.assets['temporal_pairs'] if p['pair_id'] in approved]
        assert approved == {p['pair_id'] for p in self.pairs}, 'Unknown approved pair IDs'
        assert len({p['place_id'] for p in self.pairs}) >= 2, 'Need two photographically approved places'
        self.approval = approval
        self.approval_by_pair = {r['pair_id']: r for r in approval['records']}
        for p in self.pairs:
            r = self.approval_by_pair[p['pair_id']]
            assert r['approved_for_main_temporal_arm']
            assert [r['held_asset_row_indices'][k] for k in ('before','after')] == [p['before_row'],p['after_row']]
        self.approval_sha = sha(args.approved_pairs)
        self.profiles = self.arrays['profiles.npy']; self.config = self.arrays['configuration64.npy']
        self.env = self.arrays['environment_rank10.npy']; self.xy = self.arrays['site_xy.npy']
        self.geo = np.load(args.geographic) if args.geographic else self.arrays['geographic8.npy']
        assert self.geo.shape[0] == len(self.profiles)
        self.meta = {s['profile_row']: s for s in self.singles}
        self.meta.update({r['profile_row']: r for r in self.assets['temporal_endpoints']})
        # Provenance persists in the post-endpoint core and removal analyses;
        # dropping a before endpoint does not turn its after capture into a
        # single-site producer. Group multiplicity only describes dependence.
        self.temporal_rows = {r['profile_row'] for r in self.assets['temporal_endpoints']}
        self.pool = sorted({s['profile_row'] for s in self.singles} | {p[k] for p in self.pairs for k in ('before_row', 'after_row')})
        self.use_geo = bool(np.isfinite(self.geo[self.pool]).all())
        self.names = ['content', 'configuration', 'environment_current_rank10'] + (['geographic_profile8'] if self.use_geo else [])
        self.k = len(self.names); self.nuisance_missing_year = []
        self.source = []; self.year = []
        for row in range(len(self.profiles)):
            m = self.meta.get(row, {})
            self.source.append(m.get('source', 'unknown'))
            date = m.get('date') or (m.get('capture_dates') or [None])[0]
            self.year.append(get_year(date))
        self.year = np.array(self.year); self.source = np.array(self.source)
        self.cache = {}; self.metric_cache = {}
        rng = np.random.default_rng(args.seed + 990)
        # Frozen candidate-pool scaling, independent of the proposed panel.
        a = rng.choice(self.pool, 12000); b = rng.choice(self.pool, 12000); keep = a != b
        ref = self.dist(a[keep], b[keep])
        self.scale = np.maximum(ref.std(0), 1e-12)
        self.scaling_reference = {'random_seed': args.seed + 990, 'sampled_nonself_pairs': int(keep.sum()),
                                  'scope': 'eligible reviewed candidate pool, not national population',
                                  'standard_deviations': dict(zip(self.names, self.scale.tolist()))}
        self.groups10 = list(range(6)) + [6, 6, 7, 7]
        self.ratios = (0., 0.3, 1.)
        self.weights = {(n, r): precision(self.groups10 if n == 10 else list(range(n)), r)
                        for n in (6, 7, 8, 9, 10) for r in self.ratios}
        self.search_count = 0

    def dist(self, a, b):
        a = np.asarray(a, int); b = np.asarray(b, int)
        keys = [tuple(sorted((int(i), int(j)))) for i, j in zip(a, b)]
        missing = list(dict.fromkeys(k for k in keys if k not in self.cache))
        # Lazy queried edges only; no national or dense candidate N x N table.
        for start in range(0, len(missing), 1024):
            batch = missing[start:start+1024]; x, y = np.array(batch).T
            full2 = np.square(self.profiles[x] - self.profiles[y]).sum(1)
            config2 = np.square(self.config[x] - self.config[y]).sum(1)
            assert np.min(full2 - config2) > -1e-10
            env = np.sqrt(np.square(self.env[x] - self.env[y]).mean(1))
            d = [np.sqrt(np.maximum(0, full2-config2)), np.sqrt(config2), env]
            if self.use_geo: d.append(np.linalg.norm(self.geo[x] - self.geo[y], axis=1))
            for key, val in zip(batch, np.stack(d, axis=1)): self.cache[key] = val
        return np.array([self.cache[k] for k in keys])

    def rows(self, state):
        si, pi = state
        return [self.singles[i]['profile_row'] for i in si] + [self.pairs[p][k] for p in pi for k in ('before_row', 'after_row')]

    def valid(self, state):
        si, pi = state
        if len(si) != 6 or len(set(si)) != 6 or len(pi) != 2 or len(set(pi)) != 2: return False
        pp = [self.pairs[p] for p in pi]
        if len({p['place_id'] for p in pp}) != 2: return False
        if len({p[k] for p in pp for k in ('before_scene_id','after_scene_id')}) != 4: return False
        rows = self.rows(state)
        if len(set(rows)) != 10: return False
        core = rows[:6] + [rows[7], rows[9]]
        i,j = np.triu_indices(8,1)
        return bool(np.all(np.linalg.norm(self.xy[np.array(core)[i]]-self.xy[np.array(core)[j]],axis=1) >= self.args.min_sep_m))

    def random(self, rng):
        for _ in range(20000):
            state=(tuple(sorted(rng.choice(len(self.singles),6,replace=False).tolist())),
                   tuple(sorted(rng.choice(len(self.pairs),2,replace=False).tolist())))
            if self.valid(state): return state
        raise RuntimeError('No feasible 6+2 panel found in bounded random draws')

    def design(self, rows, groups, extended=True):
        rows=np.array(rows); i,j,_,_=incidence(groups)
        distances=self.dist(rows[i],rows[j])/self.scale
        within=np.array(groups)[i]==np.array(groups)[j]
        temporal=np.array([int(row) in self.temporal_rows for row in rows])
        mixed=temporal[i]!=temporal[j]
        nuisance=[np.ones(len(i)),within.astype(float),mixed.astype(float)]
        if extended:
            nuisance.append((self.source[rows[i]]!=self.source[rows[j]]).astype(float))
            yrs=self.year[rows]; missing=~np.isfinite(yrs)
            nuisance.append(np.where(missing[i]|missing[j],0,abs(yrs[i]-yrs[j])/10))
            nuisance.append((missing[i]|missing[j]).astype(float))
        return distances,np.stack(nuisance,axis=1)

    def metric(self,state,detail=False):
        state=(tuple(sorted(state[0])),tuple(sorted(state[1])))
        if not detail and state in self.metric_cache: return self.metric_cache[state]
        rows=self.rows(state); core=rows[:6]+[rows[7],rows[9]]
        results={}; minima=[]; unique=[]
        for name, rr, groups in [('all10',rows,self.groups10),('post_core8',core,list(range(8)))]:
            d,q=self.design(rr,groups)
            scenarios=[]
            for ratio in self.ratios:
                mm=info_metrics(information(d,q,self.weights[len(rr),ratio]))
                scenarios.append(dict(shared_image_and_place_ratio=ratio,**mm))
            results[name]=scenarios
            minima.append(min(s['minimum_eigenvalue'] for s in scenarios))
            unique.append(min(s['unique_information'][1] for s in scenarios))
        envspread=float(np.mean(np.ptp(self.env[core],axis=0)))
        # Euclidean minimum spanning tree is a transparent geographic compactness
        # proxy, not driving time, access permission, or a planned field route.
        coords=self.xy[core]; ii,jj=np.triu_indices(8,1)
        edges=sorted(zip(np.linalg.norm(coords[ii]-coords[jj],axis=1),ii,jj))
        parent=list(range(8)); mst=0.
        def find(x):
            while parent[x]!=x: x=parent[x]
            return x
        for distance,x,y in edges:
            a,b=find(int(x)),find(int(y))
            if a!=b:parent[a]=b;mst+=distance
        s={'balanced':min(minima),'configuration':min(unique),'coverage':envspread,'field_mst_km':mst/1000,
           'all10_minimum':minima[0], 'core8_minimum':minima[1]}
        self.search_count += 1
        if not detail:
            self.metric_cache[state]=s; return s
        base={}
        for name,rr,groups in [('all10',rows,self.groups10),('post_core8',core,list(range(8)))]:
            d,q=self.design(rr,groups,extended=False)
            base[name]=[dict(shared_image_and_place_ratio=r,**info_metrics(information(d,q,self.weights[len(rr),r]))) for r in self.ratios]
        d,_=self.design(rows,self.groups10); i,j=np.triu_indices(10,1)
        source=(self.source[np.array(rows)[i]]!=self.source[np.array(rows)[j]]).astype(float)
        return dict(s, covariance_scenarios=results, base_nuisance_scenarios=base,
            predictor_distance_correlation=np.corrcoef(d.T).tolist(),
            source_mismatch_correlation={name:float(np.corrcoef(d[:,k],source)[0,1]) if np.std(source)>0 else None for k,name in enumerate(self.names)},
            physical_extent_km=float(np.max(np.linalg.norm(self.xy[np.array(core)[np.triu_indices(8,1)[0]]] - self.xy[np.array(core)[np.triu_indices(8,1)[1]]],axis=1))/1000),
            source_counts=dict(Counter(self.source[rows].tolist())),
            pattern_count=len({self.singles[k]['nomination']['pattern_id'] for k in state[0]}),
            geographic_profiles_complete=self.use_geo,
            design_rows=45, independent_sample_size_claim=None,
            pair_design=[{'a':int(a),'b':int(b),'distances':dict(zip(self.names,(d[k]*self.scale).tolist())),'same_place':self.groups10[a]==self.groups10[b]} for k,(a,b) in enumerate(zip(i,j))])

    def utility(self,state,objective):
        m=self.metric(state)
        if objective=='coverage':
            # Feasibility floor is declared from random-panel calibration, not
            # a sum of arbitrary coverage and information weights.
            return m['coverage'] if m['balanced'] >= self.coverage_floor else -float('inf')
        if objective=='compact':
            return -m['field_mst_km'] if m['balanced'] >= self.compact_floor and m['coverage'] >= self.environment_floor else -float('inf')
        return m[objective]

    def optimize(self,start,objective,rng,fixed_pairs=None):
        state=start; history=[]
        for iteration in range(self.args.iterations):
            best=state; score=self.utility(state,objective)
            slots=list(range(6 if fixed_pairs is not None else 8)); rng.shuffle(slots)
            for slot in slots:
                candidates=range(len(self.singles) if slot<6 else len(self.pairs))
                for candidate in candidates:
                    si=list(state[0]); pi=list(state[1])
                    if slot<6: si[slot]=candidate
                    else: pi[slot-6]=candidate
                    trial=(tuple(sorted(si)),tuple(sorted(pi)))
                    if not self.valid(trial): continue
                    v=self.utility(trial,objective)
                    if v>score+1e-12: score=v; best=trial
            joint_checked=0
            if best==state:
                # Bounded two-location escapes, explicitly not an exhaustive
                # global search. Temporal bundles remain indivisible.
                for _ in range(128):
                    si=list(state[0]);pi=list(state[1])
                    for slot in rng.choice(6 if fixed_pairs is not None else 8,2,replace=False):
                        if slot<6:si[slot]=int(rng.integers(len(self.singles)))
                        else:pi[slot-6]=int(rng.integers(len(self.pairs)))
                    trial=(tuple(sorted(si)),tuple(sorted(pi)))
                    if not self.valid(trial):continue
                    joint_checked+=1;v=self.utility(trial,objective)
                    if v>score+1e-12:score=v;best=trial
            history.append({'iteration':iteration,'score':float(score),'valid_joint_two_location_trials':joint_checked})
            if best==state: break
            state=best
        return state,history


def self_test():
    groups=list(range(6))+[6,6,7,7]
    i,j,b,p=incidence(groups)
    assert (len(i),b.shape,p.shape)==(45,(45,10),(45,8))
    assert sum(np.array(groups)[i]==np.array(groups)[j])==2
    rng=np.random.default_rng(47); d=rng.normal(size=(45,4)); q=np.c_[np.ones(45),rng.normal(size=45)]
    h=information(d,q,np.eye(45)); residual=d-q@np.linalg.lstsq(q,d,rcond=None)[0]
    assert np.allclose(h,residual.T@residual/45)
    for r in (0.,.3,1.):
        w=precision(groups,r); assert np.linalg.eigvalsh(w).min()>0
        assert np.allclose(np.diag(np.linalg.inv(w)),1)
    assert np.allclose(precision(groups,0),np.eye(45))
    return {'45_comparisons_10_exposures_8_places':True,'two_within_place_rows':True,
            'Schur_matches_explicit_residual':True,'covariance_positive_definite_and_unit_diagonal':True}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    ap.add_argument('--approved-pairs',type=Path)
    ap.add_argument('--geographic',type=Path)
    ap.add_argument('--geospatial-evidence',type=Path)
    ap.add_argument('--recipe-profiles',type=Path)
    ap.add_argument('--documented-pair-ids',nargs=2)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--seed',type=int,default=20261013)
    ap.add_argument('--random-panels',type=int,default=256)
    ap.add_argument('--restarts',type=int,default=8)
    ap.add_argument('--iterations',type=int,default=12)
    ap.add_argument('--min-sep-m',type=float,default=1000)
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args(); tests=self_test()
    if a.self_test: print(json.dumps(tests)); return
    if not a.approved_pairs: ap.error('--approved-pairs is required; numerical change is not photographic approval')
    start=time.time(); e=Engine(a); rng=np.random.default_rng(a.seed)
    random_states=[e.random(rng) for _ in range(a.random_panels)]
    random_metrics=[e.metric(s) for s in random_states]
    e.coverage_floor=float(np.median([m['balanced'] for m in random_metrics]))
    e.compact_floor=float(np.quantile([m['balanced'] for m in random_metrics],.75))
    e.environment_floor=float(np.median([m['coverage'] for m in random_metrics]))
    search_binding={'assets':sha(a.assets),'approval':sha(a.approved_pairs),'geography':sha(a.geographic) if a.geographic else None,
                    'code':sha(__file__),'seed':a.seed,'restarts':a.restarts,'iterations':a.iterations,
                    'random_panels':a.random_panels,'minimum_separation_m':a.min_sep_m}
    checkpoint=a.output/'SEARCH_CHECKPOINT.json'
    found=[]
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if saved.get('bindings')==search_binding:
            found=saved['found']
            for f in found:f['state']=(tuple(f['state'][0]),tuple(f['state'][1]))
    for objective_index,objective in enumerate(('balanced','configuration','coverage','compact')):
        srng=np.random.default_rng(a.seed+10000+objective_index)
        starts=sorted(random_states,key=lambda s:e.utility(s,objective),reverse=True)[:max(1,a.restarts//2)]
        for _ in range(a.restarts-len(starts)):
            for attempt in range(20000):
                new=e.random(srng)
                if np.isfinite(e.utility(new,objective)):break
            else:raise RuntimeError('Objective constraints infeasible in bounded draws')
            starts.append(new)
        for index,s in enumerate(starts):
            if any(f['objective']==objective and f['restart']==index for f in found):continue
            final,history=e.optimize(s,objective,np.random.default_rng(a.seed+20000+100*objective_index+index))
            found.append({'state':final,'objective':objective,'restart':index,'history':history})
            print(json.dumps({'objective':objective,'restart':index,'metrics':e.metric(final),'seconds':round(time.time()-start,1)}),flush=True)
            save(checkpoint,{'complete':False,'bindings':search_binding,'found':found,'seconds':time.time()-start})
    # Retain competing results by declared objective. A second alternative must
    # alter at least two complete location slots, not merely rename an endpoint.
    chosen=[]
    for objective in ('balanced','configuration','coverage','compact'):
        ordered=sorted(found,key=lambda f:e.utility(f['state'],objective),reverse=True)
        for f in ordered:
            state=f['state']
            if any(state==c['state'] for c in chosen): continue
            chosen.append(dict(f,display_objective=objective)); break
    for f in sorted(found,key=lambda f:e.metric(f['state'])['balanced'],reverse=True):
        st=f['state']
        if any(st==c['state'] for c in chosen):continue
        if max(len(set(st[0])&set(c['state'][0]))+len(set(st[1])&set(c['state'][1])) for c in chosen)>6:continue
        chosen.append(dict(f,display_objective='competitive_alternative'))
        if len(chosen)>=5:break
    if a.documented_pair_ids:
        fixed=tuple(sorted(i for i,p in enumerate(e.pairs) if p['pair_id'] in a.documented_pair_ids))
        assert len(fixed)==2, 'Documented pairs must have explicit photographic approval'
        fixed_runs=[]
        for k in range(a.restarts):
            frng=np.random.default_rng(a.seed+50000+k)
            for attempt in range(20000):
                s=(tuple(sorted(frng.choice(len(e.singles),6,replace=False).tolist())),fixed)
                if e.valid(s):break
            else:raise RuntimeError('Documented-pair panel infeasible')
            fs,fh=e.optimize(s,'balanced',frng,fixed_pairs=fixed)
            fixed_runs.append({'state':fs,'objective':'balanced','display_objective':'documented_construction_balanced','history':fh})
        chosen.append(max(fixed_runs,key=lambda f:e.metric(f['state'])['balanced']))
    geospatial={}
    if a.geospatial_evidence:
        geospatial={r['pair_id']:r for r in json.loads(a.geospatial_evidence.read_text())['records']}
    panels=[]
    for number,f in enumerate(chosen,1):
        st=f['state']; rows=e.rows(st); metrics=e.metric(st,detail=True)
        removal=[]; swaps=[]; core_removal=[]
        for slot in range(8):
            keep=[x for x in range(10) if x!=slot] if slot<6 else [x for x in range(10) if x not in [6+2*(slot-6),7+2*(slot-6)]]
            rr=[rows[x] for x in keep]; gr=[e.groups10[x] for x in keep]; d,q=e.design(rr,gr)
            mm=[info_metrics(information(d,q,precision(gr,r))) for r in e.ratios]
            removal.append({'slot':slot,'remaining_exposures':len(rr),'minimum_eigenvalue':min(m['minimum_eigenvalue'] for m in mm),
                'scope':'Whole location removed, so temporal endpoints remain linked; per-comparison proxy with fewer places, not causal contribution or equal-budget utility.'})
            alternatives=[]
            for c in range(len(e.singles) if slot<6 else len(e.pairs)):
                si=list(st[0]);pi=list(st[1])
                if slot<6:si[slot]=c
                else:pi[slot-6]=c
                trial=(tuple(sorted(si)),tuple(sorted(pi)))
                if trial==st or not e.valid(trial):continue
                m=e.metric(trial)
                alternatives.append({'replacement_id':e.singles[c]['id'] if slot<6 else e.pairs[c]['pair_id'],
                    'metrics':m,'balanced_delta':m['balanced']-metrics['balanced']})
            alternatives.sort(key=lambda x:x['metrics']['balanced'],reverse=True)
            swaps.append({'slot':slot,'conditional_on_other_seven_places':True,'alternatives':alternatives[:3]})
            core=rows[:6]+[rows[7],rows[9]]
            cr=[r for k,r in enumerate(core) if k!=slot]
            cd,cq=e.design(cr,list(range(7)))
            cm=[info_metrics(information(cd,cq,precision(list(range(7)),r))) for r in e.ratios]
            core_removal.append({'slot':slot,'kind':'single' if slot<6 else 'temporal_after_endpoint',
                'core8_minimum':metrics['core8_minimum'],'remaining7_minimum':min(m['minimum_eigenvalue'] for m in cm),
                'scope':'Added spatial contribution assessed in post-endpoint core; normalized per comparison, not equal-budget replacement or causal effect.'})
        percentiles={k:float(np.mean([m[k]<=metrics[k] for m in random_metrics])*100) for k in ('balanced','configuration','coverage')}
        conditional=[]
        for _ in range(128):
            for attempt in range(20000):
                cs=(tuple(sorted(rng.choice(len(e.singles),6,replace=False).tolist())),st[1])
                if e.valid(cs):break
            else:raise RuntimeError('Conditional baseline infeasible')
            conditional.append({'single_ids':[e.singles[i]['id'] for i in cs[0]],'metrics':e.metric(cs)})
        conditional_percentiles={k:float(np.mean([m['metrics'][k]<=metrics[k] for m in conditional])*100) for k in ('balanced','configuration','coverage')}
        panel={'set_id':f'SET{number:02}','objective':f['display_objective'],'single_ids':[e.singles[i]['id'] for i in st[0]],
            'single_capture_ids':[e.singles[i]['capture_id'] for i in st[0]],'pair_ids':[e.pairs[p]['pair_id'] for p in st[1]],
            'profile_rows':rows,'post_core_rows':rows[:6]+[rows[7],rows[9]],'exposure_count':10,'physical_place_count':8,
            'singles':[e.singles[i] for i in st[0]],'temporal_pairs':[e.pairs[p] for p in st[1]],
            'temporal_construction_approval':[e.approval_by_pair[e.pairs[p]['pair_id']] for p in st[1]],
            'temporal_endpoints':[e.meta[r] for r in rows[6:]],
            'row_order_scope':'Indices for distance accounting only; not the experimental presentation order.',
            'metrics':metrics,'percentile_vs_feasible_random_panels':percentiles,'removal_sensitivity':removal,
            'conditional_random_singles_same_two_pairs':{'count':len(conditional),'percentiles':conditional_percentiles,'draws':conditional},
            'post_core_place_removal':core_removal,
            'within_pair_changes':[row for row in metrics['pair_design'] if row['same_place']],
            'conditional_replacements':swaps,'search_history':f['history'],
            'interpretation':'Competitive whole set under the named proxy and searched pool; all ten endpoints enter45 dependent comparisons. Eight-place spatial core assessed separately. Not human information, power, EEG/affect optimality, or a national optimum.'}
        if f['display_objective']=='documented_construction_balanced':
            panel['construction_pair_constraint']='Hombrechtikon and Worben fixed by independent construction chronology; six singles optimized jointly with all four endpoints.'
        for pair in panel['temporal_pairs']:
            pair.setdefault('upstream_dramatic_visual_change_status',pair.get('dramatic_visual_change_status'))
            pair['dramatic_visual_change_status']='Exact endpoint pair approved in bound CONSTRUCTION_PHOTO_AUDIT; see phase confidence and confounds.'
            pair['construction_photo_approval']=e.approval_by_pair[pair['pair_id']]
            if pair['pair_id'] in geospatial:
                g=geospatial[pair['pair_id']]
                pair['registered_non_garage_100m']=g['radius_metrics']['100']['classification_groups']['known_non_garage']
                pair['registered_area_scope']='Current registered ground area, dates strictly between captures, near both endpoint coordinates. Explicit underground and garage/parking records excluded from this added measure; original building_area remains gross, not net visual change.'
        save(a.output/f'{panel["set_id"]}.json',panel);panels.append(panel)
    # Recipes change only the approved temporal rows; single-site scores and all
    # normalization, geography, environment, and memberships remain fixed.
    recipe_checks=None
    if a.recipe_profiles:
        original_p=e.profiles.copy();original_q=e.config.copy()
        original_cache=e.cache;original_metric_cache=e.metric_cache
        with np.load(a.recipe_profiles) as z:
            rr=z['profile_rows'].astype(int)
            assert np.allclose(e.profiles[rr],z['profiles_corpus_crop'],rtol=0,atol=1e-7)
            assert np.allclose(e.config[rr],z['configuration_corpus_crop'],rtol=0,atol=1e-7)
            recipe_checks={'corpus_crop_profile_max_abs':float(np.max(abs(e.profiles[rr]-z['profiles_corpus_crop']))),
                           'corpus_crop_config_max_abs':float(np.max(abs(e.config[rr]-z['configuration_corpus_crop'])))}
            for recipe in ('horizontal_cube','full_sphere'):
                e.profiles=original_p.copy();e.config=original_q.copy()
                e.profiles[rr]=z['profiles_'+recipe];e.config[rr]=z['configuration_'+recipe]
                e.cache={};e.metric_cache={}
                for panel,f in zip(panels,chosen):
                    m=e.metric(f['state'],detail=True)
                    panel.setdefault('temporal_recipe_sensitivity',{})[recipe]={k:m[k] for k in
                        ('balanced','configuration','coverage','all10_minimum','core8_minimum','covariance_scenarios','pair_design')}
            e.profiles=original_p;e.config=original_q;e.cache=original_cache;e.metric_cache=original_metric_cache
        for panel in panels:
            panel['temporal_recipe_sensitivity_scope']='Only temporal endpoint recipe changes; primary singles and fixed pool scaling retained. Recipe sensitivity is not equivalent to scoring every study panorama under one common full-sphere recipe.'
            save(a.output/f'{panel["set_id"]}.json',panel)
    result={'schema':'human-study-10-exposure-whole-set-search-v1','complete':True,'created_at':datetime.now(timezone.utc).isoformat(),
        'checks':tests,'protocol':{'singles':6,'temporal_pairs':2,'exposures':10,'physical_places':8,'dependent_comparison_rows':45},
        'inputs':{'assets':str(a.assets),'assets_sha256':sha(a.assets),'photographic_approval':str(a.approved_pairs),'photographic_approval_sha256':sha(a.approved_pairs),
                  'geographic_sidecar':str(a.geographic) if a.geographic else None,'geographic_sha256':sha(a.geographic) if a.geographic else None,'code_sha256':sha(__file__)},
        'additional_evidence':{'geospatial':str(a.geospatial_evidence) if a.geospatial_evidence else None,'geospatial_sha256':sha(a.geospatial_evidence) if a.geospatial_evidence else None,
                              'recipe_profiles':str(a.recipe_profiles) if a.recipe_profiles else None,'recipe_profiles_sha256':sha(a.recipe_profiles) if a.recipe_profiles else None,'recipe_binding_checks':recipe_checks},
        'searched_pool':{'singles':len(e.singles),'temporal_pairs':len(e.pairs),'temporal_places':len({p['place_id'] for p in e.pairs}),
            'single_ids':[s['id'] for s in e.singles],'approved_pair_ids':[p['pair_id'] for p in e.pairs],'minimum_place_separation_m':a.min_sep_m,
            'excluded_singles_retained_in_source_assets':e.single_exclusions,
            'search_limit':'Reviewed63 singles and explicitly photo-approved temporal inventory; no national optimum claim.'},
        'distance_columns':e.names,'fixed_scaling':e.scaling_reference,
        'objective_definitions':{'balanced':'Maximize the worst covariance-scenario minimum eigenvalue of nuisance-adjusted distance information across ALL10 and post-core8 designs, using fixed candidate-scale units.',
            'configuration':'Maximize worst-scenario unique configuration information after other distance columns and nuisance adjustment, across all10 and post-core8.',
            'coverage':'Maximize mean span of ten current environmental reference-bank ranks in the eight-place core, subject to balanced proxy >= feasible-random median.',
            'compact':'Minimize Euclidean eight-place minimum spanning tree, subject to balanced proxy >= random75th percentile and environment span >= random median. This is not a road itinerary.',
            'documented_construction_balanced':'Same balanced proxy with the two explicitly requested construction pairs fixed; only six single locations vary.',
            'compact_balanced_floor':e.compact_floor,'compact_environment_floor':e.environment_floor,
            'coverage_balanced_floor':e.coverage_floor,'selection_status':'Exploratory proxy objectives; neither entropy reduction nor actual human precision is estimated.'},
        'covariance':'Unit-diagonal normalization of I+lambda(Bimage Bimage^T+Bplace Bplace^T), lambda in[0,.3,1]; assumed sensitivity scenarios, not fitted human noise.',
        'nuisance':['intercept','within-place indicator','mixed-single/temporal indicator','source mismatch','absolute capture-year gap/10','missing year indicator'],
        'limitations':['Capture means do not score full interactive spheres or future field panoramas.','Current environment is shared at BEFORE coordinate; no historical environmental delta is inferred.',
            'Support measurements differ across single and temporal producers; not treated as interchangeable nuisance values.','Geographic profile included only if exact sidecar complete for every eligible endpoint.',
            'No actual human response simulation, information bits or power estimation. The criterion pertains to a linear dissimilarity-distance explanation only, not all multimodal endpoints.',
            'Individual-view versus capture-average role and field feasibility cautions retained per site.','Search uses sequential complete-slot exchanges and multiple starts; does not prove global optimum.'],
        'geographic_complete':e.use_geo,'random_baseline':{'seed':a.seed,'count':len(random_states),'metrics':random_metrics,
             'states':[{'single_ids':[e.singles[i]['id'] for i in s[0]],'pair_ids':[e.pairs[i]['pair_id'] for i in s[1]]} for s in random_states]},
        'sets':[{'set_id':p['set_id'],'path':str(a.output/f'{p["set_id"]}.json'),'objective':p['objective'],'metrics':{k:p['metrics'][k] for k in ('balanced','configuration','coverage')},'percentiles':p['percentile_vs_feasible_random_panels']} for p in panels],
        'evaluated_distinct_sets':len(e.metric_cache),'lazy_edges_computed':len(e.cache),'seconds':time.time()-start}
    assert all(e.valid(f['state']) for f in chosen)
    assert sha(a.approved_pairs)==e.approval_sha, 'Photographic approval changed during search; rerun against the final evidence'
    save(a.output/'COMPLETE_SETS.json',result)
    print(json.dumps({'complete':True,'sets':len(panels),'output':str(a.output),'seconds':time.time()-start}),flush=True)


if __name__=='__main__':main()
