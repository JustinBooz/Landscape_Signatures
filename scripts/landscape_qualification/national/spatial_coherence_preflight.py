#!/usr/bin/env python3
"""Frozen, geometry-only boundary-jitter feasibility preflight (2026-12-29)."""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

SOURCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/typology_matched_assignment_20261229/retained.npz')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_coherence_preflight_20261229')
PROTOCOL = Path('/home/jubooz/landscape_signatures/v2/spatial_coherence_preflight_protocol_20261229.md')
EXPECTED_SOURCE = '8571ccdca8159a90d9a981367e5421569e100e5815ba48e4398f709440e99d41'
NAMES = ('cell_ids','xy','official_labels','stratum_ids','stratum_keys','block_keys','cell_block_ids','train_masks','test_masks')
SEEDS = (20261230,20261231,20261232)
OFFSETS = ((1,0),(0,1),(2,0),(0,2),(5,0),(0,5),(10,0),(0,10))
RING = ((-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1))
CARD = (1,3,4,6)
RING_ADJ = tuple(tuple(j for j,(x2,y2) in enumerate(RING) if abs(x-x2)+abs(y-y2)==1) for x,y in RING)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


class Geometry:
    def __init__(self,xy,labels,strata):
        self.xy=np.asarray(xy,dtype=np.int32)
        self.original=np.asarray(labels,dtype=np.int16)
        self.strata=np.asarray(strata,dtype=np.int32)
        self.n=len(labels); self.k=int(self.original.max())+1
        assert self.xy.shape==(self.n,2)
        pos={tuple(p):i for i,p in enumerate(self.xy)}
        assert len(pos)==self.n
        self.ring=np.full((self.n,8),-1,dtype=np.int32)
        for i,(x,y) in enumerate(self.xy):
            for j,(dx,dy) in enumerate(RING):self.ring[i,j]=pos.get((int(x+dx),int(y+dy)),-1)
        self.neigh=self.ring[:,CARD]
        pairs=[]; self.edges_by_site=[[] for _ in range(self.n)]
        lag=[]; self.lags_by_site=[[] for _ in range(self.n)]
        for i,(x,y) in enumerate(self.xy):
            for d,(dx,dy) in enumerate(OFFSETS):
                j=pos.get((int(x+dx),int(y+dy)))
                if j is None:continue
                e=len(lag);lag.append((i,j,d));self.lags_by_site[i].append(e);self.lags_by_site[j].append(e)
                if d<2:
                    e2=len(pairs);pairs.append((i,j));self.edges_by_site[i].append(e2);self.edges_by_site[j].append(e2)
        self.edges=np.asarray(pairs,dtype=np.int32).reshape(-1,2)
        self.lags=np.asarray(lag,dtype=np.int32).reshape(-1,3)
        self.lag_den=np.bincount(self.lags[:,2],minlength=8)
        self.boundary=np.unique(self.edges[self.original[self.edges[:,0]]!=self.original[self.edges[:,1]]].ravel())
        self.pool={}
        for s in np.unique(self.strata[self.boundary]):
            p=self.boundary[self.strata[self.boundary]==s]
            if len(p)>1:self.pool[int(s)]=p
        self.poolfirst=np.concatenate(list(self.pool.values())) if self.pool else np.empty(0,dtype=np.int32)
        self.official_counts=np.bincount(self.original,minlength=self.k)
        self.original_components=self.components(self.original,include_ids=True)

    def simple(self,lab,site,color):
        ring=self.ring[site]; occupied=[j for j in range(8) if ring[j]>=0 and lab[ring[j]]==color]
        cardinal=[j for j in CARD if j in occupied]
        if not cardinal:return False
        seen=set(); stack=[cardinal[0]]; allowed=set(occupied)
        while stack:
            j=stack.pop()
            if j in seen:continue
            seen.add(j)
            stack.extend(q for q in RING_ADJ[j] if q in allowed and q not in seen)
        return all(j in seen for j in cardinal)

    def topology(self,lab,a,b):
        x=int(lab[a]);y=int(lab[b])
        if x==y:return False
        if not (self.simple(lab,a,x) and self.simple(lab,a,y)):return False
        lab[a]=y
        ok=self.simple(lab,b,y) and self.simple(lab,b,x)
        lab[a]=x
        return ok

    def counts(self,lab):
        a,b=self.edges.T
        cross=lab[a]!=lab[b]
        incident=np.bincount(np.concatenate((lab[a[cross]],lab[b[cross]])),minlength=self.k)
        lag_same=np.bincount(self.lags[:,2],weights=(lab[self.lags[:,0]]==lab[self.lags[:,1]]).astype(np.int8),minlength=8).astype(np.int32)
        return int(cross.sum()),incident.astype(np.int32),lag_same

    def delta(self,lab,a,b):
        touched=set(self.edges_by_site[a]);touched.update(self.edges_by_site[b])
        edge_ids=np.fromiter(touched,dtype=np.int32)
        lag_ids=np.fromiter(set(self.lags_by_site[a]).union(self.lags_by_site[b]),dtype=np.int32)
        oldx=int(lab[a]);oldy=int(lab[b])
        def vals(ids,arr):
            if not len(ids):return np.zeros((0,2),dtype=np.int16)
            uv=arr[ids,:2];return lab[uv]
        ev0=vals(edge_ids,self.edges);lv0=vals(lag_ids,self.lags)
        lab[a]=oldy;lab[b]=oldx
        ev1=vals(edge_ids,self.edges);lv1=vals(lag_ids,self.lags)
        lab[a]=oldx;lab[b]=oldy
        cross0=ev0[:,0]!=ev0[:,1];cross1=ev1[:,0]!=ev1[:,1]
        dc=int(cross1.sum()-cross0.sum())
        di=np.zeros(self.k,dtype=np.int32)
        for v,c,sign in ((ev0,cross0,-1),(ev1,cross1,1)):
            if c.any():di+=sign*np.bincount(v[c].ravel(),minlength=self.k).astype(np.int32)
        dl=np.bincount(self.lags[lag_ids,2],weights=(lv1[:,0]==lv1[:,1]).astype(np.int8)-(lv0[:,0]==lv0[:,1]).astype(np.int8),minlength=8).astype(np.int32)
        return dc,di,dl

    def components(self,lab,include_ids=False):
        seen=np.zeros(self.n,dtype=bool); sizes=[[] for _ in range(self.k)]
        comp_ids=np.full(self.n,-1,dtype=np.int32) if include_ids else None
        comp_labels=[];comp_sizes=[]
        for i in range(self.n):
            if seen[i]:continue
            color=int(lab[i]);stack=[i];seen[i]=True;sz=0;cid=len(comp_sizes)
            while stack:
                v=stack.pop();sz+=1
                if include_ids:comp_ids[v]=cid
                for w in self.neigh[v]:
                    if w>=0 and not seen[w] and lab[w]==color:
                        seen[w]=True;stack.append(int(w))
            sizes[color].append(sz);comp_labels.append(color);comp_sizes.append(sz)
        vectors=[sorted(x,reverse=True) for x in sizes]
        if include_ids:return vectors,comp_ids,np.asarray(comp_labels,dtype=np.int16),np.asarray(comp_sizes,dtype=np.int32)
        return vectors

    def component_check(self,lab):
        cur=self.components(lab);orig=self.original_components[0]
        drifts=[]; failed=[];count_failed=[]
        for t in range(self.k):
            a=orig[t];b=cur[t];m=max(len(a),len(b));drift=sum(abs((a[i] if i<len(a) else 0)-(b[i] if i<len(b) else 0)) for i in range(m))
            drifts.append(drift)
            if len(a)!=len(b):count_failed.append(t)
            if len(a)!=len(b) or drift>max(2,0.1*int(self.official_counts[t])):failed.append(t)
        return {'max_l1':max(drifts),'l1_by_type':drifts,'count_failed_types':count_failed,'failed_types':failed,'sizes':cur}

    def margins(self,cross,incident,lag,official):
        oc,oi,ol=official
        bad=[]
        if abs(cross-oc)>0.05*oc:bad.append('total_cross')
        bad += [f'type_{i}_incident' for i in range(self.k) if abs(int(incident[i])-int(oi[i]))>max(2,0.1*int(oi[i]))]
        bad += [f'lag_{d}' for d in range(8) if abs(int(lag[d])-int(ol[d]))>0.01*int(self.lag_den[d])]
        return bad

    def endpoint(self,lab):
        comp=self.component_check(lab)
        a,b=self.edges.T;mat=np.zeros((self.k,self.k),dtype=np.int32)
        np.add.at(mat,(lab[a],lab[b]),1);np.add.at(mat,(lab[b],lab[a]),1)
        origcid=self.original_components[1];origsize=self.original_components[3];origcolor=self.original_components[2]
        retain=np.bincount(origcid,weights=(lab==origcolor[origcid]),minlength=len(origsize))/origsize
        changes=lab!=self.original
        per=[]
        for t in range(self.k):
            o=self.original==t;n=lab==t
            per.append(float(np.sum(o&n)/np.sum(o|n)) if np.any(o|n) else 1.0)
        return {'components':comp,'changed_cells':int(changes.sum()),'changed_fraction':float(changes.mean()),'changed_by_type':np.bincount(self.original[changes],minlength=self.k).tolist(),'changed_type_fraction':float(np.mean(np.bincount(self.original[changes],minlength=self.k)>0)),'changed_stratum_fraction':float(len(np.unique(self.strata[changes]))/len(np.unique(self.strata))),'type_jaccard':per,'original_component_retention':retain.tolist(),'type_adjacency':mat.tolist()}


def synthetic():
    # Missing footprint, articulation and merge cases are compared against a global recount.
    def local_case(coords,labels,site,color,expected):
        if 1 not in labels:coords=coords+[(10,10)];labels=labels+[1]
        g=Geometry(np.array(coords),np.array(labels),np.zeros(len(labels),dtype=int))
        lab=g.original.copy();old=[len(x) for x in g.components(lab)]
        got=g.simple(lab,site,color);assert got==expected
        changed=lab.copy();changed[site]=1-color if color==lab[site] else color;new=[len(x) for x in g.components(changed)]
        if not expected:assert old!=new
    local_case([(0,0),(-1,0),(1,0),(0,-1),(0,1)],[0,0,0,0,0],0,0,False)
    local_case([(0,0),(-1,0),(1,0)],[1,0,0],0,0,False)
    local_case([(0,0),(-1,0),(0,-1)],[1,0,0],0,0,False)
    local_case([(0,0),(-1,0),(0,-1),(-1,-1)],[1,0,0,0],0,0,True)
    cases=[([(0,0),(1,0),(2,0),(0,1),(2,1)], [0,0,0,1,1]),
           ([(0,0),(1,0),(2,0),(1,1),(1,2)], [0,0,0,0,1]),
           ([(0,0),(1,0),(2,0),(0,1),(1,1),(2,1),(0,2),(1,2),(2,2)], [0,1,0,0,1,0,0,1,0])]
    checked=0
    for coords,labels in cases:
        g=Geometry(np.array(coords),np.array(labels),np.zeros(len(labels),dtype=int));lab=g.original.copy()
        for a in range(g.n):
            for b in range(a+1,g.n):
                if lab[a]==lab[b]:continue
                if max(abs(g.xy[a]-g.xy[b]))<3:continue
                ok=g.topology(lab,a,b); new=lab.copy();new[a],new[b]=new[b],new[a]
                oldcounts=[len(x) for x in g.components(lab)];newcounts=[len(x) for x in g.components(new)]
                if ok:assert oldcounts==newcounts
                dc,di,dl=g.delta(lab,a,b);old=g.counts(lab);now=g.counts(new)
                assert now[0]==old[0]+dc and np.array_equal(now[1],old[1]+di) and np.array_equal(now[2],old[2]+dl)
                checked+=1
    # A larger synthetic lattice checks distant pairs joined by lag edges, margins, and topology.
    coords=np.array([(x,y) for y in range(12) for x in range(12)],dtype=int)
    labels=np.array([(x//4+y//4)%3 for x,y in coords],dtype=np.int16)
    g=Geometry(coords,labels,np.zeros(len(labels),dtype=int));lab=labels.copy();base=g.counts(lab)
    assert not g.margins(*base,base)
    assert g.margins(base[0]+max(3,int(base[0]*0.1)),base[1],base[2],base)
    for a in range(g.n):
        for b in range(a+1,g.n):
            if lab[a]==lab[b] or max(abs(coords[a]-coords[b]))<3:continue
            dc,di,dl=g.delta(lab,a,b);new=lab.copy();new[a],new[b]=new[b],new[a];now=g.counts(new)
            assert now[0]==base[0]+dc and np.array_equal(now[1],base[1]+di) and np.array_equal(now[2],base[2]+dl)
            if g.topology(lab,a,b):assert [len(x) for x in g.components(new)]==[len(x) for x in g.components(lab)]
            checked+=1
    return {'status':'passed','swap_cases':checked,'explicit_cases':['missing_footprint','articulation','merge','lag_pair','margins']}


def limits():
    resource.setrlimit(resource.RLIMIT_CPU,(60,61))
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))


def run():
    # Bind hashes before reading data. Logical reads count uncompressed named arrays.
    start_wall=time.monotonic();start_cpu=time.process_time()
    src_hash=sha(Path(__file__));protocol_hash=sha(PROTOCOL);input_hash=sha(SOURCE)
    assert input_hash==EXPECTED_SOURCE
    with np.load(SOURCE,allow_pickle=False) as z:
        assert set(z.files).issuperset(NAMES)
        arrays={name:z[name] for name in NAMES}
    logical=sum(v.nbytes for v in arrays.values())
    assert logical<=32*1024*1024
    xy_raw=arrays['xy'];xy=np.rint(xy_raw-0.5).astype(np.int32);labels=arrays['official_labels'];strata=arrays['stratum_ids']
    assert len(labels)==23991 and len(np.unique(labels))==39
    assert np.array_equal(xy_raw,xy.astype(np.float64)+0.5)
    roles=np.concatenate((arrays['train_masks'],arrays['test_masks']),axis=0).T
    strata_unique,strata_index=np.unique(strata,return_inverse=True)
    g=Geometry(xy,labels,strata)
    assert g.k==39
    original_strata_counts=np.bincount(strata_index*g.k+labels,minlength=len(strata_unique)*g.k)
    original_role_counts=np.stack([np.bincount(labels[mask],minlength=g.k) for mask in roles.T])
    official=g.counts(g.original)
    init_comp=g.component_check(g.original);assert not init_comp['failed_types']
    init={'source_hash':src_hash,'protocol_hash':protocol_hash,'input_hash':input_hash,'input_bytes':SOURCE.stat().st_size,'logical_array_read_bytes':logical,'array_shapes':{k:list(v.shape) for k,v in arrays.items()},'seeds':SEEDS,'proposals_per_chain':50000,'chunk':10000,'chain_cpu_cap_s':18,'total_cpu_cap_s':60,'official_cross':official[0],'official_incident':official[1].tolist(),'official_lag_same':official[2].tolist(),'lag_denominators':g.lag_den.tolist(),'fixed_boundary_pool_cells':int(len(g.poolfirst)),'fixed_boundary_pool_fraction':float(len(g.poolfirst)/g.n),'frozen_singletons_by_type':[sum(x==1 for x in v) for v in g.original_components[0]],'original_component_sizes':g.original_components[0],'launch_command':'SETTLE_S=0 timeout 240s scripts/one_off/_gated_run.sh 28 spatial_coherence_preflight_20261229 timeout 120s /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/landscape_qualification/national/spatial_coherence_preflight.py --actual','aborted_pre_run_gate':'First gate process 1807210/1807228 stopped before Python child; review corrections applied; not an actual numeric retry.'}
    OUT.mkdir(parents=True,exist_ok=True)
    chains=[{'seed':seed,'rng':np.random.default_rng(seed),'lab':g.original.copy(),'cross':official[0],'incident':official[1].copy(),'lag':official[2].copy(),'accepted':0,'proposals':0,'trace':[],'cpu_used':0.0,'status':'running','topology_sample_pass':0} for seed in SEEDS]
    sample_cpu_start=time.process_time()
    for c in chains:
        sample_rng=np.random.default_rng(c['seed'])
        for _ in range(1000):
            a=int(g.poolfirst[sample_rng.integers(len(g.poolfirst))]);p=g.pool[int(strata[a])];b=int(p[sample_rng.integers(len(p))])
            if labels[a]!=labels[b] and max(abs(xy[a]-xy[b]))>=3 and np.array_equal(roles[a],roles[b]) and g.topology(g.original.copy(),a,b):
                c['topology_sample_pass']+=1
    init['sample_cpu_seconds']=time.process_time()-sample_cpu_start
    init['shared_setup_cpu_seconds']=time.process_time()-start_cpu
    def receipt(final=False):
        report={**init,'status':'running' if not final else 'complete','wall_seconds':time.monotonic()-start_wall,'cpu_seconds':time.process_time()-start_cpu,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'chains':[]}
        for c in chains:
            report['chains'].append({'seed':c['seed'],'status':c['status'],'proposals':c['proposals'],'accepted_swaps':c['accepted'],'topology_feasible_first_1000_sample':c['topology_sample_pass'],'trace':c['trace']})
        (OUT/'receipt.json').write_text(json.dumps(jsonable(report),indent=2))
        np.savez_compressed(OUT/'endpoints.npz',**{f'labels_{c["seed"]}':c['lab'] for c in chains},cell_ids=arrays['cell_ids'],xy=xy,official_labels=labels,stratum_ids=strata)
        return report
    receipt()
    for chunk in range(5):
        for c in chains:
            if c['status']!='running':continue
            chunk_cpu_start=time.process_time()
            lab=c['lab'];rng=c['rng']
            for _ in range(10000):
                if c['cpu_used']+time.process_time()-chunk_cpu_start>=18 or time.process_time()-start_cpu>=60:
                    c['status']='incomplete_cpu_cap';break
                a=int(g.poolfirst[rng.integers(len(g.poolfirst))]);p=g.pool[int(strata[a])];b=int(p[rng.integers(len(p))])
                c['proposals']+=1
                if lab[a]==lab[b] or max(abs(xy[a]-xy[b]))<3 or not np.array_equal(roles[a],roles[b]):continue
                top=g.topology(lab,a,b)
                if not top:continue
                dc,di,dl=g.delta(lab,a,b)
                nc=c['cross']+dc;ni=c['incident']+di;nl=c['lag']+dl
                if g.margins(nc,ni,nl,official):continue
                lab[a],lab[b]=lab[b],lab[a]
                c['cross']=nc;c['incident']=ni;c['lag']=nl;c['accepted']+=1
            actual=g.counts(lab)
            assert actual[0]==c['cross'] and np.array_equal(actual[1],c['incident']) and np.array_equal(actual[2],c['lag'])
            check=g.component_check(lab)
            c['cpu_used']+=time.process_time()-chunk_cpu_start
            c['trace'].append({'proposals':c['proposals'],'accepted_swaps':c['accepted'],'changed_cells':int(np.count_nonzero(lab!=g.original)),'cross':c['cross'],'incident':c['incident'].tolist(),'lag_same':c['lag'].tolist(),'lag_proportion':(c['lag']/g.lag_den).tolist(),'component_max_l1':check['max_l1'],'component_failed_types':check['failed_types'],'component_sizes':check['sizes'],'margin_failures':g.margins(c['cross'],c['incident'],c['lag'],official),'chain_cpu_seconds':c['cpu_used']})
            if check['failed_types']:c['status']='failed_component_geometry'
            if c['cpu_used']>=18 and c['status']=='running':c['status']='incomplete_cpu_cap'
            if c['proposals']==50000 and c['status']=='running':c['status']='complete'
            receipt()
    for c in chains:
        c['endpoint']=g.endpoint(c['lab'])
        c['endpoint']['stratum_counts_exact']=bool(np.array_equal(np.bincount(strata_index*g.k+c['lab'],minlength=len(strata_unique)*g.k),original_strata_counts))
        c['endpoint']['train_test_counts_exact']=bool(np.array_equal(np.stack([np.bincount(c['lab'][mask],minlength=g.k) for mask in roles.T]),original_role_counts))
    report=receipt(True)
    for c,r in zip(chains,report['chains']):r['endpoint']=c['endpoint'];r['endpoint_margin_failures']=g.margins(c['cross'],c['incident'],c['lag'],official)
    pairwise=[]
    for i in range(3):
        for j in range(i+1,3):pairwise.append({'seeds':[SEEDS[i],SEEDS[j]],'difference_fraction':float(np.mean(chains[i]['lab']!=chains[j]['lab']))})
    report['pairwise']=pairwise
    report['feasibility_pass']=all(c['status']=='complete' and c['endpoint']['changed_fraction']>=0.10 and c['endpoint']['stratum_counts_exact'] and c['endpoint']['train_test_counts_exact'] and not c['endpoint']['components']['failed_types'] and not g.margins(c['cross'],c['incident'],c['lag'],official) for c in chains) and all(p['difference_fraction']>=0.05 for p in pairwise)
    report['status']='feasible' if report['feasibility_pass'] else 'incomplete_or_infeasible'
    report['output_bytes_before_report']=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    (OUT/'receipt.json').write_text(json.dumps(jsonable(report),indent=2))
    (OUT/'worker_notes.md').write_text('Geometry-only finite boundary-jitter preflight. The receipt contains full diagnostics and resource accounting. This is not a visual score, a broad null result, or independent numerical certification.\n')
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<=16*1024*1024
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--synthetic',action='store_true');ap.add_argument('--actual',action='store_true');args=ap.parse_args()
    assert args.synthetic!=args.actual
    if args.synthetic:
        print(json.dumps(synthetic()))
    else:
        limits()
        try:
            r=run();print(json.dumps({'status':r['status'],'feasibility_pass':r['feasibility_pass'],'cpu_seconds':r['cpu_seconds'],'wall_seconds':r['wall_seconds']}))
        except BaseException as exc:
            OUT.mkdir(parents=True,exist_ok=True)
            (OUT/'failure.json').write_text(json.dumps({'status':'exception','error':repr(exc),'cpu_seconds':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
            raise
