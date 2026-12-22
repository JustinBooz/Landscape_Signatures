#!/usr/bin/env python3
"""Full-population controls on exact same-image masks, no new visual fitting."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(v,'4')
import argparse,ctypes,json,resource,subprocess,time,sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import national_image_structure_20261014 as core
from national_structure_statistics import gaussian_joint

CPP=Path(__file__).with_suffix('.cpp')
# Source uses a shorter, shared descriptive kernel name.
CPP=Path(__file__).with_name('national_image_structure_controls.cpp')
def library(out):
    p=out/'controls.so';r=out/'CONTROLS_KERNEL.json';binding=dict(source=core.file_sha(CPP),flags=['-O3','-march=native','-shared','-fPIC','-fopenmp'])
    if r.exists():
        old=core.read(r);assert old['binding']==binding and old['binary_sha256']==core.file_sha(p)
    else:
        subprocess.run(['g++',*binding['flags'],str(CPP),'-o',str(p)],check=True);core.write_json(r,dict(binding=binding,binary_sha256=core.file_sha(p)))
    d=ctypes.CDLL(str(p));ptr=ctypes.c_void_p;I=ctypes.c_int
    d.normal_moments.argtypes=[ptr,ptr,ptr,ptr,I,I,I,I,I]
    d.fourway.argtypes=[ptr,ptr,ptr,I,I,I]
    d.joint_strata.argtypes=[ptr,ptr,ptr,ptr,I,I,I,I]
    d.recurrence.argtypes=[ptr,ptr,ptr,ptr,ptr,ptr,ptr,I,I,I,I,I,I]
    return d
def mom(d,z,s,pairs,ns):
    assert z.dtype==np.float32 and z.flags.c_contiguous and s.dtype==np.uint8 and pairs.dtype==np.int32
    v=np.zeros((len(pairs),ns,5),np.float64)
    d.normal_moments(z.ctypes.data,s.ctypes.data,pairs.ctypes.data,v.ctypes.data,z.shape[1],len(z),len(pairs),ns,4);return v
def counts(d,b,sm,pairs):
    out=np.zeros((len(pairs),len(sm)),np.uint32)
    d.joint_strata(b.ctypes.data,sm.ctypes.data,pairs.ctypes.data,out.ctypes.data,b.shape[1],len(pairs),len(sm),4);return out
def recur(d,b,pairs,blocks,caps,groups,nb,nc,ng):
    bc=np.zeros((len(pairs),nb),np.uint32);st=np.zeros((len(pairs),4),np.uint32)
    for x in (pairs,blocks,caps,groups):assert x.dtype==np.int32 and x.flags.c_contiguous
    d.recurrence(b.ctypes.data,pairs.ctypes.data,blocks.ctypes.data,caps.ctypes.data,groups.ctypes.data,bc.ctypes.data,st.ctypes.data,b.shape[1],len(pairs),nb,nc,ng,4)
    return bc,st
def certify(out,d):
    rng=np.random.default_rng(202610145);n=189;axes=8;ns=3;z=rng.normal(size=(axes,n)).astype(np.float32);s=rng.integers(0,ns,n,dtype=np.uint8)
    pairs=np.array([[0,1],[2,6],[3,4]],np.int32);v=mom(d,z,s,pairs,ns)
    for j,(a,b) in enumerate(pairs):
        for k in range(ns):
            x=z[a,s==k].astype(float);y=z[b,s==k].astype(float)
            assert np.allclose(v[j,k],[x.sum(),y.sum(),(x*x).sum(),(y*y).sum(),(x*y).sum()],rtol=1e-12,atol=1e-12)
    mask=z>0;b=core.packed(mask);sm=core.packed(np.arange(ns)[:,None]==s[None,:]);ct=counts(d,b,sm,pairs)
    blocks=np.full(b.shape[1]*64,-1,np.int32);caps=blocks.copy();groups=blocks.copy();blocks[:n]=np.arange(n)%11;caps[:n]=np.arange(n)//3;groups[:n]=np.arange(n)//7
    bc,st=recur(d,b,pairs,blocks,caps,groups,11,int(caps.max()+1),int(groups.max()+1))
    for j,(a,c) in enumerate(pairs):
        m=mask[a]&mask[c];assert np.array_equal(ct[j],np.bincount(s[m],minlength=ns))
        assert np.array_equal(bc[j],np.bincount(blocks[:n][m],minlength=11))
        assert st[j,0]==m.sum() and st[j,1]==len(np.unique(caps[:n][m])) and st[j,2]==len(np.unique(groups[:n][m]))
        assert st[j,3]==np.bincount(groups[:n][m]).max()
    four=np.array([[0,1,2,3],[1,2,1,2]],np.int32);fo=np.zeros(2,np.uint32)
    d.fourway(b.ctypes.data,four.ctypes.data,fo.ctypes.data,b.shape[1],2,4)
    assert np.array_equal(fo,[np.all(mask[row],axis=0).sum() for row in four])
    core.write_json(out/'CONTROLS_CERTIFICATION.json',dict(complete=True,normal_moments=True,stratified_counts=True,unique_capture_group_counts=True,geographic_counts=True,padding=True,kernel=core.file_sha(CPP),producer=core.file_sha(__file__)))

def normal_table(out):
    p=out/'normal_table.npy';r=out/'NORMAL_TABLE.json'
    if r.exists():
        old=core.read(r);assert old['histograms_sha256']==core.read(out/'INGEST_COMPLETE.json')['histograms']['sha256'];return np.load(p,mmap_mode='r')
    started=time.monotonic();h=np.load(out/'histograms.npy',mmap_mode='r');z=np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=h.shape)
    for s in range(len(h)):
        for a in range(core.D):z[s,a]=core.normal_from_hist(h[s,a])
        z.flush();core.log('NORMAL TABLE stratum',s+1)
    core.write_json(r,dict(complete=True,histograms_sha256=core.read(out/'INGEST_COMPLETE.json')['histograms']['sha256'],artifact=core.artifact(p),seconds=time.monotonic()-started,method='Exact tied midrank-normal transform within full-population source/support strata; standardized in float64, table stored float32'))
    return z

def moment_phase(out,d,pairs,m):
    rp=out/'MOMENTS_COMPLETE.json'
    if rp.exists():return np.load(out/'pair_normal_moments.npy')
    started=time.monotonic();lut=normal_table(out);ns=len(lut);total=np.zeros((len(pairs),ns,5),np.float64);(out/'moment_tiles').mkdir(exist_ok=True)
    for rec in core.read(out/'TILES.json'):
        t=rec['tile'];p=out/'moment_tiles'/f'{t:05d}.npy';r=p.with_suffix('.json')
        if r.exists():
            saved=core.read(r);assert saved['sha256']==core.file_sha(p);v=np.load(p)
        else:
            x=np.ascontiguousarray(np.load(out/'tiles'/f'{t:05d}.npy').T);s=np.ascontiguousarray(m.stratum.to_numpy()[rec['start_row']:rec['start_row']+rec['rows']],np.uint8)
            # Transform per axis to keep temporary memory bounded and give the
            # moment kernel sequential columns instead of strided row gathers.
            z=np.empty(x.shape,np.float32)
            for a in range(core.D):
                raw=x[a].view(np.uint16);key=np.where(raw&32768,~raw,raw^32768).astype(np.uint16);z[a]=lut[s,a,key]
            v=mom(d,z,s,pairs,ns);del z,x;core.save_array(p,v);core.write_json(r,dict(complete=True,tile=t,sha256=core.file_sha(p)))
        total+=v;core.log('MOMENTS tile',t+1)
    core.save_array(out/'pair_normal_moments.npy',total)
    core.write_json(rp,dict(complete=True,seconds=time.monotonic()-started,artifact=core.artifact(out/'pair_normal_moments.npy')));return total

def load_bits(out,tail):
    tiles=core.read(out/'TILES.json');words=sum((r['rows']+63)//64 for r in tiles);b=np.empty((core.M,words),np.uint64);w=0
    for r in tiles:
        x=np.load(out/'bits'/f'{r["tile"]:05d}_t{tail}.npy');b[:,w:w+x.shape[1]]=x;w+=x.shape[1]
    assert w==words;return b
def padded_meta(out,m):
    tiles=core.read(out/'TILES.json');n=sum(((r['rows']+63)//64)*64 for r in tiles)
    s=np.full(n,255,np.uint8);blocks=np.full(n,-1,np.int32);caps=blocks.copy();groups=blocks.copy()
    cu,ci=np.unique(m.capture_id.to_numpy(),return_inverse=True);gu,gi=np.unique(m.group_id.to_numpy(),return_inverse=True)
    assert gu[0]>=0 # inventory verifies all acquisition groups known
    w=0
    for r in tiles:
        start=r['start_row'];end=start+r['rows'];nrow=r['rows'];s[w:w+nrow]=m.stratum.to_numpy()[start:end];blocks[w:w+nrow]=m.block.to_numpy()[start:end];caps[w:w+nrow]=ci[start:end];groups[w:w+nrow]=gi[start:end];w+=((nrow+63)//64)*64
    return s,blocks,caps,groups,len(cu),len(gu)

def mask_phase(out,d,features,m):
    if (out/'MASK_CONTROLS_COMPLETE.json').exists():return
    start=time.monotonic();s,block,cap,grp,nc,ng=padded_meta(out,m);ns=int(m.stratum.max())+1;nb=int(m.block.max())+1
    sm=core.packed(np.arange(ns)[:,None]==s[None,:]);allcounts=[]
    for tail in range(3):
        b=load_bits(out,tail);ct=counts(d,b,sm,features);allcounts.append(ct);core.log('MASK strata tail',tail)
        if tail==1:
            bc,st=recur(d,b,features,block,cap,grp,nb,nc,ng)
            assert np.array_equal(st[:,0],ct.sum(axis=1))
            core.save_array(out/'primary_block_counts.npy',bc);core.save_array(out/'primary_recurrence.npy',st)
            redundancy(out,d,b,features,st[:,0])
        del b
    joint=np.stack(allcounts);core.save_array(out/'joint_strata.npy',joint)
    core.write_json(out/'MASK_CONTROLS_COMPLETE.json',dict(complete=True,seconds=time.monotonic()-start,stratum_counts=core.artifact(out/'joint_strata.npy'),block_counts=core.artifact(out/'primary_block_counts.npy'),recurrence=core.artifact(out/'primary_recurrence.npy'),padded_positions_have_zero_masks=True))

def redundancy(out,d,b,features,n):
    from national_structure_screen import consolidate
    t=time.monotonic();count=np.load(out/'pair_counts.npy',mmap_mode='r');possible=[];p=len(features);n=n.astype(np.uint64)
    for j,(a,c) in enumerate(features):
        ix=np.arange(j+1,p);f=features[ix]
        ub=np.minimum.reduce([count[a,f[:,0]],count[a,f[:,1]],count[c,f[:,0]],count[c,f[:,1]],np.minimum(n[j],n[ix])]).astype(np.uint64)
        keep=(n[j]+n[ix]>0)&(17*ub>=7*(n[j]+n[ix]))
        possible.extend((j,int(k)) for k in ix[keep])
    probe=np.array(possible,np.int32).reshape(-1,2);four=np.concatenate([features[probe[:,0]],features[probe[:,1]]],axis=1).astype(np.int32)
    actual=np.zeros(len(four),np.uint32)
    if len(four):d.fourway(b.ctypes.data,four.ctypes.data,actual.ctypes.data,b.shape[1],len(four),4)
    matrix=np.zeros((p,p),np.uint32);np.fill_diagonal(matrix,n)
    if len(probe):matrix[probe[:,0],probe[:,1]]=actual;matrix[probe[:,1],probe[:,0]]=actual
    maps={};sizes={}
    for threshold in (.7,.8,.9):
        reps,mapping=consolidate(matrix,n.astype(np.int64),threshold);sizes[str(threshold)]=len(reps);maps[str(threshold)]=mapping
    np.savez_compressed(out/'redundancy_exact_probes.npz',candidate_pairs=probe,intersections=actual)
    core.write_json(out/'REDUNDANCY.json',dict(complete=True,candidates=p,possible_candidate_pairs=p*(p-1)//2,exact_fourway_probes=len(probe),representatives=sizes,maps=maps,seconds=time.monotonic()-t,rule='Exact constituent-pair upper bound prunes only pairs with Jaccard strictly below0.7; all remaining four-way intersections exact. Greedy order is frozen nomination order; all original records remain available.',unprobed_intersections_not_assumed_zero_for_other_purposes=True))

def summarize(out,m,nom,moments):
    from collections import Counter
    from scipy.stats import norm
    started=time.monotonic();meta=core.read(out/'METADATA.json');ns=np.array(meta['strata_n'],float);features=np.array([r['features'] for r in nom],np.int32)
    joint=np.load(out/'joint_strata.npy');marg=np.load(out/'stratum_marginals.npy');bc=np.load(out/'primary_block_counts.npy');rec=np.load(out/'primary_recurrence.npy')
    mu=moments[:,:,:2]/ns[None,:,None];va=moments[:,:,2]/ns-mu[:,:,0]**2;vb=moments[:,:,3]/ns-mu[:,:,1]**2;cov=moments[:,:,4]/ns-mu[:,:,0]*mu[:,:,1]
    assert np.max(np.abs(mu))<2e-6, 'Rank-normal population means changed'
    for vv in (va,vb):assert np.all((np.abs(vv-1)<2e-6)|(np.abs(vv)<1e-12)), 'Rank-normal variances are neither unit nor constant'
    denom=np.sqrt(np.maximum(va*vb,0));rho=np.divide(cov,denom,out=np.full_like(cov,np.nan),where=denom>1e-14)
    assert np.nanmax(np.abs(rho))<1+2e-6;rho=np.clip(rho,-1,1);sign=np.where(features[:,0]%2==features[:,1]%2,1.,-1.);rho*=sign[:,None]
    block_s=np.bincount(m.block.to_numpy()*len(ns)+m.stratum.to_numpy(),minlength=bc.shape[1]*len(ns)).reshape(bc.shape[1],len(ns))
    blocks=np.load(out/'blocks.npy');half=np.array([__import__('hashlib').sha256(f'2026101401:{a}:{b}'.encode()).digest()[0]&1 for a,b in blocks])
    b20,bi20=np.unique(np.floor_divide(blocks,2),axis=0,return_inverse=True)
    rng=np.random.default_rng(2026101414);boot10=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=500)
    boot20=rng.multinomial(len(b20),np.full(len(b20),1/len(b20)),size=500)
    family=np.array(meta['strata_raw_values'])//4
    rows=[];(out/'candidates').mkdir(exist_ok=True);counts=Counter()
    for j,n in enumerate(nom):
        tails=[]
        for t in range(3):
            ca=marg[t,features[j,0]].astype(float);cb=marg[t,features[j,1]].astype(float);pa=ca/ns;pb=cb/ns
            deterministic=(pa==0)|(pa==1)|(pb==0)|(pb==1);known=(ns>=32)&np.isfinite(rho[j]);modelled=deterministic|known
            prob=np.full(len(ns),np.nan);prob[deterministic]=(pa*pb)[deterministic];active=known&~deterministic
            prob[active]=gaussian_joint(pa[active],pb[active],rho[j,active])
            expected=ns*np.nan_to_num(prob);observed=joint[t,j].astype(float);covered_observed=float(observed[modelled].sum());expected_sum=float(expected.sum())
            tail=dict(tail=core.TAILS[t],joint=int(observed.sum()),marginal_A=int(ca.sum()),marginal_B=int(cb.sum()),A_only=int(ca.sum()-observed.sum()),B_only=int(cb.sum()-observed.sum()),independence_expected=float(np.sum(ca*cb/ns)),copula_expected=expected_sum,copula_observed=covered_observed,residual=covered_observed-expected_sum,modelled_rows=int(ns[modelled].sum()),modelled_joint=int(covered_observed),strata=[dict(stratum=k,n=int(ns[k]),joint=int(observed[k]),marginal_A=int(ca[k]),marginal_B=int(cb[k]),rho=None if not np.isfinite(rho[j,k]) else float(rho[j,k]),expected=float(expected[k]) if modelled[k] else None,modelled=bool(modelled[k])) for k in range(len(ns))])
            if t==1:
                # Unmodelled strata cannot be subtracted from aggregate blocks;
                # refuse intervals unless all rows have a defined reference.
                if modelled.all():
                    eblock=block_s@prob;res=bc[j]-eblock
                    ci10=np.quantile(boot10@res,[.025,.975]);r20=np.bincount(bi20,weights=res,minlength=len(b20));ci20=np.quantile(boot20@r20,[.025,.975])
                    halves=[dict(half=k,observed=int(bc[j,half==k].sum()),expected=float(eblock[half==k].sum()),residual=float(res[half==k].sum())) for k in (0,1)]
                else:ci10=ci20=None;halves=[]
                omitted=[dict(omitted=meta['family_names'][f],observed=float(observed[modelled&(family!=f)].sum()),expected=float(expected[family!=f].sum()),residual=float(observed[modelled&(family!=f)].sum()-expected[family!=f].sum())) for f in range(len(meta['family_names']))]
                primary_extra=dict(block10_interval=ci10.tolist() if ci10 is not None else None,block20_interval=ci20.tolist() if ci20 is not None else None,geographic_halves=halves,source_omissions=omitted,interval_scope='500 block resamples, fitted full-population marginals/correlations fixed; selected on same population; no multiplicity correction or independent confirmation',max_single_pole_jaccard=max(observed.sum()/ca.sum(),observed.sum()/cb.sum()),single_pole_comparator='constituent-only mask overlap, not every other axis')
            tails.append(tail)
        t=tails[1];coverage=t['modelled_rows']/len(m);eventcoverage=t['modelled_joint']/t['joint'] if t['joint'] else 1.
        if coverage<.95 or eventcoverage<.95:category='insufficient_baseline_coverage'
        elif primary_extra['block10_interval'] is None:category='interval_not_available'
        elif primary_extra['block10_interval'][0]>0:category='residual_tail_dependence'
        elif primary_extra['block10_interval'][1]<0:category='less_joint_tail_than_copula'
        else:category='no_resolved_tail_excess'
        counts[category]+=1
        sensitivity_flags=dict(positive_residual_all_three_tails=all(v['residual']>0 for v in tails),positive_residual_every_source_omission=all(v['residual']>0 for v in primary_extra['source_omissions']),positive_residual_both_geographic_halves=len(primary_extra['geographic_halves'])==2 and all(v['residual']>0 for v in primary_extra['geographic_halves']))
        primary_extra['descriptive_sensitivity_flags']=sensitivity_flags
        item=dict(**n,category=category,unit='individual supported photograph',tails=tails,controls=primary_extra,unique_captures=int(rec[j,1]),unique_acquisition_groups=int(rec[j,2]),largest_group_views=int(rec[j,3]),largest_group_fraction=float(rec[j,3]/rec[j,0]) if rec[j,0] else 0.,blocks_with_matches=int(np.count_nonzero(bc[j])),source_support_coverage=coverage,joint_reference_coverage=eventcoverage)
        core.write_json(out/'candidates'/f'{n["id"]}.json',item)
        rows.append(dict(id=n['id'],axis_a=n['axes'][0],pole_a=n['poles'][0],axis_b=n['axes'][1],pole_b=n['poles'][1],threshold_a=n['thresholds'][0],threshold_b=n['thresholds'][1],new_nomination=n['new_nomination'],prior_pair=n['prior_pair'],joint_views=n['joint_count'],captures=int(rec[j,1]),groups=int(rec[j,2]),blocks=int(np.count_nonzero(bc[j])),category=category,copula_expected=t['copula_expected'],copula_observed=t['copula_observed'],residual=t['residual'],interval_low=primary_extra['block10_interval'][0] if primary_extra['block10_interval'] else None,interval_high=primary_extra['block10_interval'][1] if primary_extra['block10_interval'] else None))
        rows[-1].update(sensitivity_flags)
        if j%250==0:core.log('SUMMARIZE',j,'/',len(nom))
    pd.DataFrame(rows).to_parquet(out/'CANDIDATE_INDEX.parquet',index=False)
    core.write_json(out/'CONTROLS_COMPLETE.json',dict(complete=True,views=len(m),controlled_pairs=len(nom),categories=dict(counts),summary_seconds=time.monotonic()-started,producer=core.file_sha(__file__),kernel=core.file_sha(CPP),candidates=core.artifact(out/'CANDIDATE_INDEX.parquet'),no_semantic_certification=True,no_independent_confirmation=True,all_nomination_pairs_retained=True))

def run(out):
    started=time.monotonic();d=library(out);certify(out,d);assert core.read(out/'SCREEN_COMPLETE.json')['complete']
    binding=dict(screen_sha256=core.file_sha(out/'SCREEN_COMPLETE.json'),producer=core.file_sha(__file__),kernel=core.file_sha(CPP))
    if (out/'CONTROLS_BINDING.json').exists():assert core.read(out/'CONTROLS_BINDING.json')==binding
    else:core.write_json(out/'CONTROLS_BINDING.json',binding)
    if (out/'CONTROLS_COMPLETE.json').exists():return
    m=pd.read_parquet(out/'metadata.parquet');nom=core.read(out/'NOMINATIONS.json')['pairs'];pairs=np.array([r['axes'] for r in nom],np.int32);features=np.array([r['features'] for r in nom],np.int32)
    moments=moment_phase(out,d,pairs,m);mask_phase(out,d,features,m)
    primary=np.load(out/'primary_recurrence.npy')[:,0]
    assert np.array_equal(primary,np.array([r['joint_count'] for r in nom],np.uint32)), 'Independent enumeration differs from whole-population pair counts'
    with threadpool_limits(4):summarize(out,m,nom,moments)
    receipt=core.read(out/'CONTROLS_COMPLETE.json');receipt.update(total_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);core.write_json(out/'CONTROLS_COMPLETE.json',receipt)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=core.OUT);p.add_argument('--certify-only',action='store_true');a=p.parse_args()
    if a.certify_only:certify(a.out,library(a.out))
    else:
        sys.stdout=(a.out/'controls.log').open('a',buffering=1);sys.stderr=sys.stdout;run(a.out)
