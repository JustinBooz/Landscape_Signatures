#!/usr/bin/env python3
"""Resumable controls for every discovery-nominated representative."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, time, resource, ctypes, subprocess, hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from national_structure_screen import OUT
from national_review_workbench import Workbench
from national_pattern_engine import write_json, file_sha, digest
from national_structure_statistics import rank_gaussian, baseline_transfer
from national_structure_language import prepare_caption_bank, summarize_candidate


def metadata_guard(e):
    """Fail closed if immutable grouping inputs change during native operations."""
    names=('ids','groups','split','discovery','check','strata','family','views',
           'support_bin','block_index','blocks','thresholds')
    hashes={}
    for name in names:
        value=np.ascontiguousarray(getattr(e,name)).copy()
        value.flags.writeable=False
        setattr(e,name,value)
        hashes[name]=hashlib.sha256(value).hexdigest()
    def verify():
        for name,expected in hashes.items():
            if hashlib.sha256(getattr(e,name)).hexdigest()!=expected:
                raise RuntimeError('Immutable analysis metadata changed in memory: '+name)
        if e.strata.min()<0 or e.strata.max()>=e.n_strata:
            raise RuntimeError('Invalid stratum index; refusing allocation')
    verify()
    return verify,hashes


def prepare_ranks(e,out,binding):
    receipt=out/'RANKS_COMPLETE.json'
    if receipt.exists():
        r=json.loads(receipt.read_text());assert r['binding']==binding
        assert r['ranks_sha256']==file_sha(out/'normal_scores.npy') and r['variable_sha256']==file_sha(out/'rank_variable.npy')
        ranks=np.load(out/'normal_scores.npy',mmap_mode='r');variable=np.load(out/'rank_variable.npy')
        assert ranks.shape==(e.d,e.n) and variable.shape==(2,e.d,e.n_strata)
        return ranks,variable
    ranks=np.lib.format.open_memmap(out/'normal_scores.npy',mode='w+',dtype=np.float32,shape=(e.d,e.n))
    variable=np.zeros((2,e.d,e.n_strata),bool)
    index=[[np.flatnonzero((e.split==part)&(e.strata==s)) for s in range(e.n_strata)] for part in (0,1)]
    started=time.monotonic()
    def one(a):
        x=np.asarray(e.x[:,a],np.float64); row=np.zeros(e.n,np.float32);v=np.zeros((2,e.n_strata),bool)
        for part in (0,1):
            for s,ix in enumerate(index[part]):
                if len(ix)>=32 and np.ptp(x[ix])>0:
                    row[ix]=rank_gaussian(x[ix]);v[part,s]=True
        return a,row,v
    with ThreadPoolExecutor(max_workers=4) as pool:
        for a,row,v in pool.map(one,range(e.d)):
            ranks[a]=row;variable[:,a]=v
            if a%256==0:print('normal-score cache',a,'/',e.d,round(time.monotonic()-started,1),flush=True)
    ranks.flush();np.save(out/'rank_variable.npy',variable)
    write_json(receipt,dict(complete=True,binding=binding,seconds=time.monotonic()-started,shape=list(ranks.shape),ranks_sha256=file_sha(out/'normal_scores.npy'),variable_sha256=file_sha(out/'rank_variable.npy')))
    return ranks,variable


def copula_part(e,rank,variable,axisA,axisB,mA,mB,part,sign):
    chosen=e.split==part;ix=np.flatnonzero(chosen);s=e.strata[ix];ns=np.bincount(s,minlength=e.n_strata).astype(float)
    ca=np.bincount(s[mA[ix]],minlength=e.n_strata);cb=np.bincount(s[mB[ix]],minlength=e.n_strata)
    obs=np.bincount(s[(mA&mB)[ix]],minlength=e.n_strata)
    pa=np.divide(ca,ns,out=np.zeros_like(ns),where=ns>0);pb=np.divide(cb,ns,out=np.zeros_like(ns),where=ns>0)
    product=np.asarray(rank[axisA,ix],float)*np.asarray(rank[axisB,ix],float)
    rho=np.divide(np.bincount(s,weights=product,minlength=e.n_strata),ns,out=np.zeros_like(ns),where=ns>0)*sign
    valid=(ns>=32)&variable[part,axisA]&variable[part,axisB]
    if np.any(np.abs(rho[valid])>1+2e-6):raise ValueError('Rank correlation excess')
    rho=np.clip(rho,-1,1);rho[~valid]=np.nan
    probability=baseline_transfer(rho,pa,pb)
    modeled=np.isfinite(probability)&(ns>0)
    expected=float(np.dot(ns[modeled],probability[modeled])); observed=int(obs[modeled].sum())
    return dict(ns=ns,pa=pa,pb=pb,rho=rho,p=probability,modeled=modeled,expected=expected,observed=observed,unmodeled=int(obs[~modeled].sum()),modeled_n=int(ns[modeled].sum()))


def clean_copula(c):
    def finite(values):return [float(v) if np.isfinite(v) else None for v in values]
    return dict(expected=c['expected'],observed=c['observed'],unmodeled_joint=c['unmodeled'],modeled_n=c['modeled_n'],residual=c['observed']-c['expected'],rho=finite(c['rho']),probability=finite(c['p']),stratum_n=c['ns'].astype(int).tolist())


def single_pole_surrogates(e,out,frozen):
    path=out/'SINGLE_POLE_SURROGATES.json'
    if path.exists():return json.loads(path.read_text())
    cpp=Path(__file__).with_name('national_structure_cross_counts.cpp');libpath=out/'cross_counts.so'
    subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','-fopenmp',str(cpp),'-o',str(libpath)],check=True)
    lib=ctypes.CDLL(str(libpath));f=lib.cross_intersections;f.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3
    bits=np.load(out/'discovery_bits.npy',mmap_mode='r');ks=frozen['representatives']
    joint=np.ascontiguousarray(np.array([bits[frozen['pairs'][k]['features'][0]]&bits[frozen['pairs'][k]['features'][1]] for k in ks],dtype=np.uint64))
    counts=np.empty((len(ks),len(bits)),np.uint32)
    f(joint.ctypes.data,bits.ctypes.data,counts.ctypes.data,len(ks),len(bits),bits.shape[1])
    marginal=np.load(out/'discovery_stratum_counts.npy').sum(axis=1)
    records={}
    for row,k in enumerate(ks):
        n=frozen['pairs'][k]['discovery_count'];union=n+marginal-counts[row];jac=counts[row]/np.maximum(union,1)
        best=int(np.argmax(jac)); records[str(k)]=dict(feature=best,axis=best//2,pole='high' if best%2 else 'low',jaccard=float(jac[best]),joint_contained=float(counts[row,best]/n),single_pole_count=int(marginal[best]),joint_count=n,scope='Best of all 4224 discovery 10-percent pole masks; not a coverage-matched continuous classifier')
    # Independently check three rectangular intersections including non-constituent poles.
    for row,k in list(enumerate(ks))[:3]:
        best=records[str(k)]['feature']; pair=frozen['pairs'][k];masks=e._masks(pair['conditions']);single=e._masks(e._frozen_conditions([dict(axis=best//2,pole='high' if best%2 else 'low')],.1))[0]
        assert int((masks[0]&masks[1]&single&e.discovery).sum())==int(counts[row,best])
    write_json(path,records);return records


def run(out):
    started=time.monotonic();frozen=json.loads((out/'NOMINATIONS.json').read_text());assert frozen['frozen_before_check']
    chk=frozen.copy();h=chk.pop('definition_sha256');assert digest(chk)==h
    screen=json.loads((out/'SCREEN_COMPLETE.json').read_text());assert screen['complete'] and screen['definition_sha256']==h and screen['binding']==frozen['binding']
    app=Workbench();e=app.patterns();e._prepare();assert e.thresholds_hash==frozen['binding']['thresholds']
    guard,metadata_hashes=metadata_guard(e)
    assert e.provenance==frozen['binding']['model'] and e.split_info==frozen['binding']['split'] and e.strata_info==frozen['binding']['strata']
    binding=dict(addendum_sha256=file_sha(Path(__file__).resolve().parents[2]/'v2/national_structure_synthesis_controls_addendum_20261013.md'),nominations_sha256=file_sha(out/'NOMINATIONS.json'),statistical_source=file_sha(Path(__file__).with_name('national_structure_statistics.py')),language_source=file_sha(Path(__file__).with_name('national_structure_language.py')),producer_source=file_sha(__file__),cross_kernel=file_sha(Path(__file__).with_name('national_structure_cross_counts.cpp')))
    if (out/'CONTROLS_COMPLETE.json').exists():
        old=json.loads((out/'CONTROLS_COMPLETE.json').read_text());assert old['binding']==binding;print('CONTROLS reused');return
    surrogates=single_pole_surrogates(e,out,frozen)
    rank,var=prepare_ranks(e,out,dict(nominations=binding['nominations_sha256'],statistical_source=binding['statistical_source'],rank_preparation_source=binding['producer_source']))
    print('caption preparation',flush=True)
    captions=prepare_caption_bank(e.ids,out/'language',group_ids=e.groups,source_codes=e.meta.source_code.to_numpy())
    print('captioned bank captures',int(captions.captioned.sum()),flush=True)
    blocks=np.unique(e.block_index[e.check]); nb=len(blocks);lookup=np.full(len(e.blocks),-1,int);lookup[blocks]=np.arange(nb)
    checkrows=np.flatnonzero(e.check);bi=lookup[e.block_index[checkrows]]
    bs=np.zeros((nb,e.n_strata),float);np.add.at(bs,(bi,e.strata[checkrows]),1)
    boot=np.random.default_rng(2026101307).multinomial(nb,np.ones(nb)/nb,size=500).astype(float)
    block20=np.floor(e.blocks[blocks]/2).astype(int);_,twenty=np.unique(block20,axis=0,return_inverse=True);n20=int(twenty.max()+1)
    boot20=np.random.default_rng(2026101320).multinomial(n20,np.ones(n20)/n20,size=500).astype(float)
    detaildir=out/'candidates';detaildir.mkdir(exist_ok=True)
    allitems=[]
    for pos,k in enumerate(frozen['representatives']):
        guard()
        path=detaildir/f'{k:04d}.json'
        if path.exists():
            data=json.loads(path.read_text());assert data['binding']==binding;allitems.append(data);continue
        p=frozen['pairs'][k];conditions=p['conditions']; a,b=[c['axis'] for c in conditions];ma,mb=e._masks(conditions);joint=ma&mb
        sign=1 if conditions[0]['pole']==conditions[1]['pole'] else -1
        dc=copula_part(e,rank,var,a,b,ma,mb,0,sign);cc=copula_part(e,rank,var,a,b,ma,mb,1,sign)
        transfer=baseline_transfer(dc['rho'],cc['pa'],cc['pb']);known=np.isfinite(transfer)&(cc['ns']>0)
        frozen_prevalence=np.isfinite(dc['p'])&(cc['ns']>0)
        modeled=cc['modeled'];rowmodel=modeled[e.strata[checkrows]]
        observedblock=np.bincount(bi[joint[checkrows]&rowmodel],minlength=nb)
        expectblock=bs@np.nan_to_num(cc['p']);nblock=bs@modeled.astype(float)
        denom=boot@nblock; resamples=np.divide(boot@(observedblock-expectblock),denom,out=np.zeros(500),where=denom>0)
        interval=np.quantile(resamples,[.025,.975]).tolist()
        r20=np.bincount(twenty,weights=observedblock-expectblock,minlength=n20);d20=np.bincount(twenty,weights=nblock,minlength=n20)
        den20=boot20@d20;sample20=np.divide(boot20@r20,den20,out=np.zeros(500),where=den20>0);interval20=np.quantile(sample20,[.025,.975]).tolist()
        omission=[]
        for family in e.families:
            sel=e.check&(e.family!=family);ixomit=np.flatnonzero(sel);modelrows=modeled[e.strata[ixomit]];observed=int(joint[ixomit][modelrows].sum());expected=float(np.nan_to_num(cc['p'])[e.strata[ixomit]][modelrows].sum());omission.append(dict(omitted_source=family,n=int(modelrows.sum()),observed=observed,expected=expected,residual=observed-expected))
        gv,gc=np.unique(e.groups[e.check&joint],return_counts=True);known_group_counts=gc[gv>=0]
        ds=e._summary([ma,mb],e.discovery);cs=e._summary([ma,mb],e.check)
        coverage_ok=(cc['modeled_n']>=.95*cs['n'] and dc['modeled_n']>=.95*ds['n'] and cc['observed']>=.95*cs['joint_count'] and dc['observed']>=.95*ds['joint_count'])
        if not coverage_ok:category='insufficient_baseline_coverage'
        elif dc['observed']>dc['expected'] and interval[0]>0:category='residual_tail_dependence'
        elif interval[1]<0:category='less_joint_tail_than_copula'
        else:category='no_resolved_tail_excess'
        checks={}
        for label,values,labels in [('source',e.family,e.families),('view',e.views,[1,2,3,4]),('support',e.support_bin,[0,1,2,3])]:
            checks[label]=[dict(value=v,**e._summary([ma,mb],e.check&(values==v))) for v in labels]
        sensitivity=[]
        for tail in (.05,.1,.2):
            masks=e._masks(e._frozen_conditions([dict(axis=c['axis'],pole=c['pole']) for c in conditions],tail))
            sensitivity.append(dict(tail=tail,discovery=e._summary(masks,e.discovery),check=e._summary(masks,e.check)))
        termsummary=summarize_candidate(captions,joint,ma&~mb,mb&~ma,e.split,top=10)
        # Full provenance is stored once rather than copied into every candidate.
        termsummary.pop('provenance',None)
        covered_blocks=np.bincount(e.block_index[e.check&joint],minlength=len(e.blocks))
        order=np.sort(covered_blocks)[::-1];topshare=float(order[0]/max(cs['joint_count'],1));top5=float(order[:5].sum()/max(cs['joint_count'],1))
        data=dict(id=f'P{k:04d}',nomination_index=k,binding=binding,conditions=conditions,discovery=ds,check=cs,category=category,
          copula=dict(discovery=clean_copula(dc),check_contemporary=clean_copula(cc),check_frozen_rho_expected=float(np.dot(cc['ns'][known],transfer[known])),check_frozen_rho_modeled_n=int(cc['ns'][known].sum()),check_frozen_rho_observed=int((joint&e.check&known[e.strata]).sum()),check_frozen_rho_unmodeled_joint=int((joint&e.check&~known[e.strata]).sum()),check_frozen_all_expected=float(np.dot(cc['ns'][frozen_prevalence],dc['p'][frozen_prevalence])),check_frozen_all_modeled_n=int(cc['ns'][frozen_prevalence].sum()),check_frozen_all_observed=int((joint&e.check&frozen_prevalence[e.strata]).sum()),check_frozen_all_unmodeled_joint=int((joint&e.check&~frozen_prevalence[e.strata]).sum()),bootstrap_residual_fraction_interval=interval,bootstrap_20km_interval=interval20,bootstrap_20km_blocks=n20,source_omission=omission,bootstrap_repeats=500,bootstrap_scope='10km check-block resampling, conditional on fitted correlations and marginal estimates; descriptive, not search-adjusted significance'),
          source_view_support=checks,threshold_sensitivity=sensitivity,caption_evidence=termsummary,
          geography=dict(top_block_joint_share=topshare,top5_blocks_joint_share=top5,largest_known_group_share=float(known_group_counts.max()/max(cs['joint_count'],1)) if len(known_group_counts) else None,matched_blocks=cs['blocks_matched']),
          single_axis_redundancy=dict(best_single_pole=surrogates[str(k)],joint_as_fraction_of_A=cs['conditional_joint_fraction'][0],joint_as_fraction_of_B=cs['conditional_joint_fraction'][1],meaning='If near one, the conjunction contributes little selection beyond that constituent pole'),
          seconds=time.monotonic()-started)
        guard()
        write_json(path,data);allitems.append(data)
        if pos%25==0:print('controlled',pos+1,'/',len(frozen['representatives']),round(time.monotonic()-started,1),flush=True)
    write_json(out/'CAPTION_PROVENANCE.json',captions.provenance)
    from collections import Counter
    guard()
    summary=dict(complete=True,binding=binding,representatives=len(allitems),categories=dict(Counter(d['category'] for d in allitems)),total_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,captioned_bank_captures=int(captions.captioned.sum()),screen=frozen['screen'],dedup_sensitivity=frozen['dedup_sensitivity'],immutable_metadata_sha256=metadata_hashes,metadata_verified_before_and_after_every_candidate=True)
    write_json(out/'CONTROLS_COMPLETE.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);args=parser.parse_args()
    with threadpool_limits(limits=4):run(args.out)
