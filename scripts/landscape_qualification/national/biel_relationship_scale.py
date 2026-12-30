"""Finite, metadata-matched Biel relationship diagnostic; no model fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from biel_pair_distances import batchpairs

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230')
HERE = Path(__file__).resolve()
CONTRACT = HERE.parents[3] / 'v2/biel_relationship_scale_contract_20261230.md'
RADII = (50, 100, 200, 400, 800)
PRIMARY = ['dense.content.distance', 'sparse.content.distance',
           'dense.K2.unit_distance', 'sparse.K2.unit_distance',
           'attention.layer1.content.distance', 'attention.layer1.K2.unit_distance',
           'relationship.touch_yes.absolute_difference',
           'relationship.depth_ordered.absolute_difference',
           'relationship.occlusion_directed.absolute_difference']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def binding(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def select_pairs(a, b, obs, cap, within=False):
    """Greedy caliper matching, ordered by metadata only; no dense matrix."""
    choices=[]
    for j in a.itertuples():
        near = b.loc[(b.euclidean_original_m-j.euclidean_original_m).abs() <= 5.0]
        for k in near.itertuples():
            if j.contributor == k.contributor: continue
            if within and j.contributor >= k.contributor: continue
            if abs(obs.coverage.iloc[j.contributor]-obs.coverage.iloc[k.contributor]) > .05: continue
            choices.append((abs(j.euclidean_original_m-k.euclidean_original_m),
                            j.contributor, k.contributor, j.Index, k.Index))
    used=set(); selected=[]
    for _,j,k,ji,ki in sorted(choices):
        if j in used or k in used: continue
        selected.append((ji,ki));used.update((j,k))
        if len(selected)==cap: break
    return selected


def prepare(root=ROOT):
    start=time.monotonic();out=root/'relationship_scale';out.mkdir(exist_ok=True)
    if (out/'selection.json').exists():
        print('Frozen selection exists; use the existing selection.');return
    a=root/'additive_map/run_2bb722c4d9739fc3';f=root/'family_map/full'
    paths=[a/'observations.parquet',a/'relations.parquet',f/'parent_index.parquet',
           f/'manifest.json',f/'local.jsonl',out/'street_bearings.parquet',CONTRACT]
    sizes={str(p):p.stat().st_size for p in paths}
    manifest=json.loads((f/'manifest.json').read_text())
    if manifest['status']!='complete': raise ValueError('Family bank incomplete')
    idx=pd.read_parquet(f/'parent_index.parquet')
    obs=pd.read_parquet(a/'observations.parquet').set_index('parent_key').loc[idx.parent_key].reset_index()
    if len(obs)!=2600 or obs.parent_key.duplicated().any() or 'test' in set(obs.original_split):
        raise ValueError('Unexpected/protected cohort')
    bearing=pd.read_parquet(out/'street_bearings.parquet').set_index('parent_key')
    obs['street_bearing_deg']=bearing.loc[obs.parent_key,'bearing_deg_undirected'].to_numpy()
    local=[];h=hashlib.sha256()
    with (f/'local.jsonl').open('rb') as stream:
        for i,line in enumerate(stream):
            h.update(line);row=json.loads(line)
            if row['parent_key']!=obs.parent_key.iloc[i]:raise ValueError('Local identity/order')
            entry={'coverage':row['support']['coverage_declared_band']}
            for name,key,positive in [('touch_yes','touch_counts',('1',)),
                ('depth_ordered','depth_counts',('0','1')),
                ('occlusion_directed','occlusion_counts',('0','1'))]:
                counts={};absent=0
                for face in row['face_local']:
                    rel=face['relations'];absent+=rel['pairs_total']-rel['pairs_present']
                    for k,n in rel[key].items():counts[k]=counts.get(k,0)+n
                den=sum(v for k,v in counts.items() if k!='-1')
                entry[name]=sum(counts.get(k,0) for k in positive)/den if den else np.nan
                entry[name+'_known']=den;entry[name+'_unknown']=counts.get('-1',0)
                entry[name+'_absent']=absent
            local.append(entry)
    if len(local)!=len(obs) or h.hexdigest()!=manifest['outputs']['local.jsonl']['sha256']:
        raise ValueError('Local records incomplete/changed')
    obs=pd.concat([obs,pd.DataFrame(local)],axis=1)
    obs.to_parquet(out/'observations.parquet',index=False)
    ids={p:i for i,p in enumerate(obs.parent_key)}
    rel=pd.read_parquet(a/'relations.parquet')
    rel['target']=rel.target_parent.map(ids).astype('int32')
    rel['contributor']=rel.contributor_parent.map(ids).astype('int32')
    rel['campaign']=obs.campaign_key.to_numpy()[rel.contributor]
    rel['offset_sum']=rel.target_offset_m+rel.contributor_offset_m
    rel['attached']=(obs.attachment_status.to_numpy()[rel.target]=='matched') & (obs.attachment_status.to_numpy()[rel.contributor]=='matched')
    rel['finite']=np.isfinite(rel.network_projection_m)
    records=[];support=[]
    for radius in RADII:
        shell=rel.loc[rel.euclidean_original_m.between(radius/2,radius)]
        finite=shell.loc[shell.finite & shell.attached].copy()
        finite['arm']=np.where(finite.network_projection_m+finite.offset_sum<=radius,'near',
                     np.where(finite.network_projection_m-finite.offset_sum>2*radius,'far','middle'))
        support.append(dict(radius=radius,shell_pairs=len(shell),finite_attached=len(finite),
                            unresolved=int((~shell.finite).sum()),arm_counts=finite.arm.value_counts().to_dict()))
        for target,pool in finite.loc[finite.arm!='middle'].groupby('target',sort=True):
            target=int(target);month=obs.campaign_key.iloc[target]
            if not isinstance(month,str) or 'unknown' in month.lower():continue
            # Match within contributor month, then choose globally by caliper in each stratum.
            by_stratum={'other_month':{'near_far':[],'near_near':[],'far_far':[]},
                        'same_month':{'near_far':[],'near_near':[],'far_far':[]}}
            for campaign,g in pool.groupby('campaign',sort=True):
                if not isinstance(campaign,str) or 'unknown' in campaign.lower():continue
                stratum='same_month' if campaign==month else 'other_month'
                n=g.loc[g.arm=='near'];d=g.loc[g.arm=='far']
                # Per-month caps cannot remove any of the globally best capped disjoint matches.
                for kind,left,right,cap,within in [('near_far',n,d,4,False),('near_near',n,n,2,True),('far_far',d,d,2,True)]:
                    by_stratum[stratum][kind].extend(select_pairs(left,right,obs,cap,within))
            for stratum,groups in by_stratum.items():
                if not groups['near_far']:continue
                for kind,candidates in groups.items():
                    cap=4 if kind=='near_far' else 2
                    candidates.sort(key=lambda z:(abs(rel.loc[z[0],'euclidean_original_m']-rel.loc[z[1],'euclidean_original_m']),int(rel.loc[z[0],'contributor']),int(rel.loc[z[1],'contributor'])))
                    used=set();chosen=0
                    for ji,ki in candidates:
                        j,k=rel.loc[ji],rel.loc[ki];jj,kk=int(j.contributor),int(k.contributor)
                        if jj in used or kk in used:continue
                        used.update((jj,kk));chosen+=1
                        def angle(p):
                            return abs((obs.street_bearing_deg.iloc[p]-obs.street_bearing_deg.iloc[target]+45)%90-45)
                        aj,ak=angle(jj),angle(kk)
                        records.append(dict(target=target,left=jj,right=kk,radius=radius,stratum=stratum,kind=kind,
                            target_parent=obs.parent_key.iloc[target],left_parent=obs.parent_key.iloc[jj],right_parent=obs.parent_key.iloc[kk],
                            contributor_campaign=j.campaign,target_campaign=month,
                            euclidean_left=j.euclidean_original_m,euclidean_right=k.euclidean_original_m,
                            network_left=j.network_projection_m,network_right=k.network_projection_m,
                            offsets_left=j.offset_sum,offsets_right=k.offset_sum,
                            coverage_target=obs.coverage.iloc[target],coverage_left=obs.coverage.iloc[jj],coverage_right=obs.coverage.iloc[kk],
                            bearing_difference_left=aj,bearing_difference_right=ak,
                            parallel_streets=bool(aj<=22.5 and ak<=22.5),
                            high_support=bool(min(obs.coverage.iloc[target],obs.coverage.iloc[jj],obs.coverage.iloc[kk])>=.90),
                            x=obs.x.iloc[target],y=obs.y.iloc[target]))
                        if chosen==cap:break
    triplets=pd.DataFrame(records)
    if triplets.empty:raise ValueError('No support; report metadata and do not execute')
    pairs=sorted(set(zip(triplets.target,triplets.left))|set(zip(triplets.target,triplets.right)))
    pairids={p:i for i,p in enumerate(pairs)}
    triplets['pair_left']=[pairids[p] for p in zip(triplets.target,triplets.left)]
    triplets['pair_right']=[pairids[p] for p in zip(triplets.target,triplets.right)]
    triplets.to_parquet(out/'triplets.parquet',index=False)
    pd.DataFrame(pairs,columns=['target','contributor']).to_parquet(out/'pairs.parquet',index=False)
    sources={str(p):dict(bytes=sizes[str(p)],sha256=(h.hexdigest() if p.name=='local.jsonl' else digest(p))) for p in paths}
    banks={n:dict(path=str(f/(n+'_moments.npy')),bytes=(f/(n+'_moments.npy')).stat().st_size,
                 mtime_ns=(f/(n+'_moments.npy')).stat().st_mtime_ns) for n in ('dense','sparse','attention')}
    counts=triplets.groupby(['radius','stratum','kind']).agg(triplets=('target','size'),targets=('target','nunique')).reset_index().to_dict('records')
    dump(out/'selection.json',dict(status='frozen_before_new_pair_outcomes',schema='biel_relationship_scale/1',
         sources=sources,banks=banks,code=binding(HERE),triplets=binding(out/'triplets.parquet'),pairs=binding(out/'pairs.parquet'),
         observations=binding(out/'observations.parquet'),support=support,counts=counts,unique_pairs=len(pairs),
         elapsed_seconds=time.monotonic()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         primary_metrics=PRIMARY,source_read_bytes=sum(sizes.values()),seed=None,selection='deterministic metadata calipers'))
    print(json.dumps(dict(unique_pairs=len(pairs),triplets=len(triplets),counts=counts)))


def score(root=ROOT, pilot=False):
    start=time.monotonic();out=root/'relationship_scale';selection=json.loads((out/'selection.json').read_text())
    for name in ('pairs','triplets','observations'):
        b=selection[name]
        if digest(b['path'])!=b['sha256']:raise ValueError('Frozen '+name+' changed')
    if digest(CONTRACT)!=selection['sources'][str(CONTRACT)]['sha256']:raise ValueError('Contract changed')
    banks={}
    for name,b in selection['banks'].items():
        p=Path(b['path']);s=p.stat()
        if s.st_size!=b['bytes'] or s.st_mtime_ns!=b['mtime_ns']:raise ValueError('Bank changed')
        banks[name]=np.load(p,mmap_mode='r')
    pairs=pd.read_parquet(out/'pairs.parquet');obs=pd.read_parquet(out/'observations.parquet')
    rates={k:obs[k].to_numpy() for k in ('touch_yes','depth_ordered','occlusion_directed')}
    if pilot:pairs=pairs.iloc[:32]
    first=batchpairs(banks,pairs.target.iloc[:1],pairs.contributor.iloc[:1],relationship_rates=rates)
    names=first['metric_names'];shape=(len(pairs),len(names))
    if pilot:
        result=np.empty(shape);done=np.zeros(len(pairs),bool)
    else:
        code={p.name:digest(p) for p in (HERE,HERE.with_name('biel_pair_distances.py'))}
        bind=dict(selection_sha256=digest(out/'selection.json'),code=code,metric_names=names,shape=list(shape))
        state=out/'score_binding.json'
        if state.exists():
            if json.loads(state.read_text())!=bind:raise ValueError('Score binding changed')
            result=np.load(out/'pair_values.npy',mmap_mode='r+');done=np.load(out/'pair_done.npy',mmap_mode='r+')
        else:
            dump(state,bind);result=np.lib.format.open_memmap(out/'pair_values.npy',mode='w+',dtype='float64',shape=shape)
            done=np.lib.format.open_memmap(out/'pair_done.npy',mode='w+',dtype='bool',shape=(len(pairs),));done[:]=False;done.flush()
    processed=0
    for begin in range(0,len(pairs),16):
        end=min(begin+16,len(pairs))
        if done[begin:end].all():continue
        batch=pairs.iloc[begin:end]
        scored=batchpairs(banks,batch.target,batch.contributor,relationship_rates=rates)
        if scored['metric_names']!=names:raise ValueError('Metric columns changed')
        result[begin:end]=scored['values']
        if not pilot:result.flush()
        done[begin:end]=True
        if not pilot:done.flush()
        processed+=end-begin
        if begin%1024==0:print(f'pairs {end}/{len(pairs)}; {time.monotonic()-start:.1f}s',flush=True)
    elapsed=time.monotonic()-start
    receipt=dict(status='complete',pilot=pilot,pairs=len(pairs),processed_this_attempt=processed,
                 metric_count=len(names),metric_names=names,elapsed_seconds=elapsed,
                 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 logical_selected_row_bytes=int(processed*2*sum(np.prod(v.shape[1:])*v.dtype.itemsize for v in banks.values())),
                 physical_read_bytes=int(Path('/proc/self/io').read_text().split('read_bytes: ')[1].splitlines()[0]),
                 no_new_inference=True,no_new_training=True)
    if pilot:receipt['forecast_full_seconds']=elapsed*selection['unique_pairs']/len(pairs)
    else:receipt['pair_values']=binding(out/'pair_values.npy')
    dump(out/('pilot.json' if pilot else 'score_receipt.json'),receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='metric_names'}))


def summarize(root=ROOT):
    out=root/'relationship_scale';triplets=pd.read_parquet(out/'triplets.parquet')
    names=json.loads((out/'score_receipt.json').read_text())['metric_names']
    if not np.load(out/'pair_done.npy').all():raise ValueError('Incomplete pairs')
    values=np.load(out/'pair_values.npy',mmap_mode='r')
    delta=values[triplets.pair_right]-values[triplets.pair_left]
    # Preserve the complete five terms; the target self difference is exactly zero.
    np.save(out/'triplet_deltas.npy',delta)
    results=[];targettables=[];blocktables=[]
    for label,mask in [('all',np.ones(len(triplets),bool)),('high_support',triplets.high_support.to_numpy()),
                       ('parallel_streets',triplets.parallel_streets.to_numpy()),('other_streets',~triplets.parallel_streets.to_numpy())]:
        t=triplets.loc[mask].copy()
        if t.empty:continue
        y=pd.DataFrame(delta[mask],columns=names,index=t.index)
        t=pd.concat([t[['target','radius','stratum','kind','x','y']],y],axis=1)
        group=['radius','stratum','kind','target']
        means=t.groupby(group,sort=True)[['x','y']+names].mean().reset_index()
        means['sensitivity']=label;targettables.append(means)
        for cell,g in means.groupby(['radius','stratum','kind']):
            r,s,k=cell;raw=t.loc[(t.radius==r)&(t.stratum==s)&(t.kind==k)]
            for metric in names:
                valid=g.loc[g[metric].notna()];v=valid[metric].to_numpy()
                blocks=len(set(zip((valid.x//500).astype(int),(valid.y//500).astype(int))))
                results.append(dict(radius=int(r),stratum=s,kind=k,sensitivity=label,metric=metric,
                    triplets=len(raw),finite_triplets=int(raw[metric].notna().sum()),targets=len(v),blocks_500=blocks,
                    supported=bool(blocks>=2),mean=float(v.mean()) if len(v) else np.nan,
                    median=float(np.median(v)) if len(v) else np.nan,
                    positive_fraction=float(np.mean(v>0)) if len(v) else np.nan,
                    p10=float(np.quantile(v,.1)) if len(v) else np.nan,p90=float(np.quantile(v,.9)) if len(v) else np.nan))
        if label=='all':
            for size in (500,1000):
                b=means.copy();b['block_x']=(b.x//size).astype(int);b['block_y']=(b.y//size).astype(int)
                b=b.groupby(['radius','stratum','kind','block_x','block_y'])[names].mean().reset_index()
                b['block_size']=size;blocktables.append(b)
    summary=pd.DataFrame(results);summary.to_parquet(out/'summary.parquet',index=False)
    pd.concat(targettables,ignore_index=True).to_parquet(out/'target_means.parquet',index=False)
    pd.concat(blocktables,ignore_index=True).to_parquet(out/'block_means.parquet',index=False)
    primary=summary.loc[(summary.metric.isin(PRIMARY))&(summary.sensitivity=='all')]
    primary.to_csv(out/'primary_results.csv',index=False)
    balance=[]
    for (r,s,k),g in triplets.groupby(['radius','stratum','kind']):
        endpoints=pd.concat([g.left,g.right]);count=endpoints.value_counts()
        balance.append(dict(radius=int(r),stratum=s,kind=k,triplets=len(g),targets=int(g.target.nunique()),
            contributors=int(endpoints.nunique()),max_contributor_reuse=int(count.max()),
            mean_euclidean_mismatch=float(abs(g.euclidean_right-g.euclidean_left).mean()),
            max_euclidean_mismatch=float(abs(g.euclidean_right-g.euclidean_left).max()),
            median_network_left=float(g.network_left.median()),median_network_right=float(g.network_right.median()),
            minimum_network_ratio=float((g.network_right/g.network_left).min()),
            high_support_triplets=int(g.high_support.sum()),parallel_street_triplets=int(g.parallel_streets.sum()),
            contributor_month_counts=g.contributor_campaign.value_counts().to_dict()))
    dump(out/'balance.json',balance)
    print(primary.loc[(primary.kind=='near_far')&(primary.stratum=='other_month'),['radius','metric','targets','blocks_500','mean','positive_fraction']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','pilot','score','summarize'])
    parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    if args.stage=='prepare':prepare(args.root)
    elif args.stage=='summarize':summarize(args.root)
    else:score(args.root,pilot=args.stage=='pilot')
