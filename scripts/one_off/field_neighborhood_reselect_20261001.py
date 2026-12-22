"""Corpus-wide exact-ball neighborhood reselection and cross-axis intersections.
Exploratory design: declared radii/weights/quotas, no causal or independence claim.
"""
from pathlib import Path
from types import SimpleNamespace
import json,hashlib,html,os,time,shutil
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from numba import njit,prange,set_num_threads
import field_location_atlas_20261001 as atlas
O=atlas.BASE/'field_location_neighborhood_atlas_20261001'
OLD=atlas.DEFAULT_OUT
RADII=[100,250,500]
ROLES=['low','middle','high']
set_num_threads(8)

@njit(parallel=True,cache=True)
def balls(centers,xy,features,order,left,right,start,end,bounds,sums,radius):
    result=np.zeros((len(centers),features.shape[1]),np.float32)
    for i in prange(len(centers)):
        stack=np.empty(128,np.int64);stack[0]=0;top=1;x,y=centers[i];r2=radius*radius
        while top:
            top-=1;k=stack[top]
            dx=max(bounds[k,0]-x,0.,x-bounds[k,2]);dy=max(bounds[k,1]-y,0.,y-bounds[k,3])
            if dx*dx+dy*dy>r2:continue
            dx=max(abs(bounds[k,0]-x),abs(bounds[k,2]-x));dy=max(abs(bounds[k,1]-y),abs(bounds[k,3]-y))
            if dx*dx+dy*dy<=r2:
                for j in range(features.shape[1]):result[i,j]+=sums[k,j]
            elif left[k]<0:
                for z in range(start[k],end[k]):
                    p=order[z];dx=xy[p,0]-x;dy=xy[p,1]-y
                    if dx*dx+dy*dy<=r2:
                        for j in range(features.shape[1]):result[i,j]+=features[p,j]
            else:
                stack[top]=left[k];stack[top+1]=right[k];top+=2
    return result

def index_tree(tree,xy,f):
    nodes=[]
    def walk(n):
        k=len(nodes);nodes.append(None)
        if n.split_dim<0:
            ids=tree.indices[n.start_idx:n.end_idx];v=xy[ids];b=[v[:,0].min(),v[:,1].min(),v[:,0].max(),v[:,1].max()];s=f[ids].sum(axis=0,dtype=np.float64);l=r=-1
        else:
            l=walk(n.lesser);r=walk(n.greater);a=nodes[l];c=nodes[r];b=[min(a[4][0],c[4][0]),min(a[4][1],c[4][1]),max(a[4][2],c[4][2]),max(a[4][3],c[4][3])];s=a[5]+c[5]
        nodes[k]=(l,r,n.start_idx,n.end_idx,b,s);return k
    walk(tree.tree)
    return (tree.indices,np.array([n[0] for n in nodes]),np.array([n[1] for n in nodes]),np.array([n[2] for n in nodes]),np.array([n[3] for n in nodes]),np.array([n[4] for n in nodes]),np.array([n[5] for n in nodes]))

def prepare():
    O.mkdir(exist_ok=True);cfg=json.loads((OLD/'configuration.json').read_text());axes=cfg['axes'];A=len(axes)
    if not (O/'parents.parquet').exists():
        d=pd.read_parquet(OLD/'panoramic_view_frame.parquet');codes,keys=pd.factorize(atlas.parent_keys(d),sort=True);N=len(keys);count=np.bincount(codes)
        first=np.full(N,len(d),np.int64);np.minimum.at(first,codes,np.arange(len(d)))
        p=d.iloc[first][['source','pano_id','lv95_easting','lv95_northing']].reset_index(drop=True);p['parent_key']=keys;p['scored_view_count']=count
        ranks=pd.read_parquet(OLD/'all_axis_evidence.parquet').set_index('direction');f=np.empty((N,5*A),np.float32)
        for j,a in enumerate(axes):
            v=d[f'd{a}'].to_numpy();r=ranks.loc[a]
            for t,z in enumerate([v<=r.q10,(v>=r.q25)&(v<=r.q75),v>=r.q90,v,v*v]):f[:,j*5+t]=np.bincount(codes,weights=z,minlength=N)/count
        np.save(O/'parent_features.npy',f);p.to_parquet(O/'parents.parquet',index=False);print('Parent frame',N,flush=True)
    p=pd.read_parquet(O/'parents.parquet');xy=p[['lv95_easting','lv95_northing']].to_numpy();raw=np.load(O/'parent_features.npy');tree=cKDTree(xy,leafsize=32)
    if not (O/'density_weights.npy').exists():np.save(O/'density_weights.npy',(1/tree.query_ball_point(xy,25,return_length=True,workers=8)).astype(np.float32))
    w=np.load(O/'density_weights.npy');_,inv,n=np.unique(xy,axis=0,return_inverse=True,return_counts=True)
    f=np.column_stack((raw*w[:,None],w,w*w,np.ones(len(p)),1/n[inv])).astype(np.float32)
    if any(not (O/f'neighborhood_{r}m.npy').exists() for r in RADII):
        idx=index_tree(tree,xy,f)
        # A small direct-sum check tests the exact range-query implementation, not a new research gate.
        check=np.linspace(0,len(p)-1,9,dtype=int);q=balls(xy[check],xy,f,*idx,100)
        for k,g in enumerate(check):
            expected=f[tree.query_ball_point(xy[g],100)].sum(axis=0,dtype=np.float64)
            assert np.allclose(q[k],expected,rtol=2e-5,atol=2e-4)
        for r in RADII:
            dest=O/f'neighborhood_{r}m.npy'
            if dest.exists():continue
            out=np.lib.format.open_memmap(str(dest)+'.tmp',mode='w+',dtype=np.float32,shape=f.shape)
            for start in range(0,len(p),50000):
                end=min(start+50000,len(p));z=balls(xy[start:end],xy,f,*idx,r);z-=f[start:end]
                # Last feature counts distinct coordinates with another parent remaining.
                z[:,-1]+=(n[inv[start:end]]>1)*(1/n[inv[start:end]])
                out[start:end]=z
                if start%250000==0:print('Exact neighborhoods',r,end,'/',len(p),flush=True)
            out.flush();del out;Path(str(dest)+'.tmp').replace(dest)
    return cfg,p,raw,w

def select(cfg,p,raw,w):
    if (O/'selection_complete.json').exists():return
    axes=cfg['axes'];A=len(axes);N=len(p);xy=p[['lv95_easting','lv95_northing']].to_numpy();maps=[np.load(O/f'neighborhood_{r}m.npy',mmap_mode='r') for r in RADII]
    # Membership is observed view-band occupancy, parent- and density-balanced.
    # Legacy sampler is exploratory: this counts parents, not independent acquisitions.
    support=np.ones(N,bool);occup=[]
    for m in maps:
        support &= (m[:,-2]>=5)&(m[:,-1]>=3-1e-4)&(m[:,-4]>0)
        occup.append(np.asarray(m[:,:5*A]).reshape(N,A,5)[:,:,:3]/np.maximum(m[:,-4,None,None],1e-20))
    minimum=np.minimum.reduce(occup);np.save(O/'minimum_band_occupancy.npy',minimum)
    def pick(v,k,eligible):
        candidates=np.flatnonzero(eligible);order=candidates[np.argsort(-v[candidates],kind='stable')];chosen=[]
        for g in order:
            if not eligible[g]:break
            if all(np.linalg.norm(xy[g]-xy[h])>=500 for h in chosen):chosen.append(int(g))
            if len(chosen)==k:break
        return chosen
    chosen=[];panels=[]
    for j,a in enumerate(axes):
        for t,role in enumerate(ROLES):
            v=minimum[:,j,t];eligible=support&(raw[:,j*5+t]>0)&(v>=.5);ids=pick(v,6 if role=='middle' else 12,eligible)
            panels.append(dict(direction=a,role=role,eligible_parents=int(eligible.sum()),selected=len(ids),requested=6 if role=='middle' else 12))
            chosen.extend(dict(parent_index=g,direction=a,role=role,purpose='axis',rank=k+1,neighborhood_support=float(v[g])) for k,g in enumerate(ids))
    intersections=[];pair_stats=[]
    valid=np.flatnonzero(support);vw=w[valid];den=float(vw.sum())
    for j,a in enumerate(axes):
        for l in range(j+1,A):
            b=axes[l]
            for t,ra in enumerate(ROLES):
                aa=minimum[:,j,t]>=.5
                for u,rb in enumerate(ROLES):
                    bb=minimum[:,l,u]>=.5;both=support&aa&bb
                    ma=float(np.sum(w[support&aa])/den);mb=float(np.sum(w[support&bb])/den);joint=float(np.sum(w[both])/den)
                    eligible=both&(raw[:,j*5+t]>0)&(raw[:,l*5+u]>0);quality=np.minimum(minimum[:,j,t],minimum[:,l,u]);ids=pick(quality,1,eligible)
                    rec=dict(axis_a=a,band_a=ra,axis_b=b,band_b=rb,qualifying_centers=int(both.sum()),marginal_a=ma,marginal_b=mb,joint_center_fraction=joint,descriptive_lift=joint/(ma*mb) if ma*mb else None,candidate_parent_index=ids[0] if ids else None)
                    pair_stats.append(rec)
                    if ids:
                        g=ids[0];pid=f'd{a}_{ra}__d{b}_{rb}';intersections.append(dict(**rec,pair_id=pid,minimum_support=float(quality[g])))
                        for ax,role in [(a,ra),(b,rb)]:chosen.append(dict(parent_index=g,direction=ax,role=role,purpose='intersection',pair_id=pid,rank=1,neighborhood_support=float(quality[g])))
            print('Intersection screen axis',a,'x',b,flush=True)
    # Choose representative images AFTER neighborhood selection, closest to local mean within requested band.
    frame=pd.read_parquet(OLD/'panoramic_view_frame.parquet');frame['parent_key']=atlas.parent_keys(frame);wanted={p.iloc[x['parent_index']].parent_key for x in chosen};frame=frame[frame.parent_key.isin(wanted)];groups={key:g for key,g in frame.groupby('parent_key')};ranks=pd.read_parquet(OLD/'all_axis_evidence.parquet').set_index('direction')
    selected=[]
    for x in chosen:
        g=x['parent_index'];a=x['direction'];role=x['role'];key=p.iloc[g].parent_key;d=groups[key];r=ranks.loc[a];v=d[f'd{a}'];hit=v<=r.q10 if role=='low' else v>=r.q90 if role=='high' else (v>=r.q25)&(v<=r.q75);d=d[hit];j=axes.index(a);target=float(maps[1][g,j*5+3]/maps[1][g,-4]);row=d.iloc[np.argmin(np.abs(d[f'd{a}'].to_numpy()-target))]
        selected.append(dict(**x,parent_key=key,compact_global_index=int(row.global_index),original_global_index=int(row.original_global_index),anchor_score=float(row[f'd{a}']),target_score=target,panel_probability=None))
    parents=p[p.parent_key.isin(wanted)].copy();parents['site_id']=['P'+hashlib.sha256(k.encode()).hexdigest()[:12] for k in parents.parent_key];parents.to_parquet(O/'candidate_parents.parquet',index=False)
    pd.DataFrame(selected).drop_duplicates(['parent_key','direction','role']).to_parquet(O/'anchor_selections.parquet',index=False);atlas.save(O,'selection_before_retrieval.json',selected);atlas.save(O,'panels.json',panels);atlas.save(O,'intersections.json',intersections);pd.DataFrame(pair_stats).to_parquet(O/'cross_axis_combinations.parquet',index=False)
    cfg.pop('band_targets',None)
    cfg.update(independent_acquisition_support='not established by this legacy sampler',
               human_study_shortlist_status='exploratory only; requires verified acquisition-occasion evidence',
               persistent_landscape_claim=False)
    cfg.update(selection='Neighborhood reselection: maximize minimum target-band view occupancy over 100/250/500 m after excluding own parent. Reciprocal 25 m capture-density weights. At least 5 other parents and 3 distinct coordinates at every radius; majority occupancy >=0.5. No quotas filled by unsupported cases.',probability='Purposive exploratory ranking, not a probability sample. Original atlas remains the baseline.',view_selection='After neighborhood selection, eligible view nearest the 250 m neighborhood mean.',neighborhood_radii_m=RADII,density_bandwidth_m=25,selection_spacing_m=500,intersection_scope='All nine band combinations for all 120 pairs of the existing 16 review axes; one best supported location per combination is a display allocation, not a limit on discovered locations.',limitations='Design settings are heuristics, not validated landscape boundaries. Density balancing does not establish independent sequences or capture dates. Counts/lift are descriptive under overlapping neighborhoods; no p-values or causal inference.')
    atlas.save(O,'configuration.json',cfg);shutil.copyfile(OLD/'all_axis_evidence.parquet',O/'all_axis_evidence.parquet');atlas.save(O,'selection_complete.json',dict(complete=True,frame_views=7302900,unique_parent_frame=N,candidate_parent_captures=len(parents),selection_slots=len(selected),axes=axes,selection_sha256=atlas.sha(O/'selection_before_retrieval.json')))
    print('Reselected',len(parents),'parents',len(selected),'slots',len(intersections),'intersections',flush=True)

if __name__=='__main__':
    cfg,p,raw,w=prepare();select(cfg,p,raw,w)
    a=SimpleNamespace(out=O,workers=4)
    atlas.evidence(a)
    atlas.extract(a)
    atlas.localize(a)
    print('Extraction and localization complete',flush=True)
