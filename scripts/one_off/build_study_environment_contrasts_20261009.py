#!/usr/bin/env python3
"""Metadata-defined, native-model environmental contrasts, without browsing clusters.

Full-population descriptive contrasts. No causal/semantic certification. Native
scores stay frozen. Image enclosure is resolved by separate photographic review.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_study_model_options_20261009 as B
from study_score_reader_acceleration_20261009 import install
OLD=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
OUT=Path('/media/jubooz/DISK_4/human_study_environment_contrasts_20261009')
COLS=['building_union_cover_fraction_estimate','building_known_period_record_area_share_estimate','building_period_8011_record_area_share_estimate','building_period_8012_record_area_share_estimate','building_full_record_area_mean_m2_centre_allocation','landuse_AS72_entropy','ndvi_mean','forest_cover_fraction_estimate','water_cover_fraction_estimate','road_source_group_union_length_m_per_ha_estimate','terrain_elevation_mean_m','population_BBTOT_reported_density_per_ha_cell_centre_estimate']
NAMES=['Building cover','Older-building share within higher building cover','Building footprint size within higher building cover','Land-use diversity','Vegetation greenness','Forest cover','Water cover','Road density','Terrain elevation','Residential density']

def setup():
    _,r,_,s=B.load();OUT.mkdir(parents=True,exist_ok=True)
    contract=dict(model=s['model'],model_input_sha256=B.sha(OLD/'model_inputs.json'),code_sha256=B.sha(__file__),reference='Every supported canonical capture; equal capture weights; no geometric clustering',axes=2112,metadata_radius_m=1024,primary_radius_adopted=False,thresholds='National supported-capture quartiles among finite measurements; old-building share and footprint compare within upper-quartile building cover',nominations='Per low/high metadata stratum: six geographically separated nearest to its own native model mean, plus three nearest to the opposite mean; all captures scanned; >=1km display spacing only',view_eligibility='Enclosed images excluded after explicit photographic review; no whole-cluster or word-score exclusion; unresolved views not offered as eligible',source_and_spatial_checks='Descriptive within-source and four interleaved 20km-cell fold contrasts; not independent causal validation')
    f=OUT/'CONTRACT.json'
    if f.exists():assert json.loads(f.read_text())==contract
    else:B.dump(f,contract)
    return r,s

def metadata():
    r,s=setup()
    if (OUT/'METADATA.json').exists():return
    support=pd.read_parquet(OLD/'candidate_model_support.parquet');n=int(support.capture_id.max())+1;ok=np.zeros(n,bool);ok[support.capture_id]=support.frozen_model_supported
    vals={c:np.full(n,np.nan) for c in COLS};xy=np.full((n,2),np.nan)
    for p in sorted((OLD/'metadata_r1024').glob('part-*.parquet')):
        t=pq.read_table(p,columns=['capture_id','capture_e','capture_n']+COLS).to_pandas();ids=t.capture_id.to_numpy()
        xy[ids]=t[['capture_e','capture_n']].to_numpy()
        for c in COLS:vals[c][ids]=t[c].to_numpy()
    building=vals[COLS[0]];q=float(np.quantile(building[ok&np.isfinite(building)],.75));known=vals[COLS[1]]
    older=np.divide(vals[COLS[2]]+vals[COLS[3]],known,out=np.full(n,np.nan),where=known>0)
    values=[building,older,vals[COLS[4]],*[vals[c] for c in COLS[5:]]]
    labels=np.full((n,len(NAMES)),-1,np.int8);thresholds=[]
    for j,(name,v) in enumerate(zip(NAMES,values)):
        valid=ok&np.isfinite(v)
        if j in [1,2]:valid &= building>=q
        lo,hi=np.quantile(v[valid],[.25,.75]);low=valid&(v<=lo);high=valid&((v>hi) if lo==hi else (v>=hi));labels[low,j]=0;labels[high,j]=1
        thresholds.append(dict(id=j,name=name,low_max=float(lo),high_min=float(hi),high_strict=bool(lo==hi),reference_captures=int(valid.sum()),low_captures=int(low.sum()),high_captures=int(high.sum()),higher_building_cover_min=q if j in [1,2] else None))
    source=np.full(n,-1,np.int16)
    loc=pq.read_table(r/'release/places/capture_locations.parquet',columns=['capture_id','source_code']).to_pandas();source[loc.capture_id]=loc.source_code
    folds=np.full(n,-1,np.int8);take=np.flatnonzero(ok);cells=np.floor(xy[take]/20000).astype(np.int64);folds[take]=(cells[:,0]%2)*2+cells[:,1]%2
    np.savez(OUT/'metadata.npz',labels=labels,values=np.stack(values,axis=1),xy=xy,source=source,fold=folds,supported=ok)
    B.dump(OUT/'METADATA.json',dict(complete=True,thresholds=thresholds,model=s['model'],supported_captures=int(ok.sum()),building_cover_upper_quartile=q))
    print('Metadata contrast membership complete',flush=True)

def totals(x,labels):
    mask=np.stack([labels[:,j]==side for j in range(labels.shape[1]) for side in [0,1]],axis=1).astype(np.float64)
    return mask.T@x,mask.sum(axis=0),mask.T@np.einsum('ij,ij->i',x,x)

def statistics():
    r,s=setup();metadata();install();m=np.load(OUT/'metadata.npz');labels=m['labels'];source=m['source'];fold=m['fold'];sources=sorted(set(source[source>=0]));directory=OUT/'stats_parts';directory.mkdir(exist_ok=True);began=time.time()
    for no,(ids,v) in enumerate(B.arrays(s)):
        dst=directory/f'{no:03d}.npz'
        if dst.exists():continue
        sums=np.zeros((20,2112));counts=np.zeros(20);ss=np.zeros(20);src_sum=np.zeros((len(sources),20,2112));src_count=np.zeros((len(sources),20));fold_sum=np.zeros((4,20,2112));fold_count=np.zeros((4,20))
        for k in range(0,len(ids),4096):
            ii=ids[k:k+4096];x=np.asarray(v[k:k+4096],np.float64);lab=labels[ii];a,b,c=totals(x,lab);sums+=a;counts+=b;ss+=c
            for si,sc in enumerate(sources):
                choose=source[ii]==sc
                if choose.any():a,b,_=totals(x[choose],lab[choose]);src_sum[si]+=a;src_count[si]+=b
            for fi in range(4):
                choose=fold[ii]==fi
                if choose.any():a,b,_=totals(x[choose],lab[choose]);fold_sum[fi]+=a;fold_count[fi]+=b
        tmp=dst.with_suffix('.tmp.npz');np.savez(tmp,sums=sums,counts=counts,ss=ss,src_sum=src_sum,src_count=src_count,fold_sum=fold_sum,fold_count=fold_count);tmp.replace(dst)
        if no%16==0:print(json.dumps(dict(stage='contrast_statistics',shard=no,seconds=time.time()-began)),flush=True)
    files=sorted(directory.glob('*.npz'));assert len(files)==len(s['capture_shards']);agg={}
    for p in files:
        with np.load(p) as z:
            for key in z.files:agg[key]=agg.get(key,0)+z[key]
    counts=agg['counts'];means=agg['sums']/counts[:,None];variance=np.maximum(0,agg['ss']/counts-np.sum(means*means,axis=1));np.savez(OUT/'model_contrasts.npz',means=means,variance=variance,**agg)
    meta=json.loads((OUT/'METADATA.json').read_text());reports=[]
    for j,t in enumerate(meta['thresholds']):
        a,b=2*j,2*j+1;delta=means[b]-means[a];length=float(np.linalg.norm(delta));pool=float(np.sqrt((variance[a]+variance[b])/2));checks={}
        for kind,ids2 in [('source',sources),('fold',list(range(4)))]:
            prefix='src' if kind=='source' else 'fold';cs=agg[prefix+'_count'];sm=agg[prefix+'_sum'];out=[]
            for k,key in enumerate(ids2):
                if min(cs[k,a],cs[k,b])==0:continue
                d=sm[k,b]/cs[k,b]-sm[k,a]/cs[k,a];den=np.linalg.norm(d)*length
                out.append(dict(id=int(key),low_count=int(cs[k,a]),high_count=int(cs[k,b]),direction_cosine=float(d@delta/den) if den else None,distance=float(np.linalg.norm(d))))
            checks[kind]=out
        reports.append(dict(**t,model_centroid_distance=length,pooled_within_side_rms=pool,standardized_centroid_separation=length/pool if pool else None,consistency=checks))
    B.dump(OUT/'CONTRASTS.json',dict(complete=True,model=s['model'],axes=2112,contrasts=reports,interpretation='Metadata-defined differences in frozen model coordinates; no causal, perceptual, semantic-validation or optimal-design claim'))

def nominate():
    r,s=setup();install();m=np.load(OUT/'metadata.npz');labels=m['labels'];xy=m['xy'];values=m['values'];means=np.load(OUT/'model_contrasts.npz')['means'];n=len(labels);parts=OUT/'ranking_parts';parts.mkdir(exist_ok=True);began=time.time()
    for no,(ids,v) in enumerate(B.arrays(s)):
        dst=parts/f'{no:03d}.npz'
        if dst.exists():continue
        out=np.empty((len(ids),20),np.float32)
        for a in range(0,len(ids),4096):out[a:a+4096]=B.distances(np.asarray(v[a:a+4096],np.float64),means)
        tmp=dst.with_suffix('.tmp.npz');np.savez(tmp,ids=ids,distance=out);tmp.replace(dst)
        if no%32==0:print(json.dumps(dict(stage='contrast_ranking',shard=no,seconds=time.time()-began)),flush=True)
    distance=np.lib.format.open_memmap(OUT/'all_capture_contrast_distances.npy',mode='w+',dtype='float32',shape=(n,20));distance[:]=np.nan
    for p in sorted(parts.glob('*.npz')):
        with np.load(p) as z:distance[z['ids']]=z['distance']
    distance.flush();opts=[]
    for j in range(10):
        for side in [0,1]:
            eligible=np.flatnonzero(labels[:,j]==side)
            for relation,anchor,number in [('representative',2*j+side,6),('opposite-profile resemblance',2*j+1-side,3)]:
                order=np.lexsort((eligible,distance[eligible,anchor]));chosen=[]
                for cid in eligible[order]:
                    if chosen and np.linalg.norm(np.asarray(chosen)-xy[cid],axis=1).min()<1000:continue
                    chosen.append(xy[cid]);opts.append(dict(capture_id=int(cid),contrast_id=j,contrast=NAMES[j],side='lower' if side==0 else 'higher',relationship=relation,option_number=len(chosen),metadata_value=float(values[cid,j]),own_mean_distance=float(distance[cid,2*j+side]),opposite_mean_distance=float(distance[cid,2*j+1-side]),capture_e=float(xy[cid,0]),capture_n=float(xy[cid,1])))
                    if len(chosen)==number:break
    pd.DataFrame(opts).to_parquet(OUT/'nominations.parquet',index=False);B.dump(OUT/'NOMINATED.json',dict(complete=True,nomination_rows=len(opts),locations=len(set(o['capture_id'] for o in opts)),all_supported_captures_scanned=s['captures'],no_browsing_clusters=True,photographic_enclosure_review_pending=True))
    print(json.dumps(json.loads((OUT/'NOMINATED.json').read_text())),flush=True)

def test():
    x=np.array([[1.,0.,2.],[3.,2.,4.],[5.,4.,6.]]);lab=np.array([[0,1],[1,1],[0,-1]])
    a,b,c=totals(x,lab)
    for j in range(2):
        for side in [0,1]:
            q=x[lab[:,j]==side];k=2*j+side;assert np.array_equal(a[k],q.sum(0));assert b[k]==len(q);assert c[k]==sum(float(row@row) for row in q)
    assert np.allclose(B.distances(x,x[:2]),np.array([[np.linalg.norm(v-w) for w in x[:2]] for v in x]))
    print('PASS: independent stratum sums, counts, variance ingredients and native-coordinate distances',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['test','metadata','statistics','nominate','all']);z=ap.parse_args();test()
    if z.stage=='metadata':metadata()
    elif z.stage=='statistics':statistics()
    elif z.stage=='nominate':nominate()
    elif z.stage=='all':statistics();nominate()
