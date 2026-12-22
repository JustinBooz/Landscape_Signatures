#!/usr/bin/env python
"""Exploratory metadata feasibility: nearby views and independent capture sequences.

No atom fitting, image label, semantic threshold or landscape admission is produced.
The frozen 170,264 place/source reference is reused, not newly selected on outcomes.
Native Mapillary images are compared with bounded cKDTree neighbors. All metadata and
candidate pairs remain inspectable. Coordinates/heading do not establish same view.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.csgraph import connected_components

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'graph_pipeline/outputs_v2_7b/global_atom_landscape_20260923'
DEFAULT_OUT=ROOT/'anchors/design_audit/capture_overlap'
MANIFEST=REPO/'graph_pipeline/outputs_v2_7b/manifest.parquet'
CENSUS=REPO/'graph_pipeline/outputs/mapillary_offroad_census/census_images.parquet'
GEODATA=REPO/'graph_pipeline/outputs_v2_7b/geodata_enriched.parquet'
NATIVE=('mapillary_expansion','mapillary_sequence')
GEO_COLUMNS=['nearest_forest_distance_m','nearest_water_distance_m',
             'building_density_250m','road_density_250m','elevation_m']

def identity(p,hash_content=False):
    p=Path(p);s=p.stat();d=dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    if hash_content:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        d['sha256']=h.hexdigest()
    return d

def atomic_json(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def atomic_parquet(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp');d.to_parquet(tmp,index=False);tmp.replace(p)

def take_native_rows(path,indices,columns):
    indices=np.asarray(indices,np.int64)
    assert np.all(np.diff(indices)>0),'selector must be unique, strictly ordered native row IDs'
    f=pq.ParquetFile(path);offset=0;parts=[]
    for g in range(f.num_row_groups):
        n=f.metadata.row_group(g).num_rows;local=indices[(indices>=offset)&(indices<offset+n)]-offset
        if len(local):parts.append(f.read_row_group(g,columns=columns).take(local).to_pandas())
        offset+=n
    d=pd.concat(parts,ignore_index=True)
    assert len(d)==len(indices) and np.array_equal(d.global_index.to_numpy(),indices),'positional row identity mismatch'
    return d

def circular_delta(a,b):
    return np.abs((np.asarray(a)-np.asarray(b)+180)%360-180)

def physical_keys(d):
    physical=pd.Series(pd.NA,index=d.index,dtype='string')
    native=d.source.isin(NATIVE);pano=d.source.isin(['mapillary_pano','mapillary_pano_ch'])
    physical.loc[native]=d.loc[native,'mapillary_image_id'].astype('string')
    physical.loc[pano]=d.loc[pano,'pano_id'].astype('string')
    return physical.replace('',pd.NA)

def select_canonical(d):
    d=d.sort_values('global_index',kind='stable').copy()
    required=(d.physical_image_id.notna() & d.sequence_id.notna() &
              np.isfinite(d.lv95_easting) & np.isfinite(d.lv95_northing) &
              np.isfinite(d.compass_angle) & (d.compass_angle>=0) & (d.compass_angle<=360))
    d=d.loc[required].copy()
    return d.drop_duplicates('physical_image_id',keep='first').reset_index(drop=True)

def candidate_edges(d,radius=50.,cap=64):
    """At most cap neighbor candidates per image; reciprocal edges unioned once.

    Nearest-neighbor selection uses one thread and global-row input order. Exact ties
    at the cap follow the pinned SciPy cKDTree version; the persisted pair file is the
    portable realization. Counts are a lower bound whenever candidates truncate.
    """
    assert cap>=1 and radius>0
    xy=d[['lv95_easting','lv95_northing']].to_numpy(np.float64)
    if len(d)<2:return pd.DataFrame(columns=['i','j','distance_m','heading_delta_deg','heading_zero','different_creator']),dict(images=len(d),cap=cap,truncated_images=0)
    tree=cKDTree(xy)
    counts=tree.query_ball_point(xy,radius,return_length=True,workers=1)-1
    dist,ind=tree.query(xy,k=min(cap+1,len(d)),distance_upper_bound=radius,workers=1)
    if dist.ndim==1:dist=dist[:,None];ind=ind[:,None]
    ii=np.repeat(np.arange(len(d)),dist.shape[1]);jj=ind.ravel();dd=dist.ravel()
    valid=np.isfinite(dd)&(jj<len(d))&(ii!=jj);ii=ii[valid];jj=jj[valid];dd=dd[valid]
    # At duplicate coordinates self may not occur among the first cap+1 ties.
    order=np.lexsort((d.global_index.to_numpy()[jj],dd,ii));ii=ii[order];jj=jj[order]
    first=np.r_[0,np.flatnonzero(np.diff(ii))+1];ranks=np.arange(len(ii))-np.repeat(first,np.diff(np.r_[first,len(ii)]))
    keep=ranks<cap;ii=ii[keep];jj=jj[keep]
    edges=np.unique(np.sort(np.c_[ii,jj],axis=1),axis=0)
    i,j=edges.T
    different=(d.physical_image_id.to_numpy()[i]!=d.physical_image_id.to_numpy()[j])&(
               d.sequence_id.to_numpy()[i]!=d.sequence_id.to_numpy()[j])
    i=i[different];j=j[different]
    delta=circular_delta(d.compass_angle.to_numpy()[i],d.compass_angle.to_numpy()[j]);keep=delta<=45
    i=i[keep];j=j[keep];delta=delta[keep]
    creator=d.creator_id.fillna('').astype(str).to_numpy();known=(creator[i]!='')&(creator[j]!='')
    out=pd.DataFrame(dict(i=i,j=j,distance_m=np.linalg.norm(xy[i]-xy[j],axis=1),
      heading_delta_deg=delta,heading_zero=(d.compass_angle.to_numpy()[i]%360==0)|(d.compass_angle.to_numpy()[j]%360==0),
      creator_both_known=known,different_creator=known&(creator[i]!=creator[j])))
    assert not out[['i','j']].duplicated().any() and (out.i<out.j).all()
    assert (out.distance_m<=radius+1e-8).all() and (out.heading_delta_deg<=45+1e-8).all()
    return out,dict(images=len(d),cap=cap,radius_m=radius,
        truncated_images=int((counts>cap).sum()),total_directed_radius_neighbors=int(counts.sum()),
        max_radius_neighbors=int(counts.max()),candidate_directed_after_cap=len(ii),
        unique_spatial_edges_before_sequence_heading=len(edges),
        truncation_by_radius={str(r):int((tree.query_ball_point(xy,r,return_length=True,workers=1)-1>cap).sum()) for r in [10.,25.,50.]})

def graph_summary(d,pairs):
    seq=d.sequence_id.astype(str).to_numpy();nodes=np.unique(seq);n=len(nodes)
    if len(pairs):
        a=np.searchsorted(nodes,seq[pairs.i.to_numpy()]);b=np.searchsorted(nodes,seq[pairs.j.to_numpy()])
        edges=np.unique(np.sort(np.c_[a,b],axis=1),axis=0)
        graph=sparse.coo_matrix((np.ones(len(edges)*2,np.uint8),
          (np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n)).tocsr()
    else:edges=np.empty((0,2),int);graph=sparse.csr_matrix((n,n))
    nc,labels=connected_components(graph,directed=False);sizes=np.bincount(labels,minlength=nc)
    degree=np.diff(graph.indptr)
    return dict(eligible_sequence_nodes=n,unique_sequence_edges=len(edges),sequences_with_overlap=int((degree>0).sum()),
                components=int(nc),nontrivial_components=int((sizes>1).sum()),isolated_sequences=int((sizes==1).sum()),
                largest_components=sorted(map(int,sizes),reverse=True)[:10])

def tracks(d):
    rows=[]
    for seq,g in d.groupby('sequence_id',sort=True):
        xy=g[['lv95_easting','lv95_northing']].to_numpy();n=len(g)
        extremes=np.unique([xy[:,0].argmin(),xy[:,0].argmax(),xy[:,1].argmin(),xy[:,1].argmax()])
        ex=xy[extremes];dist=np.linalg.norm(ex[:,None]-ex[None,:],axis=2);u,v=np.unravel_index(np.argmax(dist),dist.shape)
        stl=g.stl_type.to_numpy();known=stl[(stl>=1)&(stl<=38)]
        row=dict(sequence_id=str(seq),reference_images=n,unique_physical_images=g.physical_image_id.nunique(),
          span_lower_bound_m=float(dist.max()),bounding_box_diagonal_m=float(np.linalg.norm(xy.max(0)-xy.min(0))),
          span_witness_global_index_a=int(g.global_index.iloc[extremes[u]]),span_witness_global_index_b=int(g.global_index.iloc[extremes[v]]),
          known_stl_types=int(len(np.unique(known))),stl_changes=len(np.unique(known))>1)
        for col in GEO_COLUMNS:
            values=g[col].to_numpy(dtype=float);values=values[np.isfinite(values)]
            row[col+'_observed']=len(values);row[col+'_range']=float(np.ptp(values)) if len(values) else np.nan
        rows.append(row)
    out=pd.DataFrame(rows);out['eligible_track']=(out.reference_images>=3)&(out.span_lower_bound_m>=1000)
    return out

def rectangles(pairs,match_cap=128,rectangle_cap=64):
    """Crossed two-sequence/two-place witnesses, bounded per sequence pair.

    These are metadata-compatible rectangles, not proven same-view correspondences.
    Each sequence must move >=250m (sensitivity >=1km); all four photos distinct.
    Up to match_cap matches enter enumeration, chosen by stable pair-ID hash; retain
    at most rectangle_cap largest-separation witnesses per sequence pair and arm.
    """
    if not len(pairs):return pd.DataFrame(),dict(sequence_pair_groups=0,groups_with_two_matches=0,match_truncated_groups=0,groups_with_250m_rectangle=0,groups_with_1km_rectangle=0,retained_rectangles=0)
    q=pairs.copy();aa=q.sequence_id_a.astype(str);bb=q.sequence_id_b.astype(str)
    flip=(aa>bb).to_numpy();q['seq_c']=np.where(flip,bb,aa);q['seq_d']=np.where(flip,aa,bb)
    for field in ['global_index','physical_image_id','creator_id','lv95_easting','lv95_northing']:
        av=q[field+'_a'].to_numpy();bv=q[field+'_b'].to_numpy()
        q[field+'_c']=np.where(flip,bv,av);q[field+'_d']=np.where(flip,av,bv)
    rows=[];trunc=0;two=0;g250=0;g1000=0;eligible_count=0;groups=0
    for (c,d),g in q.groupby(['seq_c','seq_d'],sort=True):
        groups+=1
        if len(g)<2:continue
        two+=1
        if len(g)>match_cap:
            trunc+=1
            # Python's randomized hash is deliberately not used.
            hashes=[hashlib.sha256(f'{a}:{b}'.encode()).digest() for a,b in zip(g.global_index_c,g.global_index_d)]
            order=sorted(range(len(g)),key=lambda i:(hashes[i],int(g.pair_id.iloc[i])))[:match_cap]
            g=g.iloc[order]
        g=g.sort_values('pair_id',kind='stable').reset_index(drop=True)
        i,j=np.triu_indices(len(g),1)
        cxy=g[['lv95_easting_c','lv95_northing_c']].to_numpy(float);dxy=g[['lv95_easting_d','lv95_northing_d']].to_numpy(float)
        sep_c=np.linalg.norm(cxy[i]-cxy[j],axis=1);sep_d=np.linalg.norm(dxy[i]-dxy[j],axis=1);sep=np.minimum(sep_c,sep_d)
        pc=g.physical_image_id_c.astype(str).to_numpy();pd_=g.physical_image_id_d.astype(str).to_numpy()
        disjoint=(pc[i]!=pc[j])&(pd_[i]!=pd_[j])&(pc[i]!=pd_[j])&(pd_[i]!=pc[j])
        valid=np.flatnonzero((sep>=250)&disjoint)
        if not len(valid):continue
        g250+=1;g1000+=int((sep[valid]>=1000).any());eligible_count+=len(valid)
        order=sorted(valid,key=lambda k:(-sep[k],int(g.pair_id.iloc[i[k]]),int(g.pair_id.iloc[j[k]])))[:rectangle_cap]
        for k in order:
            p=g.iloc[i[k]];r=g.iloc[j[k]]
            creators=[str(v) if pd.notna(v) else '' for v in [p.creator_id_c,p.creator_id_d,r.creator_id_c,r.creator_id_d]]
            independent=all(creators) and creators[0]==creators[2] and creators[1]==creators[3] and creators[0]!=creators[1]
            rows.append(dict(sequence_c=c,sequence_d=d,pair_id_p=int(p.pair_id),pair_id_q=int(r.pair_id),
              global_index_c_p=int(p.global_index_c),global_index_d_p=int(p.global_index_d),
              global_index_c_q=int(r.global_index_c),global_index_d_q=int(r.global_index_d),
              separation_sequence_c_m=float(sep_c[k]),separation_sequence_d_m=float(sep_d[k]),
              minimum_separation_m=float(sep[k]),different_creators=bool(independent),
              heading_zero=bool(p.heading_zero or r.heading_zero),over_1km=bool(sep[k]>=1000)))
    out=pd.DataFrame(rows)
    concentration={}
    if len(out):
        counts=pd.concat([out.sequence_c,out.sequence_d]).value_counts()
        concentration=dict(distinct_sequences=len(counts),max_rectangles_per_sequence=int(counts.max()),
          top10_sequence_involvement_share=float(counts.head(10).sum()/counts.sum()),
          largest_sequence_counts={str(k):int(v) for k,v in counts.head(10).items()})
    return out,dict(sequence_pair_groups=groups,groups_with_two_matches=two,match_cap=match_cap,
      rectangle_cap_per_sequence_pair=rectangle_cap,match_truncated_groups=trunc,
      groups_with_250m_rectangle=g250,groups_with_1km_rectangle=g1000,
      eligible_rectangles_within_match_cap=eligible_count,retained_rectangles=len(out),
      retained_different_creator_rectangles=int(out.different_creators.sum()) if len(out) else 0,
      retained_no_zero_heading_rectangles=int((~out.heading_zero).sum()) if len(out) else 0,
      retained_different_creator_no_zero_heading_rectangles=int((out.different_creators&~out.heading_zero).sum()) if len(out) else 0,
      retained_1km_rectangles=int(out.over_1km.sum()) if len(out) else 0,concentration=concentration)

def battery():
    tests=[]
    def yes(name,condition):assert condition,name;tests.append(name)
    yes('circular heading wrap',np.array_equal(circular_delta([359,1,180,0],[1,359,0,360]),[2,2,180,0]))
    base=pd.DataFrame(dict(global_index=[10,11,12,13,14,15],source=['mapillary_expansion']*6,
      physical_image_id=['100','101','102','103','104','104'],sequence_id=['a','b','a','c','d','d'],
      creator_id=['p','q','p','r',pd.NA,pd.NA],lv95_easting=[0.,1.,2.,100.,3.,3.],lv95_northing=[0.]*6,
      compass_angle=[359.,1.,1.,1.,1.,1.]))
    d=select_canonical(base);yes('physical duplicates keep lowest native row',len(d)==5 and 14 in d.global_index.to_numpy() and 15 not in d.global_index.to_numpy())
    p,rep=candidate_edges(d,50,2);yes('pair bounds and reciprocal removal',not p[['i','j']].duplicated().any() and (p.i<p.j).all() and (p.distance_m<=50).all())
    yes('same sequence excluded',all(d.sequence_id.iloc[i]!=d.sequence_id.iloc[j] for i,j in p[['i','j']].to_numpy()))
    yes('neighbor cap explicit',rep['truncated_images']>0 and rep['candidate_directed_after_cap']<=len(d)*2)
    yes('repeat selection deterministic',p.equals(candidate_edges(d,50,2)[0]))
    yes('missing creator never independent',not p.loc[~p.creator_both_known,'different_creator'].any())
    bad=base.copy();bad.loc[0,'sequence_id']=pd.NA;bad.loc[1,'compass_angle']=np.nan;bad.loc[2,'lv95_easting']=np.nan
    yes('unknown required capture and position excluded',not set([10,11,12])&set(select_canonical(bad).global_index))
    ids=pd.DataFrame({'source':['mapillary_sequence','mapillary_expansion','mapillary_pano_ch','google'],
      'mapillary_image_id':['9007199254740993','13',pd.NA,pd.NA],'pano_id':['wrong','13','14','15']})
    keys=physical_keys(ids);yes('exact IDs never float and provider-aware key',keys.iloc[:3].tolist()==['9007199254740993','13','14'] and pd.isna(keys.iloc[3]))
    yes('no dense sequence graph needed',graph_summary(d,p)['eligible_sequence_nodes']==4)
    rp=pd.DataFrame(dict(pair_id=[0,1,2],sequence_id_a=['a']*3,sequence_id_b=['b']*3,
      global_index_a=[1,3,5],global_index_b=[2,4,6],physical_image_id_a=['1','3','5'],physical_image_id_b=['2','4','6'],
      creator_id_a=['p']*3,creator_id_b=['q']*3,lv95_easting_a=[0.,2000.,2100.],lv95_easting_b=[1.,2001.,2101.],
      lv95_northing_a=[0.]*3,lv95_northing_b=[0.]*3,heading_zero=[False]*3))
    rect,rr=rectangles(rp)
    yes('crossed rectangle spacing and four unique photos',len(rect)==2 and rr['groups_with_1km_rectangle']==1 and rect.different_creators.all())
    rect2,rr2=rectangles(rp,rectangle_cap=1);yes('rectangle cap explicit',len(rect2)==1 and rr2['eligible_rectangles_within_match_cap']==2)
    reversed_=rp.copy()
    for fld in ['sequence_id','global_index','physical_image_id','creator_id','lv95_easting','lv95_northing']:
        reversed_.loc[1,[fld+'_a',fld+'_b']]=rp.loc[1,[fld+'_b',fld+'_a']].to_numpy()
    yes('sequence orientation normalized in rectangles',rect.equals(rectangles(reversed_)[0]))
    return dict(status='PASS',checks=len(tests),tests=tests,script=identity(__file__,True))

def prepare_reference(out):
    chosen=np.load(ROOT/'anchors/chosen.npy');idx=np.sort(chosen[chosen>=0]);assert len(idx)==len(np.unique(idx))
    cols=['global_index','image_uid','source','mapillary_image_id','pano_id','capture_date','camera_make','camera_model','lv95_easting','lv95_northing']
    d=take_native_rows(MANIFEST,idx,cols);assert d.image_uid.is_unique
    sources=json.loads((ROOT/'config.json').read_text())['sources']
    byrow=d.set_index('global_index')
    for s,source in enumerate(sources):assert byrow.loc[chosen[:,s][chosen[:,s]>=0],'source'].eq(source).all()
    d['physical_image_id']=physical_keys(d);wanted=set(d.physical_image_id.dropna());parts=[]
    census=pq.ParquetFile(CENSUS)
    for batch in census.iter_batches(batch_size=300000,columns=['id','sequence_id','creator_id','captured_at','compass_angle']):
        z=batch.to_pandas();z['physical_image_id']=z.id.astype(str);z=z[z.physical_image_id.isin(wanted)].copy()
        if len(z):
            z['creator_id']=z.creator_id.astype('string');z['captured_at']=z.captured_at.astype('Int64');parts.append(z.drop(columns='id'))
    matched=pd.concat(parts,ignore_index=True);assert matched.physical_image_id.is_unique
    d=d.merge(matched,on='physical_image_id',how='left',validate='many_to_one',sort=False)
    assert np.array_equal(d.global_index.to_numpy(),idx)
    for col in ['sequence_id','creator_id']:d[col]=d[col].astype('string').replace('',pd.NA)
    d['stl_type']=np.load(ROOT/'stl.npy',mmap_mode='r')[idx]
    places=np.load(ROOT/'place.npy',mmap_mode='r');placeids=np.load(ROOT/'place_ids.npy',mmap_mode='r')
    d['adaptive_cell_id']=placeids[places[idx]]
    geo=take_native_rows(GEODATA,idx,['global_index','image_uid',*GEO_COLUMNS]);assert d.image_uid.equals(geo.image_uid)
    d=d.merge(geo.drop(columns='image_uid'),on='global_index',how='left',validate='one_to_one',sort=False)
    d['heading_zero']=(d.compass_angle%360==0);d['census_matched']=d.sequence_id.notna()
    atomic_parquet(out/'joined_reference.parquet',d)
    return d

def run(out,cap):
    start=time.time();out.mkdir(parents=True,exist_ok=True)
    inputs=[identity(p,h) for p,h in [(MANIFEST,False),(CENSUS,False),(GEODATA,False),
      (ROOT/'anchors/chosen.npy',True),(ROOT/'anchors/complete.json',True),(ROOT/'stl.npy',True),
      (ROOT/'place.npy',True),(ROOT/'place_ids.npy',True),(ROOT/'config.json',True),(__file__,True)]]
    key=hashlib.sha256(json.dumps(dict(inputs=inputs,cap=cap),sort_keys=True).encode()).hexdigest()
    complete=out/'complete.json'
    if complete.exists():
        done=json.loads(complete.read_text());assert done['input_key']==key,'Input drift: choose another output generation'
        for expected in done['outputs']:assert identity(expected['path'],True)==expected,'Output drift'
        print('Already complete:',out);return
    cert=battery();atomic_json(out/'certificate.json',cert)
    prep=out/'reference.done.json'
    if prep.exists():
        record=json.loads(prep.read_text());assert record['input_key']==key
        assert identity(out/'joined_reference.parquet',True)==record['output']
        d=pd.read_parquet(out/'joined_reference.parquet')
    else:
        d=prepare_reference(out);atomic_json(prep,dict(input_key=key,output=identity(out/'joined_reference.parquet',True)))
    native=d.loc[d.source.isin(NATIVE)].copy();eligible=select_canonical(native)
    pairs,bounds=candidate_edges(eligible,50.,cap)
    pairs['pair_id']=np.arange(len(pairs),dtype=np.int64)
    for suffix,col in [('a','i'),('b','j')]:
        for field in ['global_index','image_uid','source','physical_image_id','sequence_id','creator_id','captured_at','compass_angle','lv95_easting','lv95_northing','stl_type','adaptive_cell_id']:
            pairs[field+'_'+suffix]=eligible[field].to_numpy()[pairs[col].to_numpy()]
    pairs['primary']=(pairs.distance_m<=25)&(pairs.heading_delta_deg<=20)
    atomic_parquet(out/'candidate_pairs.parquet',pairs)
    tr=tracks(eligible);atomic_parquet(out/'within_sequence_tracks.parquet',tr)
    sensitivity=[]
    for radius in [10,25,50]:
        for angle in [20,45]:
            q=pairs.loc[(pairs.distance_m<=radius)&(pairs.heading_delta_deg<=angle)]
            sensitivity.append(dict(radius_m=radius,heading_delta_deg=angle,pairs=len(q),
              unique_images=len(set(q.global_index_a)|set(q.global_index_b)),
              different_creator_pairs=int(q.different_creator.sum()),heading_zero_pairs=int(q.heading_zero.sum()),
              no_zero_heading_pairs=int((~q.heading_zero).sum()),
              different_creator_no_zero_heading_pairs=int((q.different_creator&~q.heading_zero).sum()),
              sequence_graph=graph_summary(eligible,q)))
    primary=pairs[pairs.primary];eligibletracks=tr[tr.eligible_track]
    rectangle_tables=[];rectangle_reports={}
    for arm,pp in [('primary_25m_20deg',primary),('sensitivity_50m_45deg',pairs)]:
        rt,rr=rectangles(pp);rt['arm']=arm;rectangle_tables.append(rt);rectangle_reports[arm]=rr
    atomic_parquet(out/'crossed_rectangles.parquet',pd.concat(rectangle_tables,ignore_index=True))
    seqwithpairs=set(primary.sequence_id_a)|set(primary.sequence_id_b)
    summary=dict(scope='Exploratory metadata feasibility; frozen reference only; no atom fitting or landscape classification.',
      input_key=key,inputs=inputs,software=dict(numpy=np.__version__,pandas=pd.__version__,pyarrow=pa.__version__,scipy=scipy.__version__),
      reference_rows=len(d),native_reference_rows=len(native),canonical_eligible_native_images=len(eligible),
      native_unknown_sequence=int(native.sequence_id.isna().sum()),native_missing_or_invalid_heading=int((~np.isfinite(native.compass_angle)|(native.compass_angle<0)|(native.compass_angle>360)).sum()),
      canonical_selection='Valid physical ID, true sequence, finite LV95 coordinates and heading in [0,360]; lowest native row per physical ID; no creator requirement for main arm.',
      source_counts={str(k):int(v) for k,v in eligible.source.value_counts().items()},bounds=bounds,sensitivity=sensitivity,
      primary_source_pair_counts={str(k):int(v) for k,v in primary.groupby(['source_a','source_b']).size().items()},
      independent_creator_primary_graph=graph_summary(eligible,primary[primary.different_creator]),
      crossed_rectangles=rectangle_reports,
      tracks=dict(sequences=len(tr),at_least_three_images=int((tr.reference_images>=3).sum()),
        three_images_and_observed_span_1km=len(eligibletracks),
        span_qualified_with_multiple_known_STL=int(eligibletracks.stl_changes.sum()),
        span_qualified_with_primary_overlap=int(eligibletracks.sequence_id.isin(seqwithpairs).sum()),
        span_ambiguous_lower_under_1km_upper_over_1km=int(((tr.reference_images>=3)&(tr.span_lower_bound_m<1000)&(tr.bounding_box_diagonal_m>=1000)).sum()),
        context_variation={col:dict(known_ranges=int(eligibletracks[col+'_range'].notna().sum()),positive_ranges=int((eligibletracks[col+'_range']>0).sum())) for col in GEO_COLUMNS}),
      caveats=['Close location and heading do not establish overlapping photographic content or the same visible landscape.',
        'Metadata heading=0/360 may be real north or missing-like provider behavior; keep the separate badge/sensitivity.',
        'Different sequences can share vehicle/equipment/creator; the different-creator arm is reported separately.',
        'The frozen selector intentionally retained one image per adaptive-place/source; these support counts are conservative relative to full corpus opportunities.',
        'Bounding neighbor candidates before filtering can omit useful independent captures in dense tracks. Counts are lower bounds whenever truncation occurs.',
        'Exact cap-boundary distance ties follow pinned SciPy cKDTree; saved candidate pairs preserve the realization.',
        'Track span is witnessed distance among extrema, a lower bound; bounding-box diagonal is an upper bound.',
        'Physical context variation is reported using known STL changes and continuous external-feature ranges, not a learned semantic label.',
        'Crossed rectangles are metadata-compatible candidates: each sequence visits both separated places. Repeated rectangles share photographs/sequences and are not independent observations.',
        'Nearest-forest/water distance and building/road density describe camera surroundings; terrain and other missing values remain unknown.',
        'No precision, recall, semantic confidence, independence p-value or certified landscape score is claimed.'],
      elapsed_seconds=time.time()-start)
    atomic_json(out/'summary.json',summary)
    products=['joined_reference.parquet','candidate_pairs.parquet','within_sequence_tracks.parquet','crossed_rectangles.parquet','certificate.json','summary.json']
    atomic_json(complete,dict(input_key=key,outputs=[identity(out/p,True) for p in products]))
    print(json.dumps(dict(output=str(out),bounds=bounds,sensitivity=sensitivity,tracks=summary['tracks']),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--candidate-cap',type=int,default=64);ap.add_argument('--test',action='store_true');args=ap.parse_args()
    if args.test:print(json.dumps(battery(),indent=2))
    else:run(args.out,args.candidate_cap)
