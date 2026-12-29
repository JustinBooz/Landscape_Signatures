#!/usr/bin/env python3
"""Outcome-blind candidate STL units and member-coordinate geographic fold audit.

No native feature payload is opened. The unresolved b_geo makes every output
candidate_only. Membership row indices retain all canonical views and bank rows.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, resource, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
import pyproj
from scipy.spatial import cKDTree
from shapely import points
from shapely.ops import transform
from shapely.strtree import STRtree
from .repeat_candidate_types import POLY, POLY_INPUT, polygon_records
from . import e3_matched_capacity as E

MEMBERSHIP=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_metadata_20261229/actual_v1_operation/run/membership.parquet')
MEMBERSHIP_SHA='0b5651e272121c5cf8725ac81d5642678ba8a086f7710772d6d850c763f7a1af'
OUT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/units')
PROTOCOL=Path('v2/task5_native_conditional_protocol_20261229.json')
PROTOCOL_SHA='27a9b3aa0856fa36d326a1cd15a6f08262017d929f5437fa2f7b8d665ff22a44'
COLS=['capture_id','group_id','capture_e','capture_n','source_code','season','sequence_id','creator_id','date_resolution','candidate_fit_train','common_uid_supported','protection_pass']
VIEW_COLS=['image_uid','capture_id','7b_row_index','aim_row_index','vjepa2_row_index']

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def official_types(e,n):
    for suffix,(size,digest) in POLY_INPUT.items():
        path=Path(str(POLY)+suffix)
        require(path.stat().st_size==size and sha(path)==digest,f'polygon binding drift {suffix}')
    info=pyogrio.read_info(str(POLY)+'.shp')
    require(pyproj.CRS.from_user_input(info['crs'])==pyproj.CRS.from_epsg(21781) and int(info['features'])==456,'polygon header drift')
    gdf=pyogrio.read_dataframe(str(POLY)+'.shp',columns=['ROW_ID','TYP_NR'])
    tf=pyproj.Transformer.from_crs(21781,2056,always_xy=True)
    src=list(gdf.geometry)
    gdf['geometry']=[transform(tf.transform,g) for g in src]
    valid,invalid=polygon_records(gdf,src)
    require(len(valid)==455 and len(invalid)==1 and invalid[0]['feature_index']==233,'polygon validity drift')
    tree=STRtree([x['geometry'] for x in valid]); types=np.array([x['type_nr'] for x in valid],np.int16)
    out=np.full(len(e),-1,np.int16); status=np.zeros(len(e),np.int8) # 0 no match, 1 unique, 2 ambiguous, 3 invalid-bbox
    for lo in range(0,len(e),100000):
        hi=min(lo+100000,len(e)); hits=tree.query(points(e[lo:hi],n[lo:hi]),predicate='intersects')
        if hits.shape[1]:
            order=np.lexsort((types[hits[1]],hits[0])); ii=hits[0,order]; tt=types[hits[1,order]]
            uniq=np.r_[True,(ii[1:]!=ii[:-1])|(tt[1:]!=tt[:-1])]
            ii,tt=ii[uniq],tt[uniq]
            count=np.bincount(ii,minlength=hi-lo)
            one=np.flatnonzero(count==1); status[lo+one]=1
            first=np.searchsorted(ii,one); out[lo+one]=tt[first]
            status[lo+np.flatnonzero(count>1)]=2
        for inv in invalid:
            a,b,c,d=inv['bounds_2056']; mask=(e[lo:hi]>=a)&(e[lo:hi]<=c)&(n[lo:hi]>=b)&(n[lo:hi]<=d)
            status[lo:hi][mask]=3; out[lo:hi][mask]=-1
    return out,status,{'official_polygon_sha256':{s:d for s,(_,d) in POLY_INPUT.items()},'source_crs':'EPSG:21781','target_crs':'EPSG:2056','invalid_polygon':invalid}

def label(x,y,k):return ((x*1000003+y*9176)%k).astype(np.int8)

def rank_for(train_units,units):
    types=np.unique(units.loc[train_units,'stl_type'].to_numpy())
    return max(0,len(types)-1),len(types)

def design_rank(a):
    a=np.asarray(a,dtype=np.float64)
    if len(a)<2:return 0
    sd=a.std(axis=0);sd[sd<1e-10]=1
    z=(a-a.mean(axis=0))/sd
    gram=z.T@z
    eigen=np.linalg.eigvalsh((gram+gram.T)*0.5)
    tol=np.finfo(np.float64).eps*max(a.shape)*max(float(eigen[-1]),0)
    require(eigen[0]>=-tol,'negative Gram eigenvalue')
    return int(np.count_nonzero(eigen>tol))

def model_ranks(name,train,unit):
    tr=unit.loc[train]
    if len(tr)<2:return {m:0 for m in ('M1','M2','M3','M4')}
    xy=tr[['center_e','center_n']].to_numpy(dtype=np.float64)/1000.0
    cat=tr.stl_type.to_numpy()
    m1,_,_=E._designs('M1',xy,cat,xy[:1],cat[:1],0)
    ranks={'M1':design_rank(m1)}
    parts=name.split('_');outer=int(parts[1]); seed=(outer*1000+(int(parts[3])*100 if len(parts)==4 else 900)+E.CENTERS)
    for model in ('M2','M3','M4'):
        a,_,_=E._designs(model,xy,cat,xy[:1],cat[:1],seed)
        ranks[model]=design_rank(a)
    return ranks

def one_fold(name,radius,base_train,ev,unit,cunit,groups,xy,unit_to_caps):
    eval_units=np.flatnonzero(ev); candidate_units=np.flatnonzero(base_train)
    eval_c=np.concatenate([unit_to_caps[i] for i in eval_units]) if len(eval_units) else np.empty(0,np.int64)
    candidate_c=np.concatenate([unit_to_caps[i] for i in candidate_units]) if len(candidate_units) else np.empty(0,np.int64)
    eval_groups=np.unique(groups[eval_c]); excluded=np.isin(groups[candidate_c],eval_groups)
    distance=np.zeros(len(candidate_c),bool)
    if len(eval_c) and len(candidate_c):
        tree=cKDTree(xy[eval_c]); distance=tree.query(xy[candidate_c],k=1,workers=-1)[0]<radius
    bad_group=np.unique(groups[candidate_c[excluded|distance]])
    all_bad=np.union1d(eval_groups,bad_group)
    bad_member=np.isin(groups[candidate_c],all_bad)
    bad_units=np.unique(cunit[candidate_c[bad_member]])
    tr=base_train.copy();tr[bad_units]=False
    # Direct buffer failures are retained separately from propagated group exclusions.
    direct_units=np.unique(cunit[candidate_c[distance]])
    rows=[]; direct_mask=np.zeros(len(base_train),bool);direct_mask[direct_units]=True
    for i in range(len(base_train)):
        if ev[i]: role='evaluation'
        elif tr[i]: role='training'
        elif base_train[i]: role='excluded_buffer' if direct_mask[i] else 'excluded_group'
        else: role='outside_fold'
        rows.append((name,radius,i,role))
    ranks=model_ranks(name,tr,unit)
    return tr,rows,{'fold':name,'buffer_m':radius,'training_units':int(tr.sum()),'evaluation_units':int(ev.sum()),
        'training_cells':int(unit.loc[tr,'cell_id'].nunique()),'evaluation_cells':int(unit.loc[ev,'cell_id'].nunique()),
        'excluded_training_units':int(base_train.sum()-tr.sum()),'direct_buffer_units':int(len(direct_units)),
        'evaluation_groups':int(len(eval_groups)),'excluded_training_groups':int(len(bad_group)),
        'direct_buffer_captures':int(distance.sum()),'support_pass':bool(min(tr.sum(),ev.sum(),unit.loc[tr,'cell_id'].nunique(),unit.loc[ev,'cell_id'].nunique())>=100),
        'ranks':ranks,'supported_edf':[x for x in (8,16,32) if all(rank>=x for rank in ranks.values())],
        'm1_training_types':rank_for(tr,unit)[1]}

def run(out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    require(os.statvfs(out).f_bavail*os.statvfs(out).f_frsize>40<<30,'disk floor')
    require(sha(PROTOCOL)==PROTOCOL_SHA,'conditional protocol drift')
    require(sha(MEMBERSHIP)==MEMBERSHIP_SHA,'membership hash drift')
    pf=pq.ParquetFile(MEMBERSHIP);require(pf.metadata.num_rows==6668286,'membership count drift')
    # Capture IDs may be interleaved; exact original row references are saved in a compact view map.
    frames=[]; maps=[]; views=[];offset=0
    for batch in pf.iter_batches(batch_size=262144,columns=COLS):
        d=batch.to_pandas(); d['membership_row']=np.arange(offset,offset+len(d),dtype=np.int64);offset+=len(d)
        frames.append(d.drop_duplicates('capture_id'))
        maps.append(d[['capture_id','membership_row']])
    # The second column projection is a sequential metadata read, never feature access.
    for batch in pf.iter_batches(batch_size=262144,columns=VIEW_COLS):
        views.append(batch.to_pandas())
    cap=pd.concat(frames,ignore_index=True).drop_duplicates('capture_id',keep='first').reset_index(drop=True)
    viewmap=pd.concat(maps,ignore_index=True)
    require(len(cap)==3865750 and len(viewmap)==6668286,'capture/view count drift')
    require(cap[['candidate_fit_train','common_uid_supported']].all().all() and not cap['protection_pass'].any(),'scope flag drift')
    require(np.isfinite(cap[['capture_e','capture_n']].to_numpy()).all(),'nonfinite capture coordinate')
    # Exact per-view map, with all bank rows recovered through membership_row.
    cap_idx=pd.Series(np.arange(len(cap),dtype=np.int32),index=cap.capture_id.to_numpy())
    viewmap['capture_index']=cap_idx.loc[viewmap.capture_id].to_numpy(); del viewmap['capture_id']
    e=cap.capture_e.to_numpy();n=cap.capture_n.to_numpy()
    t,status,poly=official_types(e,n)
    cap['stl_type']=t;cap['type_status']=status
    cap['cell_x']=np.floor((e-2483000)/1000).astype(np.int32);cap['cell_y']=np.floor((n-1072000)/1000).astype(np.int32)
    eligible=status==1
    trip=np.column_stack((cap.cell_x.to_numpy()[eligible],cap.cell_y.to_numpy()[eligible],t[eligible]))
    keys,inverse,counts=np.unique(trip,axis=0,return_inverse=True,return_counts=True)
    unit_id=np.full(len(cap),-1,np.int32);unit_id[eligible]=inverse.astype(np.int32)
    keep=counts>=20; cap['unit_id']=unit_id;cap['eligible_unit']=np.where(unit_id>=0,keep[np.maximum(unit_id,0)],False)
    viewmap['unit_id']=cap.unit_id.to_numpy()[viewmap.capture_index.to_numpy()]
    unit=pd.DataFrame({'unit_id':np.arange(len(keys),dtype=np.int32),'cell_x':keys[:,0],'cell_y':keys[:,1],'stl_type':keys[:,2],'n_captures':counts})
    unit['cell_id']=pd.factorize(pd.MultiIndex.from_arrays([unit.cell_x,unit.cell_y]))[0].astype(np.int32)
    unit['center_e']=2483000+(unit.cell_x+0.5)*1000;unit['center_n']=1072000+(unit.cell_y+0.5)*1000
    unit['outer_fold']=label(np.floor((unit.center_e-2483000)/20000).to_numpy(dtype=np.int64),np.floor((unit.center_n-1072000)/20000).to_numpy(dtype=np.int64),3)
    unit['inner_fold']=label(np.floor((unit.center_e-2483000)/20000).to_numpy(dtype=np.int64),np.floor((unit.center_n-1072000)/20000).to_numpy(dtype=np.int64),2)
    unit['eligible']=keep;unit['candidate_only']=True
    # Only eligible-unit contributors enter fold geometry; each capture is one point.
    active=np.flatnonzero(cap.eligible_unit.to_numpy()); cunit=cap.unit_id.to_numpy();grp=cap.group_id.to_numpy();xy=cap[['capture_e','capture_n']].to_numpy()
    order=np.argsort(cunit[active],kind='stable'); active=active[order]
    cut=np.r_[0,np.flatnonzero(np.diff(cunit[active]))+1,len(active)]
    u_to_c=[np.empty(0,np.int32) for _ in range(len(unit))]
    for a,b in zip(cut[:-1],cut[1:]):u_to_c[int(cunit[active[a]])]=active[a:b]
    folds=[];support=[];is_eligible=unit.eligible.to_numpy()
    for radius in (2000,5000):
        for outer in range(3):
            ev=is_eligible&(unit.outer_fold.to_numpy()==outer);base=is_eligible&~ev
            tr,rows,stat=one_fold(f'outer_{outer}',radius,base,ev,unit,cunit,grp,xy,u_to_c)
            folds.extend(rows);support.append(stat)
            for inner in range(2):
                iev=tr&(unit.inner_fold.to_numpy()==inner);ibase=tr&~iev
                _,rows,stat=one_fold(f'outer_{outer}_inner_{inner}',radius,ibase,iev,unit,cunit,grp,xy,u_to_c)
                folds.extend(rows);support.append(stat)
    contribution=pd.concat(views,ignore_index=True)
    require(len(contribution)==len(viewmap),'view projection row mismatch')
    contribution['unit_id']=viewmap.unit_id.to_numpy();contribution['membership_row']=viewmap.membership_row.to_numpy()
    contribution=contribution.loc[cap.eligible_unit.to_numpy()[viewmap.capture_index.to_numpy()]].copy()
    contribution['group_id']=cap.group_id.to_numpy()[viewmap.capture_index.to_numpy()[cap.eligible_unit.to_numpy()[viewmap.capture_index.to_numpy()]]]
    contribution['provider']=cap.source_code.to_numpy()[viewmap.capture_index.to_numpy()[cap.eligible_unit.to_numpy()[viewmap.capture_index.to_numpy()]]]
    contribution['season']=cap.season.to_numpy()[viewmap.capture_index.to_numpy()[cap.eligible_unit.to_numpy()[viewmap.capture_index.to_numpy()]]]
    contribution.sort_values(['unit_id','capture_id','image_uid'],kind='stable',inplace=True)
    # Capture-level unit/type/provider/season strata; view map links to original per-view bank indices.
    for filename,df in [('captures.parquet',cap),('view_membership_indices.parquet',viewmap),('contributions.parquet',contribution),('units.parquet',unit),('folds.parquet',pd.DataFrame(folds,columns=['fold','buffer_m','unit_id','role']))]:
        pq.write_table(pa.Table.from_pandas(df,preserve_index=False),out/filename,compression='zstd',row_group_size=65536)
    summary={'schema':'step5_native_candidate_units/1','candidate_only':True,'b_geo_unresolved':True,'outcomes_admitted':False,
      'conditional_protocol':{'path':str(PROTOCOL),'sha256':PROTOCOL_SHA},
      'membership':{'path':str(MEMBERSHIP),'sha256':MEMBERSHIP_SHA,'rows':int(offset)},'polygon':poly,
      'counts':{'captures':int(len(cap)),'typed_unique_captures':int((status==1).sum()),'no_match_captures':int((status==0).sum()),'ambiguous_captures':int((status==2).sum()),'invalid_bbox_captures':int((status==3).sum()),'all_cell_type_units':int(len(unit)),'eligible_units':int(keep.sum()),'eligible_cells':int(unit.loc[keep,'cell_id'].nunique()),'eligible_captures':int(cap.eligible_unit.sum()),'types':int(unit.loc[keep,'stl_type'].nunique()),'below20_units':int((~keep).sum())},
      'fold_support':support,'wall_seconds':time.monotonic()-start,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'features_opened':False,'source_bytes_hashed':MEMBERSHIP.stat().st_size+sum(x[0] for x in POLY_INPUT.values())}
    (out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    outputs={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in out.iterdir() if p.is_file()}
    receipt={'schema':'step5_native_candidate_units_completion/1','outputs':outputs,'candidate_only':True,'membership_sha256':MEMBERSHIP_SHA,'conditional_protocol_sha256':PROTOCOL_SHA,'wall_seconds':time.monotonic()-start,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/'completion.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'counts':summary['counts'],'fold_support':support,'receipt':str(out/'completion.json')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();run(a.output)
