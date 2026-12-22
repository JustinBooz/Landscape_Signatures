#!/usr/bin/env python
"""Frozen descriptive eight-atom/MAX pilot on caption-selected native Mapillary.

Scope and exact estimands are in the pre-outcome protocol.json. This is not a
regional-mean estimator, national validation, causal partition or semantic filter.
"""
from pathlib import Path
import hashlib
import json
import resource
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse

REPO=Path(__file__).resolve().parents[2];GP=REPO/'graph_pipeline'
ROOT=GP/'outputs_v2_7b/landscape_content_separation_20260923'
OUT=ROOT/'within_capture_pilot';PROTOCOL=OUT/'protocol.json'
POOL=GP/'outputs_v2_7b/stl_visual_features_20260923'
META=ROOT/'capture_metadata/frames.parquet'
GEO=GP/'outputs_v2_7b/geodata_enriched.parquet'
EDGES=np.array([400,600,800,1000,1300,1600,2000])
BANDS=['<400','400–600','600–800','800–1000','1000–1300','1300–1600','1600–2000','≥2000']
EPS=1e-14

def ident(path,hashed=True):
    path=Path(path);s=path.stat();d=dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    if hashed:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        d['sha256']=h.hexdigest()
    return d

def atomic_json(p,d):
    tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def atomic_parquet(p,d):
    tmp=p.with_suffix('.parquet.tmp');d.to_parquet(tmp,index=False);tmp.replace(p)

def canonical_physical(d):
    valid=d.physical_image_id.notna()&d.physical_image_id.ne('')
    return d.loc[valid].sort_values('global_index',kind='stable').drop_duplicates('physical_image_id',keep='first')

def assert_same_identity(left,right,label):
    assert np.array_equal(np.asarray(left),np.asarray(right)),label

def seasons(ms,valid):
    raw=pd.Series(ms,dtype='Int64').where(np.asarray(valid,bool))
    month=pd.to_datetime(raw,unit='ms',utc=True,errors='coerce').dt.month
    out=np.full(len(raw),'unknown',object)
    for label,months in [('DJF',[12,1,2]),('MAM',[3,4,5]),('JJA',[6,7,8]),('SON',[9,10,11])]:out[month.isin(months).to_numpy()]=label
    return out

def moments(sequence,band,Y,creator=None):
    labels,group=np.unique(np.asarray(sequence,str),return_inverse=True);n=np.bincount(group).astype(float);S=len(labels);A=Y.shape[1]
    X=np.eye(8)[np.asarray(band,int)]
    sx=np.stack([np.bincount(group,weights=X[:,b],minlength=S) for b in range(8)],axis=1)
    sy=np.stack([np.bincount(group,weights=Y[:,a],minlength=S) for a in range(A)],axis=1)
    sy2=np.stack([np.bincount(group,weights=Y[:,a]**2,minlength=S) for a in range(A)],axis=1)
    xy=np.stack([np.stack([np.bincount(group,weights=X[:,b]*Y[:,a],minlength=S) for a in range(A)],axis=1) for b in range(8)],axis=1)
    mx=sx/n[:,None];my=sy/n[:,None];mxy=xy/n[:,None,None]
    vx=np.maximum(mx-mx**2,0);vy=np.maximum(sy2/n[:,None]-my**2,0);cov=mxy-mx[:,:,None]*my[:,None,:]
    # Exact range variation, independent of floating cancellation in second moments.
    ymin=np.full((S,A),np.inf);ymax=np.full((S,A),-np.inf)
    np.minimum.at(ymin,group,Y);np.maximum.at(ymax,group,Y)
    atom_active=np.zeros((S,A),np.int64)
    np.add.at(atom_active,group,(Y>0).astype(np.int64))
    creators=np.full(S,'unknown',object)
    if creator is not None:
        c=np.asarray(creator,str)
        for s in range(S):
            unique=set(c[group==s]);unique.discard('unknown');unique.discard('')
            if len(unique)==1 and not np.isin(c[group==s],['unknown','']).any():creators[s]=next(iter(unique))
            elif len(unique)>1:creators[s]='ambiguous'
    return dict(labels=labels,n=n,mx=mx,my=my,mxy=mxy,vx=vx,vy=vy,cov=cov,
                atom_varies=ymax>ymin,atom_active=atom_active,creator=creators,images=len(Y))

def contrast(m,keep):
    count=int(keep.sum());A=m['my'].shape[1]
    if count==0:
        result={k:np.full((8,A),np.nan) for k in ['within_cov','between_cov','total_cov','within_slope','between_slope','within_r','between_r']}
        result.update({k:np.full(8 if '_x_' in k else A,np.nan) for k in ['within_x_variance','within_y_variance','between_x_variance','between_y_variance']})
        result['identity_max_error']=None
        return result
    mx=m['mx'][keep];my=m['my'][keep];grandx=mx.mean(0);grandy=my.mean(0)
    wx=m['vx'][keep].mean(0);wy=m['vy'][keep].mean(0);wc=m['cov'][keep].mean(0)
    bx=np.maximum((mx**2).mean(0)-grandx**2,0);by=np.maximum((my**2).mean(0)-grandy**2,0)
    bc=(mx[:,:,None]*my[:,None,:]).mean(0)-grandx[:,None]*grandy[None,:]
    total=m['mxy'][keep].mean(0)-grandx[:,None]*grandy[None,:]
    error=float(np.max(np.abs(total-wc-bc)))
    assert error<1e-12,'Equal-sequence weighted covariance identity failed'
    def slope(c,x):return np.divide(c,x[:,None],out=np.full_like(c,np.nan),where=(x[:,None]>EPS)&(count>=2))
    def corr(c,x,y):
        den=np.sqrt(x[:,None]*y[None,:]);v=np.divide(c,den,out=np.full_like(c,np.nan),where=(x[:,None]>EPS)&(y[None,:]>EPS)&(count>=2))
        assert np.all(np.abs(v[np.isfinite(v)])<=1+1e-10),'Association outside numerical correlation bound'
        return np.clip(v,-1,1)
    return dict(within_cov=wc,between_cov=bc,total_cov=total,within_x_variance=wx,within_y_variance=wy,
      between_x_variance=bx,between_y_variance=by,within_slope=slope(wc,wx),between_slope=slope(bc,bx),
      within_r=corr(wc,wx,wy),between_r=corr(bc,bx,by),identity_max_error=error)

def battery():
    done=[]
    def yes(name,v):assert v,name;done.append(name)
    seq=np.array(['a']*3+['b']*3);band=np.array([0,0,1,0,1,1]);y=np.array([0,0,0,1,1,1.])[:,None]
    m=moments(seq,band,y);c=contrast(m,m['n']>=2)
    yes('pure sequence artifact within covariance zero and correlation unsupported',np.allclose(c['within_cov'],0) and np.isnan(c['within_r']).all() and abs(c['between_r'][1,0]-1)<1e-12)
    y=(band==1).astype(float)[:,None];m=moments(seq,band,y);c=contrast(m,m['n']>=2)
    yes('genuine within geographic positive and signed opposite indicator',abs(c['within_slope'][1,0]-1)<1e-12 and abs(c['within_r'][1,0]-1)<1e-12 and abs(c['within_slope'][0,0]+1)<1e-12)
    y=2*y+np.array([0,0,0,7,7,7])[:,None];m=moments(seq,band,y);c=contrast(m,m['n']>=2)
    yes('mixed sequence and geographic effects retain within slope',abs(c['within_slope'][1,0]-2)<1e-12)
    m=moments(seq,band,np.ones((6,1)));c=contrast(m,m['n']>=2)
    yes('allconstant unsupported',np.isnan(c['within_r']).all() and np.isnan(c['between_r']).all())
    ss=np.array(['a','a','b','b']);bb=np.array([0,1,0,1]);yy=np.array([0,1,0,2.])[:,None]
    m=moments(ss,bb,yy);c=contrast(m,m['n']>=2)
    rep=np.array([10,10,1,1]);mm=moments(np.repeat(ss,rep),np.repeat(bb,rep),np.repeat(yy,rep,axis=0));cc=contrast(mm,mm['n']>=2)
    yes('image imbalance cannot change equal-sequence weighting',abs(c['within_cov'][1,0]-.375)<1e-12 and np.allclose(c['within_cov'],cc['within_cov']) and abs(cc['within_slope'][1,0]-1.5)<1e-12)
    physical=pd.DataFrame(dict(global_index=[9,2,3],physical_image_id=['p','p','q']))
    yes('physicalduplicates deterministic lowest row',canonical_physical(physical).global_index.tolist()==[2,3])
    winter=moments(ss,bb,(bb==1).astype(float)[:,None]);summer=moments(ss,bb,(bb==0).astype(float)[:,None])
    yes('season reversal preserved',contrast(winter,winter['n']>=2)['within_r'][1,0]==1 and contrast(summer,summer['n']>=2)['within_r'][1,0]==-1)
    dates=pd.to_datetime(['2020-12-31T23:00Z','2021-03-01T00:00Z','2021-06-01T00:00Z','2021-09-01T00:00Z']);ms=dates.as_unit('ms').astype('int64')
    yes('UTC season and unknown handling',seasons(ms,[True,True,True,False]).tolist()==['DJF','MAM','JJA','unknown'])
    yes('altitude interval boundaries',np.digitize([399,400,599,600,1999,2000],EDGES).tolist()==[0,1,1,2,6,7])
    yes('weighted covariance identity numerical',c['identity_max_error']<1e-12 and cc['identity_max_error']<1e-12)
    empty=contrast(m,np.zeros(len(m['n']),bool));one=contrast(m,np.arange(len(m['n']))==0)
    yes('empty comparison retains every unsupported field',empty['within_x_variance'].shape==(8,) and empty['within_y_variance'].shape==(1,) and np.isnan(empty['total_cov']).all() and empty['identity_max_error'] is None)
    yes('one sequence standardized contrasts unsupported',np.isnan(one['within_r']).all() and np.isnan(one['between_r']).all())
    refused=False
    try:assert_same_identity(['a','b'],['b','a'],'UID mismatch')
    except AssertionError:refused=True
    yes('exact native UID identity mismatch refused',refused)
    return dict(status='PASS',checks=len(done),tests=done,code=ident(__file__))

def read_projected_matches(path,columns,rows):
    parts=[];wanted=np.asarray(sorted(rows),np.int64)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100000,columns=columns):
        t=pa.Table.from_batches([batch]);gi=t['global_index'].to_numpy();p=np.searchsorted(wanted,gi);ok=p<len(wanted)
        loc=np.flatnonzero(ok);ok[loc]=wanted[p[loc]]==gi[loc]
        if ok.any():parts.append(t.take(np.flatnonzero(ok)))
    t=pa.concat_tables(parts)
    for col in ['creator_id']:
        if col in t.column_names:t=t.set_column(t.schema.get_field_index(col),col,pc.cast(t[col],pa.string()))
    d=t.to_pandas();assert d.global_index.is_unique and set(d.global_index)==set(wanted)
    return d

def prepare(atoms):
    pool=pd.read_parquet(POOL/'pool.parquet');uids=np.load(GP/'outputs_v2_vitl/regional_atoms/fields/caption_uids.npy')
    assert_same_identity(uids,pool.image_uid.to_numpy(),'Cached response UID ordering mismatch')
    x=sparse.load_npz(POOL/'region_codes.npz');assert x.shape==(len(pool),32768)
    responses=x[:,atoms].toarray().astype(np.float64);del x
    assert np.isfinite(responses).all() and (responses>=0).all()
    native=pool.source.isin(['mapillary_expansion','mapillary_sequence']).to_numpy()
    d=pool.loc[native,['image_uid','native_7b_row','source','stl_type','adaptive_cell']].copy().rename(columns={'native_7b_row':'global_index'})
    for a,col in enumerate(atoms):d[f'atom_{col}']=responses[native,a]
    cols=['global_index','image_uid','source','physical_image_id','sequence_id','creator_id','captured_at_ms',
      'census_matched','sequence_valid','creator_valid','captured_at_valid','patch_decode_valid','physical_id_valid','lv95_easting','lv95_northing']
    meta=read_projected_matches(META,cols,d.global_index)
    joined=d.merge(meta,on='global_index',how='left',validate='one_to_one',suffixes=('','_metadata'))
    assert_same_identity(joined.image_uid,joined.image_uid_metadata,'Native UID identity join mismatch')
    assert_same_identity(joined.source,joined.source_metadata,'Native source identity join mismatch')
    joined=joined.drop(columns=['image_uid_metadata','source_metadata'])
    geo=read_projected_matches(GEO,['global_index','image_uid','elevation_m'],d.global_index)
    joined=joined.merge(geo,on='global_index',how='left',validate='one_to_one',suffixes=('','_geo'))
    assert_same_identity(joined.image_uid,joined.image_uid_geo,'Geodata native UID mismatch')
    joined=joined.drop(columns='image_uid_geo');joined['captured_at_ms']=pd.array(joined.captured_at_ms,dtype='Int64')
    joined['season']=seasons(joined.captured_at_ms,joined.captured_at_valid)
    joined['creator_id']=joined.creator_id.where(joined.creator_valid,'unknown').fillna('unknown').astype(str)
    known=joined.sequence_valid&joined.patch_decode_valid&joined.physical_id_valid&np.isfinite(joined.elevation_m)
    canonical=set(canonical_physical(joined).global_index)
    joined['canonical_physical']=joined.global_index.isin(canonical);joined['geography_eligible']=known&joined.canonical_physical
    joined['altitude_band']=-1;joined.loc[np.isfinite(joined.elevation_m),'altitude_band']=np.digitize(joined.loc[np.isfinite(joined.elevation_m),'elevation_m'],EDGES)
    atomic_parquet(OUT/'joined_rows.parquet',joined)
    accounting=dict(caption_pool_rows=len(pool),native_mapillary_rows=len(joined),cache_response='untruncated frame maximum',
      excluded_decode=int((~joined.patch_decode_valid).sum()),excluded_unknown_sequence=int((~joined.sequence_valid).sum()),
      excluded_invalid_physical=int((~joined.physical_id_valid).sum()),excluded_nonfinite_elevation=int((~np.isfinite(joined.elevation_m)).sum()),
      noncanonical_duplicate_rows=int((~joined.canonical_physical).sum()),geography_eligible_rows=int(joined.geography_eligible.sum()),
      geography_eligible_unknown_time=int((joined.geography_eligible&~joined.captured_at_valid).sum()),
      geography_eligible_unknown_creator=int((joined.geography_eligible&~joined.creator_valid).sum()),
      exclusion_counts_overlap=True)
    return joined,accounting

def finite(v):return float(v) if np.isfinite(v) else None

def summarize_stratum(d,atoms,label):
    Y=d[[f'atom_{a}' for a in atoms]].to_numpy(float)
    m=moments(d.sequence_id.to_numpy(),d.altitude_band.to_numpy(),Y,d.creator_id.to_numpy())
    keep=m['n']>=2;c=contrast(m,keep);nseq=int(keep.sum())
    # Per-sequence moments retained for exact independent re-calculation.
    known=keep&~np.isin(m['creator'],['unknown','ambiguous']);creator_values=np.unique(m['creator'][known])
    baseline_creator=contrast(m,known)
    loo=[]
    for creator in creator_values:
        k=known&(m['creator']!=creator)
        if k.sum()>=2:loo.append(contrast(m,k))
    metrics=[]
    for b,band in enumerate(BANDS):
        for j,atom in enumerate(atoms):
            row=dict(stratum=label,atom=atom,altitude_band=b,altitude_label=band,
              eligible_sequences=nseq,eligible_images=int(m['n'][keep].sum()),eligible_creators=len(creator_values),
              band_transition_sequences=int((keep&(m['vx'][:,b]>EPS)).sum()),
              atom_varying_sequences=int((keep&m['atom_varies'][:,j]).sum()),
              joint_transition_and_atom_variation_sequences=int((keep&(m['vx'][:,b]>EPS)&m['atom_varies'][:,j]).sum()),
              active_atom_images=int(m['atom_active'][keep,j].sum()),active_atom_sequences=int((m['atom_active'][keep,j]>0).sum()),
              within_covariance=finite(c['within_cov'][b,j]),between_covariance=finite(c['between_cov'][b,j]),
              within_indicator_variance=finite(c['within_x_variance'][b]),within_response_variance=finite(c['within_y_variance'][j]),
              between_indicator_variance=finite(c['between_x_variance'][b]),between_response_variance=finite(c['between_y_variance'][j]),
              within_slope=finite(c['within_slope'][b,j]),between_slope=finite(c['between_slope'][b,j]),
              within_standardized_association=finite(c['within_r'][b,j]),between_standardized_association=finite(c['between_r'][b,j]),
              creator_known_baseline_within_association=finite(baseline_creator['within_r'][b,j]),
              creator_known_baseline_between_association=finite(baseline_creator['between_r'][b,j]))
            for arm in ['within','between']:
                v=np.array([x[arm+'_r'][b,j] for x in loo]);v=v[np.isfinite(v)]
                row[arm+'_leave_one_creator_out_supported']=len(v)
                row[arm+'_leave_one_creator_out_min']=float(v.min()) if len(v) else None
                row[arm+'_leave_one_creator_out_max']=float(v.max()) if len(v) else None
                row[arm+'_status']='supported descriptive association' if row[arm+'_standardized_association'] is not None else 'unsupported: insufficient sequences or constant indicator/response'
            metrics.append(row)
    creator_counts=pd.Series(m['creator'][known]).value_counts();creator_images={str(v):int(m['n'][known&(m['creator']==v)].sum()) for v in creator_values}
    image_total=sum(creator_images.values())
    support=dict(stratum=label,input_images=len(d),input_sequences=len(m['labels']),singleton_sequences=int((m['n']==1).sum()),
      compared_sequences=nseq,compared_images=int(m['n'][keep].sum()),compared_creators=len(creator_values),
      sequences_with_altitude_transition=int((keep&(m['vx'].max(axis=1)>EPS)).sum()),
      sequences_without_altitude_transition=int((keep&(m['vx'].max(axis=1)<=EPS)).sum()),
      creator_unknown_or_ambiguous_sequences=int((keep&~known).sum()),covariance_identity_max_error=c['identity_max_error'],
      source_counts=d.source.value_counts().to_dict(),creator_concentration=dict(
        max_sequence_share=float(creator_counts.max()/known.sum()) if known.sum() else None,
        top_five_sequence_share=float(creator_counts.head(5).sum()/known.sum()) if known.sum() else None,
        max_image_share=max(creator_images.values())/image_total if image_total else None,
        largest_sequence_counts={str(k):int(v) for k,v in creator_counts.head(10).items()}))
    return metrics,support,m

def run():
    start=time.time();protocol=json.loads(PROTOCOL.read_text());atoms=protocol['atoms']
    for p in protocol['inputs']:assert ident(p['path'],'sha256' in p)==p,'Frozen protocol input drift'
    key=hashlib.sha256(json.dumps([ident(PROTOCOL),ident(__file__)],sort_keys=True).encode()).hexdigest()
    complete=OUT/'complete.json'
    if complete.exists():
        old=json.loads(complete.read_text());assert old['input_key']==key
        for p in old['outputs']:assert ident(p['path'])==p
        print('Already complete',OUT);return
    cert=battery();atomic_json(OUT/'certificate.json',cert)
    prep=OUT/'prepare.done.json'
    if prep.exists():
        old=json.loads(prep.read_text());assert old['input_key']==key and ident(OUT/'joined_rows.parquet')==old['output']
        joined=pd.read_parquet(OUT/'joined_rows.parquet');accounting=old['accounting']
    else:
        joined,accounting=prepare(atoms);atomic_json(prep,dict(input_key=key,accounting=accounting,output=ident(OUT/'joined_rows.parquet')))
    d=joined[joined.geography_eligible];all_metrics=[];supports=[];products=[]
    for label in ['ALL','DJF','MAM','JJA','SON']:
        sub=d if label=='ALL' else d[d.season==label]
        metrics,support,m=summarize_stratum(sub,atoms,label);all_metrics.extend(metrics);supports.append(support)
        p=OUT/f'sequence_moments_{label}.npz';tmp=p.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**{k:np.asarray(v,dtype=str) if k in ['labels','creator'] else v for k,v in m.items()})
        tmp.replace(p);products.append(p)
    result=pd.DataFrame(all_metrics);atomic_parquet(OUT/'associations.parquet',result)
    aggregate=[]
    # Preserve the preregistered band order without selecting an outcome-dependent band.
    for atom in atoms:
        a=result[(result.atom==atom)&(result.stratum=='ALL')]
        aggregate.append(dict(atom=atom,altitude_bands=BANDS,
          within_associations=[finite(v) for v in a.within_standardized_association],
          between_associations=[finite(v) for v in a.between_standardized_association],
          active_images=int(a.active_atom_images.iloc[0]),varying_sequences=int(a.atom_varying_sequences.iloc[0]),
          joint_transition_sequences=a.joint_transition_and_atom_variation_sequences.astype(int).tolist()))
    summary=dict(scope=protocol['scope'],response=protocol['response'],protocol=ident(PROTOCOL),input_key=key,
      accounting=accounting,support_by_stratum=supports,compact_all_altitude_bands=aggregate,
      all_band_results='associations.parquet; 8 atoms ×8 altitude indicators ×5 strata; signed values and support retained.',
      qualifications=['Caption selection can bias associations; these are not representative national effects.',
        'Nearby reference images and their maxima are not independent photographic annotations or proof of landscape meaning.',
        'Within contrasts use actual sequence; they can still mix viewpoint, weather, changing exposure and landscape.',
        'Between contrasts can reflect capture and geography together. The checked total=within+between covariance identity is mathematical, not causal attribution.',
        'Raw slope may be zero for a constant response while its standardized association is unsupported; zero is not confidence in removal of confounding.',
        'Leave-one-creator-out envelopes are descriptive sensitivity ranges, not confidence intervals.',
        'Every altitude band and season is retained in its prespecified order, without selecting an outcome-dependent band.',
        'These cached responses are untruncated maxima, not the planned decoded regional means; no full-corpus code scan was performed.'],
      checks=cert['checks'],peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,elapsed_seconds=time.time()-start)
    # JSON cannot carry NaN; table retains explicit null unsupported values.
    for row in aggregate:
        for k,v in row.items():
            if isinstance(v,float) and not np.isfinite(v):row[k]=None
    atomic_json(OUT/'summary.json',summary)
    products.extend([OUT/'associations.parquet',OUT/'joined_rows.parquet',OUT/'summary.json',OUT/'certificate.json',PROTOCOL])
    atomic_json(complete,dict(input_key=key,outputs=[ident(p) for p in products]))
    print(json.dumps(dict(output=str(OUT),accounting=accounting,support=supports,compact=aggregate,elapsed_seconds=summary['elapsed_seconds'],peak_rss_gib=summary['peak_rss_gib']),indent=2))

if __name__=='__main__':
    import sys
    if '--test' in sys.argv:print(json.dumps(battery(),indent=2))
    else:run()
