"""Checkpointed field-location evidence atlas. No axis fitting or new downloads.

The review batch samples parent panoramas with at least one Swiss-covered admitted
view in each declared score band. A randomized spatial ordering/systematic draw
gives equal first-order probability within each panel's parent-panorama frame.
This is not an area sample, independent-site certification, or a final study panel.
The numerical sample is frozen before retrieval, captions or visual inspection.
"""
from pathlib import Path
import argparse, collections, hashlib, html, io, json, math, os, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
DEFAULT_OUT = BASE / 'field_location_atlas_20261001'
MAN = ROOT / 'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/manifest.parquet'
FULL = ROOT / 'graph_pipeline/outputs_v2_vitl/manifest.parquet'
SCORE = Path('/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925/mean.npy')
MASK = ROOT / 'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925'
PANOS = {'google', 'apple', 'mapillary_pano', 'mapillary_pano_ch'}
sys.path.insert(0, str(ROOT / 'graph_pipeline'))

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    return x

def save(out, name, value):
    p = out / name; p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False, default=str)+'\n')
    tmp.replace(p)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def parent_keys(df):
    family=df.source.where(~df.source.isin(['mapillary_pano','mapillary_pano_ch']),'mapillary')
    return family + ':' + df.pano_id.astype(str)

def morton(e,n):
    """32-bit spatial ordering, not geographic cells used as scientific units."""
    xy=[]
    for a in (e,n):
        lo,hi=float(np.min(a)),float(np.max(a))
        xy.append(np.floor((a-lo)/max(hi-lo,1)*65535).astype(np.uint64))
    z=np.zeros(len(e),np.uint64)
    for b in range(16): z|=((xy[0]>>b)&1)<<(2*b); z|=((xy[1]>>b)&1)<<(2*b+1)
    return z

def select(a):
    out=a.out; out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_complete.json').exists():
        old=json.loads((out/'configuration.json').read_text())
        for k in ['seed','pole_count','middle_count']:
            if old[k]!=getattr(a,k):raise ValueError('Use a new output generation for changed '+k)
        if a.axes is not None and sorted(set(a.axes))!=old['axes']:raise ValueError('Use a new output generation for changed axes')
        print('Selection checkpoint retained',flush=True);return
    ranks=pq.read_table(BASE/'direction_atlas_r1024/directions.parquet').to_pandas()
    prev=json.loads((BASE/'campaign_findings_20260927/global_axis_pairs/selection_method.json').read_text())
    axes=sorted(set(a.axes or list(range(1,11))+prev['geographic_axes']))
    cfg=dict(seed=a.seed,axes=axes,pole_count=a.pole_count,middle_count=a.middle_count,
             bands={'low':[0,10],'middle':[25,75],'high':[90,100]},
             band_targets={'low':5,'middle':50,'high':95},
             purpose='Exploratory field-location review batch; counts/bands are adjustable workload/design settings, not scientific boundaries.',
             selection='Equal-probability spatially ordered systematic sample of unique provider-parent panoramas per axis/band; one qualifying view suffices. Independent random start per panel. Overlap is retained.',
             scope='Swiss-covered scored views from Google, Apple and both Mapillary panorama cohorts. Mapillary IDs deduplicated across cohorts. Parent captures are not certified independent geographic sites.',
             axes_scope='First edition: existing synthesis directions, variance-leading first. The complete 1024-axis register is supplied; this does not establish an accepted axis count.',
             view_selection='Within a drawn parent, nearest eligible in-band view to the stored global band target; ties by compact row. Scores refer to frozen masked views, not full panoramas.',
             probability='Per-panel first-order inclusion probability n/N among eligible parent captures. Not an area/resident-exposure sample; geographic ordering does not remove spatial capture-density bias. No independence claim or inferential weights for the combined panel.',
             selection_before='Retrieval, metadata-derived landscape classes, captions and visual review; unavailable images never trigger automatic substitution.',
             manuscript_status='Exploratory nomination only. Access, scene persistence, exterior interpretation and suitability need review and field verification.',
             manifest=str(MAN),scores=str(SCORE),score_contract=json.loads((BASE/'token_scores_r1024/contract.json').read_text()),
             manifest_sha256=sha(MAN),axis_table_sha256=sha(BASE/'direction_atlas_r1024/directions.parquet'))
    if (out/'configuration.json').exists():
        old=json.loads((out/'configuration.json').read_text())
        for k in ['seed','axes','pole_count','middle_count']:
            if old[k]!=cfg[k]:raise ValueError('Use a new output generation for changed '+k)
    save(out,'configuration.json',cfg)
    ranks.to_parquet(out/'all_axis_evidence.parquet',index=False)
    score=np.load(SCORE,mmap_mode='r')
    covered=(np.load(BASE/'external_evidence/biogeo_6/membership.npz')['image_bits']>>np.uint64(63)).astype(bool)
    assert len(covered)==len(score)==pq.ParquetFile(MAN).metadata.num_rows
    framepath=out/'panoramic_view_frame.parquet'
    if not framepath.exists():
        tmp=framepath.with_suffix('.parquet.tmp'); writer=None; total=0; seen=0
        for b in pq.ParquetFile(MAN).iter_batches(batch_size=131072,columns=['global_index','original_global_index','source','pano_id','lv95_easting','lv95_northing']):
            d=b.to_pandas(); seen+=len(d); ids=d.global_index.to_numpy()
            d=d[d.source.isin(PANOS)&covered[ids]&np.isfinite(d.lv95_easting)&np.isfinite(d.lv95_northing)].copy()
            if not len(d):continue
            ids=d.global_index.to_numpy()
            values=np.asarray(score[int(ids.min()):int(ids.max())+1, np.array(axes)-1],dtype=np.float32)[ids-int(ids.min())]
            for j,axis in enumerate(axes):d[f'd{axis}']=values[:,j]
            assert np.isfinite(values).all()
            t=pa.Table.from_pandas(d,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(tmp,t.schema,compression='zstd')
            writer.write_table(t);total+=len(d)
            print(f'Frame: {seen:,} metadata rows; {total:,} covered panorama views',flush=True)
        if writer:writer.close()
        tmp.replace(framepath)
    d=pd.read_parquet(framepath); d['parent_key']=parent_keys(d)
    codes,keys=pd.factorize(d.parent_key,sort=True)
    counts=np.bincount(codes); G=len(keys)
    first=np.full(G,len(d),np.int64);np.minimum.at(first,codes,np.arange(len(d)))
    parents=d.iloc[first][['parent_key','source','pano_id','lv95_easting','lv95_northing']].reset_index(drop=True)
    parents['scored_view_count']=counts
    # Deterministic random coordinate reflection/axis swap changes the ordering, not the units.
    rng=np.random.default_rng(a.seed); e=parents.lv95_easting.to_numpy(); n=parents.lv95_northing.to_numpy()
    ee=e*rng.choice([-1,1]); nn=n*rng.choice([-1,1])
    if rng.integers(2):ee,nn=nn,ee
    order=np.lexsort((np.asarray(keys),morton(ee,nn)))
    panels=[]; selected=[]; sensitivity=[]; ranked=ranks.set_index('direction')
    for axis in axes:
        v=d[f'd{axis}'].to_numpy(); r=ranked.loc[axis]
        for tail in [1,5,10]:
            for role,hit in [('low',v<=r[f'q{tail}']),('high',v>=r[f'q{100-tail}'])]:
                sensitivity.append(dict(direction=axis,role=role,tail_percent=tail,eligible_parent_captures=int(np.unique(codes[hit]).size),qualifying_views=int(hit.sum())))
        for role,hit,targetq,requested in [('low',v<=r.q10,5,a.pole_count),('middle',(v>=r.q25)&(v<=r.q75),50,a.middle_count),('high',v>=r.q90,95,a.pole_count)]:
            eligible=np.zeros(G,bool);eligible[codes[hit]]=True; ordered=order[eligible[order]]; N=len(ordered); k=min(requested,N)
            prng=np.random.default_rng(np.random.SeedSequence([a.seed,axis,{'low':0,'middle':1,'high':2}[role]]))
            u=float(prng.random()); choices=ordered[np.floor((np.arange(k)+u)*N/max(k,1)).astype(int)]
            dist=np.full(G,np.inf,np.float32); np.minimum.at(dist,codes[hit],np.abs(v[hit]-r[f'q{targetq}']))
            nearest=hit & (np.abs(v-r[f'q{targetq}'])==dist[codes])
            anchor=np.full(G,len(d),np.int64);np.minimum.at(anchor,codes[nearest],np.flatnonzero(nearest))
            panel=dict(direction=axis,role=role,eligible_parents=N,qualifying_views=int(hit.sum()),selected=k,first_order_probability=k/N if N else None,random_start=u)
            panels.append(panel)
            for rank,g in enumerate(choices,1):
                row=d.iloc[anchor[g]]
                selected.append(dict(direction=axis,role=role,rank=rank,parent_key=keys[g],compact_global_index=int(row.global_index),original_global_index=int(row.original_global_index),anchor_score=float(v[anchor[g]]),target_score=float(r[f'q{targetq}']),panel_probability=k/N))
        print('Selected direction',axis,flush=True)
    save(out,'selection_before_retrieval.json',selected);save(out,'panels.json',panels);save(out,'band_sensitivity.json',sensitivity)
    wanted={s['parent_key'] for s in selected}; parents=parents[parents.parent_key.isin(wanted)].copy()
    parents['site_id']=['P'+hashlib.sha256(k.encode()).hexdigest()[:12] for k in parents.parent_key]
    parents.to_parquet(out/'candidate_parents.parquet',index=False)
    anchors=pd.DataFrame(selected);anchors.to_parquet(out/'anchor_selections.parquet',index=False)
    save(out,'selection_complete.json',dict(complete=True,frame_views=len(d),unique_parent_frame=G,candidate_parent_captures=len(parents),selection_slots=len(selected),axes=axes,created=time.strftime('%Y-%m-%dT%H:%M:%S'),configuration_sha256=sha(out/'configuration.json'),selection_sha256=sha(out/'selection_before_retrieval.json')))

def evidence(a):
    out=a.out
    if (out/'evidence_complete.json').exists():return
    parents=pd.read_parquet(out/'candidate_parents.parquet');want=set(parents.parent_key)
    cols=['global_index','image_uid','sample_key','image_type','embedding_file','source','pano_id','suffix','capture_date','lat','lon','lv95_easting','lv95_northing','crop_version','fov','fov_variant','license']
    parts=[]
    for b in pq.ParquetFile(FULL).iter_batches(batch_size=131072,columns=cols):
        d=b.to_pandas();d=d[d.source.isin(PANOS)].copy()
        if not len(d):continue
        d['parent_key']=parent_keys(d);d=d[d.parent_key.isin(want)]
        if len(d):parts.append(d)
    views=pd.concat(parts,ignore_index=True).rename(columns={'global_index':'original_global_index'})
    original=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/original_row.npy',mmap_mode='r')
    inverse=np.full(pq.ParquetFile(FULL).metadata.num_rows,-1,np.int64);inverse[original]=np.arange(len(original))
    views['compact_global_index']=inverse[views.original_global_index.to_numpy()]
    bits=np.load(MASK/'primary_bits.npy',mmap_mode='r');views['mask_bits']=[str(int(bits[i])) for i in views.original_global_index]
    views['retained_cells']=[int(b).bit_count() for b in views.mask_bits]
    axes=json.loads((out/'configuration.json').read_text())['axes']; score=np.load(SCORE,mmap_mode='r')
    good=views.compact_global_index>=0
    for axis in axes:
        views[f'd{axis}']=np.nan
        views.loc[good,f'd{axis}']=score[views.loc[good,'compact_global_index'].to_numpy(),axis-1].astype(np.float32)
    views['site_id']=views.parent_key.map(parents.set_index('parent_key').site_id)
    def direction(r):
        m={'0_180':(0,180),'90_270':(90,270),'face0_face2':(0,2),'face1_face3':(1,3)}
        pair=m.get(str(r.suffix));return pair[0 if r.image_type=='img1' else 1] if pair else None
    views['relative_view']= [direction(r) for r in views.itertuples()]
    # Prove full-manifest identities join to the compact score population.
    expected=pd.read_parquet(out/'anchor_selections.parquet')
    for r in expected.itertuples():
        v=views[views.original_global_index==r.original_global_index]
        assert len(v)==1 and v.iloc[0].parent_key==r.parent_key
        assert int(v.iloc[0].compact_global_index)==r.compact_global_index
        assert float(v.iloc[0][f'd{r.direction}'])==r.anchor_score
    for r in views.itertuples():
        uid=hashlib.sha1(f'{r.source}|{r.pano_id}|{r.suffix}|{r.image_type}|crop_version={r.crop_version}|fov={r.fov_variant}'.encode()).hexdigest()
        assert uid==r.image_uid,(r.image_uid,uid)
    views.to_parquet(out/'candidate_views.parquet',index=False)
    # Enrichment follows numerical selection. No categories selected a location.
    import geopandas as gpd
    pts=gpd.GeoDataFrame(parents,geometry=gpd.points_from_xy(parents.lv95_easting,parents.lv95_northing),crs=2056)
    mun=gpd.read_file(ROOT/'geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb',layer='Zersiedlung_2018_Gemeinde')[['name','bfs_nummer','geometry']]
    # The municipal layer carries LV95 plus a vertical CRS; the join is horizontal only.
    mun=mun.set_crs(mun.crs.to_2d(),allow_override=True)
    assert mun.crs.equals(pts.crs)
    pts=gpd.sjoin(pts,mun,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('site_id')
    bio=gpd.read_file('zip://'+str(ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip')+'!N2020_Revision_BiogeoRegion.shp')[['DERegionNa','DEBioBedeu','geometry']]
    pts=gpd.sjoin(pts,bio,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('site_id')
    from scipy.spatial import cKDTree
    xy=pts[['lv95_easting','lv95_northing']].to_numpy();dd,ii=cKDTree(xy).query(xy,k=2)
    pts['nearest_other_candidate_m']=dd[:,1];pts['nearest_other_site_id']=pts.site_id.to_numpy()[ii[:,1]]
    pts.drop(columns='geometry').to_parquet(out/'locations.parquet',index=False)
    # Sequence metadata is available for the national Mapillary panorama cohort.
    seq=pq.read_table(ROOT/'v2_data/pano_ch/pano_ch_worklist.parquet',columns=['id','sequence_id']).to_pandas()
    seq=seq[seq.id.astype(str).isin(set(parents.pano_id.astype(str)))]
    seq.to_parquet(out/'mapillary_sequence_evidence.parquet',index=False)
    save(out,'evidence_complete.json',dict(complete=True,views=len(views),locations=len(parents),unscored_sibling_views=int((~good).sum()),anchor_identity_checks=len(expected),uid_formula_checks=len(views),note='Camera locations, not field-access-approved acquisition positions. Relative directions are not geographic compass bearings. Full source-manifest siblings retained even when excluded from the score population.'))

def extract(a):
    from PIL import Image
    from corpus_tars import open_tar, member_name
    out=a.out;views=pd.read_parquet(out/'candidate_views.parquet')
    for sub in ['images','receipts','archive_metadata','raw','raw_receipts']:(out/sub).mkdir(exist_ok=True)
    def work(item):
        ef, group=item; remaining={member_name(r):r for r in group.itertuples()}; completed=[]
        metas={str(r.sample_key)+'.meta.json' for r in group.itertuples()}
        for name,r in list(remaining.items()):
            rp=out/'receipts'/f'{r.image_uid}.json';dest=out/'images'/f'{r.image_uid}.jpg'
            if rp.exists() and dest.exists():
                rec=json.loads(rp.read_text())
                if rec.get('status')=='extracted' and sha(dest)==rec['sha256']:
                    completed.append(rec);del remaining[name]
        if not remaining:return completed
        try:
            tf,path,status=open_tar(embedding_file=ef,stream=False)
            with tf:
                for m in tf:
                    if m.name in remaining:
                        r=remaining.pop(m.name);data=tf.extractfile(m).read()
                        im=Image.open(io.BytesIO(data));im.load();dest=out/'images'/f'{r.image_uid}.jpg';dest.write_bytes(data)
                        rec=dict(image_uid=r.image_uid,parent_key=r.parent_key,status='extracted',path=str(dest.relative_to(out)),width=im.width,height=im.height,sha256=hashlib.sha256(data).hexdigest(),archive=str(path),archive_identity=status,member=m.name,offset=m.offset_data,original_global_index=int(r.original_global_index),kind='canonical perspective view from parent panorama; not a complete panorama')
                        save(out,'receipts/'+r.image_uid+'.json',rec);completed.append(rec)
                    elif m.name in metas:
                        data=tf.extractfile(m).read();(out/'archive_metadata'/m.name).write_bytes(data);metas.remove(m.name)
                    if not remaining and not metas:break
            for r in remaining.values():
                rec=dict(image_uid=r.image_uid,parent_key=r.parent_key,status='member_missing',archive=str(path),member=member_name(r));save(out,'receipts/'+r.image_uid+'.json',rec);completed.append(rec)
        except Exception as ex:
            for r in remaining.values():
                rec=dict(image_uid=r.image_uid,parent_key=r.parent_key,status='retrieval_failed',error=f'{type(ex).__name__}: {ex}');save(out,'receipts/'+r.image_uid+'.json',rec);completed.append(rec)
        print('Extracted archive',ef,len(completed),'views',flush=True);return completed
    records=[]
    groups=list(views.groupby('embedding_file',sort=True))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(work,g) for g in groups]):records.extend(future.result())
    save(out,'extraction_receipts.json',records)
    save(out,'extraction_complete.json',dict(complete=all(r['status']=='extracted' for r in records),requested=len(views),retrieved=sum(r['status']=='extracted' for r in records),archives=len(groups),failures=[r for r in records if r['status']!='extracted']))
    extract_raw(a)

def extract_raw(a):
    """Recover available local high-resolution Apple originals and full Biel panos.

    Raw provenance is separate from canonical scored pixels. Exact member and
    source-qualified parent are mandatory; multiple legacy archive copies are
    ambiguous and not silently resolved. No network fallback/substitution.
    """
    from PIL import Image
    out=a.out;parents=pd.read_parquet(out/'candidate_parents.parquet'); wanted=set(parents.parent_key)
    records=[];tasks=collections.defaultdict(dict)
    # Legacy Apple raw face identity comes from the original manifest, never a UID cache guess.
    old=ROOT/'graph_pipeline/outputs/manifest.parquet'
    for b in pq.ParquetFile(old).iter_batches(batch_size=131072,columns=['source','pano_id','embedding_file','sample_key','image_type']):
        d=b.to_pandas();d=d[d.source=='apple'].copy()
        if not len(d):continue
        d['parent_key']=parent_keys(d);d=d[d.parent_key.isin(wanted)]
        for r in d.itertuples():tasks[Path(str(r.embedding_file)).name.replace('.pt','.tar')][f'{r.sample_key}.{r.image_type}.jpg']=(r.parent_key,'raw_apple_face')
    roots=[Path(p) for p in ['/media/jubooz/Data_1','/media/jubooz/Data_2','/media/jubooz/Data_2/Shards','/media/jubooz/EXTERNAL_3','/media/jubooz/EXTERNAL_3/Shards','/media/jubooz/DISK_1/shards','/media/jubooz/DISK_1']]
    resolved=[]
    for name, members in tasks.items():
        paths=list({str((r/name).resolve()) for r in roots if (r/name).exists()})
        if len(paths)==1:resolved.append((Path(paths[0]),members))
        else:
            for member,(key,kind) in members.items():records.append(dict(parent_key=key,kind=kind,status='raw_archive_missing' if not paths else 'ambiguous_raw_archive',archive_basename=name,member=member,paths=paths))
    # Completed acquisition manifests contain exact archive/member provenance.
    rawroot=Path('/media/jubooz/Data_1/biel_acquisition_20260930')
    for folder in ['google','panoramax']:
        for mp in sorted((rawroot/folder).glob('*.manifest.json')):
            try: items=json.loads(mp.read_text())
            except Exception:continue
            group={}
            for r in items:
                pid=str(r.get('source_id',r.get('pano_id','')));key=folder+':'+pid
                if key in wanted and str(r.get('member','')).lower().endswith(('.jpg','.jpeg','.png')):
                    group[r['member']]=(key,'stored_equirectangular_panorama')
            if group:resolved.append((mp.with_suffix('').with_suffix('.tar'),group))
    def work(job):
        path, todo=job;rr=[];todo=dict(todo)
        for member,(key,kind) in list(todo.items()):
            uid=hashlib.sha256((str(path)+'|'+member).encode()).hexdigest()[:24];rp=out/'raw_receipts'/f'{uid}.json'
            if rp.exists():
                rec=json.loads(rp.read_text()); dest=out/rec.get('path','missing')
                if rec.get('status')=='extracted' and dest.is_file() and sha(dest)==rec['sha256']:rr.append(rec);del todo[member]
        if not todo:return rr
        try:
            with tarfile.open(path,'r:') as tf:
                for m in tf:
                    if m.name not in todo:continue
                    key,kind=todo.pop(m.name);data=tf.extractfile(m).read();im=Image.open(io.BytesIO(data));im.load()
                    uid=hashlib.sha256((str(path)+'|'+m.name).encode()).hexdigest()[:24]
                    dest=out/'raw'/f'{uid}.jpg';dest.write_bytes(data)
                    rec=dict(parent_key=key,kind=kind,status='extracted',path=str(dest.relative_to(out)),width=im.width,height=im.height,sha256=hashlib.sha256(data).hexdigest(),archive=str(path),member=m.name,offset=m.offset_data,identity='exact legacy-manifest parent/member or exact completed acquisition manifest; raw pixels are not scored canonical pixels')
                    save(out,'raw_receipts/'+uid+'.json',rec);rr.append(rec)
                    if not todo:break
        except Exception as ex:
            for member,(key,kind) in todo.items():rr.append(dict(parent_key=key,kind=kind,status='raw_retrieval_failed',member=member,error=str(ex)))
            return rr
        for member,(key,kind) in todo.items():rr.append(dict(parent_key=key,kind=kind,status='raw_member_missing',member=member))
        print('Raw evidence archive',path.name,len(rr),flush=True);return rr
    with ThreadPoolExecutor(max_workers=max(1,min(a.workers,3))) as pool:
        for f in as_completed([pool.submit(work,j) for j in resolved]):records.extend(f.result())
    save(out,'raw_extraction_receipts.json',records)
    available={r['parent_key'] for r in records if r['status']=='extracted'}
    save(out,'raw_inventory.json',dict(requested_parents=len(parents),parents_with_raw_images=len(available),retrieved_images=sum(r['status']=='extracted' for r in records),full_equirectangular_images=sum(r['status']=='extracted' and r['kind']=='stored_equirectangular_panorama' for r in records),parents_without_recovered_raw=sorted(wanted-available),note='Existing local archives only. Four perspective crops are not a complete spherical panorama. Raw Apple faces are unstitched camera images, not an inferred 360 panorama. Missing raw files do not alter the numerical sample.'))
    inventory=json.loads((out/'raw_inventory.json').read_text())
    inventory['retrieved_files']=inventory.pop('retrieved_images')
    inventory['unique_image_sha256_count']=len({r['sha256'] for r in records if r['status']=='extracted'})
    save(out,'raw_inventory.json',inventory)

def localize(a):
    """Recover token contributions for the already selected anchor views only."""
    out=a.out;(out/'token_evidence').mkdir(exist_ok=True)
    anchors=pd.read_parquet(out/'anchor_selections.parquet');views=pd.read_parquet(out/'candidate_views.parquet').set_index('original_global_index')
    flat=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
    layout=json.loads((flat/'layout.json').read_text())
    ptr=np.load(flat/'indptr.npy',mmap_mode='r');ix=np.memmap(flat/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(flat/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],));norm=np.load(flat/'token_l2.npy',mmap_mode='r')
    V=np.load(BASE/'token_scores_r1024/axes_f32.npy',mmap_mode='r');offset=np.load(BASE/'token_scores_r1024/offset_f32.npy')
    errors=[];records=[]
    for r in anchors.itertuples():
        p=out/'token_evidence'/f'{r.original_global_index}_d{r.direction}.json'
        if p.exists(): rec=json.loads(p.read_text());records.append(rec);errors.append(rec['absolute_score_error']);continue
        row=views.loc[r.original_global_index];bits=int(row.mask_bits);start=r.original_global_index*64
        pp=np.asarray(ptr[start:start+65]);aa=np.asarray(ix[int(pp[0]):int(pp[-1])]).astype(np.int64)
        vv=np.asarray(val[int(pp[0]):int(pp[-1])]).view(np.float16).astype(np.float32);nn=np.asarray(norm[start:start+64],np.float32)
        scores=np.full(64,np.nan,np.float32);terms=collections.defaultdict(float);fires=collections.defaultdict(list);axis=r.direction-1
        for c in range(64):
            if not ((bits>>c)&1) or nn[c]<=0:continue
            lo,hi=int(pp[c]-pp[0]),int(pp[c+1]-pp[0]);ids=aa[lo:hi];w=vv[lo:hi]/nn[c];part=w*np.asarray(V[ids,axis])
            scores[c]=float(part.sum()-offset[axis])
            for atom,x in zip(ids,part):terms[int(atom)]+=float(x);fires[int(atom)].append(c)
        n=int(np.isfinite(scores).sum());mean=float(np.nanmean(scores));error=abs(mean-r.anchor_score)
        tolerance=max(2e-6,abs(float(np.spacing(np.float16(r.anchor_score))))*1.1)
        assert error<=tolerance,(r.original_global_index,r.direction,mean,r.anchor_score,error,tolerance)
        atoms=sorted(terms,key=lambda k:-abs(terms[k]))[:10]
        rec=dict(original_global_index=r.original_global_index,image_uid=row.image_uid,direction=r.direction,cell_scores=scores,nonzero_retained_cells=n,retained_cells=int(row.retained_cells),recomputed_image_score=mean,stored_image_score=r.anchor_score,absolute_score_error=error,centering_offset=float(offset[axis]),top_atoms=[dict(atom=k,signed_mean_contribution=terms[k]/n,cells=fires[k]) for k in atoms],note='Signed atom contributions before subtraction of the axis centering offset; top-ten list is explanatory display only, not the full decomposition.')
        save(out,str(p.relative_to(out)),rec);records.append(rec);errors.append(error)
    save(out,'localization_complete.json',dict(complete=True,anchor_views=len(records),max_absolute_score_error=max(errors),identity='Sparse codes indexed by original row, full atom-coordinate loadings, frozen mask. Every reconstructed anchor mean checked against the stored float16 score.'))

CSS='''*{box-sizing:border-box}body{margin:0;background:#f3f2eb;color:#20372e;font:15px/1.55 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:30px}a{color:#176a62}h1,h2,h3{font-family:Georgia,serif;font-weight:normal;line-height:1.15}h1{font-size:48px;max-width:1000px}h2{font-size:30px}.eyebrow{font-size:11px;letter-spacing:.12em;text-transform:uppercase}.lede{max-width:1040px;font-size:19px}.notice{background:#e5ebdf;padding:18px 22px;border-left:4px solid #667e50;margin:20px 0}.warn{background:#fff1d9;border-color:#bc812c}.stats{display:flex;flex-wrap:wrap;gap:25px;margin:25px 0}.stats b{font-size:29px;display:block}.stats span{font-size:12px}.toolbar{position:sticky;top:0;background:#f3f2ebee;padding:14px 0;display:flex;gap:12px;flex-wrap:wrap;z-index:5}select,input,button{padding:9px;border:1px solid #a9b7a4;background:white;color:#20372e;border-radius:4px}nav{display:flex;gap:15px;flex-wrap:wrap;margin:20px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:18px}.card{background:white;border:1px solid #d9dfd2;padding:16px;border-radius:6px}.card img{width:100%;aspect-ratio:1;object-fit:contain;background:#eee}.card h3{font-size:24px;margin:12px 0}.meta{font-size:12px;color:#536459;overflow-wrap:anywhere}.tag{display:inline-block;padding:3px 7px;background:#e9eee4;margin:2px;font-size:12px;border-radius:3px}.low{color:#176a86}.high{color:#ad3c37}.middle{color:#716846}.views{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.views img{width:100%;background:#e4e8de}.two{display:grid;grid-template-columns:1fr 1fr;gap:22px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:9px;text-align:left;border-bottom:1px solid #d5ddcf}figure{margin:0}figcaption{font-size:12px}.map{width:100%;height:auto;background:#e9eee5;border:1px solid #d4dccd;max-height:610px}details{padding:10px 0}summary{cursor:pointer}pre{white-space:pre-wrap;font-size:12px}.review{padding:15px;background:#e9ede5}.muted{opacity:.7}@media(max-width:800px){main{padding:18px}h1{font-size:34px}.views{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}.toolbar{position:relative}}'''

CSS += """.comparison-wrap{overflow-x:auto}.comparison-board{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;min-width:810px}.comparison-column{min-width:0;background:#e9ede5;border:1px solid #d5ddcf;border-radius:6px}.comparison-column header{padding:14px 16px;border-bottom:1px solid #d5ddcf}.comparison-column h2{margin:0;font-size:27px}.comparison-scroll{height:72vh;min-height:360px;overflow-y:auto;overscroll-behavior-y:contain;scrollbar-gutter:stable;padding:12px}.comparison-scroll:focus-visible{outline:3px solid #176a86;outline-offset:-3px}.comparison-scroll .card{margin-bottom:14px}.card[hidden]{display:none}.comparison-hint{font-size:13px}.comparison-column header p{margin:5px 0;font-size:12px}"""

def comparison_board(cards, axis=None):
    columns=[]
    for role,label,description in [('low','Low','Views in the lower score tail'),('middle','Middle','Middle-scoring views; not yet verified intermediate places'),('high','High','Views in the upper score tail')]:
        matches=[c['html'] for c in cards if any(x['role']==role and (axis is None or x['direction']==axis) for x in c['meta']['assignments'])]
        columns.append(f'<section class="comparison-column" data-band="{role}" aria-labelledby="heading-{role}"><header><h2 id="heading-{role}" class="{role}">{label}</h2><p>{description} · <span class="band-count">{len(matches)}</span> candidates</p></header><div class="comparison-scroll" tabindex="0" role="region" aria-label="{label} candidates, independently scrolling">'+''.join(matches)+'</div></section>')
    return '<p class="comparison-hint">Compare the same axis across all three columns. Each column scrolls independently; on a narrow screen, scroll sideways to see the other columns. Photo-based nominations: neighborhood support has not yet been computed.</p><div class="comparison-wrap"><div class="comparison-board">'+''.join(columns)+'</div></div>'

def page(title,body,script=''):
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+CSS+'</style></head><body><main>'+body+'</main><script>'+script+'</script></body></html>'

def report(a):
    from PIL import Image,ImageDraw
    from s37c_region_crop_select import square518
    out=a.out;localize(a)
    for folder in ['sites','overlays','maps']:(out/folder).mkdir(exist_ok=True)
    loc=pd.read_parquet(out/'locations.parquet');views=pd.read_parquet(out/'candidate_views.parquet');sel=pd.read_parquet(out/'anchor_selections.parquet')
    cfg=json.loads((out/'configuration.json').read_text());summary=json.loads((out/'selection_complete.json').read_text())
    ranks=pd.read_parquet(out/'all_axis_evidence.parquet').set_index('direction')
    recs={r['image_uid']:r for r in json.loads((out/'extraction_receipts.json').read_text())}
    raw=json.loads((out/'raw_extraction_receipts.json').read_text()) if (out/'raw_extraction_receipts.json').exists() else []
    raw_by=collections.defaultdict(list)
    raw_seen=set()
    for r in raw:
        if r['status']=='extracted' and (r['parent_key'],r['sha256']) not in raw_seen:
            raw_by[r['parent_key']].append(r);raw_seen.add((r['parent_key'],r['sha256']))
    concepts=json.loads((BASE/'campaign_findings_20260927/global_axis_pairs/examples/concept_evidence.json').read_text())
    byconcept=collections.defaultdict(list)
    for c in concepts:byconcept[c['object']].append(c['wording'])
    seq=pd.read_parquet(out/'mapillary_sequence_evidence.parquet');seqmap=dict(zip(seq.id.astype(str),seq.sequence_id))
    notespath=out/'initial_visual_notes.json'
    notes_by=collections.defaultdict(list)
    if notespath.exists():
        for item in json.loads(notespath.read_text())['notes']:notes_by[item['parent_key']].append(item['note'])
    e=lambda x:html.escape(str(x if x is not None and not (isinstance(x,float) and math.isnan(x)) else 'unknown'))
    def date(s):
        if str(s).isdigit() and len(str(s))>=12:return pd.to_datetime(int(s),unit='ms',utc=True).strftime('%Y-%m-%d')
        return str(s).split('T')[0]
    def photo(r,prefix=''):
        return f'<a href="{prefix}images/{e(r.image_uid)}.jpg"><img loading="lazy" src="{prefix}images/{e(r.image_uid)}.jpg" alt="Recorded {e(r.source)} panorama view {e(r.relative_view)}"></a>' if recs.get(r.image_uid,{}).get('status')=='extracted' else '<p class="notice warn">Exact view unavailable; no substitute.</p>'
    features=[];cards=[];siteinfo=[]
    for rr in loc.itertuples():
        vv=views[views.parent_key==rr.parent_key].sort_values(['relative_view','source']);ss=sel[sel.parent_key==rr.parent_key];v0=vv.iloc[0]
        assignments=[dict(direction=int(s.direction),role=s.role,rank=int(s.rank),score=float(s.anchor_score),anchor_original=int(s.original_global_index)) for s in ss.itertuples()]
        dates=sorted({date(x) for x in vv.capture_date});roles=' '.join(f'd{s.direction}-{s.role}' for s in ss.itertuples())
        assignment_html=' '.join(f'<a class="tag {s.role}" href="../axis_d{s.direction:03d}.html">d{s.direction} · {s.role} · {s.anchor_score:+.4f}</a>' for s in ss.itertuples())
        source=str(v0.source);lat=float(v0.lat);lon=float(v0.lon)
        rawviews=raw_by[rr.parent_key];rawnote=f'{len(rawviews)} original archive images also recovered' if rawviews else 'No full-resolution original recovered from the indexed local archives; canonical views available below.'
        table=''; token_sections=[]
        for s in ss.itertuples():
            vals=vv[f'd{s.direction}'].dropna().to_numpy();low=float(ranks.loc[s.direction,'q10']);high=float(ranks.loc[s.direction,'q90'])
            table+=f'<tr><td>d{s.direction}</td><td>{s.role}</td><td>{s.anchor_score:+.4f}</td><td>{vals.min():+.4f} … {vals.max():+.4f}</td><td>{int((vals<=low).sum())} low / {int((vals>=high).sum())} high of {len(vals)}</td></tr>'
            evidence=json.loads((out/'token_evidence'/f'{s.original_global_index}_d{s.direction}.json').read_text())
            vr=vv[vv.original_global_index==s.original_global_index].iloc[0]
            ip=out/'images'/f'{vr.image_uid}.jpg';op=out/'overlays'/f'{vr.image_uid}_d{s.direction}.jpg'
            if ip.exists():
                cs=np.array([np.nan if x is None else x for x in evidence['cell_scores']]);lim=max(float(np.nanmax(np.abs(cs))),1e-6)
                with Image.open(ip) as im:im=square518(im.convert('RGB')).convert('RGBA')
                layer=Image.new('RGBA',im.size);draw=ImageDraw.Draw(layer)
                for cell,z in enumerate(cs):
                    row,col=divmod(cell,8);box=(round(col*518/8),round(row*518/8),round((col+1)*518/8),round((row+1)*518/8))
                    if np.isfinite(z):color=(195,55,32,int(30+140*abs(z)/lim)) if z>=0 else (25,100,160,int(30+140*abs(z)/lim));draw.rectangle(box,fill=color,outline=(255,255,255,70))
                    else:
                        draw.rectangle(box,fill=(20,25,20,195))
                        for k in range(0,60,15):draw.line((box[0],box[1]+k,box[0]+k,box[1]),fill=(200,200,190,180),width=2)
                Image.alpha_composite(im,layer).convert('RGB').save(op,quality=90)
            atoms='; '.join(f'a{x["atom"]}: {x["signed_mean_contribution"]:+.4f}' for x in evidence['top_atoms'])
            token_sections.append(f'<section><h3>d{s.direction}: the exact view that nominated this location</h3><div class="two"><figure>{photo(SimpleNamespace(**vr.to_dict()),"../")}<figcaption>Original canonical scored view</figcaption></figure><figure><img style="width:100%" loading="lazy" src="../overlays/{e(vr.image_uid)}_d{s.direction}.jpg"><figcaption>Retained token scores: blue negative / red positive; hatched cells excluded. Contrast scale is local to this photograph, not comparable colour intensity between sites.</figcaption></figure></div><p class="meta">Stored score {s.anchor_score:+.6f}; reconstructed {evidence["recomputed_image_score"]:+.6f}. Leading signed atom contributions before centering: {e(atoms)}. <a href="../token_evidence/{s.original_global_index}_d{s.direction}.json">Full token evidence</a>.</p></section>')
        viewhtml=''.join(f'<figure>{photo(r,"../")}<figcaption>{"Apple camera face" if r.source=="apple" else "Relative yaw"} {e(r.relative_view)}{"°" if r.source!="apple" else ""} · FOV {r.fov:g}° · retained {r.retained_cells}/64<br>{"Excluded from scored population" if r.compact_global_index<0 else "Scores available"}</figcaption></figure>' for r in vv.itertuples())
        rawhtml=''.join(f'<figure><a href="../{e(r["path"])}"><img loading="lazy" style="width:100%;max-height:340px;object-fit:contain" src="../{e(r["path"])}"></a><figcaption>{e(r["kind"])} · {r["width"]} × {r["height"]}; original pixels, not the scored crop.</figcaption></figure>' for r in rawviews)
        meta=dict(site_id=rr.site_id,parent_key=rr.parent_key,municipality=rr.name,biogeoregion=rr.DERegionNa,biogeographic_subregion=rr.DEBioBedeu,source=source,dates=dates,lat=lat,lon=lon,easting=float(rr.lv95_easting),northing=float(rr.lv95_northing),assignments=assignments,canonical_views=len(vv),retrieved_views=sum(recs.get(u,{}).get('status')=='extracted' for u in vv.image_uid),raw_images=len(rawviews),sequence_id=seqmap.get(str(rr.pano_id)),nearest_other_candidate_m=float(rr.nearest_other_candidate_m),nearest_other_site_id=rr.nearest_other_site_id,field_access='not_checked',acquisition_position='historical camera position; relocation and feasibility require field verification',scene_persistence='not_reviewed',review_status='unreviewed',imagery_scope='recorded panorama-derived views; not assumed complete spherical coverage')
        meta['initial_visual_flags']=notes_by[rr.parent_key]
        siteinfo.append(meta);features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[lon,lat]),properties=meta))
        osmlink=f'https://www.openstreetmap.org/?mlat={lat:.7f}&mlon={lon:.7f}#map=18/{lat:.7f}/{lon:.7f}'
        body=f'<nav><a href="../axis_d{int(ss.iloc[0].direction):03d}.html">← Compare low / middle / high for d{int(ss.iloc[0].direction)}</a><a href="../index.html">All axes</a></nav><p class="eyebrow">Field candidate · {e(rr.site_id)}</p><h1>{e(rr.name)}</h1><p>{assignment_html}</p><p class="lede">{e(rr.DERegionNa)} · {e(rr.DEBioBedeu)}<br>{e(source)} · {e(", ".join(dates))}</p><div class="notice warn">Candidate for reconnaissance, not a certified field site. Access and a suitable panorama/audio/LiDAR recording position have not been checked. These are historical camera coordinates; a move from the road to a footpath may change the scene.</div><p><b>LV95:</b> {rr.lv95_easting:.2f}, {rr.lv95_northing:.2f} · <b>WGS84:</b> {lat:.7f}, {lon:.7f} · <a href="{osmlink}">Open location map</a></p><p class="meta">Parent {e(rr.parent_key)} · sequence {e(meta["sequence_id"])} · nearest other nominated camera {rr.nearest_other_candidate_m:.1f} m (<a href="{e(rr.nearest_other_site_id)}.html">{e(rr.nearest_other_site_id)}</a>). Geographic separation does not certify independence.</p><h2>Recorded views around the location</h2><p>All linked corpus views are retained, including analysis-excluded views. Relative yaw is the source projection convention, not a compass bearing. Four views do not establish full spherical coverage; Apple views have substantial angular gaps.</p><div class="views">{viewhtml}</div><table><tr><th>Axis</th><th>Nomination</th><th>Anchor score</th><th>Range across scored views</th><th>Directional contrast</th></tr>{table}</table>{"".join(token_sections)}<details><summary>Original archive imagery: {e(rawnote)}</summary><div class="two">{rawhtml}</div></details><div class="review"><label>Local review disposition <select id="review"><option value="unreviewed">Unreviewed</option><option value="reconnaissance">Worth field reconnaissance</option><option value="uncertain">Uncertain / more evidence needed</option><option value="reject">Reject with reason</option></select></label><br><textarea id="notes" style="width:100%;min-height:100px" placeholder="Visible evidence, access, proposed position, transient features, or rejection reason"></textarea><p class="meta">Saved in this browser only. Export all reviews from the atlas before changing browser or computer.</p></div><details><summary>Machine-readable site evidence</summary><pre>{e(json.dumps(clean(meta),indent=2,ensure_ascii=False))}</pre></details>'
        script=f'''const key="field-location-review-20261001-{rr.site_id}";const r=document.getElementById('review'),n=document.getElementById('notes');try{{const v=JSON.parse(localStorage.getItem(key)||'{{}}');r.value=v.status||'unreviewed';n.value=v.notes||''}}catch(e){{}};function save(){{localStorage.setItem(key,JSON.stringify({{site_id:'{rr.site_id}',status:r.value,notes:n.value,updated:new Date().toISOString()}}))}}r.onchange=save;n.oninput=save;'''
        if notes_by[rr.parent_key]:body='<div class="notice warn"><b>Anchor-image review flags</b><p>'+e(' '.join(notes_by[rr.parent_key]))+'</p><small>Selection retained; these notes do not certify the other candidates.</small></div>'+body
        neighborhood_fragment=out/'neighborhood_fragments'/f'{rr.site_id}.html'
        if neighborhood_fragment.exists():body+=neighborhood_fragment.read_text()
        (out/'sites'/f'{rr.site_id}.html').write_text(page(str(rr.name)+' — field candidate',body,script))
        ar=ss.iloc[0];anchor=vv[vv.original_global_index==ar.original_global_index].iloc[0]
        tags=' '.join(f'<span class="tag {s.role}">d{s.direction} · {s.role}</span>' for s in ss.itertuples())
        if notes_by[rr.parent_key]:tags+='<span class="tag" style="background:#ffe1ae">Visual concern flagged</span>'
        cards.append(dict(meta=meta,html=f'<article class="card" data-site="{rr.site_id}" data-assign="{e(roles)}" data-search="{e(str(rr.name)+" "+str(rr.DERegionNa)+" "+source)}"><a href="sites/{rr.site_id}.html"><img loading="lazy" src="images/{e(anchor.image_uid)}.jpg" alt="Anchor view at {e(rr.name)}"><h3>{e(rr.name)}</h3></a>{tags}<p class="meta">{e(rr.DERegionNa)} · {e(source)} · {e(", ".join(dates))}<br>{len(vv)} recorded directions · {len(rawviews)} raw originals<br>LV95 {rr.lv95_easting:.0f}, {rr.lv95_northing:.0f}</p></article>'))
    save(out,'locations.json',siteinfo);save(out,'locations.geojson',dict(type='FeatureCollection',features=features))
    # Waypoints only: historical camera positions, not approved access or route instructions.
    import xml.etree.ElementTree as ET
    root=ET.Element('gpx',version='1.1',creator='Swiss Landscape Signatures field candidates',xmlns='http://www.topografix.com/GPX/1/1')
    for m in siteinfo:
        w=ET.SubElement(root,'wpt',lat=str(m['lat']),lon=str(m['lon']));ET.SubElement(w,'name').text=m['site_id']+' '+str(m['municipality']);ET.SubElement(w,'desc').text='Historical camera point; access unverified. '+str(m['assignments'])
    ET.ElementTree(root).write(out/'field_candidates.gpx',encoding='utf-8',xml_declaration=True)
    # Offline clickable geographic map, in LV95; simplified outlines affect display only.
    import geopandas as gpd
    bio=gpd.read_file('zip://'+str(ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip')+'!N2020_Revision_BiogeoRegion.shp')
    xmin,ymin,xmax,ymax=bio.total_bounds;W=1100;H=650;scale=min((W-35)/(xmax-xmin),(H-35)/(ymax-ymin))
    def xy(x,y):return 18+(x-xmin)*scale,H-18-(y-ymin)*scale
    paths=[];colors=['#d5cfad','#dfdbb9','#bad0bd','#cdbfcd','#c0cedc','#ddc5af']
    for j,g in enumerate(bio.geometry.simplify(150)):
        for poly in (g.geoms if g.geom_type=='MultiPolygon' else [g]):
            lines=[]
            for ring in [poly.exterior,*poly.interiors]:
                coords=[xy(c[0],c[1]) for c in ring.coords];lines.append('M'+' L'.join(f'{x:.1f},{y:.1f}' for x,y in coords)+' Z')
            paths.append(f'<path d="{" ".join(lines)}" fill="{colors[j%len(colors)]}" stroke="#fff" stroke-width=".5" fill-rule="evenodd"/>')
    def map_svg(sub):
        dots=[]
        for m in sub:
            x,y=xy(m['easting'],m['northing']);role=m['assignments'][0]['role'];color={'low':'#176a86','high':'#ad3c37','middle':'#756744'}[role]
            dots.append(f'<a href="sites/{m["site_id"]}.html"><circle class="site-dot" data-site="{m["site_id"]}" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="white" stroke-width=".8"><title>{e(m["municipality"])} · {e(m["assignments"])}</title></circle></a>')
        return f'<svg class="map" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" aria-label="Candidate camera locations over Swiss biogeographic regions">'+''.join(paths+dots)+'</svg>'
    controls='<div class="toolbar"><label>Compare axis <select id="axis">'+''.join(f'<option value="{d}">Direction {d}</option>' for d in cfg['axes'])+'</select></label><input id="search" aria-label="Filter candidates" placeholder="Municipality, region or source"><button id="export">Export local reviews</button><span id="count" aria-live="polite"></span></div>'
    filtering='''const cards=[...document.querySelectorAll('.card')],axis=document.getElementById('axis'),search=document.getElementById('search');function filter(){let n=0;const visible=new Set();for(const c of cards){const band=c.closest('.comparison-column').dataset.band;const ok=c.dataset.assign.split(' ').includes('d'+axis.value+'-'+band)&&c.dataset.search.toLowerCase().includes(search.value.toLowerCase());c.hidden=!ok;if(ok){n++;visible.add(c.dataset.site)}}for(const dot of document.querySelectorAll('.site-dot'))dot.parentElement.style.display=visible.has(dot.dataset.site)?'':'none';for(const col of document.querySelectorAll('.comparison-column'))col.querySelector('.band-count').textContent=col.querySelectorAll('.card:not([hidden])').length;document.getElementById('count').textContent=n+' candidates'}axis.onchange=()=>{filter();for(const col of document.querySelectorAll('.comparison-scroll'))col.scrollTop=0};search.oninput=filter;filter();document.getElementById('export').onclick=()=>{const rows=[];for(let i=0;i<localStorage.length;i++){const k=localStorage.key(i);if(k.startsWith('field-location-review-20261001-'))rows.push(JSON.parse(localStorage.getItem(k)))}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)],{type:'application/json'}));a.download='field_location_reviews.json';a.click()};'''
    axislinks=''.join(f'<a href="axis_d{d:03d}.html">d{d}</a>' for d in cfg['axes'])
    body=f'<a href="../campaign_findings_20260927/index.html">← Research synthesis</a><p class="eyebrow">Analytical field nominations · 1 October 2026</p><h1>Where to recapture the landscape contrasts.</h1><p class="lede">Locations selected from the frozen global axes, with the panoramic evidence needed to plan new high-resolution imagery, audio and LiDAR acquisition.</p><div class="stats"><span><b>{summary["candidate_parent_captures"]}</b>parent panorama candidates</span><span><b>{len(cfg["axes"])}</b>review directions</span><span><b>{len(views):,}</b>linked perspective views</span><span><b>{summary["unique_parent_frame"]:,}</b>parent panoramas in the sampling frame</span></div><div class="notice">The sample was fixed before image retrieval and visual review. Each direction has {cfg["pole_count"]} low, {cfg["middle_count"]} middle and {cfg["pole_count"]} high candidates, drawn from a spatially ordered panorama frame. These are review-capacity settings, not the final study sample or natural landscape boundaries. <a href="method.html">Read the complete selection method and limitations</a>.</div><div class="notice warn">Historical camera positions require access and viewpoint checks. An extreme recorded view does not make the whole panorama extreme. Four perspective views are not a complete spherical panorama; missing directions and excluded views remain explicit. All sites are initially unreviewed.</div><nav>{axislinks}</nav><nav><a href="locations.geojson">GeoJSON locations</a><a href="field_candidates.gpx">GPX camera waypoints</a><a href="locations.json">Location evidence JSON</a><a href="anchor_selections.parquet">Exact selections</a><a href="all_axis_evidence.parquet">All 1,024 axis measurements</a></nav>{controls}<details><summary>Map of the currently displayed candidates</summary>{map_svg(siteinfo)}<p class="meta">Blue: low anchor · red: high · ochre: middle. Click a point or photograph. Background: biogeographic context joined after selection. Outlines simplified for display only.</p></details>'+comparison_board(cards)
    (out/'index.html').write_text(page('Field locations from global visual axes',body,filtering))
    for axis in cfg['axes']:
        chosen=[c for c in cards if any(x['direction']==axis for x in c['meta']['assignments'])];r=ranks.loc[axis]
        fraction=float(r.cumulative_fraction-(ranks.loc[axis-1,'cumulative_fraction'] if axis>1 else 0))
        terms=[]
        for sign,label in [('-','Low'),('+','High')]:terms.append(f'<div><b>{label} pole: measured corpus associations</b><p>'+''.join(f'<span class="tag">{e(w)}</span>' for w in byconcept[f'd{axis}{sign}'][:8])+f'</p><a href="../concept_atlas/objects/d{axis}{sign}.html">Original concept evidence</a></div>')
        b=f'<a href="index.html">← All field candidates</a><p class="eyebrow">Global direction {axis}</p><h1>Direction {axis}: locations across the contrast</h1><div class="stats"><span><b>{fraction:.2%}</b>retained-token variance</span><span><b>{r.split_half_matched_cos:.3f}</b>spatial split matched cosine</span><span><b>{r.morans_i_5km:.3f}</b>Moran I at 5 km</span></div><div class="two">'+''.join(terms)+'</div><p class="meta">These phrases characterize the existing axis pole corpus; they are not captions of these selected locations or certified names.</p>'+'<details><summary>Map of this axis’s candidates</summary>'+map_svg([c['meta'] for c in chosen])+'</details>'
        b+=comparison_board(chosen,axis)
        (out/f'axis_d{axis:03d}.html').write_text(page(f'Direction {axis} field candidates',b))
    method=f'<a href="index.html">← Atlas</a><h1>Selection, identity and limits</h1><p>This is a reproducible candidate-location review release. It is not a preregistered final human-study sample.</p><ol><li>Scan all scored metadata, retain Swiss-covered views from the four declared panorama cohorts, and normalize Mapillary parent IDs across its two cohorts.</li><li>For each review axis and band, admit a parent if at least one recorded view falls in the declared global image-score range. The distribution is the existing global view distribution, not a recalculated panorama distribution.</li><li>Order the unique eligible parents by a seeded reflected/swapped Morton spatial ordering. Draw systematically at equally spaced ranks with an independent uniform random start per panel. Every parent has n/N first-order probability in that panel. The curve orders points; it does not define geographic regions or a minimum site spacing. Repeated sites across panels are permitted.</li><li>Within each selected parent, identify the in-band view nearest the declared q5/q50/q95 target. This chooses the explanatory anchor only, after the parent draw. Retrieve all sibling views from the full manifest, including score-excluded siblings.</li><li>Verify canonical archive identity, exact member names, image UIDs, original-to-compact joins and sparse-token reconstruction of each anchor score. Preserve unavailable imagery without replacing a site.</li><li>Join municipality/biogeographic context after selection. Preserve image provenance, raw-file limitations and unreviewed field feasibility. New field captures must be scored independently.</li></ol><div class="notice warn">The frame is corpus-supported panorama captures, not equal land area or population exposure. It covers the declared panorama-source cohorts, not every possible native-source panoramic photograph. Spatial ordering improves geographic spread but does not remove capture-density bias or certify independent sites. No matched causal pairs have been constructed. Captions did not select locations. Access, scene persistence and interpretation are not automatically certified.</div><h2>Configuration</h2><pre>{e(json.dumps(cfg,indent=2,ensure_ascii=False))}</pre><h2>Audit files</h2><nav>'+''.join(f'<a href="{f}">{f}</a>' for f in ['selection_before_retrieval.json','selection_complete.json','panels.json','band_sensitivity.json','evidence_complete.json','extraction_complete.json','raw_inventory.json','localization_complete.json'])+'</nav>'
    (out/'method.html').write_text(page('Field candidate selection method',method))
    save(out,'report_complete.json',dict(complete=True,site_pages=len(siteinfo),axis_pages=len(cfg['axes']),canonical_views_retrieved=sum(r['status']=='extracted' for r in recs.values()),raw_images_retrieved=sum(r['status']=='extracted' for r in raw),selection_sha256=sha(out/'selection_before_retrieval.json'),unique_exact_coordinates=len({(m['easting'],m['northing']) for m in siteinfo}),status='reviewable candidates; field access and photographic interpretation not certified'))
    import re
    synthesis=BASE/'campaign_findings_20260927/index.html'
    if synthesis.exists():
        s=synthesis.read_text();s=re.sub(r'<aside id="field-location-atlas-link">.*?</aside>','',s,flags=re.S)
        link=os.path.relpath(out/'index.html',synthesis.parent)
        note=f'<aside id="field-location-atlas-link"><p><a href="{link}"><b>Field-location evidence atlas →</b></a> {len(siteinfo)} candidate camera locations across {len(cfg["axes"])} global directions, with surrounding views and token evidence for planning new panorama, audio and LiDAR acquisition. Candidates require field verification.</p></aside>'
        synthesis.write_text(s.replace('<main>','<main>'+note,1))
    save(out,'driver_provenance.json',dict(path=str(Path(__file__).resolve()),sha256=sha(__file__),command='conda run -n baukultur_vpr python scripts/one_off/field_location_atlas_20261001.py --stage all',resume='Existing receipts retained; changed selection settings require a new --out directory. Heavy runs enter scripts/one_off/_gated_run.sh.'))
    if (out/'neighborhood_complete.json').exists():
        for path in [out/'index.html', *out.glob('axis_d*.html')]:
            path.write_text(path.read_text().replace('Photo-based nominations: neighborhood support has not yet been computed.', 'Photo-based nominations: open each location for measured neighborhood support across five spatial scales. Rankings remain unchanged; capture independence is not established.'))
    final=json.loads((out/'report_complete.json').read_text())
    final['raw_files_retrieved']=final.pop('raw_images_retrieved')
    final['unique_raw_images']=len({r['sha256'] for r in raw if r['status']=='extracted'})
    save(out,'report_complete.json',final)
    print('Report complete',out/'index.html',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--stage',choices=['select','evidence','extract','report','all'],default='all')
    p.add_argument('--axes',type=int,nargs='+');p.add_argument('--seed',type=int,default=20261001)
    p.add_argument('--pole-count',type=int,default=12);p.add_argument('--middle-count',type=int,default=6)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    for name,fn in [('select',select),('evidence',evidence),('extract',extract),('report',report)]:
        if a.stage in (name,'all'):fn(a)

if __name__=='__main__':main()
