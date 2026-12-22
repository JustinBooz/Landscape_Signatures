#!/usr/bin/env python3
"""Portable photographic review; explicit provenance and image-budget export."""
import argparse,concurrent.futures as cf,io,json,math,shutil,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off'),str(ROOT/'scripts/archive_ingestion')]
from build_study_model_options_20261009 import dump,sha
OUT=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
WEB=OUT/'review';RELEASE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
SOURCE=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1'

def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v

def photos():
    import corpus_tars
    from extract_vitl_patch_stream import _decode
    WEB.mkdir(exist_ok=True);(WEB/'images').mkdir(exist_ok=True)
    opts=pd.read_parquet(OUT/'review_options.parquet' if (OUT/'review_options.parquet').exists() else OUT/'coverage_options.parquet');ids=sorted(set(opts.capture_id))
    rows=pq.read_table(RELEASE/'rows.parquet',filters=[('capture_id','in',ids),('row_role','=',0)]).to_pandas()
    man=pq.read_table(ROOT/'graph_pipeline/outputs_v2_vitl/manifest.parquet',filters=[('global_index','in',rows.global_index.tolist())]).to_pandas()
    rows=rows.merge(man,on='global_index',validate='one_to_one',suffixes=('','_manifest'));assert set(rows.capture_id)==set(ids)
    rows.to_parquet(OUT/'option_frames.parquet',index=False);records=[]
    def retrieve(item):
        embedding,q=item;found=[]
        wanted={corpus_tars.member_name(r):r for r in q.itertuples()};todo={}
        for member,r in wanted.items():
            receipt=WEB/'images'/f'{r.global_index}.json';dest=receipt.with_suffix('.png')
            if receipt.exists():
                rec=json.loads(receipt.read_text());assert sha(dest)==rec['png_sha256'];found.append(rec)
            else:todo[member]=r
        if not todo:return found
        archive,path,status=corpus_tars.open_tar(embedding_file=embedding,stream=True)
        # _Stream slices its remaining bytes at each header/member boundary.
        # A bounded read buffer avoids repeated multi-megabyte Python copies;
        # the canonical resolver, tar order and extracted member bytes are unchanged.
        archive.fileobj.bufsize=256*1024
        with archive:
            for member in archive:
                r=todo.pop(member.name,None)
                if r is None:continue
                raw=archive.extractfile(member).read();_,arr=_decode((int(r.global_index),raw));assert arr is not None
                dest=WEB/'images'/f'{r.global_index}.png';Image.fromarray(arr.transpose(1,2,0)).save(dest)
                rec=dict(global_index=int(r.global_index),image_uid=r.image_uid,tar_path=path,tar_status=status,member=member.name,source_member_sha256=__import__('hashlib').sha256(raw).hexdigest(),png_sha256=sha(dest),pixel_sha256=__import__('hashlib').sha256(arr.tobytes()).hexdigest(),transform='exact producer decode geometry; lossless PNG preview')
                dump(dest.with_suffix('.json'),rec);found.append(rec)
                if not todo:break
        if todo:raise ValueError('Missing exact canonical tar members')
        return found
    # Different archive groups own disjoint global indices and output files.
    # Existing source-bound receipts resume exactly the sequential implementation.
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(retrieve,item) for item in rows.groupby('embedding_file')]
        for no,future in enumerate(cf.as_completed(futures)):
            records.extend(future.result())
            print(json.dumps(dict(stage='photos',archives_complete=no+1,frames=len(records),workers=4)),flush=True)
    assert len(records)==len(rows)
    dump(OUT/'single_photo_receipt.json',dict(frames=len(rows),capture_locations=len(ids),complete=True,canonical_resolver=True,images=records))

def scalar_metadata(rec):
    known=rec.get('building_known_period_record_area_share_estimate')
    pre=sum(rec.get(f'building_period_{p}_record_area_share_estimate',np.nan) for p in [8011,8012])
    post=sum(rec.get(f'building_period_{p}_record_area_share_estimate',np.nan) for p in range(8014,8024))
    return clean(dict(roads=rec.get('road_source_group_union_length_m_per_ha_estimate'),paths=rec.get('path_source_group_union_length_m_per_ha_estimate'),elevation=rec.get('terrain_elevation_mean_m'),sealed=rec.get('sealed_point_fraction'),agriculture=rec.get('landuse_agriculture_point_fraction'),settlement=rec.get('landuse_settlement_point_fraction'),period_entropy=rec.get('building_known_period_record_area_entropy_estimate'),built=rec.get('building_union_cover_fraction_estimate'),built_lower=rec.get('building_union_cover_fraction_lower'),built_upper=rec.get('building_union_cover_fraction_upper'),known_period=known,pre1946_known=pre/known if known and known>0 else None,post1960_known=post/known if known and known>0 else None,mean_footprint=rec.get('building_full_record_area_mean_m2_centre_allocation'),ndvi=rec.get('ndvi_mean'),forest=rec.get('forest_cover_fraction_estimate'),water=rec.get('water_cover_fraction_estimate'),land_entropy=rec.get('landuse_AS72_entropy'),population=rec.get('population_BBTOT_reported_density_per_ha_cell_centre_estimate'),terrain_relief_lower=rec.get('terrain_relief_p95_p05_lower_m'),terrain_relief_upper=rec.get('terrain_relief_p95_p05_upper_m'),land_support=rec.get('landuse_point_support_fraction'),ndvi_support=rec.get('ndvi_valid_area_fraction_pixel_centre_estimate')))

def package():
    WEB.mkdir(exist_ok=True);(WEB/'images').mkdir(exist_ok=True)
    config=json.loads((ROOT/'config/human_study_options_20261009.json').read_text());data=dict(single=[],temporal=[],budget=dict(single=12,pairs=3,images=18,locations=15),model=json.loads((RELEASE/'release/freeze.json').read_text())['primary'],single_complete=False,temporal_complete=False)
    if (OUT/'single_photo_receipt.json').exists():
        options=pd.read_parquet(OUT/'review_options.parquet' if (OUT/'review_options.parquet').exists() else OUT/'coverage_options.parquet');frames=pd.read_parquet(OUT/'option_frames.parquet');canonical=pd.read_parquet(OUT/'option_canonical_metadata.parquet').set_index('capture_id')
        env={r:pd.read_parquet(OUT/f'option_metadata_r{r}.parquet').set_index('capture_id') for r in [512,1024,2048]}
        viewdiag=json.loads((OUT/'option_view_diagnostics.json').read_text());profiles={}
        if (OUT/'option_profile_diagnostics.json').exists():profiles=json.loads((OUT/'option_profile_diagnostics.json').read_text())
        for cid,q in options.groupby('capture_id'):
            rr=canonical.loc[cid];ff=frames[frames.capture_id==cid].sort_values('global_index');views=[]
            for row in ff.to_dict('records'):
                support=int(row['n_usable']);views.append(dict(id=str(row['global_index']),image=f'images/{row["global_index"]}.png',source=row['source'],date=str(row.get('capture_date','')),view=str(row.get('suffix',row.get('image_type',''))),fov=row.get('fov'),retained=support,bits=str(row['usable_bits']),scored=str(row['global_index']) in viewdiag,model_diagnostics=viewdiag.get(str(row['global_index'])),tar_status=json.loads((WEB/'images'/f'{row["global_index"]}.json').read_text())['tar_status']))
            data['single'].append(clean(dict(id=str(cid),group=int(q.coverage_group.iloc[0]),rank=int(q.option_number.min()),reasons=sorted(set(q.reason)),comparisons=[dict(reason=x['reason'],value=x.get('comparison_value'),threshold=x.get('comparison_threshold'),eligible_captures=x.get('comparison_eligible_captures')) for x in q.to_dict('records') if pd.notna(x.get('comparison_value'))],municipality=rr.get('municipality_name_2025'),canton=rr.get('canton_2025'),e=rr.capture_e,n=rr.capture_n,distance=float(q.distance_to_prototype.min()),views=views,metadata={str(r):scalar_metadata(table.loc[cid].to_dict()) for r,table in env.items()},profile=profiles.get(str(cid)))))
        data['single_complete']=True;data['single_metrics']=json.loads((OUT/'coverage/OPTIONS.json').read_text())
    tp=OUT/'temporal_places'
    if (tp/'review_photos.json').exists() and json.loads((tp/'review_photos.json').read_text())['complete']:
        panorama_summary=json.loads((tp/'PANORAMAS_COMPLETE.json').read_text());assert panorama_summary['complete']
        panorama_root=Path(json.loads((OUT/'temporal/PANORAMA_LOCATION.json').read_text())['path'])
        options=pd.read_parquet(tp/'review_options.parquet');pairs=pd.read_parquet(tp/'review_pairs.parquet');panos=pd.read_parquet(OUT/'temporal/endpoints.parquet').set_index('endpoint_id');buildings=pd.read_parquet(SOURCE/'buildings.parquet').set_index('EGID')
        def endpoint(eid):
            r=panos.loc[eid];rec=json.loads((OUT/'temporal/receipts'/f'{r.asset_key}.json').read_text());imgs=[]
            for f in rec['faces']:
                src=OUT/'temporal'/f['crop'];assert sha(src)==f['crop_sha256'];dest=WEB/'images'/src.name
                if not dest.exists():shutil.copyfile(src,dest)
                assert sha(dest)==f['crop_sha256'];imgs.append(dict(image='images/'+dest.name,face=f['face'],fov=f['fov_deg']))
            pr=json.loads((panorama_root/f'{r.asset_key}.json').read_text());assert pr['endpoint_id']==eid
            src=Path(pr['image']);assert sha(src)==pr['image_sha256'];dest=WEB/'images'/f'pano_{r.asset_key}.jpg'
            if not dest.exists() or sha(dest)!=pr['image_sha256']:shutil.copyfile(src,dest)
            assert sha(dest)==pr['image_sha256']
            quality_note='Visible noise in the original 2021 camera source; a fresh provider download returned identical bytes. Retained for review.' if eid=='apple:10373531000932029311:2147486411' else None
            return dict(id=eid,date=r.date,camera=r.camera_type,heading=r.heading_rad,views=imgs,e=r.e,n=r.n,quality_note=quality_note,panorama=dict(image='images/'+dest.name,width=pr['width'],height=pr['height'],coverage=pr['pixel_coverage'],north_centered=pr['north_centered'],level_corrected=pr['metadata_level_correction'],source_sha256=pr['image_sha256']))
        for eid,rows in options.groupby('endpoint_id'):
            r=rows.iloc[0];q=pairs[pairs.before_endpoint_id==eid].sort_values(['same_camera_type','separation_m','pair_id'],ascending=[False,True,True]);pp=[]
            for pair in q.to_dict('records'):
                bb=buildings.loc[list(pair['egids'])]
                pp.append(dict(id=pair['pair_id'],after=endpoint(pair['after_endpoint_id']),separation=pair['separation_m'],same_camera=pair['same_camera_type'],month_offset=pair['month_offset_circular'],heading_difference=pair['heading_difference_rad'],building_count=pair['building_count'],building_area=pair['ground_area_sum_m2'],addresses=pair['building_addresses'],years=pair['building_years'],buildings=[dict(egid=int(eg),year=int(b.GBAUJ),area=b.GAREA,floors=b.GASTW) for eg,b in bb.iterrows()]))
            data['temporal'].append(clean(dict(id=eid,group=int(r.review_group),rank=int(r.model_review_rank),municipality=r.municipality,canton=r.canton,e=r.e,n=r.n,distance=r.distance_to_place_prototype,reasons=sorted(set(rows.option_reason)),area_percentile=r.building_area_percentile,before=endpoint(eid),pairs=pp)))
        data['temporal_complete']=True;data['temporal_metrics']=json.loads((tp/'RANKED.json').read_text())
    data=clean(data);dump(WEB/'data.json',data);(WEB/'data.js').write_text('window.STUDY_OPTIONS='+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n')
    code=ROOT/'study_sites/model_options_20261009'
    for name in ['index.html','app.js','style.css']:shutil.copyfile(code/name,WEB/name)
    dump(WEB/'BUILD.json',dict(single_complete=data['single_complete'],temporal_complete=data['temporal_complete'],single_locations=len(data['single']),temporal_locations=len(data['temporal']),data_sha256=sha(WEB/'data.json'),files={f:sha(WEB/f) for f in ['index.html','app.js','style.css','data.js']},implementation_sha256=sha(__file__),qualitative_choices='user',final_selection=False))
    print(json.dumps(dict(review=str(WEB/'index.html'),single_locations=len(data['single']),temporal_locations=len(data['temporal']))),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['photos','package']);a=ap.parse_args();photos() if a.action=='photos' else package()
