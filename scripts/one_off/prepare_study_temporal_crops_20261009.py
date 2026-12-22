#!/usr/bin/env python3
"""All inventory endpoints, exact camera metadata, canonical rectilinear recipe.

New generation only. Source faces and hashes retained. Four independently
oriented faces do not constitute heading-harmonized experimental pair stimuli.
"""
import argparse, concurrent.futures as cf, gzip, hashlib, json, os, shutil, sys, threading, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pillow_heif
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'scripts/archive_ingestion')]
from build_apple_temporal_site_20261008 import Session, sha, dump, lookaround
from study_apple_2021_2026_20261008 import decode
SOURCE=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1'
OLD=ROOT/'outputs/human_study_20261001/apple_temporal_site_20261008'
OUT=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/temporal')
LOCAL=threading.local()

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    pano=pd.read_parquet(SOURCE/'panoramas.parquet');assert len(pano)==69165 and pano.endpoint_id.is_unique
    contract=dict(population='all 69165 inventory endpoints; no model-link or visual filter',panoramas_sha256=sha(SOURCE/'panoramas.parquet'),pairs_sha256=sha(SOURCE/'pairs.parquet'),recipe_sha256=sha(ROOT/'scripts/archive_ingestion/reproject_fix.py'),code_sha256=sha(__file__),source_zoom=3,crop_jpeg_quality=90,output_pixels=518,heading_harmonized=False)
    if (OUT/'INPUTS.json').exists():assert json.loads((OUT/'INPUTS.json').read_text())==contract
    else:dump(OUT/'INPUTS.json',contract)
    if (OUT/'endpoints.parquet').exists():return
    rows=[]
    for i,(name,group) in enumerate(pano.groupby(['source_root','source_raw_tile'])):
        objects={(str(p.id),str(p.build_id)):p for p in decode(gzip.decompress((Path(name[0])/name[1]).read_bytes()))}
        for r in group.to_dict('records'):
            p=objects[(r['pano_id'],r['build_id'])]
            r['asset_key']=hashlib.sha256(r['endpoint_id'].encode()).hexdigest()[:24]
            for f in range(4):
                m=p.camera_metadata[f];r[f'lens_{f}']=[float(m.lens_projection.fov_s),float(m.lens_projection.fov_h),float(m.lens_projection.cy)]
                r[f'camera_yaw_{f}']=float(m.position.yaw)
            rows.append(r)
        if i%500==0:print('Camera metadata tiles',i,'endpoints',len(rows),flush=True)
    result=pd.DataFrame(rows).sort_values('endpoint_id');assert len(result)==69165
    result.to_parquet(OUT/'endpoints.parquet',index=False)
    dump(OUT/'PREPARED.json',dict(endpoints=len(result),sha256=sha(OUT/'endpoints.parquet')))

def fetch(r):
    from reproject_fix import _apple_face_to_rect_p
    receipt=OUT/'receipts'/f'{r["asset_key"]}.json'
    if receipt.exists():
        rec=json.loads(receipt.read_text())
        assert rec['endpoint_id']==r['endpoint_id']
        if all((OUT/f['crop']).exists() and sha(OUT/f['crop'])==f['crop_sha256'] for f in rec['faces']):return True,None
    if not hasattr(LOCAL,'session'):LOCAL.session=Session();LOCAL.auth=lookaround.Authenticator()
    if shutil.disk_usage(OUT).free<40*2**30:return False,dict(endpoint_id=r['endpoint_id'],error='storage reserve')
    records=[]
    try:
        for face in range(4):
            raw=OUT/'raw'/f'{r["asset_key"]}-{face}.heic';crop=OUT/'crops'/f'{r["asset_key"]}-{face}.jpg';old=OLD/'raw'/raw.name
            for attempt in range(4):
                try:
                    if not raw.exists():
                        if old.exists():
                            previous=json.loads((OLD/'images_receipts'/f'{r["asset_key"]}.json').read_text())
                            assert previous['endpoint_id']==r['endpoint_id'] and sha(old)==previous['images'][face]['raw_sha256']
                            os.link(old,raw)
                        else:
                            payload=lookaround.get_panorama_face((int(r['pano_id']),int(r['build_id'])),face,3,LOCAL.auth,session=LOCAL.session)
                            tmp=raw.with_suffix('.tmp');tmp.write_bytes(payload);tmp.replace(raw)
                    image=Image.open(raw).convert('RGB');rect,fov=_apple_face_to_rect_p(image,*r[f'lens_{face}'])
                    assert rect.size==(518,518) and np.isfinite(fov) and 0<fov<=72
                    tmp=crop.with_suffix('.tmp');rect.save(tmp,format='JPEG',quality=90);tmp.replace(crop)
                    records.append(dict(face=face,raw=str(raw.relative_to(OUT)),raw_sha256=sha(raw),source_size=list(image.size),crop=str(crop.relative_to(OUT)),crop_sha256=sha(crop),fov_deg=fov,lens=list(r[f'lens_{face}']),camera_yaw_rad=r[f'camera_yaw_{face}'],capture_heading_rad=r['heading_rad']));break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        dump(receipt,dict(endpoint_id=r['endpoint_id'],faces=records,source_zoom=3,heading_harmonized=False))
        return True,None
    except Exception as e:return False,dict(endpoint_id=r['endpoint_id'],error=type(e).__name__+': '+str(e)[:200])

def acquire(workers,limit):
    pillow_heif.register_heif_opener();prepare()
    for n in ['receipts','raw','crops']:(OUT/n).mkdir(exist_ok=True)
    rows=pd.read_parquet(OUT/'endpoints.parquet').to_dict('records')
    if limit:rows=rows[:limit]
    ok=0;fail=[];start=time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for success,error in pool.map(fetch,rows):
            if success:ok+=1
            else:fail.append(error)
            if (ok+len(fail))%100==0:
                rec=dict(endpoints_complete=ok,attempted=ok+len(fail),target=len(rows),failures=len(fail),seconds=time.time()-start)
                dump(OUT/'acquisition_progress.json',rec);print(json.dumps(rec),flush=True)
    dump(OUT/('PILOT.json' if limit else 'ACQUIRED.json'),dict(complete=not fail,endpoints=ok,failures=fail,seconds=time.time()-start,full_population=not bool(limit)))
    if fail:raise RuntimeError(f'{len(fail)} incomplete endpoints; retain and resume')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','acquire']);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--limit',type=int);a=ap.parse_args()
    prepare() if a.stage=='prepare' else acquire(a.workers,a.limit)
