"""Finish the archive join using the verified complete native Biel crop cache.

Avoid a repeated scan of 1,326 spinning-disk national archives. Original JPEG
hashes and scene pixel identities remain mandatory in pack_images. Historical
mask exclusions stay in the denominator and require no new archive read.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from common import digest,save_json,sha
from collection import atomic_parquet
from archive_index import VERSION,index_one,stat_key,metadata_fields


def run(repo,root):
    start=time.monotonic()
    coll=json.loads((root/'collection.json').read_text())
    if sha(root/'candidates.parquet')!=coll['output_sha256']:raise ValueError('changed candidates')
    rows=pd.read_parquet(root/'candidates.parquet')
    folder=Path(__file__).parent
    binding=dict(version=VERSION,candidates=coll['output_sha256'],
        code={n:sha(folder/n) for n in ('archive_index.py','collection.py','common.py')})
    cache=root/'archive_checkpoints';cache.mkdir(exist_ok=True)
    acquisition=rows[rows.generation.ne('native_corpus')]
    def scan(group):
        path,table=group;return index_one(path,table.to_dict('records'),cache,binding)
    with ThreadPoolExecutor(max_workers=2) as pool:
        new=pd.concat(list(pool.map(scan,acquisition.groupby('archive_path',sort=True))),ignore_index=True)
    print('acquisition archive metadata verified from checkpoints',flush=True)
    cache_root=Path('/media/jubooz/DISK_3/biel_native33/crops')
    indexes=sorted(cache_root.glob('*.index.parquet'))
    crop=pd.concat([pd.read_parquet(p) for p in indexes],ignore_index=True)
    native=rows[rows.generation.eq('native_corpus') & rows.historical_mask_eligible.fillna(False)].copy()
    if crop.global_index.duplicated().any() or set(crop.global_index)!=set(native.global_index):
        raise ValueError('native crop cache does not exactly cover historical eligible population')
    crop=crop.set_index('global_index').loc[native.global_index]
    for name in ('image_uid','sample_key','image_type','source','member'):
        if not np.array_equal(crop[name].to_numpy(),native[name].to_numpy()):
            raise ValueError(f'crop cache identity mismatch: {name}')
    scene=repo/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
    verification=json.loads((scene/'verify_complete.json').read_text())
    if not verification['complete'] or verification.get('bad_count',0):raise ValueError('scene cache is not verified')
    side_paths=sorted((scene/'store').glob('*.sidecar.parquet'))
    sides=ds.dataset([str(p) for p in side_paths],format='parquet').to_table(
        columns=['global_index','image_uid','camera_json','pixel_sha256','status'],
        filter=ds.field('global_index').isin(native.global_index.to_numpy(dtype=np.int64))).to_pandas()
    if sides.global_index.duplicated().any() or set(sides.global_index)!=set(native.global_index):
        raise ValueError('scene sidecar/native identity mismatch')
    sides=sides.set_index('global_index').loc[native.global_index]
    if not np.array_equal(sides.image_uid.to_numpy(),native.image_uid.to_numpy()) or not sides.status.eq('ok').all():
        raise ValueError('native scene identity/status is not verified')
    refs=dict(code=sha(Path(__file__)),crop_indexes={str(p):sha(p) for p in indexes},
        scene_verification=sha(scene/'verify_complete.json'),
        sidecars={str(p):sha(p) for p in side_paths})
    native['canonical_archive_path']=native.archive_path
    native['archive_path']=[str(cache_root/p) for p in crop.cache_shard]
    native['archive_resolution']='verified_native_crop_cache'
    native['reference_jpeg_sha256']=crop.jpeg_sha256.to_numpy()
    native['reference_pixel_sha256']=sides.pixel_sha256.to_numpy()
    native['reference_camera_json']=sides.camera_json.to_numpy()
    mask_root=repo/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925'
    for family,name in (('C','confound_bits.npy'),('U','uncertain_bits.npy'),('invalid','invalid_bits.npy')):
        path=mask_root/name
        values=np.load(path,mmap_mode='r')[native.global_index.to_numpy(dtype=np.int64)]
        native[f'historical_{family}_bits_hex']=[f'{int(v):016x}' for v in values]
        refs.setdefault('mask_arrays',{})[str(path)]=sha(path)
    # Leave no old 'offset_data' alongside the new archive reference.
    native['offset_data']=pd.NA;native['size']=pd.NA
    records=[]
    from pyproj import Transformer
    tr=Transformer.from_crs('EPSG:4326','EPSG:2056',always_xy=True)
    for i,(path,group) in enumerate(native.groupby('archive_path',sort=True)):
        stamp=stat_key(path);wanted=set(group.member);headers={}
        with tarfile.open(path,'r:') as tf:
            for m in tf:
                if m.isfile() and m.name in wanted:
                    if m.name in headers:raise ValueError('duplicate crop-cache member')
                    headers[m.name]=(m.offset_data,m.size)
        if set(headers)!=wanted or stat_key(path)!=stamp:raise ValueError('crop cache changed or member missing')
        part=[]
        for row in group.to_dict('records'):
            cam=json.loads(row['reference_camera_json'])
            record=metadata_fields(row,{},tr)
            # Exact frame geometry comes from the previously verified extractor,
            # and is reused only after its pixel SHA agrees with a fresh decode.
            record.update(archive_status='indexed',metadata_status='available',
                metadata_provenance='verified_scene_sidecar_plus_native_manifest',
                archive_image_uid=row['image_uid'],uid_status='matches_native',
                stored_hfov_deg=cam.get('stored_hfov_deg'),
                fov_source={0:'unavailable',1:'native_manifest',2:'lens_estimated',3:'lens_imputed'}[cam['fov_src']],
                verified_offset=headers[row['member']][0],verified_size=headers[row['member']][1])
            part.append(record)
        table=pd.DataFrame(part);p=cache/f'{digest(path)}.parquet';atomic_parquet(table,p)
        save_json(p.with_suffix('.json'),dict(dependencies=dict(binding=binding,archive=path,stat=stamp,
            observations=sorted(group.observation_id),native_references=refs),sha256=sha(p)))
        records.extend(part)
        print(f'native crop cache metadata {i+1}/20',flush=True)
    old_meta=pd.DataFrame(records)
    joined_new=acquisition.merge(new,on='observation_id',validate='one_to_one',suffixes=('_historical',''))
    joined_old=native.merge(old_meta,on='observation_id',validate='one_to_one',suffixes=('_historical',''))
    excluded=rows[rows.generation.eq('native_corpus') & ~rows.historical_mask_eligible.fillna(False)].copy()
    excluded['archive_status']='not_needed_historical_mask_excluded'
    excluded['metadata_status']='native_manifest_only'
    excluded['camera_e']=excluded.lv95_easting;excluded['camera_n']=excluded.lv95_northing
    excluded['captured_at']=excluded.capture_date
    frame=pd.concat([joined_new,joined_old,excluded],ignore_index=True,sort=False).sort_values('observation_id').reset_index(drop=True)
    if len(frame)!=len(rows) or frame.observation_id.duplicated().any():raise ValueError('candidate denominator changed')
    fp=json.loads(Path(next(p for p in coll['binding']['inputs'] if p.endswith('/footprint.json'))).read_text())
    e,n=frame.camera_e,frame.camera_n
    inside=e.between(fp['e_min'],fp['e_max']) & n.between(fp['n_min'],fp['n_max'])
    frame['footprint_status']=np.where(e.isna()|n.isna(),'unavailable',np.where(inside,'inside','outside'))
    date_ok=frame.captured_at.fillna('').str.startswith('2021')
    frame['metadata_admissible']=(frame.acquisition_eligible & frame.archive_status.eq('indexed') &
        frame.metadata_status.eq('available') & frame.footprint_status.eq('inside') &
        ~frame.uid_status.eq('mismatch') & (~frame.provider.eq('apple')|date_ok))
    frame['recorded_sequence_group']=[digest([p,s]) if pd.notna(s) else None for p,s in zip(frame.provider,frame.sequence_id)]
    atomic_parquet(frame,root/'indexed_candidates.parquet')
    save_json(root/'archive_index.json',dict(status='archive_metadata_indexed',binding=binding,native_references=refs,
        output_sha256=sha(root/'indexed_candidates.parquet'),rows=len(frame),archives=acquisition.archive_path.nunique()+20,
        metadata_admissible_renditions=int(frame.metadata_admissible.sum()),
        acquisition_eligible_renditions=int(frame.acquisition_eligible.sum()),
        acquisition_eligible_outside=int((frame.acquisition_eligible & frame.footprint_status.eq('outside')).sum()),
        uid_mismatches=int(frame.uid_status.eq('mismatch').sum()),
        native_mask_exclusions_preserved=len(excluded),native_eligible_cached=len(native),
        pixel_identity='not_run',mask_reuse='only after canonical pixel verification',
        seconds=round(time.monotonic()-start,3)))
    print(f'complete metadata join: {len(frame)} candidates; {frame.metadata_admissible.sum()} admitted before new masks/pixels',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);a=ap.parse_args()
    with (a.root/'.archive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.repo,a.root)
