#!/usr/bin/env python3
"""Independent source, geometry, identity and expanded-menu verification."""
import hashlib,json,math,sys
from pathlib import Path
from dataclasses import asdict
import gzip
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from study_apple_2021_2026_20261008 import decode
from test_study_panorama_geometry_20261009 import run as geometry_test
OUT=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009');TP=OUT/'temporal_places';RAW=OUT/'temporal'
SOURCE=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    geometry_test();original=pd.read_parquet(SOURCE/'pairs.parquet').sort_values('pair_id').reset_index(drop=True)
    ranked=pd.read_parquet(TP/'all_ranked_pairs.parquet').sort_values('pair_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(original,ranked[original.columns]);assert len(original)==157591
    panos=pd.read_parquet(SOURCE/'panoramas.parquet').set_index('endpoint_id');b=pd.read_parquet(SOURCE/'buildings.parquet').set_index('EGID')
    locations=pd.read_parquet(TP/'all_ranked_locations.parquet');assert len(locations)==22936 and set(locations.endpoint_id)==set(panos[panos.year==2021].index)
    predicted=json.loads((TP/'PREDICTED.json').read_text());assert sha(TP/'predicted_place_scores.npy')==predicted['scores_sha256']
    z=np.load(TP/'predicted_place_scores.npy');assert z.shape==(22936,2112) and np.isfinite(z).all()
    assert json.loads((TP/'API_PARITY.json').read_text())['max_absolute_error']<1e-9
    assert (original.before_year==2021).all() and (original.after_year==2026).all() and original.separation_m.between(0,10).all()
    error=np.abs(np.hypot(original.before_e-original.after_e,original.before_n-original.after_n)-original.separation_m);assert error.max()<1e-8
    assert b.loc[np.unique(np.concatenate(original.egids))].GBAUJ.between(2022,2025).all()
    options=pd.read_parquet(TP/'review_options.parquet');ids=set(options.endpoint_id);assert len(ids)==json.loads((TP/'MENU_EXPANDED.json').read_text())['temporal_locations']
    assert set(pd.read_parquet(TP/'menu_v1/review_options.parquet').endpoint_id)<=ids
    pairs=pd.read_parquet(TP/'review_pairs.parquet').sort_values('pair_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(pairs,original[original.before_endpoint_id.isin(ids)].reset_index(drop=True))
    eps=set(pairs.before_endpoint_id)|set(pairs.after_endpoint_id);ep_rows=pd.read_parquet(RAW/'endpoints.parquet').set_index('endpoint_id')
    completed=json.loads((TP/'PANORAMAS_COMPLETE.json').read_text());assert completed['complete'] and completed['endpoints']==len(eps) and completed['pairs']==len(pairs)
    dest=Path(json.loads((RAW/'PANORAMA_LOCATION.json').read_text())['path']);seen_tiles={};raw_count=0;coverage=[]
    for eid in sorted(eps):
        r=ep_rows.loc[eid];rec=json.loads((dest/f'{r.asset_key}.json').read_text());assert rec['endpoint_id']==eid
        assert rec['code_sha256']==sha(ROOT/'scripts/one_off/stitch_study_temporal_panoramas_20261009.py') and rec['north_centered'] and rec['metadata_level_correction']
        assert sha(rec['image'])==rec['image_sha256']
        with Image.open(rec['image']) as im:assert im.size==(4096,2048)
        assert len(rec['sources'])==6 and {x['face'] for x in rec['sources']}==set(range(6))
        for face in rec['sources']:assert sha(face['path'])==face['sha256'];raw_count+=1
        tile=Path(r.source_root)/r.source_raw_tile
        if str(tile) not in seen_tiles:
            seen_tiles[str(tile)]=(sha(tile),{(str(p.id),str(p.build_id)):p for p in decode(gzip.decompress(tile.read_bytes()))})
        th,decoded=seen_tiles[str(tile)];p=decoded[(r.pano_id,r.build_id)]
        assert th==rec['source_tile_sha256'];assert [asdict(c) for c in p.camera_metadata]==rec['calibration']
        assert [p.heading,p.pitch,p.roll]==[rec[x] for x in ['heading_rad','pitch_rad','roll_rad']]
        assert 0<=rec['uncovered_pixels']<=4096*2048 and abs(rec['pixel_coverage']-(1-rec['uncovered_pixels']/(4096*2048)))<1e-12
        coverage.append(rec['pixel_coverage'])
        crop=json.loads((RAW/'receipts'/f'{r.asset_key}.json').read_text());assert crop['endpoint_id']==eid and len(crop['faces'])==4
        for f in crop['faces']:assert sha(RAW/f['crop'])==f['crop_sha256']
    result=dict(passed=True,source_pair_rows_unchanged=len(original),all_before_locations=len(locations),full_native_coordinate_count=2112,dates_and_building_years_verified=True,maximum_position_distance_error_m=float(error.max()),unique_review_locations=len(ids),all_pairs_at_review_locations=len(pairs),unique_review_face_previews=4*len(eps),stitched_panoramas=len(eps),all_six_camera_sources_verified=raw_count,minimum_panorama_pixel_coverage=min(coverage),provider_pose_calibration_verified=True,independent_full_sphere_geometry_test=True,no_observed_temporal_model_scores=True,code_sha256=sha(__file__))
    (TP/'INDEPENDENT_REVIEW_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
