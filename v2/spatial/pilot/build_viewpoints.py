#!/usr/bin/env python
"""build_viewpoints.py — scene (viewpoint) + frame tables for the pilot tile from the frozen v2 manifest.

Scene = exact LV95 coordinate group (M4 convention). Heading from the national Mapillary census
(compass_angle, joined on mapillary_image_id) — the draft §11 recovery route; google/apple/flickr/commons: none.
Eye height per source (draft §2.4 h_cam table; a stated default, itself a stage-0 sensitivity arm).
z (DTM) is added by the renderer once swissALTI3D is on disk.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out'; OUT.mkdir(exist_ok=True)
MANIFEST = '/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_7b/manifest.parquet'
CENSUS = '/media/jubooz/DISK_1/landscape_signatures_v2_offload/graph_pipeline_outputs/mapillary_offroad_census/census_images.parquet'
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument('--tile', default='2559-1142'); _args = _ap.parse_args()
TILE = tuple(int(v) for v in _args.tile.split('-')); SFX = '' if TILE == (2559, 1142) else '_' + _args.tile
H_CAM = {'google': 2.5, 'apple': 2.5, 'mapillary_pano': 2.0, 'mapillary_pano_ch': 2.0,
         'mapillary_expansion': 1.6, 'mapillary_sequence': 1.6, 'flickr': 1.6, 'commons': 1.6}

t0 = time.time()
cols = ['global_index', 'image_uid', 'lv95_easting', 'lv95_northing', 'source', 'image_type', 'pano_id', 'suffix',
        'capture_date', 'camera_type', 'camera_make', 'camera_model', 'mapillary_image_id', 'is_ugc', 'fov',
        'crop_version', 'dup_group_size', 'spatial_split', 'license']
tb = pq.read_table(MANIFEST, columns=cols,
                   filters=[('lv95_easting', '>=', TILE[0] * 1000.0), ('lv95_easting', '<', (TILE[0] + 1) * 1000.0),
                            ('lv95_northing', '>=', TILE[1] * 1000.0), ('lv95_northing', '<', (TILE[1] + 1) * 1000.0)])
fr = tb.to_pandas()
print('frames in tile', len(fr), '(%.1fs)' % (time.time() - t0))
key = fr.lv95_easting.round(3).astype(str) + '_' + fr.lv95_northing.round(3).astype(str)
fr['scene_id'] = pd.factorize(key)[0].astype('int32')

# heading from the census
mid = pd.to_numeric(fr.mapillary_image_id, errors='coerce')
ids = mid.dropna().astype('int64').unique()
cen = pq.read_table(CENSUS, columns=['id', 'compass_angle', 'is_pano', 'captured_at', 'sequence_id', 'quality_score'],
                    filters=[('id', 'in', pa.array(ids, pa.int64()))]).to_pandas()
print('census rows matched', len(cen), 'of', len(ids), 'mapillary ids')
fr['mapillary_image_id_int'] = mid.astype('Int64')
fr = fr.merge(cen.rename(columns={'id': 'mapillary_image_id_int', 'compass_angle': 'census_compass_angle',
                                  'is_pano': 'census_is_pano', 'captured_at': 'census_captured_at',
                                  'sequence_id': 'census_sequence_id', 'quality_score': 'census_quality_score'}),
              on='mapillary_image_id_int', how='left')
ok = fr.census_compass_angle.between(0, 360, inclusive='left')
fr['heading_tier'] = np.where(ok, 'census', 'none')
fr['heading_deg'] = np.where(ok, fr.census_compass_angle, np.nan)
print('heading coverage: frames %.1f%%' % (100 * ok.mean()))
print('suffix values:', fr.suffix.value_counts().head(12).to_dict())
print('image_type:', fr.image_type.value_counts().to_dict())
print('sources:', fr.source.value_counts().to_dict())

# scene table
g = fr.groupby('scene_id')
sc = pd.DataFrame({
    'x': g.lv95_easting.first(), 'y': g.lv95_northing.first(), 'n_frames': g.size(),
    'sources': g.source.agg(lambda s: '|'.join(sorted(set(s)))),
    'source_main': g.source.agg(lambda s: s.value_counts().index[0]),
    'n_heading': g.heading_deg.agg(lambda s: int(s.notna().sum())),
    'capture_dates': g.capture_date.agg(lambda s: '|'.join(sorted(set(str(v)[:10] for v in s if v is not None)))),
    'image_uids': g.image_uid.agg(lambda s: '|'.join(s)),
    'global_indices': g.global_index.agg(lambda s: '|'.join(map(str, s))),
}).reset_index()
sc['h_cam'] = sc.source_main.map(H_CAM).astype('float32')
sc['scene_has_heading'] = sc.n_heading > 0
print('scenes', len(sc), '| with heading %.1f%%' % (100 * sc.scene_has_heading.mean()),
      '| frames/scene %.2f' % sc.n_frames.mean())
print('scenes by main source:', sc.source_main.value_counts().to_dict())
sc.to_parquet(OUT / f'scenes{SFX}.parquet', index=False)
fr.drop(columns=['mapillary_image_id_int']).to_parquet(OUT / f'frames{SFX}.parquet', index=False)
json.dump({'tile': TILE, 'h_cam': H_CAM, 'manifest': MANIFEST, 'census': CENSUS, 'n_frames': int(len(fr)),
           'n_scenes': int(len(sc)), 'heading_frames_frac': float(ok.mean()),
           'heading_scenes_frac': float(sc.scene_has_heading.mean()), 'built': time.strftime('%Y-%m-%d %H:%M:%S')},
          open(OUT / f'viewpoints_meta{SFX}.json', 'w'), indent=1)
print('wrote', OUT / f'scenes{SFX}.parquet')
