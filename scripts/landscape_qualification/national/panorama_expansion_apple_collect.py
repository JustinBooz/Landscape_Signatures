#!/usr/bin/env python3
"""Frozen Apple expansion: exact-tile calibration preflight, then bounded face fetch.

The manifest is outcome-blind. Acquisition is deliberately a separate command.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from PIL import Image
import numpy as np

from streetlevel.lookaround.proto import GroundMetadataTile_pb2
from streetlevel.lookaround.parse import parse_coverage_tile

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
EXP = BASE / 'panorama_repeat_expansion_20261229'
OTHER = EXP / 'other_sources'
OUT = OTHER / 'apple_collection'
HARVEST = BASE / 'apple_google_repeat_harvest_20261229'
SELECTED_INDICES = (0, 1, 4, 5)
MAX_HTTP = 128
MAX_RESPONSE = 256 << 20
MAX_WALL = 600

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def bind(path: Path) -> dict:
    raw = path.read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': sha(raw)}

def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)

def preflight() -> None:
    source = OTHER / 'apple_all_date_quartets_r2.jsonl'
    prior = EXP / 'prior_effect_exposed_captures.json'
    coverage = HARVEST / 'metadata_coverage_all186_v1.json'
    rows = [json.loads(s) for s in source.read_text().splitlines()]
    chosen = [rows[i] for i in SELECTED_INDICES]
    prior_keys = set(json.loads(prior.read_text())['capture_keys'])
    captures = [key for q in chosen for key in q['capture_keys']]
    assert len(captures) == len(set(captures)) == 16
    assert not prior_keys.intersection(captures)
    centers = [p['center_EN'] for q in chosen for p in (q['place_a'], q['place_b'])]
    mind = min(math.dist(a,b) for i,a in enumerate(centers) for b in centers[i+1:])
    assert mind >= 20, mind
    assert all(q['place_a']['same_place_offset_m'] <= 10 and q['place_b']['same_place_offset_m'] <= 10 for q in chosen)
    seed_ids = sorted({s for q in chosen for p in (q['place_a'],q['place_b']) for s in p['source_seed_ids']})
    cover = json.loads(coverage.read_text())
    records = {r['seed_id']: r for r in cover['metadata_records']}
    tiles = {}
    observations = {}
    seed_bindings = {}
    for sid in seed_ids:
        rec = records[sid]
        p = Path(rec['path']); raw = p.read_bytes()
        assert len(raw) == rec['bytes'] and sha(raw) == rec['sha256']
        d = json.loads(raw)
        seed_bindings[sid] = {'path':str(p),'bytes':len(raw),'sha256':sha(raw)}
        wire = d['raw_metadata_bodies']['apple']
        tp = Path(wire['path']); tb = tp.read_bytes()
        assert len(tb) == wire['bytes'] and sha(tb) == wire['sha256']
        payload = gzip.decompress(tb) if tb[:2] == b'\x1f\x8b' else tb
        proto = GroundMetadataTile_pb2.GroundMetadataTile(); proto.ParseFromString(payload)
        tile = parse_coverage_tile(proto)
        tiles[sid] = {f'apple:{x.id}_{x.build_id}':x for x in tile}
        for x in d['eligible_apple_observations']:
            key = 'apple:' + x['id']
            if key in captures:
                observations.setdefault(key, x)
        seed_bindings[sid]['raw_tile'] = dict(wire)
    assert set(observations) == set(captures)
    cal = []
    for key in captures:
        obs = observations[key]
        possible = [sid for sid in seed_ids if key in tiles[sid]]
        assert possible, key
        sid = possible[0]
        pano = tiles[sid][key]
        cameras = [asdict(c) for c in pano.camera_metadata]
        assert len(cameras) >= 4
        limits = []
        for c in cameras[:4]:
            lens = c['lens_projection']
            limits.append(min(1.9 * math.degrees(lens['fov_h']/2 - lens['cy']),
                              .95 * math.degrees(lens['fov_s']), 72.0))
        cal.append({'key':key,'status':'own_exact_metadata','source_seed_id':sid,
                    'raw_tile':seed_bindings[sid]['raw_tile'],
                    'observation':obs,'faces':[{'index':i,**c} for i,c in enumerate(cameras)],
                    'four_horizontal_fov_limit_deg':min(limits)})
    quartets=[]
    for n,q in enumerate(chosen):
        quartets.append({'quartet_id':f'apple-all-date-{n+1:02d}','stl_type':q['stl_type'],
                         'ordered_months':q['ordered_months'],'capture_keys':q['capture_keys'],
                         'place_a':q['place_a'],'place_b':q['place_b'],
                         'place_separation_m':q['place_separation_m'],
                         'road_level_visual':'pending_root_review',
                         'independence_note':'Distinct >=20m place components, not independent acquisition campaigns'})
    manifest={'schema':'apple_expansion_exact_metadata_handoff_v1',
              'source_quartets':bind(source),'prior_exposed':bind(prior),'metadata_coverage':bind(coverage),
              'seed_bindings':seed_bindings,'selected_row_indices':list(SELECTED_INDICES),
              'quartets':quartets,'calibration':cal,
              'global_min_place_center_distance_m':mind,
              'limits':{'http':MAX_HTTP,'response_bytes':MAX_RESPONSE,'wall_seconds':MAX_WALL},
              'planned_fetch':'Four zoom2 horizontal Apple faces per capture; 16 captures, 64 requests maximum before retries',
              'resolution_rule':'Matched condition per quartet; no capture excluded for lower native resolution',
              'render_rule':'Common 3328x1664 angular canvas or lower supported joint bandwidth; phase0 four views, 518 RGB JPEG q90, 64deg if own exact lens supports all quartet captures',
              'status':'metadata_preflight_only; no acquisition'}
    save(OUT/'exact_16_capture_handoff.json',manifest)
    print(json.dumps({'path':str(OUT/'exact_16_capture_handoff.json'),'quartets':len(quartets),
                      'captures':len(cal),'min_center_distance_m':mind,
                      'minimum_fov_limit_deg':min(x['four_horizontal_fov_limit_deg'] for x in cal)}))

def freeze_plan() -> None:
    handoff_path = OUT/'exact_16_capture_handoff.json'
    handoff_raw = handoff_path.read_bytes(); handoff=json.loads(handoff_raw)
    assert handoff['status']=='metadata_preflight_only; no acquisition'
    assert len(handoff['quartets'])==4 and len(handoff['calibration'])==16
    assert not (OUT/'plan.json').exists(), 'Plan already frozen'
    cams={x['key']:x for x in handoff['calibration']}
    quartets=handoff['quartets']
    narrow={k for q in quartets if min(cams[k]['four_horizontal_fov_limit_deg'] for k in q['capture_keys'])<64
            for k in q['capture_keys']}
    assert len(narrow)==4 and all(cams[k]['four_horizontal_fov_limit_deg']>=38 for k in narrow)
    assert all(cams[k]['four_horizontal_fov_limit_deg']>=64 for k in cams if k not in narrow)
    panos=[]
    for q in quartets:
        for key in q['capture_keys']:
            cal=cams[key]; obs=cal['observation']
            p={'provider':'apple','id':key.removeprefix('apple:'),'key':key,
               'metadata':obs,'zoom':2,'faces':[0,1,2,3],'asset_count':4}
            panos.append(p)
    cat={'schema':'apple_expansion_selected_metadata_v1','panoramas':panos,
         'pair_groups':{'apple_other_month':[
             {'members':q['place_a']['capture_keys'],'quartet_id':q['quartet_id'],'place':'a'} for q in quartets]+[
             {'members':q['place_b']['capture_keys'],'quartet_id':q['quartet_id'],'place':'b'} for q in quartets]},
         'quartets':quartets,'source_handoff':{'path':str(handoff_path),'sha256':sha(handoff_raw)}}
    save(OUT/'selected_metadata.json',cat)
    caldoc={'schema':'apple_expansion_exact_camera_calibration_v1','records':[
        {'key':k,'status':'own_exact_metadata','raw_tile':v['raw_tile'],
         'faces':v['faces'],'source_seed_id':v['source_seed_id']} for k,v in cams.items()]}
    save(OUT/'camera_calibration.json',caldoc)
    calhash=bind(OUT/'camera_calibration.json')['sha256']
    req={'schema':'apple_expansion_rendering_requirements_v1','calibration_sha256':calhash,
         'common_equirectangular_pixels':[3328,1664], 'standard_arm_fov_deg':64.0,
         'narrow_arm_fov_deg':38.0,'narrow_apple_keys':sorted(narrow),
         'narrow_reason':'Own exact lens lower bound 38.95 degrees for quartet 3; all four rendered at 38 degrees',
         'resolution_rule':'Zoom2 source dimensions checked per face; matched within quartet, no exclusion for lower native resolution'}
    save(OUT/'rendering_requirements.json',req)
    src=Path(__file__).read_bytes(); (OUT/'executed_source.py').write_bytes(src)
    repo=Path(__file__).resolve().parents[3]
    core=Path(__file__).with_name('panorama_quantity_matched.py')
    helper=Path(__file__).with_name('panorama_original_bytes_pilot.py')
    render=Path(__file__).with_name('panorama_matched_views.py')
    transport=repo/'scripts/zug_wsl/acquisition.py'
    # The established acquisition routine enforces the durable sqlite request ledger and resource limits.
    plan={'schema':'apple_expansion_zoom2_collection_v1','frozen_at':datetime.now(timezone.utc).isoformat(),
          'catalog_binding':bind(OUT/'selected_metadata.json'),
          'source_sha256':bind(core)['sha256'],'helper_sha256':bind(helper)['sha256'],
          'transport_sha256':bind(transport)['sha256'],
          'wrapper_source_sha256':sha(src),'renderer_sha256':bind(render)['sha256'],
          'handoff_binding':{'path':str(handoff_path),'bytes':len(handoff_raw),'sha256':sha(handoff_raw)},
          'panoramas':panos,'forecast_requests':64,
          'limits':{'requests':MAX_HTTP,'response_bytes':MAX_RESPONSE,'one_response_bytes':16<<20,
                    'wall_seconds':MAX_WALL,'min_free_gib':40,'rps':2,
                    'max_attempts_per_request':1,'automatic_retries':False},
          'status':'frozen; awaiting coordinator manifest review before HTTP'}
    save(OUT/'plan.json',plan)
    print(json.dumps({'plan':str(OUT/'plan.json'),'sha256':bind(OUT/'plan.json')['sha256'],
                      'captures':16,'planned_requests':64,'narrow_keys':len(narrow)}))

def fetch() -> None:
    assert (OUT/'plan.json').is_file()
    import panorama_quantity_matched as core
    core.OUT=OUT
    raise SystemExit(core.fetch())

def render() -> None:
    plan=json.loads((OUT/'plan.json').read_text())
    assert plan['wrapper_source_sha256']==sha(Path(__file__).read_bytes())
    assert plan['renderer_sha256']==bind(Path(__file__).with_name('panorama_matched_views.py'))['sha256']
    import panorama_matched_views as renderer
    renderer.BASE=OUT; renderer.OUT=OUT/'rendered'
    sys.argv=[str(Path(__file__)),'--run']
    renderer.main()
    manifest=json.loads((renderer.OUT/'manifest.json').read_text())
    assert manifest['counts']['complete']==16 and manifest['counts']['error']==0
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'archive_ingestion'))
    from reproject_fix import crop_qc_flags
    flat=[];items=[];qc=[];native={}
    for q in json.loads((OUT/'selected_metadata.json').read_text())['panoramas']:
        variant='narrow38' if q['key'] in json.loads((OUT/'rendering_requirements.json').read_text())['narrow_apple_keys'] else 'standard64'
        p=renderer.OUT/'panoramas'/f"apple_{q['id']}__{variant}.json"
        rec=json.loads(p.read_text())
        assert rec['status']=='complete' and len(rec['views'])==4
        original=json.loads((OUT/'panoramas'/f"apple_{q['id']}.json").read_text())
        cal=next(x for x in json.loads((OUT/'camera_calibration.json').read_text())['records'] if x['key']==q['key'])
        face_assets={a['face']:a for a in original['assets']}
        angular=[]
        for i in range(4):
            a=face_assets[i]; lens=cal['faces'][i]['lens_projection']
            angular.append({'face':i,'width':a['width'],'height':a['height'],
                            'horizontal_pixels_per_degree':a['width']/math.degrees(lens['fov_s']),
                            'vertical_pixels_per_degree':a['height']/math.degrees(lens['fov_h'])})
        native[q['key']]=angular
        flags=[]
        for view in rec['views']:
            uid=f"{q['key']}|{variant}|phase0|v{view['index']}"
            v={'uid':uid,'capture_key':q['key'],'provider':'apple','id':q['id'],
                         'variant':variant,'phase':'phase0','view_index':view['index'],
                         'path':view['path'],'sha256':view['sha256'],'bytes':view['bytes'],
                         'width':518,'height':518,'fov_deg':rec['fov_deg'],
                         'capture_date':q['metadata']['capture_date'],
                         'E':q['metadata']['E'],'N':q['metadata']['N'],
                         'rendered_view_binding':bind(Path(view['path'])),
                         'per_panorama_manifest':bind(p)}
            flat.append(v);items.append({'uid':uid,'path':view['path'],'sha256':view['sha256']})
            with Image.open(view['path']) as im:
                assert im.size==(518,518)
                flags.append(crop_qc_flags(np.asarray(im.convert('RGB'))))
        qc.append({'capture_key':q['key'],'variant':variant,'phase':'phase0',
                   'qc_flags_by_view':flags,'any_magenta_glitch':any('magenta_glitch' in f for f in flags),
                   'per_panorama_manifest':bind(p)})
    path=OUT/'views_flat.jsonl'
    temp=path.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in flat))
    temp.replace(path)
    save(OUT/'extractor_items.json',{'schema':'panorama_frozen_encoder_items_v1','items':sorted(items,key=lambda x:x['uid'])})
    save(OUT/'pixel_qc.json',{'schema':'matched_view_pixel_qc_expansion_v1',
         'rule_source':'scripts/archive_ingestion/reproject_fix.py::crop_qc_flags',
         'rule_source_binding':bind(Path(__file__).resolve().parents[3]/'scripts/archive_ingestion/reproject_fix.py'),
         'rows':qc,'counts':{'capture_phase_variants':len(qc),'any_magenta_glitch':sum(x['any_magenta_glitch'] for x in qc)}})
    save(OUT/'native_angular_resolution.json',{'schema':'apple_zoom2_native_angular_resolution_v1',
         'canvas_pixels_per_degree':3328/360,'captures':native,
         'quartets':[{'quartet_id':q['quartet_id'],
                      'minimum_native_pixels_per_degree':min(min(a['horizontal_pixels_per_degree'],a['vertical_pixels_per_degree']) for k in q['capture_keys'] for a in native[k]),
                      'fov_deg':38 if q['quartet_id']=='apple-all-date-03' else 64}
                     for q in json.loads((OUT/'exact_16_capture_handoff.json').read_text())['quartets']]})
    # Keep analysis selection in the same four-key, two-place format as Google expansion.
    handoff=json.loads((OUT/'exact_16_capture_handoff.json').read_text())
    quartets=[]
    for q in handoff['quartets']:
        fov=38 if q['quartet_id']=='apple-all-date-03' else 64
        quartets.append({'quartet_id':q['quartet_id'],'keys':q['capture_keys'],
            'label':'saved_apple_all_date','scale':'100_500m','stl_type':q['stl_type'],
            'datepair':q['ordered_months'],'provider':'apple',
            'place_centers_EN':[q['place_a']['center_EN'],q['place_b']['center_EN']],
            'distance_m':q['place_separation_m'],
            'repeat_offsets_m':[q['place_a']['same_place_offset_m'],q['place_b']['same_place_offset_m']],
            'source_stratum':[q['stl_type'],*q['ordered_months'],'apple',f'angular_fov{fov}'],
            'allocation':'primary_allocation_pending_visual_eligibility',
            'source_seed_ids':sorted(set(q['place_a']['source_seed_ids']+q['place_b']['source_seed_ids']))})
    save(OUT/'normalized_selection.json',{'schema':'panorama_expansion_frozen_acquisition_cohort_v1',
         'quartets':quartets,'captures':json.loads((OUT/'selected_metadata.json').read_text())['panoramas'],
         'selection_source':bind(OUT/'exact_16_capture_handoff.json'),
         'prior_scored_captures_excluded':True,'new_effects_read':False,
         'counts':{'quartets':4,'captures':16}})
    save(OUT/'render_receipt.json',{'schema':'apple_expansion_render_receipt_v1',
                                  'view_count':len(flat),'capture_count':16,'manifest':bind(renderer.OUT/'manifest.json'),
                                  'flat':bind(path),'extractor_items':bind(OUT/'extractor_items.json'),
                                  'pixel_qc':bind(OUT/'pixel_qc.json'),
                                  'native_angular_resolution':bind(OUT/'native_angular_resolution.json'),
                                  'normalized_selection':bind(OUT/'normalized_selection.json'),
                                  'status':'rendered; visual road/tunnel eligibility pending root review'})
    print(json.dumps({'render_receipt':str(OUT/'render_receipt.json'),'views':len(flat)}))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--freeze-plan',action='store_true'); ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--render',action='store_true')
    args=ap.parse_args()
    if args.preflight: preflight()
    elif args.freeze_plan: freeze_plan()
    elif args.fetch: fetch()
    elif args.render: render()
    else: raise SystemExit('Only preflight implemented; acquisition requires reviewed frozen handoff')

if __name__=='__main__': main()
