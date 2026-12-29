#!/usr/bin/env python3
"""Versioned Apple expansion render on the registered 1664x832 angular canvas.

Consumes exact frozen originals and own-camera calibration only. No HTTP or
model outcome access. The previous 3328 render remains a separate sensitivity.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import numpy as np

REPO=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
BASE=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/other_sources/apple_collection')
OUT=BASE/'primary1664'
sys.path.insert(0,str(SRC))
import panorama_matched_views as R
sys.path.insert(0,str(REPO/'scripts/archive_ingestion'))
from reproject_fix import crop_qc_flags

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def binding(p):
    p=Path(p);return {'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)}
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)

def main():
    plan=load(BASE/'plan.json');old=load(BASE/'receipt.json')
    assert old['all_planned_complete'] and old['requests']==64
    assert plan['handoff_binding']['sha256']==sha(BASE/'exact_16_capture_handoff.json')
    assert plan['renderer_sha256']==sha(SRC/'panorama_matched_views.py')
    assert len(plan['panoramas'])==16
    hand=load(BASE/'exact_16_capture_handoff.json')
    cal=load(BASE/'camera_calibration.json'); cals={r['key']:r for r in cal['records']}
    narrow={k for q in hand['quartets'] if min(x['four_horizontal_fov_limit_deg'] for x in hand['calibration'] if x['key'] in q['capture_keys'])<64 for k in q['capture_keys']}
    assert len(narrow)==4
    R.BASE=BASE;R.OUT=OUT/'rendered';R.EQUI_SIZE=(1664,832)
    renderer_sha=sha(SRC/'panorama_matched_views.py')
    rule={'schema':'apple_expansion_primary1664_render_rule_v1','canvas':[1664,832],
          'fov_by_quartet':{q['quartet_id']:(38 if any(k in narrow for k in q['capture_keys']) else 64) for q in hand['quartets']},
          'source_calibration':binding(BASE/'camera_calibration.json'),
          'source_plan':binding(BASE/'plan.json'),
          'render_source_sha256':renderer_sha,
          'source_no_upsampling_check':'Every face native horizontal/vertical pixels per degree must exceed 1664/360'}
    dump(OUT/'rendering_requirements.json',rule)
    reqsha=sha(OUT/'rendering_requirements.json')
    records=[];flat=[];items=[];qc=[];native={}
    for p in plan['panoramas']:
        key=p['key'];variant='narrow38' if key in narrow else 'standard64'
        rec=R.render_one(p,variant,cals[key],renderer_sha,reqsha)
        assert rec['status']=='complete' and len(rec['views'])==4,(key,rec)
        records.append({'key':key,'variant':variant,'status':'complete'})
        manifest=R.OUT/'panoramas'/f"apple_{p['id']}__{variant}.json"
        original=load(BASE/'panoramas'/f"apple_{p['id']}.json")
        assets={a['face']:a for a in original['assets']}
        angular=[]
        for i in range(4):
            a=assets[i];lens=cals[key]['faces'][i]['lens_projection']
            angular.append({'face':i,'width':a['width'],'height':a['height'],
                            'horizontal_pixels_per_degree':a['width']/math.degrees(lens['fov_s']),
                            'vertical_pixels_per_degree':a['height']/math.degrees(lens['fov_h'])})
        assert min(min(a['horizontal_pixels_per_degree'],a['vertical_pixels_per_degree']) for a in angular)>=1664/360
        native[key]=angular
        flags=[]
        for v in rec['views']:
            path=Path(v['path']);assert sha(path)==v['sha256']
            vname=f"eq1664_fov{int(rec['fov_deg'])}"
            uid=f"{key}|{vname}|phase0|v{v['index']}"
            row={'uid':uid,'capture_key':key,'variant':vname,'phase':'phase0','view_index':v['index'],
                 'path':str(path),'sha256':v['sha256'],'width':518,'height':518,
                 'fov_deg':rec['fov_deg'],'equirectangular_width':1664,
                 'pixels_per_degree':1664/360,'degrees_per_pixel':360/1664,
                 'rendered_view_binding':binding(path),'per_panorama_manifest':binding(manifest)}
            flat.append(row);items.append({'uid':uid,'path':str(path),'sha256':v['sha256']})
            with Image.open(path) as im:
                assert im.size==(518,518)
                flags.append(crop_qc_flags(np.asarray(im.convert('RGB'))))
        qc.append({'capture_key':key,'variant':vname,'phase':'phase0','qc_flags_by_view':flags,
                   'any_magenta_glitch':any('magenta_glitch' in f for f in flags),
                   'per_panorama_manifest':binding(manifest)})
    assert len(flat)==64 and len(items)==64 and len(qc)==16
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'views_flat.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in sorted(flat,key=lambda x:x['uid'])))
    dump(OUT/'extractor_items.json',{'schema':'panorama_frozen_encoder_items_v1','items':sorted(items,key=lambda x:x['uid'])})
    dump(OUT/'pixel_qc.json',{'schema':'matched_view_pixel_qc_expansion_v1',
         'rule_source':'scripts/archive_ingestion/reproject_fix.py::crop_qc_flags',
         'rule_source_binding':binding(REPO/'scripts/archive_ingestion/reproject_fix.py'),
         'rows':qc,'counts':{'capture_phase_variants':16,'any_magenta_glitch':sum(x['any_magenta_glitch'] for x in qc)}})
    dump(OUT/'native_angular_resolution.json',{'schema':'apple_expansion_native_ppd_v1',
         'canvas_pixels_per_degree':1664/360,'captures':native,
         'quartets':[{'quartet_id':q['quartet_id'],
             'minimum_native_pixels_per_degree':min(min(a['horizontal_pixels_per_degree'],a['vertical_pixels_per_degree']) for k in q['capture_keys'] for a in native[k]),
             'fov_deg':rule['fov_by_quartet'][q['quartet_id']]} for q in hand['quartets']]})
    captures={}
    for q in hand['quartets']:
        for key in q['capture_keys']:
            c=next(x for x in hand['calibration'] if x['key']==key)
            obs=c['observation']
            captures[key]={'capture_key':key,'provider':'apple','id':obs['id'],
                'E':obs['E'],'N':obs['N'],'lat':obs['lat'],'lon':obs['lon'],
                'capture_date':obs['capture_date'],'stl_type':q['stl_type'],
                'eligible_position':obs['position_checks']['eligible_position'],
                'exact_id_verified':True,'source_binding':c['raw_tile'],
                'build_id':obs['build_id'],'metadata':obs['metadata']}
    quartets=[]
    for q in hand['quartets']:
        a,b=q['place_a'],q['place_b'];fov=rule['fov_by_quartet'][q['quartet_id']]
        months=q['ordered_months']
        gaps=[]
        for place in (a,b):
            d=[datetime.fromisoformat(x['value']) for x in place['capture_dates']]
            gaps.append((d[1]-d[0]).total_seconds()/86400)
        cell=lambda c:[math.floor(c[0]/5000),math.floor(c[1]/5000)]
        quartets.append({'quartet_id':q['quartet_id'],'keys':q['capture_keys'],
            'label':'pilot_adjacent','cells_5km':sorted({tuple(cell(c)) for c in (a['center_EN'],b['center_EN'])}),
            'scale':'100_500m','stl_type':q['stl_type'],'datepair':months,'provider':'apple',
            'place_centers_EN':[a['center_EN'],b['center_EN']],
            'distance_m':q['place_separation_m'],'repeat_offsets_m':[a['same_place_offset_m'],b['same_place_offset_m']],
            'gap_days':gaps,'same_calendar_month':months[0][-2:]==months[1][-2:],
            'source_stratum':[q['stl_type'],*months,'apple',f'eq1664_fov{fov}'],
            'allocation':'primary_allocation',
            'dependency_note':'Distinct 20m place components; acquisition campaign independence not claimed'})
    for q in quartets:q['cells_5km']=[list(c) for c in q['cells_5km']]
    dump(OUT/'normalized_selection.json',{'schema':'panorama_expansion_frozen_acquisition_cohort_v1',
          'quartets':quartets,'captures':captures,'selection_source':binding(BASE/'exact_16_capture_handoff.json'),
          'bindings':{'plan':binding(BASE/'plan.json'),'raw_tile_calibration':binding(BASE/'camera_calibration.json')},
          'prior_scored_captures_excluded':True,'new_effects_read':False,
          'counts':{'quartets':4,'captures':16}})
    # Four rows (capture dates/places) x four indexed views; labels make a compact visual eligibility audit.
    by_key={r['capture_key']:[] for r in flat}
    for r in flat:by_key[r['capture_key']].append(r)
    contacts=[]
    for q in quartets:
        sheet=Image.new('RGB',(4*184,4*210),(245,245,245));draw=ImageDraw.Draw(sheet)
        for row,key in enumerate(q['keys']):
            draw.text((3,row*210+2),key[:43],fill=(0,0,0))
            for col,v in enumerate(sorted(by_key[key],key=lambda z:z['view_index'])):
                with Image.open(v['path']) as im:thumb=im.convert('RGB').resize((180,180),Image.Resampling.LANCZOS)
                sheet.paste(thumb,(col*184,row*210+24))
        dest=OUT/'contacts'/f"{q['quartet_id']}.jpg";dest.parent.mkdir(parents=True,exist_ok=True)
        sheet.save(dest,quality=90)
        contacts.append(binding(dest))
    receipt={'schema':'apple_expansion_primary1664_render_v1','source':binding(Path(__file__)),
             'original_collection_receipt':binding(BASE/'receipt.json'),
             'render_source':binding(SRC/'panorama_matched_views.py'),
             'rendering_requirements':binding(OUT/'rendering_requirements.json'),
             'captures_complete':16,'views_complete':64,'qc_glitches':sum(x['any_magenta_glitch'] for x in qc),
             'files':{name:binding(OUT/name) for name in ('views_flat.jsonl','extractor_items.json','pixel_qc.json','native_angular_resolution.json','normalized_selection.json')},
             'contacts':contacts,'visual_eligibility':'pending coordinator audit'}
    dump(OUT/'receipt.json',receipt)
    print(json.dumps({'receipt':str(OUT/'receipt.json'),'captures':16,'views':64,'qc_glitches':receipt['qc_glitches'],
                      'minimum_native_ppd':min(x['minimum_native_pixels_per_degree'] for x in load(OUT/'native_angular_resolution.json')['quartets'])}))

if __name__=='__main__':main()
