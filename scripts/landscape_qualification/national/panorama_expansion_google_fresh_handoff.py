#!/usr/bin/env python3
"""Freeze exact-own fresh-cell Google metadata for bounded image harvest."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
import panorama_expansion_google as expansion
import panorama_expansion_google_fresh as fresh

def bind(p):
    p=Path(p);return {'path':str(p),'bytes':p.stat().st_size,'sha256':expansion.sha(p)}

def cell(z,w):return [math.floor(z[0]/w),math.floor(z[1]/w)]

def edge_id(e):
    keys=['google:'+e['a']['a_id'],'google:'+e['a']['b_id'],'google:'+e['b']['a_id'],'google:'+e['b']['b_id']]
    return hashlib.sha256(json.dumps([e['stratum'],keys],separators=(',',':')).encode()).hexdigest()[:24]

def main():
    B=fresh.OUT;P=B/'progress.json';C=B/'contrast_candidates.json';R=B/'receipt.json'
    progress=json.loads(P.read_text());candidates=json.loads(C.read_text());receipt=json.loads(R.read_text())
    if receipt['status']!='complete' or receipt['candidate_sha256']!=expansion.sha(C):raise RuntimeError('fresh receipt incomplete or candidate hash mismatch')
    exposed,oldselected,_=expansion.previous_exposure()
    pilot5={tuple(cell(x['midpoint_EN'],5000)) for x in oldselected}
    pilot20={tuple(cell(x['midpoint_EN'],20000)) for x in oldselected}
    captures={}
    for q in progress['observations'].values():
        if q['id'] in exposed:raise RuntimeError('pilot-scored ID survived')
        key='google:'+q['id'];wire=bind(q['detail_wire']['path'])
        if wire['sha256']!=q['detail_wire']['sha256']:raise RuntimeError('raw metadata changed')
        captures[key]={'provider':'google','id':q['id'],'capture_key':key,'stl_type':q['stl_type'],
            'E':q['E'],'N':q['N'],'lat':q['lat'],'lon':q['lon'],'capture_date':q['capture_date'],
            'exact_id_verified':True,'eligible_position':True,
            'metadata':{'image_sizes':[{'x':z['width'],'y':z['height']} for z in q['image_sizes']],
                'tile_size':{'x':q['tile_size']['width'],'y':q['tile_size']['height']},
                'heading':q['heading_radians'],'source':q['provider_source']},
            'source_binding':wire}
    selected={edge_id(e) for e in candidates['greedy_disjoint_contrast_edges']}
    quartets=[]
    for e in candidates['raw_contrast_edges']:
        a,b=e['a'],e['b'];keys=['google:'+a['a_id'],'google:'+a['b_id'],'google:'+b['a_id'],'google:'+b['b_id']]
        if any(k not in captures for k in keys):raise RuntimeError('unresolved quartet')
        centers=[a['midpoint_EN'],b['midpoint_EN']];c5=[cell(z,5000) for z in centers];c20=[cell(z,20000) for z in centers]
        d=e['distance_m'];scale='100_500m' if d<500 else '500_2000m' if d<2000 else '2000_20000m'
        quartets.append({'quartet_id':edge_id(e),'keys':keys,
            'label':'fresh_area' if all(tuple(z) not in pilot5 for z in c5) else 'pilot_adjacent',
            'same_calendar_month':a['same_calendar_month'] and b['same_calendar_month'],
            'cells_5km':c5,'cells_20km':c20,
            'pilot_20km_overlap':any(tuple(z) in pilot20 for z in c20),
            'scale':scale,'stl_type':a['stl_type'],'datepair':a['ordered_months'],
            'place_centers_EN':centers,'repeat_offsets_m':[a['repeat_offset_m'],b['repeat_offset_m']],
            'between_place_distance_m':d,'provisional_distance_greedy_26':edge_id(e) in selected,
            'image_qc_pending':True,'primary_allocation_pending':True})
    quartets.sort(key=lambda q:(not q['provisional_distance_greedy_26'],q['label']!='fresh_area',q['scale'],max(q['repeat_offsets_m']),q['between_place_distance_m'],q['quartet_id']))
    doc={'schema':'google_repeat_expansion_exact_handoff_v1','description':'Fresh geographic frame. All exact-own metadata candidates; provisional 26 are disjoint but protocol round-robin primary allocation and image/QC qualification remain pending.',
        'captures':captures,'quartets':quartets,
        'provisional_prefetch_quartet_ids':[q['quartet_id'] for q in quartets if q['provisional_distance_greedy_26']],
        'pilot_scored_capture_ids_excluded':sorted(exposed),'pilot_5km_cells':[list(z) for z in sorted(pilot5)],
        'counts':{'exact_captures':len(captures),'raw_quartets':len(quartets),'provisional_disjoint_quartets':len(selected),
                  'fresh_raw_quartets':sum(q['label']=='fresh_area' for q in quartets),
                  'fresh_provisional_disjoint':sum(q['label']=='fresh_area' and q['provisional_distance_greedy_26'] for q in quartets)},
        'bindings':[bind(__file__),bind(fresh.__file__),bind(expansion.__file__),bind(P),bind(C),bind(R),
                    bind(fresh.OUT/'plan.json'),bind(expansion.R3),bind(expansion.REPO/'v2/panorama_repeat_expansion_protocol_20261229.md')]}
    out=B/'exact_quartet_handoff.json';expansion.put(out,doc)
    print(json.dumps({'path':str(out),'sha256':expansion.sha(out),'bytes':out.stat().st_size,'counts':doc['counts']}))

if __name__=='__main__':main()
