#!/usr/bin/env python3
"""Freeze metadata-only, disjoint Google quartets for expanded acquisition."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229')


def binding(p):
    p=Path(p)
    return {'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def select(candidates, capture_map, pilot_cells, excluded, used_keys=(), used_centres=()):
    groups=defaultdict(list)
    for e in candidates:
        a,b=sorted((e['a'],e['b']), key=lambda p:(p['a_id'],p['b_id']))
        keys=['google:'+p[k] for p in (a,b) for k in ('a_id','b_id')]
        if len(set(keys))!=4 or set(keys)&excluded or not all(k in capture_map for k in keys):
            continue
        if any(p['repeat_offset_m']>10 or p['gap_days']<365 for p in (a,b)):
            raise ValueError('Candidate violates frozen repeat identity')
        assert a['stratum']==b['stratum'] and a['stl_type']==b['stl_type']
        centers=[a['midpoint_EN'],b['midpoint_EN']]
        cells=sorted({(math.floor(x/5000),math.floor(y/5000)) for x,y in centers})
        cohort='pilot_adjacent' if set(cells)&pilot_cells else 'fresh_area'
        dist=math.dist(*centers)
        if not math.isclose(dist,e['distance_m'],abs_tol=1e-7):
            raise ValueError('Candidate separation mismatch')
        scale='100_500m' if 100<=dist<=500 else '500_2000m' if 500<dist<=2000 else '2000_20000m' if 2000<dist<=20000 else None
        if scale is None:continue
        qid=hashlib.sha256('|'.join(keys).encode()).hexdigest()[:20]
        r={'quartet_id':qid,'keys':keys,'label':cohort,'cells_5km':cells,'scale':scale,
           'stl_type':a['stl_type'],'datepair':a['ordered_months'],'provider':'google',
           'place_centers_EN':centers,'distance_m':dist,
           'repeat_offsets_m':[a['repeat_offset_m'],b['repeat_offset_m']],
           'gap_days':[a['gap_days'],b['gap_days']],
           'same_calendar_month':a['same_calendar_month'],'source_stratum':e['stratum']}
        group=(cohort,tuple(cells),a['stl_type'],tuple(a['ordered_months']),scale)
        groups[group].append(r)
    for rows in groups.values():
        rows.sort(key=lambda r:(max(r['repeat_offsets_m']),r['distance_m'],r['keys']))
    # Stable round-robin across strata/cells/bands. Hash tie order avoids a
    # persistent numeric STL/date preference without using outcomes.
    order=sorted(groups,key=lambda g:hashlib.sha256(('repeat-allocation-20261229'+repr(g)).encode()).hexdigest())
    selected=[]; used=set(used_keys); centres=list(used_centres); counts=defaultdict(int)
    def eligible(r):
        return not (set(r['keys'])&used) and not any(math.dist(p,q)<20 for p in r['place_centers_EN'] for q in centres)
    for supplement in (False,True):
        active=True
        while active:
            active=False
            for group in order:
                for r in groups[group]:
                    if not eligible(r):continue
                    if not supplement and any(counts[tuple(c)]>=3 for c in r['cells_5km']):continue
                    row={**r,'allocation':'within_cell_supplement' if supplement else 'primary_allocation'}
                    selected.append(row);used.update(r['keys']);centres.extend(r['place_centers_EN'])
                    for c in r['cells_5km']:counts[tuple(c)]+=1
                    active=True
                    break
    assert len({k for r in selected for k in r['keys']})==4*len(selected)
    return selected


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidates',type=Path,required=True)
    ap.add_argument('--captures',type=Path,required=True)
    ap.add_argument('--previous',type=Path,action='append',default=[])
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise SystemExit('Frozen selection already exists')
    d=json.loads(args.candidates.read_text());c=json.loads(args.captures.read_text())
    capture_map=c.get('captures',c.get('observations',{}))
    capture_map={('google:'+r['id']):r for r in capture_map.values()}
    frame=json.loads((BASE/'fresh_geographic_seeds.json').read_text())
    exposure=json.loads((BASE/'prior_effect_exposed_captures.json').read_text())
    prior=[r for p in args.previous for r in json.loads(p.read_text())['quartets']]
    rows=select(d['raw_contrast_edges'],capture_map,{tuple(x) for x in frame['pilot_cells_5km']},set(exposure['capture_keys']),
                [k for r in prior for k in r['keys']],[x for r in prior for x in r['place_centers_EN']])
    chosen={k:capture_map[k] for r in rows for k in r['keys']}
    out={'schema':'panorama_expansion_frozen_acquisition_cohort_v1','quartets':rows,'captures':chosen,
         'selection_source':binding(__file__),'bindings':[binding(p) for p in [args.candidates,args.captures,BASE/'fresh_geographic_seeds.json',BASE/'prior_effect_exposed_captures.json',*args.previous]],
         'prior_scored_captures_excluded':True,'new_effects_read':False,'original_candidate_edges':len(d['raw_contrast_edges']),
         'counts':{'quartets':len(rows),'captures':len(chosen),'fresh_area':sum(r['label']=='fresh_area' for r in rows),
                   'primary_allocation':sum(r['allocation']=='primary_allocation' for r in rows),
                   'geographic_5km_cells':len({tuple(x) for r in rows for x in r['cells_5km']}),
                   'STL_types':len({r['stl_type'] for r in rows})}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['counts']))


if __name__=='__main__':main()
