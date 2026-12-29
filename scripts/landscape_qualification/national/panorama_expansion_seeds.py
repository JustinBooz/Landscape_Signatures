#!/usr/bin/env python3
"""Outcome-blind search areas outside previously scored panorama cells.

Anchors describe a search frame, not observations or a probability sample of
Swiss landscape. Every returned camera position must be qualified separately.
"""
import hashlib
import json
import math
import time
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import unary_union
from shapely.prepared import prep

from apple_google_repeat_harvest import load_geo, TERRITORIES, STL, HUMAN_SITES

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OUT = BASE / 'panorama_repeat_expansion_20261229'
PILOT = BASE / 'panorama_quantity_matched_20261229/panorama_repeat_analysis_final_r3/graph.json'
SEED = 'landscape-repeat-expansion-20261229-v1'


def binding(p):
    p = Path(p)
    return {'path': str(p.resolve()), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    started = time.monotonic()
    dest = OUT / 'fresh_geographic_seeds.json'
    if dest.exists():
        raise SystemExit('Frozen seed frame already exists; do not overwrite')
    g = json.loads(PILOT.read_text())
    roster = {r['id']: r for r in g['roster']}
    ids = {e[k] for s in g['graphs'] for e in s['selected_edges'] for k in ('place_a', 'place_b')}
    # Roster point is a repeat-pair midpoint. Also bind all constituent camera
    # positions when present; admission later checks every actual camera.
    points = []
    for i in sorted(ids):
        r = roster[i]
        points.append(r['midpoint_EN'])
    pilot_cells = sorted({(math.floor(p[0]/5000), math.floor(p[1]/5000)) for p in points})
    train, protected, human, by_type, field = load_geo()
    pilot_mask = unary_union([box(x*5000, y*5000, (x+1)*5000, (y+1)*5000) for x,y in pilot_cells])
    allowed = train.difference(protected.union(human).union(pilot_mask))
    prepared_types = {typ: prep(g) for typ,g in by_type.items()}
    pools = {}
    counts = {}
    for typ, geom in sorted(by_type.items()):
        region = geom.intersection(allowed)
        rows = []
        if not region.is_empty:
            pr = prep(region)
            xmin,ymin,xmax,ymax = region.bounds
            for x in range(math.ceil(xmin/1000)*1000, math.floor(xmax/1000)*1000+1, 1000):
                for y in range(math.ceil(ymin/1000)*1000, math.floor(ymax/1000)*1000+1, 1000):
                    pts = [(x,y),(x+300,y),(x,y+300)]
                    if not all(pr.contains(Point(*p)) for p in pts):
                        continue
                    if any([t for t,h in prepared_types.items() if h.covers(Point(*p))] != [typ] for p in pts):
                        continue
                    cell = (x//5000,y//5000)
                    token = hashlib.sha256(f'{SEED}:{typ}:{x}:{y}'.encode()).hexdigest()
                    rows.append({'stl_type':typ,'points_EN':pts,'cell_5km':cell,'rank':token})
        rows.sort(key=lambda r:r['rank'])
        pools[typ] = rows
        counts[typ] = len(rows)
    selected = []
    used_cells = set()
    # Type round-robin; prefer distinct geographic cells across the whole frame.
    for wave in range(4):
        for typ in sorted(pools):
            row = next((r for r in pools[typ] if tuple(r['cell_5km']) not in used_cells),None)
            if row is None:
                continue
            used_cells.add(tuple(row['cell_5km']))
            selected.append({**row,'round':wave+1,'area_id':f'FRESH-STL{typ:02d}-A{wave+1}'})
    ll = Transformer.from_crs(2056,4326,always_xy=True)
    seeds = []
    for area in selected:
        for j,(e,n) in enumerate(area['points_EN'],1):
            lon,lat = ll.transform(e,n)
            seeds.append({'seed_id':f"{area['area_id']}-P{j}",'area_id':area['area_id'],
                          'stl_type':area['stl_type'],'E':e,'N':n,'lat':lat,'lon':lon,
                          'cell_5km':area['cell_5km'],'round':area['round'], 'search_anchor_only':True})
    doc = {'schema':'fresh_geographic_panorama_search_frame_v1','rank_seed':SEED,
           'selection':'1km polygon-interior grid; stable SHA rank; four rounds by STL; globally distinct5km cells; three anchors300m apart',
           'pilot_cells_5km':pilot_cells,'areas':selected,'seeds':seeds,'eligible_grid_areas_by_type':counts,
           'area_count':len(selected),'seed_count':len(seeds),'type_count':len({a['stl_type'] for a in selected}),
           'requirements':'All returned cameras require own exact coordinate/date and geographic checks; no inheritance of anchor eligibility. Exclude pilot cells from primary and retain separately as pilot-adjacent.',
           'not_claimed':'Probability sampling, independent cells, available road imagery, or complete national support.',
           'bindings':[binding(p) for p in [__file__,PILOT,TERRITORIES,HUMAN_SITES,*sorted(Path(STL).parent.glob(Path(STL).stem+'.*'))]],
           'elapsed_seconds':time.monotonic()-started}
    dest.write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps({k:doc[k] for k in ['area_count','seed_count','type_count','elapsed_seconds']}))


if __name__ == '__main__':
    main()
