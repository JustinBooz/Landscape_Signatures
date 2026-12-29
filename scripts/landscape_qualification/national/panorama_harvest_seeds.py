"""Deterministic STL polygon search anchors for Apple/Google panorama metadata probes.

This reads official polygon and frozen territory metadata only. Anchors are not
panorama sites: every retrieved coordinate needs a fresh type/protection check.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pyogrio
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

ROOT=Path('/home/jubooz/landscape_signatures')
SHAPE=ROOT/'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp'
TERR=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/territories/territories.json'
OLD=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/roster.jsonl')
OUT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229')
BUFFER_M=2500.0
GRID_M=1000
POINT_OFFSETS=((0,0),(300,0),(150,260))
MAX_SEEDS=240
REPRESENTED={12,14,33,34,35}

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def bounds_box(b):
    return box(b['e_min'],b['n_min'],b['e_max'],b['n_max'])

def main():
    import time
    start=time.monotonic()
    territory=json.loads(TERR.read_text())
    reserved=[bounds_box(x['bounds']) for x in territory['territories'] if x['role'] in ('validation','challenge')]
    train=[bounds_box(x['bounds']) for x in territory['territories'] if x['role']=='train']
    if len(reserved)!=2 or len(train)!=3:
        raise ValueError('Unexpected frozen territory roles')
    allowed=unary_union(train).difference(unary_union([r.buffer(BUFFER_M) for r in reserved]))
    human=json.loads((OUT/'excluded_human_sites.json').read_text())
    allowed=allowed.difference(unary_union([Point(v['E'],v['N']).buffer(human['buffer_m']) for v in human['sites']]))
    frame=pyogrio.read_dataframe(SHAPE,columns=['TYP_NR','NAME_DE'])
    if str(frame.crs)!='EPSG:21781' or len(frame)!=456:
        raise ValueError('Official polygon identity/schema differs')
    tr=Transformer.from_crs('EPSG:21781','EPSG:2056',always_xy=True)
    ll=Transformer.from_crs('EPSG:2056','EPSG:4326',always_xy=True)
    polys=[]
    for i,row in frame.iterrows():
        g=transform(tr.transform,row.geometry)
        if g.is_empty or not g.is_valid:
            continue
        polys.append((i+1,int(row.TYP_NR),str(row.NAME_DE),g,prep(g)))
    tree=STRtree([x[3] for x in polys])
    oldrows=[json.loads(x) for x in OLD.read_text().splitlines()]
    active_blocks={tuple(x['spatial_block_10km']) for x in oldrows if x['paired']}
    candidates=defaultdict(list)
    counts=Counter()
    for feature_id,typ,name,g,prepared in polys:
        xmin,ymin,xmax,ymax=g.bounds
        # One-kilometre grid supplies fixed spatial search areas, independent of
        # corpus coverage or model outcomes. Rotations keep narrow polygons viable.
        xs=range(math.ceil(xmin/GRID_M)*GRID_M,math.floor(xmax/GRID_M)*GRID_M+1,GRID_M)
        ys=range(math.ceil(ymin/GRID_M)*GRID_M,math.floor(ymax/GRID_M)*GRID_M+1,GRID_M)
        for x in xs:
            for y in ys:
                if not prepared.contains(Point(x,y)):continue
                for rot in range(4):
                    xy=[]
                    for dx,dy in POINT_OFFSETS:
                        if rot==0: xx,yy=x+dx,y+dy
                        elif rot==1: xx,yy=x-dy,y+dx
                        elif rot==2: xx,yy=x-dx,y-dy
                        else: xx,yy=x+dy,y-dx
                        xy.append((xx,yy))
                    block=(math.floor(xy[0][0]/10000),math.floor(xy[0][1]/10000))
                    if any((math.floor(xx/10000),math.floor(yy/10000))!=block for xx,yy in xy):continue
                    pts=[Point(xx,yy) for xx,yy in xy]
                    if not all(prepared.contains(pt) and allowed.contains(pt) for pt in pts):continue
                    # A search anchor must have unique official type membership.
                    if any({polys[int(j)][1] for j in tree.query(pt) if polys[int(j)][3].covers(pt)}!={typ} for pt in pts):continue
                    distance=min(pt.distance(r) for pt in pts for r in reserved)
                    if distance<=BUFFER_M:continue
                    candidates[typ].append({'feature_id':feature_id,'name_de':name,
                        'block':block,'points':xy,'min_reserved_distance_m':distance,
                        'old_active_block':block in active_blocks})
                    counts['valid_areas']+=1
                    break
    seeds=[];areas=[];unsupported=[]
    names={int(r.TYP_NR):str(r.NAME_DE) for _,r in frame.iterrows()}
    for typ in sorted(names,key=lambda t:(t in REPRESENTED,t)):
        pool=candidates[typ]
        # Prefer a block outside the prior contrast-bearing Mapillary groups,
        # then a second block at least 10 km away; fallback stays labelled.
        pool.sort(key=lambda a:(a['old_active_block'],-a['min_reserved_distance_m'],a['block'],a['feature_id'],a['points']))
        chosen=[]
        if pool:chosen.append(pool[0])
        if chosen:
            first=chosen[0]
            eligible=[a for a in pool if a is not first and a['block']!=first['block']
                      and math.dist(a['points'][0],first['points'][0])>=10000]
            if not eligible:
                eligible=[a for a in pool if a is not first and math.dist(a['points'][0],first['points'][0])>=1000]
            if eligible:
                eligible.sort(key=lambda a:(a['old_active_block'],
                    -math.dist(a['points'][0],first['points'][0]),-a['min_reserved_distance_m'],a['feature_id'],a['points']))
                chosen.append(eligible[0])
        if not chosen:
            unsupported.append({'stl_type':typ,'name_de':names[typ],'reason':'no three-point area on 1 km deterministic grid inside train geography and >2500 m from reserved rectangles'})
            continue
        for k,a in enumerate(chosen,1):
            area_id=f'STL{typ:02d}-A{k}'
            independent=(k==2 and a['block']!=chosen[0]['block'] and
                         math.dist(a['points'][0],chosen[0]['points'][0])>=10000)
            areas.append({'area_id':area_id,'stl_type':typ,'name_de':a['name_de'],
                'block_id':f'{a["block"][0]}:{a["block"][1]}','source_feature_id':a['feature_id'],
                'min_reserved_distance_m':a['min_reserved_distance_m'],
                'old_active_block':a['old_active_block'],
                'second_area_10km_separated':independent if k==2 else None,
                'area_dependency_note':('distinct_10km_block' if independent else 'same_or_near_block; dependence unresolved') if k==2 else 'first_area'})
            for j,(x,y) in enumerate(a['points'],1):
                lon,lat=ll.transform(x,y)
                seeds.append({'seed_id':f'{area_id}-P{j}','area_id':area_id,
                    'stl_type':typ,'name_de':a['name_de'],'block_id':f'{a["block"][0]}:{a["block"][1]}',
                    'E':x,'N':y,'lat':lat,'lon':lon,'source_feature_id':a['feature_id'],
                    'min_reserved_distance_m':min(Point(x,y).distance(r) for r in reserved),
                    'search_anchor_only':True})
        if len(chosen)<2:
            unsupported.append({'stl_type':typ,'name_de':names[typ],
                'reason':'only one qualified area found with >=1 km center separation'})
    if len(seeds)>MAX_SEEDS:raise RuntimeError('Seed hard cap exceeded')
    OUT.mkdir(parents=True,exist_ok=True)
    seedpath=OUT/'seeds.json'
    seedpath.write_text(json.dumps({'schema':'apple_google_harvest_search_seeds/1',
        'purpose':'metadata-only provider queries; not panorama sites or evidence of availability',
        'coordinate_system':'EPSG:2056 (E,N) and transformed WGS84 (lat,lon)',
        'same_place_rule':'Provider-matched actual repeats and cross-provider observations must be closest-first, <=10 m; seed-to-road distance is not this rule.',
        'areas':areas,'seeds':seeds,'unsupported':unsupported},indent=2,ensure_ascii=False)+'\n')
    sidecars=sorted(SHAPE.parent.glob(SHAPE.stem+'.*'))
    sources=[{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in [*sidecars,TERR,OLD,OUT/'excluded_human_sites.json']]
    receipt={'schema':'apple_google_harvest_seed_receipt/1','status':'metadata_only',
        'sources':sources,'seed_file':str(seedpath),'seed_sha256':digest(seedpath),
        'seed_count':len(seeds),'area_count':len(areas),'types_with_area':len({a['stl_type'] for a in areas}),
        'unsupported':unsupported,'old_active_blocks_count':len(active_blocks),
        'grid_m':GRID_M,'point_offsets_m':POINT_OFFSETS,'reserved_rectangle_buffer_m':BUFFER_M,
        'allowed_geography':'union of frozen LL, LR, RRL train rectangles minus 2500 m buffers around RL validation and RRR challenge rectangles',
        'human_study_explicit_sites':{'manifest':str(OUT/'excluded_human_sites.json'),'buffer_m':1000,'sites':len(human['sites'])},
        'limitations':['Search anchors are polygon-interior points, not roads or panorama sites.',
                       'A second area in another 10 km block does not prove independent acquisition or route groups.',
                       'Actual provider coordinates require fresh unique STL and protected-buffer checks.',
                       'Availability, date, heading, capture history, licensing and canonical view yield are unknown.'],
        'candidate_area_count':counts['valid_areas'],'elapsed_seconds':time.monotonic()-start}
    (OUT/'seedreceipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'seed_file':str(seedpath),'seed_count':len(seeds),'area_count':len(areas),
                      'types_with_area':receipt['types_with_area'],'unsupported_count':len(unsupported),
                      'first_seed':seeds[0] if seeds else None}))

if __name__=='__main__':main()
