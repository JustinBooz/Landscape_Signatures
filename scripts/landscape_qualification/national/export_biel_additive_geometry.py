"""Export exact PUBLIC graph line geometry intersecting the recorded 5 km Biel core.

Original LineString coordinates are preserved, including portions outside the
core for boundary-crossing edges. The output is display geometry, not a route.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import resource

import pyarrow.parquet as pq
import numpy as np
from shapely.geometry import LineString, box

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230')
OLD = ROOT/'operator_comparison/experiment/run_3a827a5542c4e077/receipt.json'
OUT = ROOT/'additive_map/map_geometry'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def source(p): return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}

def main():
    started=time.monotonic()
    er=json.loads(OLD.read_text())
    paths={k:Path(er['inputs'][k]['path']) for k in ('edges','nodes','sites','graph_manifest')}
    sources={k:source(p) for k,p in paths.items()}
    for k in paths:
        if sources[k]['sha256']!=er['inputs'][k]['sha256']: raise ValueError('source hash changed: '+k)
    manifest=json.loads(paths['graph_manifest'].read_text())
    a,b,c,d=manifest['binding']['bbox_epsg2056']
    core=(a+4000,b+4000,c-4000,d-4000)
    if abs(core[2]-core[0]-5000)>1e-6 or abs(core[3]-core[1]-5000)>1e-6:
        raise ValueError('not a 5 km core')
    sites=pq.read_table(paths['sites'],columns=['x','y','core']).to_pydict()
    x=np.asarray(sites['x']);y=np.asarray(sites['y']);flag=np.asarray(sites['core'])
    inside=(x>=core[0])&(x<=core[2])&(y>=core[1])&(y<=core[3])
    if np.any(inside!=flag): raise ValueError('core bbox does not reproduce site labels')
    nodes=json.loads(paths['nodes'].read_text())
    if nodes.get('crs',{}).get('properties',{}).get('name')!='EPSG:2056': raise ValueError('node CRS')
    blocked={str(f['properties']['node_id']) for f in nodes['features']
             if f['properties']['barrier_status'] in ('blocked','unknown')}
    del nodes
    edges=json.loads(paths['edges'].read_text())
    if edges.get('crs',{}).get('properties',{}).get('name')!='EPSG:2056': raise ValueError('edge CRS')
    rect=box(*core)
    lines=[]; ids=[]; direction=[]; access=[]; blocked_start=[]; blocked_end=[]
    counts={'total_source':0,'public_admitted_source':0,'public_intersecting_core':0,
            'rejected_access':0,'rejected_unknown_direction':0,
            'intersecting_blocked_endpoint':0}
    for f in edges['features']:
        counts['total_source']+=1
        p=f['properties'];cl=p['classification'];fd=p['foot_direction']
        if fd=='unknown':
            counts['rejected_unknown_direction']+=1;continue
        if cl not in ('explicit','inferred'):
            counts['rejected_access']+=1;continue
        counts['public_admitted_source']+=1
        coords=f['geometry']['coordinates']
        if f['geometry']['type']!='LineString': raise ValueError('non-LineString edge')
        if not LineString(coords).intersects(rect): continue
        u,v=str(p['u']),str(p['v'])
        lines.append(coords);ids.append(p['edge_id']);direction.append(fd);access.append(cl)
        blocked_start.append(u in blocked);blocked_end.append(v in blocked)
        counts['public_intersecting_core']+=1
        counts['intersecting_blocked_endpoint']+=int(u in blocked or v in blocked)
    payload={'schema':'biel_public_core_graph_geometry/1','crs':'EPSG:2056',
             'core_bbox_epsg2056':core,'lines':lines,'line_edge_ids':ids,
             'line_access':access,'line_foot_direction':direction,
             'line_blocked_start':blocked_start,'line_blocked_end':blocked_end,
             'note':'PUBLIC means explicit/inferred access and known foot direction; blocked/unknown node endpoints remain flagged and cannot be traversed by graph routes. Full original lines are kept if they intersect the core.'}
    dest=OUT/'map_network.json';partial=OUT/f'.map_network.{os.getpid()}.partial'
    with partial.open('w') as f: json.dump(payload,f,separators=(',',':'))
    os.replace(partial,dest)
    receipt={'schema':payload['schema'],'complete':True,'source_receipt':str(OLD),
             'sources':sources,'core_derivation':'graph bbox inset 4000 m on each side; 0 site core-label mismatches',
             'admission':'foot_direction != unknown and classification in {explicit,inferred}, matching PedestrianNetwork._admitted for Mode.PUBLIC',
             'counts':counts,'output':source(dest),'script_sha256':sha(Path(__file__)),
             'runtime_seconds':time.monotonic()-started,
             'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    rp=OUT/'receipt.json';part=OUT/f'.receipt.{os.getpid()}.partial'
    part.write_text(json.dumps(receipt,indent=2,sort_keys=True));os.replace(part,rp)
    print(json.dumps({'output':str(dest),'counts':counts,'runtime_seconds':receipt['runtime_seconds'],
                      'max_rss_kib':receipt['max_rss_kib'],'output_bytes':dest.stat().st_size}))

if __name__=='__main__': main()
