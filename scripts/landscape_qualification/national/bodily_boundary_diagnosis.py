"""Outcome-blind full-cohort check against a dated official extract boundary."""
from __future__ import annotations
import hashlib
import json
import os
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pyproj import Transformer
import shapely
from shapely.geometry import shape
from shapely.ops import transform

ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101')
DOMAIN=ROOT/'domain'
OUT=ROOT/'solver_revision/connections'
GEO=OUT/'switzerland_geojson_20270101.geojson'

def to_json(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))

def main():
    start=time.monotonic()
    raw=GEO.read_bytes();polygon=shape(json.loads(raw))
    if not polygon.is_valid:raise RuntimeError('Official polygon invalid')
    projected=transform(Transformer.from_crs(4326,2056,always_xy=True).transform,polygon)
    latent=[];controls=[];files=sorted(DOMAIN.glob('chunk_*.npz'))
    if len(files)!=96:raise RuntimeError('Domain count changed')
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            status=z['status'];li=np.flatnonzero(status==4)
            if len(li):latent.append(np.column_stack([z['capture_id'][li],z['capture_e'][li],z['capture_n'][li],z['source_code'][li]]))
            # Fixed outcome-blind control: first 1000 supported rows in each certified chunk.
            ci=np.flatnonzero((status>=1)&(status<=3))[:1000]
            controls.append(np.column_stack([z['capture_id'][ci],z['capture_e'][ci],z['capture_n'][ci],z['source_code'][ci]]))
    latent=np.concatenate(latent);controls=np.concatenate(controls)
    if len(latent)!=102946 or len(np.unique(latent[:,0].astype(np.int64)))!=len(latent):
        raise RuntimeError('Latent binding differs')
    def classify(data):
        x=data[:,1].astype(np.float64);y=data[:,2].astype(np.float64)
        inside=shapely.contains_xy(projected,x,y)
        covers=shapely.intersects_xy(projected,x,y)
        boundary=covers&~inside;outside=~covers
        # Distance is to extract boundary, not nearest road. Signed outside negative.
        distances=shapely.distance(shapely.points(x,y),projected.boundary)
        signed=np.where(outside,-distances,distances)
        return inside,boundary,outside,signed
    inside,boundary,outside,signed=classify(latent)
    c_inside,c_boundary,c_outside,c_signed=classify(controls)
    source=latent[:,3].astype(np.int8)
    source_stats={}
    for s in np.unique(source):
        m=source==s
        source_stats[str(int(s))]=dict(total=int(m.sum()),inside=int(np.sum(inside&m)),
            boundary=int(np.sum(boundary&m)),outside=int(np.sum(outside&m)),
            signed_boundary_distance_m_quantiles=np.quantile(signed[m],[0,.1,.25,.5,.75,.9,1]).tolist())
    cells=np.floor(latent[:,1:3].astype(np.float64)/20000).astype(np.int32)
    cell_counts=Counter((int(s),int(e),int(n),bool(o)) for s,(e,n),o in zip(source,cells,outside))
    # Preserve exact IDs of small inside cohort for outcome-blind source inspection.
    inside_ids=latent[inside,0].astype(np.int64)
    inside_coords=latent[inside,1:3].astype(np.float64)
    output=dict(schema='bodily_boundary_diagnosis/1',status='complete',
        boundary_url='https://download.geofabrik.de/europe/switzerland.geojson',
        boundary_sha256=hashlib.sha256(raw).hexdigest(),boundary_file_bytes=len(raw),
        boundary_utc_last_modified='Fri, 01 Jan 2027 00:07:26 GMT',
        original_pbf_date='2026-12-29',original_pbf_official_md5='2624c293a4e78b57fb6391a467cda936',
        original_pbf_local_md5='2624c293a4e78b57fb6391a467cda936',
        projected_polygon_bounds_lv95=list(projected.bounds),
        latent_count=len(latent),latent_inside=int(inside.sum()),latent_boundary=int(boundary.sum()),latent_outside=int(outside.sum()),
        latent_signed_boundary_distance_m_quantiles=np.quantile(signed,[0,.01,.1,.25,.5,.75,.9,.99,1]).tolist(),
        outside_distance_m_quantiles=np.quantile(-signed[outside],[0,.1,.25,.5,.75,.9,.99,1]).tolist() if outside.any() else [],
        inside_distance_m_quantiles=np.quantile(signed[inside],[0,.1,.25,.5,.75,.9,.99,1]).tolist() if inside.any() else [],
        source_stats=source_stats,
        control_definition='first 1000 status 1-3 rows in each of 96 chunks, outcome blind',
        control_count=len(controls),control_inside=int(c_inside.sum()),control_boundary=int(c_boundary.sum()),control_outside=int(c_outside.sum()),
        control_signed_boundary_distance_m_quantiles=np.quantile(c_signed,[0,.1,.5,.9,1]).tolist(),
        top_source_cells=[dict(source=s,cell_e=e,cell_n=n,outside=o,count=c) for (s,e,n,o),c in cell_counts.most_common(30)],
        inside_examples=[dict(capture_id=int(r[0]),e=float(r[1]),n=float(r[2]),source=int(r[3]),inside_depth_m=float(d)) for r,d in zip(latent[inside][:30],signed[inside][:30])],
        input_domain_file_bytes=sum(p.stat().st_size for p in files),
        wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        caution='2027-01-01 polygon is two days newer than bound PBF; boundary relationship diagnoses extract support, not exact road eligibility or a human route. Preserve all 102946 locations.')
    path=OUT/'boundary_diagnosis.json';tmp=OUT/'boundary_diagnosis.json.tmp'
    if path.exists() or tmp.exists():raise RuntimeError('Output exists')
    tmp.write_text(json.dumps(output,indent=2,sort_keys=True,default=to_json)+'\n');os.replace(tmp,path)
    print(json.dumps({k:output[k] for k in ('latent_count','latent_inside','latent_boundary','latent_outside','control_count','control_inside','control_outside','wall_seconds','peak_rss_kib')}))

if __name__=='__main__':main()
