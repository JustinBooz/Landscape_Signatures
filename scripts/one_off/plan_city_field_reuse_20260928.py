"""Freeze field assignment before further computation; never depend on job completion order."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive';path=OUT/'major_city_catalog.json';catalog=json.loads(path.read_text());cities=catalog['cities'];lookup={c['fit_slug']:c for c in cities}
priority=['zurich','geneve','basel','lausanne','bern','winterthur','luzern','st-gallen','lugano','biel-bienne'];order=priority+[c['fit_slug'] for c in cities if c['fit_slug'] not in priority]
original=[]
for i in range(12):
 l=np.load(OUT/f'window_{i:02d}/lattice.npz');original.append((f'window_{i:02d}',float(l['x0']),float(l['y0']),float(l['x0'])+int(l['W'])*float(l['cell']),float(l['y0'])+int(l['H'])*float(l['cell'])))
planned=[]
def candidates(fields,x,y):
 return sorted([(margin,tag) for tag,x0,y0,x1,y1 in fields if (margin:=min(x-5000-x0,x1-x-5000,y-5000-y0,y1-y-5000))>=0],reverse=True)
for slug in order:
 c=lookup[slug];x=c['center_e_km']*1000;y=c['center_n_km']*1000;old=candidates(original,x,y);new=candidates(planned,x,y)
 if old:margin,tag=old[0];state='existing_field'
 elif new:margin,tag=new[0];state='planned_city_field'
 else:
  tag=f'city_centered_fits/{slug}/window_00';planned.append((tag,x-14500,y-14500,x+14500,y+14500));margin=9500;state='needs_fit'
 c.update(source_tag=tag,state=state,existing_field_margin_m=margin,field_assignment_rule='Frozen deterministic coverage plan, independent of completion order. Original fields first; otherwise previously registered parent footprints in the recorded priority order. Full 10 km containment; maximize remaining margin; no partition splicing.')
 c.pop('reuse_note',None)
catalog['field_plan']=dict(priority_order=order,new_parent_fields=[p[0] for p in planned],parent_footprint_side_km=29,context='same registered 15 km core plus 7 km buffer on each side',note='Reporting field-context assignment, not a discovery of city boundaries. Frozen before remaining runs so parallel completion order cannot choose geometry.')
path.write_text(json.dumps(catalog,indent=2,ensure_ascii=False));print('New parent fits',len(planned),'planned neighboring views',sum(c['state']=='planned_city_field' for c in cities))
