"""Extract identity-matched existing observed-field evidence, no new model fit."""
import json,hashlib
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,pyarrow as pa,pyarrow.compute as pc
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002';OUT=ROOT/'outputs/human_study_20261001/learned_comparative_sites_20261007';OUT.mkdir(exist_ok=True)
locs=json.loads((ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/locations.json').read_text());locs=[r for r in locs if np.isfinite([r['easting'],r['northing']]).all()];keys=pa.array([r['parent_key'] for r in locs]);matched={}
for b in pq.ParquetFile(BASE/'captures.parquet').iter_batches(batch_size=100000,columns=['capture_key','capture_id','group_id','capture_track','identity_stratum','capture_e','capture_n','n_supported_views']):
 t=pa.Table.from_batches([b]);t=t.filter(pc.is_in(t['capture_key'],value_set=keys));matched.update({r['capture_key']:r for r in t.to_pylist()})
obs=np.full((len(locs),2112),np.nan);cells=np.full((len(locs),64),np.nan);meta=[dict(site_id=r['site_id'],**matched.get(r['parent_key'],{})) for r in locs];coords=np.full((len(locs),2),np.nan);sources=[]
for p in (BASE/'trials/_geographic_cache').glob('*/manifest.json'):
 m=json.loads(p.read_text());a={k:np.load(v['path'],mmap_mode='r') for k,v in m['files'].items()};ids=np.asarray(a['capture']);order=np.argsort(ids);sortedids=ids[order]
 for i,r in enumerate(meta):
  if 'capture_id' not in r:continue
  j=np.searchsorted(sortedids,r['capture_id'])
  if j<len(ids) and sortedids[j]==r['capture_id']:
   j=order[j];obs[i]=a['h'][j];cells[i]=a['cells'][j];coords[i]=a['coords'][j];r.update(cache=str(p),cache_row=int(j),stream=m['identity']['stream'],n_views=int(a['n_views'][j]))
 sources.append(dict(path=str(p),identity=m['identity'],meta=m['meta']))
np.save(OUT/'observed_h.npy',obs);np.save(OUT/'observed_cells.npy',cells);np.save(OUT/'observed_coords.npy',coords);(OUT/'observed_metadata.json').write_text(json.dumps(meta,indent=2));(OUT/'observed_sources.json').write_text(json.dumps(sources,indent=2));print('matched observed',np.isfinite(obs).all(1).sum(),'/',len(locs),flush=True)
