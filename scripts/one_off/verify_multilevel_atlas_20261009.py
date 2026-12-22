#!/usr/bin/env python3
"""Independent checks of aggregation, serialization and evidence population."""
from pathlib import Path
import json,hashlib,time,os
import numpy as np,pandas as pd
from map_input_cache_20261009 import input_path
from update_multilevel_atlas_20261009 import score_path
ROOT=Path('/home/jubooz/landscape_signatures');OUT=Path(os.environ.get('MAP_OUTPUT','/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009'));REL=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007');PUB=OUT/'public'
def main():
 identity=json.loads((OUT/'identity.json').read_text());m=json.loads((PUB/'manifest.json').read_text());places=json.loads((REL/'release/places/places.json').read_text());grid=identity['grid_m']
 assert m['model']==identity['model']==places['model']
 for name,key in [('release/places/places.json','places_sha256'),('release/scores.json','scores_sha256')]:assert hashlib.sha256((REL/name).read_bytes()).hexdigest()==identity[key]
 cells=pd.read_parquet(OUT/'cells.parquet');x=np.load(OUT/'observed.npy');p=np.load(OUT/'predicted.npy');v=np.load(OUT/'within_cell_variance.npy')
 assert x.shape==p.shape==v.shape==(len(cells),m['axes'])
 assert np.isfinite(x).all() and np.isfinite(p).all() and np.isfinite(v).all() and (v>=0).all()
 assert cells.captures.sum()==m['captures']
 assert np.array_equal(cells[[c for c in cells if c.startswith('source_')]].sum(1),cells.captures)
 assert (cells.verified_acquisition_captures<=cells.captures).all()
 for axis in range(m['axes']):
  z=np.fromfile(PUB/'axes'/f'{axis}.bin',dtype='<f4').reshape(-1,3)
  np.testing.assert_array_equal(z[:,0],x[:,axis]);np.testing.assert_array_equal(z[:,1],p[:,axis]);np.testing.assert_allclose(z[:,2],np.sqrt(v[:,axis]),rtol=1e-6,atol=1e-8)
  if axis%256==0:print('verified axis files',axis,flush=True)
 # Independently gather three chosen cells from the original capture arrays.
 choice=np.unique([0,len(cells)//2,len(cells)-1]);keys={(int(cells.e.iloc[i]//grid),int(cells.n.iloc[i]//grid)):int(i) for i in choice}
 meta=pd.read_parquet(input_path(places['metadata']),columns=['capture_id','capture_e','capture_n','capture_supported'])
 finite=np.isfinite(meta.capture_e)&np.isfinite(meta.capture_n)&meta.capture_supported;meta=meta.loc[finite]
 ex=np.floor(meta.capture_e/grid).astype(int);ny=np.floor(meta.capture_n/grid).astype(int)
 target={}
 for key,i in keys.items():
  for cid in meta.loc[(ex==key[0])&(ny==key[1]),'capture_id']:target[int(cid)]=i
 collected={i:[] for i in choice}
 for path in places['observed_shards']:
  z=np.load(input_path(path));positions=np.flatnonzero(np.isin(z['capture_id'],list(target)))
  if len(positions):
   a=np.load(score_path(str(z['mean_path'])),mmap_mode='r')
   for j in positions:collected[target[int(z['capture_id'][j])]].append(np.asarray(a[j],dtype=np.float64))
 for i,rows in collected.items():
  a=np.stack(rows);assert len(a)==cells.captures.iloc[i]
  np.testing.assert_allclose(a.mean(0),x[i],rtol=1e-5,atol=1e-7);np.testing.assert_allclose(a.var(0),v[i],rtol=1e-5,atol=1e-7)
 examples_checked=False
 if (PUB/'examples.json').exists():
  examples=json.loads((PUB/'examples.json').read_text());assert examples['model']==m['model'] and len(examples['axes'])==m['axes'];examples_checked=True
  for rows in examples['axes'].values():
   for row in rows:
    if row.get('image'):assert (PUB/row['image']).exists()
 receipt={'model':m['model'],'aggregation_independent_cells':choice.tolist(),'all_axes_serialization_checked':m['axes'],'capture_conservation':True,'source_counts_conserved':True,'available_example_links_checked':examples_checked,'finished':time.time()}
 (OUT/'VERIFIED.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
if __name__=='__main__':main()
