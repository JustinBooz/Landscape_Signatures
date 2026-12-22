"""Resume one unchanged adaptive-instrument fit at a registered official city anchor."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
os.environ.update(TOKEN_SCORES_R='256',TOKEN_SCORES_OUT='token_scores',TOKEN_SCORES_STORE='/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925')
import spatial_field_regions_adaptive as A
import numpy as np
parent=A.OUT;city=next(c for c in json.loads((parent/'major_city_catalog.json').read_text())['cities'] if c['fit_slug']==sys.argv[1])
if city['state']=='planned_city_field':
 import time
 while not (parent/city['source_tag']).parent.joinpath('windows_complete.json').exists():time.sleep(20)
 import name_adaptive_city_windows_20260928 as display
 if not (parent/'cities'/city['slug']/'index.html').exists():display.build(city)
 print('CITY_REUSED',city['name'],flush=True);sys.exit(0)
A.OUT=parent/'city_centered_fits'/city['fit_slug'];A.OUT.mkdir(parents=True,exist_ok=True)
for name in ['lattice_national.npz','store']:
 path=A.OUT/name
 if not path.exists():path.symlink_to(parent/name,target_is_directory=name=='store')
cx=city['center_e_km']*1000;cy=city['center_n_km']*1000
L=np.load(parent/'lattice_national.npz');H=int(L['H']);W=int(L['W']);yy,xx=np.mgrid[:H,:W];mask=(abs(A.E0*1000+(xx+.5)*A.NAT_CELL-cx)<7500)&(abs(A.N0*1000+(yy+.5)*A.NAT_CELL-cy)<7500)
count=np.load(parent/'store/count.npy',mmap_mode='r');w=dict(window=0,center_e_km=cx/1000,center_n_km=cy/1000,images=float(count.reshape(H,W)[mask].sum()),name=city['name'],center_source=city['center_query_url'],center_feature_id=city['center_feature_id'])
A.select_windows=lambda count,H,W:[w]
if not (A.OUT/'windows_complete.json').exists():A.windows()
lattice=np.load(A.OUT/'window_00/lattice.npz');data=dict(lattice);c=lattice['count'].reshape(int(lattice['H']),int(lattice['W']));pad=int(A.WIN_PAD_KM*1000/A.WIN_CELL);data['images']=int(c[pad:-pad,pad:-pad].sum());np.savez(A.OUT/'window_00/lattice.npz',**data)
meta=json.loads((A.OUT/'windows.json').read_text());meta['windows'][0]['images']=int(data['images']);(A.OUT/'windows.json').write_text(json.dumps(meta,indent=2))
import name_adaptive_city_windows_20260928 as display
display.build(city)
print('CITY_COMPLETE',city['name'],flush=True)
