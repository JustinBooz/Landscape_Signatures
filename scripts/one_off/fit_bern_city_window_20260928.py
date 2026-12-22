"""Run the unchanged adaptive-window instrument at Bern's official settlement anchor."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
os.environ['TOKEN_SCORES_R']='256';os.environ['TOKEN_SCORES_OUT']='token_scores';os.environ['TOKEN_SCORES_STORE']='/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925'
import spatial_field_regions_adaptive as A
import numpy as np
parent=A.OUT;A.OUT=parent/'city_centered_fits/bern';A.OUT.mkdir(parents=True,exist_ok=True)
for name in ['lattice_national.npz','store']:
 p=A.OUT/name
 if not p.exists():p.symlink_to(parent/name,target_is_directory=name=='store')
r=json.loads((parent/'city_center_queries.json').read_text())['Bern'];m=r['matches'];assert len(m)==1;a=m[0]['attrs'];cx=a['y'];cy=a['x'];assert 2500000<cx<2700000 and 1100000<cy<1300000
L=np.load(parent/'lattice_national.npz');H=int(L['H']);W=int(L['W']);yy,xx=np.mgrid[:H,:W];mask=(abs(A.E0*1000+(xx+.5)*A.NAT_CELL-cx)<7500)&(abs(A.N0*1000+(yy+.5)*A.NAT_CELL-cy)<7500)
count=np.load(parent/'store/count.npy',mmap_mode='r');w=dict(window=0,center_e_km=cx/1000,center_n_km=cy/1000,images=float(count.reshape(H,W)[mask].sum()),name='Bern',center_source=r['query_url'],center_feature_id=m[0]['id'],initial_image_count_note='500 m national-bin estimate; replaced by exact core count after fit')
A.select_windows=lambda count,H,W:[w]
A.windows()
lattice=np.load(A.OUT/'window_00/lattice.npz');data=dict(lattice);c=lattice['count'].reshape(int(lattice['H']),int(lattice['W']));pad=int(A.WIN_PAD_KM*1000/A.WIN_CELL);data['images']=int(c[pad:-pad,pad:-pad].sum());np.savez(A.OUT/'window_00/lattice.npz',**data)
meta=json.loads((A.OUT/'windows.json').read_text());meta['windows'][0]['images']=int(data['images']);meta['windows'][0]['image_count_note']='Exact sum of 100 m cells in the aligned 15 km core';(A.OUT/'windows.json').write_text(json.dumps(meta,indent=2))
print('Bern city-centred fit complete',flush=True)
