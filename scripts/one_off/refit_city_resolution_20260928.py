"""Separate, resumable city-centred adaptive fit; preserve original generations.

Grid spacing is a numerical evaluation parameter, not effective resolution.
Uses original 256 directions, support ladder, K ladder and all robustness checks.
"""
import os,sys,json,argparse,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
os.environ.update(TOKEN_SCORES_R='256',TOKEN_SCORES_OUT='token_scores',TOKEN_SCORES_STORE='/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925')
import spatial_field_regions_adaptive as A
import numpy as np
p=argparse.ArgumentParser();p.add_argument('slug');p.add_argument('--cell',type=int,default=25);args=p.parse_args()
assert args.cell in (25,50,100)
parent=A.OUT;catalog_path=parent/'major_city_catalog.json';catalog=json.loads(catalog_path.read_text());city=next(c for c in catalog['cities'] if c['fit_slug']==args.slug)
A.OUT=parent/f'city_resolution_{args.cell}m'/args.slug;A.OUT.mkdir(parents=True,exist_ok=True)
A.WIN_CELL=float(args.cell)
# Preserve approximately the old physical support-window ladder, adding finer windows.
old_sides=[100,300,500,900,1700,3300,6500]
radii=sorted(set([0,1,2]+[max(0,int(round((s/args.cell-1)/2))) for s in old_sides]))
A.RADII[:]=radii;A.R_MAX_WIN=max(radii)
for name in ['lattice_national.npz','store']:
 path=A.OUT/name
 if not path.exists():path.symlink_to(parent/name,target_is_directory=name=='store')
w=dict(window=0,center_e_km=city['center_e_km'],center_n_km=city['center_n_km'],images=0,name=city['name'])
A.select_windows=lambda *unused:[w]
contract=dict(city=city['name'],cell_m=args.cell,core_km=15,pad_km=7,physical_support_sides_m=[(2*r+1)*args.cell for r in radii],original_support_sides_m=old_sides,levels=A.LEVELS[:4],K=A.K_ALL_WIN,bootstrap=A.BOOT,note='Exact original adaptive computation from photograph scores at new grid spacing; no label interpolation or satellite-driven boundaries. Grid is numerical spacing, not measured accuracy. Compare 50 and 25 m before making resolution claims.')
(A.OUT/'resolution_contract.json').write_text(json.dumps(contract,indent=2))
print('START',contract,flush=True)
if not (A.OUT/'windows_complete.json').exists():A.windows()
lattice=np.load(A.OUT/'window_00/lattice.npz');data=dict(lattice);counts=lattice['count'].reshape(int(lattice['H']),int(lattice['W']));pad=round(7000/args.cell);data['images']=int(counts[pad:-pad,pad:-pad].sum());np.savez(A.OUT/'window_00/lattice.npz',**data)
# Publish only completed generations. Reload catalog to preserve concurrent new state.
catalog=json.loads(catalog_path.read_text());c=next(c for c in catalog['cities'] if c['fit_slug']==args.slug)
c.setdefault('previous_source_tags',[])
if c['source_tag'] not in c['previous_source_tags']:c['previous_source_tags'].append(c['source_tag'])
c.update(source_tag=str((A.OUT/'window_00').relative_to(parent)),state='refined_city_field',widths_km=[15,10,5],lattice_cell_m=args.cell,field_assignment_rule='Own city-centred 15 km core plus 7 km context; complete at all three view widths.')
tmp=catalog_path.with_suffix('.resolution.tmp');tmp.write_text(json.dumps(catalog,indent=2,ensure_ascii=False));tmp.replace(catalog_path)
import name_adaptive_city_windows_20260928 as V
V.build(c)
print('REFINEMENT_COMPLETE',city['name'],args.cell,flush=True)
