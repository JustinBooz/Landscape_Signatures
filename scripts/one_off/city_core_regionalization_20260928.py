#!/usr/bin/env python3
"""City regionalization with padded estimation and a centered analytical core.

Photographs in the 7 km buffer contribute to adaptive estimates near the edge,
but Ward regionalization is fitted only over the centered 15 km core.  The full
merge tree is saved.  Stored K cuts are diagnostics and never define a claimed
number of city regions.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
os.environ.update(
    TOKEN_SCORES_R='256',
    TOKEN_SCORES_OUT='token_scores',
    TOKEN_SCORES_STORE='/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925',
)
import spatial_field_regions_adaptive as A

parser=argparse.ArgumentParser()
parser.add_argument('slug')
parser.add_argument('--cell',type=int,choices=(25,50),default=50)
parser.add_argument('--pilot',action='store_true',help='support-30 certification only')
args=parser.parse_args()

SOURCE=A.OUT
catalog=json.loads((SOURCE/'major_city_catalog.json').read_text())
city=next(c for c in catalog['cities'] if c['fit_slug']==args.slug)
generation=SOURCE.parent/'spatial_regions_city_core_v2_20260928'
phase='pilot' if args.pilot else 'production'
A.OUT=generation/phase/f'{args.cell}m'/args.slug
A.OUT.mkdir(parents=True,exist_ok=True)
A.WIN_CELL=float(args.cell)

# Retain the old physical support ladder while adding radii made meaningful by
# the finer grid.  Support in photographs, not cell width, determines evidence.
old_sides=[100,300,500,900,1700,3300,6500]
power_radii=list(range(0,int(1000/(2*args.cell))+1))+[16,32,64,128]
radii=sorted(set([r for r in power_radii if (2*r+1)*args.cell<=6600]+
                 [max(0,int(round((side/args.cell-1)/2))) for side in old_sides]))
A.RADII[:]=radii
A.R_MAX_WIN=max(radii)
A.BOOT_WEIGHTING='bayesian_positive'
A.WINDOW_LEVELS=[30] if args.pilot else [10,20,30,50,100,300,1000]
A.K_ALL_WIN=list(range(2,201))+list(range(225,501,25))+[600,750,1000]
A.K_MAPS_WIN=[5,10,20,50,100,200,500]

for name in ('lattice_national.npz','store'):
    link=A.OUT/name
    if not link.exists():link.symlink_to(SOURCE/name,target_is_directory=name=='store')

window=dict(window=0,center_e_km=city['center_e_km'],center_n_km=city['center_n_km'],
            images=0,name=city['name'])
A.select_windows=lambda *unused:[window]

base_regions=A.regions_for
def core_regions(tag,H,W,*rest,**kwargs):
    pad=int(round(A.WIN_PAD_KM*1000/A.WIN_CELL))
    core=np.zeros((H,W),bool)
    core[pad:H-pad,pad:W-pad]=True
    if core.sum()!=round(A.WIN_KM*1000/A.WIN_CELL)**2:
        raise AssertionError((core.sum(),H,W,pad,A.WIN_CELL))
    return base_regions(tag,H,W,*rest,**kwargs,analysis_mask=core,save_tree=True)
A.regions_for=core_regions

contract=dict(
    generation='city_core_v2_20260928',phase=phase,city=city['name'],cell_m=args.cell,
    analytical_core_km=15,context_buffer_km=7,
    support_levels=A.WINDOW_LEVELS,
    physical_support_sides_m=[(2*r+1)*args.cell for r in radii],
    stored_K=A.K_ALL_WIN,robustness_K=A.K_MAPS_WIN,bootstrap=A.BOOT,
    hierarchy='Complete Ward merge tree saved at every support level.',
    spatial_resampling='20 positive exponential block weights (spatial Bayesian bootstrap); preserves the analytical domain while varying 500 m block influence.',
    parallel_variant_workers=int(os.environ.get('CITY_VARIANT_WORKERS','1')),
    missing_variant_cells='Source-holdout gaps use the main field only as a connected topological bridge and are marked unavailable before agreement scoring.',
    interpretation='Cell spacing is numerical. Effective resolution is the adaptive support-window side. K reporting limits are not scientific boundaries.',
    source_generation=str(SOURCE),
)
(A.OUT/'instrument_contract.json').write_text(json.dumps(contract,indent=2,ensure_ascii=False))
print('CITY CORE START',json.dumps(contract),flush=True)
A.windows()
print('CITY CORE COMPLETE',city['name'],args.cell,'m',flush=True)
