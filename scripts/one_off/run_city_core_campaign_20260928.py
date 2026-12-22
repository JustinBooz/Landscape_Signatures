#!/usr/bin/env python3
"""Resumable all-city campaign for the certified city-core instrument."""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive'
GEN=SOURCE.parent/'spatial_regions_city_core_v2_20260928'
PY='/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'

ap=argparse.ArgumentParser()
ap.add_argument('--cell',type=int,choices=(25,50),required=True)
args=ap.parse_args()
catalog=json.loads((SOURCE/'major_city_catalog.json').read_text())
cities=catalog['cities']
status_path=GEN/'campaign_status.json'
logs=ROOT/'v2_data/logs/city_core_v2_20260928'
logs.mkdir(parents=True,exist_ok=True)

def complete(city):
    p=GEN/'production'/f'{args.cell}m'/city['fit_slug']/'windows_complete.json'
    return p.exists()

status=dict(
    generation='city_core_v2_20260928',cell_m=args.cell,total=len(cities),
    completed=sum(complete(c) for c in cities),started=time.time(),cities={},
    note='Each city has its own centered 15 km hierarchy. The 7 km buffer supplies estimates only. Complete merge trees retained.',
)
if status_path.exists():
    old=json.loads(status_path.read_text())
    if old.get('cell_m')==args.cell:status['cities'].update(old.get('cities',{}))
status_path.parent.mkdir(parents=True,exist_ok=True)
def save():
    status['completed']=sum(complete(c) for c in cities)
    tmp=status_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(status,indent=2,ensure_ascii=False));tmp.replace(status_path)
save()

pending=[c for c in cities if not complete(c)]
workers=3 if args.cell==50 else 1
gate=50 if args.cell==50 else 100
def one(city):
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               CITY_VARIANT_WORKERS='4',SETTLE_S='60',PYTHONUNBUFFERED='1')
    command=['bash',str(ROOT/'scripts/one_off/_gated_run.sh'),str(gate),
             f'city-core-{city["fit_slug"]}-{args.cell}m',PY,
             str(ROOT/'scripts/one_off/city_core_regionalization_20260928.py'),
             city['fit_slug'],'--cell',str(args.cell)]
    with (logs/f'{city["fit_slug"]}_{args.cell}m.log').open('a') as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return city['fit_slug'],result.returncode

with ThreadPoolExecutor(max_workers=workers) as pool:
    futures={pool.submit(one,c):c for c in pending}
    for future in as_completed(futures):
        slug,code=future.result()
        status['cities'][slug]=dict(returncode=code,finished=time.time())
        save()
        subprocess.run([PY,str(ROOT/'scripts/one_off/publish_city_core_atlas_20260928.py'),
                        '--cell',str(args.cell)],cwd=ROOT,check=True)
        print(slug,code,status['completed'],'/',len(cities),flush=True)
status['finished']=time.time();save()
print('CITY CORE CAMPAIGN FINISHED',status['completed'],'/',len(cities),flush=True)
