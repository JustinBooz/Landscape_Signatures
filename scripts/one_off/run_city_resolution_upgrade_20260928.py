"""Finish missing 15 km coverage; measure finer grids sequentially through memory gate."""
import subprocess,os,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive';PY='/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python';logs=ROOT/'v2_data/logs/city_resolution_20260928';logs.mkdir(parents=True,exist_ok=True)
catalog=json.loads((OUT/'major_city_catalog.json').read_text());jobs=[]
for c in catalog['cities']:
 if c['state']!='existing_field':continue
 z=np.load(OUT/c['source_tag']/'lattice.npz');x=c['center_e_km']*1000;y=c['center_n_km']*1000
 margin=min(x-7500-float(z['x0']),y-7500-float(z['y0']),float(z['x0'])+int(z['W'])*float(z['cell'])-x-7500,float(z['y0'])+int(z['H'])*float(z['cell'])-y-7500)
 if margin<0:jobs.append((c['fit_slug'],100,40))
# A bounded paired numerical-resolution assessment before multiplying all-city work.
jobs=[('zurich',50,55)]+[j for j in jobs if j[0]!='zurich']+[('zurich',25,100)]
status=dict(jobs=[dict(city=s,cell_m=c,memory_gate_gb=g,status='queued') for s,c,g in jobs],note='15 km coverage repairs followed by 50/25 m Zurich resolution comparison; further fine-grid rollout depends on measured compute and boundary sensitivity, not assumed accuracy.')
def save():(OUT/'city_resolution_upgrade_status.json').write_text(json.dumps(status,indent=2))
save()
for job in status['jobs']:
 env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',SETTLE_S='60',PYTHONUNBUFFERED='1')
 job['status']='gated_or_running';save()
 with (logs/f'{job["city"]}_{job["cell_m"]}m.log').open('a') as log:
  r=subprocess.run(['bash',str(ROOT/'scripts/one_off/_gated_run.sh'),str(job['memory_gate_gb']),'city-resolution-'+job['city'],PY,str(ROOT/'scripts/one_off/refit_city_resolution_20260928.py'),job['city'],'--cell',str(job['cell_m'])],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 job['status']='complete' if r.returncode==0 else 'failed';job['returncode']=r.returncode;save()
 subprocess.run([PY,str(ROOT/'scripts/one_off/publish_major_city_atlas_20260928.py'),'--build-ready'],cwd=ROOT,check=True)
 if r.returncode:raise SystemExit(r.returncode)
