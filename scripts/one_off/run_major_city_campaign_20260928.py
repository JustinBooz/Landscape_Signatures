"""Bounded workers; every heavy fit enters the existing memory gate. Restart-safe."""
from pathlib import Path
import json,os,subprocess,time
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive';PY='/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
cities=json.loads((OUT/'major_city_catalog.json').read_text())['cities'];logs=ROOT/'v2_data/logs/major_cities_20260928';logs.mkdir(exist_ok=True);status={}
# Bern was dispatched separately before this full roster was resolved.
priority=['geneve','basel','lausanne','lugano','luzern','st-gallen','biel-bienne','thun']
new=[x for x in cities if x['state']=='needs_fit' and x['fit_slug']!='bern'];new.sort(key=lambda x:priority.index(x['fit_slug']) if x['fit_slug'] in priority else len(priority))
def one(c):
 env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',SETTLE_S='60',PYTHONUNBUFFERED='1')
 with (logs/(c['fit_slug']+'.log')).open('a') as f:
  result=subprocess.run(['bash',str(ROOT/'scripts/one_off/_gated_run.sh'),'40','city-'+c['fit_slug'],PY,str(ROOT/'scripts/one_off/fit_major_city_window_20260928.py'),c['fit_slug']],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 return c['fit_slug'],result.returncode
with ThreadPoolExecutor(max_workers=5) as ex:
 for future in as_completed([ex.submit(one,c) for c in new]):
  name,code=future.result();status[name]=dict(returncode=code,finished=time.time());(OUT/'city_campaign_execution.json').write_text(json.dumps(status,indent=2));print(name,code,flush=True);subprocess.run([PY,str(ROOT/'scripts/one_off/publish_major_city_atlas_20260928.py'),'--build-ready'],cwd=ROOT,check=True)
print('CAMPAIGN_WORKERS_FINISHED',flush=True)
