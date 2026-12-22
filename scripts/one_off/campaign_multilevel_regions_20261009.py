#!/usr/bin/env python3
"""Bounded national/city workers; every level is resumable and accounted for."""
import json,os,time,subprocess,threading,hashlib
from pathlib import Path
import run_multilevel_regions_20261009 as R
import multilevel_region_dispatch_20261009 as D
OUT=R.OUT;ROOT=R.ROOT;PY='/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
lock=threading.Lock();status={'model':R.MODEL,'started':time.time(),'phases':{},'interpretation':'Exploratory spatial summaries, not natural types; diagnostic status is per level.'}
if (OUT/'campaign.json').exists():
 status=json.loads((OUT/'campaign.json').read_text());assert status['model']==R.MODEL
 status['resumed']=time.time()
 for stale in ['finished','status','failed_phase']:status.pop(stale,None)
(OUT/'logs').mkdir(exist_ok=True)
def save():R.savej(OUT/'campaign.json',status)
def run_job(job,phase,gpu):
 key=f"{job['scope']}/{job['family']}_{job['level']:05d}";env=os.environ.copy();env.update(REGION_GPU=str(gpu),OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
 # Reuse independently verified immutable primaries without launching another
 # Python runner or rereading gigabytes of unchanged arrays on every restart.
 dest=R.jobdir(job);verified=dest/'DELIVERY_VERIFIED.json'
 if phase=='primary' and verified.exists():
  import verify_multilevel_region_delivery_20261009 as V
  previous=json.loads(verified.read_text());snapshot=previous.get('resume_fingerprint')
  if (previous.get('complete') and previous.get('schema')==V.SCHEMA and snapshot
      and previous.get('binding')==R.binding(job)
      and previous.get('verification_code_sha256')==V.sha(V.__file__)
      and V.fingerprint(snapshot)==snapshot):
   with lock:
    record=status['phases'][phase].setdefault(key,{'finished':previous['verified_at_unix']})
    record.update(status='complete',returncode=0,checkpoint_reused=True,revalidated=time.time());save()
   return 0
 # Full2112 Zurich benchmark: identical float32 fields, 4.64x field speedup.
 # Both city workers share the small-memory GPU0 path; GPU1 remains available
 # for the other lane. National Gaussian routing retains its two-card plan.
 if job['scope'].startswith('city-') and job['family']=='adaptive':env['REGION_BACKEND']=os.environ.get('REGION_CITY_BACKEND','cuda:0')
 cmd=[PY,'-u','scripts/one_off/run_multilevel_regions_20261009.py','one','--scope',job['scope'],'--family',job['family'],'--level',str(job['level'])]
 if phase=='diagnostics':
  receipt=json.loads((OUT/'DIAGNOSTIC_RUNNER_READY.json').read_text())
  driver=ROOT/'scripts/one_off/run_multilevel_region_diagnostics_v2_20261009.py'
  assert receipt['complete'] and hashlib.sha256(driver.read_bytes()).hexdigest()==receipt['diagnostic_code_sha256'],'Diagnostic driver differs from its checked version'
  import watch_multilevel_region_diagnostics_20261009 as W
  previous=W.current_verified(dest)
  if (previous is not None and previous.get('binding')==R.binding(job)
      and previous.get('diagnostic_binding',{}).get('diagnostic_code_sha256')==receipt['diagnostic_code_sha256']):
   with lock:
    record=status['phases'][phase].setdefault(key,{'finished':previous['finished_unix']})
    record.update(status='complete',returncode=0,checkpoint_reused=True,revalidated=time.time());save()
   return 0
  cmd[2]=str(driver);cmd.append('--diagnostic')
 with lock:status['phases'][phase][key]={'status':'running','started':time.time()};save()
 with (OUT/'logs'/f"{job['scope']}_{job['family']}_{job['level']:05d}_{phase}.log").open('a') as log:r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 dest=R.jobdir(job);unavailable=(dest/'UNAVAILABLE.json').exists()
 if r.returncode==0 and not unavailable and phase=='primary':
  with (OUT/'logs'/f"{job['scope']}_{job['family']}_{job['level']:05d}_package.log").open('a') as log:
   r=subprocess.run([PY,'-u','scripts/one_off/package_multilevel_regions_20261009.py',str(dest)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 with lock:
  status['phases'][phase][key]={'status':'unavailable' if unavailable else 'complete' if r.returncode==0 else 'failed','returncode':r.returncode,'finished':time.time()};save()
 print(json.dumps(dict(phase=phase,job=key,**status['phases'][phase][key])),flush=True)
 return r.returncode

def main():
 assert (OUT/'READY.json').exists()
 jobs=R.jobs();priority=[j for j in jobs if (j['scope']=='national' and j['family']=='adaptive' and j['level']==100) or (j['scope']=='city-zurich' and j['level']==30)]
 jobs=priority+[j for j in jobs if j not in priority]
 city_workers=int(os.environ.get('REGION_CITY_WORKERS','4'))
 D.phase_batches(jobs,'diagnostics',city_workers) # Validate limits and unique identities before any dispatch.
 status['dispatch']={'version':'shared-queue-national2-city4-v1','city_workers':city_workers,'national_workers':2,
                     'city_backend':os.environ.get('REGION_CITY_BACKEND','cuda:0'),
                     'campaign_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     'dispatch_code_sha256':hashlib.sha256(Path(D.__file__).read_bytes()).hexdigest(),
                     'order':'primary, national diagnostics, city support30 diagnostics, other city diagnostics',
                     'batches':[]}
 for phase in ['primary','diagnostics']:
  status['phases'].setdefault(phase,{});save()
  failures=0
  for batch in D.phase_batches(jobs,phase,city_workers):
   batch_record={'phase':phase,'name':batch.name,'workers':batch.workers,'jobs':len(batch.jobs),
                 'status':'running','started':time.time()}
   status['dispatch']['batches'].append(batch_record);status['dispatch']['active_batch']=batch.name;save()
   result=D.run_batch(batch,run_job)
   with lock:
    for outcome in result.exceptions:
     status['phases'][phase][outcome.key]={'status':'failed','returncode':None,'error':outcome.exception,'finished':time.time()}
    failures+=result.failure_count
    batch_record.update(status='failed' if result.failure_count else 'complete',failures=result.failure_count,finished=time.time())
    status['dispatch']['active_batch']=None;save()
  if failures:status['failed_phase']=phase;save();raise SystemExit(f'{failures} failed levels; retained all completed work')
 # Paired500m/1km national Gaussian comparison is additional resolution evidence.
 path=ROOT/'scripts/one_off/compare_multilevel_region_resolution_20261009.py'
 if path.exists():
  status['resolution']={'status':'running','started':time.time()};save()
  with (OUT/'logs/resolution.log').open('a') as log:r=subprocess.run([PY,'-u',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  status['resolution']={'status':'complete' if r.returncode==0 else 'failed','returncode':r.returncode,'finished':time.time()};save()
  if r.returncode:raise SystemExit(r.returncode)
 status['finished']=time.time();status['status']='complete';save()
if __name__=='__main__':main()
