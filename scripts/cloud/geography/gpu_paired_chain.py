"""Preserve one current checkpoint, adopt the other fit, then GPU-execute all Schwarz solves."""
import argparse,datetime,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,traceback,shutil
W=pathlib.Path('/workspace');H=W/'handoff';R=pathlib.Path('/home/jubooz/landscape_signatures');OUT=W/'fine_20261006'
ap=argparse.ArgumentParser();ap.add_argument('--role',choices=['primary','secondary'],required=True);a=ap.parse_args()
assignment=json.loads((H/'parallel_assignment.json').read_text());active=False
state=dict(state='preflight',pid=os.getpid(),role=a.role,pod=assignment['pods'][a.role],assigned=assignment['lengths'][a.role],completed=[],scientific_gates='unchanged')

def save():
 state['updated_unix']=time.time()
 paths=[W/'gpu_transition_status.json']+([W/'optimized_chain_status.json',W/'paired_chain_status.json'] if active else [])
 for p in paths:
  tmp=p.with_suffix('.gpu.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(p)

def proc(pid,token):
 try:
  p=pathlib.Path(f'/proc/{pid}');s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return s[19] if s[0]!='Z' and token.encode() in (p/'cmdline').read_bytes() else None
 except FileNotFoundError:return None

def remaining():
 b=assignment['budget']
 return min(datetime.datetime.fromisoformat(b[k]).timestamp() for k in ['combined_collection_deadline_utc','fallback_stop_utc','user_completion_deadline_utc'])-time.time()

def accepted(length,n):
 s=json.loads((OUT/'status.json').read_text());fits=[x for x in s['steps'] if x.get('step')=='fit']
 assert s['state']=='complete' and len(fits)==n,(s['state'],len(fits),n)
 sys.path.insert(0,str(R/'graph_pipeline'))
 from explanatory_axes.multilevel.store import same_identity
 for f in fits:
  assert float(f['length'])==float(length)
  r=json.loads((OUT/'fits'/f['key']/'result.json').read_text());v=r.get('verification') or {}
  assert r['solver_converged'] is True and r['solver_status']=='converged' and v['passed'] is True
  assert all(v['checks'].values()) and math.isfinite(v['streamed_residual']) and 0<=v['streamed_residual']<=1e-10
  assert math.isfinite(v['objective_gap']) and abs(v['objective_gap'])<=1e-9
  assert all(same_identity(r['files'][k]) for k in ['head','losses'])
 (OUT/f'status_{float(length)}_completed.json').write_text(json.dumps(s,indent=2));state['completed'].append(float(length));save()

def main():
 global active
 own=open(H/'gpu_transition.lock','w');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
 approval=json.loads((H/'gpu_schwarz_approval.json').read_text());assert approval['approved']
 for p,want in {**assignment['runtime_sha'],**approval['files']}.items():
  assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==want,p
 old=json.loads((W/'optimized_chain_status.json').read_text());pid=old['pid'];child=old['child_pid']
 assert old['role']==a.role and proc(pid,'paired_chain.py')
 token='cholesky_entry_20261006.py' if a.role=='primary' else 'optimized_entry_reviewed_20261006.py'
 born=proc(child,token);assert born
 owner=open(H/'optimized_chain.lock','w');resume=None
 if a.role=='secondary':
  s=json.loads((OUT/'status.json').read_text());row=[r for r in s['steps'] if r.get('step')=='fit'][-1]
  ck=next((OUT/'fits'/row['key']).glob('fit_state.*.pt'));mtime=ck.stat().st_mtime_ns
  state.update(state='waiting_for_checkpoint',length=old['length'],source_checkpoint=str(ck));save()
  while time.time()-ck.stat().st_mtime>30 and ck.stat().st_mtime_ns<=mtime:
   assert proc(child,token)==born,'Fit ended before transition; re-evaluate'
   assert remaining()>0,'Budget exhausted'
   time.sleep(1)
  os.kill(child,signal.SIGSTOP)
  try:
   import torch
   snap=H/'gpu_schwarz_resume.pt';shutil.copy2(ck,snap)
   z=torch.load(snap,map_location='cpu',weights_only=True)
   assert z['phase']=='stats' and z['cycle']>0,'Only completed ordinary cycles may transition'
   assert z['identity']['settings']['large']['preconditioner']=='schwarz'
   assert z['identity']['settings']['large']['precision']=='float64'
   digest=hashlib.sha256(snap.read_bytes()).hexdigest()
   resume=dict(key=z['key'],cycle=z['cycle'],checkpoint=str(ck),snapshot=str(snap),sha256=digest)
   state.update(state='snapshot_preserved',resume=resume);save()
  except BaseException:
   os.kill(child,signal.SIGCONT);raise
 os.kill(pid,signal.SIGTERM)
 for _ in range(30):
  try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:time.sleep(1)
 else:
  if resume:os.kill(child,signal.SIGCONT)
  raise RuntimeError('Old controller ownership did not release')
 active=True
 if resume:
  os.kill(child,signal.SIGTERM);os.kill(child,signal.SIGCONT)
  for _ in range(30):
   if proc(child,token)!=born:break
   time.sleep(1)
  else:raise RuntimeError('Old child still running; refuse duplicate')
 state.update(state='adopting_running_length' if not resume else 'checkpoint_preserved',length=old['length'],child_pid=child,
              child_log=old['child_log'],command=old['command'],execution_adapter=approval);save()
 schedule=json.loads((R/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/geographic_production/head_screen/schedule.json').read_text())
 if not resume:
  while proc(child,token)==born:
   if remaining()<=0:os.kill(child,signal.SIGTERM);raise RuntimeError('Budget collection deadline reached')
   time.sleep(5)
  accepted(old['length'],len(schedule['ridges']))
 for length in assignment['lengths'][a.role]:
  if float(length) in state['completed']:continue
  assert remaining()>0,'Budget exhausted'
  logpath=W/f'fine_gpu_{float(length)}.log'
  args=['python','-u',str(H/'gpu_entry.py'),str(R/'scripts/cloud/geography/fine_lengths_run.py'),'--out',str(OUT),'--lengths',str(float(length)),
        '--device','cuda:0','--threads','20','--block-mib','512','--no-ram','--hours',str(remaining()/3600)]
  env=os.environ.copy();env.update(OMP_NUM_THREADS='20',MKL_NUM_THREADS='20',NUMBA_NUM_THREADS='20',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='2',GEO_CSR_CACHE_GIB='8')
  if resume:
   env.update(GEO_GPU_EXPECT_CHECKPOINT_KEY=resume['key'],GEO_GPU_EXPECT_CYCLE=str(resume['cycle']))
  with logpath.open('a') as log:
   p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
   state.update(state='running',length=float(length),child_pid=p.pid,child_log=str(logpath),command=args);save()
   while p.poll() is None:
    if remaining()<=0:p.terminate();raise RuntimeError('Budget collection deadline reached; STOP paid pods')
    time.sleep(5)
  assert p.returncode==0,f'Child exit{p.returncode}; inspect{logpath}'
  accepted(length,len(schedule['ridges']));resume=None
 state.update(state='assigned_screen_complete',next_required='other screen and adaptive/joint campaign');state.pop('child_pid',None);save()

if __name__=='__main__':
 try:main()
 except BaseException as e:state.update(state='blocked_or_failed',error=str(e),traceback=traceback.format_exc());save();raise
