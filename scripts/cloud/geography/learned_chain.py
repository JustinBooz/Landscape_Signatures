"""Preserve one current checkpoint, adopt the other fit, then GPU-execute all Schwarz solves."""
import argparse,datetime,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,traceback,shutil
W=pathlib.Path('/workspace');H=W/'handoff';R=pathlib.Path('/home/jubooz/landscape_signatures');OUT=W/'fine_20261006'
ap=argparse.ArgumentParser();ap.add_argument('--role',choices=['primary','secondary'],required=True);ap.add_argument('--adopt',type=int);ap.add_argument('--length',type=float,required=True);ap.add_argument('--resume-key');ap.add_argument('--resume-cycle',type=int);a=ap.parse_args()
assignment=json.loads((H/'parallel_assignment.json').read_text());active=False
state=dict(state='preflight',pid=os.getpid(),role=a.role,pod=assignment['pods'][a.role],assigned=assignment['lengths'][a.role],completed=[],scientific_gates='unchanged')

def save():
 state['updated_unix']=time.time()
 paths=[W/'learned_transition_status.json']+([W/'optimized_chain_status.json',W/'paired_chain_status.json'] if active else [])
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
 own=open(H/'learned_transition.lock','w');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
 approval=json.loads((H/'learned_approval.json').read_text());assert approval['approved']
 for p,want in {**assignment['runtime_sha'],**approval['files']}.items():
  assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==want,p
 owner=open(H/'optimized_chain.lock','w');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
 active=True;resume=None
 state['completed']=[4096.0] if a.role=='primary' else []
 if a.adopt:
  birth=proc(a.adopt,'entry.py')
  assert birth,'Adopted child is not alive'
  state.update(state='adopting_current_fit',length=a.length,child_pid=a.adopt,child_log=str(W/f'fine_accelerated_{a.length}.log'));save()
  while proc(a.adopt,'entry.py')==birth:
   if remaining()<=0:
    os.kill(a.adopt,signal.SIGTERM);raise RuntimeError('Budget collection deadline reached; STOP paid pods')
   time.sleep(5)
  schedule=json.loads((R/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/geographic_production/head_screen/schedule.json').read_text())
  accepted(a.length,len(schedule['ridges']))
 schedule=json.loads((R/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/geographic_production/head_screen/schedule.json').read_text())
 for length in assignment['lengths'][a.role]:
  if float(length) in state['completed']:continue
  assert remaining()>0,'Budget exhausted'
  logpath=W/f'fine_accelerated_{float(length)}.log'
  args=['python','-u',str(H/'learned_entry.py'),str(R/'scripts/cloud/geography/fine_lengths_run.py'),'--out',str(OUT),'--lengths',str(float(length)),
        '--device','cuda:0','--threads','20','--block-mib','512','--no-ram','--hours',str(remaining()/3600)]
  if float(length)==1024.0:args.extend(['--verify-chunk','2048'])
  env=os.environ.copy();env.update(OMP_NUM_THREADS='20',MKL_NUM_THREADS='20',NUMBA_NUM_THREADS='20',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='2',GEO_CSR_CACHE_GIB='8')
  if a.resume_key:
   env.update(GEO_GPU_EXPECT_CHECKPOINT_KEY=a.resume_key,GEO_GPU_EXPECT_CYCLE=str(a.resume_cycle))
  with logpath.open('a') as log:
   p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
   state.update(state='running',length=float(length),child_pid=p.pid,child_log=str(logpath),command=args);save()
   while p.poll() is None:
    if remaining()<=0:p.terminate();raise RuntimeError('Budget collection deadline reached; STOP paid pods')
    time.sleep(5)
  assert p.returncode==0,f'Child exit{p.returncode}; inspect{logpath}'
  accepted(length,len(schedule['ridges']));a.resume_key=None
 state.update(state='assigned_screen_complete',next_required='other screen and adaptive/joint campaign');state.pop('child_pid',None);save()

if __name__=='__main__':
 try:main()
 except BaseException as e:state.update(state='blocked_or_failed',error=str(e),traceback=traceback.format_exc());save();raise
