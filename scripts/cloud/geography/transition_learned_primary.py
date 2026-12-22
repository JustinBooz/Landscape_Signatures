"""One-shot transition of the owned primary at a fully protected atomic checkpoint."""
import datetime,hashlib,json,shlex,subprocess,time
from pathlib import Path
B=Path('/home/jubooz/landscape_signatures/v2_data/mlaxes_h200_20261005');ST=B/'learned_stage';SSH=json.loads((B/'transfer/ssh_argv.json').read_text())
POD='s8eqs9n3jrr63x';CTRL=912464;CHILD=909196
CUT=datetime.datetime.fromisoformat('2026-10-06T21:37:58.138787+00:00').timestamp()
CK='/workspace/fine_20261006/fits/c8ccda0b5b421ca04ef2468d0d1a0130d50e61b02495fff204a14d70b3d39c4d'
SNAP='/workspace/handoff/learned_resume.pt'
def remote(code,timeout=40):
 r=subprocess.run(SSH+['python -c '+shlex.quote(code)],capture_output=True,text=True,check=True,timeout=timeout);return json.loads(r.stdout)
def save(x):
 p=ST/'primary_transition.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**x),indent=2));t.replace(p)
def download(rec):
 dest=Path('/media/jubooz/Data_1/cloud_axis_structure_20261006/priority_checkpoints')/POD/'learned_transition';dest.mkdir(parents=True,exist_ok=True);p=dest/(rec['sha256']+'.pt')
 subprocess.run(['rsync','-t','-e',shlex.join(SSH[:-1]),SSH[-1]+':'+SNAP,str(p)],check=True,capture_output=True,timeout=120)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['sha256'];rec['local']=str(p);(ST/'primary_preserved_verified.json').write_text(json.dumps(rec,indent=2));return rec
common=f"""import os,json,pathlib,torch,hashlib,time,signal,subprocess
ctrl={CTRL};child={CHILD};ckfiles=list(pathlib.Path({CK!r}).glob('fit_state.*.pt'));ck=max(ckfiles,key=lambda p:p.stat().st_mtime) if ckfiles else None;snap=pathlib.Path({SNAP!r})
def alive(pid,token):
 p=pathlib.Path(f'/proc/{{pid}}');return p.exists() and p.joinpath('stat').read_text().rsplit(')',1)[1].split()[0]!='Z' and token.encode() in p.joinpath('cmdline').read_bytes()
"""
try:
 while True:
  assert time.time()<CUT,'collection deadline reached before transition'
  z=remote(common+"assert alive(ctrl,'learned_chain.py') and alive(child,'window_entry.py');z=torch.load(ck,map_location='cpu',weights_only=True) if ck else dict(cycle=0,phase='waiting_for_start_confirmation',key=None);print(json.dumps(dict(cycle=z['cycle'],phase=z['phase'],key=z['key'],mtime=ck.stat().st_mtime if ck else None)))")
  save(dict(state='waiting_for_completed_checkpoint',checkpoint=z))
  if z['cycle']>=1 and z['phase'] in ('stats','final'):break
  time.sleep(20)
 code=common+"""assert alive(ctrl,'learned_chain.py') and alive(child,'window_entry.py')
if snap.exists():snap.unlink()
os.link(ck,snap)
z=torch.load(snap,map_location='cpu',weights_only=True);assert z['cycle']>=1
print(json.dumps(dict(cycle=z['cycle'],phase=z['phase'],key=z['key'],sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),source=str(ck))))
"""
 rec=download(remote(code));save(dict(state='protected_checkpoint_ready',checkpoint=rec))
 # Both process identities are checked before either signal; stop only the owned jobs.
 remote(common+"""assert alive(ctrl,'learned_chain.py') and alive(child,'window_entry.py')
os.kill(ctrl,signal.SIGTERM);os.kill(child,signal.SIGTERM)
for _ in range(100):
 if not alive(ctrl,'learned_chain.py') and not alive(child,'window_entry.py'):break
 time.sleep(.2)
else:raise RuntimeError('jobs did not exit; do not launch duplicate')
print(json.dumps({'stopped_old_jobs':True}))
""")
 # Preserve any additional atomic progress that completed before the signals.
 rec=download(remote(common+"""if snap.exists():snap.unlink()
os.link(ck,snap);z=torch.load(snap,map_location='cpu',weights_only=True)
print(json.dumps(dict(cycle=z['cycle'],phase=z['phase'],key=z['key'],sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),source=str(ck))))
"""))
 code=common+f"""assert not alive(ctrl,'learned_chain.py') and not alive(child,'window_entry.py')
a=json.loads(pathlib.Path('/workspace/handoff/learned_approval.json').read_text());assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in a['files'].items())
f=open('/workspace/learned_chain.log','ab');p=subprocess.Popen(['python','-u','/workspace/handoff/learned_chain.py','--role','primary','--length','1024','--resume-key',{rec['key']!r},'--resume-cycle',{str(rec['cycle'])!r}],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(controller=p.pid)))
"""
 launched=remote(code);save(dict(state='launched',checkpoint=rec,**launched));print(json.dumps(launched),flush=True)
except Exception as e:save(dict(state='failed_requires_attention',error=str(e)));raise
