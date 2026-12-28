"""Generated entry and pure retained-receipt checks; no actual source access."""
from copy import deepcopy
import hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
from unittest.mock import patch
import pytest
from . import reconstruction_integrity as I
from . import reconstruction_integrity_actual as A
from .test_reconstruction_integrity import fixture,put
EVIDENCE=A.ROOT/'integrity_actual_v1'
spec=importlib.util.spec_from_file_location('p0_owned_launcher',EVIDENCE/'launcher.py');L=importlib.util.module_from_spec(spec);spec.loader.exec_module(L)
ENV={**os.environ,**A.ENV}
def make(tmp_path):
 f=fixture(tmp_path,chunk_crossing=True);a=A.proposal(f[0]['output_parent'],fixture_plan=f[0],fixture_receipt=f[1]);a.update(approved=True,reviewer='generated test',opaque_extent_authorized=True)
 p=tmp_path/'entry_admission.json';put(p,a);return f,p,hashlib.sha256(p.read_bytes()).hexdigest(),a
def test_end_to_end_independent_byte_oracle(tmp_path):
 f,p,h,a=make(tmp_path);end=A.run(p,h);assert end['status']=='complete_match';r=json.loads((Path(a['output'])/'result.json').read_text())
 assert r['scope']=='generated_opaque_integrity' and r['cost']['source_read_bytes']==sum(x['stat']['bytes'] for x in f[0]['files'])
 for item in r['files']:
  source=next(x for x in f[0]['files'] if x['id']==item['id']);raw=Path(source['stat']['path']).read_bytes();assert item['sha256']==hashlib.sha256(raw).hexdigest()
  for member in item['members']:assert member['sha256']==hashlib.sha256(f[4][item['id']][member['name']]).hexdigest()
 assert all(r[k] is False for k in I.CLOSED)
 with pytest.raises(FileExistsError):A.run(p,h)
@pytest.mark.parametrize('field',['approved','opaque_extent_authorized','code','runtime','authorities','closed','mode','limits','output','sha'])
def test_admission_refuses_before_source(tmp_path,field):
 f,p,h,a=make(tmp_path)
 if field=='sha':h='0'*64
 else:
  a[field]=False if field in ('approved','opaque_extent_authorized') else 'changed';put(p,a);h=hashlib.sha256(p.read_bytes()).hexdigest()
 with patch.object(I,'Sources',side_effect=AssertionError('source opened')):
  with pytest.raises((ValueError,TypeError,KeyError)):A.run(p,h)
 assert not Path(a['output'] if field!='output' else f[0]['output_parent']+'/worker').exists()
def test_actual_producer_plan_requires_exact_retained_records(tmp_path):
 # Pure producer metadata reads; refuse every syscall naming an original file.
 plan,_=A.small(A.BASE/'disabled_actual_plan.json',A.BASE_PLAN_SHA);forbidden={f['stat']['path'] for f in plan['files']};calls=[]
 def wrap(fn):
  def checked(p,*args,**kwargs):
   if isinstance(p,(str,bytes,os.PathLike)) and os.fsdecode(p) in forbidden:calls.append(str(p));raise AssertionError('actual source access')
   return fn(p,*args,**kwargs)
  return checked
 with patch.object(os,'stat',wrap(os.stat)),patch.object(os,'lstat',wrap(os.lstat)),patch.object(os,'open',wrap(os.open)):
  actual,bindings=A.actual_plan(tmp_path);a=A.proposal(tmp_path)
  assert I.validate(actual)==dict(source_bytes=1199926111,member_bytes=934690244,members=42)
  assert a['approved'] is False and a['opaque_extent_authorized'] is False
  assert actual['files']==plan['files'] and actual['sparse_reuse']==plan['sparse_reuse'] and not calls
  # No approved actual receipt is persisted. Exercise acceptance up to the
  # source boundary entirely through an in-memory admission value.
  a.update(approved=True,opaque_extent_authorized=True,reviewer='pure generated admission-boundary probe')
  original=A.small
  def mocked(p,*args,**kwargs):
   if str(p)=='/generated/memory/admission':return deepcopy(a),{'sha256':'f'*64,'stat':{}}
   return original(p,*args,**kwargs)
  with patch.object(A,'small',mocked):
   got,_=A.admitted('/generated/memory/admission','f'*64,True);assert got['plan']==actual
   a['plan']['files'][0]['stat']['inode']+=1
   with pytest.raises(ValueError,match='producer-bound'):A.admitted('/generated/memory/admission','f'*64,True)
 assert not (tmp_path/'worker').exists()
def test_generated_cannot_be_relabelled_actual(tmp_path):
 f,p,h,a=make(tmp_path);a['mode']='actual';a['fixture_receipt']=None;a['plan'].update(scope='actual_opaque_integrity',fixture_id=None);a['plan']['files'][-1]['stat']['bytes']+=1199926111-sum(x['stat']['bytes'] for x in a['plan']['files']);put(p,a);h=hashlib.sha256(p.read_bytes()).hexdigest()
 with patch.object(I,'Sources',side_effect=AssertionError('source opened')):
  with pytest.raises(ValueError,match='producer-bound'):A.run(p,h,True)
@pytest.mark.parametrize('change',['replace','malformed_interval','publication','receipt_disappearance','closure'])
def test_failure_keeps_claim_and_no_retry(tmp_path,change):
 f,p,h,a=make(tmp_path)
 if change=='replace':
  q=Path(a['plan']['files'][0]['stat']['path']);b=q.read_bytes();q.rename(q.with_suffix('.old'));q.write_bytes(b)
 if change=='malformed_interval':
  a['plan']['files'][0]['members'][1]['data_offset']=0;put(p,a);h=hashlib.sha256(p.read_bytes()).hexdigest()
 original=I.Output.write
 def write(self,name,value,limit=None):
  if change=='publication' and name=='attempt_1_end.json':raise OSError('generated publication failure')
  r=original(self,name,value,limit)
  if change=='receipt_disappearance' and name=='result.json':(self.path/'attempt_1.json').unlink()
  if change=='closure' and name=='result.json':p.write_bytes(p.read_bytes()+b' ')
  return r
 with patch.object(I.Output,'write',write):
  with pytest.raises((ValueError,OSError)):A.run(p,h)
 out=Path(a['output'])
 if change!='malformed_interval':assert (out/'attempt_1.json').exists() or change=='receipt_disappearance'
 assert not out.exists() if change=='malformed_interval' else out.exists()
 if change not in ('malformed_interval','closure'):
  with pytest.raises(FileExistsError):A.run(p,h)
def manifest(p,a):
 m=dict(version='c1_opaque_launcher_v1',mode='generated',admission=str(p),output_parent=a['plan']['output_parent'],output_parent_mount=a['plan']['output_parent_mount'],pins={str(EVIDENCE/'launcher.py'):L.small(EVIDENCE/'launcher.py')[1]},environment=A.ENV,limits=L.LIMITS)
 q=p.parent/'launcher_manifest.json';q.write_bytes(L.enc(m));return q,m
def launch(q,h):
 cmd=['/usr/bin/time','-f','P0_WHOLE wall_seconds=%e user_seconds=%U system_seconds=%S max_rss_kib=%M read_blocks=%I write_blocks=%O exit=%x','/usr/bin/timeout','--signal=TERM','--kill-after=5s','30s',sys.executable,str(EVIDENCE/'launcher.py'),'--manifest',str(q),'--manifest-sha',hashlib.sha256(q.read_bytes()).hexdigest(),'--admission-sha',h]
 r=subprocess.run(cmd,cwd=L.REPO,env=ENV,capture_output=True,timeout=36)
 (q.parent/('external_result_'+str(len(list(q.parent.glob('external_result_*'))))+'.json')).write_bytes(L.enc(dict(exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode())))
 return r
def test_complete_external_one_attempt(tmp_path):
 f,p,h,a=make(tmp_path);q,m=manifest(p,a);r=launch(q,h);assert r.returncode==0,r.stderr
 e=json.loads((Path(a['plan']['output_parent'])/'external/end.json').read_text());assert e['status']=='complete_match' and e['worker_exit']==0 and e['reads_with_tail_reserve_bytes']<6<<30
 assert b'P0_WHOLE' in r.stderr and b'exit=0' in r.stderr
 assert launch(q,h).returncode!=0
@pytest.mark.parametrize('bad',['disabled','sha','pin','overlap'])
def test_external_prewrite_rejects(tmp_path,bad):
 f,p,h,a=make(tmp_path);q,m=manifest(p,a)
 if bad=='disabled':a['approved']=False;put(p,a);h=hashlib.sha256(p.read_bytes()).hexdigest()
 if bad=='sha':h='0'*64
 if bad=='pin':m['pins'][str(EVIDENCE/'launcher.py')]['sha256']='0'*64
 if bad=='overlap':a['plan']['files'][0]['stat']['path']=a['plan']['output_parent']+'/external/unsafe';put(p,a);h=hashlib.sha256(p.read_bytes()).hexdigest()
 q.write_bytes(L.enc(m));assert launch(q,h).returncode!=0;assert not (Path(a['plan']['output_parent'])/'external').exists()
@pytest.mark.parametrize('target',['directory','log','receipt'])
def test_external_identity_and_cap(tmp_path,target):
 o=L.Owned(tmp_path,L.directory(tmp_path))
 try:
  o.write('claim.json',{'ok':True});o.open_logs()
  if target=='directory':o.path.rename(tmp_path/'old');o.path.mkdir()
  else:
   n='stdout.log' if target=='log' else 'claim.json';(o.path/n).rename(o.path/(n+'.old'));(o.path/n).write_bytes(b'')
  with pytest.raises(ValueError):o.check()
 finally:o.close()
def test_log_overflow_refuses_before_write(tmp_path):
 o=L.Owned(tmp_path,L.directory(tmp_path))
 try:
  o.open_logs();o.append('stdout.log',b'x'*(1<<20))
  with pytest.raises(ValueError):o.append('stdout.log',b'x')
  assert (o.path/'stdout.log').stat().st_size==1<<20
 finally:o.close()

def test_actual_entry_generated_abrupt_death_claim(tmp_path):
 f,p,h,a=make(tmp_path)
 script="from scripts.landscape_qualification.national import reconstruction_integrity_actual as A;import os;A.I.stream_file=lambda *x:os._exit(73);A.run("+repr(str(p))+","+repr(h)+")"
 r=subprocess.run([sys.executable,'-c',script],env=ENV,cwd=L.REPO,capture_output=True,timeout=30)
 assert r.returncode==73
 out=Path(a['output']);assert (out/'attempt_1.json').exists() and not (out/'attempt_1_end.json').exists()
 with pytest.raises(FileExistsError):A.run(p,h)
def test_external_final_publication_failure_propagates(tmp_path):
 f,p,h,a=make(tmp_path);q,m=manifest(p,a)
 script="import importlib.util,sys\ns=importlib.util.spec_from_file_location('L',"+repr(str(EVIDENCE/'launcher.py'))+");L=importlib.util.module_from_spec(s);s.loader.exec_module(L)\noriginal=L.Owned.write\ndef broken(self,name,value):\n if name=='end.json':raise OSError('generated external end failure')\n return original(self,name,value)\nL.Owned.write=broken\nsys.argv=['probe','--manifest',"+repr(str(q))+",'--manifest-sha',"+repr(hashlib.sha256(q.read_bytes()).hexdigest())+",'--admission-sha',"+repr(h)+"]\nraise SystemExit(L.main())"
 r=subprocess.run([sys.executable,'-c',script],env=ENV,cwd=L.REPO,capture_output=True,timeout=30)
 assert r.returncode==1 and b'generated external end failure' in r.stderr,r.stderr
 (tmp_path/'publication_failure_process.json').write_bytes(L.enc(dict(exit=r.returncode,stderr=r.stderr.decode())))
 root=Path(a['plan']['output_parent']);assert (root/'external/claim.json').exists() and not (root/'external/end.json').exists()
 assert (root/'worker/attempt_1_end.json').exists()
 assert launch(q,h).returncode!=0

def test_terminal_proc_permission_race_requires_positive_exit():
 dead=subprocess.Popen([sys.executable,'-c','pass'])
 try:
  assert os.waitid(os.P_PID,dead.pid,os.WEXITED|os.WNOWAIT) is not None
  with patch.object(L,'sample',side_effect=PermissionError('generated terminal io race')):assert L.worker_sample(dead.pid) is None
 finally:dead.wait(timeout=3)
 live=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
 try:
  with patch.object(L,'sample',side_effect=PermissionError('generated live inaccessible process')):
   with pytest.raises(PermissionError):L.worker_sample(live.pid)
 finally:live.kill();live.wait(timeout=3)

def test_waited_child_io_is_not_parent_source_io(tmp_path):
 # A small generated fixture repeated solely to qualify Linux wait accounting;
 # this is not the P0 source pass or an actual-size cost measurement.
 q=tmp_path/'counter_fixture';q.write_bytes(b'x'*(1<<20));before=L.self_rchar()
 child=subprocess.Popen([sys.executable,'-c',"from pathlib import Path;p=Path("+repr(str(q))+");[p.read_bytes() for _ in range(80)]"])
 pid,status,ru,roll=L.wait_owned(child.pid,0);child.returncode=os.waitstatus_to_exitcode(status);after=L.self_rchar()
 assert pid==child.pid and child.returncode==0
 corrected=L.own_reads(after,roll,True)
 assert 0<=corrected-before<1<<20
 (tmp_path/'wait_io_evidence.json').write_bytes(L.enc(dict(raw_before=before,raw_after=after,rollover_adjustment=roll,bridge_reserve=8192,corrected_parent_delta=corrected-before,generated_child_payload_reads=80<<20)))
