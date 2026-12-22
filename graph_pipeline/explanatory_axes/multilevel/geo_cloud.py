"""Identity-bound geography jobs on the two already authorized H200s.

Opt-in through MLAXES_GEO_CLOUD_CONFIG. No provisioning, credit purchase, or
change to the fit/selection rules. Remote work acquires the screen GPU lock;
immutable code is staged separately from every healthy screen process.
"""
from dataclasses import replace
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import time
import numpy as np
import torch
from . import geo_heads as H, geographic as G, model as M, geo_local as L
from .store import atomic_json, atomic_npy, digest, fast_identity, same_identity, sha, require

ENV = 'MLAXES_GEO_CLOUD_CONFIG'


def enabled():
    return bool(os.environ.get(ENV)) and os.environ.get('MLAXES_GEO_CLOUD_WORKER') != '1'


def config():
    c = json.loads(Path(os.environ[ENV]).read_text())
    require(c.get('approved') is True, 'Cloud geography package not approved')
    return c


def deadline(c, check=None):
    if check is not None: check()
    from .resources import BudgetInterrupted
    end = dt.datetime.fromisoformat(c['deadline_utc']).timestamp()
    if time.time() >= end:
        raise BudgetInterrupted('cloud shared budget deadline')


def remote(pod, code, timeout=30):
    r = sp.run(pod['ssh'] + ['python -c '+shlex.quote(code)], capture_output=True, text=True, timeout=timeout)
    if r.returncode: raise RuntimeError(r.stderr[-3000:])
    return json.loads(r.stdout)


def object_file(path):
    path = Path(path)
    return dict(local=str(path), name=sha(path), bytes=path.stat().st_size,
                source_identity=fast_identity(path, full=False))


def save_tensor(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix('.tmp'); torch.save(M._plain(value), tmp)
        torch.load(tmp, map_location='cpu', weights_only=True, mmap=True); tmp.replace(path)
    return object_file(path)


def export_cache(cache, root):
    root = Path(root)/digest(H.cache_identity(cache)); root.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, value in cache.a.items():
        p = Path(value.filename) if isinstance(value, np.memmap) and value.filename else root/(key+'.npy')
        if not p.exists(): atomic_npy(p, value)
        receipt = root/(key+'.identity.json')
        current = fast_identity(p, full=False)
        old = json.loads(receipt.read_text()) if receipt.exists() else None
        if old is None or old['source_identity'] != current:
            old = object_file(p); atomic_json(receipt, old)
        arrays[key] = old
    return dict(level=cache.level, meta=cache.meta, arrays=arrays, identity=H.cache_identity(cache))


def export_state(state, root):
    ident = dict(W=H._tensor_sha(state.W), B=H._tensor_sha(state.B), mu=H._tensor_sha(state.mu),
                 mu_c=H._tensor_sha(state.mu_c), pi=H._tensor_sha(state.pi), pen=vars(state.pen))
    return save_tensor(Path(root)/('state-'+digest(ident)+'.pt'), M.state_dict(replace(state, heads=None)))


def request_key(request):
    return digest({k:v for k,v in request.items() if k not in ('id','objects','deadline_utc')})


def prepare(kind, training, directory, **kw):
    c = config(); root = Path(c['local_queue']); root.mkdir(parents=True, exist_ok=True)
    request = dict(version=1, kind=kind, training=export_cache(training, root/'caches'),
                   package=c['package'], deadline_utc=c['deadline_utc'], **kw)
    request['id'] = request_key(request)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory/'cloud_request.json', request)
    return c, request


def files_of(r):
    objects = list(r['training']['arrays'].values())
    if 'selection' in r: objects += list(r['selection']['arrays'].values())
    for k in ['state', 'features', 'initial']:
        if r.get(k) is not None: objects.append(r[k])
    return {x['name']:x for x in objects}


def choose(c, check):
    # Wait for both complete screening queues: never duplicate an in-flight
    # registered initial fit, and never select an adaptive family prematurely.
    while True:
        deadline(c, check); ready = []
        active=[p for p in c['pods'] if p.get('enabled',True)]
        require(bool(active),'No authorized cloud geography worker remains')
        for pod in active:
            status = remote(pod, "import json,pathlib;p=pathlib.Path('/workspace/paired_chain_status.json');print(p.read_text() if p.exists() else '{}')")
            if status.get('state') == 'blocked_or_failed':
                raise RuntimeError(f"Screen on {pod['id']} failed: {status.get('error')}")
            if status.get('state') == 'assigned_screen_complete': ready.append(pod)
        if len(ready) == len(active): return ready
        time.sleep(5)


def ensure_objects(pod, request, check, c):
    objects = files_of(request); base = Path(c['remote_queue'])/'objects'
    # Reuse the fully verified RAM mirror on this pod, or an already verified
    # content-addressed upload. The returned map is bound to the request.
    probe = [(v['name'], v['local'], v['bytes']) for v in objects.values()]
    code = """import json,pathlib,hashlib
import sys
sys.path.insert(0,CODE)
from explanatory_axes.multilevel.store import same_identity,fast_identity
items=ITEMS;base=pathlib.Path(BASE);base.mkdir(parents=True,exist_ok=True);out={}
verified={}
for receipt in ['/workspace/handoff/INPUTS_VERIFIED.json','/workspace/handoff/MANIFEST.json']:
 p=pathlib.Path(receipt)
 if p.exists():
  d=json.loads(p.read_text());rows=d.get('files',[]) if isinstance(d,dict) else d
  for f in rows:
   if f.get('sha256'):verified[f['path']]=f['sha256']
for key,original,size in items:
 p=base/key;proof=base/(key+'.verified.json')
 if proof.exists():
  old=json.loads(proof.read_text())
  if old.get('sha256')==key and old.get('path') and same_identity(old):out[key]=old['path'];continue
 p=pathlib.Path(original)
 if verified.get(original)==key and p.exists() and p.stat().st_size==size:
  assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==key,original
  proof.write_text(json.dumps(dict(fast_identity(p,full=False),sha256=key)))
  out[key]=str(p)
print(json.dumps(out))
""".replace('ITEMS',repr(probe)).replace('BASE',repr(str(base))).replace('CODE',repr(c['pythonpath']))
    mapped = remote(pod, code, timeout=1200)
    missing = sum(rec['bytes'] for key,rec in objects.items() if key not in mapped)
    if missing:
        # The filesystem reports the backing cluster's free space, not this
        # pod's purchased volume. Use the explicit allowance and actual usage.
        require('workspace_limit_bytes' in pod, 'Cloud workspace allowance is not bound')
        used = remote(pod, "import subprocess,json;print(json.dumps(int(subprocess.check_output(['du','-sx','-B1','/workspace']).split()[0])))", timeout=120)
        require(used+missing+8_000_000_000 <= pod['workspace_limit_bytes'],
                f"Cloud input admission exceeds pod storage: used={used}, new={missing}, limit={pod['workspace_limit_bytes']}; archive verified statistics before retry")
    for key, rec in objects.items():
        if key in mapped: continue
        deadline(c, check)
        target = base/key; temp = str(target)+'.upload'
        # rsync resumes partial objects; the worker opens nothing before the
        # full digest is checked and the immutable object is renamed.
        cmd = ['rsync','-t','--partial','--append-verify','--timeout=60','-e',shlex.join(pod['ssh'][:-1]),
               rec['local'],pod['ssh'][-1]+':'+temp]
        p = sp.Popen(cmd, stdout=sp.DEVNULL, stderr=sp.PIPE)
        while p.poll() is None:
            try: deadline(c, check)
            except BaseException: p.terminate(); p.wait(); raise
            time.sleep(1)
        if p.returncode: raise RuntimeError(p.stderr.read().decode()[-2000:])
        code = "import pathlib,hashlib,json,sys;sys.path.insert(0,CODE);from explanatory_axes.multilevel.store import fast_identity;p=pathlib.Path(TEMP);assert p.stat().st_size==SIZE;assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==KEY;q=pathlib.Path(TARGET);p.replace(q);q.with_name(q.name+'.verified.json').write_text(json.dumps(dict(fast_identity(q,full=False),sha256=KEY)));print(json.dumps(str(q)))"
        for a,b in [('TEMP',repr(temp)),('SIZE',str(rec['bytes'])),('KEY',repr(key)),('TARGET',repr(str(target))),('CODE',repr(c['pythonpath']))]: code=code.replace(a,b)
        mapped[key]=remote(pod,code,timeout=1200)
    return mapped


def execute(request, directory, check=None):
    c=config(); directory=Path(directory); ready=choose(c,check)
    receipt=directory/'cloud_dispatch.json'
    old=json.loads(receipt.read_text()) if receipt.exists() else None
    pod=next((p for p in ready if old and p['id']==old.get('pod')),ready[0])
    # Single coordinator owns this dispatch; caller's stage/trial lock prevents
    # duplicate requests. The remote worker also locks request and GPU ownership.
    mapped=ensure_objects(pod,request,check,c);job=Path(c['remote_queue'])/'jobs'/request['id']
    data=dict(request,objects=mapped)
    local=directory/'cloud_worker_request.json';atomic_json(local,data)
    code="import pathlib,json;p=pathlib.Path(JOB);p.mkdir(parents=True,exist_ok=True);print(json.dumps(str(p)))".replace('JOB',repr(str(job)))
    remote(pod,code)
    sp.run(['rsync','-t','-e',shlex.join(pod['ssh'][:-1]),str(local),pod['ssh'][-1]+':'+str(job/'request.json')],check=True,capture_output=True)
    command=['python','-u',c['worker'],'--request',str(job/'request.json')]
    code="""import pathlib,subprocess,json,os
p=pathlib.Path(JOB);live=p/'pid.json';pid=None
if live.exists():
 d=json.loads(live.read_text());q=pathlib.Path('/proc')/str(d['pid'])/'cmdline'
 if q.exists() and str(p/'request.json').encode() in q.read_bytes():pid=d['pid']
response=p/'response.json'
if pid is None and response.exists() and json.loads(response.read_text()).get('status')=='interrupted':
 response.replace(p/'previous_interruption.json')
if pid is None and not response.exists():
 f=(p/'run.log').open('ab');e=os.environ.copy();e.update(PYTHONPATH=CODE,MLAXES_GEO_CLOUD_WORKER='1',OMP_NUM_THREADS='20',MKL_NUM_THREADS='20',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='20');q=subprocess.Popen(CMD,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);pid=q.pid;live.write_text(json.dumps({'pid':pid}))
print(json.dumps({'pod':POD,'pid':pid,'job':str(p),'request_id':RID}))
"""
    for k,v in [('JOB',str(job)),('CODE',c['pythonpath']),('CMD',command),('POD',pod['id']),('RID',request['id'])]:code=code.replace(k,repr(v))
    dispatch=remote(pod,code);atomic_json(receipt,dispatch)
    while True:
        deadline(c,check)
        code="import pathlib,json;p=pathlib.Path(JOB)/'response.json';print(p.read_text() if p.exists() else '{}')".replace('JOB',repr(str(job)))
        response=remote(pod,code)
        if response: break
        code="import pathlib,json;p=pathlib.Path('/proc')/str(PID)/'cmdline';print(json.dumps(p.exists() and REQUEST.encode() in p.read_bytes()))".replace('PID',repr(dispatch['pid'])).replace('REQUEST',repr(str(job/'request.json')))
        if not remote(pod,code):
            # Completion may race the first response read and process check.
            response=remote(pod,"import pathlib,json;p=pathlib.Path("+repr(str(job/'response.json'))+");print(p.read_text() if p.exists() else '{}')")
            if response:break
            raise RuntimeError('Cloud worker exited without a response; checkpoints retained')
        time.sleep(5)
    if response.get('status')=='interrupted':
        from .resources import BudgetInterrupted
        raise BudgetInterrupted(response.get('error','cloud interruption'),checkpoint=dispatch['job'])
    if response.get('status')!='complete':raise RuntimeError(f"Cloud geography job {request['id']}: {response.get('error',response)}")
    require(response['request_id']==request['id'] and response['package']==request['package'],'Cloud response binding changed')
    dst=directory/'cloud_result';dst.mkdir(exist_ok=True)
    for name,meta in response['files'].items():
        rel=Path(name);require(not rel.is_absolute() and '..' not in rel.parts,'Invalid cloud artifact path')
        target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or sha(target)!=meta['sha256']:
            sp.run(['rsync','-t','--partial','--timeout=60','-e',shlex.join(pod['ssh'][:-1]),pod['ssh'][-1]+':'+str(job/'output'/rel),str(target)],check=True,capture_output=True)
        require(sha(target)==meta['sha256'],'Downloaded geography artifact checksum differs')
        os.utime(target,ns=(meta['mtime_ns'],meta['mtime_ns']))
    atomic_json(directory/'cloud_response.json',response)
    return dst


def features(store,cache,length,directory,device,doublings=0,origin=None,check=None):
    c,r=prepare('features',cache,directory,length=float(length),doublings=int(doublings),origin=origin,
                generation=store.gen.name)
    out=execute(r,directory,check)
    data=torch.load(out/'features.pt',map_location='cpu',weights_only=True,mmap=True)
    return L.LocalHead.from_state_dict(data,device),json.loads((out/'admission.json').read_text())


def fit(store,state,training,selection,features,ranks,lam,directory,initial=None,purpose=H.SVD_PURPOSE,check=None):
    c=config();root=Path(c['local_queue'])/'tensors';identity=G.fit_identity(training,selection,features,ranks,lam,purpose,initial)
    feature_blob=save_tensor(root/('features-'+digest(identity['features'])+'.pt'),[x.state_dict() for x in features])
    prior=None if initial is None else save_tensor(root/('prior-'+digest(identity['prior'])+'.pt'),initial.state_dict())
    c,r=prepare('fit',training,directory,selection=export_cache(selection,Path(c['local_queue'])/'caches'),
                state=export_state(state,root),features=feature_blob,initial=prior,ranks=list(ranks),lam=float(lam),purpose=purpose,
                expected_identity=identity,generation=store.gen.name)
    out=execute(r,directory,check)
    return __import__(__package__+'.geo_route',fromlist=['adopt']).adopt(out,directory,store,state,training,features,lam,
                                                                      check=check,expected_identity=identity)
