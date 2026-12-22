import argparse,json,tempfile,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from check_gpu_schwarz import problem_of
from explanatory_axes.multilevel import geo_large as LG
import accelerated_solve as A
import gpu_schwarz as GS
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--receipt',required=True);args=p.parse_args()
torch.set_num_threads(2)
root=Path(tempfile.mkdtemp());records=[];cases=[]
for q in (0,2):
 state,cache,problem=problem_of('capture',q,args.device,(1000.,));cache.meta['identity']={'accelerated_fixture':q}
 head=problem.feats.heads[0]
 kw=dict(route='schwarz',margin=.1875,schwarz_store=args.device,block_elems=16384,verify_chunk=2048,log=lambda *a:None)
 _,res,loss=LG.head_fit(state,cache,cache,head,[1],.02,root/f'ref{q}',**kw)
 assert res['solver_converged'] and res['verification']['passed']
 cases.append((q,state,cache,head,kw,loss))
A.install(LG,cache_bytes=1<<20);GS.install(LG)
for q,state,cache,head,kw,loss in cases:
 for operator in ('dense','csr'):
  dest=root/f'{q}_{operator}';opts=dict(kw,margin=.25,schwarz_dtype='float32',operator=operator,precision='mixed')
  class Pause(Exception):pass
  def stop():
   for f in dest.glob('fit_state.*.pt'):
    z=torch.load(f,weights_only=True,map_location='cpu')
    if z['phase']=='stats' and z['cycle']>=1:raise Pause()
  try:LG.head_fit(state,cache,cache,head,[1],.02,dest,check=stop,**kw)
  except Pause:pass
  else:raise AssertionError('did not interrupt')
  source=next(dest.glob('fit_state.*.pt'));before=torch.load(source,weights_only=True,map_location='cpu')
  oldcls=LG.H.FitCheckpoint
  from accelerated_resume import migrate,invariant
  class Migration(oldcls):
   def load(self):
    if not self.path.exists():migrate(self,source,hashlib.sha256(source.read_bytes()).hexdigest())
    return super().load()
  LG.H.FitCheckpoint=Migration
  _,res,got=LG.head_fit(state,cache,cache,head,[1],.02,dest,**opts)
  LG.H.FitCheckpoint=oldcls
  assert res['solver_converged'] and res['verification']['passed']
  np.testing.assert_allclose(got,loss,rtol=1e-6,atol=1e-8)
  records.append(dict(Q=q,operator=operator,residual=res['verification']['streamed_residual'],difference=float(np.max(abs(got-loss))),precision=res.get('precision'),statistics=res.get('statistics')))
Path(args.receipt).write_text(json.dumps(dict(passed=True,code=A.SHA,device=args.device,records=records),indent=2,default=str));print('PASS',args.receipt)
