"""Check an existing mixed-policy checkpoint resumes under learned execution; coupled fit parity."""
import argparse,json,tempfile
from pathlib import Path
import torch,numpy as np
from explanatory_axes.multilevel import geo_large as L,geo_multi_fit as MF,geographic as G
from check_gpu_schwarz import problem_of
import gpu_schwarz as GS,learned_execution as E
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--receipt',required=True);a=p.parse_args();torch.set_num_threads(2)
root=Path(tempfile.mkdtemp());cases=[]
class Pause(Exception):pass
for q in (0,2):
 state,cache,pr=problem_of('capture',q,a.device,(1000.,));cache.meta['identity']={'resume_learned':q};head=pr.feats.heads[0]
 kw=dict(route='schwarz',margin=.25,schwarz_store=a.device,schwarz_dtype='float32',verify_chunk=5,block_elems=16384,precision='mixed',log=lambda *a:None)
 dest=root/f'resume{q}'
 def check():
  for f in dest.glob('fit_state.*.pt'):
   z=torch.load(f,weights_only=True,map_location='cpu')
   if z['phase']=='stats' and z['cycle']>=1:raise Pause()
 try:L.head_fit(state,cache,cache,head,[1],.02,dest,check=check,**kw)
 except Pause:pass
 else:raise AssertionError('no interrupted checkpoint')
 f=next(dest.glob('fit_state.*.pt'));z=torch.load(f,weights_only=True,map_location='cpu');cases.append((q,state,cache,head,kw,dest,f,z))
GS.install(L);E.install(L,root/'grams',None)
records=[]
for q,state,cache,head,kw,dest,f,z in cases:
 _,r,loss=L.head_fit(state,cache,cache,head,[1],.02,dest,**kw);after=torch.load(f,weights_only=True,map_location='cpu')
 assert r['verification']['passed'] and after['key']==z['key'] and after['cycle']>=z['cycle']
 assert r['precision']['solves_mixed']==z.get('precision_runtime',{}).get('solves_mixed',0)
 records.append(dict(Q=q,kind='resume',cycle=z['cycle'],residual=r['verification']['streamed_residual']))
 state,cache,p=problem_of('capture',q,a.device,(1000.,2000.));cache.meta['identity']={'multi_learned':q};heads=p.feats.heads
 _,ref,rl=G.head_fit(None,state,cache,cache,heads,[1,1],.02,root/f'mref{q}')
 original=L.plan
 def force(*args,**kw):kw['route']='schwarz';return original(*args,**kw)
 L.plan=force
 _,r,loss=MF.head_fit(state,cache,cache,heads,[1,1],.02,root/f'multi{q}',block_elems=16384,log=lambda *a:None)
 L.plan=original
 assert r['verification']['passed'];np.testing.assert_allclose(loss,rl,rtol=1e-8,atol=1e-10)
 records.append(dict(Q=q,kind='coupled',residual=r['verification']['streamed_residual']))
Path(a.receipt).write_text(json.dumps(dict(passed=True,code=E.SHA,records=records),indent=2));print('PASS')
