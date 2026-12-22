import argparse,json,tempfile,sys
from pathlib import Path
import numpy as np,torch
from check_gpu_schwarz import problem_of
from explanatory_axes.multilevel import geo_large as L
import learned_execution as E
import gpu_schwarz as GS
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--receipt',required=True);a=p.parse_args();torch.set_num_threads(2);root=Path(tempfile.mkdtemp());cases=[]
for q in (0,2):
 state,cache,p=problem_of('capture',q,a.device,(1000.,));cache.meta['identity']={'learned':q};head=p.feats.heads[0]
 kw=dict(route='schwarz',margin=.25,schwarz_store=a.device,schwarz_dtype='float32',verify_chunk=5,block_elems=16384)
 _,r,loss=L.head_fit(state,cache,cache,head,[1],.02,root/f'ref{q}',**kw);assert r['verification']['passed'];cases.append((q,state,cache,head,kw,loss))
GS.install(L);E.install(L,root/'grams',None,window_products=True)
# Fixture filesystem can be small; this is an explicit correctness admission override.
records=[]
for q,state,cache,head,kw,loss in cases:
 share={}
 for lam in (.02,.2):
  _,r,got=L.head_fit(state,cache,cache,head,[1],lam,root/f'new{q}_{lam}',precision='mixed',share=share,**kw)
  assert r['verification']['passed'] and r['solver_converged'];assert r['precision']['solves_mixed']==0
  assert not r['operator']['compact_csr']['csr_trial_repeated']
  if lam==.02:np.testing.assert_allclose(got,loss,rtol=1e-8,atol=1e-10)
  records.append({'Q':q,'ridge':lam,'residual':r['verification']['streamed_residual'],'precision':r['precision']})
Path(a.receipt).write_text(json.dumps({'passed':True,'code':E.SHA,'records':records},indent=2));print('PASS')
