import argparse,json,sys,tempfile
from pathlib import Path
import numpy as np
import torch
from check_gpu_schwarz import problem_of
from explanatory_axes.multilevel import geo_large as L,geo_heads as H,geo_local as GL
import window_products as W
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--receipt',required=True);a=p.parse_args();torch.set_num_threads(2)
cases=[];root=Path(tempfile.mkdtemp())
for level in ('capture','view'):
 for q in (0,2):
  state,cache,p=problem_of(level,q,a.device,(1000.,));cache.meta['identity']={'windows_check':level+str(q)};hd=p.feats.heads[0]
  xy=torch.as_tensor(cache.a['coords'].copy(),device=a.device,dtype=torch.float64)
  original=hd.rows(xy);X=torch.randn(hd.m,3,device=a.device,dtype=torch.float64);Y=torch.randn(len(xy),3,device=a.device,dtype=torch.float64)
  cases.append((level,q,state,cache,hd,xy,X,Y,original.mm(X),original.tmm(Y)))
W.install(GL,H,block_bytes=1024)
rec=[]
for level,q,state,cache,hd,xy,X,Y,ref,tref in cases:
 rows=hd.rows(xy);got=rows.mm(X);back=rows.tmm(Y)
 torch.testing.assert_close(got,ref,rtol=1e-12,atol=1e-12);torch.testing.assert_close(back,tref,rtol=1e-12,atol=1e-12)
 torch.testing.assert_close((got*Y).sum(),(X*back).sum(),rtol=1e-12,atol=1e-12)
 assert torch.equal(got,rows.mm(X))
 _,r,_=L.head_fit(state,cache,cache,hd,[1],.02,root/(level+str(q)),route='schwarz',margin=.25,schwarz_store=a.device,block_elems=16384,verify_chunk=5)
 assert r['verification']['passed'] and r['solver_converged']
 rec.append({'level':level,'Q':q,'residual':r['verification']['streamed_residual'],'max_error':float((got-ref).abs().max())})
Path(a.receipt).write_text(json.dumps({'passed':True,'code':W.SHA,'records':rec},indent=2));print('PASS')
