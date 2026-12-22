"""Bounded-batch exact flat search; no full sample-by-sample matrix retained."""
import numpy as np
class GpuFlatSearch:
 def __init__(self,x,device=0):
  import torch
  self.torch=torch;self.device=f'cuda:{device}'
  torch.backends.cuda.matmul.allow_tf32=False
  torch.set_float32_matmul_precision('highest')
  free,total=torch.cuda.mem_get_info(device)
  needed=x.nbytes+64*len(x)*4+512*1024**2
  if free<needed+4*1024**3:raise RuntimeError('Insufficient free GPU memory with 4 GiB reserve')
  self.x=torch.as_tensor(np.ascontiguousarray(x),device=self.device)
  self.norm=(self.x*self.x).sum(1)
 def search(self,q,k):
  t=self.torch
  with t.inference_mode():
   q=t.as_tensor(np.ascontiguousarray(q),device=self.device)
   d=((q*q).sum(1)[:,None]+self.norm[None,:]-2*(q@self.x.T)).clamp_min_(0)
   values,ids=t.topk(d,k,dim=1,largest=False,sorted=True)
   return values.cpu().numpy(),ids.cpu().numpy()

class MultiGpuFlatSearch:
 """Replicate references; independent query halves run concurrently on two GPUs."""
 def __init__(self,x,devices=(0,1)):
  from concurrent.futures import ThreadPoolExecutor
  self.indices=[GpuFlatSearch(x,d) for d in devices]
  self.pool=ThreadPoolExecutor(max_workers=len(devices))
 def search(self,q,k):
  chunks=np.array_split(q,len(self.indices))
  futures=[self.pool.submit(index.search,chunk,k) for index,chunk in zip(self.indices,chunks) if len(chunk)]
  results=[f.result() for f in futures]
  return np.concatenate([r[0] for r in results]),np.concatenate([r[1] for r in results])
