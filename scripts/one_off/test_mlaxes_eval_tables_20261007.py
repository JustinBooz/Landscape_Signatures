import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'graph_pipeline'),str(Path(__file__).resolve().parent)]
import torch
from explanatory_axes.multilevel import model as M,synth_engine as SE
from mlaxes_eval_tables_20261007 import install
torch.set_num_threads(2)
b=SE.make_batch(47,n_captures=5)
s=SE.make_state([b],H=5,Q=2,device=(sys.argv[1] if len(sys.argv)>1 else 'cpu'))
original=M._tables
ref=M.view_solve(b,s)
ref2=M.view_solve(b,s)
stats=install()
actual=M.view_solve(b,s)
again=M.view_solve(b,s)
tol=1e-6 if s.device.type=='cuda' else 1e-12
assert torch.allclose(actual,ref,atol=tol,rtol=tol) and torch.allclose(again,ref,atol=tol,rtol=tol)
print('Independent uncached CUDA/scatter difference',float((ref2-ref).abs().max()),
      'cached difference',float((actual-ref).abs().max()))
assert stats==dict(hits=1,misses=1)
for name in ('W','B','mu_c'):
    t=getattr(s,name)
    t.add_(1e-8)
    expected=original(s,M.GEMM)
    observed=M._tables(s,M.GEMM)
    for k,v in expected.items():
        if isinstance(v,torch.Tensor):
            assert torch.equal(v,observed[k]),k
assert stats['misses']==4
M._tables(s.clone(),M.GEMM)
assert stats['misses']==5
print('PASS: repeated inference parity, cache hits, W/B/mu mutation invalidation and distinct-state invalidation')
