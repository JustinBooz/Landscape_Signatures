import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'graph_pipeline'),str(Path(__file__).resolve().parent)]
import torch
from types import SimpleNamespace
from explanatory_axes.multilevel import model as M,synth_engine as SE
from mlaxes_host_grams_20261007 import install,move_fixed
torch.set_num_threads(2)
b=SE.make_batch(36,n_captures=5,D=31)
s=SE.make_state([b],H=5,Q=2,device='cuda:0')
fixed=M.fixed_dense([b],s.mu_c,lambda_a=s.pen.lambda_a)
baseline,logs,tr=M.run_passes([b],s.clone(),fixed=fixed,max_passes=3,update_basis=True)
X=torch.randn(31,9,device='cuda:0',dtype=torch.float64)
low=(torch.randn(4,31,device='cuda:0',dtype=torch.float64),torch.rand(4,device='cuda:0',dtype=torch.float64))
op=M.SymOp(dense=fixed.S.dense,low=low)
expected=op.mm(X)
install(block_rows=7)
op.dense=op.dense.cpu()
assert torch.allclose(op.mm(X),expected,atol=1e-12,rtol=1e-12)
ctx=SimpleNamespace(_Sb=fixed.Sb.dense)
fixed.meta['S_tot']=M.SymOp(dense=fixed.S.dense)
move_fixed(ctx,fixed)
assert fixed.S.dense.device.type=='cpu' and fixed.Sb.dense.device.type=='cpu'
assert fixed.meta['S_tot'].dense is fixed.S.dense and ctx._Sb is fixed.Sb.dense
actual,alogs,atr=M.run_passes([b],s.clone(),fixed=fixed,max_passes=3,update_basis=True)
assert torch.allclose(actual.W,baseline.W,atol=1e-6,rtol=1e-6)
assert torch.allclose(actual.B,baseline.B,atol=1e-6,rtol=1e-6)
assert max(abs(x-y) for x,y in zip(tr.trace,atr.trace))<1e-6
print('PASS: full-column blocked CUDA product, low-rank correction, alias relocation, three-pass GPU fit parity')
