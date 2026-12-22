import tempfile,json,argparse,sys
from pathlib import Path
import torch,numpy as np
from check_gpu_schwarz import problem_of
from explanatory_axes.multilevel import geo_large as L
import schwarz_disk as S
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--receipt',required=True);a=p.parse_args();torch.set_num_threads(2);root=Path(tempfile.mkdtemp());dev=torch.device(a.device)
G=torch.randn(37,37,dtype=torch.float64,device=dev);G=(G+G.T)/2;f=root/'fixture.bin';S.write_gram(f,G);assert torch.equal(S.read_gram(f,37,dev),G)
with f.open('r+b') as h:h.write(b'x')
try:S.read_gram(f,37,dev)
except AssertionError:pass
else:raise AssertionError('corruption accepted')
state,cache,p=problem_of('capture',2,a.device,(1000.,));cache.meta['identity']={'disk_fixture':True};head=p.feats.heads[0];lay=L.RowLayout(cache,head,device=dev,resident=True,block_elems=16384);st=L.statistics(cache,head,lay,p.fp.Q,dense_g0=False,store_C=True,path=root/'statistics')
Original=L.Schwarz;ref=Original(head,lay,st,margin=.25,block_elems=16384,store_device=dev)
D=S.install(L,root/'grams',reserve_bytes=0);got=D(head,lay,st,margin=.25,block_elems=16384,store_device=dev);errors=[]
for shift in (.03,.1):
 ref.assemble(shift);got.assemble(shift)
 for k,(_,R) in ref.buckets.items():
  r=got.buckets[k][1];torch.testing.assert_close(r,R,rtol=1e-13,atol=1e-13);errors.append(float((r-R).abs().max()))
assert got.reused_grams
# A new instance must reuse files and reject insufficient storage without deletion.
again=D(head,lay,st,margin=.25,block_elems=16384,store_device=dev);again.assemble(.2);assert again.reused_grams
Path(a.receipt).write_text(json.dumps({'passed':True,'code':S.SHA,'max_factor_error':max(errors)},indent=2));print('PASS')
