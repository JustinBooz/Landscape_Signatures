"""Compact CSR must preserve the independently streamed geographic operator."""
import torch
import pytest
from explanatory_axes.multilevel import geo_large as LG,geo_csr_compact as CC
from .test_geographic import problem_of,directions

@pytest.mark.parametrize('level',['capture','view'])
@pytest.mark.parametrize('q',[0,2])
def test_compact_products_and_ridge_shared_cache(level,q):
    state,cache,problem=problem_of(level,q,'cpu',lengths=(1000.,))
    head=problem.feats.heads[0];lay=LG.RowLayout(cache,head,device='cpu',block_elems=16384)
    rp=LG.RankProblem(problem,directions(problem.K,[2]));ref=LG.CSROperator(lay,head,q,16384)
    new=CC.CompactCSROperator(lay,head,q,16384);ref.rows=new.rows=3
    torch.manual_seed(10);L=torch.randn(head.m,2,dtype=torch.float64);Y=torch.randn(lay.n,2,dtype=torch.float64)
    a,sa=ref.apply(L,rp,.03,stats=True,keep_f=True);b,sb=new.apply(L,rp,.03,stats=True,keep_f=True)
    torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-13)
    for k in sa:
        if sa[k] is not None:torch.testing.assert_close(sa[k],sb[k],rtol=1e-12,atol=1e-13)
    torch.testing.assert_close(ref.rhs_pass(Y),new.rhs_pass(Y),rtol=1e-12,atol=1e-13)
    assert new.cache_hits>0
    other=CC.CompactCSROperator(lay,head,q,16384);other.rows=3
    rp2=LG.RankProblem(problem,directions(problem.K,[2],seed=16))
    torch.testing.assert_close(ref.apply(L,rp2,.7)[0],other.apply(L,rp2,.7)[0],rtol=1e-12,atol=1e-13)
    assert other.cache_hits>0 and other.cache_misses==0
    fresh=LG.RowLayout(cache,head,device='cpu',block_elems=16384)
    uncached=CC.CompactCSROperator(fresh,head,q,16384);uncached.max_cache=0;uncached.rows=2
    torch.testing.assert_close(a,uncached.apply(L,rp,.03)[0],rtol=1e-12,atol=1e-13)
    assert not uncached.cache

def test_zero_support_rows():
    from types import SimpleNamespace
    rows=SimpleNamespace(csr=torch.sparse_csr_tensor(torch.tensor([0,0,0]),torch.zeros(0,dtype=torch.int64),
        torch.zeros(0,dtype=torch.float64),size=(2,100)),known=torch.tensor([False,False]))
    csr,cols,known=CC.compact_rows(rows)
    assert csr.shape==(2,0) and cols.numel()==0
    torch.testing.assert_close(torch.sparse.mm(csr,torch.empty(0,2,dtype=torch.float64)),torch.zeros(2,2,dtype=torch.float64))
