"""Known-answer amended head solver checks, on CPU and each visible GPU."""
import numpy as np
import pytest
import torch
from explanatory_axes.multilevel import config as C, geo_heads as H, geo as G, model as M, synth_engine as SE
from . import test_dependence as TD
DEVICES=['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('Q',[0,2])
def test_head_solver_dense_capture_view_and_footprint(device,Q):
    batch=SE.make_batch(seed=56,n_captures=10,D=16,max_views=3)
    state=SE.make_state([batch],H=4,Q=Q,device=device)
    gen=C.generation(C.GEN_SMOKE,placeholder_amendments=True)
    vc=H.build_cache([batch],state,level='view',dtype=np.float64,gen=gen)
    cc=H.build_cache([batch],state,level='capture',capture_ids=batch.capture,dtype=np.float64,gen=gen)
    xy=torch.as_tensor(batch.coords,dtype=torch.float64,device=device)
    known=torch.isfinite(xy).all(1)
    head=G.nystrom(xy[known][:4],12000.)
    head.fit_centring(xy,torch.as_tensor(batch.omega,dtype=torch.float64,device=device))
    pv=H.HeadProblem(vc,state,[head],chunk=7)
    pc=H.HeadProblem(cc,state,[head],chunk=4)
    ref=H.solve_dense(pv,.02)
    uv,iv=H.solve_heads(pv,.02,tol=1e-11,maxiter=500)
    uc,ic=H.solve_heads(pc,.02,tol=1e-11,maxiter=500)
    assert iv['converged'] and ic['converged']
    for a,b,c in zip(ref,uv,uc):
        torch.testing.assert_close(a,b,atol=1e-8,rtol=1e-8)
        torch.testing.assert_close(a,c,atol=1e-8,rtol=1e-8)
    assert abs(pc.value(uc,.02)['E']-pv.value(uv,.02)['E']) < 1e-10
    f=torch.ones((batch.n_views,4+Q),dtype=torch.float64,device=device)
    fp=H.Footprints(state)
    cells=H.cells_of_bits(batch.bits,device)
    Rf=H.R_apply(batch.bits,state,f)
    Mmat=torch.einsum('nc,chk,chj->nkj',cells,M._A_cells(state.B,state.H),M._A_cells(state.B,state.H))
    lam=torch.cat([torch.full((4,),state.pen.lambda_a),torch.full((Q,),state.pen.lambda_q)]).to(device,torch.float64)
    kap=torch.as_tensor(64/batch.n_cells,dtype=torch.float64,device=device)
    exact=torch.linalg.solve(Mmat+kap[:,None,None]*torch.diag(lam),torch.einsum('nkj,nj->nk',Mmat,f))
    torch.testing.assert_close(Rf,exact,atol=1e-8,rtol=1e-8)
    ranked=H.fit_rank(pv,.02,[4+Q],cycles=3,cg_tol=1e-11,maxiter=500)
    U=[l@d.T for l,d in zip(ranked['L'],ranked['D'])]
    torch.testing.assert_close(U[0],uv[0],atol=1e-8,rtol=1e-8)


@pytest.mark.parametrize('device',DEVICES)
def test_dependence_scoring_device_equivalence(device):
    views=TD.make_views(3,n_caps=15,D=12)
    _,_,W,mom,Wfit,momfit=TD.bases(views,12)
    hm=TD.DP.Basis('half',W,mom,torch.device(device),torch.float64)
    fit=TD.DP.Basis('fit',Wfit,momfit,torch.device(device),torch.float64)
    qb=np.array([TD.bits_of(d['q']) for d in views],np.uint64)
    r=TD.DP.score_batch(TD.batch_of(views,12),qb,hm,fit,hm.W.T@fit.W,torch.float64)
    reference=TD.reference(views,W,mom,Wfit,momfit)
    for k,p in enumerate(r['capture']):
        for key in ('t','d1','d0','s'):
            if key in reference[int(p)]:
                assert abs(r[key][k]-reference[int(p)][key])<1e-9
            else:
                assert np.isnan(r[key][k])
        np.testing.assert_allclose(r['score'][k].cpu().numpy(),reference[int(p)]['score'],atol=1e-9)
