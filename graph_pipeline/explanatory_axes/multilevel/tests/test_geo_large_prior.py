"""Registered rank growth and checkpoint reuse on the large single-head route."""
import numpy as np
import torch
import pytest
from .test_fit import lab
from .test_geographic import lab_fit_setup
from explanatory_axes.multilevel import geographic as G,geo_large as LG,geo_heads as H

@pytest.mark.parametrize("q",[0,2])
def test_prior_growth_matches_registered_dense_and_resumes(lab,q):
    state,train,selection,feature=lab_fit_setup(lab)
    if q:
        from .test_geographic import problem_of
        state,train,problem=problem_of('capture',q,lengths=(1000.,))
        train.meta['identity']={'fixture':'capture-q2'}
        selection=train;feature=problem.feats.heads[0]
    prior,pr,_=G.head_fit(lab.store,state,train,selection,[feature],[1],.02,lab.tmp/'prior')
    assert pr['solver_converged']
    ref,rr,rl=G.head_fit(lab.store,state,train,selection,[feature],[2],.02,lab.tmp/'reference',initial=prior)
    heads,res,loss=LG.head_fit(state,train,selection,feature,[2],.02,lab.tmp/'large',initial=prior,
                             stats_root=lab.tmp/'stats',verify_chunk=2048,block_elems=16384)
    assert rr['solver_converged'] and res['solver_converged'] and res['verification']['passed']
    assert res['identity']['prior']==rr['identity']['prior']
    assert res['init_source'] is None and res['init'][0]['excluded']==1
    np.testing.assert_allclose(loss,rl,rtol=1e-8,atol=1e-10)
    assert abs(res['G_all_known']-rr['G_all_known'])<1e-9
    torch.testing.assert_close(heads.D[0]@heads.D[0].T,ref.D[0]@ref.D[0].T,rtol=1e-7,atol=1e-8)
    _,again,ll=LG.head_fit(state,train,selection,feature,[2],.02,lab.tmp/'large',initial=prior,
                           stats_root=lab.tmp/'stats',verify_chunk=2048,block_elems=16384)
    assert again['reused'] and again['reuse_check']['fresh_residual']<1e-10
    np.testing.assert_array_equal(ll,loss)

    class Interrupted(Exception):pass
    target=lab.tmp/'interrupted'
    def interrupt():
        if list(target.glob('fit_state.*.pt')):raise Interrupted()
    with pytest.raises(Interrupted):
        LG.head_fit(state,train,selection,feature,[2],.02,target,initial=prior,
                    stats_root=lab.tmp/'stats',verify_chunk=2048,block_elems=16384,check=interrupt)
    assert not (target/'result.json').exists()
    _,restored,restored_loss=LG.head_fit(state,train,selection,feature,[2],.02,target,initial=prior,
                                      stats_root=lab.tmp/'stats',verify_chunk=2048,block_elems=16384)
    assert restored['solver_converged'] and restored['identity']['prior']==res['identity']['prior']
    np.testing.assert_allclose(restored_loss,loss,rtol=1e-11,atol=1e-13)

def test_large_route_passes_prior_unchanged(lab,monkeypatch):
    from explanatory_axes.multilevel import geo_route as RT, geo_multi_fit as MF
    state,train,selection,feature=lab_fit_setup(lab)
    prior,_,_=G.head_fit(lab.store,state,train,selection,[feature],[1],.02,lab.tmp/'prior_route')
    monkeypatch.setenv('GEO_LARGE_LOCAL','1')
    monkeypatch.setattr(RT.H,'dense_plan',lambda *a:dict(route='cg',unknowns=240,features=120,bytes=100*2**30,limit_bytes=1))
    seen={}
    def invoke(*args,**kwargs):
        seen.update(kwargs);return 'called'
    monkeypatch.setattr(MF,'head_fit',invoke)
    planning=LG.plan
    monkeypatch.setattr(LG,'plan',lambda *a,**kw:planning(*a,**kw,host_bytes=8*2**30))
    assert RT.fit_any(lab.store,state,train,selection,[feature],[2],.02,lab.tmp/'route',initial=prior,index={})=='called'
    assert seen['initial'] is prior
