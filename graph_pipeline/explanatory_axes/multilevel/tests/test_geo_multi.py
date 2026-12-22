"""Coupled large-route agreement, restart and immutable result identities."""
import pathlib,tempfile,torch,numpy as np,pytest
from .test_geographic import problem_of
from explanatory_axes.multilevel import geographic as G,geo_heads as H,geo_multi_fit as m
class Interrupted(Exception):pass

@pytest.mark.parametrize('q',[0,2])
def test_coupled_runtime_matches_reference_and_preserves_results(q):
    state,cache,problem=problem_of('capture',q,lengths=(1000.,3000.));features=problem.feats.heads;cache.meta['identity']={'fixture':'runtime','q':q};share={}
    with tempfile.TemporaryDirectory() as td:
     td=pathlib.Path(td)
     ref,rr,rl=G.head_fit(None,state,cache,cache,features,[1,1],.02,td/'ref')
     got,r,l=m.head_fit(state,cache,cache,features,[1,1],.02,td/'candidate',share=share,block_elems=16384,log=lambda *a:None)
     assert rr['solver_converged'] and r['solver_converged'] and r['verification']['passed'],r['solver_reason']
     np.testing.assert_allclose(l,rl,rtol=1e-7,atol=1e-9)
     assert r['init_source']['confirmation']['agree'];assert r['files']['head']['sha256'] and r['files']['losses']['sha256']
     ids=[id(p) for p in share['precond'].parts]
     _,reuse,ll=m.head_fit(state,cache,cache,features,[1,1],.02,td/'candidate',share=share,block_elems=16384,log=lambda *a:None)
     assert reuse['reused'] and reuse['reuse_check']['fresh_residual']<=H.L_TOL;np.testing.assert_array_equal(ll,l)
     _,second,_=m.head_fit(state,cache,cache,features,[1,1],.03,td/'second',share=share,block_elems=16384,log=lambda *a:None)
     assert second['solver_converged'] and second['init_source']['cached'];assert ids==[id(p) for p in share['precond'].parts]
     prior,pr,pl=m.head_fit(state,cache,cache,features,[2,2],.02,td/'grown',initial=got,share=share,block_elems=16384,log=lambda *a:None)
     reference,rref,lref=G.head_fit(None,state,cache,cache,features,[2,2],.02,td/'refgrown',initial=ref)
     assert pr['solver_converged'] and rref['solver_converged'];np.testing.assert_allclose(pl,lref,rtol=1e-7,atol=1e-9)
     assert pr['identity']['prior']==G.fit_identity(cache,cache,features,[2,2],.02,H.SVD_PURPOSE,got)['prior']
     def check():
      if list((td/'resume').glob('fit_state.*.pt')):raise Interrupted()
     try:
      m.head_fit(state,cache,cache,features,[1,1],.02,td/'resume',share=share,block_elems=16384,check=check,log=lambda *a:None)
      raise AssertionError('no interruption')
     except Interrupted:pass
     assert not (td/'resume/result.json').exists()
     _,resumed,resumed_l=m.head_fit(state,cache,cache,features,[1,1],.02,td/'resume',share=share,block_elems=16384,log=lambda *a:None)
     assert resumed['solver_converged'];np.testing.assert_allclose(resumed_l,l,rtol=1e-9,atol=1e-10)
     try:
      m.head_fit(state,cache,cache,features,[1,1],.03,td/'candidate',share=share,block_elems=16384,log=lambda *a:None)
      raise AssertionError('different result identity overwritten')
     except RuntimeError as e:assert 'distinct fit directory' in str(e)
     with (td/'candidate/G.npy').open('r+b') as f:f.seek(-1,2);v=f.read(1);f.seek(-1,2);f.write(bytes([v[0]^1]))
     try:
      m.head_fit(state,cache,cache,features,[1,1],.02,td/'candidate',share=share,block_elems=16384,log=lambda *a:None)
      raise AssertionError('corrupt result reused')
     except RuntimeError as e:assert 'modified files' in str(e)

