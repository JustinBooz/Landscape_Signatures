import copy,json,os
import numpy as np
import pytest,torch
from .test_geographic import problem_of
from explanatory_axes.multilevel import geo_heads as H,geo_large as LG,geographic as G,geo_cholesky_bounded as B

@pytest.mark.parametrize('n,block',[(17,4),(16,4),(3,8)])
def test_tiled_centering_matches_original(n,block):
    torch.manual_seed(2);A=torch.randn(n,n,dtype=torch.float64);c=torch.randn(n,dtype=torch.float64);p=torch.randn(n,dtype=torch.float64)
    ref=A+A.T;ref-=torch.outer(c,p)+torch.outer(p,c);ref+=.7*torch.outer(c,c)
    torch.testing.assert_close(B.center_gram_inplace(A,c,p,.7,block),ref,rtol=0,atol=0)

@pytest.mark.parametrize('q',[0,2])
def test_cell_statistics_exact_and_resumable(tmp_path,q):
    state,cache,p=problem_of('capture',q,lengths=(1000.,));head=p.feats.heads[0]
    lay=LG.RowLayout(cache,head,device=head.device,block_elems=16384)
    expected=LG.statistics(cache,head,lay,q,path=tmp_path/'ref',log=lambda *a:None)
    actual=B.statistics(cache,head,lay,q,path=tmp_path/'new',every_s=0,log=lambda *a:None)
    for k in ['C','G0','tr0','trc','sd1','sw']:
        torch.testing.assert_close(torch.as_tensor(actual[k]).cpu(),torch.as_tensor(expected[k]).cpu(),rtol=1e-12,atol=1e-14)
    again=B.statistics(cache,head,lay,q,path=tmp_path/'new',log=lambda *a:None)
    torch.testing.assert_close(again['G0'],actual['G0'],rtol=0,atol=0)
    assert list((tmp_path/'new').glob('cellgram_*/group_*.pt'))

@pytest.mark.parametrize('q',[0,2])
def test_migrated_fit_preserves_cycles_and_problem(tmp_path,q,monkeypatch):
    state,cache,p=problem_of('capture',q,lengths=(1000.,));head=p.feats.heads[0];share={};cache.meta['identity']={'fixture':'bounded-cholesky','Q':q}
    class Pause(Exception):pass
    old=tmp_path/'old'
    def stop():
        for f in old.glob('fit_state.*.pt'):
            z=torch.load(f,weights_only=True)
            if z['phase']=='stats' and z['cycle']>=1:raise Pause()
    with pytest.raises(Pause):
        LG.head_fit(state,cache,cache,head,[1],.02,old,route='schwarz',margin=.25,block_elems=16384,verify_chunk=2048,check=stop,log=lambda *a:None)
    source=next(old.glob('fit_state.*.pt'));z=torch.load(source,weights_only=True)
    monkeypatch.setenv('GEO_CHOLESKY_RESUME',str(source));monkeypatch.setenv('GEO_CHOLESKY_RESUME_SHA',B.sha(source))
    monkeypatch.setattr(LG,'statistics',B.statistics);monkeypatch.setattr(H,'FitCheckpoint',B.MigratingCheckpoint)
    _,r,l=LG.head_fit(state,cache,cache,head,[1],.02,old,route='cholesky',block_elems=16384,verify_chunk=2048,log=lambda *a:None)
    assert r['solver_converged'] and r['verification']['passed']
    receipt=json.loads(next(old.glob('*.migration.json')).read_text());assert receipt['retained_cycle']==z['cycle']
    assert receipt['D_sha']==H.tensors_sha(*z['D']) and receipt['L_sha']==H.tensors_sha(*z['L'])
    _,rr,lr=G.head_fit(None,state,cache,cache,[head],[1],.02,tmp_path/'reference')
    assert rr['solver_converged'];np.testing.assert_allclose(l,lr,rtol=1e-7,atol=1e-9)
    changed=copy.deepcopy(receipt['destination_identity']);changed['lam']='0.03'
    assert B.checkpoint_equations(changed)!=B.checkpoint_equations(z['identity'])

def test_cell_partial_checkpoint_replays_without_double_count(tmp_path,monkeypatch):
    state,cache,p=problem_of('capture',2,lengths=(1000.,));head=p.feats.heads[0]
    lay=LG.RowLayout(cache,head,block_elems=128)
    class Pause(Exception):pass
    original_save=H._save
    def interrupted_save(obj,path):
        original_save(obj,path)
        if Path(path).name.startswith('partial_'):raise Pause()
    from pathlib import Path
    monkeypatch.setattr(H,'_save',interrupted_save)
    stop=None
    with pytest.raises(Pause):
        B.statistics(cache,head,lay,2,path=tmp_path/'interrupted',check=stop,every_s=0,log=lambda *a:None)
    monkeypatch.setattr(H,'_save',original_save)
    got=B.statistics(cache,head,lay,2,path=tmp_path/'interrupted',every_s=0,log=lambda *a:None)
    ref=B.statistics(cache,head,lay,2,path=tmp_path/'reference',every_s=0,log=lambda *a:None)
    for k in ['G0','C','tr0','trc','sd1','sw']:
        torch.testing.assert_close(torch.as_tensor(got[k]),torch.as_tensor(ref[k]),rtol=0,atol=0)
