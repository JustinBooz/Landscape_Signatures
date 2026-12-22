"""Continuation checks: registered fidelity rules, mandatory refits, all-axis freeze/resume."""
import numpy as np
import pytest
import torch
from explanatory_axes.multilevel import selection as S, production as P, fit as F, model as M
from explanatory_axes.multilevel.store import StageRefused
from .test_fit import lab


def rec(H, T, S_=1., Q=0):
    cfg = F.TrialConfig(stream='dev', H=H, Q=Q).canonical()
    return dict(hash=cfg.hash(), config=cfg.as_dict(), converged=True, T=T, S=S_, R_T=1-T, D_eval=1.)


def test_fidelity_exact_and_partial_not_se():
    a, b, c = rec(8, .2), rec(16, .1), rec(16, .109)
    eligible, rule = S.compatible([a,b,c])
    assert {r['hash'] for r in eligible} == {b['hash'],c['hash']}
    assert not rule['fidelity_target_met'] and rule['capacity'] == 16
    eligible, _ = S.compatible([a,b,c], tolerance=.005)
    assert eligible == [b]
    d = rec(32,.04)
    assert S.compatible([a,b,c,d])[0] == [d]
    # Repeating observations does not change a variance-fraction gate.
    assert S.compatible([a,b,c]*3)[1] == rule
    with pytest.raises(StageRefused):
        S.compatible([dict(a, converged=False)])
    with pytest.raises(StageRefused):
        S.compatible([a,dict(b,D_eval=2.)])


def test_refit_plan_preserves_halves_and_controls():
    w, c = rec(8,.1,Q=2), rec(16,.08)
    p = S.plan_refits(w,c,128)
    assert {(r['role'],r['stream']) for r in p} >= {
        ('candidate','fit'),('candidate','fitA'),('candidate','fitB'),
        ('position_reassigned','fitA'),('position_reassigned','fitB'),
        ('adequate_larger_content','fit'),('parameter_matched_content','fit')}
    assert all(r['config']['stream'] in ('fit','fitA','fitB') for r in p)
    assert all(r['config']['lambda_a'] == w['config']['lambda_a'] for r in p if r['role']=='candidate')


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))])
def test_axis_freeze_is_training_only_complete_and_resumable(lab,device):
    cfg = F.TrialConfig(stream='dev',H=4).canonical()
    done = F.run_trial(lab.store,cfg,provider=lab.prov,device=device,controls=())
    assert done['converged']
    d = lab.tmp/'axes'
    r = P.freeze_axes(lab.store,cfg,device,lab.prov,d)
    z = np.load(r['axes'])
    assert z['scene_V'].shape == (4,4) and z['patch_variance'].shape == (4,)
    state, _, _ = M.load_checkpoint(r['state'])
    tb = M.as_torch(lab.dev.batch)
    th = M.view_solve(tb,state)
    V, ev, mean = M.scene_rotation(th,tb.omega,state)
    np.testing.assert_allclose(z['scene_variance'],ev.numpy(),atol=1e-12)
    # Production GEMMs use float32; CPU/CUDA reductions differ at that precision.
    np.testing.assert_allclose(z['scene_mean'],mean.numpy(),atol=2e-8,rtol=1e-5)
    old = z['scene_V'].copy()
    r2 = P.freeze_axes(lab.store,cfg,device,lab.prov,d)
    np.testing.assert_allclose(old,np.load(r2['axes'])['scene_V'],atol=1e-12)
    assert r2['capture_mass'] == r['capture_mass']
