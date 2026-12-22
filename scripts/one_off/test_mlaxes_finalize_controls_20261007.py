"""Focused CPU tests for bounded final-state recovery, not scientific certification."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from mlaxes_finalize_controls_20261007 import correct

torch.set_num_threads(2)
torch.manual_seed(109)
W = torch.linalg.qr(torch.randn(100, 12, dtype=torch.float64))[0]
for error in (2e-12, 8e-11):
    damaged = W * (1+error/2)
    fixed, rec = correct(damaged)
    assert rec['after'] <= 1e-12 and rec['relative_frobenius_change'] <= 1e-10
    assert torch.max(torch.abs(fixed-W)) < 1e-14
    X = torch.randn(31, 100, dtype=torch.float64)
    assert (X@fixed-X@damaged).norm()/(X@damaged).norm() < 1e-10
for bad in (W, W*1.01, W*float('nan')):
    try:
        correct(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('An ineligible correction was accepted')
print('PASS: bounded correction, unchanged projection to roundoff, rejection of valid/nonfinite/materially invalid bases')

# Integration: original fitter must finalize a converged checkpoint without
# requesting a training source, preserving every convergence observation.
import tempfile
from types import SimpleNamespace
from dataclasses import replace
from mlaxes_finalize_controls_20261007 import prepare
from explanatory_axes.multilevel import fit as F, model as M, synth_engine as SE
from explanatory_axes.multilevel.store import atomic_json
batch = SE.make_batch(51, n_captures=4)
state = SE.make_state([batch], H=5, Q=2)
cfg = F.TrialConfig(stream='fit', H=5, Q=2, alpha=.5)
tracker = M.Convergence()
for _ in range(8):
    tracker.update(1.0)
    if tracker.status == 'converged':
        break
n = len(tracker.trace)
rows = [dict(block='pass', pass_=i, value=1.0) for i in range(n)]
extra = dict(hash=cfg.hash(), passes=n, tracker=tracker.state_dict(), log=rows,
             last_inner=1.0, init={}, recipe=None, seconds={})
state = replace(state, W=state.W*(1+2e-12))
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    F._save(d/'checkpoint.pt', state, extra)
    F._write_trace(d/'trace.json', cfg, extra, 'failed', {})
    atomic_json(d/'done.json', dict(status='failed', config=cfg.as_dict(),
                fit=dict(failures=['constraint violation'])) )
    atomic_json(d/'config.json', dict(config=cfg.as_dict()))
    rec=prepare(SimpleNamespace(), d, 'cpu')
    class ForbiddenProvider:
        def __getattr__(self, name):
            raise AssertionError('Recovery attempted training: '+name)
    recovered, result=F._fit(None,cfg,torch.device('cpu'),ForbiddenProvider(),d,F.Meter(torch.device('cpu')),True,None,None,None)
    assert result['status']=='converged' and result['passes']==n
    assert result['constraints']['orthonormality']<=1e-12
    assert (d/'state.pt').exists()
    assert rec['original_tracker']==extra['tracker']
    for name in ('B','mu','mu_c','pi'):
        assert torch.equal(getattr(recovered,name),getattr(state,name))
    # Simulate interruption after the write-ahead receipt: original files are
    # verified and restored before replay, without compounding corrections.
    atomic_json(d/'final_roundoff_correction.json',dict(rec,prepared=False))
    replay=prepare(SimpleNamespace(),d,'cpu')
    assert replay['correction']==rec['correction']
print('PASS: original fitter finalizes corrected checkpoint, original tracker retained, zero training-source access')
