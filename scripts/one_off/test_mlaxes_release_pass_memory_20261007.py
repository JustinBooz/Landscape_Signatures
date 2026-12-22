import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/'graph_pipeline'), str(Path(__file__).resolve().parent)]
import torch
import weakref
from explanatory_axes.multilevel import model as M, synth_engine as SE
from mlaxes_release_pass_memory_20261007 import install
torch.set_num_threads(2)
b = SE.make_batch(29, n_captures=5)
s = SE.make_state([b], H=5, Q=2, device=(sys.argv[1] if len(sys.argv)>1 else 'cpu'))
baseline, logs, tracker = M.run_passes([b], s.clone(), dense_data=True, max_passes=3, update_basis=True)
receipt = install()
original = M.pass_stats
refs = []
def checked(*args, **kwargs):
    assert all(r() is None for r in refs), 'Prior statistics survive next-pass allocation'
    st = original(*args, **kwargs)
    refs.append(weakref.ref(st))
    return st
M.pass_stats = checked
actual, actual_logs, actual_tracker = M.run_passes([b], s.clone(), dense_data=True, max_passes=3, update_basis=True)
if s.device.type == 'cpu':
    assert torch.equal(actual.W, baseline.W) and torch.equal(actual.B, baseline.B)
    assert actual_tracker.state_dict() == tracker.state_dict()
    for x,y in zip(logs,actual_logs):
        assert str(x)==str(y)
else:
    # CUDA sparse atomics are not bitwise deterministic across independent fits.
    assert torch.allclose(actual.W,baseline.W,atol=1e-6,rtol=1e-6)
    assert torch.allclose(actual.B,baseline.B,atol=1e-6,rtol=1e-6)
    assert actual_tracker.status==tracker.status
    assert max(abs(x-y) for x,y in zip(actual_tracker.trace,tracker.trace))<1e-6
print('PASS: CPU exact equality / CUDA sparse-atomic parity; prior statistics released before every next pass',
      'max_W_difference',float((actual.W-baseline.W).abs().max()),
      'max_B_difference',float((actual.B-baseline.B).abs().max()),receipt)
