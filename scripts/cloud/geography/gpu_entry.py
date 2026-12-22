"""Install a SHA-checked execution adapter without modifying sealed scientific code."""
import hashlib
import gc
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

H = Path('/workspace/handoff')
approval = json.loads((H/'gpu_schwarz_approval.json').read_text())
assert approval['approved']
for p, want in approval['files'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == want, p
spec = importlib.util.spec_from_file_location('operational',H/'optimized_entry_reviewed_20261006.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
op.install()
from explanatory_axes.multilevel import geo_large as LG
if not LG.torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable: refuse a silent CPU production fallback')
import gpu_schwarz as GS
GS.install(LG)
load = LG.H.FitCheckpoint.load
original_plan = LG.plan


def gpu_plan(head,*args,**kwargs):
    if head.device.type == 'cuda':
        gc.collect()
        LG.torch.cuda.empty_cache()
    result = original_plan(head,*args,**kwargs)
    result['gpu_execution_policy'] = GS.SHA
    result['unused_cuda_cache_released_before_admission'] = True
    return result


def checked_load(self):
    saved = load(self)
    expected = os.environ.get('GEO_GPU_EXPECT_CHECKPOINT_KEY')
    if expected:
        assert saved is not None and self.key == expected, 'Required saved checkpoint did not resume'
        assert saved['cycle'] >= int(os.environ['GEO_GPU_EXPECT_CYCLE']), 'Checkpoint progress lost'
        del os.environ['GEO_GPU_EXPECT_CHECKPOINT_KEY']
    return saved


LG.H.FitCheckpoint.load = checked_load
LG.plan = gpu_plan
print('GPU-first Schwarz execution adapter '+GS.SHA+'; numerical gates unchanged',flush=True)
program = sys.argv.pop(1)
runpy.run_path(program,run_name='__main__')
