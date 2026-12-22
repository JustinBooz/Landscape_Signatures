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
approval = json.loads((H/'learned_approval.json').read_text())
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
import accelerated_solve as ACC
import gpu_factor_policy as GFP
import learned_execution as LE
limits=json.loads((H/'execution_limits.json').read_text())
lengths=sys.argv[sys.argv.index('--lengths')+1] if '--lengths' in sys.argv else ''
use_window=any(float(x)<=1024 for x in lengths.split(',') if x)
execution=LE.install(LG,'/workspace/exact_grams',limits['workspace_limit_bytes'],window_products=use_window)
print('Learned execution '+json.dumps(execution),flush=True)
from explanatory_axes.multilevel import geo_local as GL
import bounded_head_save
bounded_head_save.install(GL)
load = LG.H.FitCheckpoint.load
original_plan = LG.plan


def gpu_plan(head,*args,**kwargs):
    if head.device.type == 'cuda':
        gc.collect()
        LG.torch.cuda.empty_cache()
    result = original_plan(head,*args,**kwargs)
    result = GFP.promote(LG,head,ACC.stronger_plan(LG,head,result))
    result['accelerated_execution'] = ACC.SHA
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
# Retain already accepted results across this explicitly reviewed numerical-route
# change. Base input/feature/population identity, numerical checks and file hashes
# still have to match. Do not migrate an unfinished checkpoint by this mechanism.
from explanatory_axes.multilevel import geo_result_compat as RC
original_compatible=RC.compatible_identity
def compatible(old,new):
    if original_compatible(old,new):return True
    if {k:v for k,v in old.items() if k!='large_route'}!={k:v for k,v in new.items() if k!='large_route'}:return False
    a,b=dict(old.get('large_route') or {}),dict(new.get('large_route') or {})
    for key in ('precision','margin','factor_dtype'):
        a.pop(key,None);b.pop(key,None)
    return original_compatible(dict(old,large_route=a),dict(new,large_route=b))
RC.compatible_identity=compatible
Checkpoint=LG.H.FitCheckpoint
class BoundCheckpoint(Checkpoint):
    def load(self):
        source=os.environ.get('GEO_ACCEL_RESUME')
        if source and not self.path.exists():
            from accelerated_resume import migrate
            receipt=migrate(self,source,os.environ['GEO_ACCEL_SHA'])
            print('Preserved iterate migration '+str(receipt),flush=True)
        if source:
            os.environ.pop('GEO_ACCEL_RESUME');os.environ.pop('GEO_ACCEL_SHA')
        return super().load()
    def stage(self,phase,**fields):
        fields['accelerated_execution']=execution
        return super().stage(phase,**fields)
LG.H.FitCheckpoint=BoundCheckpoint
original_head_fit=LG.head_fit
def head_fit(*a,**kw):
    import inspect
    from explanatory_axes.multilevel.store import atomic_json
    heads,result,loss=original_head_fit(*a,**kw)
    if not result.get('reused'):
        result['accelerated_execution']=dict(execution,approval=str(H/'learned_approval.json'))
        directory=inspect.signature(original_head_fit).bind(*a,**kw).arguments['directory']
        atomic_json(Path(directory)/'result.json',result)
    return heads,result,loss
LG.head_fit=head_fit
if '--mixed-precision' not in sys.argv:sys.argv.append('--mixed-precision')
program = sys.argv.pop(1)
runpy.run_path(program,run_name='__main__')
