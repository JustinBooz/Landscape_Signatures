"""SHA-bound GPU execution overlay for the sealed adaptive/joint cloud worker."""
import hashlib
import gc
import inspect
import json
from pathlib import Path
import runpy
import sys

H = Path('/workspace/handoff')
approval = json.loads((H/'learned_approval.json').read_text())
assert approval['approved']
for p,want in approval['files'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==want,p
request = Path(sys.argv[sys.argv.index('--request')+1])
r = json.loads(request.read_text())
package = Path('/workspace/adaptive_'+r['package'][:12])
manifest = json.loads((package/'PACKAGE.json').read_text())
assert manifest['package']==r['package']
sys.path.insert(0,str(package/'graph_pipeline'))
from explanatory_axes.multilevel import geo_large as LG,geo_multi_fit as MF
requested_device = sys.argv[sys.argv.index('--device')+1] if '--device' in sys.argv else 'cuda:0'
if requested_device.startswith('cuda') and not LG.torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable: refuse a silent CPU production fallback')
from explanatory_axes.multilevel.store import atomic_json
import gpu_schwarz as GS
GS.install(LG)
import learned_execution as LE
import accelerated_solve as ACC
import gpu_factor_policy as GFP
limits=json.loads((H/'execution_limits.json').read_text())
execution=LE.install(LG,'/workspace/exact_grams',limits['workspace_limit_bytes'])
from explanatory_axes.multilevel import geo_local as GL
import bounded_head_save
bounded_head_save.install(GL)
import window_products as WR
window_rows,original_rows=WR.install(GL,LG.H)
checked_rows=GL.LocalHead.rows
def scoped_rows(self,coords,centred=True):
    return checked_rows(self,coords,centred) if float(self.length)<=1024 else original_rows(self,coords,centred)
GL.LocalHead.rows=scoped_rows
execution['window_products']='length <=1024; independent bounded float64 windows'
original_plan = LG.plan


def gpu_plan(head,*args,**kwargs):
    if head.device.type == 'cuda':
        gc.collect()
        LG.torch.cuda.empty_cache()
    result = original_plan(head,*args,**kwargs)
    result=GFP.promote(LG,head,ACC.stronger_plan(LG,head,result))
    result['gpu_execution_policy'] = GS.SHA
    result['unused_cuda_cache_released_before_admission'] = True
    return result


LG.plan = gpu_plan
original = MF.head_fit
signature = inspect.signature(original)


def head_fit(*args,**kwargs):
    heads,record,losses = original(*args,**kwargs)
    if not record.get('reused'):
        record = dict(record,gpu_schwarz_execution=dict(GS.RUNTIME),learned_execution=execution)
        directory = signature.bind(*args,**kwargs).arguments['directory']
        atomic_json(Path(directory)/'result.json',record)
    return heads,record,losses


MF.head_fit = head_fit
worker = package/'scripts/cloud/geography/adaptive_worker.py'
sys.argv[0] = str(worker)
runpy.run_path(str(worker),run_name='__main__')
