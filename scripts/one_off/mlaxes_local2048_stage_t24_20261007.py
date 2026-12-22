#!/usr/bin/env python3
"""Run a genuine existing stage in the isolated local 2048 release workspace, under the 24-hour tranche
(mlaxes_local2048_tranche24_20261007). Same as mlaxes_local2048_stage_20261007.py (Codex) otherwise: scoped Store, original
DISPATCH stages, original certification checks and Store.verify, the memory adapters, linked adoption of recorded heads.
Threads from MLAXES_THREADS (default 16: the machine has 24 cores and nothing else runs)."""
import os,sys,json,time,importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
OUT=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
COLD=Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
THREADS=int(os.environ.get('MLAXES_THREADS','16'))
def main():
    import torch
    from explanatory_axes.multilevel import config as C,fit as F,model as M,geo_route as RT
    from explanatory_axes.multilevel.store import Store,atomic_json,sha
    from explanatory_axes.multilevel.certification import load_certifications
    from explanatory_axes.multilevel.cli import DISPATCH
    from mlaxes_local2048_scope_20261007 import install
    from mlaxes_local2048_tranche24_20261007 import install as tranche
    from mlaxes_visual_memory_20261006 import install as temporaries
    from mlaxes_release_pass_memory_20261007 import install as pass_memory
    from mlaxes_host_grams_20261007 import install as host_grams,move_fixed
    os.environ.pop('MLAXES_GEO_CLOUD_CONFIG',None)
    load_certifications();torch.set_num_threads(THREADS)
    scope=install();temporaries();pass_memory();host_grams()
    tranche_record=tranche(OUT/'geographic_production'/'head_screen')
    two_component=None
    old_fixed=F._Context.fixed
    F._Context.fixed=lambda ctx:move_fixed(ctx,old_fixed(ctx))
    # Existing accepted head/loss arrays are read through links, not duplicated.
    adopt=RT.adopt
    def linked(source,directory,*args,**kwargs):
        source,directory=Path(source),Path(directory);directory.mkdir(parents=True,exist_ok=True)
        if source.resolve()!=directory.resolve():
            for name in ('heads.pt','G.npy'):
                dest=directory/name
                if not dest.exists():dest.symlink_to((source/name).resolve())
        return adopt(source,directory,*args,**kwargs)
    RT.adopt=linked
    # Store.require_space's out-cap accounting stats every file under OUT and follows file symlinks (adopted heads / G arrays and
    # the moved 13 GB head files point at other disks): ~250 GB apparent vs ~48 GB on disk (final_test refused 2026-10-08 05:52).
    # The free-space reserve (20 GB) and the disk watchers protect EXTERNAL_1; the cap is set from MLAXES_ROOT_CAP_GB (Codex's 70 default).
    gen=replace(C.generation('mlaxes_20261002'),out=OUT,cold=COLD/'cold',root_cap_bytes=int(os.environ.get('MLAXES_ROOT_CAP_GB','70'))<<30)
    store=Store(gen);stage=sys.argv[1]
    if stage=='characterize' and os.environ.get('MLAXES_CHARACTERIZE_WORKER') and (OUT/'CHARACTERIZE_CANCELLED.json').exists():
        print('characterize worker: the confirmatory characterization was cancelled by the user (CHARACTERIZE_CANCELLED.json); nothing to do',flush=True);return
    if os.environ.get('MLAXES_TWO_COMPONENT','0')=='1' and stage=='production_fit':
        import mlaxes_local2048_two_component_20261007 as TC
        _vcfg=F.TrialConfig.from_dict(json.loads((OUT/'production'/'visual_production.json').read_text())['visual_nomination']['config'])
        two_component=TC.install(store,vcfg=_vcfg,provider=F.StoreProvider(store,fit_batch=1024,eval_batch=1024),device='cpu')   # CPU: the stage holds ~30 GiB on the card; the saved state is device-independent (CUDA OOM 18:37)
    args=SimpleNamespace(device='cuda',card=int(os.environ.get('MLAXES_CARD','0')),threads=THREADS,gen=gen.name,rebuild=False)   # MLAXES_CARD: the second-card ladder worker (2026-10-12)
    receipt=OUT/'continuation_status.json'
    atomic_json(receipt,dict(stage=stage,state='running',pid=os.getpid(),time=time.time(),scope=scope,
                             tranche=tranche_record['scope'],threads=THREADS))
    original_write=store.write_receipt
    def scoped_receipt(*a,**kw):
        kw['extra']=dict(kw.get('extra') or {},local_execution_scope=dict(minimum_length_m=2048,
            runner_sha256=sha(Path(__file__)),scope_adapter_sha256=sha(ROOT/'scripts/one_off/mlaxes_local2048_scope_20261007.py'),
            tranche_24h=dict(tranche_record['scope'],refused=dict(tranche_record['counts'])),
            two_component=two_component))
        return original_write(*a,**kw)
    store.write_receipt=scoped_receipt
    try:
        with store.lock(os.environ.get('MLAXES_STAGE_LOCK',stage)):   # a characterization worker takes its own lock (2026-10-09)
            # MLAXES_FORCE_STAGE=<stage>: run a stage that holds a (partial) receipt, e.g. the confirmatory characterization rerun
            # (2026-10-09; the partial receipt stays so the chain's later stages verify; the rerun replaces it when it finishes).
            if not store.done(stage) or os.environ.get('MLAXES_FORCE_STAGE')==stage:
                mod,fn=DISPATCH[stage];getattr(importlib.import_module('explanatory_axes.multilevel.'+mod),fn)(store,args)
            store.verify(stage)
        atomic_json(receipt,dict(stage=stage,state='completed',time=time.time(),tranche=tranche_record['scope']))
    except BaseException as e:
        atomic_json(receipt,dict(stage=stage,state='attention_required',error=str(e),time=time.time()));raise
if __name__=='__main__':main()
