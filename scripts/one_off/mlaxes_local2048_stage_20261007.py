#!/usr/bin/env python3
"""Run a genuine existing stage in an isolated local 2048 release workspace."""
import os,sys,json,time,importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
OUT=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
COLD=Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
def main():
    import torch
    from explanatory_axes.multilevel import config as C,fit as F,model as M,geo_route as RT
    from explanatory_axes.multilevel.store import Store,atomic_json,sha
    from explanatory_axes.multilevel.certification import load_certifications
    from explanatory_axes.multilevel.cli import DISPATCH
    from mlaxes_local2048_scope_20261007 import install
    from mlaxes_visual_memory_20261006 import install as temporaries
    from mlaxes_release_pass_memory_20261007 import install as pass_memory
    from mlaxes_host_grams_20261007 import install as host_grams,move_fixed
    os.environ.pop('MLAXES_GEO_CLOUD_CONFIG',None)
    load_certifications();torch.set_num_threads(8)
    scope=install();temporaries();pass_memory();host_grams()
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
    gen=replace(C.generation('mlaxes_20261002'),out=OUT,cold=COLD/'cold',root_cap_bytes=70<<30)
    store=Store(gen);stage=sys.argv[1]
    args=SimpleNamespace(device='cuda',card=0,threads=8,gen=gen.name,rebuild=False)
    receipt=OUT/'continuation_status.json'
    atomic_json(receipt,dict(stage=stage,state='running',pid=os.getpid(),time=time.time(),scope=scope))
    original_write=store.write_receipt
    def scoped_receipt(*a,**kw):
        kw['extra']=dict(kw.get('extra') or {},local_execution_scope=dict(minimum_length_m=2048,
            runner_sha256=sha(Path(__file__)),scope_adapter_sha256=sha(ROOT/'scripts/one_off/mlaxes_local2048_scope_20261007.py')))
        return original_write(*a,**kw)
    store.write_receipt=scoped_receipt
    try:
        with store.lock(stage):
            if not store.done(stage):
                mod,fn=DISPATCH[stage];getattr(importlib.import_module('explanatory_axes.multilevel.'+mod),fn)(store,args)
            store.verify(stage)
        atomic_json(receipt,dict(stage=stage,state='completed',time=time.time()))
    except BaseException as e:
        atomic_json(receipt,dict(stage=stage,state='attention_required',error=str(e),time=time.time()));raise
if __name__=='__main__':main()
