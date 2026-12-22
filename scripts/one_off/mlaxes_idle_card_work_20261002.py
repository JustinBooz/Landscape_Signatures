"""Useful training work during the adaptive-search dependency wait.

Fit the unchanged adequate-capacity full-training content control, which can be
reused by production. No trial is selected or promoted by this driver, and it
does not consume held-out calibration/test data or invent another search grid.
"""
import json,os,time
from types import SimpleNamespace
from explanatory_axes.multilevel import config as C,fit as F,search as S,moments as MO
from explanatory_axes.multilevel.execution import run_resilient_trial
from explanatory_axes.multilevel.store import Store,atomic_json,log,require

store=Store(C.generation('mlaxes_20261002'))
for stage in ('moments.spectra','benchmark','fidelity','dependence'):store.verify(stage)
args=SimpleNamespace(device='cuda',card=int(os.environ['MLAXES_CARD']),threads=8)
MO.set_threads(args);device,name=MO.device_of(args)
spec=S.make_spec(store);cfg=F.TrialConfig(stream='fit',H=spec['ceiling'],Q=0,lambda_a=.01).canonical()
with S.claim(store,cfg.hash()) as acquired:
    require(acquired,'Full-training control already owned by another worker')
    log('parallel-control',f'START {name}: full-training H={cfg.H}, Q=0, {cfg.hash()}')
    start=time.time();record=run_resilient_trial(store,cfg,device,decisive=True)
    atomic_json(store.out/'production'/'early_content_control.json',dict(config=cfg.as_dict(),hash=cfg.hash(),
        status=record['status'],wall_seconds=time.time()-start,
        purpose='full-training adequate-capacity control; reusable, not nominated or frozen'))
    log('parallel-control',f"END {record['status']} in {time.time()-start:.1f}s")
