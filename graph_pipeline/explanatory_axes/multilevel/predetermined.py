"""Registered starting-H controls while the training-only dependence pilot runs.
No adaptive ridge/architecture choice, pruning, confidence claim or stage receipt.
The shared trial locks and original GPU-hour journal are used by both cards;
subsequent adaptive search reuses these exact trials and accounts for their cost.
"""
import argparse
import os
import time
from . import config as C, fit as F, search as S, moments as MO
from .execution import run_resilient_trial
from .store import Store,log


def run(store,args):
    for stage in ('moments.spectra','benchmark'):
        store.verify(stage)
    MO.set_threads(args)
    device,name=MO.device_of(args)
    H=int(store.gen.H_rungs[0])
    configs=[('B1',S.cfg_of(H,lambda_a=x)) for x in [0.01]+[x for x in S.LA_GRID if x!=.01]+[0.]]
    configs += [('B2',S.cfg_of(H,Q=int(q))) for q in store.gen.Q_rungs if q>0]
    provider=F.StoreProvider(store)
    for block,cfg in configs:
        with S.claim(store,cfg.hash()) as acquired:
            if not acquired or F.trial_record(store,cfg) is not None:
                continue
            spent=S.spent_by_group(S.read_journal(store))
            if sum(spent.values())>=S.budget_seconds(store)*S.RESERVATION['B1-B3']:
                log('predetermined','initial visual budget allowance reached; remaining entries stay unsearched')
                break
            log('predetermined',f'START H={cfg.H} Q={cfg.Q} lambda_a={cfg.lambda_a} on {name}; no adaptive choice')
            t0=time.time()
            rec=run_resilient_trial(store,cfg,device,provider=provider)
            S.journal(store,dict(hash=cfg.hash(),block=block,group='B1-B3',kind='predetermined',
                status=rec['status'],gpu_seconds=rec['gpu_seconds'],gpu_seconds_charged=rec['gpu_seconds'],
                wall_s=time.time()-t0,role=args.role,pid=os.getpid(),card=args.card,device=str(device),
                completed=time.strftime('%Y-%m-%d %H:%M:%S'),before_adaptive_selection=True))
            log('predetermined',f"END {rec['status']} {cfg.hash()[:12]}")


def main():
    p=argparse.ArgumentParser();p.add_argument('--gen',default=C.GEN_PRODUCTION)
    p.add_argument('--device',default='cuda');p.add_argument('--card',type=int,required=True)
    p.add_argument('--threads',type=int,default=8);p.add_argument('--role',default='predetermined')
    p.add_argument('--check-complete',action='store_true')
    a=p.parse_args();store=Store(C.generation(a.gen))
    if a.check_complete:
        H=int(store.gen.H_rungs[0])
        cfgs=[S.cfg_of(H,lambda_a=x) for x in S.LA_GRID+[0.]]+[S.cfg_of(H,Q=int(q)) for q in store.gen.Q_rungs if q>0]
        raise SystemExit(0 if all(F.trial_record(store,c) is not None for c in cfgs) else 1)
    run(store,a)

if __name__=='__main__': main()
