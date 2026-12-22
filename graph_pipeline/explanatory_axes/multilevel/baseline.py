"""Predetermined full-fit content control from the completed fit-cell eigen unit.

May run before unrelated global/dev spectral diagnostics. It verifies inventory,
partitions, accumulated moments, benchmark, and the individual fit-cell basis;
never fabricates a spectra receipt or performs adaptive selection. The regular
trial store makes this full-training control reusable in subsequent refits.
"""
from argparse import ArgumentParser
from . import config as C, fit as F, moments as MO
from .execution import run_resilient_trial
from .store import Store, require, atomic_json, log


def main():
    p=ArgumentParser();p.add_argument('--gen',default=C.GEN_PRODUCTION);p.add_argument('--card',type=int,required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--device',default='cuda')
    a=p.parse_args();MO.set_threads(a);device,name=MO.device_of(a)
    st=Store(C.generation(a.gen))
    for stage in ('inventory','partitions','moments.accumulate','benchmark'):
        st.verify(stage)
    prov=F.StoreProvider(st,fit_batch=1024,eval_batch=1024)
    basis=prov.stored_basis('fit')
    require(basis is not None,'The individual full-fit cell eigendecomposition is not complete/verified')
    moments=prov.moments('fit')
    require(basis['passes']==list(moments['passes']),'Fit-cell basis and accumulated moments differ')
    cfg=F.TrialConfig(stream='fit',H=int(st.gen.H_rungs[0]),Q=0,alpha=0,lambda_a=.01).canonical()
    log('baseline',f'START predetermined full-training content control H={cfg.H}, Q=0, lambda_a=.01 on {name}')
    rec=run_resilient_trial(st,cfg,device,provider=prov)
    atomic_json(st.out/'production'/'initial_baseline.json',dict(
        hash=cfg.hash(),config=cfg.as_dict(),status=rec['status'],trial=rec['dir'],
        basis=basis['record'],selection=rec.get('eval',{}).get('selection'),
        purpose='predetermined full-training content control; no adaptive choices',
        global_and_development_spectra_required=False,claims_frozen=False))
    log('baseline',f"END {rec['status']} {cfg.hash()[:12]}")
    return 0 if rec['status']=='converged' else 2

if __name__=='__main__':
    raise SystemExit(main())
