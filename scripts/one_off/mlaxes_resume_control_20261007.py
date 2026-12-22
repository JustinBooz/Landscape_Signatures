#!/usr/bin/env python3
"""Resume alpha .25 with freed pass statistics, then bounded finalization."""
import json
import os
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]

def main():
    sys.stdout=sys.stderr=open(ROOT/'v2_data/logs/mlaxes_resume_alpha025_20261007.log','a',buffering=1)
    import faulthandler
    faulthandler.enable(file=sys.stderr)
    faulthandler.dump_traceback_later(180,repeat=True,file=sys.stderr)
    print('Resume runner starting',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    import torch
    from explanatory_axes.multilevel import config as C, fit as F
    from explanatory_axes.multilevel.store import Store,atomic_json,sha
    from explanatory_axes.multilevel.execution import run_resilient_trial
    from explanatory_axes.multilevel.certification import load_certifications
    import mlaxes_readahead_v2_20261003 as RA
    import mlaxes_initmemo_20261003 as MEMO
    from mlaxes_visual_memory_20261006 import install as temporaries
    from mlaxes_release_pass_memory_20261007 import install as pass_memory
    from mlaxes_host_grams_20261007 import install as host_grams,move_fixed
    torch.set_num_threads(8)
    load_certifications()
    store=Store(C.generation('mlaxes_20261002'))
    store.verify('select')
    d=next((store.out/'trials').glob('b76fc31a*'))
    cfg=F.TrialConfig.from_dict(json.loads((d/'config.json').read_text())['config'])
    assert RA.certified()
    adapters=dict(temporaries=temporaries(),pass_memory=pass_memory(),host_grams=host_grams())
    from explanatory_axes.multilevel import model as M
    original_pass_stats=M.pass_stats
    def report_pass(batches,*args,**kwargs):
        started=time.time()
        counts=dict(views=0,batches=0,started=started,state='running')
        atomic_json(d/'current_pass_progress.json',dict(counts,updated=time.time()))
        print('Entering pass accumulation',time.strftime('%H:%M:%S'),flush=True)
        def tracked():
            last=0
            for b in batches:
                yield b
                counts['views']+=len(b.rows)
                counts['batches']+=1
                if time.time()-last>=30:
                    last=time.time()
                    atomic_json(d/'current_pass_progress.json',dict(counts,updated=last,
                                gpu_allocated_bytes=torch.cuda.memory_allocated()))
        result=original_pass_stats(tracked(),*args,**kwargs)
        atomic_json(d/'current_pass_progress.json',dict(counts,state='accumulated',updated=time.time()))
        return result
    M.pass_stats=report_pass
    original_fixed=F._Context.fixed
    def report_fixed(ctx):
        print('Loading fixed statistics',time.strftime('%H:%M:%S'),flush=True)
        value=move_fixed(ctx,original_fixed(ctx))
        torch.cuda.empty_cache()
        print('Fixed statistics loaded',time.strftime('%H:%M:%S'),flush=True)
        return value
    F._Context.fixed=report_fixed
    provider=RA.provider_class()(store,readers=8,depth=24)
    provider.fit_batch=provider.eval_batch=1024
    from mlaxes_eval_tables_20261007 import install as cache_eval_tables
    original_evaluate=F.EV.evaluate_state
    evaluation_cache={}
    def evaluate(*args,**kwargs):
        if not evaluation_cache:
            evaluation_cache['stats']=cache_eval_tables()
        return original_evaluate(*args,**kwargs)
    F.EV.evaluate_state=evaluate
    memo=MEMO.EvalMemo(cfg.hash(),root=Path('/media/jubooz/Data_1/mlaxes_eval_recovery_20261007'),log=lambda m:print(m,flush=True)).install()
    atomic_json(d/'memory_recovery_20261007.json',dict(started=time.time(),adapters=adapters,
                runner_sha256=sha(Path(__file__)),batch=1024,checkpoint_sha256=sha(d/'checkpoint.pt'),
                device=torch.cuda.get_device_name(0),policy='same arithmetic; release previous pass statistics before allocation'))
    try:
        result=run_resilient_trial(store,cfg,'cuda:0',provider=provider,decisive=True)
    finally:
        memo.flush()
    print('Training result',result['status'],result.get('reason'),flush=True)
    if result['status']=='failed':
        os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'scripts/one_off/mlaxes_finalize_controls_20261007.py'),
                                '--prefix','b76fc31a','--batch','1024'])
    assert result['status']=='converged',result['status']
    atomic_json(d/'memory_recovery_complete.json',dict(status=result['status'],passes=result['passes'],time=time.time()))
    memo.clear()

if __name__=='__main__':
    main()
