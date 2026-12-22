"""Fit independent, already selected visual refits on the second owned GPU.

Uses the frozen selection plan verbatim. The production coordinator remains the
only writer of its stage receipt. Shared per-trial locks prevent overlapping
fits; any result completed here is checked and reused by that coordinator.
"""
import json,os,time
from types import SimpleNamespace
from pathlib import Path
from explanatory_axes.multilevel import config as C,fit as F,moments as MO
from explanatory_axes.multilevel.execution import run_resilient_trial
from explanatory_axes.multilevel.store import Store,StageRefused,atomic_json,log,require

store=Store(C.generation('mlaxes_20261002'))
store.verify('select')
plan=json.loads((store.out/'selection'/'selection.json').read_text())['production_plan']
args=SimpleNamespace(device='cuda',card=int(os.environ['MLAXES_CARD']),threads=8)
MO.set_threads(args);device,name=MO.device_of(args)
directory=store.out/'production'/'parallel_refits';directory.mkdir(parents=True,exist_ok=True)
# The coordinator starts with the full candidate. Its next roles are the two
# candidate halves; do those now, followed by spatial controls. This changes
# execution order, not the registered comparison or its data.
priority={('candidate','fitA'):0,('candidate','fitB'):1,
          ('position_reassigned','fitB'):2,('position_reassigned','fitA'):3,
          ('position_reassigned','fit'):4,('adequate_larger_content','fit'):5,
          ('parameter_matched_content','fit'):6,
          ('content_fallback','fitB'):7,('content_fallback','fitA'):8}
todo=sorted((row for row in plan if (row['role'],row['stream']) in priority),
            key=lambda row:priority[row['role'],row['stream']])
require(len(todo)==9 and len({r['hash'] for r in todo})==9,'Selected plan differs from the independent-refit schedule')
log('parallel-refits',f'START {name}: {len(todo)} previously selected, independent trial identities')
for row in todo:
    cfg=F.TrialConfig.from_dict(row['config'])
    require(cfg.hash()==row['hash'],'Production refit config hash mismatch')
    started=time.time();status='unknown';reason=None
    try:
        if F.trial_record(store,cfg) is not None:
            status='already complete'
        else:
            log('parallel-refits',f"START {row['role']} {row['stream']} H={cfg.H} Q={cfg.Q} {cfg.hash()[:12]}")
            result=run_resilient_trial(store,cfg,device,decisive=True)
            status=result['status'];reason=result.get('reason')
    except StageRefused as error:
        # The coordinator may reach the same config first. Its own trial lock
        # determines ownership, so this worker advances to independent work.
        status='held by another process or unavailable';reason=str(error)
    receipt=dict(role=row['role'],stream=row['stream'],hash=cfg.hash(),status=status,
                 seconds=time.time()-started,reason=reason)
    atomic_json(directory/f'{cfg.hash()}.json',receipt)
    log('parallel-refits',f"END {row['role']} {row['stream']} {status} in {receipt['seconds']:.1f}s")
