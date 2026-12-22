#!/usr/bin/env python3
"""Watch existing local recoveries; migrate alpha .25 only at a saved pass."""
import json
import subprocess
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
STATUS=ROOT/'v2_data/local_control_repair_20261007/finish_watch.json'
PY='/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
PREFIXES=('e01cf89c','a9695e07','b76fc31a')

def write(r):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(r,updated=time.time()),indent=2))
    tmp.replace(STATUS)

def active(unit):
    return subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0

def main():
    dirs={p:next((OUT/'trials').glob(p+'*')) for p in PREFIXES}
    migrated=False
    baseline=None
    while True:
        done={p:json.loads((d/'done.json').read_text()) if (d/'done.json').exists() else None for p,d in dirs.items()}
        complete={p:bool(r and r.get('status')=='converged' and 'selection' in r.get('eval',{})) for p,r in done.items()}
        state=dict(complete=complete,migrated=migrated)
        if all(complete.values()):
            write(dict(state,state='all_controls_converged_and_evaluated'))
            return
        if (not (complete['e01cf89c'] and complete['a9695e07'])
                and not active('mlaxes-controls-finalize-v4-20261007')):
            write(dict(state,state='attention_required',reason='finalizer unit ended without both complete evaluations'))
            return
        unit='mlaxes-control025-fast-20261007' if migrated else 'mlaxes-control025-recovery-20261007'
        if not complete['b76fc31a'] and not active(unit):
            write(dict(state,state='attention_required',reason='alpha .25 recovery unit ended without complete evaluation'))
            return
        if complete['e01cf89c'] and complete['a9695e07'] and not complete['b76fc31a'] and not migrated:
            if active('mlaxes-controls-finalize-v4-20261007'):
                write(dict(state,state='waiting_for_finalizer_to_release_gpu0'))
                time.sleep(10)
                continue
            d=dirs['b76fc31a']
            ck=d/'checkpoint.pt'
            stamp=ck.stat().st_mtime_ns
            if baseline is None:
                baseline=stamp
            # Existing completed work is always retained; only switch during
            # the first 15 seconds after a newly saved checkpoint.
            if time.time()-ck.stat().st_mtime<15:
                subprocess.run(['systemctl','--user','stop',unit],check=True)
                cmd=['systemd-run','--user','--unit=mlaxes-control025-fast-20261007',
                     '--property=WorkingDirectory='+str(ROOT),'--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID',
                     '--setenv=CUDA_VISIBLE_DEVICES=0','--setenv=SETTLE_S=5',
                     '/bin/bash',str(ROOT/'scripts/one_off/_gated_run.sh'),'40','mlaxes-control025-fast',
                     PY,'-u',str(ROOT/'scripts/one_off/mlaxes_resume_control_20261007.py')]
                subprocess.run(cmd,check=True)
                migrated=True
                state['migrated']=True
                state['saved_checkpoint_mtime_ns']=ck.stat().st_mtime_ns
                write(dict(state,state='migrated_at_saved_pass'))
            else:
                write(dict(state,state='waiting_for_next_saved_pass_to_move_to_gpu0'))
        else:
            write(dict(state,state='recoveries_running'))
        time.sleep(10)

if __name__=='__main__':
    main()
