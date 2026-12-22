"""Dependency-gated cloud conversion, local staging and one resumable epoch.

Run only under an external bounded timeout and active pod billing monitor.
Persistent outputs survive pod stop; local training tensors can be rebuilt.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from common import save_json,sha,verified_manifest


def main(a):
    if not os.environ.get('RUNPOD_POD_ID'):raise ValueError('cloud-only controller')
    a.root.mkdir(parents=True,exist_ok=True);code=Path(__file__).parent
    bundle=a.root/'bundle';fit=a.root/'fit';start=time.time()
    def run(stage,args,accepted=(0,)):
        save_json(a.root/'pipeline_status.json',dict(stage=stage,status='running',started_unix=start,updated_unix=time.time()))
        with (a.root/(stage+'.log')).open('a') as log:
            rc=subprocess.run([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT).returncode
        if rc not in accepted:raise RuntimeError(f'{stage} exited {rc}; see its log')
    try:
        if not (bundle/'manifest.json').exists():
            run('convert',[code/'teacher_adapter.py','--teachers',a.teachers,'--images',a.images,'--partition',a.partition,'--config',a.config,'--out',bundle,'--extraction-summary',a.teachers/'summary.json'])
        run('verify',[code/'verify.py',bundle])
        run('stage',[code/'stage_training.py','--source',bundle,'--out',a.local])
        # Stop after one training+validation epoch, preserving the original recipe.
        timed=time.time()
        run('epoch',[code/'train_cloud.py','--bundle',a.local,'--out',fit,'--stop-after-epochs','1'],accepted=(0,75))
        state=json.loads((fit/'status.json').read_text())
        if state.get('status') not in ('epoch_checkpointed','fit_complete'):raise ValueError('epoch did not complete')
        save_json(a.root/'timed_epoch.json',dict(status='complete',seconds=time.time()-timed,fit_status=state,training_manifest_sha256=sha(a.local/'manifest.json'),empirical_validation='not_run',human_validation='not_run'))
        save_json(a.root/'pipeline_status.json',dict(status='complete',started_unix=start,finished_unix=time.time()))
    except BaseException as e:
        save_json(a.root/'pipeline_status.json',dict(status='failed',error=str(e),started_unix=start,finished_unix=time.time()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','teachers','images','partition','config','local'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
