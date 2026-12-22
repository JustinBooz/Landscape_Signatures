"""Launch the user-authorized full extraction from the sustained selection receipt."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from common import save_json,sha
from parallel_teacher import code_binding

def preflight(a):
    selection=json.loads(a.selection.read_text())
    if not selection.get('ready_for_extraction') or selection.get('status')!='complete':raise ValueError('selection is not ready')
    workers=selection['best_workers_per_gpu'];gate=Path(selection['parity_gate']);g=json.loads(gate.read_text())
    if not g.get('stable') or not g.get('parity_pass') or g['workers_per_gpu']!=workers or g['code']!=code_binding():raise ValueError('stale or unqualified selected configuration')
    manifest=json.loads((a.images/'images.json').read_text())
    if manifest.get('status')!='image_payload_complete' or manifest['selected_renditions']!=445563:raise ValueError('unexpected production population')
    for name,item in manifest['files'].items():
        p=a.images/name
        if Path(name).is_absolute() or '..' in Path(name).parts or p.stat().st_size!=item['bytes']:raise ValueError('missing, changed, or unsafe image payload')
    if sha(a.images/'images.parquet')!=manifest['files']['images.parquet']['sha256']:raise ValueError('metadata checksum differs')
    if sha(a.assets/'assets.json')!=g['input_assets_sha256']:raise ValueError('teacher generation differs')
    estimated_seconds=manifest['selected_renditions']/g['steady_images_per_second']
    if estimated_seconds>a.max_seconds*.9:raise ValueError('estimated extraction exceeds runtime allowance with headroom')
    checkpoints=[]
    for p in gate.parent.glob('worker-*/round-0/*.json'):
        r=json.loads(p.read_text())
        if r.get('status')=='teacher_batch_measured':checkpoints.append(r)
    observations=sum(len(r['rows']) for r in checkpoints)
    if observations!=768:raise ValueError('benchmark storage support incomplete')
    projected_bytes=sum(r['bytes'] for r in checkpoints)/observations*manifest['selected_renditions']
    free=shutil.disk_usage(a.out.parent).free
    # The sample's eligibility mix is only a projection; runtime also keeps a
    # 10 GiB reserve and fails resumably if actual storage exceeds the estimate.
    if free<projected_bytes*1.1+10*(1<<30):raise ValueError('insufficient space for projected outputs and headroom')
    return dict(status='ready',workers_per_gpu=workers,parity_gate=str(gate),selection_sha256=sha(a.selection),image_manifest_sha256=sha(a.images/'images.json'),selected_renditions=manifest['selected_renditions'],estimated_seconds=estimated_seconds,projected_bytes=projected_bytes,free_bytes=free,code=code_binding())

def main(a):
    if not os.environ.get('RUNPOD_POD_ID'):raise ValueError('Runpod only')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ready=preflight(a);save_json(a.out.parent/'production_preflight.json',ready)
    if a.preflight_only:print(json.dumps(ready));return
    cmd=['timeout','--signal=TERM','--kill-after=15',str(a.max_seconds+30),sys.executable,str(Path(__file__).with_name('parallel_teacher.py')),
        '--assets',str(a.assets),'--images',str(a.images),'--panel',str(a.images/'images.parquet'),'--out',str(a.out),
        '--gpu','H100','--cards','2','--workers-per-gpu',str(ready['workers_per_gpu']),'--mode','extract','--max-seconds',str(a.max_seconds),'--parity-gate',ready['parity_gate']]
    started=time.time();save_json(a.out.parent/'production_started.json',dict(started_unix=started,max_seconds=a.max_seconds,**ready))
    result=subprocess.run(cmd)
    save_json(a.out.parent/'production_exit.json',dict(exit_code=result.returncode,elapsed_seconds=time.time()-started,completed=result.returncode==0))
    raise SystemExit(result.returncode)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('selection','assets','images','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=16200);p.add_argument('--preflight-only',action='store_true')
    main(p.parse_args())
