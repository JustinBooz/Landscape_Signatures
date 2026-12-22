"""Bounded same-card concurrency sweep; no provisioning or production launch."""
import argparse,json,os,subprocess,sys,time,statistics
from pathlib import Path
from common import save_json

def main(a):
    a.out.mkdir(parents=True,exist_ok=True);start=time.monotonic();reports=[]
    for workers in (2,4,6,8):
        remaining=a.max_seconds-(time.monotonic()-start)
        if remaining<90:break
        dest=a.out/f'w{workers}'
        cmd=[sys.executable,str(Path(__file__).with_name('parallel_teacher.py'))]
        for k in ('assets','images','panel','reference'):cmd+=['--'+k,str(getattr(a,k))]
        cmd+=['--out',str(dest),'--gpu','H100','--cards','2','--workers-per-gpu',str(workers),'--warmup-batches','4','--repeats','3','--max-seconds',str(int(min(remaining,300)))]
        print(f'START workers/card={workers}',flush=True)
        with (a.out/f'w{workers}.log').open('w') as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            reports.append(dict(workers_per_gpu=workers,status='failed',exit_code=result.returncode));break
        r=json.loads((dest/'summary.json').read_text());r['median_images_per_second']=statistics.median(x['images_per_second'] for x in r['timed_rounds']);reports.append(r)
        save_json(a.out/'sweep.json',dict(status='running',reports=reports))
        print(json.dumps({k:r[k] for k in ('workers_per_gpu','parity_pass','median_images_per_second','timed_rounds')}),flush=True)
        if not r['parity_pass']:break
        # More workers are not automatically faster: stop after a clear loss
        # on all three repeats, avoiding further spend in a saturated regime.
        if len(reports)>1:
            prev=reports[-2]
            if max(x['images_per_second'] for x in r['timed_rounds'])<.95*min(x['images_per_second'] for x in prev['timed_rounds']):break
    valid=[r for r in reports if r.get('parity_pass')]
    save_json(a.out/'sweep.json',dict(status='complete',reports=reports,elapsed_seconds=time.monotonic()-start,best_workers_per_gpu=max(valid,key=lambda r:r['median_images_per_second'])['workers_per_gpu'] if valid else None,scope='best tested concurrency; not proof of global throughput maximum'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('assets','images','panel','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=540)
    main(p.parse_args())
