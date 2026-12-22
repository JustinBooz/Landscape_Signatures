"""Find a stable worker-count operating point on the already allocated two H100s."""
import argparse,json,statistics,subprocess,sys,time
from pathlib import Path
from common import save_json,sha

def main(a):
    a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic();reports=[];tested=set()
    plan=[4,6,8,2]
    while plan:
        n=plan.pop(0)
        if n in tested:continue
        remaining=a.max_seconds-(time.monotonic()-started)
        if remaining<300:break
        tested.add(n);dest=a.out/f'w{n}'
        cmd=[sys.executable,str(Path(__file__).with_name('parallel_teacher.py'))]
        for k in ('assets','images','panel','reference'):cmd+=['--'+k,str(getattr(a,k))]
        cmd+=['--out',str(dest),'--gpu','H100','--cards','2','--workers-per-gpu',str(n),'--sustained','--warmup-batches','4','--repeats','45','--max-seconds',str(int(min(remaining,600)))]
        print(f'START workers/card={n}',flush=True)
        with (a.out/f'w{n}.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:
            reports.append(dict(workers_per_gpu=n,status='failed',exit_code=r.returncode));save_json(a.out/'sweep.json',dict(status='incomplete',reports=reports));continue
        item=json.loads((dest/'summary.json').read_text());reports.append(item)
        save_json(a.out/'sweep.json',dict(status='running',reports=reports))
        print(json.dumps(dict(workers_per_gpu=n,stable=item['stable'],parity_pass=item['parity_pass'],rate=item['steady_images_per_second'])),flush=True)
        if not plan:
            valid=[r for r in reports if r.get('stable') and r.get('parity_pass')]
            if valid:
                best=max(valid,key=lambda r:r['steady_images_per_second'])['workers_per_gpu']
                plan=[k for k in (best-1,best+1) if 1<=k<=8 and k not in tested]
    valid=[r for r in reports if r.get('stable') and r.get('parity_pass')]
    best=max(valid,key=lambda r:r['steady_images_per_second']) if valid else None
    # No launch from a partly explored neighborhood or an unstable winning rate.
    winner=best['workers_per_gpu'] if best else None
    required={4,6,8,2}|({n for n in (winner-1,winner+1) if 1<=n<=8} if winner else set())
    completed={r['workers_per_gpu'] for r in reports if r.get('stable') and r.get('parity_pass')}
    ready=bool(best and required<=completed)
    summary=dict(status='complete' if ready else 'inconclusive',reports=reports,best_workers_per_gpu=winner,ready_for_extraction=ready,elapsed_seconds=time.monotonic()-started,required_counts=sorted(required),completed_counts=sorted(completed),scope='stable best tested count and immediate neighbors, within eight-worker memory envelope')
    if ready:summary['parity_gate']=str(a.out/f'w{winner}/summary.json')
    save_json(a.out/'sweep.json',summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('assets','images','panel','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=2400)
    main(p.parse_args())
