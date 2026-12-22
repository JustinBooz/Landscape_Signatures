"""Configurable independent teacher processes per GPU; bounded benchmark or gated extraction.

Launcher does not rent hardware. CPU affinity is divided across all processes so
cut-thread totals equal allocated vCPUs. BLAS and torch CPU threads are one.
"""
import argparse,json,os,subprocess,sys,time,functools,statistics,shutil
from concurrent.futures import ThreadPoolExecutor,Future
from pathlib import Path
from common import sha,save_json,digest,asset_snapshot
THREAD_ENV={k:'1' for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}

def allocated_cpus():
    cpus=sorted(os.sched_getaffinity(0))
    quota=Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        q,period=quota.read_text().split()
        if q!='max':cpus=cpus[:max(1,int(q)//int(period))]
    return cpus

def allocations(cpus,n):
    if len(cpus)<n:raise ValueError('fewer allocated vCPUs than GPU processes')
    return [cpus[i::n] for i in range(n)]

def shards(ids,n,batch=16):
    if len(ids)!=len(set(ids)):raise ValueError('duplicate observations')
    out=[[] for _ in range(n)]
    for i in range(0,len(ids),batch):out[(i//batch)%n].extend(ids[i:i+batch])
    return out

def code_binding():
    return {name:sha(Path(__file__).with_name(name)) for name in
        ('parallel_teacher.py','teacher_engine.py','teacher_batches.py','teacher_core.py','common.py','pixels.py','certify_teachers.py','profile_optimize.py','analyze_certification.py')}

def stable_rates(rounds, minimum_seconds=60):
    """Engineering stability rule, not a scientific utility threshold."""
    if len(rounds)<5 or sum(r['seconds'] for r in rounds)<minimum_seconds:return False
    rates=[r['images_per_second'] for r in rounds];mean=statistics.mean(rates)
    half=len(rates)//2
    drift=abs(statistics.mean(rates[:half])-statistics.mean(rates[-half:]))/mean
    return statistics.pstdev(rates)/mean<=.05 and drift<=.05 and max(rates)/min(rates)<=1.15

def round_stats(records, observations):
    seconds=max(r['end_unix'] for r in records)-min(r['start_unix'] for r in records)
    return dict(round=records[0]['round'],seconds=seconds,images_per_second=observations/seconds)

def stable_tail(rounds, minimum_seconds=120):
    selected=[]
    for r in reversed(rounds):
        selected.insert(0,r)
        if len(selected)>=5 and sum(x['seconds'] for x in selected)>=minimum_seconds:break
    return selected if stable_rates(selected,minimum_seconds) else []

def worker(a):
    os.environ.update(THREAD_ENV);os.sched_setaffinity(0,set(a.cpus))
    import numpy as np,pandas as pd,torch
    import teacher_engine as TE
    from teacher_batches import checkpoint_batch,read_image
    from analyze_certification import load_results
    from profile_optimize import semantic_compare
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:raise ValueError('worker must see exactly one GPU')
    root=a.out/f'worker-{a.worker}';root.mkdir(parents=True,exist_ok=True)
    frame=pd.read_parquet(a.panel);assigned=set(shards(frame.observation_id.tolist(),a.cards*a.workers_per_gpu)[a.worker]);rows=frame.loc[frame.observation_id.isin(assigned)].to_dict('records');del frame
    engine=TE.load_assets(a.assets,cpu_workers=len(a.cpus),expected_gpu=a.gpu,cache_root=a.out/f'cache-{a.worker}',assets_receipt=a.out/'assets_verified.json')
    TE.reduce_attention=functools.partial(TE.reduce_attention,query_chunk=1094)
    binding=dict(panel=sha(a.panel),assets=sha(a.assets/'assets.json'),code=code_binding(),gpu=a.gpu,batch=16,moge=1,chunk=1094,workers=a.cards*a.workers_per_gpu,warmup_batches=a.warmup_batches,repeats=a.repeats)
    ref=load_results(a.reference,observations=assigned) if a.mode=='benchmark' else None
    try:
        recs=[];rounds=[];all_checks=[]
        batches=[rows[i:i+16] for i in range(0,len(rows),16)]
        decode=lambda batch:np.stack([read_image(a.images,r) for r in batch])
        for i in range(a.warmup_batches):
            b=batches[i%len(batches)];engine.batch(decode(b),b,check_hooks=True)
        torch.cuda.synchronize()
        for repetition in range(a.repeats):
            dest=root/f'round-{repetition}';dest.mkdir(exist_ok=True)
            save_json(root/f'ready-{repetition}.json',dict(ready=True))
            deadline=time.monotonic()+a.max_seconds
            while not (a.out/f'go-{repetition}.json').exists():
                if time.monotonic()>deadline:raise TimeoutError('worker start barrier')
                time.sleep(.01)
            command=json.loads((a.out/f'go-{repetition}.json').read_text())
            if command.get('stop'):break
            t=time.monotonic();wall_start=time.time();records=[];batch_times=[]
            with ThreadPoolExecutor(max_workers=1) as reader,ThreadPoolExecutor(max_workers=1) as writer:
                next_images=reader.submit(decode,batches[0]) if batches else None
                pending=[]
                for i,batch in enumerate(batches):
                    if shutil.disk_usage(a.out).free<10*(1<<30):raise RuntimeError('checkpoint volume below 10 GiB reserve; resume after adding storage')
                    bt=time.monotonic();images=next_images.result();decoded=time.monotonic()
                    if i+1<len(batches):next_images=reader.submit(decode,batches[i+1])
                    pending.append(checkpoint_batch(engine,a.images,batch,dest,binding,decoded_images=images,writer=writer))
                    computed=time.monotonic()
                    if len(pending)>=2:
                        r=pending.pop(0);records.append(r.result() if isinstance(r,Future) else r)
                    batch_times.append(dict(images=len(batch),decode_wait_s=decoded-bt,compute_submit_s=computed-decoded,writer_wait_s=time.monotonic()-computed))
                records.extend(r.result() if isinstance(r,Future) else r for r in pending)
            torch.cuda.synchronize();elapsed=time.monotonic()-t
            rounds.append(dict(round=repetition,start_unix=wall_start,end_unix=time.time(),seconds=elapsed,batches=batch_times))
            recs.extend(records)
            save_json(root/f'done-{repetition}.json',rounds[-1])
            if a.mode=='benchmark':
                current=load_results(dest)
                if set(current)!=assigned or not set(current)<=set(ref):raise ValueError('missing reference or result identities')
                checks=[dict(observation_id=k,**semantic_compare(ref[k],v)) for k,v in current.items()]
                passed=all(c['canonical_pass'] for c in checks);all_checks.append(passed)
                save_json(root/f'parity-{repetition}.json',dict(pass_=passed,comparisons=checks))
                if not passed:raise ValueError('numerical parity failed')
                # Only this fresh benchmark's generated NPZs; receipts and
                # the first full output remain. No upstream file is deleted.
                if a.sustained and repetition>0:
                    for record in records:(dest/(digest(record['dependencies']['observations'])+'.npz')).unlink()
                del current
            save_json(root/f'checked-{repetition}.json',dict(complete=True))
        if a.mode=='benchmark':save_json(root/'parity.json',dict(pass_=bool(all_checks) and all(all_checks)))
        save_json(root/'worker.json',dict(complete=True,observations=[r['observation_id'] for r in rows],seconds=sum(r['seconds'] for r in rounds),rounds=rounds,cpus=a.cpus,cut_threads=len(a.cpus),bytes=sum(r['bytes'] for r in recs),peak_cuda_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),binding=binding))
    finally:engine.close()

def main(a):
    if not os.environ.get('RUNPOD_POD_ID'):raise ValueError('Runpod only; do not use local occupied GPUs')
    if a.worker is not None:return worker(a)
    if a.mode=='extract':
        manifest=json.loads((a.images/'images.json').read_text())
        if manifest.get('status')!='image_payload_complete' or a.panel.resolve()!=(a.images/'images.parquet').resolve() or sha(a.panel)!=manifest['files']['images.parquet']['sha256']:raise ValueError('production requires the sealed full image manifest')
        gate=json.loads(a.parity_gate.read_text())
        if gate.get('workers_per_gpu')!=a.workers_per_gpu or gate.get('cards')!=a.cards or not gate.get('stable') or gate.get('status')!='complete' or gate.get('mode')!='benchmark' or gate.get('observations')!=768 or not gate.get('parity_pass') or gate.get('gpu')!=a.gpu or gate.get('code')!=code_binding() or gate.get('input_assets_sha256')!=sha(a.assets/'assets.json'):raise ValueError('missing/stale passing parity gate')
    import pandas as pd
    panel_ids=pd.read_parquet(a.panel,columns=['observation_id']).observation_id.tolist()
    if a.mode=='extract' and len(panel_ids)!=manifest['selected_renditions']:raise ValueError('full-input denominator differs')
    if len(panel_ids)!=len(set(panel_ids)):raise ValueError('duplicate panel observations')
    if a.mode=='benchmark' and len(panel_ids)!=768:raise ValueError('benchmark requires the fixed 768-image panel')
    if a.mode=='benchmark' and any(a.out.glob('worker-*')):raise ValueError('benchmark requires a fresh output directory; cached results invalidate timing')
    a.out.mkdir(parents=True,exist_ok=True)
    cpus=allocated_cpus();groups=allocations(cpus,a.cards*a.workers_per_gpu)
    procs=[];logs=[];start=time.monotonic()
    asset_snapshot(a.assets,a.out/'assets_verified.json',full=True)
    try:
        active_round=0;observed_rounds=[];warmup_end=None;steady=[];stop_requested=False
        for i,c in enumerate(groups):
            cmd=[sys.executable,__file__,'--worker',str(i),'--cpus',','.join(map(str,c))]
            for k in ('assets','images','panel','out','gpu','cards','mode','max_seconds','workers_per_gpu','warmup_batches','repeats'):
                cmd.extend(['--'+k.replace('_','-'),str(getattr(a,k))])
            if a.reference:cmd.extend(['--reference',str(a.reference)])
            if a.sustained:cmd.append('--sustained')
            env=dict(os.environ,**THREAD_ENV,CUDA_VISIBLE_DEVICES=str(i//a.workers_per_gpu));log=(a.out/f'worker-{i}.log').open('a');logs.append(log)
            procs.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in procs):
            if active_round<a.repeats and not stop_requested and all((a.out/f'worker-{i}/ready-{active_round}.json').exists() for i in range(len(procs))):
                if active_round:
                    rr=[json.loads((a.out/f'worker-{i}/done-{active_round-1}.json').read_text()) for i in range(len(procs))]
                    observed_rounds.append(round_stats(rr,len(panel_ids)))
                    print(json.dumps(dict(workers_per_gpu=a.workers_per_gpu,**observed_rounds[-1])),flush=True)
                if a.sustained:
                    if warmup_end is None and stable_rates(observed_rounds[-5:]):warmup_end=len(observed_rounds)
                    if warmup_end is not None:steady=stable_tail(observed_rounds[warmup_end:],120)
                    stop_requested=bool(steady)
                    save_json(a.out/'progress.json',dict(rounds=observed_rounds,warmup_end=warmup_end,stable=bool(steady)))
                save_json(a.out/f'go-{active_round}.json',dict(start_unix=time.time(),stop=stop_requested));active_round+=1
            if any(p.poll() not in (None,0) for p in procs):raise RuntimeError('teacher worker failed; inspect worker logs')
            if time.monotonic()-start>a.max_seconds:raise TimeoutError('benchmark/extraction wall-time cap')
            time.sleep(.5)
        if any(p.returncode for p in procs):raise RuntimeError('worker failed')
        records=[json.loads((a.out/f'worker-{i}/worker.json').read_text()) for i in range(len(procs))]
        ids=[v for r in records for v in r['observations']]
        import pandas as pd
        expected=pd.read_parquet(a.panel,columns=['observation_id']).observation_id.tolist()
        if len(ids)!=len(set(ids)) or set(ids)!=set(expected):raise ValueError('shard overlap or missing observations')
        passed=all(json.loads((a.out/f'worker-{i}/parity.json').read_text())['pass_'] for i in range(len(procs))) if a.mode=='benchmark' else None
        elapsed=time.monotonic()-start
        timed_rounds=[]
        for ri in range(len(records[0]['rounds'])):
            rr=[r['rounds'][ri] for r in records];secs=max(r['end_unix'] for r in rr)-min(r['start_unix'] for r in rr)
            timed_rounds.append(dict(round=ri,seconds=secs,images_per_second=len(ids)/secs))
        save_json(a.out/'summary.json',dict(status='complete',mode=a.mode,gpu=a.gpu,cards=a.cards,processes=len(procs),workers_per_gpu=a.workers_per_gpu,warmup_batches=a.warmup_batches,timed_rounds=timed_rounds,sustained=a.sustained,stable=bool(steady),steady_rounds=steady,warmup_end=warmup_end,steady_images_per_second=(len(steady)*len(ids)/sum(r['seconds'] for r in steady)) if steady else None,total_cut_threads=sum(map(len,groups)),observations=len(ids),elapsed_seconds=elapsed,images_per_second=len(ids)/elapsed,parity_pass=passed,code=code_binding(),panel_sha256=sha(a.panel),input_assets_sha256=sha(a.assets/'assets.json')))
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for log in logs:log.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('assets','images','panel','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--reference',type=Path);p.add_argument('--parity-gate',type=Path)
    p.add_argument('--gpu',choices=['H100','L40S'],required=True);p.add_argument('--cards',type=int,choices=[1,2,4],required=True)
    p.add_argument('--mode',choices=['benchmark','extract'],default='benchmark');p.add_argument('--max-seconds',type=int,default=900)
    p.add_argument('--workers-per-gpu',type=int,choices=list(range(1,9)),default=2)
    p.add_argument('--sustained',action='store_true')
    p.add_argument('--warmup-batches',type=int,default=0);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--worker',type=int);p.add_argument('--cpus',type=lambda x:list(map(int,x.split(','))))
    a=p.parse_args()
    if a.mode=='benchmark' and (not a.reference or not 1<=a.max_seconds<=900):p.error('benchmark requires reference and <=900 seconds')
    if a.mode=='extract' and a.worker is None and not a.parity_gate:p.error('extraction needs passing parity receipt')
    if a.repeats<1 or a.warmup_batches<0:p.error('invalid repeats/warmup')
    if a.mode=='extract' and (a.repeats!=1 or a.warmup_batches or a.sustained):p.error('warmup and repeats are benchmark only')
    main(a)
