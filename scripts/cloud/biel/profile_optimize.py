"""Bounded H100 scheduling experiment, parity against existing cloud outputs."""
import argparse,json,time,threading,functools,os
from pathlib import Path
import numpy as np,pandas as pd
from common import save_json,sha
from teacher_batches import read_image,checkpoint_batch
from certify_teachers import compare,decode_checkpoint,numeric
from analyze_certification import load_results


def semantic_compare(ref,cur):
    """Sparse codes are keyed by atom ID; keep rank-order failure separately."""
    strict=compare(ref,cur);canonical=dict(strict,checks=dict(strict['checks']));changed=[]
    for key,value in [('mask_atom_ids','mask_atom_values'),('biel_atom_ids','biel_atom_values')]:
        if key not in ref or key not in cur:continue
        if strict['checks'].get(key,{}).get('pass_',True):continue
        ia=np.argsort(ref[key],axis=-1,kind='stable');ib=np.argsort(cur[key],axis=-1,kind='stable')
        aa=np.take_along_axis(ref[key],ia,-1);bb=np.take_along_axis(cur[key],ib,-1)
        va=np.take_along_axis(ref[value],ia,-1);vb=np.take_along_axis(cur[value],ib,-1)
        canonical['checks'][key]=numeric(aa,bb,exact=True);canonical['checks'][value]=numeric(va,vb);changed.append(key)
    canonical['pass_']=all(x['pass_'] for x in canonical['checks'].values())
    return dict(strict_pass=strict['pass_'],canonical_pass=canonical['pass_'],rank_reordered=changed,failed_fields={k:v for k,v in canonical['checks'].items() if not v['pass_']})


def main(a):
    import torch,teacher_engine as TE
    if not os.environ.get('RUNPOD_POD_ID'):raise ValueError('Runpod only')
    a.out.mkdir(parents=True,exist_ok=True);deadline=time.time()+a.max_seconds
    # Profiles are isolated from the timed optimization passes.
    engine=TE.load_assets(a.assets,moge_batch=1,cpu_workers=4);profiles={};lock=threading.Lock()
    def wrap(fn,name,gpu):
        @functools.wraps(fn)
        def call(*args,**kwargs):
            if gpu:torch.cuda.synchronize()
            t=time.perf_counter();result=fn(*args,**kwargs)
            if gpu:torch.cuda.synchronize()
            with lock:profiles.setdefault(name,[]).append(time.perf_counter()-t)
            return result
        return call
    original={'tower':engine.tower.forward,'moge':engine.CP.run_moge_batch,'cuts':engine.cut_and_measure,'encode':TE.encode_sparse,'attention':TE.reduce_attention}
    rows=pd.read_parquet(a.fixtures/'parity.parquet').to_dict('records');images=np.stack([read_image(a.images,r) for r in rows])
    engine.batch(images[:8],rows[:8],check_hooks=True)
    engine.tower.forward=wrap(original['tower'],'vitl',True);engine.CP.run_moge_batch=wrap(original['moge'],'moge',True);engine.cut_and_measure=wrap(original['cuts'],'cpu_cuts_geometry',False);TE.encode_sparse=wrap(original['encode'],'atom_encoding',True);TE.reduce_attention=wrap(original['attention'],'attention_reduce',True)
    t=time.perf_counter();engine.batch(images[:8],rows[:8],check_hooks=True);wall=time.perf_counter()-t
    engine.tower.forward=original['tower'];engine.CP.run_moge_batch=original['moge'];engine.cut_and_measure=original['cuts'];TE.encode_sparse=original['encode'];TE.reduce_attention=original['attention']
    save_json(a.out/'profile.json',dict(wall_seconds=wall,stages={k:dict(calls=len(v),seconds=sum(v),values=v) for k,v in profiles.items()},cpu_time_overlaps_gpu=True,synchronization_overhead='profiling-only; exclude from throughput'))
    reference=load_results(a.reference/'parity-b8');benchmark=pd.read_parquet(a.fixtures/'natural.parquet').head(256).to_dict('records')
    binding=dict(code_sha256=sha(Path(__file__)),fixtures_sha256=sha(a.fixtures/'fixtures.json'),baseline_parity_sha256=sha(a.reference/'parity.json'),engine_sha256=sha(Path(TE.__file__)))
    candidates=[dict(name='baseline_b8_m1_c128',batch=8,moge=1,chunk=128),dict(name='b16_m1_c1094',batch=16,moge=1,chunk=1094),dict(name='b16_m4_c1094',batch=16,moge=4,chunk=1094),dict(name='b32_m4_c1094',batch=32,moge=4,chunk=1094)]
    reports=[]
    try:
        for cfg in candidates:
            if time.time()>deadline:raise TimeoutError('optimization deadline')
            engine.CP.CFG['moge']['batch_size']=cfg['moge']
            TE.reduce_attention=functools.partial(original['attention'],query_chunk=cfg['chunk'])
            current=[];torch.cuda.reset_peak_memory_stats()
            for i in range(0,len(rows),cfg['batch']):current.extend(engine.batch(images[i:i+cfg['batch']],rows[i:i+cfg['batch']],check_hooks=True))
            checks=[dict(observation_id=x['observation_id'],**semantic_compare(reference[x['observation_id']],x)) for x in current]
            passed=all(x['canonical_pass'] for x in checks)
            report=dict(config=cfg,parity_pass=passed,comparisons=checks)
            # Even a failing candidate gets a bounded diagnostic timing, clearly uncertified.
            dest=a.out/cfg['name'];dest.mkdir(exist_ok=False);records=[];t=time.perf_counter()
            for i in range(0,len(benchmark),cfg['batch']):
                if time.time()>deadline:raise TimeoutError('optimization deadline')
                records.append(checkpoint_batch(engine,a.images,benchmark[i:i+cfg['batch']],dest,dict(binding,config=cfg)))
            torch.cuda.synchronize();secs=time.perf_counter()-t
            report.update(seconds=secs,observations=len(benchmark),images_per_second=len(benchmark)/secs,measured=sum(x['status']=='measured' for c in records for x in c['rows']),max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),max_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
            reports.append(report);save_json(a.out/(cfg['name']+'.json'),report)
            print(json.dumps({k:v for k,v in report.items() if k!='comparisons'}),flush=True)
        # Reverse-order repeat to expose cache/order effects on measured throughput.
        repeats=[]
        for cfg in reversed(candidates):
            engine.CP.CFG['moge']['batch_size']=cfg['moge'];TE.reduce_attention=functools.partial(original['attention'],query_chunk=cfg['chunk'])
            dest=a.out/(cfg['name']+'-repeat');dest.mkdir(exist_ok=False);t=time.perf_counter()
            for i in range(0,len(benchmark),cfg['batch']):
                if time.time()>deadline:raise TimeoutError('optimization deadline')
                checkpoint_batch(engine,a.images,benchmark[i:i+cfg['batch']],dest,dict(binding,config=cfg,repeat=True))
            torch.cuda.synchronize();secs=time.perf_counter()-t;repeats.append(dict(config=cfg,seconds=secs,images_per_second=len(benchmark)/secs))
            print('repeat '+cfg['name']+' '+str(round(secs,3)),flush=True)
        save_json(a.out/'optimization.json',dict(status='bounded_optimization_completed',baseline_binding=binding,candidates=reports,repeats=repeats,historical_parity='still_not_certified',production_extraction='not_run',training='not_run'))
    finally:TE.reduce_attention=original['attention'];engine.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('images','assets','fixtures','reference','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=1200);a=p.parse_args()
    if not 1<=a.max_seconds<=1500:p.error('bounded to 25 minutes')
    main(a)
