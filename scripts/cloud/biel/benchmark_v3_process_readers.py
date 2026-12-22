"""One bounded paired thread/process I/O test; no selection outcomes or fitting artifact."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

import local_v3_validation as V
import train_v3_cloud as C
from common import save_json, sha
from process_v3_reader import ProcessPrefetcher


def array_digest(batch):
    h=hashlib.sha256()
    for k,v in sorted(batch.items()):
        h.update(k.encode()); h.update(str((v.shape,v.dtype)).encode()); h.update(v.tobytes())
    return h.hexdigest()


def state_digest(model,opt):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    for i,s in sorted(opt.state_dict()['state'].items()):
        for k,v in sorted(s.items()):
            h.update(str((i,k)).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def summarize(samples):
    total=sum(x['seconds'] for x in samples); rows=sum(x['rows'] for x in samples)
    return dict(rows=rows,seconds=total,rows_per_second=rows/total,
        reader_wait_seconds=sum(x['reader_wait'] for x in samples),
        transfer_and_mask_seconds=sum(x['transfer_mask'] for x in samples),
        compute_sync_seconds=sum(x['compute_sync'] for x in samples),
        cuda_compute_seconds=sum(x['cuda_ms'] for x in samples)/1000,
        batch_seconds_quantiles=np.quantile([x['seconds'] for x in samples],[.1,.5,.9]).tolist())


def repeatability_check(t3,T,vocab,cfg,device,readers,ids,mask_state,deterministic):
    torch.use_deterministic_algorithms(deterministic)
    checks=[]
    for mode in ['threads','threads','processes']:
        torch.manual_seed(cfg['seed'])
        model=t3.build_model(vocab.size-1,cfg,device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        initial=state_digest(model,opt)
        rng=np.random.default_rng();rng.bit_generator.state=deepcopy(mask_state)
        values=[];inputs=[]
        for k,bn in enumerate(readers[mode].batches(ids[:6])):
            inputs.append(array_digest(bn))
            b=t3.D3.to_device(bn,device);b['use_attention']=cfg['use_attention']
            mc,mp_,mg,_=t3.TR.sample_masks(b,cfg['mask_rate'],np.array(cfg['scheme_probs']),rng)
            terms=t3.losses3(model,model(b,mc,mp_,mg),b,mc,mp_,mg,t3.batch_gen(cfg['seed'],0,k,False),
                cfg['preserve_cells'],cfg['local_content_cells'],cfg['scene_queries'])
            loss=sum(cfg['loss_weights'].get(n,1.)*v for n,v in terms.items())
            values.append(float(loss.detach()))
            opt.zero_grad();loss.backward();C.clip_isolated(model);opt.step()
        checks.append(dict(mode=mode,initial_sha256=initial,final_sha256=state_digest(model,opt),
                           input_hashes=inputs,losses=values))
        del model,opt,b,bn,terms,loss
    if len({c['initial_sha256'] for c in checks})!=1 or any(c['input_hashes']!=checks[0]['input_hashes'] for c in checks):
        raise RuntimeError('repeatability control has changed initial state or inputs')
    return dict(deterministic=deterministic,checks=checks,
                threads_repeat_bitwise=checks[0]['final_sha256']==checks[1]['final_sha256'],
                process_matches_bitwise=checks[0]['final_sha256']==checks[2]['final_sha256'])


def run(out,seconds=1200):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        raise RuntimeError('completed generation exists; refusing duplicate')
    torch.set_num_threads(1)
    start=time.monotonic();deadline=start+seconds
    stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT): signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    t3,T,tr,va,identity,part=V.load_full(out)
    cfg=deepcopy(t3.CFG)
    vocabulary=out.parent/'full_timing/vocabulary'
    vocab=C.fit(T,tr,va,cfg,V.SOURCE,vocabulary,identity,device='cpu',workers=6,depth=8,
                prepare_only=True,log=V.log)
    device=torch.device('cuda')
    if '4090' not in torch.cuda.get_device_name(): raise RuntimeError('requires the assigned RTX4090')
    rng=np.random.default_rng(cfg['seed']);train_order=rng.permutation(tr); mask_state=deepcopy(rng.bit_generator.state)
    plans={p:[np.sort(rows[s:s+cfg['batch']]) for s in range(0,140*cfg['batch'],cfg['batch'])]
           for p,rows in [('train',train_order),('val',va)]}
    np.savez(out/'batch_plan.npz',train=np.stack(plans['train']),val=np.stack(plans['val']))
    threads=C.ThreadPrefetcher(T,vocab,6,8,data3=t3.D3)
    processes=ProcessPrefetcher(T,vocab,6,8,data3=t3.D3,source=V.SOURCE)
    readers={'threads':threads,'processes':processes}
    rec=dict(status='running',identity=identity,cfg=cfg,workers=6,depth=8,
             source={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('process_v3_reader.py')]},
             batch_plan_sha256=sha(out/'batch_plan.npz'),device=torch.cuda.get_device_name(),
             train_rows=len(tr),val_rows=len(va),runs=[],
             purpose='reader engineering and timing only; no learned-quality or H100 speed claim',
             caveat='shared storage with the untouched 5090 certification; warm panel timing, not full-epoch storage coverage')
    telemetry_file=(out/'gpu_telemetry.csv').open('w')
    telemetry=subprocess.Popen(['nvidia-smi','-i','GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310',
        '--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm',
        '--format=csv,nounits','-l','1'],stdout=telemetry_file,stderr=subprocess.STDOUT)
    try:
        parity_start=time.monotonic()
        want=[array_digest(b) for b in threads.batches(plans['train'][:8])]
        got=[array_digest(b) for b in processes.batches(plans['train'][:8])]
        if want!=got: raise RuntimeError('raw batch parity failed')
        rec['raw_parity']=dict(exact=True,batches=8,rows=256,hashes=want,seconds=time.monotonic()-parity_start)
        save_json(out/'progress.json',rec)
        V.log('exact input parity passed on eight full native33/all64 batches')
        rec['default_backend_repeatability']=repeatability_check(t3,T,vocab,cfg,device,readers,plans['train'],mask_state,False)
        save_json(out/'progress.json',rec)
        V.log('default-backend repeatability: '+json.dumps({k:v for k,v in rec['default_backend_repeatability'].items() if k!='checks'}))
        # Numerical qualification stays strict; deterministic backend is a
        # separately disclosed computational sensitivity, not a relaxed tolerance.
        rec['deterministic_backend_repeatability']=repeatability_check(t3,T,vocab,cfg,device,readers,plans['train'],mask_state,True)
        control=rec['deterministic_backend_repeatability']
        save_json(out/'progress.json',rec)
        if not control['threads_repeat_bitwise'] or not control['process_matches_bitwise']:
            raise RuntimeError('strict deterministic GPU optimizer parity failed')
        rec['timing_backend']='torch deterministic algorithms; CUBLAS_WORKSPACE_CONFIG=:4096:8'
        V.log('strict deterministic GPU optimizer parity passed; paired timing uses this disclosed backend')
        round_number=0
        # Alternate AB/BA; do not start a fresh pair too close to the 20-minute cap.
        while not stop[0] and time.monotonic()<deadline-120:
            order=['threads','processes'] if round_number%2==0 else ['processes','threads']
            paired=[]
            for mode in order:
                if stop[0] or time.monotonic()>deadline-30: break
                torch.manual_seed(cfg['seed'])
                model=t3.build_model(vocab.size-1,cfg,device)
                opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
                rng=np.random.default_rng();rng.bit_generator.state=deepcopy(mask_state)
                vrng=np.random.default_rng(cfg['seed']+7919)
                probs=np.array(cfg['scheme_probs']);probs/=probs.sum()
                record=dict(round=round_number,mode=mode,phases={},start_unix=time.time())
                for phase,ids in plans.items():
                    training=phase=='train';model.train(training); samples=[]
                    iterator=iter(readers[mode].batches(ids))
                    try:
                        for k in range(len(ids)):
                            began=time.monotonic();bn=next(iterator);read_done=time.monotonic()
                            b=t3.D3.to_device(bn,device);b['use_attention']=cfg['use_attention']
                            mc,mp_,mg,_=t3.TR.sample_masks(b,cfg['mask_rate'],probs,rng if training else vrng)
                            torch.cuda.synchronize();transfer_done=time.monotonic()
                            ev0=torch.cuda.Event(enable_timing=True);ev1=torch.cuda.Event(enable_timing=True);ev0.record()
                            with torch.set_grad_enabled(training):
                                terms=t3.losses3(model,model(b,mc,mp_,mg),b,mc,mp_,mg,
                                    t3.batch_gen(cfg['seed'],0,k,not training),cfg['preserve_cells'],
                                    cfg['local_content_cells'],cfg['scene_queries'])
                                loss=sum(cfg['loss_weights'].get(n,1.)*v for n,v in terms.items())
                                if not torch.isfinite(loss): raise RuntimeError('nonfinite timing loss')
                                if training:
                                    opt.zero_grad();loss.backward();C.clip_isolated(model);opt.step()
                            ev1.record();torch.cuda.synchronize();done=time.monotonic()
                            if k>=20:
                                samples.append(dict(seconds=done-began,rows=len(bn['rows']),
                                    reader_wait=read_done-began,transfer_mask=transfer_done-read_done,
                                    compute_sync=done-transfer_done,cuda_ms=ev0.elapsed_time(ev1)))
                            if stop[0] or done>=deadline-5: break
                    finally: iterator.close()
                    record['phases'][phase]=summarize(samples) if samples else {'unsupported':'no measured batches'}
                    record['phases'][phase]['complete_panel']=len(samples)==120
                    if stop[0] or time.monotonic()>=deadline-5: break
                record['state_sha256']=state_digest(model,opt)
                record['end_unix']=time.time()
                record['peak_card_gb']=torch.cuda.max_memory_allocated()/1e9
                rec['runs'].append(record);paired.append(record)
                rec.update(elapsed_seconds=time.monotonic()-start,worker_pids=sorted(processes.worker_pids),
                           shared_memory_bytes=processes.shared_bytes)
                save_json(out/'progress.json',rec)
                V.log(f'{mode} round {round_number}: '+json.dumps(record['phases']))
                del model,opt,b,bn,terms,loss
            if len(paired)==2 and all(x['phases'].get('val',{}).get('complete_panel') for x in paired):
                equal=paired[0]['state_sha256']==paired[1]['state_sha256']
                rec.setdefault('optimizer_parity',[]).append(dict(round=round_number,bitwise_exact=equal))
                if not equal: raise RuntimeError('paired model/optimizer state differs; process reader not qualified')
            round_number+=1
        rec.update(status='complete' if rec.get('optimizer_parity') else 'incomplete',elapsed_seconds=time.monotonic()-start,
                   stopped_by='signal' if stop[0] else 'twenty_minute_budget')
        save_json(out/'complete.json',rec)
    finally:
        threads.close();processes.close()
        telemetry.terminate();telemetry.wait(timeout=5);telemetry_file.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seconds',type=int,default=1200)
    ap.add_argument('--deadline-unix',type=float)
    args=ap.parse_args()
    duration=args.seconds if args.deadline_unix is None else min(args.seconds,args.deadline_unix-time.time())
    if duration<150: raise SystemExit('insufficient time for a paired block; do not launch')
    try:run(args.out,duration)
    except Exception as exc:
        save_json(args.out/'failure.json',dict(error=repr(exc),time_unix=time.time()))
        raise
