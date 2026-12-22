"""One native33/full-vocabulary training step for memory/finite-gradient readiness.
Repeated rows here are an engineering workload only, never a fitted model.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from common import sha,save_json
from teacher_adapter import one_tensors
from train_cloud import import_model

def main(a):
    torch.set_num_threads(4)
    p=next(p for p in sorted(a.teachers.glob('worker-*/round-0/*.json')) if json.loads(p.read_text()).get('status')=='teacher_batch_measured')
    rec=json.loads(p.read_text());zpath=p.with_suffix('.npz')
    if sha(zpath)!=rec['sha256']:raise ValueError('changed checkpoint')
    i,r=next((i,r) for i,r in enumerate(rec['rows']) if r['status']=='measured')
    with np.load(zpath,allow_pickle=False) as z:
        prefix=f'{i}/';r=dict(r);r.update({k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)})
    T=one_tensors(r,dict(source='unknown',fov_variant=None),0)
    T={k:np.repeat(v,a.batch,axis=0) for k,v in T.items()}
    TR,M,Encoder,probs=import_model(Path(__file__).resolve().parents[3]/'graph_pipeline/attention_lane/place_model')
    cfg=json.loads(a.config.read_text());M.set_grid(33)
    vocab=TR.VocabMap(np.arange(32768)[None,:],np.ones(1,bool))
    model=Encoder(32768,mode='full',d=cfg['d'],n_layers=cfg['layers'],n_heads=cfg['heads'],use_ranges=cfg['use_ranges'],range_centres=tuple(cfg['range_centres']),**cfg.get('arch',{})).cuda()
    model.loss_opts=dict(cfg.get('loss_opts') or {})
    from eval2 import train2
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
    b=TR.batch_tensors(T,np.arange(a.batch),vocab,torch.device('cuda'))
    b['use_attention']=cfg['use_attention']
    torch.cuda.reset_peak_memory_stats();started=time.time()
    rates=np.array(probs('full'));rates=rates/rates.sum()
    mc,mp,mg,_=TR.sample_masks(b,cfg['mask_rate'],rates,np.random.default_rng(cfg['seed']))
    pred=model(b,mc,mp,mg);losses=M.losses(model,pred,b,mc,mp,mg,32768)
    total=sum(cfg['loss_weights'].get(k,1.)*v for k,v in losses.items())
    if not torch.isfinite(total):raise ValueError('nonfinite probe loss')
    total.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('nonfinite gradient')
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();torch.cuda.synchronize()
    save_json(a.out,dict(status='passed',batch=a.batch,seconds=time.time()-started,peak_bytes=torch.cuda.max_memory_allocated(),loss=float(total.detach()),source_receipt_sha256=sha(p),engineering_only=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--teachers',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch',type=int,default=32);main(p.parse_args())
