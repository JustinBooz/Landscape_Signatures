"""Bounded GPU product audit before a failed production start; never accepts a fit."""
import json, runpy, sys, time
from pathlib import Path
sys.path.insert(0,'/home/jubooz/landscape_signatures/graph_pipeline')
from explanatory_axes.multilevel import geo_large as LG
import torch
OUT=Path('/workspace/start_product_audit.json')
records=[]
def save(label,**values):
    records.append(dict(label=label,unix=time.time(),**values))
    p=OUT.with_suffix('.tmp');p.write_text(json.dumps(records,indent=2));p.replace(OUT)
    print('START_PRODUCT_AUDIT '+json.dumps(records[-1]),flush=True)
def gap(a,b):
    return float((a-b).abs().max()/b.abs().max().clamp(min=1e-300))
def audit(problem,stats,ranks,purpose,root,**kwargs):
    H=LG.H;op=problem.feats.ops[0];C=stats['C'].to(problem.dev)
    k=min(problem.K,int(ranks[0])+8)
    tag=f'{purpose}|head=0|m={op.m}|k={k}|excl=0'
    Om=torch.as_tensor(H.gaussian(tag,(op.m,k)),dtype=torch.float64,device=problem.dev)
    beta=op.to_beta(Om);beta2=op.to_beta(Om)
    save('whitening_repeat',relative_gap=gap(beta,beta2),m=op.m,k=k,finite=bool(torch.isfinite(beta).all()))
    del beta2
    for repetition in range(2):
        Y=torch.zeros(problem.K,k,dtype=torch.float64,device=problem.dev)
        for rows,blk in problem.chunks(need_h=True):
            Y+=blk['h'].T@(blk['g'][:,None]*H.G.fmm(rows[0],beta))
        target=C.T@Om
        save('Ct_probe',repetition=repetition,relative_gap=gap(Y,target),norm=float(Y.norm()),target_norm=float(target.norm()))
        torch.save(dict(Y=Y.cpu(),target=target.cpu()),OUT.parent/f'start_product_Ct_{repetition}.pt')
    Q=torch.linalg.qr(target)[0]
    acc=torch.zeros(op.m,k,dtype=torch.float64,device=problem.dev)
    for rows,blk in problem.chunks(need_h=True):
        acc+=H.G.ftmm(rows[0],blk['g'][:,None]*(blk['h']@Q))
    Cm=op.from_rows(acc);expected=C@Q
    save('Cm_probe',relative_gap=gap(Cm,expected),norm=float(Cm.norm()),target_norm=float(expected.norm()))
    save('finished',accepted=False)
    raise RuntimeError('Bounded start-product diagnosis complete; no fit accepted')
if __name__ == '__main__':
    LG.starting_directions=audit
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0],run_name='__main__')
