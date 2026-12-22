"""Post-failure diagnostic only: replay old precision on fixed original partitions."""
import argparse,contextlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from common import save_json,sha
from certify_teachers import numeric
from teacher_batches import read_image
from teacher_engine import load_assets


def main(a):
    import torch
    engine=load_assets(a.assets,moge_batch=1,cpu_workers=4)
    rows=pd.read_parquet(a.fixtures/'parity.parquet').head(4).to_dict('records');reports=[]
    try:
        with np.load(a.fixtures/'references.npz') as refs:
            for i,row in enumerate(rows):
                chw=read_image(a.images,row);geo=engine.frame_geometry(row)
                fw=engine.tower.forward(torch.from_numpy(chw[None]),check=True)
                labels=refs[f'{i}/scene/labels'];modes={}
                for flag in (False,True):
                    torch.backends.cuda.matmul.allow_tf32=flag;torch.backends.cudnn.allow_tf32=flag
                    with torch.no_grad():
                        kw=dict(engine.DR.MOGE_CFG['infer_kwargs']);kw['fov_x']=geo['crop_hfov_deg']
                        out=engine.moge.infer(torch.from_numpy(chw).to('cuda').float()/255,**kw)
                    run={k:out[k].float().cpu().numpy() for k in ('depth','normal','points','intrinsics')};run['mask']=out['mask'].cpu().numpy().astype(bool);run['depth']=np.where(run['mask'],run['depth'],np.inf)
                    measured,camera=engine.SC.spatial_measurements(labels,run,geo)
                    checks={k:numeric(refs[f'{i}/scene/{k}'],v,exact=v.dtype.kind in 'biu') for k,v in measured.items() if f'{i}/scene/{k}' in refs}
                    attentions={}
                    for li,L in enumerate((6,12,18,24)):
                        q,k=fw['qk'][L];A=engine.CP.attention_from_qk(q[0],k[0],engine.tower.scale[L-1]);patch=A[:,5:,5:];patch=patch/patch.sum(-1,keepdim=True)
                        S=torch.zeros(1089,8,device='cuda');lab=labels[li].astype(int);use=np.flatnonzero(lab!=255);S[torch.as_tensor(use,device='cuda'),torch.as_tensor(lab[use],device='cuda')]=1
                        counts=S.sum(0).clamp_min(1);pp=(S.T@patch@S)/counts[None,:,None]
                        cls=A[:,0,5:];cls=cls/cls.sum(-1,keepdim=True);cls=cls@S
                        attentions[str(L)]={name:numeric(refs[f'{i}/scene/{key}'][li],val.cpu().numpy(),1e-4,1e-3) for name,key,val in [('pp','pp',pp.mean(0)),('pp_sd','pp_sd',pp.std(0,unbiased=False)),('cls','cls_part',cls)]}
                    modes[str(flag)]=dict(geometry=checks,attention=attentions)
                reports.append(dict(observation_id=row['observation_id'],source=row['source'],fixed_original_labels=True,modes=modes));print(f'diagnostic {i+1}/4',flush=True)
    finally:engine.close()
    save_json(a.out,dict(status='diagnostic_complete_not_certification',code_sha256=sha(Path(__file__)),rows=reports))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('assets','images','fixtures','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
