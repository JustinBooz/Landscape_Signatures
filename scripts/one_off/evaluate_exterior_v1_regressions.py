#!/usr/bin/env python3
"""Keep development challenges visible alongside the independent operational audit."""
import json
import numpy as np
import pandas as pd
import build_exterior_mask_v1 as M
BASE=M.ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925'

def main():
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r');rows=[];allphotos=[];paths=[]
    for name in ['within_image_atom_validation','within_image_joint_nuisance_holdout','exterior_part_third_challenge','exterior_part_fourth_challenge']:
        path=BASE/name/'cell_labels/cells.parquet';paths.append(path);q=pd.read_parquet(path)
        y=q.pivot(index='global_index',columns='cell',values='visual_label');g=y.index.to_numpy();a=y.to_numpy()
        keep=((bits[g,None]>>np.arange(64,dtype=np.uint64))&1).astype(bool);keep[keep.sum(1)<8]=False
        e=a=='E';c=a=='C';ne=int(e.sum());nc=int(c.sum());ke=int((e&keep).sum());kc=int((c&keep).sum())
        rows.append(dict(panel=name,photos=len(g),E=ne,C=nc,retained_E=ke,retained_C=kc,E_retention=ke/ne if ne else None,C_removal=1-kc/nc if nc else None,retained_C_fraction=kc/(kc+ke) if kc+ke else None))
        for i,gi in enumerate(g):allphotos.append(dict(panel=name,global_index=int(gi),E=int(e[i].sum()),C=int(c[i].sum()),retained_E=int((e[i]&keep[i]).sum()),retained_C=int((c[i]&keep[i]).sum()),retained_cells=int(keep[i].sum())))
    out=M.OUT/'validation/development_regressions';out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(out/'panels.parquet',index=False);pd.DataFrame(allphotos).to_parquet(out/'photos.parquet',index=False)
    M.save(out/'complete.json',dict(complete=True,panels=rows,inputs={str(p):M.sha(p) for p in [*paths,M.OUT/'complete.json',__file__]},scope='Development regressions, not independent validation; labels preserved including known broad-exterior definition inconsistencies'))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
