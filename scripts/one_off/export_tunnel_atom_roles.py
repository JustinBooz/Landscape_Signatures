#!/usr/bin/env python3
"""Explicit corrected atom roles; retain historical evidence tier separately."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from reconstruct_tunnel_filtered_vitl import ROOT,GP,ATOMS,FLAGS,OUT,SPEC,sha,write_json,M

def main():
    a=pd.read_parquet(ATOMS,columns=['atom','tier']).sort_values('atom').reset_index(drop=True)
    f=pd.read_parquet(FLAGS,columns=['atom','tunnel_both_same_route']).sort_values('atom').reset_index(drop=True)
    assert len(a)==len(f)==M and np.array_equal(a.atom.to_numpy(),f.atom.to_numpy())
    flag=f.tunnel_both_same_route.to_numpy(bool);tier=a.tier.to_numpy()
    keep_primary=(~np.isin(tier,['capture-consistent','mixed']))&~flag
    keep_landscape=(tier=='landscape-consistent')&~flag
    role=np.where(flag,'tunnel-associated',tier)
    out=pd.DataFrame(dict(atom=a.atom.to_numpy(),historical_tier=tier,corrected_role=role,
        tunnel_evidence=flag,keep_primary=keep_primary,keep_landscape_only=keep_landscape))
    assert int(flag.sum())==293 and int(((tier=='landscape-consistent')&flag).sum())==138
    assert int(keep_primary.sum())==30291 and int(keep_landscape.sum())==5904
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'atom_roles.parquet';out.to_parquet(p,index=False)
    write_json(OUT/'atom_roles.complete.json',dict(complete=True,atoms=M,tunnel_associated=293,
        historical_landscape_reclassified=138,primary_kept=30291,landscape_only_kept=5904,
        inputs={str(q):sha(q) for q in [ATOMS,FLAGS,SPEC,Path(__file__)]},product_sha256=sha(p),
        scope='Semantic exclusion for tunnel-associated atoms. Historical measured tiers retained; no image classification.'))
    print('Corrected roles:',out.corrected_role.value_counts().to_dict())
if __name__=='__main__':main()
