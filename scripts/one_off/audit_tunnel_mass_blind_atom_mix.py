#!/usr/bin/env python3
"""Exact pooled-atom decomposition of the caption-blind visual challenge."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT/'graph_pipeline'
BASE = GP/'outputs_v2_vitl_tunnel_filtered_20260924'
REVIEW = BASE/'tunnel_mass_blind_review'
POOL = GP/'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
ROLES = BASE/'atom_roles.parquet'
MOTIFS = GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/nuisance_motif_candidates/atoms.parquet'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert json.loads((REVIEW/'complete.json').read_text())['complete']
    assert json.loads((REVIEW/'visual_review.complete.json').read_text())['complete']
    d=pd.read_parquet(REVIEW/'selection.parquet').merge(
        pd.read_parquet(REVIEW/'visual_review.parquet')[['image_uid','category']],
        on='image_uid',validate='one_to_one')
    roles=pd.read_parquet(ROLES).sort_values('atom')
    motif=pd.read_parquet(MOTIFS).sort_values('atom')
    assert np.array_equal(roles.atom.to_numpy(),np.arange(32768))
    assert np.array_equal(motif.atom.to_numpy(),np.arange(32768))
    tunnel=roles.tunnel_evidence.to_numpy(bool)
    assert tunnel.sum()==293
    other={name:motif[name].to_numpy(bool) for name in ['night','fog','glare']}
    records=[];parts=[]
    for file,frame in d.groupby('embedding_file',sort=True):
        stem=file.removesuffix('.pt');path=POOL/f'{stem}.means.npz'
        with np.load(path,allow_pickle=False) as z:
            gi,ip,ix,val=z['global_index'],z['indptr'],z['indices'],z['data']
        pos={int(g):k for k,g in enumerate(gi)}
        for row in frame.itertuples():
            k=pos[int(row.global_index)];a=ix[ip[k]:ip[k+1]];v=np.asarray(val[ip[k]:ip[k+1]],np.float64)
            assert np.isfinite(v).all() and (v>=0).all()
            total=v.sum();assert total>0
            flag=tunnel[a];mass=v[flag].sum()/total
            assert abs(mass-row.tunnel_control_mass_share)<1e-6,(row.image_uid,mass,row.tunnel_control_mass_share)
            top=np.argsort(v[flag])[::-1][:5]
            fa,fv=a[flag][top],v[flag][top]/total
            records.append(dict(image_uid=row.image_uid,source=row.source,bin=row.bin,
                category=row.category,global_index=int(row.global_index),tunnel_mass=float(mass),
                tunnel_night_overlap=float(v[flag&other['night'][a]].sum()/total),
                tunnel_fog_overlap=float(v[flag&other['fog'][a]].sum()/total),
                tunnel_glare_overlap=float(v[flag&other['glare'][a]].sum()/total),
                top_flagged_atoms=fa.astype(int).tolist(),top_flagged_mass=fv.astype(float).tolist()))
        parts.append(dict(stem=stem,rows=len(frame),sha256=sha(path)))
    r=pd.DataFrame(records).sort_values(['source','bin','image_uid'])
    assert len(r)==75 and r.image_uid.is_unique
    r.to_parquet(REVIEW/'atom_mix.parquet',index=False)
    s=r.groupby(['source','bin','category']).agg(n=('image_uid','size'),
        tunnel_median=('tunnel_mass','median'),night_overlap_median=('tunnel_night_overlap','median'),
        fog_overlap_median=('tunnel_fog_overlap','median')).reset_index()
    s.to_csv(REVIEW/'atom_mix_summary.csv',index=False)
    j=dict(complete=True,rows=len(r),parts=parts,
        inputs={str(p):sha(p) for p in [REVIEW/'complete.json',REVIEW/'visual_review.complete.json',
                                        REVIEW/'selection.parquet',REVIEW/'visual_review.parquet',ROLES,MOTIFS,Path(__file__)]},
        products={n:sha(REVIEW/n) for n in ['atom_mix.parquet','atom_mix_summary.csv']},
        scope='Selected-photo exact pooled-code audit; motif overlap flags are descriptive, not semantic labels.')
    (REVIEW/'atom_mix.complete.json').write_text(json.dumps(j,indent=2)+'\n')
    print(s.to_string(index=False))


if __name__=='__main__':
    main()
