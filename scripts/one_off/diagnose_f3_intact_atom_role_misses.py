#!/usr/bin/env python3
"""Post-hoc role-share lookup for disjoint photo audits; no fitting."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
SUMMARY=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary'
CONTEXT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
AUDIT=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/cohort_photo_audit'
PRIOR=GP/'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/photo_review'
REVIEW=ROOT/'v2/review_2026-09-25/f3_intact_cohort_review.md'
SPEC=ROOT/'v2/f3_intact_atom_role_miss_diagnostic_20260925.md'
BAD={8765619,8743120,8904026,8870603,8877270,8921022,
     3114226,3484336,9680570}
ROLES=('landscape','capture','mixed','tunnel','uncertain')


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def joined(rows):
    shard=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    inv=json.loads((INDEX/'inventory.json').read_text())
    by={int(item['shard']):item['stem'] for item in inv}
    rows=rows.copy()
    rows['shard']=shard[rows.global_index.to_numpy(np.int64)]
    pieces=[]
    cols=['global_index']+[f'mean_{x}' for x in ROLES]
    for sid,g in rows.groupby('shard'):
        d=pd.read_parquet(SUMMARY/'parts'/(by[int(sid)]+'.parquet'),columns=cols)
        pieces.append(d[d.global_index.isin(g.global_index)])
    out=rows.merge(pd.concat(pieces,ignore_index=True),on='global_index',validate='one_to_one')
    assert len(out)==len(rows) and out.global_index.is_unique
    return out


def main():
    reviewed={int(x) for x in re.findall(r'^\|[^|]+\|\s*(\d+)\s*\|',
                                         REVIEW.read_text(),flags=re.M)}
    assert reviewed==BAD,(reviewed,BAD)
    receipt=json.loads((AUDIT/'complete.json').read_text())
    assert receipt['complete'] and receipt['photos']==160
    dev=pd.read_parquet(AUDIT/'selected.parquet')
    assert len(dev)==160 and BAD<=set(dev.global_index)
    dev['no_useful_exterior']=dev.global_index.isin(BAD)
    dev=joined(dev)
    independent=pd.read_csv(PRIOR/'photo_review.csv')
    assert len(independent)==96 and not set(dev.global_index)&set(independent.global_index)
    independent['no_useful_exterior']=~independent.usable_exterior_at_8x8
    independent=joined(independent)
    context=json.loads((CONTEXT/'complete.json').read_text())
    assert context['complete'] and context['rows']==16576564
    scores=np.load(CONTEXT/'scores.npy',mmap_mode='r')
    for frame in (dev,independent):
        burden=np.asarray(scores[frame.global_index.to_numpy(np.int64),:2],np.float32)
        frame['t05_excluded']=~(np.isfinite(burden).all(1)&(burden[:,0]<.05)&(burden[:,1]<.05))
    dev.to_parquet(AUDIT/'atom_role_development.parquet',index=False)
    independent.to_parquet(AUDIT/'atom_role_prior_check.parquet',index=False)
    auc={}
    y=dev.no_useful_exterior.to_numpy(bool)
    for role in ROLES:
        val=dev[f'mean_{role}'].to_numpy(np.float32)
        auc[role]=float(roc_auc_score(y,-val if role=='landscape' else val))
    def threshold(frame):
        mark=frame.mean_uncertain.to_numpy(np.float32)>=.17
        bad=frame.no_useful_exterior.to_numpy(bool)
        return dict(n=len(frame),bad=int(bad.sum()),flagged=int(mark.sum()),
                    flagged_bad=int((mark&bad).sum()),
                    flagged_other=int((mark&~bad).sum()))
    def existing_t05(frame):
        exclude=frame.t05_excluded.to_numpy(bool)
        bad=frame.no_useful_exterior.to_numpy(bool)
        return dict(n=len(frame),bad=int(bad.sum()),excluded=int(exclude.sum()),
                    excluded_bad=int((exclude&bad).sum()),
                    excluded_other=int((exclude&~bad).sum()))
    def union_review(frame):
        mark=(frame.mean_uncertain.to_numpy(np.float32)>=.17)|frame.t05_excluded.to_numpy(bool)
        bad=frame.no_useful_exterior.to_numpy(bool)
        return dict(n=len(frame),bad=int(bad.sum()),review=int(mark.sum()),
                    reviewed_bad=int((mark&bad).sum()),
                    reviewed_other=int((mark&~bad).sum()))
    report=dict(complete=True,post_hoc=True,development=threshold(dev),
        prior_independent=threshold(independent),role_rank_auc=auc,
        prior_t05_control=dict(development=existing_t05(dev),
                               independent=existing_t05(independent)),
        combined_review_queue=dict(development=union_review(dev),
                                   independent=union_review(independent)),
        bad_rows=sorted(BAD),
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),REVIEW,
            AUDIT/'complete.json',AUDIT/'selected.parquet',
            PRIOR/'photo_review_complete.json',PRIOR/'photo_review.csv',
            SUMMARY/'complete.json',CONTEXT/'complete.json',
            INDEX/'inventory.json')},
        products={p:sha(AUDIT/p) for p in ('atom_role_development.parquet',
                                           'atom_role_prior_check.parquet')},
        scope='Exploratory ranking signal only; no threshold adopted or clean-image claim')
    (AUDIT/'atom_role_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('development','prior_independent',
        'prior_t05_control','combined_review_queue','role_rank_auc')},indent=2))


if __name__=='__main__':main()
