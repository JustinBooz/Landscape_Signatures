#!/usr/bin/env python3
"""Combine admitted old views and freshly captioned retained crops by parent/model."""
import json
from pathlib import Path
import pandas as pd
import prepare_exterior_v1_existing_captions as E
import map_exterior_v1_caption_terms as F
from s30_refusal_readout import classify

def main():
    fresh_ready=(F.P.OUT/'TARGETED_CAPTIONS_DONE.marker').exists()
    if fresh_ready:F.main()
    out=F.P.OUT/'combined_parent_terms';out.mkdir(exist_ok=True)
    target=out/'caption_terms_cache.parquet';receipt=out/'complete.json'
    if receipt.exists():
        r=json.loads(receipt.read_text())
        for p,h in r['inputs'].items():assert E.M.sha(p)==h
        assert E.M.sha(target)==r['sha256'];return
    assert (E.OUT/'EXISTING_TERMS_DONE.marker').exists()
    prep=json.loads((E.OUT/'prepared.json').read_text())
    for p,h in prep['products'].items():assert E.M.sha(p)==h
    terms=pd.read_parquet(E.OUT/'caption_terms_cache.parquet');views=pd.read_parquet(E.OUT/'views.parquet')
    valid={}
    for family in terms.model.unique():
        with (E.OUT/'captions'/f'arm-empty_{family}.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if r.get('type')=='caption':valid[(r['image_uid'],family)]=classify(r.get('text','')) not in ('degenerate','unreadable','refusal_prose')
    terms=terms[[valid.get((u,m),False) for u,m in zip(terms.image_uid,terms.model)]].copy()
    old=terms.merge(views[['image_uid','parent_uid','global_index','kind']],on='image_uid',validate='many_to_one')
    assert len(old)==len(terms)
    old=old.rename(columns={'image_uid':'crop_uid','parent_uid':'image_uid'})
    combined=old
    if fresh_ready:
        fresh=pd.read_parquet(F.P.OUT/'parent_terms/caption_terms_cache.parquet');fresh['kind']='fresh_retained_view'
        combined=pd.concat([old,fresh],ignore_index=True)
    rows=[]
    for (uid,model),g in combined.groupby(['image_uid','model'],sort=True):
        assert g.global_index.nunique()==1
        rows.append(dict(image_uid=uid,model=model,global_index=int(g.global_index.iloc[0]),terms=sorted(set(t for ts in g.terms for t in ts)),contributing_views=int(g.crop_uid.nunique()),view_kinds=sorted(g.kind.unique())))
    q=pd.DataFrame(rows);assert not q[['image_uid','model']].duplicated().any();q.to_parquet(target,index=False)
    inputs=[Path(__file__),E.SPEC,E.OUT/'prepared.json',E.OUT/'caption_terms_cache.parquet']
    if fresh_ready:inputs += [F.P.OUT/'parent_terms/complete.json',F.P.OUT/'parent_terms/caption_terms_cache.parquet']
    E.M.save(receipt,dict(complete=True,fresh_recaptions_included=fresh_ready,rows=len(q),unique_parents=int(q.image_uid.nunique()),by_family=q.groupby('model').size().astype(int).to_dict(),inputs={str(p):E.M.sha(p) for p in inputs},sha256=E.M.sha(target),scope='All admitted existing stores; fresh retained-only recaptions included only if complete at freeze, otherwise a later generation. Boolean term presence per parent/model, not independent votes per crop'))
    print('combined all-store parent terms',len(q),'records',q.image_uid.nunique(),'parents',flush=True)
if __name__=='__main__':main()
