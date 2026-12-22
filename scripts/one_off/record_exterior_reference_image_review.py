#!/usr/bin/env python3
"""Freeze direct image-level E/M/C/U review of the 128 canonical photos."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
REF=ROOT/'graph_pipeline/outputs_v2_7b/landscape_filter_20260923'
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic/image_review'
SPEC=ROOT/'v2/exterior_reference_image_review_20260924.md'

# Review IDs in the frozen, blinded contact-sheet order. Everything else
# has exterior content throughout at 8x8 resolution.
MIXED={0,1,2,3,5,13,14,15,17,20,24,38,44,45,46,49,56,61,62,63,
       67,70,83,87,92,100,109,110,111,118}
CONFOUND={16,19,22,28,60,64,86,104,107}
UNCERTAIN={10}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    d=pd.read_parquet(REF/'reference.parquet').sort_values('review_id')
    assert len(d)==128 and list(d.review_id)==list(range(128))
    assert not (MIXED&CONFOUND or MIXED&UNCERTAIN or CONFOUND&UNCERTAIN)
    assert all(0<=i<128 for i in MIXED|CONFOUND|UNCERTAIN)
    def classify(i):
        if i in MIXED:return 'M'
        if i in CONFOUND:return 'C'
        if i in UNCERTAIN:return 'U'
        return 'E'
    d=d[['review_id','global_index','image_uid','source','role','arm']].copy()
    d['visual_category']=d.review_id.map(classify)
    d['visual_basis']='direct canonical photograph inspection; one reviewer'
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT/'visual_review.parquet',index=False)
    d.to_csv(OUT/'visual_review.csv',index=False)
    summary=dict(complete=True,images=len(d),categories=d.visual_category.value_counts().to_dict(),
                 random_arm=d[d.arm=='reference'].visual_category.value_counts().to_dict(),
                 boundary_arm=d[d.arm=='boundary'].visual_category.value_counts().to_dict(),
                 by_source=d.groupby(['source','visual_category']).size().rename('photos').reset_index().to_dict('records'),
                 inputs={str(p):sha(p) for p in [SPEC,REF/'reference.parquet',Path(__file__)]},
                 products={p:sha(OUT/p) for p in ['visual_review.parquet','visual_review.csv']},
                 scope='One selected-panel image-level visual review; no part labels, training or national prevalence estimate.')
    (OUT/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['categories','random_arm','boundary_arm']},indent=2))


if __name__=='__main__':main()
