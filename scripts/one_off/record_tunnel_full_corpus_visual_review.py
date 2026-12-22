#!/usr/bin/env python3
"""Auditable direct-pixel categories for the fixed 160-photo corpus probe."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/tunnel_full_corpus_photo_probe'
BANDS=('high','transition','low_mid','baseline')

# One-based positions on each source sheet, ordered high (1-10), transition
# (11-15), low-mid (16-18), baseline (19-20). Unlisted positions are exterior
# without visible enclosure. Ambiguous small or low-light images remain unknown.
ENGINEERED={
    'apple':set(range(1,16)),
    'google':set(range(1,14))|{15},
    'commons':set(range(1,12)),
    'flickr':set(range(2,11)),
    'mapillary_expansion':set(range(1,11)),
    'mapillary_pano':set(range(1,12))|{13,14},
    'mapillary_pano_ch':set(range(1,11))|{12,13},
    'mapillary_sequence':set(range(1,8))|{9,10},
}
NATURAL_CAVE={
    'apple':set(),'google':set(),'commons':{12,13,14},'flickr':{1,13},
    'mapillary_expansion':set(),'mapillary_pano':set(),
    'mapillary_pano_ch':set(),'mapillary_sequence':set(),
}
EXTERIOR_PORTAL={
    'apple':set(),'google':set(),'commons':set(),'flickr':set(),
    'mapillary_expansion':{11,17},'mapillary_pano':{12,15},
    'mapillary_pano_ch':{11,14},'mapillary_sequence':{8,12,14},
}
OTHER_INDOOR_OR_OBJECT={
    'apple':set(),'google':set(),'commons':{18},'flickr':{15,16,17},
    'mapillary_expansion':set(),'mapillary_pano':set(),
    'mapillary_pano_ch':{17},'mapillary_sequence':set(),
}
UNCERTAIN={
    'apple':set(),'google':{14},'commons':{15},'flickr':set(),
    'mapillary_expansion':set(),'mapillary_pano':set(),
    'mapillary_pano_ch':set(),'mapillary_sequence':set(),
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def main():
    receipt=json.loads((OUT/'photographs.complete.json').read_text())
    assert receipt['complete'] and receipt['images']==160
    d=pd.read_parquet(OUT/'selection.parquet')
    d['band']=pd.Categorical(d.band,categories=BANDS,ordered=True)
    d=d.sort_values(['source','band','selector_hash']).reset_index(drop=True)
    assert len(d)==160 and d.image_uid.is_unique
    all_sources=set(ENGINEERED)
    assert all_sources==set(d.source.unique())==set(NATURAL_CAVE)==set(EXTERIOR_PORTAL)==set(OTHER_INDOOR_OR_OBJECT)==set(UNCERTAIN)
    rows=[]
    for source,frame in d.groupby('source',sort=False,observed=True):
        assert len(frame)==20
        sets=[ENGINEERED[source],NATURAL_CAVE[source],EXTERIOR_PORTAL[source],
              OTHER_INDOOR_OR_OBJECT[source],UNCERTAIN[source]]
        assert all(not (a&b) for i,a in enumerate(sets) for b in sets[i+1:])
        for position,row in enumerate(frame.itertuples(),1):
            if position in ENGINEERED[source]:category='engineered_tunnel_or_gallery'
            elif position in NATURAL_CAVE[source]:category='natural_cave_or_rock_shelter'
            elif position in EXTERIOR_PORTAL[source]:category='exterior_portal_or_underpass'
            elif position in OTHER_INDOOR_OR_OBJECT[source]:category='other_indoor_or_object'
            elif position in UNCERTAIN[source]:category='uncertain_visual_context'
            else:category='exterior_without_enclosure'
            rows.append(dict(source=source,sheet_position=position,image_uid=row.image_uid,
                global_index=int(row.global_index),band=str(row.band),tunnel_mass=float(row.tunnel_mass),
                category=category,visual_basis='direct canonical photograph inspection'))
    review=pd.DataFrame(rows)
    assert len(review)==160 and review.image_uid.is_unique
    assert review.category.value_counts().to_dict()=={
        'engineered_tunnel_or_gallery':93,
        'exterior_without_enclosure':46,
        'exterior_portal_or_underpass':9,
        'natural_cave_or_rock_shelter':5,
        'other_indoor_or_object':5,
        'uncertain_visual_context':2,
    }
    review.to_parquet(OUT/'visual_review.parquet',index=False)
    review.to_csv(OUT/'visual_review.csv',index=False)
    summary=review.groupby(['source','band','category'],observed=True).size().rename('n').reset_index()
    summary.to_csv(OUT/'visual_review_summary.csv',index=False)
    result=dict(complete=True,images=len(review),categories=review.category.value_counts().to_dict(),
        inputs={str(p):sha(p) for p in [OUT/'selection.complete.json',OUT/'selection.parquet',
                                        OUT/'photographs.complete.json',Path(__file__)]},
        products={name:sha(OUT/name) for name in ['visual_review.parquet','visual_review.csv','visual_review_summary.csv']},
        scope='Single auditable human reading of score-stratified canonical images; not population prevalence or training labels.')
    (OUT/'visual_review.complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__=='__main__':main()
