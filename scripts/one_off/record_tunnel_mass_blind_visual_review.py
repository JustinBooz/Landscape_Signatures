#!/usr/bin/env python3
"""Auditable direct-pixel categories for the fixed caption-blind mass panel."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/tunnel_mass_blind_review'

# One-based positions in each fixed, source-specific 5x5 canonical photo sheet.
# All unlisted positions show exterior scenes without visible tunnel structures.
INSIDE = {
    'apple': set(range(17,26)),
    'google': {16,18,19,20,21,23,24,25},
    'mapillary_sequence': {21,22,23,24,25},
}
PORTAL = {
    'apple': {16},
    'google': set(),
    'mapillary_sequence': {18,19},
}
UNCERTAIN = {
    'apple': set(),
    'google': {17},  # almost black; only a small light opening is discernible
    'mapillary_sequence': {11},  # dense fog obscures what is ahead
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    receipt = json.loads((BASE/'complete.json').read_text())
    assert receipt['complete'] and receipt['selected'] == 75
    selection = pd.read_parquet(BASE/'selection.parquet')
    assert len(selection) == 75 and selection.image_uid.is_unique
    rows = []
    for source, frame in selection.groupby('source',sort=False):
        assert len(frame) == 25
        for number, row in enumerate(frame.itertuples(),1):
            if number in INSIDE[source]:
                category = 'inside_engineered_tunnel_or_gallery'
            elif number in PORTAL[source]:
                category = 'exterior_portal_approach'
            elif number in UNCERTAIN[source]:
                category = 'uncertain_visibility'
            else:
                category = 'exterior_without_visible_tunnel'
            rows.append(dict(source=source,sheet_position=number,image_uid=row.image_uid,
                             global_index=int(row.global_index),bin=row.bin,
                             tunnel_control_mass_share=float(row.tunnel_control_mass_share),
                             category=category,visual_basis='direct canonical photograph inspection'))
    d=pd.DataFrame(rows)
    assert len(d)==75 and d.image_uid.is_unique
    assert d.category.value_counts().to_dict()=={
        'exterior_without_visible_tunnel':48,
        'inside_engineered_tunnel_or_gallery':22,
        'exterior_portal_approach':3,
        'uncertain_visibility':2,
    }
    d.to_parquet(BASE/'visual_review.parquet',index=False)
    d.to_csv(BASE/'visual_review.csv',index=False)
    summary=d.groupby(['source','bin','category']).size().rename('n').reset_index()
    summary.to_csv(BASE/'visual_review_summary.csv',index=False)
    j=dict(complete=True,images=75,categories=d.category.value_counts().to_dict(),
           inputs={str(p):sha(p) for p in [BASE/'complete.json',BASE/'selection.parquet',Path(__file__)]},
           products={n:sha(BASE/n) for n in ['visual_review.parquet','visual_review.csv','visual_review_summary.csv']},
           scope='One direct visual reading of a caption-blind, score-stratified panel; not a corpus prevalence estimate or training labels.')
    (BASE/'visual_review.complete.json').write_text(json.dumps(j,indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
