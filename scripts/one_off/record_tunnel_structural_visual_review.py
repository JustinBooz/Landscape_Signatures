#!/usr/bin/env python3
"""Auditable manual pixel categories for all canonical structural-challenge photos."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review'

# Positions in source-specific UID-sorted canonical archive contact sheets.
# The 12 images selected before this census were all inside_or_gallery.
OUTSIDE_PORTAL = {
    'apple': {4, 7, 14, 20, 26},
    'google': {2, 15, 23, 25, 27},
    'mapillary_sequence': set(),
}
OUTSIDE_NO_TUNNEL = {
    'apple': set(),
    'google': {18},
    'mapillary_sequence': set(),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    receipt = json.loads((BASE/'complete.json').read_text())
    assert receipt['complete'] and receipt['images'] == 75
    source = pd.read_parquet(BASE/'selection.parquet')
    assert len(source) == 75 and source.image_uid.is_unique
    rows = []
    for group, frame in source.groupby('source', sort=False):
        for n, r in enumerate(frame.itertuples(), 1):
            if n in OUTSIDE_PORTAL[group]:
                category = 'exterior_portal_approach'
            elif n in OUTSIDE_NO_TUNNEL[group]:
                category = 'exterior_no_visible_tunnel'
            else:
                category = 'inside_engineered_tunnel_or_gallery'
            rows.append(dict(source=group, sheet_position=n, image_uid=r.image_uid,
                             global_index=int(r.global_index), category=category,
                             visual_basis='direct canonical photograph inspection'))
    d = pd.DataFrame(rows)
    assert len(d) == 75 and d.image_uid.is_unique
    assert d.category.value_counts().to_dict() == {
        'inside_engineered_tunnel_or_gallery': 64,
        'exterior_portal_approach': 10,
        'exterior_no_visible_tunnel': 1,
    }
    d.to_parquet(BASE/'visual_review.parquet', index=False)
    d.to_csv(BASE/'visual_review.csv', index=False)
    j = dict(complete=True, images=len(d), categories=d.category.value_counts().to_dict(),
             per_source=d.groupby(['source','category']).size().rename('n').reset_index().to_dict('records'),
             inputs={str(p):sha(p) for p in [BASE/'complete.json', BASE/'selection.parquet', Path(__file__)]},
             products={p:sha(BASE/p) for p in ['visual_review.parquet','visual_review.csv']},
             scope='One direct human reading of canonical photographs; transparent diagnostics, not training labels or population rates.')
    (BASE/'visual_review.complete.json').write_text(json.dumps(j, indent=2)+'\n')
    print(json.dumps(j['per_source'], indent=2))


if __name__ == '__main__':
    main()
