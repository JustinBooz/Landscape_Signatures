#!/usr/bin/env python3
"""Freeze one-reviewer whole-exterior judgments for 80 fresh photos."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index/fresh_photo_audit'
SPEC = ROOT / 'v2/full_corpus_tunnel_candidate_review_20260924.md'

# Direct whole-photo inspection of the canonical sheets. These ten
# zero-marker controls have a full 8x8 cell occupied by indoor/capture
# content (including a vehicle bonnet or action-camera apparatus).
ZERO_NOT_WHOLE = {
    7144214, 8763023, 13091060, 13757455,
    3194758, 3163594, 3124915, 5405054,
    9628944, 9070297,
}

# Conservative *minimum* number of high-queue photos with obvious
# valid exterior content through an opening or beside a gallery.
HIGH_EXTERIOR_VISIBLE = {
    8663235, 8926483, 365205, 3220142, 5499550,
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    receipt = json.loads((BASE / 'complete.json').read_text())
    assert receipt['complete'] and receipt['photos'] == 80
    d = pd.read_parquet(BASE / 'selected.parquet')
    assert len(d) == 80 and d.global_index.is_unique
    assert set(ZERO_NOT_WHOLE) <= set(d[d.stratum == 'zero'].global_index)
    assert set(HIGH_EXTERIOR_VISIBLE) <= set(d[d.stratum == 'eight_plus'].global_index)
    d = d[['global_index', 'image_uid', 'source', 'stratum', 'tunnel_cells']].copy()
    d['wholly_exterior'] = (d.stratum == 'zero') & ~d.global_index.isin(ZERO_NOT_WHOLE)
    d['obvious_exterior_visible_in_high_queue'] = d.global_index.isin(HIGH_EXTERIOR_VISIBLE)
    d['review_basis'] = 'one reviewer; exact canonical contact sheet; no captions/geodata'
    d.to_csv(BASE / 'visual_review.csv', index=False)
    summary = dict(complete=True, photos=len(d),
        by_stratum=d.groupby(['stratum', 'wholly_exterior']).size().rename('photos').reset_index().to_dict('records'),
        high_with_obvious_exterior_at_least=int(d.obvious_exterior_visible_in_high_queue.sum()),
        inputs={str(p): sha(p) for p in [SPEC, Path(__file__),
            BASE / 'complete.json', BASE / 'selected.parquet']},
        products={'visual_review.csv': sha(BASE / 'visual_review.csv')},
        scope='Selected one-reviewer whole-photo audit; no semantic cell mask or national error estimate.')
    (BASE / 'visual_review_complete.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary['by_stratum'], 'obvious high-queue exterior minimum',
          summary['high_with_obvious_exterior_at_least'])


if __name__ == '__main__':
    main()
