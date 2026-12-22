#!/usr/bin/env python3
"""Freeze direct visual findings for the fresh 48-photo capture-part audit."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index/capture_photo_audit'
SPEC = ROOT / 'v2/full_corpus_capture_part_review_20260924.md'

# Lower bound only: these zero-both controls visibly contain an indoor
# scene, camera/helmet or vehicle part despite having no high-mass bit.
ZERO_OBVIOUS_CONFOUND = {8928993, 13090923, 3186258, 9070160}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    receipt = json.loads((BASE / 'complete.json').read_text())
    assert receipt['complete'] and receipt['photos'] == 48
    d = pd.read_parquet(BASE / 'selected.parquet')
    assert len(d) == 48 and d.global_index.is_unique
    assert set(ZERO_OBVIOUS_CONFOUND) <= set(d[d.stratum == 'zero_both'].global_index)
    d = d[['global_index', 'image_uid', 'source', 'stratum',
           'capture_cells', 'tunnel_cells']].copy()
    d['at_least_one_marked_capture_artifact'] = d.stratum.map(
        {'localized_capture': 'yes', 'zero_both': 'not_applicable'})
    d['obvious_unmarked_confound_control'] = d.global_index.isin(ZERO_OBVIOUS_CONFOUND)
    d['review_basis'] = 'one reviewer; canonical overlay and ambiguous original crops; no captions/geodata'
    d.to_csv(BASE / 'visual_review.csv', index=False)
    report = dict(complete=True, photos=len(d),
        candidate_photos=32, candidate_with_visible_marked_artifact=32,
        zero_controls=16, zero_obvious_confound_at_least=int(
            d.obvious_unmarked_confound_control.sum()),
        inputs={str(p): sha(p) for p in [SPEC, Path(__file__),
            BASE / 'complete.json', BASE / 'selected.parquet']},
        products={'visual_review.csv': sha(BASE / 'visual_review.csv')},
        scope='One-reviewer at-least-one-artifact observation, not per-cell precision or national rate.')
    (BASE / 'visual_review_complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['candidate_with_visible_marked_artifact'], '/',
          report['candidate_photos'], 'capture candidates; lower-bound zero misses',
          report['zero_obvious_confound_at_least'])


if __name__ == '__main__':
    main()
