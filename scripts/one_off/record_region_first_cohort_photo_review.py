#!/usr/bin/env python3
"""Record one-reviewer photograph reading of the frozen 96-photo panel."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
OUT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/photo_review'
SPEC = ROOT / 'v2/region_first_cohort_photo_review_20260924.md'

# Direct visual readings from the eight 224-pixel canonical-original sheets.
# These are evaluation judgments only, never model training or mask inputs.
NO_USEFUL_EXTERIOR = {
    8770461: 'enclosed utility/storage facility',
    8759589: 'enclosed covered-bridge walkway; only a distant exit',
    8922950: 'industrial hangar interior',
}
VISIBLE_UNMARKED_NUISANCE = {
    8948298: 'boat deck and mast foreground in zero-bit lake view',
    15235320: 'vehicle bonnet foreground in zero-bit road view',
    2450179: 'strong lens/sun glare in zero-bit landscape view',
    4974429: 'strong sunset glare in zero-bit motorway view',
}
VALID_EXTERIOR_MARKED = {
    7341659: 'marked concrete on open-sided outdoor underpass',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    panel = json.loads((OUT / 'complete.json').read_text())
    assert panel['complete'] and panel['photos'] == 96
    d = pd.read_parquet(OUT / 'selected.parquet')
    assert len(d) == 96 and d.global_index.is_unique
    ids = set(map(int, d.global_index))
    assert set(NO_USEFUL_EXTERIOR) | set(VISIBLE_UNMARKED_NUISANCE) | set(VALID_EXTERIOR_MARKED) <= ids
    d['usable_exterior_at_8x8'] = ~d.global_index.isin(NO_USEFUL_EXTERIOR)
    d['visible_unmarked_nuisance_example'] = d.global_index.isin(VISIBLE_UNMARKED_NUISANCE)
    d['marked_valid_exterior_example'] = d.global_index.isin(VALID_EXTERIOR_MARKED)
    d['review_note'] = d.global_index.map({
        **NO_USEFUL_EXTERIOR, **VISIBLE_UNMARKED_NUISANCE,
        **VALID_EXTERIOR_MARKED}).fillna('exterior context visible; no other categorical claim')
    cols = ['global_index','image_uid','source','stratum','usable_exterior_at_8x8',
            'visible_unmarked_nuisance_example','marked_valid_exterior_example',
            'review_note']
    d[cols].to_csv(OUT / 'photo_review.csv', index=False)
    strata = {f'{a}:{b}':dict(photos=len(g), no_useful_exterior=int((
        ~g.usable_exterior_at_8x8).sum())) for (a,b),g in
        d.groupby(['source','stratum'])}
    report = dict(complete=True, reviewer='single direct visual review of canonical-original sheets',
        photos=96, usable_exterior=93, no_useful_exterior=3,
        zero_both_no_useful_exterior=1, marked_no_useful_exterior=2,
        at_least_unmarked_nuisance_examples=len(VISIBLE_UNMARKED_NUISANCE),
        at_least_valid_exterior_marked_examples=len(VALID_EXTERIOR_MARKED),
        strata=strata,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),OUT/'complete.json',
                                      OUT/'selected.parquet')},
        product_sha256=sha(OUT/'photo_review.csv'),
        scope='Source-balanced selected panel only; photo-level visible exterior, not per-cell precision or national prevalence')
    (OUT / 'photo_review_complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print('photo review recorded: 3/96 no useful exterior; 93 visible exterior',flush=True)


if __name__ == '__main__':
    main()
