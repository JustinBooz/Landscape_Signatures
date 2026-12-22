#!/usr/bin/env python3
"""Evaluate frozen conservative region rule against direct photo-part review."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
DIAG = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic'
REF = GP / 'outputs_v2_7b/landscape_filter_20260923/reference.parquet'
LABELS = ROOT / 'v2/exterior_region_part_challenge_labels_20260924.json'
SPEC = ROOT / 'v2/exterior_region_part_challenge_20260924.md'
OUT = DIAG / 'part_challenge'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    labels = json.loads(LABELS.read_text())['labels']
    assert len(labels) == 18
    ref = pd.read_parquet(REF).set_index('review_id')
    cells = pd.read_parquet(DIAG / 'cells.parquet')
    cells = cells[cells.panel == 'multi_source'].copy()
    reports = []
    for rid, grid in labels.items():
        assert len(grid) == 8 and all(len(x) == 8 and set(x) <= set('ECU') for x in grid)
        meta = ref.loc[int(rid)]
        frame = cells[cells.image_uid == meta.image_uid].sort_values('region').copy()
        assert len(frame) == 64 and np.array_equal(frame.region.to_numpy(), np.arange(64))
        assert frame.global_index.nunique() == 1 and frame.global_index.iloc[0] == meta.global_index
        assert frame.valid.all()
        frame['review_id'] = int(rid)
        frame['truth'] = list(''.join(grid))
        suppress = (frame.tunnel_associated >= .20) | (frame.capture_consistent >= .25)
        retain = ((frame.tunnel_associated < .05) &
                  (frame.capture_consistent < .05) &
                  (frame.stl_gain_given_source >= .03))
        frame['decision'] = np.where(suppress, 'suppress', np.where(retain, 'retain', 'uncertain'))
        assert not (suppress & retain).any()
        reports.append(frame)
    d = pd.concat(reports, ignore_index=True)
    assert len(d) == 18 * 64
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT / 'cells.parquet', index=False)
    per_photo = d.groupby(['review_id', 'image_uid', 'source', 'truth', 'decision']).size().rename('cells').reset_index()
    per_photo.to_csv(OUT / 'photo_counts.csv', index=False)
    table = d[d.truth != 'U'].groupby(['truth', 'decision']).size().unstack(fill_value=0)
    table = table.reindex(index=['E', 'C'], columns=['retain', 'uncertain', 'suppress'], fill_value=0)
    summary = {kind: {k: int(v) for k, v in row.items()}
               for kind, row in table.to_dict('index').items()}
    summary['photos'] = 18
    summary['sources'] = d.source.nunique()
    summary['full_exterior_photos'] = int(sum(set(''.join(grid)) == {'E'} for grid in labels.values()))
    summary['full_confound_photos'] = int(sum(set(''.join(grid)) == {'C'} for grid in labels.values()))
    summary['mixed_photos'] = 18 - summary['full_exterior_photos'] - summary['full_confound_photos']
    by_photo = d.groupby(['review_id', 'source']).apply(
        lambda x: pd.Series(dict(exterior=int((x.truth == 'E').sum()),
                                 exterior_retained=int(((x.truth == 'E') & (x.decision == 'retain')).sum()),
                                 exterior_suppressed=int(((x.truth == 'E') & (x.decision == 'suppress')).sum()),
                                 confound=int((x.truth == 'C').sum()),
                                 confound_retained=int(((x.truth == 'C') & (x.decision == 'retain')).sum()),
                                 confound_suppressed=int(((x.truth == 'C') & (x.decision == 'suppress')).sum()))),
        include_groups=False).reset_index()
    by_photo.to_csv(OUT / 'photo_outcomes.csv', index=False)
    report = dict(complete=True, counts=summary,
                  inputs={str(p): sha(p) for p in [SPEC, LABELS, REF, DIAG / 'cells.parquet', Path(__file__)]},
                  products={p: sha(OUT / p) for p in ['cells.parquet', 'photo_counts.csv',
                                                     'photo_outcomes.csv']},
                  scope='Selected visual challenge only; no learned model, tuned threshold, population rates, or corpus mask.')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(by_photo.to_string(index=False))


if __name__ == '__main__':
    main()
