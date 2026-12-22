#!/usr/bin/env python3
"""Render canonical photographs from cells t03 empties but t08 retains."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import render_tunnel_full_corpus_photos as R

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
INDEX = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
MANIFEST = GP / 'outputs_v2_7b/manifest.parquet'
OUT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/landscape_t03_lost_cells_photo_probe'
SPEC = ROOT / 'v2/landscape_t03_lost_cells_photo_probe_20260924.md'
QUOTAS = {'flickr': 24, 'commons': 4, 'apple': 4, 'google': 4,
          'mapillary_pano': 4, 'mapillary_expansion': 4,
          'mapillary_sequence': 4, 'mapillary_pano_ch': 1}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ctx = json.loads((INDEX / 'complete.json').read_text())
    assert ctx['complete'] and sha(INDEX / 'scores.npy') == ctx['scores_sha256']
    scores = np.load(INDEX / 'scores.npy', mmap_mode='r')
    m = pd.read_parquet(MANIFEST, columns=['global_index', 'image_uid', 'source',
            'lv95_easting', 'lv95_northing', 'embedding_file', 'sample_key', 'image_type'])
    assert len(m) == len(scores) and np.array_equal(m.global_index.to_numpy(), np.arange(len(m)))
    t, n = scores[:, 0], scores[:, 1]
    a = np.isfinite(t) & np.isfinite(n) & (t < .08) & (n < .05)
    b = a & (t < .03)
    east = np.floor(m.lv95_easting.to_numpy(np.float64) / 1000).astype(np.int32)
    north = np.floor(m.lv95_northing.to_numpy(np.float64) / 1000).astype(np.int32)
    cell = (east.astype(np.int64) << 18) + north.astype(np.int64)
    uc, inv, original_count = np.unique(cell, return_inverse=True, return_counts=True)
    count_a = np.bincount(inv, weights=a, minlength=len(uc)).astype(np.int64)
    count_b = np.bincount(inv, weights=b, minlength=len(uc)).astype(np.int64)
    lost = (count_a > 0) & (count_b == 0)
    assert lost.sum() == 898
    source = m.source.to_numpy()
    selected = []
    used = set()
    support = []
    for src, quota in QUOTAS.items():
        candidates = np.flatnonzero(a & lost[inv] & (source == src))
        best = {}
        for ii in candidates:
            ci = int(inv[ii])
            if ci in used:
                continue
            key = (float(t[ii]), str(m.image_uid.iat[ii]))
            if ci not in best or key < best[ci][0]:
                best[ci] = (key, int(ii))
        ranked = sorted(best.items(), key=lambda item: hashlib.sha256(
            f't03-lost-cell-v1|{int(uc[item[0]])}'.encode()).hexdigest())
        assert len(ranked) >= quota, (src, len(ranked), quota)
        for ci, (_, ii) in ranked[:quota]:
            used.add(ci)
            row = m.iloc[ii]
            selected.append(dict(image_uid=row.image_uid, global_index=ii,
                source=src, band='lost_cell', tunnel_mass=float(t[ii]),
                night_mass=float(n[ii]), cell_e=int(east[ii]), cell_n=int(north[ii]),
                cell_original_count=int(original_count[ci]),
                cell_t08_count=int(count_a[ci]),
                selector_hash=hashlib.sha256(f't03-lost-cell-v1|{int(uc[ci])}'.encode()).hexdigest(),
                embedding_file=row.embedding_file, sample_key=row.sample_key,
                image_type=row.image_type))
        support.append(dict(source=src, candidate_cells=len(best), selected=quota))
        print(src, len(best), 'candidate cells', flush=True)
    selection = pd.DataFrame(selected)
    assert len(selection) == sum(QUOTAS.values()) and selection.image_uid.is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'selection.parquet'
    if dest.exists():
        assert pd.read_parquet(dest).equals(selection)
    else:
        selection.to_parquet(dest, index=False)
    pd.DataFrame(support).to_csv(OUT / 'support.csv', index=False)
    receipt = dict(complete=True, selected=len(selection), lost_cells=int(lost.sum()),
        inputs={str(p):sha(p) for p in [INDEX/'complete.json', MANIFEST, SPEC, Path(__file__)]},
        products={p:sha(OUT/p) for p in ['selection.parquet', 'support.csv']},
        scope='Selected canonical photos from cells newly emptied by t03; no prevalence claim.')
    (OUT / 'selection.complete.json').write_text(json.dumps(receipt, indent=2) + '\n')
    R.OUT = OUT
    R.SPEC = SPEC
    R.BANDS = ('lost_cell',)
    R.main()


if __name__ == '__main__':
    main()
