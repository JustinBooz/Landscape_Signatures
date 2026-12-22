#!/usr/bin/env python3
"""Compare excluded-code mass and vector movement by directly reviewed pixels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924'
REVIEW = BASE / 'tunnel_structural_challenge/full_photo_review'
PANEL = ROOT / 'graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer/panel_scores.parquet'
PANEL_RECEIPT = PANEL.parent / 'complete.json'
OLD = Path('/media/jubooz/DISK_2/v2_vitl_iso/embeddings_normed.mmap')
NEW = BASE / 'iso_embeddings_normed.mmap'
N, D = 16576564, 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def ident(path):
    stat = path.stat()
    assert stat.st_size == N * D * 2
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def main():
    assert json.loads((REVIEW/'complete.json').read_text())['complete']
    assert json.loads((REVIEW/'visual_review.complete.json').read_text())['complete']
    assert json.loads((BASE/'complete.json').read_text())['complete']
    v = pd.read_parquet(REVIEW/'visual_review.parquet')
    p = pd.read_parquet(PANEL, columns=['image_uid', 'global_index', 'tunnel_control_mass_share', 'response_defined'])
    d = v.merge(p, on='image_uid', validate='one_to_one', suffixes=('', '_panel'))
    assert len(d) == 75 and d.image_uid.is_unique
    assert (d.global_index == d.global_index_panel).all() and d.response_defined.all()
    assert d.tunnel_control_mass_share.notna().all()
    g = d.global_index.to_numpy(np.int64)
    assert np.all((g >= 0) & (g < N))
    old = np.memmap(OLD, dtype=np.float16, mode='r', shape=(N, D))
    new = np.memmap(NEW, dtype=np.float16, mode='r', shape=(N, D))
    x, y = np.asarray(old[g], np.float32), np.asarray(new[g], np.float32)
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    assert np.all((nx > .999) & (nx < 1.001) & (ny > .999) & (ny < 1.001))
    d['cos_old_new'] = np.einsum('ij,ij->i', x, y) / (nx * ny)
    d['l2_old_new'] = np.linalg.norm(x-y, axis=1)
    keep = ['image_uid', 'source', 'sheet_position', 'global_index', 'category',
            'tunnel_control_mass_share', 'cos_old_new', 'l2_old_new']
    d[keep].to_parquet(REVIEW/'visual_effect.parquet', index=False)
    summary = d.groupby(['source', 'category']).agg(n=('image_uid','size'),
        mass_median=('tunnel_control_mass_share','median'),
        mass_min=('tunnel_control_mass_share','min'),
        mass_max=('tunnel_control_mass_share','max'),
        cosine_median=('cos_old_new','median'),
        cosine_min=('cos_old_new','min')).reset_index()
    summary.to_csv(REVIEW/'visual_effect_summary.csv', index=False)
    receipt = dict(complete=True, rows=len(d), old=ident(OLD), corrected=ident(NEW),
                   inputs={str(path):sha(path) for path in [BASE/'complete.json', REVIEW/'complete.json',
                           REVIEW/'visual_review.complete.json', REVIEW/'visual_review.parquet',
                           PANEL_RECEIPT, PANEL, Path(__file__)]},
                   products={name:sha(REVIEW/name) for name in ['visual_effect.parquet','visual_effect_summary.csv']},
                   scope='Caption-nominated, visually reviewed cohort only; neither random-population specificity nor semantic removal rate.')
    (REVIEW/'visual_effect.complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
