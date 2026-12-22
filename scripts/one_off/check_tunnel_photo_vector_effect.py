#!/usr/bin/env python3
"""Exact selected-row old/corrected ViT-L movement, with input identities."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924'
LOC = BASE / 'tunnel_region_localization'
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
    st = path.stat()
    assert st.st_size == N * D * 2
    return dict(path=str(path), bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def main():
    assert json.loads((LOC / 'complete.json').read_text())['complete']
    assert json.loads((BASE / 'complete.json').read_text())['complete']
    d = pd.read_parquet(LOC / 'per_image.parquet')
    assert len(d) == 28 and d.image_uid.nunique() == 26
    g = d.global_index.to_numpy(np.int64)
    assert np.all((g >= 0) & (g < N))
    old = np.memmap(OLD, dtype=np.float16, mode='r', shape=(N, D))
    new = np.memmap(NEW, dtype=np.float16, mode='r', shape=(N, D))
    x, y = np.asarray(old[g], np.float32), np.asarray(new[g], np.float32)
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    assert np.all((nx > .999) & (nx < 1.001) & (ny > .999) & (ny < 1.001))
    d['cos_old_new'] = (x * y).sum(1) / (nx * ny)
    d['l2_old_new'] = np.linalg.norm(x - y, axis=1)
    d[['image_uid', 'panel', 'bucket', 'source', 'global_index', 'cos_old_new',
       'l2_old_new', 'excluded_mass_share']].to_parquet(LOC / 'vector_effect.parquet', index=False)
    j = dict(complete=True, rows=len(d), unique_images=d.image_uid.nunique(),
             old=ident(OLD), corrected=ident(NEW),
             inputs={str(p):sha(p) for p in [BASE/'complete.json', LOC/'complete.json',
                                             LOC/'per_image.parquet', Path(__file__)]},
             product_sha256=sha(LOC/'vector_effect.parquet'),
             scope='Selected-photo normalized embedding movement, not tunnel removal rate.')
    (LOC / 'vector_effect.complete.json').write_text(json.dumps(j, indent=2) + '\n')
    print(d.groupby(['panel', 'bucket', 'source']).agg(
        n=('image_uid', 'size'), median_cos=('cos_old_new', 'median'),
        median_l2=('l2_old_new', 'median')).to_string())


if __name__ == '__main__':
    main()
