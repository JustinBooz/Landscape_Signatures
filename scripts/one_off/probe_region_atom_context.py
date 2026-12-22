#!/usr/bin/env python3
"""Unsupervised context clustering of region SAE reconstructions on fixed photos."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
REF = GP / 'outputs_v2_7b/landscape_filter_20260923'
DIAG = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic'
DICT = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.npy'
LABELS = ROOT / 'v2/exterior_region_part_challenge_labels_20260924.json'
SPEC = ROOT / 'v2/region_atom_context_probe_20260924.md'
OUT = DIAG / 'context_probe'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
TUN = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
SEED = 20260924


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tunnel_codes():
    selection = pd.read_parquet(TUN / 'selection.parquet')
    review = pd.read_parquet(TUN / 'visual_review.parquet')
    selection = selection.merge(review[['image_uid', 'category']],
                                on='image_uid', validate='one_to_one')
    assert len(selection) == 75 and selection.image_uid.is_unique
    local = np.load(INDEX / 'native_local.npy', mmap_mode='r')
    parts = []
    rows = []
    for file, group in selection.groupby('embedding_file', sort=True):
        stem = file.removesuffix('.pt')
        gi = np.load(CODES / f'{stem}.global_index.npy')
        with np.load(CODES / f'{stem}.codes.npz', allow_pickle=False) as p:
            z = sparse.csr_matrix((p['data'].astype(np.float32), p['indices'],
                                   p['indptr']), shape=tuple(p['shape']))
        assert z.shape == (64 * len(gi), 32768)
        for item in group.itertuples():
            j = int(local[int(item.global_index)])
            assert int(gi[j]) == int(item.global_index)
            parts.append(z[j * 64:(j + 1) * 64])
            rows.extend(dict(image_uid=item.image_uid, source=item.source,
                             category=item.category, global_index=int(item.global_index),
                             region=k) for k in range(64))
    assert len(parts) == 75 and len(rows) == 75 * 64
    return sparse.vstack(parts, format='csr'), pd.DataFrame(rows)


def main():
    meta = pd.read_parquet(REF / 'reference.parquet').sort_values('review_id')
    labels = json.loads(LABELS.read_text())['labels']
    hold = {int(x) for x in labels}
    assert len(meta) == 128 and len(hold) == 18
    atoms = np.load(DICT, mmap_mode='r')
    assert atoms.shape == (32768, 1024)
    z = sparse.vstack([sparse.load_npz(REF / 'features' / f'{i:03d}.npz')
                       for i in meta.review_id], format='csr').astype(np.float32)
    assert z.shape == (128 * 64, 32768)
    x = np.asarray(z @ atoms, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1)
    valid = np.isfinite(norm) & (norm > 0)
    assert valid.all()
    x /= norm[:, None]
    train_rows = np.concatenate([np.arange(i * 64, (i + 1) * 64)
                                 for i in meta.review_id if i not in hold])
    test_rows = np.concatenate([np.arange(i * 64, (i + 1) * 64)
                                for i in sorted(hold)])
    assert len(train_rows) == 110 * 64 and len(test_rows) == 18 * 64
    pca = PCA(n_components=64, random_state=SEED, svd_solver='randomized')
    train = pca.fit_transform(x[train_rows]);test = pca.transform(x[test_rows])
    km = KMeans(n_clusters=32, random_state=SEED, n_init=10)
    train_cluster = km.fit_predict(train);test_cluster = km.predict(test)
    assignments = np.full(len(x), -1, np.int16)
    assignments[train_rows] = train_cluster
    assignments[test_rows] = test_cluster
    assert (assignments >= 0).all()
    idx = np.arange(len(x));review_id = idx // 64;region = idx % 64
    lookup = meta.set_index('review_id')
    result = pd.DataFrame(dict(review_id=review_id, region=region,
                               cluster=assignments,
                               split=np.where(np.isin(review_id, list(hold)), 'challenge', 'fit'),
                               source=lookup.loc[review_id, 'source'].to_numpy(),
                               image_uid=lookup.loc[review_id, 'image_uid'].to_numpy()))
    result['truth'] = ''
    for rid, grid in labels.items():
        result.loc[result.review_id == int(rid), 'truth'] = list(''.join(grid))
    assert result[result.split == 'challenge'].truth.isin(['E', 'C', 'U']).all()
    OUT.mkdir(exist_ok=True)
    result.to_parquet(OUT / 'assignments.parquet', index=False)
    counts = result.groupby(['cluster', 'split', 'source']).agg(
        cells=('region', 'size'), photos=('image_uid', 'nunique')).reset_index()
    counts.to_csv(OUT / 'cluster_sources.csv', index=False)
    contingency = result[result.split == 'challenge'].groupby(['cluster', 'truth']).size().unstack(fill_value=0)
    contingency = contingency.reindex(columns=['E', 'C', 'U'], fill_value=0)
    contingency.to_csv(OUT / 'challenge_contingency.csv')
    tz, trows = tunnel_codes()
    tx = np.asarray(tz @ atoms, dtype=np.float32)
    tn = np.linalg.norm(tx, axis=1)
    assert np.isfinite(tn).all() and (tn > 0).all()
    tx /= tn[:, None]
    trows['cluster'] = km.predict(pca.transform(tx))
    trows.to_parquet(OUT / 'tunnel_assignments.parquet', index=False)
    tunnel_counts = trows.groupby(['cluster', 'category', 'source']).agg(
        cells=('region', 'size'), photos=('image_uid', 'nunique')).reset_index()
    tunnel_counts.to_csv(OUT / 'tunnel_cluster_counts.csv', index=False)
    # Clusters cannot be named from this selected challenge; report only
    # descriptive concentration and source support.
    summary = dict(complete=True, fit_images=110, challenge_images=18,
                   fit_cells=len(train_rows), challenge_cells=len(test_rows),
                   external_tunnel_images=75, external_tunnel_cells=len(trows),
                   pca_variance_64=float(pca.explained_variance_ratio_.sum()),
                   cluster_sizes=counts.groupby('cluster').cells.sum().to_dict(),
                   inputs={str(p): sha(p) for p in [SPEC, LABELS, DICT,
                           REF / 'reference.parquet', Path(__file__)]},
                   products={p: sha(OUT / p) for p in ['assignments.parquet',
                          'cluster_sources.csv', 'challenge_contingency.csv',
                          'tunnel_assignments.parquet', 'tunnel_cluster_counts.csv']},
                   scope='Unsupervised selected-photo feasibility probe, not a national context dictionary or mask.')
    (OUT / 'complete.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('PCA64 variance', summary['pca_variance_64'])
    print(contingency.sort_values('C', ascending=False).head(12).to_string())


if __name__ == '__main__':
    main()
