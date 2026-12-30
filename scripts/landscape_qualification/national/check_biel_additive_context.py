"""Independent saved-table/vector checks; does not import the context builder.

Reuses the separately checked graph distances. Verifies all relation identities,
Euclidean coordinates, support and missingness; recomputes selected complete
context moments directly from authoritative local vectors.
"""
from pathlib import Path
import argparse
import hashlib
import json
import resource
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check(run, output):
    start = time.monotonic()
    receipt = json.loads((run / 'receipt.json').read_text())
    obs = pd.read_parquet(run / 'observations.parquet')
    rel = pd.read_parquet(run / 'relations.parquet')
    table = pd.read_parquet(run / 'target_radius.parquet')
    assert not obs.parent_key.duplicated().any()
    assert not rel.duplicated(['target_parent', 'contributor_parent']).any()
    assert not (obs.original_split == 'test').any()
    local_path = Path(receipt['source_X_reference']['path'])
    assert sha(local_path) == receipt['inputs']['content']['sha256']
    X = np.load(local_path, mmap_mode='r')
    index = pd.read_parquet(receipt['source_X_reference']['index'])
    assert np.array_equal(index.parent_key.iloc[obs.source_row].values, obs.parent_key.values)
    ob = obs.set_index('parent_key')
    t = ob.loc[rel.target_parent]
    c = ob.loc[rel.contributor_parent]
    assert np.array_equal(t.source_row.values, rel.target_source_row.values)
    assert np.array_equal(c.source_row.values, rel.contributor_source_row.values)
    assert (t.attachment_status == 'matched').all() and (c.attachment_status == 'matched').all()
    assert (rel.target_parent != rel.contributor_parent).all()
    e = np.hypot(t.x.values-c.x.values, t.y.values-c.y.values)
    assert (e > 0).all()
    np.testing.assert_allclose(e, rel.euclidean_original_m, atol=1e-10, rtol=0)
    assert ((e <= 3200) | (rel.network_projection_m <= 3200)).all()
    assert np.array_equal(t.campaign_key.values == c.campaign_key.values, rel.same_campaign.values)
    radii = sorted(table.radius_m.unique())
    targets = obs[obs.core].sort_values('parent_key')
    ordered = table.set_index(['target_parent', 'radius_m']).loc[
        pd.MultiIndex.from_product([targets.parent_key, radii])]
    arrays = {k: np.load(run / f'{k}.npy', mmap_mode='r') for k in
              ['network_mean', 'network_sd', 'euclidean_mean', 'euclidean_sd']}
    for name, a in arrays.items():
        assert a.dtype == np.float64 and a.shape == (len(targets), len(radii), X.shape[1])
        mask = ordered[name.split('_')[0] + '_count'].to_numpy().reshape(len(targets), len(radii)) > 0
        assert np.isfinite(a[mask]).all() and np.isnan(a[~mask]).all()
    attached = obs[obs.attachment_status == 'matched']
    tree = cKDTree(attached[['x', 'y']])
    groups = {k: v for k, v in rel.groupby('target_parent', sort=False)}
    support_checks = 0
    for target in targets.itertuples():
        q = groups.get(target.parent_key)
        for radius in radii:
            s = ordered.loc[(target.parent_key, radius)]
            if target.attachment_status != 'matched':
                assert s.network_count == s.euclidean_count == 0
                continue
            near = attached.iloc[tree.query_ball_point([target.x, target.y], radius)]
            raw_count = int(((near.x != target.x) | (near.y != target.y)).sum())
            assert raw_count == s.euclidean_count
            n = (q.network_projection_m <= radius).to_numpy() if q is not None else np.array([], bool)
            v = (q.euclidean_original_m <= radius).to_numpy() if q is not None else np.array([], bool)
            assert n.sum() == s.network_count and v.sum() == s.euclidean_count
            assert (n & v).sum() == s.both_count and (n | v).sum() == s.union_count
            support_checks += 1
    # Spread through identity order, then explicitly include unsupported targets.
    selected = set(np.linspace(0, len(targets)-1, 24, dtype=int).tolist())
    selected.update(np.flatnonzero(targets.attachment_status.values != 'matched')[:3].tolist())
    max_error = 0.0
    moments_checked = 0
    for ti in sorted(selected):
        target = targets.iloc[ti]
        q = groups.get(target.parent_key)
        if q is None:
            continue
        for ri, radius in enumerate(radii):
            for arm, distance in [('network', 'network_projection_m'), ('euclidean', 'euclidean_original_m')]:
                rows = q.loc[q[distance] <= radius, 'contributor_source_row'].to_numpy()
                if len(rows):
                    values = np.asarray(X[rows], dtype=np.float64)
                    mean = np.mean(values, axis=0, dtype=np.float64)
                    sd = np.std(values, axis=0, dtype=np.float64, ddof=0)
                    for statistic, expected in [('mean', mean), ('sd', sd)]:
                        actual = arrays[f'{arm}_{statistic}'][ti, ri]
                        max_error = max(max_error, float(np.max(np.abs(actual-expected))))
                        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
                        moments_checked += 1
                    s = ordered.loc[(target.parent_key, radius)]
                    if arm == 'network':
                        np.testing.assert_allclose(np.linalg.norm(X[target.source_row]-mean),
                                                   s.local_to_network_l2, atol=1e-12, rtol=1e-12)
    result = dict(status='passed', source_local_identity='all rows exact and hash unchanged',
                  relations_checked=len(rel), target_radius_support_checks=support_checks,
                  missingness='all four arrays, all target/radius cells',
                  selected_target_indices=sorted(selected), vector_moments_checked=moments_checked,
                  maximum_absolute_moment_difference=max_error, tolerance_absolute=1e-12,
                  prior_graph_validation_reused=True, network_distances_recomputed=False,
                  scientific_utility_tested=False, seconds=time.monotonic()-start,
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  code_sha256=sha(__file__), run_receipt_sha256=sha(run/'receipt.json'))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    check(**vars(parser.parse_args()))
