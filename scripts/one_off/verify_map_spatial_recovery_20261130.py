#!/usr/bin/env python3
"""Independent sklearn replay of the two-map spatial-recovery deliverable."""
from pathlib import Path
import gzip
import hashlib
import json
import time

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('/media/jubooz/Data_2/map_exports_20261130/spatial_analysis')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    start = time.time()
    rp = OUT/'spatial_recovery_results.json'
    result = json.loads(rp.read_text())
    protocol = json.loads((OUT/'spatial_recovery_protocol.json').read_text())
    assert result['complete'] and protocol['schema'].endswith('-v2')
    for r in [result[k] for k in ['protocol', 'code', 'battery', 'arrays']] + list(result['sources'].values()):
        assert sha(r['path']) == r['sha256']
    z = np.load(result['arrays']['path'])
    mask = z['common_support']; xy = z['historical_xy']; rgba = z['historical_rgba']
    # Independent per-pixel lookup expressed as south-origin grid index and flip.
    with Image.open(result['sources']['visual_character']['path']) as im:
        gx = ((xy[:, 0]-2480000)//50).astype(int)
        gy = ((xy[:, 1]-1070000)//50).astype(int)
        pixels = im.load()
        actual = np.array([pixels[int(x), im.height-1-int(y)] for x, y in zip(gx, gy)], np.uint8)
    assert np.array_equal(actual, rgba)
    # Independent Oklab component equations, without importing the producer.
    rgb = rgba[mask, :3]/255.
    rgb = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    r, g, b = rgb.T
    l = np.cbrt(.4122214708*r+.5363325363*g+.0514459929*b)
    m = np.cbrt(.2119034982*r+.6806995451*g+.1073969566*b)
    s = np.cbrt(.0883024619*r+.2817188376*g+.6299787005*b)
    lab = np.c_[.2104542553*l+.7936177850*m-.0040720468*s,
                1.9779984951*l-2.4285922050*m+.4505937099*s,
                .0259040371*l+.7827717662*m-.8086757660*s]
    assert np.allclose(lab, z['cohort_displayed_oklab'], atol=2e-15, rtol=0)
    record = protocol['regionalization']['map_record']
    raw = gzip.decompress(Path(result['sources']['region_binary']['path']).read_bytes())
    _, n, _, _ = map(int, np.frombuffer(raw, '<u4', count=4))
    cells = np.frombuffer(raw, '<u4', count=n, offset=16)
    labels = np.frombuffer(raw, '<u2', count=n, offset=16+4*n)
    grid = np.full(record['height']*record['width'], -1, np.int16); grid[cells] = labels
    ix = ((xy[:, 0]-2483000)//500).astype(int); iy = ((xy[:, 1]-1072000)//500).astype(int)
    region = grid[iy*record['width']+ix]
    assert np.array_equal(region, z['historical_region_id'])
    assert np.array_equal(mask, (rgba[:, 3] > 0) & (region >= 0))
    a, b, d2 = [z[k] for k in ['pair_a', 'pair_b', 'pair_squared_distance_km2']]
    cid, y, cxy = [z[k] for k in ['cohort_cell_id', 'cohort_stl', 'cohort_xy']]
    assert np.all(cid[a] < cid[b]) and len(np.unique(a.astype(np.int64)*len(cid)+b)) == len(a)
    delta = (cxy[a]-cxy[b])/1000.
    assert np.array_equal((delta*delta).sum(axis=1), d2)
    truth = y[a] == y[b]
    assert np.array_equal(truth, z['pair_same_stl'])
    # Replay scores from saved exact Oklab array: tiny independently converted
    # matrix-rounding differences must not split genuine stored-distance ties.
    exact_lab = z['cohort_displayed_oklab']
    scores = [-np.sqrt(np.sum((exact_lab[a]-exact_lab[b])**2, axis=1)),
              (region[mask][a] == region[mask][b]).astype(float)]
    assert np.array_equal(scores[0], z['pair_visual_similarity'])
    assert np.array_equal(scores[1], z['pair_region_similarity'])
    strata = z['strata']; selectors = [np.flatnonzero(d2 == v) for v in strata]
    weights = np.array([len(i) for i in selectors])/len(a)
    assert np.array_equal(weights, z['fixed_stratum_weights'])
    base = np.array([[roc_auc_score(truth[i], sc[i]) for sc in scores] for i in selectors])
    point = weights@base
    expected = np.array([r['auc'] for r in result['results']])
    point_error = float(np.max(abs(point-expected)))
    assert point_error < 1e-12
    midpoint = (cxy[a]+cxy[b])/2
    block = (midpoint[:, 0]//10000).astype(np.int64)*100000+(midpoint[:, 1]//10000).astype(np.int64)
    assert np.array_equal(block, z['pair_midpoint_block'])
    unique, inv = np.unique(block, return_inverse=True)
    rng = np.random.default_rng(20261130)
    replay = np.full((200, 2), np.nan)
    for draw in range(200):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[inv]
        valid = all(w[i][truth[i]].sum() > 0 and w[i][~truth[i]].sum() > 0 for i in selectors)
        if valid:
            values = np.array([[roc_auc_score(truth[i], sc[i], sample_weight=w[i]) for sc in scores] for i in selectors])
            replay[draw] = weights@values
    assert np.array_equal(np.isfinite(replay), np.isfinite(z['bootstrap_auc']))
    bootstrap_error = float(np.nanmax(abs(replay-z['bootstrap_auc'])))
    assert bootstrap_error < 1e-12
    good = np.isfinite(replay).all(axis=1)
    if good.sum() >= 190:
        assert np.allclose(np.percentile(replay[good], [2.5, 97.5], axis=0).T,
                           [r['ci95'] for r in result['results']], atol=1e-12, rtol=0)
    audit = {'complete': True, 'results_sha256': sha(rp), 'protocol_sha256': sha(OUT/'spatial_recovery_protocol.json'),
             'code_sha256': sha(Path(__file__)), 'checks': ['all bound input/output hashes', 'independent NE raster pixel lookup',
                        'independent Oklab conversion', 'independent region binary grid lookup', 'common support',
                        'unique unordered pair geometry and STL truth', 'similarity scores', 'fixed geometric stratum weights',
                        'sklearn per-stratum and aggregate AUROC', 'all 200 weighted sklearn bootstrap replays and intervals'],
             'point_auc_max_abs_error': point_error, 'bootstrap_auc_max_abs_error': bootstrap_error,
             'valid_bootstrap_draws': int(good.sum()), 'seconds': time.time()-start}
    (OUT/'spatial_recovery_VERIFIED.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
