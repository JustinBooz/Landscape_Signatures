#!/usr/bin/env python3
"""Apply the existing s20 concordance statistics to the two requested maps.

This adapter changes the input unit to equally weighted, supported map locations.
It imports the registered continuous statistic rather than defining a new one.
The comparison uses matching observed/shuffled 10 km majority-label mosaics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from shapely.geometry import shape
from shapely import intersects_xy
from sklearn.metrics import adjusted_mutual_info_score

ROOT = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/Data_2/map_exports_20261130')
OUT = BASE / 'stl_concordance'
ATLAS = ROOT / 'v2_data/cloudflare_main_v2_20261008/atlas'
MAPS = ATLAS / 'region_explorer'
COHORT = BASE / 'quantitative_analysis/current_region_stl_predictions.npz'
STL = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence/stl_types'
DISPLAY = BASE / 'visual_character/switzerland_visual_character_transparent.png'
BOUNDARY = ROOT / 'webapp_v2/swiss_boundary_2056.json'
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
SOURCE_CODE = ROOT / 'graph_pipeline/s20_stl_concordance.py'
sys.path.insert(0, str(ROOT / 'graph_pipeline'))
from s20_stl_concordance import cell_index, cell_majority, group_sums, eta2_curve


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source(path):
    return dict(path=str(path), sha256=sha(path), bytes=Path(path).stat().st_size)


def save(path, obj, exclusive=False):
    with path.open('x' if exclusive else 'w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def record():
    rec = next(r for r in json.loads((MAPS / 'index.json').read_text())['maps']
               if r['id'] == 'national/adaptive_00030')
    assert rec['model'] == MODEL and rec['delivery_verified']
    return rec


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = record()
    protocol = dict(
        schema='existing-s20-two-map-concordance-v1',
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        status='fixed before computing the current-map concordance outcomes',
        model=MODEL,
        maps=['National Atlas visual character', 'National adaptive30 / K200'],
        sources={
            'established_instrument': source(SOURCE_CODE),
            'established_registration': source(ROOT / 'config/ws1_preregistration.yaml'),
            'historical_claim': source(ROOT / 'graph_pipeline/outputs/stl_concordance_report.json'),
            'cohort': source(COHORT), 'stl_membership': source(STL / 'membership.npz'),
            'stl_tests': source(STL / 'tests.json'),
            'display': source(DISPLAY), 'swiss_boundary': source(BOUNDARY),
            'region': source(MAPS / rec['file']), 'region_record': rec,
            'adapter': source(Path(__file__)),
        },
        unit='One equally weighted centre of an existing 1 km evaluation cell; original admission was at least 20 image rows and STL coverage. No image-density weighting.',
        support='Use the intersection of Swiss-covered centre coordinates, alpha-positive pixels in the new Swiss-masked character export, and valid adaptive30/K200 region IDs. Report every exclusion. No nearest-supported-pixel search.',
        lookup='EPSG:2056, north-up character raster at native 50 m. Centres on grid edges use the northeast half-open cell, consistently with the original STL and 500 m region lookups.',
        character_statistic='Existing s20 C2 pooled eta-squared: between-class / total sum of squares over all 3 actual uncomposited Oklab colour coordinates. No channel standardization, refitting or colour quantization into classes.',
        region_statistic='Existing s20 C1 adjusted mutual information (sklearn default arithmetic entropy normalization) between saved K200 region IDs and STL labels. Region colours are not used.',
        direct_reference='Compute the two observed statistics against the original exact per-centre STL labels as descriptive spatial concordance, separately from the null comparison.',
        spatial_reference=dict(
            kind='s20 cell_mosaic_permutation', cell_m=10000,
            majority='Most frequent STL class among admitted 1 km centres in each populated 10 km cell. Lowest lexical category index breaks ties, as in s20.',
            observed='Use the unpermuted 10 km majority-label mosaic.',
            shuffled='Assign each populated 10 km cell another cell\'s majority label under a random permutation. Preserve map values and admitted locations exactly.',
            draws=200, seed=42,
            sharing='Identical 200 permutations for both maps. Existing geometry count of 200 is also used for AMI to avoid different Monte Carlo references; no sequential stopping.',
            plotted='Observed mosaic statistic divided by its shuffled 95th percentile, matching the old website denominator. The reference 1 is the null 95th percentile, not mean chance.',
        ),
        changes_from_historical=['Current map locations replace historical image clusters/embeddings.',
            'The continuous statistic uses the actual three-coordinate visual display, not all 2112 model axes.',
            'The observed numerator uses the same block-majority reference as the shuffled denominator. The old website mixed exact-label observed AMI with the majority-mosaic null.',
            'AMI uses 200 shared draws instead of the older 50; fixed before outcomes.'],
        limits=['The null comparison tests coarse 10 km STL organization; it is not exact polygon recovery or a percentage of correctly classified places.',
            'Not all original STL types necessarily remain after block-majority aggregation; report retained categories and agreement with exact labels.',
            'The two underlying statistics differ. Their ratios are evidence relative to their own spatial references, not a ranking of map quality.',
            'The displayed WebP colours are lossy and clipped to display gamut. They do not represent every direction of the trained model.',
            'Conditional comparison of fixed maps on observed support, not independent new-geography prediction or human/perceptual validation.',
            'Mosaic permutations preserve 10 km block granularity, not full polygon geometry, adjacency, within-block diversity or equal area-weighted prevalence when blocks have unequal support.',
            'The earlier 3–4× claim belongs to v1 and is not a target or acceptance threshold for these results.'],
    )
    save(OUT / 'protocol.json', protocol, exclusive=True)
    print(json.dumps({'protocol': str(OUT / 'protocol.json')}), flush=True)


def eta(x, y):
    """Existing s20 C2 at the full supplied coordinate rank."""
    classes, lab = np.unique(y, return_inverse=True)
    x = np.asarray(x, np.float64)
    ans, _, _ = eta2_curve(np.bincount(lab), group_sums(lab, len(classes), x),
                          x.sum(0), (x*x).sum(0), len(x), [x.shape[1]])
    return ans[x.shape[1]]


def oklab(rgb):
    s = np.asarray(rgb, np.float64) / 255
    linear = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4)
    m1 = np.array([[.4122214708, .5363325363, .0514459929],
                   [.2119034982, .6806995451, .1073969566],
                   [.0883024619, .2817188376, .6299787005]])
    m2 = np.array([[.2104542553, .7936177850, -.0040720468],
                   [1.9779984951, -2.4285922050, .4505937099],
                   [.0259040371, .7827717662, -.8086757660]])
    return np.cbrt(linear @ m1.T) @ m2.T


def inputs(rec):
    with np.load(COHORT) as z:
        xy = z['historical_xy']; stl = z['historical_stl']; cid = z['historical_cell_id']
        original_counts = z['historical_image_count']
    tests = json.loads((STL / 'tests.json').read_text())
    categories = tests['categories']
    assert len(xy) == 23991 and original_counts.sum() == 14324246
    with np.load(STL / 'membership.npz', allow_pickle=True) as z:
        bits = z['cell_bits'][cid]
        assert list(z['categories']) == categories
    check = ((bits[:, None] >> np.arange(len(categories), dtype=np.uint64)) & 1)
    assert np.all(check.sum(1) == 1) and np.array_equal(check.argmax(1), stl)
    assert np.array_equal(np.bincount(stl), tests['category_cells'])
    image = Image.open(DISPLAY).convert('RGBA')
    assert image.size == (7020, 4560)
    col = np.floor((xy[:, 0] - 2483000) / 50).astype(int)
    row = 4559 - np.floor((xy[:, 1] - 1072000) / 50).astype(int)
    px = image.load()
    rgba = np.asarray([px[int(c), int(r)] for c, r in zip(col, row)], np.uint8)
    swiss = intersects_xy(shape(json.loads(BOUNDARY.read_text())['geometry']), xy[:, 0], xy[:, 1])
    raw = gzip.decompress((MAPS / rec['file']).read_bytes())
    magic, n, cuts, maximum = np.frombuffer(raw, '<u4', count=4)
    assert (magic, n, cuts, maximum) == (0x31584552, rec['cells'], 199, 200)
    assert rec['bounds'] == [2483000., 1072000., 2834000., 1300000.]
    assert (rec['width'], rec['height'], rec['analysis_spacing_m']) == (702, 456, 500.)
    cells = np.frombuffer(raw, '<u4', count=n, offset=16)
    fine = np.frombuffer(raw, '<u2', count=n, offset=16 + 4*int(n))
    mapping = np.frombuffer(raw, '<u2', count=199*200, offset=16 + 6*int(n)).reshape(199, 200)
    assert np.array_equal(mapping[-1], np.arange(200))
    key = np.floor((xy[:, 1] - 1072000)/500).astype(int)*702 + np.floor((xy[:, 0] - 2483000)/500).astype(int)
    pos = np.searchsorted(cells, key)
    valid = (pos < n) & (cells[np.minimum(pos, n-1)] == key)
    region = np.full(len(xy), -1, np.int16)
    region[valid] = fine[pos[valid]]
    support = swiss & (rgba[:, 3] > 0) & valid
    return xy, stl, cid, rgba, region, swiss, support, categories


def battery():
    y = np.repeat(np.arange(4), 10)
    x = np.c_[y, y*2, y*3].astype(float)
    assert np.isclose(eta(x, y), 1)
    assert np.isclose(eta(np.tile(np.arange(10), 4)[:, None], y), 0)
    assert np.isclose(eta(x, y), eta(x*7 + 13, y))
    assert np.isclose(adjusted_mutual_info_score(y, 3-y), 1)
    ci, nc = cell_index(np.array([100., 9999., 10000., 19999.]), np.ones(4), 10000)
    assert np.array_equal(ci, [0, 0, 1, 1]) and nc == 2
    assert np.array_equal(cell_majority(np.array([1, 0, 2, 2]), ci, nc, 3), [0, 2])
    assert np.allclose(oklab([[0, 0, 0], [255, 255, 255]])[:, 0], [0, 1])
    save(OUT / 'battery.json', dict(passed=True, tests=7, code=source(Path(__file__)),
                                  instrument=source(SOURCE_CODE)))
    print('Known-answer checks passed.', flush=True)


def run():
    assert not (OUT / 'results.json').exists(), 'Preserve completed output; verify it instead of overwriting.'
    p = json.loads((OUT / 'protocol.json').read_text())
    assert json.loads((OUT / 'battery.json').read_text())['passed']
    for name, src in p['sources'].items():
        if name != 'region_record':
            assert sha(src['path']) == src['sha256'], name
    xy0, y0, cid0, rgba0, r0, swiss, support, categories = inputs(p['sources']['region_record'])
    xy, y, r = xy0[support], y0[support], r0[support]
    x = oklab(rgba0[support, :3])
    ci, nc = cell_index(xy[:, 0], xy[:, 1], 10000)
    majority = cell_majority(y, ci, nc, len(categories))
    modal = majority[ci]
    rng = np.random.default_rng(42)
    permutations = np.stack([rng.permutation(nc) for _ in range(200)])
    null = np.empty((200, 2))
    for k, perm in enumerate(permutations):
        yy = majority[perm][ci]
        null[k] = [eta(x, yy), adjusted_mutual_info_score(r, yy)]
    direct = [eta(x, y), adjusted_mutual_info_score(r, y)]
    observed = [eta(x, modal), adjusted_mutual_info_score(r, modal)]
    results = []
    for j, name in enumerate(['visual_character', 'regionalization']):
        q95 = float(np.quantile(null[:, j], .95))
        assert q95 > 0
        results.append(dict(map=name, statistic=['eta_squared', 'adjusted_mutual_information'][j],
            exact_stl_observed=float(direct[j]), mosaic_observed=float(observed[j]),
            null_mean=float(null[:, j].mean()), null_q95=q95,
            ratio_to_null_q95=float(observed[j]/q95),
            exceedances=int(np.count_nonzero(null[:, j] >= observed[j])), draws=200))
    arrays = OUT / 'arrays.npz'
    np.savez_compressed(arrays, original_xy=xy0, original_stl=y0, original_cell_id=cid0,
        original_rgba=rgba0, original_region=r0, centre_in_switzerland=swiss,
        common_support=support, xy=xy, stl=y, region=r, oklab=x,
        block_index=ci, block_majority=majority, mosaic_labels=modal,
        permutations=permutations, null_statistics=null, categories=np.asarray(categories))
    counts = dict(original_cells=len(y0), common_cells=len(y), excluded=int((~support).sum()),
        swiss_centres=int(swiss.sum()), masked_character_supported=int((rgba0[:, 3]>0).sum()),
        region_supported=int((r0 >= 0).sum()), blocks_10km=nc,
        exact_categories=int(len(np.unique(y))), mosaic_categories=int(len(np.unique(modal))),
        mosaic_exact_agreement=float(np.mean(modal == y)),
        exact_category_counts=dict(zip(categories, np.bincount(y, minlength=len(categories)).tolist())),
        mosaic_category_counts=dict(zip(categories, np.bincount(modal, minlength=len(categories)).tolist())),
        supported_regions=int(len(np.unique(r))))
    save(OUT / 'results.json', dict(complete=True, created_utc=datetime.now(timezone.utc).isoformat(),
        model=MODEL, protocol=source(OUT / 'protocol.json'), battery=source(OUT / 'battery.json'),
        code=source(Path(__file__)), arrays=source(arrays), counts=counts, results=results,
        plotted_reference='Matched observed 10 km STL mosaic / 95th percentile of 200 misplaced mosaics',
        historical_comparison='Older website reported 3–4× for v1 image clusters using unmatched exact/mosaic labels. Those values were not transplanted or used to tune this update.'))
    print(json.dumps({'counts': counts, 'results': results}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'battery', 'run'])
    {'freeze': freeze, 'battery': battery, 'run': run}[parser.parse_args().action]()
