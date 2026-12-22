#!/usr/bin/env python3
"""Bounded independent verification of the local geographic-query consumer.

No encoder, GPU, model fit, corpus row scan, or bank-wide distance recomputation.
Read only the 262,144-row reference metadata and returned neighbours' profiles.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'scripts/landscape_index'
BANK = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/prepared')
CACHE = Path('/media/jubooz/EXTERNAL_2/landscape_index_20261019')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/production/axes') / MODEL / 'axes.npz'
SOURCES = ['google', 'mapillary', 'mapillary', 'apple', 'commons', 'flickr', 'mapillary', 'mapillary']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k != 'seconds'}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def verify(url, upload, output):
    started = time.monotonic()
    calls = []

    def get(path, expected=200):
        stamp = time.monotonic()
        try:
            response = urlopen(url + path, timeout=60)
        except HTTPError as error:
            response = error
        raw = response.read()
        calls.append(dict(path=path, status=response.status,
                          seconds=round(time.monotonic() - stamp, 4)))
        assert response.status == expected, (path, response.status, raw[:300])
        return json.loads(raw)

    source_files = ['geolocation.py', 'service.py', 'relationships.py', 'spatial.py',
                    'static/explore.js', 'static/explore.html', 'static/explore.css',
                    'static/geography.js', 'static/geography.css',
                    'tests/verify_geography_live.py']
    source_hashes = {name: sha(SOURCE / name) for name in source_files}
    reference = pq.read_table(BANK / 'reference.parquet',
                              columns=['capture_id', 'capture_e', 'capture_n', 'source_code'],
                              use_threads=False).to_pandas()
    assert len(reference) == 262144 and reference.capture_id.is_unique
    by_id = {int(cid): i for i, cid in enumerate(reference.capture_id)}
    raw = np.load(BANK / 'profiles.npy', mmap_mode='r')
    assert raw.shape == (262144, 2112)
    with np.load(AXES) as archive:
        rotation = np.asarray(archive['scene_V'], dtype=np.float64)
    assert rotation.shape == (2112, 2112)

    before = get(f'/api/uploads/{upload}')
    assert before['status'] == 'complete'
    query = np.asarray(before['result']['scores'], dtype='<f8')
    assert query.shape == (2112,) and np.isfinite(query).all()
    query_sha = hashlib.sha256(query.tobytes()).hexdigest()
    prediction_path = f'/api/geolocation/upload/{upload}'
    prediction = get(prediction_path)
    assert prediction['status'] == 'available'
    assert prediction['query_sha256'] == query_sha
    assert prediction['provenance']['model'] == MODEL
    assert prediction['calibration']['improvement_claimed'] is False
    accepted = prediction['sampling']['conditional_denominator']
    assert accepted == prediction['sampling']['accepted']
    assert accepted + prediction['sampling']['rejected'] == prediction['sampling']['draws']
    cells = prediction['raster']['items']
    assert prediction['raster']['cell_m'] == 1000
    assert sum(cell['draws'] for cell in cells) == accepted
    assert math.isclose(sum(cell['mass'] for cell in cells), 1., abs_tol=1e-12)
    assert all(cell['mass'] == cell['draws'] / accepted for cell in cells)
    regions = prediction['regions']
    assert len(regions) == 5
    assert math.isclose(sum(r['mass'] for r in regions) + prediction['other_region_mass'],
                        1., abs_tol=1e-12)
    for region in regions:
        e0, n0, e1, n1 = region['bbox']
        assert e1 - e0 == n1 - n0 == 25000
        matching = [c for c in cells if e0 <= c['e'] < e1 and n0 <= c['n'] < n1]
        assert sum(c['draws'] for c in matching) == region['draws']
        assert region['mass'] == region['draws'] / accepted
        assert math.isclose(sum(c['mass'] for c in matching), region['mass'], abs_tol=1e-12)
    repeated = get(prediction_path)
    assert without_timings(repeated) == without_timings(prediction)
    after = get(f'/api/uploads/{upload}')
    np.testing.assert_array_equal(after['result']['scores'], query)

    relationship_path = f'/api/relationships/upload/{upload}'
    national = get(relationship_path)
    assert national['status'] == 'available'
    assert national['geographic_scope']['reference_captures'] == len(reference)
    bbox = regions[0]['bbox']
    region_url = relationship_path + '?' + urlencode({'bbox': ','.join(map(str, bbox))})
    regional = get(region_url)
    assert regional['status'] == 'available'
    e, n = reference.capture_e.to_numpy(), reference.capture_n.to_numpy()
    eligible = ((e >= bbox[0]) & (e < bbox[2]) & (n >= bbox[1]) & (n < bbox[3]))
    source_counts = dict(Counter(SOURCES[int(code)] for code in reference.source_code.to_numpy()[eligible]))
    assert regional['geographic_scope']['reference_captures'] == int(eligible.sum())
    assert regional['geographic_scope']['source_counts'] == source_counts
    checked = {}
    max_distance_error = 0.
    common = 0
    for label in ('joint', 'content', 'configuration'):
        national_by_id = {row['capture_id']: row for row in national['neighbors'][label]}
        values = regional['neighbors'][label]
        assert [(row[f'{label}_distance'], row['capture_id']) for row in values] == sorted(
            (row[f'{label}_distance'], row['capture_id']) for row in values)
        for row in values:
            assert eligible[by_id[row['capture_id']]]
            if row['capture_id'] in national_by_id:
                common += 1
                for measure in ('joint', 'content', 'configuration'):
                    assert row[f'{measure}_distance'] == national_by_id[row['capture_id']][f'{measure}_distance']
        for row in national['neighbors'][label] + values:
            cid = row['capture_id']
            if cid not in checked:
                delta = np.asarray(raw[by_id[cid]], dtype=np.float64) - query
                # Independently recover both original blocks. The service gets
                # content by subtracting cached configuration distance instead.
                native = rotation @ delta
                checked[cid] = {
                    'joint': float(np.linalg.norm(delta)),
                    'content': float(np.linalg.norm(native[:2048])),
                    'configuration': float(np.linalg.norm(native[2048:])),
                }
            for measure, expected in checked[cid].items():
                actual = row[f'{measure}_distance']
                max_distance_error = max(max_distance_error, abs(actual - expected))
                assert math.isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-8), (cid, measure, actual, expected)

    # A very small box around a known national neighbour guarantees a shared
    # result even when all top-five predicted tiles differ from visual matches.
    anchor = national['neighbors']['joint'][0]
    anchor_box = [anchor['e'] - .5, anchor['n'] - .5, anchor['e'] + .5, anchor['n'] + .5]
    anchor_result = get(relationship_path + '?' + urlencode({'bbox': ','.join(map(str, anchor_box))}))
    assert anchor_result['status'] == 'available'
    anchored = next(row for row in anchor_result['neighbors']['joint']
                    if row['capture_id'] == anchor['capture_id'])
    for measure in ('joint', 'content', 'configuration'):
        assert anchored[f'{measure}_distance'] == anchor[f'{measure}_distance']
    common += 1

    empty_box = [2400000., 1000000., 2400001., 1000001.]
    assert not np.any((e >= empty_box[0]) & (e < empty_box[2]) &
                     (n >= empty_box[1]) & (n < empty_box[3]))
    empty = get(relationship_path + '?' + urlencode({'bbox': ','.join(map(str, empty_box))}))
    assert empty['status'] == 'available'
    assert empty['geographic_scope']['reference_captures'] == 0
    assert empty['geographic_scope']['source_counts'] == {}
    assert all(group == [] for group in empty['neighbors'].values())
    for invalid in ('0,0,0,1', '0,0,nan,1', '0,1,2'):
        get(relationship_path + '?' + urlencode({'bbox': invalid}), expected=400)

    maps = []
    for pattern, matches in [('', 16031413), ('I0010', 471360)]:
        result = get('/api/map?' + urlencode({
            'bbox': '2400000,1000000,2900000,1400000', 'pixels': 1000, 'pattern': pattern}))
        assert result['mode'] == 'cells' and result['cell_m'] == 2000
        assert result['totals'] == {'views': 16031413, 'matches': matches}
        assert sum(row['views'] for row in result['items']) == 16031413
        assert sum(row['matches'] for row in result['items']) == matches
        assert len(result['items']) <= 257 ** 2
        assert all(sum(row['source_counts']) == row['views'] for row in result['items'])
        maps.append(dict(pattern=pattern or None, cell_m=result['cell_m'],
                         cells=len(result['items']), totals=result['totals']))
    raw._mmap.close()
    unchanged = {name: sha(SOURCE / name) == digest for name, digest in source_hashes.items()}
    receipt = dict(
        complete=True, verified_utc=datetime.now(timezone.utc).isoformat(),
        upload_id=upload, query_sha256=query_sha, model=MODEL,
        prediction=dict(
            accepted_draws=accepted, total_draws=prediction['sampling']['draws'],
            raster_cells=len(cells), raster_mass=sum(c['mass'] for c in cells),
            top_five_mass=sum(r['mass'] for r in regions),
            other_region_mass=prediction['other_region_mass'],
            regions=[dict(label=r['label'], bbox=r['bbox'], mass=r['mass']) for r in regions],
            repeat_identical_except_timing=True, query_scores_unchanged=True,
            geographic_binding=prediction['provenance']['binding_sha256']),
        regional_relationships=dict(bbox=bbox, eligible=int(eligible.sum()),
            source_counts=source_counts, checked_raw_profiles=len(checked),
            common_national_regional_entries=common, max_absolute_distance_error=max_distance_error,
            forced_overlap_control=dict(bbox=anchor_box, capture_id=anchor['capture_id'],
                                        all_three_distances_unchanged=True),
            empty_area_preserved=True, invalid_bounds_rejected=True),
        maps=maps, reference_sha256=sha(BANK / 'reference.parquet'), axes_sha256=sha(AXES),
        source_sha256=source_hashes, source_unchanged_during_verification=unchanged,
        gpu_used=False, encoding_performed=False,
        verifier_corpus_row_scan=False,
        server_map_check='Two existing map requests aggregate the already loaded national metadata.',
        calls=calls, seconds=time.monotonic() - started,
        scope='Consumer numerical consistency only; no location-accuracy or landscape-meaning validation.')
    assert all(unchanged.values()), 'Source changed during live verification; rerun after edits settle.'
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + '.tmp')
    with tmp.open('w') as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    tmp.replace(output)
    print(json.dumps(dict(receipt=str(output), prediction=receipt['prediction'],
                          relationships=receipt['regional_relationships'], maps=maps,
                          seconds=receipt['seconds']), indent=2))
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8770')
    parser.add_argument('--upload', default='5367afaecbc24c749982e610f8fcd145')
    parser.add_argument('--out', type=Path, default=CACHE / 'GEOGRAPHY_VERIFICATION_20261020.json')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        verify(args.url, args.upload, args.out)
