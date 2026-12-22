#!/usr/bin/env python3
"""Bounded independent HTTP checks against the actual frozen per-view evidence."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq

DATA = Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_index_20261019/verification_independent.json')


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8770')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    started = time.monotonic()
    timings = {}
    def get(path, expected=200, headers=None):
        stamp = time.monotonic()
        try:
            response = urlopen(Request(args.url + path, headers=headers or {}), timeout=120)
        except HTTPError as error:
            response = error
        status = response.status
        raw = response.read()
        timings[path] = round(time.monotonic() - stamp, 3)
        assert status == expected, (path, status, raw[:200])
        if response.headers.get('Content-Type', '').startswith('application/json'):
            return json.loads(raw)
        return raw

    metadata = pq.ParquetFile(DATA / 'metadata.parquet')
    row_starts = np.cumsum([0] + [metadata.metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)])
    gid_column = metadata.schema_arrow.names.index('global_index')
    limits = [(metadata.metadata.row_group(i).column(gid_column).statistics.min,
               metadata.metadata.row_group(i).column(gid_column).statistics.max)
              for i in range(metadata.num_row_groups)]
    # Only one compact global-ID row group is resident at a time. No score
    # archive is expanded or hashed by this verification process.
    cached_group, cached_gids = None, None
    def positional_row(gid):
        nonlocal cached_group, cached_gids
        group = next(i for i, (lo, hi) in enumerate(limits) if lo <= gid <= hi)
        if cached_group != group:
            cached_gids = metadata.read_row_group(group, columns=['global_index']).column(0).to_numpy()
            cached_group = group
        local = int(np.searchsorted(cached_gids, gid))
        assert local < len(cached_gids) and cached_gids[local] == gid
        return int(row_starts[group] + local)

    tiles = read(DATA / 'TILES.json')
    starts = np.array([t['start_row'] for t in tiles])
    def raw_score(gid):
        row = positional_row(gid)
        tile = tiles[int(np.searchsorted(starts, row, side='right') - 1)]
        arr = np.load(DATA / 'tiles' / f'{tile["tile"]:05d}.npy', mmap_mode='r')
        result = np.array(arr[row - tile['start_row']], dtype=np.float64)
        arr._mmap.close()
        return result

    summary = get('/api/summary')
    assert summary['population']['rows'] == 16031413
    assert summary['patterns'] == 6605
    assert summary['capabilities']['uploads'] is True
    assert summary['capabilities']['upload_compute'] == 'serialized CPU'
    assert summary['capabilities']['viewport_geography'] == 'recorded points and display aggregation'
    assert summary['capabilities']['attribution'] == 'on_demand_verified_cells'
    listing = get('/api/patterns?q=I0010')
    assert listing['total'] == 1 and listing['items'][0]['id'] == 'I0010'
    pattern = get('/api/pattern/I0010')
    committed = read(DATA / 'candidates/I0010.json')
    assert pattern['record'] == committed
    q = np.load(DATA / 'thresholds.npy')[1]
    nom = read(DATA / 'NOMINATIONS.json')['pairs']
    features = np.array([r['features'] for r in nom])
    by_id = {r['id']: i for i, r in enumerate(nom)}
    assert sum(b['matches'] for b in pattern['geography']) == committed['joint_count']

    checked_examples = []
    for role, truth in [('joint', [True, True]), ('a_only', [True, False]), ('b_only', [False, True])]:
        page = get(f'/api/examples/I0010?role={role}&limit=2')
        for image in page['items']:
            gid = image['global_index']
            values = raw_score(gid)
            passes = []
            for feature in committed['features']:
                a, pole = divmod(feature, 2)
                passes.append(bool(values[a] >= q[pole, a] if pole else values[a] <= q[pole, a]))
            assert passes == truth, (role, gid, passes)
            exact = pq.read_table(DATA / 'metadata.parquet', filters=[('global_index', '=', gid)],
                                  columns=['capture_id', 'group_id', 'usable_bits', 'n_usable'], use_threads=False).to_pydict()
            assert image['capture_id'] == exact['capture_id'][0]
            assert image['group_id'] == exact['group_id'][0]
            assert image['usable_bits_hex'] == f'{exact["usable_bits"][0]:016x}'
            assert image['n_usable'] == exact['n_usable'][0]
            checked_examples.append(dict(role=role, global_index=gid, passes=passes))

    image = get('/api/image/5674608')
    assert image['image']['usable_bits_hex'] == '3a0007f7f3830104'
    assert image['attribution']['status'] == 'on_demand'
    raw = raw_score(5674608)
    actual = {p['axis']: p['score'] for p in image['profile']}
    np.testing.assert_array_equal([actual[a] for a in range(2112)], raw)
    events = np.empty(4224, bool)
    events[0::2] = raw <= q[0]
    events[1::2] = raw >= q[1]
    expected_ids = {nom[i]['id'] for i in np.flatnonzero(events[features[:, 0]] & events[features[:, 1]])}
    assert {p['id'] for p in image['patterns']} == expected_ids

    attribution = get('/api/attribution/5674608?axis=0')
    assert attribution['status'] == 'available'
    assert attribution['global_index'] == 5674608 and attribution['axis'] == 0
    assert attribution['cache_hit'] is True, 'Verification should reuse the existing bounded probe'
    view = attribution['view']
    assert view['global_index'] == 5674608 and view['usable_bits_hex'] == '3a0007f7f3830104'
    assert view['n_usable'] == 25 and len(view['cell_values']) == 64
    support_bits = int(view['usable_bits_hex'], 16)
    supported = [(support_bits >> i) & 1 == 1 for i in range(64)]
    assert [v is not None for v in view['cell_values']] == supported
    cell_sum = sum(v for v in view['cell_values'] if v is not None)
    assert np.isclose(cell_sum + attribution['offset'], view['projection'], rtol=0, atol=1e-10)
    assert attribution['stored_score'] == view['stored_projection'] == raw[0]
    stored = np.float16(raw[0])
    half_ulp = max(abs(float(np.nextafter(stored, np.float16(-np.inf))) - float(stored)),
                   abs(float(np.nextafter(stored, np.float16(np.inf))) - float(stored))) / 2
    assert view['stored_float16_rounding_bound'] == half_ulp
    assert abs(view['projection'] - raw[0]) <= half_ulp + attribution['validation']['stored_numeric_slack']
    assert attribution['validation']['gpu_used'] is False
    assert 1 <= attribution['validation']['views_read'] <= 4
    assert attribution['provenance']['model'] == summary['model']

    photo_results = []
    for gid, identity in [(5674608, 'identical'), (11267023, 'equivalent_not_identical')]:
        photo = get(f'/api/photo/{gid}')
        assert photo['status'] == 'available' and photo['global_index'] == gid
        assert photo['identity_status'] == identity
        photo_bytes = get(photo['url'])
        assert hashlib.sha256(photo_bytes).hexdigest() == sha(DATA / 'photographs/images' / f'{gid}.jpg')
        photo_results.append(dict(global_index=gid, identity_status=identity, bytes=len(photo_bytes)))

    place = get('/api/place?blocks=0,1')
    block_counts = np.load(DATA / 'primary_block_counts.npy', mmap_mode='r')
    totals = {b['id']: b['views'] for b in summary['blocks']}
    assert place['views'] == totals[0] + totals[1]
    assert sum(s['views'] for s in place['sources']) == place['views']
    for record in place['patterns']:
        n = int(block_counts[by_id[record['id']], :2].sum())
        assert record['local_views'] == n
        assert record['local_rate'] == n / place['views']
    comparison = get('/api/compare?left=0&right=1')
    for difference in comparison['differences']:
        i = by_id[difference['id']]
        expected = float(block_counts[i, 0]) / totals[0] - float(block_counts[i, 1]) / totals[1]
        assert difference['difference'] == expected

    contrast = get('/api/contrast/I0010?left=0&right=1')
    local = pq.read_table(DATA / 'metadata.parquet', filters=[('block', 'in', [0, 1])],
                          columns=['global_index', 'block', 'stratum', 'family', 'n_views_capture'],
                          use_threads=False).to_pandas()
    positions = np.empty(len(local), np.int64)
    for group, (lo, hi) in enumerate(limits):
        selected = np.flatnonzero((local.global_index.to_numpy() >= lo) & (local.global_index.to_numpy() <= hi))
        if not len(selected):
            continue
        gids = metadata.read_row_group(group, columns=['global_index']).column(0).to_numpy()
        offsets = np.searchsorted(gids, local.global_index.to_numpy()[selected])
        np.testing.assert_array_equal(gids[offsets], local.global_index.to_numpy()[selected])
        positions[selected] = row_starts[group] + offsets
    is_member = np.empty(len(local), bool)
    for tile in tiles:
        selected = np.flatnonzero((positions >= tile['start_row']) & (positions < tile['start_row'] + tile['rows']))
        if not len(selected):
            continue
        offsets = positions[selected] - tile['start_row']
        bits = np.load(DATA / 'bits' / f'{tile["tile"]:05d}_t1.npy', mmap_mode='r')
        a, b = committed['features']
        joint_word = bits[a, offsets // 64] & bits[b, offsets // 64]
        is_member[selected] = ((joint_word >> (offsets % 64).astype(np.uint64)) & np.uint64(1)).astype(bool)
        bits._mmap.close()
    strata = []
    for block, side in [(0, 'left'), (1, 'right')]:
        chosen = local.block.to_numpy() == block
        matches = chosen & is_member
        assert int(matches.sum()) == int(block_counts[by_id['I0010'], block])
        weights = 1 / local.n_views_capture.to_numpy()
        assert np.isclose(contrast['capture_balanced'][side + '_rate'], weights[matches].sum() / weights[chosen].sum())
        counts = np.bincount(local.stratum.to_numpy()[chosen], minlength=20)
        matched = np.bincount(local.stratum.to_numpy()[matches], minlength=20)
        strata.append((counts, matched))
        assert np.isclose(contrast['raw'][side + '_rate'], matches.sum() / chosen.sum())
        for family, source in enumerate(contrast['sources']):
            assert source[side + '_n'] == np.count_nonzero(chosen & (local.family.to_numpy() == family))
            assert source[side + '_matches'] == np.count_nonzero(matches & (local.family.to_numpy() == family))
    (left_n, left_m), (right_n, right_m) = strata
    common = (left_n > 0) & (right_n > 0)
    pooled = left_n[common] + right_n[common]
    left_rate = np.average(left_m[common] / left_n[common], weights=pooled)
    right_rate = np.average(right_m[common] / right_n[common], weights=pooled)
    assert np.isclose(contrast['common_strata']['left_rate'], left_rate)
    assert np.isclose(contrast['common_strata']['right_rate'], right_rate)
    assert np.isclose(contrast['common_strata']['left_coverage'], left_n[common].sum() / left_n.sum())
    assert np.isclose(contrast['common_strata']['right_coverage'], right_n[common].sum() / right_n.sum())

    overlap = get('/api/overlap?left=I0010&right=I0013')
    four_features = nom[by_id['I0010']]['features'] + nom[by_id['I0013']]['features']
    intersection = 0
    for tile in tiles:
        bits = np.load(DATA / 'bits' / f'{tile["tile"]:05d}_t1.npy', mmap_mode='r')
        joint = np.bitwise_and.reduce(bits[four_features], axis=0)
        intersection += int(np.unpackbits(joint.view(np.uint8), bitorder='little')[:tile['rows']].sum())
        bits._mmap.close()
    union = nom[by_id['I0010']]['joint_count'] + nom[by_id['I0013']]['joint_count'] - intersection
    assert overlap['intersection'] == intersection and overlap['union'] == union
    assert overlap['jaccard'] == intersection / union

    exported = get('/api/export/image/5674608')
    assert exported['model'] == summary['model']
    assert exported['source_complete_sha256'] == sha(DATA / 'COMPLETE.json')
    rejected = [('/api/pattern/NOPE', 400), ('/api/examples/I0010?role=wrong', 400),
                ('/api/place?blocks=-1', 400), ('/api/compare?left=0&right=0', 400),
                ('/../../etc/passwd', 404), ('/seed-photos/../COMPLETE.json', 404),
                ('/photos/%2e%2e%2fCOMPLETE.json', 404), ('/service.py', 404)]
    rejected += [('/api/attribution/5674608?axis=-1', 400),
                 ('/api/attribution/5674608?axis=2112', 400),
                 ('/api/attribution/5674608?axis=0.5', 400)]
    # An excluded global ID must not be rounded to the nearest supported row.
    first_gids = metadata.read_row_group(0, columns=['global_index']).column(0).to_numpy()
    gap = int(first_gids[np.flatnonzero(np.diff(first_gids) > 1)[0]] + 1)
    rejected.append((f'/api/image/{gap}', 400))
    for path, status in rejected:
        get(path, expected=status)
    get('/api/summary', expected=403, headers={'Host': 'untrusted.example'})
    result = dict(complete=True, completed_utc=datetime.now(timezone.utc).isoformat(),
                  url=args.url, producer_sha256=sha(__file__),
                  service_sha256=sha(Path(__file__).parents[1] / 'service.py'),
                  source_complete_sha256=sha(DATA / 'COMPLETE.json'),
                  checked_examples=checked_examples, photograph_identity=photo_results,
                  per_view_profile_axes=2112, exact_image_pattern_memberships=len(expected_ids),
                  pattern_geography_total=True, place_counts_checked=6605,
                  comparison_denominators_checked=6605, invalid_requests_rejected=len(rejected) + 1,
                  contrast_photographs_checked=len(local), contrast_capture_and_stratum_weights=True,
                  exact_fourway_overlap=dict(left='I0010', right='I0013', intersection=intersection, union=union),
                  unsupported_global_index_rejected=gap, support_is_not_attribution=True,
                  selected_view_attribution=dict(global_index=5674608, axis=0, retained_cells=25,
                                                 cache_hit=True, exact_support_positions=True,
                                                 additive_sum_and_offset=True,
                                                 released_float16_agreement=True, gpu_used=False),
                  seconds=time.monotonic() - started, request_seconds=timings,
                  scope='Bounded consumer verification against frozen per-view scores and exact identity. No model fit, sparse decoding, archive recovery, or full raw-score reread.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
