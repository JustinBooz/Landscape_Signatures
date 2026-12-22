#!/usr/bin/env python3
"""Compare frozen expected-place distances on already selected observed pairs.

No pair is selected with expected-place distances. The existing geographic head
has output rank 8 and kernel length 2048 m, despite exporting 2112 coordinates.
This is a separate expected-place diagnostic, not a correction or calibration
of the primary observed profiles.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import time
import zipfile

import numpy as np
import pandas as pd

from audit_direct_recurrence_support_20261013 import correlation, distribution, read, sha, write

OUT = Path('/media/jubooz/DISK_4/direct_recurrence_20261013')
PREDICTED_PLAN = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/predicted/PLAN.json')
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')

# Exact previously reviewed pairs supplied by the photograph-review agent.
# These descriptions were supplied before reading their expected-place distances.
PHOTO_OBSERVATIONS = [
    (246945, 337949, 'strong', 'Low-rise homes, garages, hedges and road spacing.'),
    (860279, 1235415, 'strong', 'Open crop fields and paved farm routes.'),
    (1287468, 1338497, 'strong', 'Farm buildings, grass and open road corridor.'),
    (4247571, 2115320, 'strong appearance', 'Snowy ski slope and chairlift; seasonal appearance contributes.'),
    (4247571, 552969, 'strong appearance', 'Cross-family ski slope and lift.'),
    (6753923, 3621279, 'shared visible structure', 'Graffiti, concrete, ramps and underpasses.'),
    (6753923, 1187091, 'shared visible structure', 'Cross-family graffiti, concrete, ramps and underpasses.'),
    (6897442, 8624258, 'shared visible structure', 'Mountain-backed commercial streets, large pitched roofs and balconies.'),
    (6897442, 23410, 'shared visible structure', 'Cross-family mountain-backed commercial streets and building forms.'),
    (5499790, 9430595, 'weak', 'Mainly night road lighting; weak structural resemblance.'),
    (5499790, 678000, 'weak', 'Monochrome night church street differs from the query.'),
    (2367374, 4851627, 'poor structural match', 'Backlit roundabout with sculpture versus motorway embankments; mainly road/open sky.'),
    (2367374, 365426, 'poor structural match', 'Cross-family motorway counterpart differs from roundabout structure.'),
]


def stored_npy_mmap(path, member):
    """Memory-map an uncompressed NPY member using its ZIP and NPY headers."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        item = z.getinfo(member)
        if item.compress_type != zipfile.ZIP_STORED or item.flag_bits & 1:
            raise ValueError('Selective mapping requires an uncompressed, unencrypted ZIP member')
        header_offset, size = item.header_offset, item.file_size
    with path.open('rb') as f:
        f.seek(header_offset)
        h = f.read(30)
        if h[:4] != b'PK\x03\x04':
            raise ValueError('Bad ZIP local header')
        filename_len, extra_len = struct.unpack_from('<HH', h, 26)
        f.seek(filename_len + extra_len, 1)
        member_start = f.tell()
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f'Unsupported NPY header version {version}')
        offset = f.tell()
    if dtype.hasobject or offset + int(np.prod(shape)) * dtype.itemsize != member_start + size:
        raise ValueError('Unsafe or inconsistent NPY payload length')
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape,
                     order='F' if fortran else 'C')


def check_stat(path, identity):
    st = Path(path).stat()
    if st.st_size != identity['bytes'] or st.st_mtime_ns != identity['mtime_ns']:
        raise ValueError(f'Previously bound prediction input changed: {path}')


def recover_expected(ids, plan):
    ids = np.asarray(sorted(set(map(int, ids))), dtype=np.int64)
    b = plan['binding']
    import hashlib
    digest = hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if digest != plan['binding_sha256'] or b['mode'] != 'predicted' or b['axes'] != 2112:
        raise ValueError('Wrong or inconsistent expected-profile source binding')
    data = np.empty((len(ids), 2112), dtype=np.float32)
    filled = np.zeros(len(ids), bool)
    sources = []
    for shard_index, source in enumerate(b['shards']):
        target = np.flatnonzero(ids % 256 == shard_index)
        if not len(target):
            continue
        path = Path(source['prediction'])
        check_stat(path, source['prediction_identity'])
        sid = stored_npy_mmap(path, 'capture_id.npy')
        values = stored_npy_mmap(path, 'scores.npy')
        if sid.dtype != np.int64 or np.any(np.diff(sid) <= 0):
            raise ValueError('Prediction capture IDs are not ordered int64 IDs')
        if values.shape != (len(sid), 2112) or values.dtype != np.float16:
            raise ValueError('Wrong expected-profile matrix')
        with np.load(path) as z:
            if int(z['reference_cells']) != 64 or bool(z['reference_support_extrapolated']):
                raise ValueError('Expected intact supported reference changed')
        index = np.searchsorted(sid, ids[target])
        if np.any(index >= len(sid)) or not np.array_equal(sid[index], ids[target]):
            raise ValueError('An exact requested capture ID is absent')
        # Cross-check IDs against the independent observed-capture shard binding.
        check_stat(source['shard'], source['shard_identity'])
        if sha(source['shard']) != source['shard_sha256']:
            raise ValueError('Observed capture-ID binding changed')
        with np.load(source['shard']) as z:
            if not np.array_equal(z['capture_id'], sid):
                raise ValueError('Predicted and observed capture IDs disagree')
        data[target] = values[index].astype(np.float32)
        if not np.isfinite(data[target]).all():
            raise ValueError('A selected expected profile is nonfinite')
        filled[target] = True
        sources.append(dict(shard=shard_index, prediction=str(path),
            prior_verified_full_sha256=source['prediction_sha256'],
            identity=source['prediction_identity'], selected_capture_ids=ids[target].tolist(),
            selected_values_sha256=hashlib.sha256(data[target].tobytes()).hexdigest()))
    if not filled.all():
        raise ValueError('Expected-profile recovery is incomplete')
    return ids, data, sources


def summary(frame):
    return dict(n=len(frame), known_query_groups=int(frame.query_group.nunique()),
        native_distance=distribution(frame.native_distance),
        expected_place_distance_on_same_pairs=distribution(frame.expected_distance),
        ordering_agreement=correlation(frame.native_distance, frame.expected_distance),
        native_distance_vs_geographic_distance=correlation(frame.native_distance, frame.geographic_km),
        expected_distance_vs_geographic_distance=correlation(frame.expected_distance, frame.geographic_km),
        query_support_vs_expected_distance=correlation(frame.query_support, frame.expected_distance),
        query_norm_vs_expected_distance=correlation(frame.query_norm, frame.expected_distance))


def audit(out=OUT):
    out = Path(out)
    started = time.monotonic()
    receipt = read(out / 'RESULTS.json')
    if not receipt.get('complete') or sha(out / 'RESULTS.npz') != receipt['results_sha256']:
        raise ValueError('A complete, unchanged observed-pair selection is required')
    qb = read(out / 'QUERY_BINDING.json')
    if sha(out / 'queries.parquet') != qb['query_meta_sha256']:
        raise ValueError('Query metadata changed')
    q = pd.read_parquet(out / 'queries.parquet').set_index('capture_id')
    qs = pd.DataFrame(read(out / 'QUERY_SUPPORT.json')['captures']).set_index('capture_id')
    cs = pd.DataFrame(read(out / 'COUNTERPART_SUPPORT.json')['captures']).set_index('capture_id')
    sm = pd.read_parquet(out / 'selected_metadata.parquet').set_index('capture_id')
    with np.load(out / 'RESULTS.npz') as z:
        query_ids, candidate_ids = z['query_capture_id'], z['candidate_id']
        native, radii, variants = np.sqrt(z['distance_squared']), z['radii_m'] / 1000, z['variants'].tolist()
    if not np.array_equal(query_ids, q.index.to_numpy()):
        raise ValueError('Query order changed')
    plan = read(PREDICTED_PLAN)
    union = np.union1d(query_ids, candidate_ids[candidate_ids >= 0])
    ids, expected, sources = recover_expected(union, plan)
    lookup = {int(cid): i for i, cid in enumerate(ids)}
    rows, ordering = [], []
    for i, cid in enumerate(query_ids):
        qr, support = q.loc[cid], qs.loc[cid]
        unique_pairs = {}
        for vi, variant in enumerate(variants):
            for ri, radius in enumerate(radii):
                partner = int(candidate_ids[i, vi, ri])
                if partner < 0:
                    continue
                other = cs.loc[partner]
                diff = expected[lookup[int(cid)]].astype(np.float64) - expected[lookup[partner]]
                distance = float(np.linalg.norm(diff))
                geo = float(np.hypot(qr.capture_e - sm.loc[partner, 'capture_e'], qr.capture_n - sm.loc[partner, 'capture_n']) / 1000)
                row = dict(query_id=int(cid), counterpart_id=partner, variant=variant, radius_km=float(radius),
                    native_distance=float(native[i, vi, ri]), expected_distance=distance,
                    geographic_km=geo, query_random=bool(qr.query_random), query_gallery=bool(qr.query_gallery),
                    query_group=int(qr.group_id), query_source=support.source, query_family=support.source_family,
                    counterpart_source=other.source, counterpart_family=other.source_family,
                    query_views=int(support.n_supported_views), counterpart_views=int(other.n_supported_views),
                    query_support=float(support.supported_cell_fraction), counterpart_support=float(other.supported_cell_fraction),
                    query_norm=float(qr.profile_norm))
                rows.append(row)
                if partner in unique_pairs and abs(unique_pairs[partner]['native_distance'] - row['native_distance']) > 1e-12:
                    raise ValueError('Repeated selected pair has inconsistent native distance')
                unique_pairs[partner] = row
        pairs = list(unique_pairs.values())
        ordering.append(dict(query_id=int(cid), query_random=bool(qr.query_random), query_gallery=bool(qr.query_gallery),
            selected_counterparts=len(pairs), ordering_agreement=correlation(
                [r['native_distance'] for r in pairs], [r['expected_distance'] for r in pairs]),
            closest_native_among_selected=min(pairs, key=lambda r: r['native_distance'])['counterpart_id'],
            closest_expected_among_selected=min(pairs, key=lambda r: r['expected_distance'])['counterpart_id']))
    frame = pd.DataFrame(rows)
    primary = frame[frame.query_random & frame.variant.eq('all') & frame.radius_km.eq(50)]
    if len(primary) != 256:
        raise ValueError('The fixed random panel changed')
    photo = []
    for query, candidate, reading, description in PHOTO_OBSERVATIONS:
        found = frame[(frame.query_id == query) & (frame.counterpart_id == candidate) & frame.radius_km.eq(50)]
        if found.empty:
            raise ValueError(f'Previously reviewed exact pair was not selected: {query}, {candidate}')
        record = found.iloc[0].to_dict()
        record.update(photographic_reading=reading, photographic_observation=description)
        photo.append(record)
    final = read(RELEASE / 'production/final.json')['models'][plan['binding']['model']]
    head = final['two_component']['geographic']
    if head['extra']['ranks'] != [8] or head['extra']['lengths'] != [2048.]:
        raise ValueError('The expected-place head differs from the reviewed provenance')
    result = dict(schema='frozen-expected-place-on-observed-pairs-v1', complete=True,
        scope='Same fixed queries and already selected direct-observed counterparts. No new nearest-neighbor selection or national search.',
        expected_place_definition='p(s)=(R64 f(s)-scene_mean) @ scene_V; all 2112 exported coordinates of the frozen output-rank-8, 2048 m geographic head; intact reference everywhere.',
        random_native50=summary(primary),
        within_source={key: summary(group) for key, group in primary.groupby('query_source')},
        within_family={key: summary(group) for key, group in primary.groupby('query_family')},
        within_view_count_pair={f'{int(a)} query / {int(b)} counterpart': summary(group)
            for (a, b), group in primary.groupby(['query_views', 'counterpart_views'])},
        random_by_selection={variant: {str(float(r)): summary(g) for r, g in group.groupby('radius_km')}
            for variant, group in frame[frame.query_random].groupby('variant')},
        within_query_ordering=ordering,
        within_query_ordering_random_distribution=distribution([r['ordering_agreement']['rho']
            if r['ordering_agreement']['rho'] is not None else np.nan for r in ordering if r['query_random']]),
        closest_among_selected_agreement_random=sum(r['closest_native_among_selected'] == r['closest_expected_among_selected'] for r in ordering if r['query_random']),
        photographic_examples=photo,
        photographic_observation_provenance='Exact pair IDs and informal observations supplied by photograph-review agent before expected distances were read; not a blinded perceptual study or representative classification.',
        pairs=rows,
        provenance=dict(predicted_plan=dict(path=str(PREDICTED_PLAN), sha256=sha(PREDICTED_PLAN), binding_sha256=plan['binding_sha256']),
            full_predictions_rehashed_now=False,
            verification='Existing full SHA256 bindings and current size/mtime checked; exact IDs cross-checked against rehashed observed ID shards; selected values hashed. ZIP_STORED NPY headers parsed for selective memory maps.',
            source_shards=sources, head=head,
            observed_results=dict(path=str(out / 'RESULTS.npz'), sha256=sha(out / 'RESULTS.npz')),
            producer=dict(path=str(Path(__file__)), sha256=sha(__file__))),
        limitations=[
            'Expected-place distance measures similarity of learned geographic means, not complete photographic appearance or calibrated homogeneity.',
            'Output rank and kernel length restrict geography before this diagnostic; neither is newly chosen or claimed as a natural landscape dimension or spatial boundary.',
            'A small expected distance can arise from smoothed mixtures or similar predicted averages despite different photographs.',
            'Comparing intact expected profiles to masked observed profiles as prediction errors would require matched R_E footprints; no such errors are calculated here.',
            'Pairs were selected in observed space, so their expected-space ordering is conditional on this existing candidate selection.',
            'No uncertainty correction, norm normalization, threshold, exclusion or new fit was applied.'],
        seconds=time.monotonic() - started)
    write(out / 'EXPECTED_PLACE_PAIR_AUDIT.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    args = p.parse_args()
    result = audit(args.output)
    print(json.dumps(dict(output=str(args.output / 'EXPECTED_PLACE_PAIR_AUDIT.json'), seconds=result['seconds'],
        random_native50=result['random_native50']['ordering_agreement'],
        within_query_random=result['within_query_ordering_random_distribution'],
        closest_agreement=result['closest_among_selected_agreement_random'])))


if __name__ == '__main__':
    main()
