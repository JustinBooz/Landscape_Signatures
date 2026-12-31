"""Metadata-only national eligibility census and bounded Package A route probe.

Reads the accepted national catalog, identity sidecar, attachment indexes and
pedestrian graph through PackageAContexts. Never opens a score shard or vector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    from .package_a_contexts import PackageAContexts, STATUS
except ImportError:
    from package_a_contexts import PackageAContexts, STATUS


DEFAULT_OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
                      'national_network_conditioning_20261230/package_a_national_20261231/feasibility')
RADII = (100., 250., 500., 1000.)
SEED = 20261231


def parquet_cost(path: Path, columns: list[str]) -> dict:
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    compressed = 0
    uncompressed = 0
    for row_group in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(row_group)
        for name in columns:
            col = rg.column(names.index(name))
            compressed += col.total_compressed_size
            uncompressed += col.total_uncompressed_size
    return dict(file_bytes=path.stat().st_size, selected_compressed_column_bytes=compressed,
                selected_uncompressed_column_bytes=uncompressed,
                selected_columns=columns, row_groups=pf.metadata.num_row_groups)


def count_by(mask: np.ndarray, field: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(field[mask], return_counts=True)
    return {str(int(v)): int(n) for v, n in zip(values, counts)}


def census(c: PackageAContexts) -> dict:
    cat = c.catalog
    track = cat['capture_track']
    complete = cat['complete_four_supported']
    matched = c.attachments['public']['status'] == STATUS['matched']
    matched_strict = c.attachments['strict']['status'] == STATUS['matched']
    safe_identity = ~c.identity_has_protected_test & ~c.group_has_protected_test
    fit = track == 0
    track1 = track == 1
    primary = fit & complete & matched & c.donor_eligible
    legacy = track1 & complete & matched & safe_identity & cat['score_access']
    all_score_safe = cat['score_access'] & complete & matched & safe_identity
    stages = dict(
        all_panoramas=np.ones(len(c.ids), bool), score_access=cat['score_access'],
        complete_four=complete, public_matched=matched, strict_matched=matched_strict,
        safe_identity_and_group=safe_identity, donor_fit_eligible=c.donor_eligible,
        score_complete_public=cat['score_access'] & complete & matched,
        score_complete_public_safe=all_score_safe,
        primary_fit=primary, legacy_track1=legacy,
        primary_strict=primary & matched_strict,
        legacy_strict=legacy & matched_strict,
    )
    by_track = {}
    for t in (0, 1, 2, 3):
        m = track == t
        by_track[str(t)] = {name: int(np.count_nonzero(m & gate)) for name, gate in stages.items()}
    return dict(total=int(len(c.ids)), by_track=by_track,
                stages={name: int(np.count_nonzero(gate)) for name, gate in stages.items()},
                source_primary=count_by(primary, cat['source_code']),
                source_legacy_track1=count_by(legacy, cat['source_code']),
                source_complete_public_safe=count_by(all_score_safe, cat['source_code']),
                source_track_complete_public_safe={
                    str(t): count_by(all_score_safe & (track == t), cat['source_code'])
                    for t in (0, 1, 2, 3)},
                public_attachment_status=count_by(np.ones(len(c.ids), bool), c.attachments['public']['status']),
                strict_attachment_status=count_by(np.ones(len(c.ids), bool), c.attachments['strict']['status']))


def write_cohort(c: PackageAContexts, output: Path) -> dict:
    cat = c.catalog
    mask = (cat['score_access'] & cat['complete_four_supported'] &
            (c.attachments['public']['status'] == STATUS['matched']) &
            ~c.identity_has_protected_test & ~c.group_has_protected_test)
    rows = np.flatnonzero(mask).astype(np.int32)
    if len(rows) != 1_298_354 or np.any(cat['capture_track'][rows] == 3):
        raise ValueError('National all-track cohort unexpectedly differs from audited census')
    files = {}
    for name, array in (('eligible_anchor_rows.npy', rows),
                        ('eligible_anchor_ids.npy', c.ids[rows].astype(np.int64, copy=False))):
        path = output / name
        np.save(path, array, allow_pickle=False)
        files[name] = dict(path=str(path), bytes=path.stat().st_size,
                           sha256=hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
                           dtype=str(array.dtype), shape=list(array.shape))
    return dict(files=files, gate='score_access & complete_four_supported & public matched & '
                '~identity_has_protected_test & ~group_has_protected_test',
                catalog_row_order='ascending', catalog_path=str(c.root / 'catalog/catalog.parquet'),
                catalog_columns=['capture_id', 'capture_e', 'capture_n', 'source_code',
                                 'group_id', 'capture_track', 'year', 'season',
                                 'complete_four_supported', 'score_access'],
                identity_path=str(c.root / 'identity/national_identity.parquet'),
                identity_columns=['capture_id', 'identity_representative_capture_id',
                                  'donor_fit_eligible', 'identity_has_protected_test',
                                  'group_has_protected_test'],
                public_attachment_path=str(c.root / 'attachments/public.npy'),
                binding=c.binding)


def sample_rows(c: PackageAContexts, max_queries: int) -> np.ndarray:
    """Seeded source and 20 km geography balance; no score-dependent choice."""
    cat = c.catalog
    eligible = ((cat['capture_track'] == 0) & cat['complete_four_supported'] &
                (c.attachments['public']['status'] == STATUS['matched']) & c.donor_eligible)
    rng = np.random.default_rng(SEED)
    result = []
    per_source = max_queries // 4
    for source in (0, 1, 2, 3):
        rows = np.flatnonzero(eligible & (cat['source_code'] == source))
        coarse_x = np.floor(cat['capture_e'][rows] / 20000).astype(np.int32)
        coarse_y = np.floor(cat['capture_n'][rows] / 20000).astype(np.int32)
        keys = (coarse_x.astype(np.int64) << 32) ^ (coarse_y.astype(np.int64) & 0xffffffff)
        unique, inverse = np.unique(keys, return_inverse=True)
        cell_order = rng.permutation(len(unique))
        # One seeded random candidate per cell per pass; populated cells get
        # additional turns only after the occupied geography has been covered.
        pools = [rows[inverse == i] for i in range(len(unique))]
        for pool in pools:
            rng.shuffle(pool)
        offsets = np.zeros(len(unique), np.int32)
        chosen = 0
        while chosen < per_source:
            progress = False
            for i in cell_order:
                if offsets[i] < len(pools[i]):
                    result.append(int(pools[i][offsets[i]]))
                    offsets[i] += 1
                    chosen += 1
                    progress = True
                    if chosen == per_source:
                        break
            if not progress:
                break
    return np.asarray(result, np.int32)


def quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    a = np.asarray(values, np.float64)
    return dict(n=int(len(a)), median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                maximum=float(np.max(a)), mean=float(np.mean(a)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--max-queries', type=int, default=256)
    ap.add_argument('--max-route-seconds', type=float, default=900.)
    ap.add_argument('--census-only', action='store_true',
                    help='Refresh cohort receipts while retaining an existing timing probe; no graph routes')
    args = ap.parse_args()
    if not 1 <= args.max_queries <= 256:
        raise ValueError('max-queries must be 1..256')
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    c = PackageAContexts(modes=('public', 'strict'))
    load_seconds = time.monotonic() - start
    report = dict(seed=SEED, radii_m=RADII, max_queries=args.max_queries,
                  module='package_a_contexts.PackageAContexts',
                  metadata_load_seconds=load_seconds, census=census(c))
    catalog_path = c.root / 'catalog/catalog.parquet'
    identity_path = c.root / 'identity/national_identity.parquet'
    report['metadata_read_cost'] = dict(
        catalog=parquet_cost(catalog_path, c.CATALOG_COLUMNS),
        identity=parquet_cost(identity_path, c.IDENTITY_COLUMNS),
        identity_sha256_binding_full_file_bytes=identity_path.stat().st_size,
        catalog_sha256_binding_full_file_bytes=catalog_path.stat().st_size,
        note='Logical Parquet column sizes and full-file SHA reads; physical I/O, page faults, and cache hits are not metered.')
    report['cohort'] = write_cohort(c, args.output)
    if args.census_only:
        path = args.output / 'national_a_feasibility.json'
        prior = json.loads(path.read_text()) if path.exists() else {}
        prior.update(report)
        prior['census_only_refresh_seconds'] = time.monotonic() - start
        path.write_text(json.dumps(prior, indent=2, sort_keys=True) + '\n')
        print(json.dumps(dict(output=str(path), cohort_n=len(np.load(
            args.output / 'eligible_anchor_rows.npy', mmap_mode='r')),
            census_only=True), sort_keys=True))
        return
    rows = sample_rows(c, args.max_queries)
    report['sample'] = dict(n=int(len(rows)), source_codes=count_by(np.ones(len(rows), bool),
                                                                 c.catalog['source_code'][rows]),
                            occupied_20km_cells=int(len(np.unique(
                                np.stack((np.floor(c.catalog['capture_e'][rows] / 20000).astype(np.int32),
                                          np.floor(c.catalog['capture_n'][rows] / 20000).astype(np.int32)), axis=1), axis=0))))
    graph_start = time.monotonic()
    _ = c.graph
    report['graph_open_seconds'] = time.monotonic() - graph_start
    timings = []
    donor_counts = []
    group_counts = []
    records = []
    all_donors = []
    route_start = time.monotonic()
    for row in rows:
        if time.monotonic() - route_start >= args.max_route_seconds:
            break
        q_start = time.monotonic()
        route = c.route(int(c.ids[row]), radii=RADII, mode='public',
                        complete_four_only=True, exclude_same_group=True)
        seconds = time.monotonic() - q_start
        donors = route['donor_catalog_rows']
        groups = c.catalog['group_id'][donors]
        cumulative_groups = [int(len(np.unique(groups[route['donor_distance_m'] <= radius])))
                             for radius in RADII]
        timings.append(seconds)
        donor_counts.append(route['cumulative_counts'].tolist())
        group_counts.append(cumulative_groups)
        all_donors.append(donors)
        records.append(dict(capture_id=int(c.ids[row]), source_code=int(c.catalog['source_code'][row]),
                            capture_track=int(c.catalog['capture_track'][row]),
                            seconds=seconds, settled_nodes=int(route['settled_nodes']),
                            status=route['traversal_status'],
                            donors=route['cumulative_counts'].tolist(),
                            groups=cumulative_groups,
                            before_group_exclusion=route['cumulative_counts_before_group_exclusion'].tolist(),
                            same_group_excluded=route['same_group_candidate_counts'].tolist()))
    report['route_elapsed_seconds'] = time.monotonic() - route_start
    report['routes_completed'] = len(timings)
    report['route_timings_seconds'] = quantiles(timings)
    report['route_tail'] = sorted(records, key=lambda r: r['seconds'], reverse=True)[:12]
    report['route_counts'] = {
        str(int(radius)): dict(donors=quantiles([r[i] for r in donor_counts]),
                               groups=quantiles([r[i] for r in group_counts]),
                               supported_8_donors_2_groups=int(sum(
                                   r[i] >= 8 and g[i] >= 2 for r, g in zip(donor_counts, group_counts))))
        for i, radius in enumerate(RADII)}
    report['route_status_counts'] = {status: sum(r['status'] == status for r in records)
                                     for status in sorted(set(r['status'] for r in records))}
    report['sampled_donor_incidences_1000m'] = int(sum(r[-1] for r in donor_counts))
    report['sampled_unique_donor_ids_1000m'] = int(len(np.unique(np.concatenate(all_donors)))) if all_donors else 0
    report['peak_maxrss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['wall_seconds'] = time.monotonic() - start
    report['notes'] = [
        'No score payload or imagery was opened.',
        'All routes are outbound public pedestrian routes with exact projected positions; offsets are separate.',
        'Timing includes Python traversal, donor filtering, and group counts only; it excludes score gathering and energy distance.',
        'Sample balances source and 20 km occupied geography, not capture area or density; extrapolation is uncertain.',
    ]
    path = args.output / 'national_a_feasibility.json'
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(output=str(path), routes_completed=len(timings), wall_seconds=report['wall_seconds'],
                          route_timings_seconds=report['route_timings_seconds'],
                          census_primary=report['census']['stages']['primary_fit']), sort_keys=True))


if __name__ == '__main__':
    main()
