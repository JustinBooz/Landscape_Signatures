"""G1 metadata-only panorama/network support census.

Reads the retained national catalog and attachment metadata in row order. It never
opens scores, embeddings, imagery, or graph edge payloads. LV95 5 km cells are a
reporting and sampling grid, not a model scale or a landscape boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow.parquet as pq


DEFAULT_ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230')
DEFAULT_OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/pedestrian_graph_model_20270101/g1')
COLS = ['capture_id', 'capture_e', 'capture_n', 'group_id', 'capture_track',
        'source_code', 'year', 'n_canonical_views', 'n_supported_views',
        'complete_four_supported', 'score_access', 'fit_context_access',
        'development_only', 'population']
STATUS_NAMES = ('unprocessed', 'matched', 'ambiguous', 'unmatched', 'prohibited',
                'unknown', 'vertical_ambiguous')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def counts(values) -> dict[str, int]:
    keys, n = np.unique(values, return_counts=True)
    return {str(k): int(v) for k, v in zip(keys, n)}


def unique_groups(group, mask) -> int:
    return int(np.unique(group[mask]).size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.monotonic()
    root, out = args.root, args.out
    named = [root / 'catalog/manifest.json', root / 'catalog/catalog.parquet',
             root / 'attachments/public.json', root / 'attachments/strict.json',
             root / 'attachments/public.npy', root / 'attachments/strict.npy',
             root / 'graph/manifest.json']
    sizes = {str(p): p.stat().st_size for p in named}
    if sum(sizes[str(p)] for p in named if p.suffix == '.json') > 128 * 1024:
        raise RuntimeError('JSON manifest/header cap exceeded')
    catalog_manifest, public_manifest, strict_manifest, graph_manifest = [
        json.loads(p.read_text()) for p in (named[0], named[2], named[3], named[6])]
    if any(m['status'] != 'complete' for m in (public_manifest, strict_manifest, graph_manifest)):
        raise RuntimeError('Input generation incomplete')
    if public_manifest['binding'] != strict_manifest['binding']:
        raise RuntimeError('Attachment bindings differ')
    binding = public_manifest['binding']
    if binding['catalog_manifest_sha256'] != sha256(named[0]) or binding['graph_manifest_sha256'] != sha256(named[6]):
        raise RuntimeError('Manifest SHA binding differs')
    if binding['crs'] != 'EPSG:2056' or binding['max_offset_m'] != 10.0:
        raise RuntimeError('Unexpected projection or attachment rule')
    if binding['status_codes'] != {name: i for i, name in enumerate(STATUS_NAMES)}:
        raise RuntimeError('Attachment status mapping differs')
    pf = pq.ParquetFile(named[1])
    if not set(COLS).issubset(pf.schema_arrow.names):
        raise RuntimeError('Required catalog columns missing')
    if pf.metadata.num_rows != binding['catalog_rows']:
        raise RuntimeError('Catalog row count differs')
    # For file-level conservative accounting, charge the full compressed parquet
    # file even though Arrow projects only named columns. Memory-mapped attachment
    # fields are charged at their full NPY file lengths, not just touched pages.
    logical_payload_upper_bound = sizes[str(named[1])] + sizes[str(named[4])] + sizes[str(named[5])]
    if logical_payload_upper_bound > 1_000_000_000:
        raise RuntimeError('Metadata payload forecast exceeds 1 GB')
    data = {k: pf.read(columns=[k])[k].to_numpy(zero_copy_only=False) for k in COLS}
    n = len(data['capture_id'])
    pub = np.load(named[4], mmap_mode='r')
    strict = np.load(named[5], mmap_mode='r')
    if len(pub) != n or len(strict) != n:
        raise RuntimeError('Attachment row count differs')
    if np.unique(data['capture_id']).size != n:
        raise RuntimeError('Duplicate capture IDs')
    track = data['capture_track']
    if set(np.unique(track)) != {0, 1, 2, 3}:
        raise RuntimeError('Unexpected original track codes')
    if not np.array_equal(data['score_access'], track != 3) or not np.array_equal(data['fit_context_access'], track == 0):
        raise RuntimeError('Original score/fit access does not match track')
    if not np.all(np.isfinite(data['capture_e']) & np.isfinite(data['capture_n'])):
        raise RuntimeError('Nonfinite coordinates')
    if not np.all(data['n_supported_views'] <= data['n_canonical_views']):
        raise RuntimeError('Supported view count exceeds canonical count')
    complete = data['complete_four_supported'].astype(bool)
    if not np.array_equal(complete, (data['n_canonical_views'] == 4) & (data['n_supported_views'] == 4)):
        raise RuntimeError('Complete panorama flag differs from view counts')
    matched_pub = pub['status'] == 1
    matched_strict = strict['status'] == 1
    # A stricter access policy can resolve an ambiguous public snap by removing
    # competing ways, so attachment sets need not be nested.
    for mode, a, manifest in (('public', pub, public_manifest), ('strict', strict, strict_manifest)):
        actual_status = {str(code): int(np.sum(a['status'] == code)) for code in range(len(STATUS_NAMES))}
        if actual_status != {str(manifest['binding']['status_codes'][k]): int(v) for k, v in manifest['counts'].items()}:
            raise RuntimeError(f'{mode} status counts differ from manifest')
        m = a['status'] == 1
        if np.any(a['edge_index'][m] < 0) or np.any(a['edge_index'][m] >= graph_manifest['segments']):
            raise RuntimeError(f'{mode} matched edge index invalid')
        if np.any(~np.isfinite(a['offset_m'][m])) or np.any(a['offset_m'][m] > 10.0 + 1e-8):
            raise RuntimeError(f'{mode} matched offset invalid')
    # Dependence groups may span captures and tracks; record intersections without
    # reassigning the original roles or opening protected outcomes.
    groups = data['group_id']
    group_sets = {str(k): np.unique(groups[track == k]) for k in range(4)}
    group_overlap = {f'{i}-{j}': int(np.intersect1d(group_sets[str(i)], group_sets[str(j)]).size)
                     for i in range(4) for j in range(i + 1, 4)}
    roles = {}
    for k in range(4):
        mask = track == k
        roles[str(k)] = dict(captures=int(mask.sum()), groups=int(group_sets[str(k)].size),
                             complete_four=int(np.sum(mask & complete)),
                             public_matched=int(np.sum(mask & matched_pub)),
                             strict_matched=int(np.sum(mask & matched_strict)),
                             public_complete=int(np.sum(mask & matched_pub & complete)),
                             strict_complete=int(np.sum(mask & matched_strict & complete)),
                             source_counts=counts(data['source_code'][mask]),
                             year_counts=counts(data['year'][mask]))
    # Cell coordinates are absolute LV95 5 km bins. Tabulation only; model scale
    # and graph distance are deliberately absent from this support census.
    ce = np.floor(data['capture_e'] / 5000).astype(np.int32)
    cn = np.floor(data['capture_n'] / 5000).astype(np.int32)
    cell_key = (ce.astype(np.int64) << 32) | cn.astype(np.uint32).astype(np.int64)
    fit = track == 0
    eligible = fit & matched_pub & complete
    cells, inv = np.unique(cell_key, return_inverse=True)
    fit_by = np.bincount(inv, weights=fit, minlength=len(cells)).astype(np.int64)
    eligible_by = np.bincount(inv, weights=eligible, minlength=len(cells)).astype(np.int64)
    strict_by = np.bincount(inv, weights=eligible & matched_strict, minlength=len(cells)).astype(np.int64)
    nonfit_by = np.bincount(inv, weights=(track == 1) & matched_pub & complete, minlength=len(cells)).astype(np.int64)
    second_by = np.bincount(inv, weights=(track == 2) & matched_pub & complete, minlength=len(cells)).astype(np.int64)
    test_by = np.bincount(inv, weights=(track == 3) & matched_pub & complete, minlength=len(cells)).astype(np.int64)
    # Distinct dependence groups and source codes in eligible fit observations.
    eligible_idx = np.flatnonzero(eligible)
    pair = np.unique(np.stack([inv[eligible_idx], groups[eligible_idx]], axis=1), axis=0)
    groups_by = np.bincount(pair[:, 0].astype(np.int64), minlength=len(cells))
    pair_source = np.unique(np.stack([inv[eligible_idx], data['source_code'][eligible_idx]], axis=1), axis=0)
    sources_by = np.bincount(pair_source[:, 0].astype(np.int64), minlength=len(cells))
    # Rank by metadata support, then keep distant cells so one dense city cannot
    # consume the whole provisional multi-territory pool. A second tier represents
    # less dense but still independently grouped support.
    x = (cells >> 32).astype(np.int32)
    y = (cells & 0xffffffff).astype(np.uint32).view(np.int32)
    dense_order = np.lexsort((cells, -groups_by, -strict_by, -eligible_by))
    mid_order = np.lexsort((cells, -groups_by, -strict_by, np.abs(eligible_by - 300)))
    candidates = []
    for tier, order, min_eligible, min_groups in [('dense', dense_order, 1000, 50),
                                                   ('moderate', mid_order, 100, 20)]:
        added = 0
        for j in order:
            if eligible_by[j] < min_eligible or groups_by[j] < min_groups or sources_by[j] < 2:
                continue
            if any(max(abs(int(x[j]) - c['cell_e']), abs(int(y[j]) - c['cell_n'])) < 5 for c in candidates):
                continue
            candidates.append(dict(tier=tier, cell_e=int(x[j]), cell_n=int(y[j]),
                                   lv95_e_min=int(x[j]) * 5000, lv95_n_min=int(y[j]) * 5000,
                                   eligible_fit=int(eligible_by[j]), eligible_fit_groups=int(groups_by[j]),
                                   eligible_fit_sources=int(sources_by[j]), strict_complete_fit=int(strict_by[j]),
                                   track1_public_complete=int(nonfit_by[j]),
                                   track2_public_complete=int(second_by[j]),
                                   protected_test_public_complete_metadata=int(test_by[j])))
            added += 1
            if added == 8:
                break
    density = dict(cell_size_m=5000, occupied_cells=int(len(cells)),
                   cells_with_eligible_fit=int(np.count_nonzero(eligible_by)),
                   cells_with_100_eligible_fit=int(np.sum(eligible_by >= 100)),
                   cells_with_1000_eligible_fit=int(np.sum(eligible_by >= 1000)),
                   eligible_fit_per_occupied_cell_quantiles={str(q): float(np.quantile(eligible_by, q))
                       for q in (0, .25, .5, .75, .9, .99, 1)},
                   eligible_groups_per_occupied_cell_quantiles={str(q): float(np.quantile(groups_by, q))
                       for q in (0, .25, .5, .75, .9, .99, 1)})
    report = dict(schema='g1_pedestrian_population_metadata/1',
                  interpretation='Metadata-only national support census; candidate cells are sampling/reporting geometry, not model scales or outcome-selected regions.',
                  inputs={str(p): dict(bytes=sizes[str(p)], sha256=sha256(p) if p.suffix == '.json' else None)
                          for p in named},
                  graph=dict(nodes=graph_manifest['nodes'], segments=graph_manifest['segments'],
                             public_edges=graph_manifest['csr']['public']['edges'],
                             strict_edges=graph_manifest['csr']['strict']['edges'],
                             turn_restrictions_implemented=graph_manifest['turn_restrictions']['implemented']),
                  access=dict(track_0='original fit/context', track_1='original score-access nonfit role 1',
                              track_2='original score-access nonfit role 2', track_3='protected test metadata only',
                              protected_scores_opened=False),
                  national=dict(captures=n, unique_capture_ids=n, unique_groups=int(np.unique(groups).size),
                                sources=counts(data['source_code']), tracks=roles,
                                group_cross_track_overlap=group_overlap,
                                complete_four=int(complete.sum()),
                                public_matched=int(matched_pub.sum()), strict_matched=int(matched_strict.sum()),
                                common_matched=int(np.sum(matched_pub & matched_strict)),
                                public_only_matched=int(np.sum(matched_pub & ~matched_strict)),
                                strict_only_matched=int(np.sum(matched_strict & ~matched_pub)),
                                public_complete=int(np.sum(matched_pub & complete)),
                                strict_complete=int(np.sum(matched_strict & complete)),
                                public_status={k: int(v) for k, v in public_manifest['counts'].items()},
                                strict_status={k: int(v) for k, v in strict_manifest['counts'].items()}),
                  density=density, candidate_cells=candidates,
                  unresolved=['Original track 1 versus 2 role names require release partition documentation; numeric role and gates are preserved.',
                              'Geometry-discordant barriers/branches, acquisition independence, and regional power cannot be certified from catalog/attachment metadata alone.',
                              'No sufficient-statistic cache, score-to-coefficient transform, or visual outcome was opened in this census.'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'population_metadata.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    lines = ['# G1 pedestrian-field population support (metadata only)', '',
             f"Retained panorama catalog: **{n:,} captures** in {np.unique(groups).size:,} recorded dependence groups. "
             f"Complete four-view support: **{int(complete.sum()):,}**. Public unambiguous attachment: "
             f"**{int(matched_pub.sum()):,}**; strict: **{int(matched_strict.sum()):,}**. "
             f"Complete plus attached: public **{int(np.sum(matched_pub & complete)):,}**, "
             f"strict **{int(np.sum(matched_strict & complete)):,}**. Common matches: "
             f"**{int(np.sum(matched_pub & matched_strict)):,}**; public-only "
             f"**{int(np.sum(matched_pub & ~matched_strict)):,}**, strict-only "
             f"**{int(np.sum(matched_strict & ~matched_pub)):,}**.", '',
             '| Original track | Captures | Groups | Public complete | Strict complete |',
             '|---|---:|---:|---:|---:|']
    for k in range(4):
        r = roles[str(k)]
        lines.append(f"| {k} | {r['captures']:,} | {r['groups']:,} | {r['public_complete']:,} | {r['strict_complete']:,} |")
    lines += ['', 'Track 0 is original fit/context. Tracks 1 and 2 are distinct original nonfit score-access roles; '
              'their exact selection/calibration names need the release partition contract. Track 3 remains protected test metadata only. '
              f"Cross-track group intersections: {group_overlap}.", '',
              f"The fixed LV95 5 km reporting grid has **{len(cells):,}** occupied cells; "
              f"**{np.count_nonzero(eligible_by):,}** contain public-attached complete fit panoramas, "
              f"**{np.sum(eligible_by >= 100):,}** have at least 100, and "
              f"**{np.sum(eligible_by >= 1000):,}** have at least 1,000. "
              'This grid is a sampling/reporting device, not a fitted geographic or graph scale.', '',
              '## Metadata-selected candidate multi-territory pool', '',
              'Cells below are provisional 5 km anchors at least 25 km apart in grid Chebyshev distance. '
              'They span dense and moderate eligible-fit support, require at least two sources, and were chosen '
              'without visual outcomes. A later frozen protocol must form territories and verify graph discordance, '
              'acquisition independence and sufficient-statistic availability.', '',
              '| Tier | LV95 cell southwest (m) | Eligible fit | Fit groups | Sources | Common public/strict eligible |',
              '|---|---:|---:|---:|---:|---:|']
    for c in candidates:
        lines.append(f"| {c['tier']} | {c['lv95_e_min']}, {c['lv95_n_min']} | {c['eligible_fit']:,} | "
                     f"{c['eligible_fit_groups']:,} | {c['eligible_fit_sources']} | {c['strict_complete_fit']:,} |")
    lines += ['', 'Public walking access is part of the proposed field geometry. The retained graph has '
              f"{graph_manifest['segments']:,} segments, with {graph_manifest['csr']['public']['edges']:,} "
              f"public and {graph_manifest['csr']['strict']['edges']:,} strict passable edges. Attachment "
              'uses the bound 10 m rule. No graph routes, outcomes or new model fits were computed.', '',
              'This census supports choosing B/C development territories. It does not establish effect size, '
              'power, independent repeats, barrier/branch contrast, or learned spatial continuity.']
    (out / 'population_metadata.md').write_text('\n'.join(lines) + '\n')
    footprint = dict(source_bytes_read_estimate=0, source_bytes_note='This run reads only its own new source; prior bounded source inspection is separate.',
                     input_json_bytes=sum(sizes[str(p)] for p in named if p.suffix == '.json'),
                     parquet_file_bytes=sizes[str(named[1])],
                     attachment_npy_bytes=sizes[str(named[4])] + sizes[str(named[5])],
                     conservative_payload_logical_bytes=logical_payload_upper_bound,
                     projected_columns=COLS, wall_seconds=time.monotonic() - t0,
                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     physical_io_metered=False, score_payloads_read=False)
    (out / 'population_footprint.json').write_text(json.dumps(footprint, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='complete', out=str(out), captures=n, candidates=len(candidates), footprint=footprint)))


if __name__ == '__main__':
    main()
