"""Bind G1 candidate cells to exact metadata/cache rows and bidirectional graph.

No score, h, cells, d1, model state, or imagery payload is opened. The 1 km
guard is numerical extraction geometry, not a proposed landscape scale.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


N = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230')
G = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/pedestrian_graph_model_20270101/g1')
R = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
CATCOL = ['capture_id', 'capture_e', 'capture_n', 'group_id', 'capture_track',
          'source_code', 'year', 'complete_four_supported']


def read_json(p):
    return json.loads(p.read_text())


def ncounts(a):
    u, c = np.unique(a, return_counts=True)
    return {str(int(x)): int(y) for x, y in zip(u, c)}


def intersect_box(seg, xmin, ymin, xmax, ymax):
    """Exact straight-segment/closed-rectangle intersection (Liang–Barsky)."""
    x0, y0 = seg['x0'], seg['y0']
    dx, dy = seg['x1'] - x0, seg['y1'] - y0
    lo = np.zeros(len(seg)); hi = np.ones(len(seg)); ok = np.ones(len(seg), bool)
    for p, q in ((-dx, x0-xmin), (dx, xmax-x0), (-dy, y0-ymin), (dy, ymax-y0)):
        parallel = p == 0
        ok &= ~parallel | (q >= 0)
        r = np.divide(q, p, out=np.zeros_like(q), where=~parallel)
        lo = np.where(p < 0, np.maximum(lo, r), lo)
        hi = np.where(p > 0, np.minimum(hi, r), hi)
    return ok & (lo <= hi)


def cell_edge_candidates(keys, ptr, edge, xmin, ymin, xmax, ymax):
    # Retained index uses 100 m LV95 cells and segment bounding boxes. A
    # vectorized exact segment/box test follows this conservative lookup.
    cx = np.arange(int(np.floor(xmin/100)), int(np.floor(xmax/100))+1, dtype=np.int64)
    cy = np.arange(int(np.floor(ymin/100)), int(np.floor(ymax/100))+1, dtype=np.int64)
    query = ((cx[:, None] << 32) | (cy[None, :] & 0xffffffff)).ravel()
    pos = np.searchsorted(keys, query)
    hit = (pos < len(keys)) & (keys[np.minimum(pos, len(keys)-1)] == query)
    pos = pos[hit]
    parts = [edge[int(ptr[i]):int(ptr[i+1])] for i in pos if ptr[i+1] > ptr[i]]
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int32)


def cache_index(cache, ids):
    order = cache['order']
    sorted_id = cache['sorted_id']
    where = np.searchsorted(sorted_id, ids)
    hit = (where < len(sorted_id)) & (sorted_id[np.minimum(where, len(sorted_id)-1)] == ids)
    ans = np.full(len(ids), -1, np.int64)
    ans[hit] = order[where[hit]]
    return ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--national', type=Path, default=N)
    ap.add_argument('--g1', type=Path, default=G)
    ap.add_argument('--release', type=Path, default=R)
    args = ap.parse_args()
    n, g, r = args.national, args.g1, args.release
    t0 = time.monotonic()
    binding = read_json(g/'cache_binding.json')
    population = read_json(g/'population_metadata.json')
    candidates = population['candidate_cells']
    if len(candidates) != 16:
        raise RuntimeError('Provisional regional anchors changed')
    graph_manifest = read_json(n/'graph/manifest.json')
    attachment = read_json(n/'attachments/public.json')
    summary = read_json(r/'partitions_summary.json')
    # Stat all data inputs before payload reads. The compact full segment array
    # exceeds 3 GB, so only selected memmap rows are allowed; never slice it all.
    paths = [n/'catalog/catalog.parquet', n/'attachments/public.npy', n/'attachments/strict.npy',
             n/'graph/cell_keys.npy', n/'graph/cell_ptr.npy', n/'graph/cell_edges.npy',
             n/'graph/segments.npy', n/'graph/nodes.npy', r/'release/places/capture_locations.parquet']
    caches = {}
    for spec in binding['caches']:
        if not (spec.get('selected_for_fit') or spec.get('selected_for_validation')):
            continue
        stream = spec['stream']
        manifest_path = Path(spec['manifest'])
        paths.append(manifest_path)
        for field in ('capture', 'coords', 'delta', 'weight', 'n_views'):
            paths.append(Path(spec['files'][field]['path']))
        caches[stream] = spec
    sizes = {str(p): p.stat().st_size for p in paths}
    if sizes[str(n/'graph/segments.npy')] <= 3_000_000_000:
        raise RuntimeError('Expected large graph segment array changed')
    fixed_cost = sum(sizes[str(p)] for p in paths if p.suffix == '.npy' and p.name != 'segments.npy')
    # Whole-file ceiling is deliberately conservative for projected Parquet,
    # while indexed segment reads are separately charged at selected row count.
    fixed_cost += sizes[str(paths[0])] + sizes[str(paths[8])]
    if fixed_cost >= 3_000_000_000:
        raise RuntimeError(f'Fixed metadata footprint already {fixed_cost:,} bytes')
    catalog = pq.read_table(paths[0], columns=CATCOL)
    c = {k: catalog[k].to_numpy(zero_copy_only=False) for k in CATCOL}
    ids = c['capture_id']; track = c['capture_track']
    pub = np.load(n/'attachments/public.npy', mmap_mode='r')
    strict = np.load(n/'attachments/strict.npy', mmap_mode='r')
    if len(ids) != len(pub) or len(ids) != len(strict) or attachment['binding']['catalog_rows'] != len(ids):
        raise RuntimeError('Catalog/attachment alignment differs')
    # Resolve original integer track labels by matching complete national role
    # counts to the partition contract. Read only 1 byte/row track metadata.
    release_pf = pq.ParquetFile(r/'release/places/capture_locations.parquet')
    release_track = release_pf.read(columns=['capture_track'])['capture_track'].to_numpy()
    actual_tracks = ncounts(release_track)
    expected = {name: int(v['count']) for name, v in summary['tracks']['supported_captures'].items()}
    if len(set(expected.values())) != 4 or sorted(map(int, actual_tracks.values())) != sorted(expected.values()):
        raise RuntimeError('Original partition role counts do not bind numeric track codes')
    code_roles = {code: next(name for name, num in expected.items() if num == count)
                  for code, count in actual_tracks.items()}
    if code_roles != {'0':'fit','1':'selection','2':'calibration','3':'test'}:
        raise RuntimeError(f'Unexpected numeric track mapping: {code_roles}')
    del release_track
    cache_arrays = {}
    for stream, spec in caches.items():
        m = read_json(Path(spec['manifest']))
        if m['meta']['W_sha256'] != spec['W_sha256'] or m['meta']['B_sha256'] != spec['B_sha256']:
            raise RuntimeError(f'{stream} cache basis differs')
        if m['meta']['trial_hash'] != binding['frozen_model_sha256']:
            raise RuntimeError(f'{stream} cache trial differs')
        arr = {field: np.load(spec['files'][field]['path'], mmap_mode='r')
               for field in ('capture', 'coords', 'delta', 'weight', 'n_views')}
        if any(len(a) != spec['rows'] for a in arr.values()):
            raise RuntimeError(f'{stream} cache length differs')
        arr['stream'] = stream
        arr['order'] = np.argsort(arr['capture'], kind='stable')
        arr['sorted_id'] = arr['capture'][arr['order']]
        if np.any(arr['sorted_id'][1:] == arr['sorted_id'][:-1]):
            raise RuntimeError(f'duplicate capture ID in {stream} cache')
        cache_arrays[stream] = arr
    keys = np.load(n/'graph/cell_keys.npy', mmap_mode='r')
    ptr = np.load(n/'graph/cell_ptr.npy', mmap_mode='r')
    edge_lookup = np.load(n/'graph/cell_edges.npy', mmap_mode='r')
    segments = np.load(n/'graph/segments.npy', mmap_mode='r')
    nodes = np.load(n/'graph/nodes.npy', mmap_mode='r')
    if len(segments) != graph_manifest['segments'] or len(nodes) != graph_manifest['nodes']:
        raise RuntimeError('Retained graph shapes differ')
    gdir = g/'regions'; gdir.mkdir(parents=True, exist_ok=True)
    reports = []
    graph_rows_charged = 0
    node_rows_charged = 0
    for i, anchor in enumerate(candidates):
        e0, n0 = anchor['lv95_e_min'], anchor['lv95_n_min']
        in_cell = (c['capture_e'] >= e0) & (c['capture_e'] < e0+5000) & (c['capture_n'] >= n0) & (c['capture_n'] < n0+5000)
        base = in_cell & c['complete_four_supported'] & (pub['status'] == 1)
        rows = np.flatnonzero(base)
        attached_edge = pub['edge_index'][rows]
        attached_seg = segments[attached_edge]
        graph_rows_charged += len(attached_edge)
        u, v = attached_seg['u'], attached_seg['v']
        ends = nodes[np.concatenate([u, v])]
        node_rows_charged += len(ends)
        open_ends = (ends['barrier'][:len(rows)] < 2) & (ends['barrier'][len(rows):] < 2)
        bidirectional = ((attached_seg['direction'] == 0) & np.isin(attached_seg['access'], [1,2]) & open_ends)
        chosen_rows = rows[bidirectional]
        selection = np.full(len(chosen_rows), -1, np.int64)
        fit_index = np.full(len(chosen_rows), -1, np.int64)
        for stream, code in [('fit',0),('selection',1)]:
            mask = track[chosen_rows] == code
            if mask.any():
                mapped = cache_index(cache_arrays[stream], ids[chosen_rows[mask]])
                if np.any(mapped < 0):
                    raise RuntimeError(f'{stream} cache lacks {int(np.sum(mapped < 0))} selected captures in anchor {i}')
                if stream == 'fit': fit_index[mask] = mapped
                else: selection[mask] = mapped
        cache_row = np.where(fit_index >= 0, fit_index, selection)
        cache_stream = np.where(fit_index >= 0, 0, np.where(selection >= 0, 1, -1)).astype(np.int8)
        cache_views = np.full(len(chosen_rows), -1, np.int32)
        cache_delta = np.zeros(len(chosen_rows), bool)
        cache_weight = np.full(len(chosen_rows), np.nan)
        coord_max_difference = {}
        for stream, stream_code in [('fit',0),('selection',1)]:
            mask = cache_stream == stream_code
            if not mask.any(): continue
            a = cache_arrays[stream]; ix = cache_row[mask]
            cache_views[mask] = a['n_views'][ix]
            cache_delta[mask] = a['delta'][ix]
            cache_weight[mask] = a['weight'][ix]
            xy = np.column_stack((c['capture_e'][chosen_rows[mask]], c['capture_n'][chosen_rows[mask]]))
            coord_max_difference[stream] = float(np.max(np.linalg.norm(a['coords'][ix] - xy, axis=1)))
        # The guard box is 7 km per side. All intersecting segments are retained;
        # no degree-two compression or route sampling is performed here.
        xmin,ymin,xmax,ymax=e0-1000,n0-1000,e0+6000,n0+6000
        candidate_edges = cell_edge_candidates(keys, ptr, edge_lookup, xmin,ymin,xmax,ymax)
        graph_rows_charged += len(candidate_edges)
        seg = segments[candidate_edges]
        exact = intersect_box(seg,xmin,ymin,xmax,ymax)
        access = (seg['direction'] == 0) & np.isin(seg['access'],[1,2])
        endpoint = np.unique(np.concatenate((seg['u'][exact & access],seg['v'][exact & access])))
        end_nodes = nodes[endpoint]
        node_rows_charged += len(endpoint)
        passable = end_nodes['barrier'] < 2
        retained = exact & access
        # Endpoint barriers are checked against original node indices. Edges
        # excluded here cannot connect a passable local component.
        if retained.any():
            ru,rv=seg['u'][retained],seg['v'][retained]
            retained[retained] = passable[np.searchsorted(endpoint,ru)] & passable[np.searchsorted(endpoint,rv)]
        edge_ids = candidate_edges[retained]
        graph_seg = seg[retained]
        node_ids = np.unique(np.concatenate((graph_seg['u'], graph_seg['v']))) if len(graph_seg) else np.empty(0,np.int32)
        a = np.searchsorted(node_ids,graph_seg['u']); b = np.searchsorted(node_ids,graph_seg['v'])
        adj = coo_matrix((np.ones(2*len(a),np.uint8),
                          (np.r_[a,b],np.r_[b,a])), shape=(len(node_ids),len(node_ids))).tocsr()
        component_count, labels = connected_components(adj,directed=False) if len(node_ids) else (0,np.empty(0,np.int32))
        degree = np.bincount(np.r_[a,b],minlength=len(node_ids))
        # Per-capture row metadata and exact cache row indices; track 3 remains
        # metadata-only and has no cache index. This is not a split assignment.
        out_npz=gdir/f'anchor_{i:02d}.npz'
        np.savez_compressed(out_npz,catalog_row=chosen_rows.astype(np.int32),capture_id=ids[chosen_rows],
             group_id=c['group_id'][chosen_rows],source_code=c['source_code'][chosen_rows],
             year=c['year'][chosen_rows],track=track[chosen_rows],edge_index=pub['edge_index'][chosen_rows],
             measure_m=pub['measure_m'][chosen_rows],offset_m=pub['offset_m'][chosen_rows],
             strict_matched=(strict['status'][chosen_rows]==1),cache_stream=cache_stream,
             cache_row=cache_row,cache_n_views=cache_views,cache_delta=cache_delta,
             cache_weight=cache_weight,graph_edge_index=edge_ids.astype(np.int32),
             graph_node_index=node_ids.astype(np.int32),graph_component_label=labels.astype(np.int32))
        view_counts={stream:ncounts(cache_views[cache_stream==code]) for stream,code in [('fit',0),('selection',1)]}
        report=dict(anchor=i,tier=anchor['tier'],lv95_cell_southwest=[e0,n0],
                    guard_m=1000, complete_public_attached=int(len(rows)),
                    complete_public_bidirectional_open=int(len(chosen_rows)),
                    excluded_oneway_or_barrier_or_nonpublic=int(len(rows)-len(chosen_rows)),
                    tracks=ncounts(track[chosen_rows]),
                    groups={str(k):int(np.unique(c['group_id'][chosen_rows][track[chosen_rows]==k]).size) for k in range(4)},
                    sources=ncounts(c['source_code'][chosen_rows]),
                    years=ncounts(c['year'][chosen_rows]),
                    common_strict_matched=int(np.sum(strict['status'][chosen_rows]==1)),
                    cache_rows=dict(fit=int(np.sum(cache_stream==0)),selection=int(np.sum(cache_stream==1)),
                                    calibration_missing_cache=int(np.sum(track[chosen_rows]==2)),
                                    protected_test_metadata_only=int(np.sum(track[chosen_rows]==3))),
                    cache_n_views=view_counts,
                    cache_delta_true={stream:int(np.sum(cache_delta[cache_stream==code])) for stream,code in [('fit',0),('selection',1)]},
                    cache_coord_max_difference_m=coord_max_difference,
                    graph=dict(candidate_bbox_index_edges=int(len(candidate_edges)),
                               bidirectional_passable_guard_edges=int(len(edge_ids)),
                               nodes=int(len(node_ids)),weak_components=int(component_count),
                               junction_nodes_degree_ge3=int(np.sum(degree>=3)),
                               terminal_nodes_degree1=int(np.sum(degree==1)),
                               total_full_segment_length_m=float(np.sum(graph_seg['length_m'])),
                               guard_edge_storage_bytes=int(len(graph_seg)*segments.dtype.itemsize),
                               routing_caveat='Guard-intersecting full segments; lengths not clipped to box. Foot turn restrictions not enforced.'),
                    artifact=str(out_npz),artifact_bytes=out_npz.stat().st_size)
        reports.append(report)
    logical = fixed_cost + graph_rows_charged*segments.dtype.itemsize + node_rows_charged*nodes.dtype.itemsize
    if logical > 3_000_000_000:
        raise RuntimeError(f'Indexed metadata logical upper bound {logical:,} exceeds 3 GB; no report published')
    receipt=dict(schema='g1_regional_metadata_binding/1',status='complete',
                 role_codes=code_roles,release_track_counts=actual_tracks,
                 partition_supported_capture_counts=expected,
                 retained_graph_manifest=str(n/'graph/manifest.json'),
                 cache_binding=str(g/'cache_binding.json'),
                 policy='public bidirectional access only: direction=both, explicit/inferred access, passable endpoints',
                 numerical_guard_m=1000,territories=reports,
                 bytes=dict(input_stat_sizes=sizes,full_segment_array_bytes=sizes[str(n/'graph/segments.npy')],
                            full_segment_array_scanned=False,indexed_segment_rows_charged=graph_rows_charged,
                            indexed_node_rows_charged=node_rows_charged,
                            conservative_logical_metadata_bytes=logical,physical_io_metered=False),
                 wall_seconds=time.monotonic()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 limitations=['Metadata-selected 5 km anchors are not final territories or signature scales.',
                              'No graph routes, geometry-discordant strata, acquisition independence or power established.',
                              'Common-strict count is exact strict attachment status among public bidirectional captures; strict edge direction and endpoint passability were not separately certified.',
                              'Calibration lacks a same-basis retained cache in this binding; track 3 scores remain protected.',
                              'Retained foot turn restrictions are counted but not enforced.'])
    (g/'regions_binding.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status='complete',territories=len(reports),logical_bytes=logical,
                          wall_seconds=receipt['wall_seconds'],peak_rss_kib=receipt['peak_rss_kib'])))


if __name__=='__main__':
    main()
