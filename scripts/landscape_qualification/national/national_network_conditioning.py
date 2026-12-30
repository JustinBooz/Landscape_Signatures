"""National, full-axis pedestrian context around the frozen visual model.

No fitted weights or local observations are changed. Distances are along the
mapped network between projected positions; off-network offsets are reported,
not asserted to be walkable connecting links. Test-track score reads are closed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow.parquet as pq

try:
    from .national_network_graph import CompactNetwork, DIRECTION
    from .national_score_store import NationalScoreStore
except ImportError:
    from national_network_graph import CompactNetwork, DIRECTION
    from national_score_store import NationalScoreStore

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230')
STATUS = {'unprocessed': 0, 'matched': 1, 'ambiguous': 2, 'unmatched': 3,
          'prohibited': 4, 'unknown': 5, 'vertical_ambiguous': 6}
DTYPE = np.dtype([('edge_index', '<i4'), ('measure_m', '<f8'), ('offset_m', '<f8'),
                  ('status', 'u1'), ('candidate_count', '<i4')])
_GRAPH = None


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def catalog_columns(root, columns=None):
    table = pq.read_table(Path(root) / 'catalog/catalog.parquet', columns=columns)
    return {k: table[k].to_numpy() for k in table.column_names}


def _project_batch(task):
    start, xy, mode = task
    result = _GRAPH.project_many(xy, mode=mode)
    arr = np.empty(len(xy), DTYPE)
    for field in ('edge_index', 'measure_m', 'offset_m', 'candidate_count'):
        arr[field] = result[field]
    arr['status'] = [STATUS[s] for s in result['status']]
    return start, arr


def attach(root=ROOT, modes=('public', 'strict'), workers=8, batch_size=25000):
    """Attach every panorama, preserving metadata-only protected observations.

    Batches are resumable. Worker processes share read-only graph arrays through
    fork; only the parent writes the output arrays and checkpoint receipts.
    """
    global _GRAPH
    import fcntl

    root = Path(root)
    out = root / 'attachments'
    out.mkdir(exist_ok=True)
    lock = (out / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start_time = time.monotonic()
    data = catalog_columns(root, ['capture_id', 'capture_e', 'capture_n', 'capture_track',
                                  'source_code', 'fit_context_access'])
    ids = data['capture_id']
    xy = np.column_stack([data['capture_e'], data['capture_n']])
    _GRAPH = CompactNetwork(root / 'graph')
    binding = dict(schema='national_network_attachment/1',
                   graph_manifest_sha256=digest(root / 'graph/manifest.json'),
                   catalog_manifest_sha256=digest(root / 'catalog/manifest.json'),
                   catalog_rows=len(ids), max_offset_m=10.0, ambiguity_margin_m=1.0,
                   junction_tolerance_m=2.0, adjacent_way_equivalence_m=20.0,
                   status_codes=STATUS, crs='EPSG:2056', batch_size=batch_size)
    for mode in modes:
        manifest_path = out / f'{mode}.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['binding'] != binding:
                raise ValueError('Attachment checkpoint binding differs')
            if manifest['status'] == 'complete':
                print(json.dumps({'mode': mode, 'status': 'reused', 'counts': manifest['counts']}), flush=True)
                continue
            arr = np.load(out / f'{mode}.npy', mmap_mode='r+')
        else:
            arr = np.lib.format.open_memmap(out / f'{mode}.npy', mode='w+', dtype=DTYPE, shape=(len(ids),))
            arr['edge_index'] = -1
            arr['measure_m'] = np.nan
            arr['offset_m'] = np.nan
            arr['status'] = 0
            arr['candidate_count'] = 0
            arr.flush()
            manifest = dict(binding=binding, mode=mode, status='running', completed_batches=[], attempts=[])
            save_json(manifest_path, manifest)
        completed = set(manifest['completed_batches'])
        batches = [(i, xy[i:i+batch_size], mode) for i in range(0, len(ids), batch_size) if i not in completed]
        attempt = dict(start_unix=time.time(), workers=workers, batches_remaining=len(batches))
        manifest['attempts'].append(attempt)
        save_json(manifest_path, manifest)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
            for index, values in pool.map(_project_batch, batches, chunksize=1):
                arr[index:index+len(values)] = values
                arr.flush()
                completed.add(index)
                manifest['completed_batches'] = sorted(completed)
                manifest['rows_done'] = sum(min(batch_size, len(ids)-i) for i in completed)
                save_json(manifest_path, manifest)
                print(json.dumps({'mode': mode, 'rows_done': manifest['rows_done'], 'rows': len(ids)}), flush=True)
        if np.any(arr['status'] == 0):
            raise AssertionError('Unprocessed attachment rows remain')
        matched = np.flatnonzero(arr['status'] == STATUS['matched'])
        order = matched[np.argsort(arr['edge_index'][matched], kind='stable')]
        np.save(out / f'{mode}.rows.npy', order.astype(np.int32))
        counts = np.bincount(arr['edge_index'][order], minlength=len(_GRAPH.edges))
        ptr = np.empty(len(counts)+1, np.int64)
        ptr[0] = 0
        np.cumsum(counts, out=ptr[1:])
        np.save(out / f'{mode}.ptr.npy', ptr)
        manifest.update(status='complete', counts={s: int(np.sum(arr['status'] == code)) for s, code in STATUS.items()},
                        by_source={str(source): {s: int(np.sum((data['source_code'] == source) & (arr['status'] == code)))
                                                 for s, code in STATUS.items()}
                                   for source in np.unique(data['source_code'])},
                        matched_fit_donors=int(np.sum((arr['status'] == 1) & data['fit_context_access'])),
                        matched_test_metadata_only=int(np.sum((arr['status'] == 1) & (data['capture_track'] == 3))))
        attempt.update(end_unix=time.time(), wall_seconds=time.time()-attempt['start_unix'])
        manifest['max_parent_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest['max_child_rss_kib'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        save_json(manifest_path, manifest)
    print(json.dumps({'status': 'complete', 'wall_seconds': time.monotonic()-start_time}), flush=True)


def distances_from_search(graph, search, dest_edges, dest_measures):
    """Vectorized edge-interior route distance, including same-edge direct travel."""
    dest_edges = np.asarray(dest_edges)
    dest_measures = np.asarray(dest_measures, np.float64)
    if dest_edges.shape != dest_measures.shape or dest_edges.ndim != 1:
        raise ValueError('Destination vectors differ')
    if np.any((dest_edges < 0) | (dest_edges >= len(graph.edges))):
        raise ValueError('Invalid destination edge')
    e = graph.edges[dest_edges]
    if not np.isfinite(dest_measures).all() or np.any((dest_measures < 0) | (dest_measures > e['length_m'])):
        raise ValueError('Invalid destination measure')
    positions = np.searchsorted(search['edge_index'], dest_edges)
    valid = positions < len(search['edge_index'])
    valid[valid] &= search['edge_index'][positions[valid]] == dest_edges[valid]
    u = np.full(len(e), np.inf)
    v = np.full(len(e), np.inf)
    u[valid] = search['to_u_m'][positions[valid]]
    v[valid] = search['to_v_m'][positions[valid]]
    forward = e['direction'] != DIRECTION['backward']
    backward = e['direction'] != DIRECTION['forward']
    distances = np.minimum(np.where(forward, u+dest_measures, np.inf),
                           np.where(backward, v+e['length_m']-dest_measures, np.inf))
    delta = dest_measures - search['source_measure_m']
    direct = (dest_edges == search['source_edge']) & (((delta >= 0) & forward) | ((delta <= 0) & backward))
    distances[direct] = np.minimum(distances[direct], abs(delta[direct]))
    return distances


def weighted_moments(scores, weights):
    """Float64 population moments, centered for numerical stability."""
    x = np.asarray(scores, np.float64)
    w = np.asarray(weights, np.float64)
    if x.ndim != 2 or w.shape != (len(x),) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Invalid scores/weights')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite observed score')
    total = w.sum()
    if total <= 0:
        return np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan), 0.0
    mean = (w @ x) / total
    variance = (w @ np.square(x-mean)) / total
    return mean, variance, float(total*total / (w @ w))


def streaming_contexts(store, ids, distance, radii, kernel, batch_size=4096):
    """Bound score working memory; combine centered float64 batch moments."""
    n = len(radii)
    mass = np.zeros(2*n)
    mass2 = np.zeros(2*n)
    mean = np.zeros((2*n, store.axes))
    m2 = np.zeros_like(mean)
    for start in range(0, len(ids), batch_size):
        end = min(len(ids), start+batch_size)
        scores = store.scores(ids[start:end])
        d = distance[start:end]
        for k in range(2*n):
            i = k % n
            w = (d <= radii[i]).astype(np.float64)
            if k >= n:
                if i: w *= d > radii[i-1]
            elif kernel == 'triangular':
                w *= np.maximum(0., 1.-d/radii[i])
            wm = w.sum()
            if wm == 0: continue
            bm, bv, _ = weighted_moments(scores, w)
            total = mass[k]+wm
            delta = bm-mean[k]
            m2[k] += bv*wm + np.square(delta)*(mass[k]*wm/total)
            mean[k] += delta*(wm/total)
            mass[k] = total
            mass2[k] += w @ w
    variance = np.full_like(mean, np.nan)
    ess = np.zeros(2*n)
    valid = mass > 0
    variance[valid] = m2[valid]/mass[valid, None]
    mean[~valid] = np.nan
    ess[valid] = np.square(mass[valid])/mass2[valid]
    return mean[:n], variance[:n], mean[n:], ess[:n]


class NationalConditioner:
    """Countrywide query interface. The local score is never overwritten."""
    def __init__(self, root=ROOT, *, score_store=None, donor_store=None):
        self.root = Path(root)
        self.binding = dict(conditioning_source_sha256=digest(__file__),
                            graph_manifest_sha256=digest(self.root / 'graph/manifest.json'),
                            catalog_manifest_sha256=digest(self.root / 'catalog/manifest.json'),
                            identity_receipt_sha256=digest(self.root / 'identity/receipt.json'))
        self.graph = CompactNetwork(self.root / 'graph')
        self.catalog = catalog_columns(root)
        self.ids = self.catalog['capture_id']
        track = self.catalog['capture_track']
        if not np.array_equal(self.catalog['score_access'], track != 3):
            raise ValueError('Score access differs from protected partition')
        if not np.array_equal(self.catalog['fit_context_access'], track == 0):
            raise ValueError('Donor access differs from fit partition')
        if not np.all(np.diff(self.ids) > 0):
            raise ValueError('Catalog IDs must be sorted and unique')
        identity_receipt = json.loads((self.root / 'identity/receipt.json').read_text())
        if identity_receipt['catalog_sha256'] != digest(self.root / 'catalog/catalog.parquet'):
            raise ValueError('Identity source binding differs from catalog')
        identity_path = self.root / 'identity/national_identity.parquet'
        if identity_receipt['output_sha256'] != digest(identity_path):
            raise ValueError('Identity sidecar differs from audited source binding')
        table = pq.read_table(identity_path, columns=['capture_id', 'capture_track', 'identity_representative_capture_id',
                                                       'donor_fit_eligible'])
        if not np.array_equal(table['capture_id'].to_numpy(), self.ids) or not np.array_equal(table['capture_track'].to_numpy(), track):
            raise ValueError('Identity source partitions differ from catalog')
        self.identity_representative = table['identity_representative_capture_id'].to_numpy()
        self.donor_eligible = table['donor_fit_eligible'].to_numpy()
        if np.any(self.donor_eligible & ~self.catalog['fit_context_access']):
            raise ValueError('Identity gate promotes non-fit observations')
        self.store = score_store if score_store is not None else NationalScoreStore(
            eligible_capture_ids=self.ids[self.catalog['score_access']])
        self.donor_store = donor_store if donor_store is not None else NationalScoreStore(
            eligible_capture_ids=self.ids[self.donor_eligible])
        self.attachments = {}
        self.edge_rows = {}
        self.edge_ptr = {}
        for mode in ('public', 'strict'):
            manifest = json.loads((self.root / f'attachments/{mode}.json').read_text())
            if manifest['status'] != 'complete':
                raise ValueError('Attachments are incomplete')
            binding = manifest['binding']
            if binding['graph_manifest_sha256'] != digest(self.root / 'graph/manifest.json') or \
               binding['catalog_manifest_sha256'] != digest(self.root / 'catalog/manifest.json'):
                raise ValueError('Graph/catalog attachment identity differs')
            self.attachments[mode] = np.load(self.root / f'attachments/{mode}.npy', mmap_mode='r')
            self.edge_rows[mode] = np.load(self.root / f'attachments/{mode}.rows.npy', mmap_mode='r')
            self.edge_ptr[mode] = np.load(self.root / f'attachments/{mode}.ptr.npy', mmap_mode='r')

    def capture_row(self, capture_id):
        row = int(np.searchsorted(self.ids, capture_id))
        if row == len(self.ids) or self.ids[row] != capture_id:
            raise KeyError('Capture is not in panorama catalog')
        if not self.catalog['score_access'][row]:
            raise PermissionError('Test capture score is protected')
        return row

    def query(self, *, capture_id=None, xy=None, radii=(50., 100., 250., 500.), mode='public',
              kernel='uniform', complete_four_only=False, exclude_same_group=False):
        if (capture_id is None) == (xy is None):
            raise ValueError('Supply capture_id or EPSG:2056 xy')
        radii = np.asarray(radii, np.float64)
        if radii.ndim != 1 or not len(radii) or not np.isfinite(radii).all() or np.any(radii <= 0) or np.any(np.diff(radii) <= 0):
            raise ValueError('Radii must be finite, positive and increasing')
        if mode not in self.attachments or kernel not in ('uniform', 'triangular'):
            raise ValueError('Unknown access mode or kernel')
        row = None
        local = None
        if capture_id is not None:
            row = self.capture_row(capture_id)  # access gate precedes score reads
            xy = [float(self.catalog['capture_e'][row]), float(self.catalog['capture_n'][row])]
            local = self.store.scores(np.array([capture_id], np.int64))[0]
            attachment = self.attachments[mode][row]
            status = next(s for s, code in STATUS.items() if code == attachment['status'])
            edge, measure, offset = int(attachment['edge_index']), float(attachment['measure_m']), float(attachment['offset_m'])
        else:
            projected = self.graph.project_many(np.array([xy], np.float64), mode=mode)
            status = str(projected['status'][0])
            edge, measure, offset = int(projected['edge_index'][0]), float(projected['measure_m'][0]), float(projected['offset_m'][0])
        meta = dict(schema='national_network_conditioned_query/1', model=self.store.model,
                    input_binding=self.binding,
                    capture_id=None if capture_id is None else int(capture_id), xy=list(map(float, xy)),
                    capture_track=None if row is None else int(self.catalog['capture_track'][row]),
                    local_score_kind='observed_visual_float32' if local is not None else 'unobserved',
                    mode=mode, kernel=kernel, distance_kind='outbound_along_network_between_projected_positions',
                    attachment_status=status, edge_index=edge, measure_m=measure if np.isfinite(measure) else None,
                    offset_m=offset if np.isfinite(offset) else None, radii_m=radii.tolist(),
                    donor_partition='fit', self_excluded=True, complete_four_only=complete_four_only,
                    exclude_same_group=exclude_same_group, axes=self.store.axes,
                    acquisition_weighting='equal_capture', contexts=[])
        result = dict(metadata=meta, local_score=local,
                      context_mean=np.full((len(radii), self.store.axes), np.nan),
                      context_variance=np.full((len(radii), self.store.axes), np.nan),
                      shell_mean=np.full((len(radii), self.store.axes), np.nan),
                      local_minus_context=np.full((len(radii), self.store.axes), np.nan))
        if status != 'matched':
            meta['context_status'] = 'unsupported_attachment'
            return result
        search = self.graph.neighbors(edge, measure, float(radii[-1]), mode=mode)
        ptr, rows = self.edge_ptr[mode], self.edge_rows[mode]
        pieces = [rows[ptr[e]:ptr[e+1]] for e in search['edge_index'] if ptr[e+1] > ptr[e]]
        donors = np.concatenate(pieces) if pieces else np.empty(0, np.int32)
        keep = self.donor_eligible[donors].copy()
        if row is not None:
            keep &= self.identity_representative[donors] != self.identity_representative[row]
            if exclude_same_group:
                keep &= self.catalog['group_id'][donors] != self.catalog['group_id'][row]
        if complete_four_only:
            keep &= self.catalog['complete_four_supported'][donors]
        donors = donors[keep]
        # One observation per exact image identity, never merge nearby repeat dates.
        if len(donors):
            _, unique = np.unique(self.identity_representative[donors], return_index=True)
            donors = donors[np.sort(unique)]
        a = self.attachments[mode][donors]
        distance = distances_from_search(self.graph, search, a['edge_index'], a['measure_m'])
        keep = distance <= radii[-1]
        donors, distance = donors[keep], distance[keep]
        means, variances, shell_means, effective = streaming_contexts(
            self.donor_store, self.ids[donors], distance, radii, kernel)
        previous_radius = -np.inf
        for i, radius in enumerate(radii):
            weights = (distance <= radius).astype(np.float64)
            if kernel == 'triangular':
                weights *= np.maximum(0., 1.-distance/radius)
            mean, variance, ess = means[i], variances[i], effective[i]
            result['context_mean'][i] = mean
            result['context_variance'][i] = variance
            shell = ((distance > previous_radius) & (distance <= radius)).astype(np.float64)
            result['shell_mean'][i] = shell_means[i]
            if local is not None:
                result['local_minus_context'][i] = local.astype(np.float64)-mean
            selected = donors[weights > 0]
            meta['contexts'].append(dict(radius_m=float(radius), capture_count=len(selected),
                       effective_capture_count=ess, shell_count=int(shell.sum()),
                       unique_groups=int(len(np.unique(self.catalog['group_id'][selected]))),
                       sources={str(k): int(v) for k, v in Counter(self.catalog['source_code'][selected]).items()},
                       years={str(k): int(v) for k, v in Counter(self.catalog['year'][selected]).items()},
                       seasons={str(k): int(v) for k, v in Counter(self.catalog['season'][selected]).items()},
                       complete_four_count=int(self.catalog['complete_four_supported'][selected].sum()),
                       max_donor_offset_m=float(a['offset_m'][keep][weights > 0].max()) if len(selected) else None))
            previous_radius = radius
        meta.update(context_status='available' if np.any(effective > 0) else 'no_fit_donors_within_radius',
                    settled_nodes=search['settled_nodes'], traversal_status=search['status'],
                    total_donor_count=len(donors), shell_kernel='uniform')
        result.update(donor_capture_ids=self.ids[donors], donor_distance_m=distance)
        return result


def scene_to_coefficients(scene_scores, axes_path):
    """Inverse frozen scene rotation; yields a spatial prior, not local evidence."""
    with np.load(axes_path, allow_pickle=False) as packet:
        rotation = packet['scene_V'].astype(np.float64)
        mean = packet['scene_mean'].astype(np.float64)
    z = np.asarray(scene_scores, np.float64)
    if rotation.shape != (2112, 2112) or mean.shape != (2112,) or z.shape[-1] != 2112:
        raise ValueError('Frozen coefficient/rotation shape differs')
    return z @ rotation.T + mean


def write_query(result, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    payload = prefix.with_suffix('.npz')
    temporary = payload.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **{k: v for k, v in result.items()
                                      if k != 'metadata' and v is not None})
    os.replace(temporary, payload)
    result['metadata']['payload'] = dict(bytes=payload.stat().st_size, sha256=digest(payload))
    save_json(prefix.with_suffix('.json'), result['metadata'])


def read_query(prefix, *, expected_capture_id, binding, radii, mode='public', kernel='uniform',
               complete_four_only=False, exclude_same_group=False):
    """Validate saved numerical output before treating it as a completed query."""
    prefix = Path(prefix)
    record = json.loads(prefix.with_suffix('.json').read_text())
    expected = dict(capture_id=int(expected_capture_id), input_binding=binding,
                    radii_m=list(radii), mode=mode, kernel=kernel,
                    complete_four_only=complete_four_only, exclude_same_group=exclude_same_group)
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError('Saved query identity/configuration binding changed')
    payload = prefix.with_suffix('.npz')
    if record.get('payload') != dict(bytes=payload.stat().st_size, sha256=digest(payload)):
        raise ValueError('Saved query numerical payload differs from receipt')
    with np.load(payload, allow_pickle=False) as arrays:
        axes = int(record['axes'])
        if arrays['local_score'].shape != (axes,) or arrays['local_score'].dtype != np.float32:
            raise ValueError('Saved local score shape/precision differs')
        for name in ('context_mean', 'context_variance', 'shell_mean', 'local_minus_context'):
            if arrays[name].shape != (len(radii), axes) or arrays[name].dtype != np.float64:
                raise ValueError('Saved context shape/precision differs')
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('attach')
    a.add_argument('--workers', type=int, default=8)
    q = sub.add_parser('query')
    group = q.add_mutually_exclusive_group(required=True)
    group.add_argument('--capture-id', type=int)
    group.add_argument('--xy', nargs=2, type=float)
    q.add_argument('--radii', nargs='+', type=float, default=[50, 100, 250, 500])
    q.add_argument('--mode', choices=['public', 'strict'], default='public')
    q.add_argument('--kernel', choices=['uniform', 'triangular'], default='uniform')
    q.add_argument('--complete-four-only', action='store_true')
    q.add_argument('--exclude-same-group', action='store_true')
    q.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'attach':
        attach(args.root, workers=args.workers)
    else:
        conditioner = NationalConditioner(args.root)
        result = conditioner.query(capture_id=args.capture_id, xy=args.xy, radii=args.radii,
                    mode=args.mode, kernel=args.kernel, complete_four_only=args.complete_four_only,
                    exclude_same_group=args.exclude_same_group)
        write_query(result, args.output)
        print(json.dumps(result['metadata'], indent=2))


if __name__ == '__main__':
    main()
