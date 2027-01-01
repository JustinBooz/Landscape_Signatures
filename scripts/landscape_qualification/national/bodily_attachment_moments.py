"""Exact, reusable P1 attachment moments for the national bodily graph.

This module does not choose fit rows or read visual targets. Segment row IDs are
the bound graph's ``segments.npy`` row namespace; ``u``/``v`` index ``nodes.npy``
without renumbering. Each candidate remains a separate record, including
parallel geometry, geometric self-loops, and zero-arclength tangencies.
"""
from __future__ import annotations

import math
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Mapping
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np


STATUS_LATENT = 4
STATUS_NONFINITE = 5
KIND_INTERVAL = 1
KIND_TANGENT = 2
KIND_OUTSIDE = 3
KIND_ATOMIC = 4


def clipped_interval(x: float, y: float, segment: np.void, radius: float) -> tuple[float, float] | None:
    """Closed XY disk intersected with a straight source segment, in t∈[0,1].

    Physical integration uses segment ``length_m`` times dt, even if its XY
    chord length differs. A zero XY chord is eligible over the whole physical
    segment when its mapped point lies in the disk.
    """
    x0, y0 = float(segment['x0']), float(segment['y0'])
    dx, dy = float(segment['x1']) - x0, float(segment['y1']) - y0
    a = dx * dx + dy * dy
    if a == 0.0:
        return (0.0, 1.0) if math.hypot(x - x0, y - y0) <= radius else None
    tstar = ((x - x0) * dx + (y - y0) * dy) / a
    nearest = min(1.0, max(0.0, tstar))
    d2 = ((x0 + nearest * dx) - x) ** 2 + ((y0 + nearest * dy) - y) ** 2
    if d2 > radius * radius:
        return None
    # Complete the square around the infinite-line projection. Clamping the
    # roots, rather than the centre, also handles endpoint-only intersections.
    # Cross-product distance avoids cancellation when a distant capture has
    # large along-segment displacement but lies close to the infinite line.
    normal2 = ((x - x0) * dy - (y - y0) * dx) ** 2 / a
    half = math.sqrt(max(0.0, radius * radius - normal2) / a)
    lo, hi = max(0.0, tstar - half), min(1.0, tstar + half)
    return (lo, hi) if hi >= lo else None


def basis_moments(t0: float, t1: float) -> tuple[float, float, float, float, float]:
    """Means of (phi_u,phi_v,phi_u²,phi_u phi_v,phi_v²)."""
    a, b = 1.0 - t0, 1.0 - t1
    return ((a + b) / 2.0, (t0 + t1) / 2.0,
            (a * a + a * b + b * b) / 3.0,
            (2 * a * t0 + a * t1 + b * t0 + 2 * b * t1) / 6.0,
            (t0 * t0 + t0 * t1 + t1 * t1) / 3.0)


def build_chunk(domain: Mapping[str, np.ndarray], segments: np.ndarray, *,
                chunk_index: int, row_start: int, n_nodes: int | None = None) -> dict[str, np.ndarray]:
    """Build one source chunk; output one interval record per candidate.

    ``first`` and ``second`` are already divided by each capture's *single*
    physical arclength Z. An atomic closest-position fallback has unit mass.
    Rows lacking any candidate remain present with no invented connector.
    """
    ids = np.asarray(domain['capture_id'])
    count = len(ids)
    ptr = np.asarray(domain['candidate_ptr'], np.int64)
    edge = np.asarray(domain['candidate_edge_index'], np.int64)
    if ptr.shape != (count + 1,) or ptr[0] != 0 or ptr[-1] != len(edge) or np.any(np.diff(ptr) < 0):
        raise ValueError('invalid candidate CSR or capture coverage')
    if len(edge) and (edge.min() < 0 or edge.max() >= len(segments)):
        raise ValueError('candidate outside bound segment row table')
    if np.any(~np.isfinite(domain['capture_e'])) or np.any(~np.isfinite(domain['capture_n'])):
        raise ValueError('nonfinite coordinate needs explicit upstream resolution')
    required = ('candidate_offset_m', 'candidate_measure_m', 'offset_m', 'status')
    if any(k not in domain for k in required):
        raise ValueError('missing bound attachment metadata')
    if any(len(domain[k]) != len(edge) for k in ('candidate_offset_m', 'candidate_measure_m')):
        raise ValueError('candidate metadata length mismatch')
    if len(domain['offset_m']) != count or len(domain['status']) != count:
        raise ValueError('capture metadata length mismatch')
    seg = segments[edge]
    u, v = np.asarray(seg['u'], np.int32), np.asarray(seg['v'], np.int32)
    length = np.asarray(seg['length_m'], np.float64)
    if np.any(~np.isfinite(length)) or np.any(length <= 0):
        raise ValueError('candidate with nonpositive physical length')
    if n_nodes is not None and (np.any(u < 0) or np.any(v < 0) or np.any(u >= n_nodes) or np.any(v >= n_nodes)):
        raise ValueError('endpoint outside original node table')
    t0 = np.full(len(edge), np.nan, np.float64)
    t1 = np.full(len(edge), np.nan, np.float64)
    first = np.zeros((len(edge), 2), np.float64)
    second = np.zeros((len(edge), 3), np.float64)
    kind = np.full(len(edge), KIND_OUTSIDE, np.uint8)
    z = np.zeros(count, np.float64)
    radius = np.full(count, np.nan, np.float64)
    atomic = np.zeros(count, bool)
    unresolved = np.zeros(count, bool)
    for i in range(count):
        a, b = int(ptr[i]), int(ptr[i + 1])
        if a == b:
            unresolved[i] = True
            if int(domain['status'][i]) not in (STATUS_LATENT, STATUS_NONFINITE):
                raise ValueError('eligible capture has no original candidate')
            continue
        d = float(domain['offset_m'][i])
        if not math.isfinite(d) or d < 0:
            raise ValueError('candidate capture lacks finite nearest distance')
        r = max(10.0, d + 1.0)
        radius[i] = r
        x, y = float(domain['capture_e'][i]), float(domain['capture_n'][i])
        weights = np.zeros(b - a, np.float64)
        for j in range(a, b):
            interval = clipped_interval(x, y, seg[j], r)
            if interval is None:
                continue
            lo, hi = interval
            t0[j], t1[j] = lo, hi
            weights[j - a] = length[j] * (hi - lo)
            kind[j] = KIND_INTERVAL if hi > lo else KIND_TANGENT
        z[i] = math.fsum(float(w) for w in weights)
        if z[i] > 0:
            for j in range(a, b):
                if kind[j] != KIND_INTERVAL:
                    continue
                m = basis_moments(float(t0[j]), float(t1[j]))
                w = weights[j - a] / z[i]
                first[j] = (w * m[0], w * m[1])
                second[j] = (w * m[2], w * m[3], w * m[4])
        else:
            # Index-side projected measures are an exact point on the closest
            # original segment. Preserve the zero-measure exception explicitly.
            j = a
            t = float(domain['candidate_measure_m'][j]) / length[j]
            if not math.isfinite(t) or t < -1e-9 or t > 1 + 1e-9:
                raise ValueError('invalid atomic projected measure')
            t = min(1.0, max(0.0, t))
            t0[j] = t1[j] = t
            kind[j] = KIND_ATOMIC
            first[j] = (1 - t, t)
            second[j] = ((1 - t) ** 2, t * (1 - t), t * t)
            atomic[i] = True
    return dict(capture_id=np.asarray(ids), source_code=np.asarray(domain['source_code']),
                capture_track=np.asarray(domain['capture_track']), group_id=np.asarray(domain['group_id']),
                chunk_index=np.full(count, chunk_index, np.int32),
                source_row=np.arange(row_start, row_start + count, dtype=np.int64),
                status=np.asarray(domain['status']), nearest_offset_m=np.asarray(domain['offset_m'], np.float64),
                radius_m=radius, z_m=z, unresolved_connector=unresolved, atomic_fallback=atomic,
                candidate_ptr=ptr.copy(), source_segment_row=edge.astype(np.int32), u=u, v=v,
                t0=t0, t1=t1, kind=kind, first=first, second=second)


CHUNK_KEYS = ('capture_id', 'source_code', 'capture_track', 'group_id', 'capture_e',
              'capture_n', 'offset_m', 'status', 'candidate_ptr',
              'candidate_edge_index', 'candidate_offset_m', 'candidate_measure_m')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _proc_io() -> dict[str, int]:
    try:
        return {k: int(v) for line in Path('/proc/self/io').read_text().splitlines()
                for k, v in [line.split(':', 1)]}
    except OSError:
        return {}


def write_one_chunk(domain_root: Path, graph_root: Path, out: Path, chunk_index: int,
                    require_zero_unresolved: bool = False) -> dict:
    """Checkpointed single-chunk writer, for use only after national admission.

    This is deliberately single-chunk: no implicit national run or successor.
    The original complete/binding receipt and per-chunk checksum are checked
    before any output write. Existing verified outputs are reused unchanged.
    """
    t_start = time.monotonic()
    io_start = _proc_io()
    complete = json.loads((domain_root / 'complete.json').read_text())
    if complete.get('status') != 'complete' or not 0 <= chunk_index < int(complete['chunks']):
        raise ValueError('domain not complete or chunk outside national population')
    if require_zero_unresolved and int(complete['rows']) != 9_570_939:
        raise ValueError('new-union admission requires all 9,570,939 release captures')
    graph_manifest_path = graph_root / 'manifest.json'
    bound_graph = complete['binding']['graph_manifest']
    stat = graph_manifest_path.stat()
    if (str(graph_manifest_path) != bound_graph['path'] or stat.st_size != bound_graph['bytes'] or
            stat.st_mtime_ns != bound_graph['mtime_ns']):
        raise ValueError('graph manifest differs from bound national domain')
    graph_manifest = json.loads(graph_manifest_path.read_text())
    for name in ('segments.npy', 'nodes.npy'):
        if (graph_root / name).stat().st_size != graph_manifest['outputs'][name]['bytes']:
            raise ValueError(f'graph {name} size differs from bound manifest')
    source = domain_root / f'chunk_{chunk_index:05d}.npz'
    source_receipt = json.loads(source.with_suffix('.json').read_text())
    if source_receipt['binding'] != complete['binding'] or _sha256(source) != source_receipt['sha256']:
        raise ValueError('source chunk differs from bound national domain')
    result_path = out / source.name
    receipt_path = out / source.with_suffix('.json').name
    if result_path.exists() or receipt_path.exists():
        if not result_path.exists() or not receipt_path.exists():
            raise ValueError('partial existing output; diagnose before retry')
        saved = json.loads(receipt_path.read_text())
        if (saved.get('source_sha256') != source_receipt['sha256'] or
                saved.get('graph_manifest') != bound_graph or
                saved.get('sha256') != _sha256(result_path)):
            raise ValueError('existing output binding or checksum differs')
        if require_zero_unresolved and saved.get('unresolved_connectors') != 0:
            raise ValueError('existing moment chunk has unresolved new-union connectors')
        return saved
    with np.load(source, allow_pickle=False) as z:
        data = {k: z[k] for k in CHUNK_KEYS}
    segments = np.load(graph_root / 'segments.npy', mmap_mode='r', allow_pickle=False)
    nodes = np.load(graph_root / 'nodes.npy', mmap_mode='r', allow_pickle=False)
    if len(data['capture_id']) != source_receipt['rows']:
        raise ValueError('source row count differs from receipt')
    result = build_chunk(data, segments, chunk_index=chunk_index,
                         row_start=int(source_receipt['row_start']), n_nodes=len(nodes))
    latent = int(np.sum(result['status'] == STATUS_LATENT))
    if latent != int(np.sum(result['unresolved_connector'])):
        raise ValueError('latent/unresolved coverage differs in certified domain chunk')
    if require_zero_unresolved and latent:
        raise ValueError(f'new-union chunk {chunk_index} has {latent} unresolved connectors')
    nonempty = np.flatnonzero(np.diff(result['candidate_ptr']) > 0)
    mass = np.add.reduceat(result['first'].sum(axis=1), result['candidate_ptr'][:-1][nonempty])
    mass_error = float(np.max(np.abs(mass - 1.0))) if len(mass) else 0.0
    if mass_error > 1e-12 or np.any(result['second'] < -1e-14):
        raise ValueError('attachment moment normalization or positivity failed')
    outside_indices = np.flatnonzero(result['kind'] == KIND_OUTSIDE)
    outside_examples = []
    if len(outside_indices):
        capture_for_candidate = np.searchsorted(result['candidate_ptr'][1:], outside_indices, side='right')
        for j, i in zip(outside_indices[:8], capture_for_candidate[:8]):
            outside_examples.append(dict(candidate_record=int(j), source_segment_row=int(result['source_segment_row'][j]),
                                         capture_id=int(result['capture_id'][i]), radius_m=float(result['radius_m'][i]),
                                         projected_offset_m=float(data['candidate_offset_m'][j])))
    out.mkdir(parents=True, exist_ok=True)
    tmp = result_path.with_suffix('.tmp.npz')
    if tmp.exists():
        raise ValueError('partial temporary output; diagnose before retry')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **result)
    os.replace(tmp, result_path)
    receipt = dict(schema='bodily_attachment_moments/1', source=str(source),
                   source_sha256=source_receipt['sha256'],
                   graph_manifest=complete['binding']['graph_manifest'],
                   rows=len(result['capture_id']), row_start=int(source_receipt['row_start']),
                   candidate_records=len(result['source_segment_row']),
                   positive_intervals=int(np.sum(result['kind'] == KIND_INTERVAL)),
                   tangencies=int(np.sum(result['kind'] == KIND_TANGENT)),
                   outside=int(np.sum(result['kind'] == KIND_OUTSIDE)),
                   outside_examples=outside_examples,
                   atomic_fallbacks=int(np.sum(result['atomic_fallback'])),
                   unresolved_connectors=int(np.sum(result['unresolved_connector'])),
                   latent_connectors=latent, max_normalized_mass_error=mass_error,
                   bytes=result_path.stat().st_size, sha256=_sha256(result_path),
                   source_npz_bytes=source.stat().st_size,
                   indexed_segment_payload_bytes=len(result['source_segment_row']) * segments.dtype.itemsize,
                   wall_seconds=time.monotonic()-t_start,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   radius_rule='max(10 m, nearest offset + 1 m)',
                   arclength_rule='uniform physical metres, normalized once per capture',
                   node_index_rule='u/v are bound nodes.npy row indices; no further renumbering')
    io_end = _proc_io()
    receipt['process_io_delta'] = {k: io_end[k] - io_start[k] for k in io_start.keys() & io_end.keys()}
    receipt_tmp = receipt_path.with_suffix('.json.tmp')
    receipt_tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    os.replace(receipt_tmp, receipt_path)
    return receipt


def write_all_chunks(domain_root: Path, graph_root: Path, out: Path,
                     workers: int, max_output_bytes: int,
                     require_zero_unresolved: bool = False) -> dict:
    """Bounded concurrent producer; one attempt per chunk, no blind retries."""
    if not 1 <= workers <= 4 or max_output_bytes <= 0:
        raise ValueError('workers must be 1..4 and output byte allowance positive')
    complete = json.loads((domain_root / 'complete.json').read_text())
    if complete.get('status') != 'complete' or int(complete['chunks']) <= 0 or complete['rows'] != 9_570_939:
        raise ValueError('national source domain differs from certified binding')
    started = time.monotonic()
    todo = iter(range(int(complete['chunks'])))
    receipts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = {}
        for _ in range(workers):
            i = next(todo, None)
            if i is not None:
                running[pool.submit(write_one_chunk, domain_root, graph_root, out, i,
                                    require_zero_unresolved)] = i
        failure = None
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                i = running.pop(future)
                try:
                    receipt = future.result()
                    receipts[i] = receipt
                    print(json.dumps(dict(chunk=i, rows=receipt['rows'],
                                          candidates=receipt['candidate_records'],
                                          bytes=receipt['bytes'], seconds=receipt.get('wall_seconds'),
                                          status='complete')), flush=True)
                    if sum(v['bytes'] for v in receipts.values()) > max_output_bytes:
                        failure = RuntimeError('persisted moment output exceeded admitted byte allowance')
                except Exception as exc:
                    failure = RuntimeError(f'chunk {i} failed; preserve partial files and diagnose: {exc}')
                if failure is None:
                    nxt = next(todo, None)
                    if nxt is not None:
                        running[pool.submit(write_one_chunk, domain_root, graph_root, out, nxt,
                                            require_zero_unresolved)] = nxt
            if failure is not None:
                for future in running:
                    future.cancel()
                raise failure
    n_chunks=int(complete['chunks'])
    ordered = [receipts[i] for i in range(n_chunks)]
    unresolved_total=sum(r['unresolved_connectors'] for r in ordered)
    if sum(r['rows'] for r in ordered) != complete['rows']:
        raise ValueError('national row coverage differs')
    if require_zero_unresolved and unresolved_total:
        raise ValueError(f'new-union national moments have {unresolved_total} unresolved connectors')
    if (ordered[0]['row_start'] != 0 or
            ordered[-1]['row_start']+ordered[-1]['rows'] != complete['rows'] or
            any(ordered[i]['row_start'] + ordered[i]['rows'] != ordered[i + 1]['row_start']
                for i in range(n_chunks-1))):
        raise ValueError('source row namespace has a gap or overlap')
    result = dict(schema='bodily_attachment_moments_national/1', status='complete',
                  domain_binding=complete['binding'], graph_manifest=complete['binding']['graph_manifest'],
                  output_dir=str(out), chunks=n_chunks, rows=complete['rows'],
                  candidates=sum(r['candidate_records'] for r in ordered),
                  positive_intervals=sum(r['positive_intervals'] for r in ordered),
                  tangencies=sum(r['tangencies'] for r in ordered),
                  outside=sum(r['outside'] for r in ordered),
                  atomic_fallbacks=sum(r['atomic_fallbacks'] for r in ordered),
                  unresolved_connectors=unresolved_total,
                  latent_connectors=sum(r['latent_connectors'] for r in ordered),
                  zero_unresolved_required=require_zero_unresolved,
                  source_npz_bytes=sum(r.get('source_npz_bytes', 0) for r in ordered),
                  indexed_segment_payload_bytes=sum(r.get('indexed_segment_payload_bytes', 0) for r in ordered),
                  output_npz_bytes=sum(r['bytes'] for r in ordered),
                  max_chunk_mass_error=max(r['max_normalized_mass_error'] for r in ordered),
                  max_worker_peak_rss_kib=max(r.get('peak_rss_kib', 0) for r in ordered),
                  wall_seconds=time.monotonic()-started,
                  process_io_delta_sum={k: sum(r.get('process_io_delta', {}).get(k, 0) for r in ordered)
                                        for k in ('rchar', 'wchar', 'read_bytes', 'write_bytes')},
                  source_chunk_sha256=[r['source_sha256'] for r in ordered],
                  output_chunk_sha256=[r['sha256'] for r in ordered],
                  outside_examples=[e for r in ordered for e in r.get('outside_examples', [])][:24],
                  protected_score_payloads_read=False)
    if result['output_npz_bytes'] > max_output_bytes:
        raise ValueError('national output exceeds admitted byte allowance')
    temp = out / 'complete.json.tmp'
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    os.replace(temp, out / 'complete.json')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain-root', type=Path, required=True)
    parser.add_argument('--graph-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--chunk-index', type=int)
    mode.add_argument('--all-chunks', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--max-output-bytes', type=int, default=4_000_000_000)
    parser.add_argument('--require-zero-unresolved', action='store_true')
    parser.add_argument('--write', action='store_true', help='explicitly admit this one chunk write')
    args = parser.parse_args()
    if not args.write:
        parser.error('single-chunk persistence requires --write after resource admission')
    if args.all_chunks:
        result = write_all_chunks(args.domain_root, args.graph_root, args.out,
                                  args.workers, args.max_output_bytes,
                                  args.require_zero_unresolved)
    else:
        result = write_one_chunk(args.domain_root, args.graph_root, args.out, args.chunk_index,
                                 args.require_zero_unresolved)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
