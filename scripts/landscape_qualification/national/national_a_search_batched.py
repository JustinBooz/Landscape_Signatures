"""Parity-gated, query-batched scheduler for the frozen national A retrieval.

The reviewed retrieval module owns eligibility, exact distances, ranking,
controls, index/qualification bindings and the public chunk schema. This
scheduler only changes how independent HNSW queries reach each frozen depth.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

try:
    from . import national_a_retrieval as r
except ImportError:
    import national_a_retrieval as r

HERE = Path(__file__).resolve()
ADDENDUM = HERE.parents[3] / 'v2/package_a_national_retrieval_support_addendum_20261231.md'
SCHEMA = 'national_a_batch_parity/1'
RUN_SCHEMA = 'national_a_batch_search_run/1'


def query_rows(data, rows: np.ndarray, channel: str) -> np.ndarray:
    rows = np.asarray(rows, np.int64)
    return rows if channel == 'local' else rows[data.support[rows]]


def batched_approximate(data, queries: np.ndarray, channel: str, family: int, index,
                        *, depths: tuple[int, ...], batch_queries: int) -> dict[int, dict]:
    """Replay each scalar depth/early-stop decision with one index search per batch.

    No search calls overlap. efSearch changes only between completed batch calls.
    Candidate filtering and float64 reranking are exactly the reviewed routines.
    """
    queries = np.asarray(queries, np.int64)
    if len(np.unique(queries)) != len(queries) or batch_queries < 1:
        raise ValueError('Batch queries must be unique and batch size positive')
    if not len(queries):
        return {}
    faiss = r.require_faiss()
    base = faiss.downcast_index(index.index)
    result: dict[int, dict] = {}
    traces: dict[int, list] = {int(q): [] for q in queries}
    active = queries
    for depth in depths:
        next_active = []
        base.hnsw.efSearch = int(depth)
        for offset in range(0, len(active), batch_queries):
            block = active[offset:offset + batch_queries]
            qvecs = data.vector(channel, block)
            vectors = np.ascontiguousarray(qvecs.astype(np.float32))
            _, ids = index.search(vectors, int(depth))
            if ids.shape != (len(block), int(depth)):
                raise ValueError('HNSW batch output shape differs')
            for local, query in enumerate(block):
                found = np.asarray(ids[local], np.int64)
                found = np.unique(found[found >= 0])
                traces[int(query)].append([int(depth), found.tolist()])
                valid = found[r.eligible(data, int(query), found)]
                dist = r.exact_distances(qvecs[local], data.vector(channel, valid)) if len(valid) else np.empty(0)
                raw, diverse = r.rank_lists(data, valid, dist)
                result[int(query)] = {'raw': raw, 'diverse': diverse,
                                      'candidate_count': len(found),
                                      'eligible_candidate_count': len(valid),
                                      'search_depth': int(depth),
                                      'raw_shortfall': r.K - len(raw),
                                      'diversity_shortfall': r.K - len(diverse),
                                      '_candidate_trace': traces[int(query)]}
                if len(raw) != r.K or len(diverse) != r.K:
                    next_active.append(int(query))
        active = np.asarray(next_active, np.int64)
        if not len(active):
            break
    return result


def admission(data, out: Path, panel: dict, original_rows: np.ndarray) -> tuple[dict, str, dict]:
    path = out / 'qualification.json'
    receipt = json.loads(path.read_text())
    qualification_sha = r.sha256(path)
    if receipt.get('schema') != 'national_a_recall/1' or not receipt.get('admitted') or \
            receipt.get('binding_sha256') != data.binding_sha or \
            receipt.get('panel_ids_sha256') != panel['panel_ids_sha256'] or \
            receipt.get('index_hashes') != r.index_hashes(out) or \
            not all(x.get('pass') for x in receipt.get('gates', {}).values()) or \
            len(receipt.get('gates', {})) != 4:
        raise ValueError('Batched operation requires admitted, bound recall qualification')
    depths = tuple(receipt['depths'])
    if not depths or any(int(x) != x or x < 1 for x in depths) or tuple(sorted(depths)) != depths:
        raise ValueError('Frozen qualification depths differ')
    if not np.all(data.support[original_rows]):
        raise ValueError('Original parity panel includes unsupported context query')
    supplement_panel_path = out / 'unsupported_panel.json'
    supplement_qual_path = out / 'unsupported_qualification.json'
    supplement_panel = json.loads(supplement_panel_path.read_text())
    supplement_qual = json.loads(supplement_qual_path.read_text())
    supplement_panel_sha = r.sha256(supplement_panel_path)
    supplement_qual_sha = r.sha256(supplement_qual_path)
    original_panel_sha = r.sha256(out / 'panel.json')
    addendum_sha = r.sha256(ADDENDUM)
    panel_ids = np.asarray(supplement_panel.get('panel_ids', []), np.int64)
    if supplement_panel.get('schema') != 'national_a_unsupported_panel/1' or \
            supplement_panel.get('binding_sha256') != data.binding_sha or \
            supplement_panel.get('original_panel_sha256') != original_panel_sha or \
            supplement_panel.get('addendum_sha256') != addendum_sha or \
            supplement_panel.get('support_label') != -1 or \
            panel_ids.ndim != 1 or not 1 <= len(panel_ids) <= 48 or \
            np.any(np.diff(panel_ids) <= 0) or \
            supplement_panel.get('panel_ids_sha256') != hashlib.sha256(panel_ids.tobytes()).hexdigest():
        raise ValueError('Unsupported panel binding or roster differs')
    positions = np.searchsorted(data.ids, panel_ids)
    if np.any(positions >= data.n) or not np.array_equal(data.ids[positions], panel_ids) or \
            np.any(data.support[positions]) or np.intersect1d(positions, original_rows).size:
        raise ValueError('Unsupported panel has absent, supported or duplicate original queries')
    if supplement_qual.get('schema') != 'national_a_unsupported_recall/1' or \
            supplement_qual.get('status') != 'complete' or not supplement_qual.get('admitted') or \
            supplement_qual.get('binding_sha256') != data.binding_sha or \
            supplement_qual.get('panel_sha256') != supplement_panel_sha or \
            supplement_qual.get('panel_ids_sha256') != supplement_panel['panel_ids_sha256'] or \
            supplement_qual.get('original_panel_sha256') != original_panel_sha or \
            supplement_qual.get('addendum_sha256') != addendum_sha or \
            supplement_qual.get('depths') != list(depths) or \
            supplement_qual.get('index_hashes') != receipt['index_hashes'] or \
            set(supplement_qual.get('gates', {})) != {'local_raw', 'local_diversity'} or \
            not all(g.get('pass') for g in supplement_qual['gates'].values()):
        raise ValueError('Unsupported local recall qualification is incomplete or unbound')
    supplement = {'panel': supplement_panel, 'panel_sha256': supplement_panel_sha,
                  'rows': positions, 'qualification': supplement_qual,
                  'qualification_sha256': supplement_qual_sha,
                  'original_panel_sha256': original_panel_sha,
                  'addendum_sha256': addendum_sha}
    return receipt, qualification_sha, supplement


def parity_binding(data, out: Path, panel: dict, qualification: dict,
                   qualification_sha: str, supplement: dict, *, threads: int, batch_queries: int) -> dict:
    return {'schema': SCHEMA, 'status': 'pass',
            'binding_sha256': data.binding_sha,
            'anchor_ids_sha256': data.binding['anchor_ids_sha256'],
            'panel_ids_sha256': panel['panel_ids_sha256'],
            'qualification_sha256': qualification_sha,
            'unsupported_panel_sha256': supplement['panel_sha256'],
            'unsupported_panel_ids_sha256': supplement['panel']['panel_ids_sha256'],
            'unsupported_qualification_sha256': supplement['qualification_sha256'],
            'unsupported_addendum_sha256': supplement['addendum_sha256'],
            'index_hashes': r.index_hashes(out),
            'retrieval_code_sha256': r.sha256(Path(r.__file__)),
            'batch_code_sha256': r.sha256(HERE),
            'depths': list(qualification['depths']),
            'threads': threads, 'batch_queries': batch_queries}


class RecordingIndex:
    """Trace scalar HNSW candidates without changing the reviewed algorithm."""

    def __init__(self, index):
        self._index = index
        self.index = index.index
        self.trace = []

    def search(self, vectors, depth):
        distances, ids = self._index.search(vectors, depth)
        if ids.shape != (1, int(depth)):
            raise ValueError('Scalar HNSW output shape differs')
        found = np.unique(np.asarray(ids[0], np.int64)[np.asarray(ids[0]) >= 0])
        self.trace.append([int(depth), found.tolist()])
        return distances, ids


def parity(data, indexes: dict, panel_rows: np.ndarray, out: Path, panel: dict,
           qualification: dict, qualification_sha: str, supplement: dict, *, threads: int,
           batch_queries: int) -> dict:
    expected = parity_binding(data, out, panel, qualification, qualification_sha, supplement,
                              threads=threads, batch_queries=batch_queries)
    path = out / 'batch_parity.json'
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != expected:
            raise ValueError('Frozen batch parity receipt differs')
        return existing
    depths = tuple(qualification['depths'])
    compared = 0
    for channel in ('local', 'context500'):
        queries = (np.sort(np.concatenate((panel_rows, supplement['rows'])))
                   if channel == 'local' else panel_rows)
        if not len(queries):
            raise ValueError(f'Frozen parity panel lacks {channel} queries')
        for family in range(3):
            index = indexes[channel, family]
            # Scalar first; no concurrent efSearch mutation. Then batch.
            scalar = {}
            scalar_traces = {}
            for q in queries:
                recorder = RecordingIndex(index)
                scalar[int(q)] = r.approximate(data, int(q), channel, family,
                                               recorder, depths=depths)
                scalar_traces[int(q)] = recorder.trace
            batch = batched_approximate(data, queries, channel, family, index,
                                        depths=depths, batch_queries=batch_queries)
            if set(scalar) != set(batch):
                raise ValueError('Batch parity query set differs')
            for q in queries:
                q = int(q)
                if scalar_traces[q] != batch[q]['_candidate_trace']:
                    raise ValueError(f'Batch parity {channel}/{family}/{q} candidate IDs/depths differ')
                for key in ('candidate_count', 'eligible_candidate_count', 'search_depth',
                            'raw_shortfall', 'diversity_shortfall'):
                    if scalar[q][key] != batch[q][key]:
                        raise ValueError(f'Batch parity {channel}/{family}/{q}/{key} differs')
                qvec = data.vector(channel, np.asarray([q], np.int64))[0]
                for key in ('raw', 'diverse'):
                    a, b = scalar[q][key], batch[q][key]
                    if not np.array_equal(a, b) or not np.array_equal(data.ids[a], data.ids[b]):
                        raise ValueError(f'Batch parity {channel}/{family}/{q}/{key} IDs differ')
                    da = r.exact_distances(qvec, data.vector(channel, a)) if len(a) else np.empty(0)
                    db = r.exact_distances(qvec, data.vector(channel, b)) if len(b) else np.empty(0)
                    if not np.array_equal(da, db):
                        raise ValueError(f'Batch parity {channel}/{family}/{q}/{key} L2 differs')
                compared += 1
    if not compared:
        raise ValueError('Empty parity panel')
    r.atomic_json(path, expected)
    return expected


def checked_parity(data, out: Path, panel: dict, qualification: dict,
                   qualification_sha: str, supplement: dict, *, threads: int,
                   batch_queries: int) -> tuple[dict, str]:
    path = out / 'batch_parity.json'
    expected = parity_binding(data, out, panel, qualification, qualification_sha, supplement,
                              threads=threads, batch_queries=batch_queries)
    if not path.exists() or json.loads(path.read_text()) != expected:
        raise ValueError('Countrywide batched search requires bound scalar/batch parity')
    return expected, r.sha256(path)


def freeze_run(data, out: Path, panel: dict, qualification_sha: str,
               parity_sha: str, supplement: dict, query_chunk: int) -> tuple[dict, str]:
    # This is the original viewer-consumed run receipt and an additional batched
    # binding. Neither may be silently rewritten on resume.
    original = r.freeze_search_run(data, out / 'search_run.json', panel,
                                   qualification_sha, query_chunk)
    run = {'schema': RUN_SCHEMA, 'binding_sha256': data.binding_sha,
           'original_run_sha256': r.sha256(out / 'search_run.json'),
           'qualification_sha256': qualification_sha, 'parity_sha256': parity_sha,
           'unsupported_panel_sha256': supplement['panel_sha256'],
           'unsupported_qualification_sha256': supplement['qualification_sha256'],
           'batch_code_sha256': r.sha256(HERE),
           'query_chunk_size': query_chunk, 'query_count': data.n,
           'chunk_count': original['chunk_count']}
    path = out / 'batch_search_run.json'
    if path.exists():
        if json.loads(path.read_text()) != run:
            raise ValueError('Batched search run binding differs')
    else:
        r.atomic_json(path, run)
    return run, r.sha256(path)


def search_chunk(data, indexes: dict, rows: np.ndarray, out: Path,
                 panel: dict, qualification: dict, qualification_sha: str,
                 supplement: dict, support_labels: np.ndarray, pools: dict, *, chunk_index: int,
                 query_chunk: int, batch_queries: int, run_sha: str) -> None:
    if not qualification.get('admitted') or not supplement['qualification'].get('admitted') or \
            qualification.get('index_hashes') != r.index_hashes(out.parent.parent) or \
            supplement['qualification'].get('index_hashes') != qualification.get('index_hashes'):
        raise ValueError('Both bound recall qualifications required for batch chunk')
    span = r.search_chunk_binding(data, chunk_index, query_chunk)
    if not np.array_equal(rows, np.arange(span['start'], span['stop'])):
        raise ValueError('Batch chunk query span differs')
    records = []
    depths = tuple(qualification['depths'])
    for channel in ('local', 'context500'):
        eligible_rows = query_rows(data, rows, channel)
        approximations = {family: batched_approximate(data, eligible_rows, channel, family,
                              indexes[channel, family], depths=depths,
                              batch_queries=batch_queries) for family in range(3)}
        for query in eligible_rows:
            query = int(query)
            qvec = data.vector(channel, np.asarray([query], np.int64))[0]
            for family in range(3):
                result = approximations[family][query]
                control = r.controls(data, query, family, support_labels, channel, pools)
                control_rows = control['rows']
                control_distance = r.exact_distances(qvec, data.vector(channel, control_rows)) if len(control_rows) else []
                for list_type in ('raw', 'diverse'):
                    selected = result[list_type]
                    distances = r.exact_distances(qvec, data.vector(channel, selected)) if len(selected) else []
                    records.append({'query_id': int(data.ids[query]), 'channel': channel,
                                    'query_source_code': int(data.meta['source_code'][query]),
                                    'query_track': int(data.meta['capture_track'][query]),
                                    'target_family': r.FAMILIES[family], 'list': list_type,
                                    'partner_ids': data.ids[selected].astype(int).tolist(),
                                    'partner_source_codes': data.meta['source_code'][selected].astype(int).tolist(),
                                    'exact_l2': np.asarray(distances, float).tolist(),
                                    'candidate_count': result['candidate_count'],
                                    'eligible_candidate_count': result['eligible_candidate_count'],
                                    'search_depth': result['search_depth'],
                                    'list_shortfall': r.K - len(selected),
                                    'controls': data.ids[control_rows].astype(int).tolist(),
                                    'control_exact_l2': np.asarray(control_distance, float).tolist(),
                                    'control_available_exact': control['available_exact'],
                                    'control_unique': control['unique'],
                                    'control_repeated': control['repeated'],
                                    'control_draws': control['draws'],
                                    'control_censored': control['censored'],
                                    'control_seed': r.SEED,
                                    'support_label': int(support_labels[query]),
                                    'energy_distance': None})
    r.atomic_json(out, {'schema': 'national_a_search_chunk/1',
                        'binding_sha256': data.binding_sha,
                        'panel_ids_sha256': panel['panel_ids_sha256'],
                        'qualification_sha256': qualification_sha,
                        'batch_run_sha256': run_sha, **span, 'records': records})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('parity', 'search', 'status'))
    parser.add_argument('--materialized', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--query-chunk', type=int, default=128)
    parser.add_argument('--batch-queries', type=int, default=128)
    parser.add_argument('--chunk', type=int, default=None)
    args = parser.parse_args()
    if not (1 <= args.threads <= 8 and 1 <= args.query_chunk <= 2048 and 1 <= args.batch_queries <= 128):
        parser.error('threads 1..8, query chunk 1..2048, batch queries 1..128 required')
    data = r.Materialized(args.materialized, vectors=False)
    panel, panel_rows = r.checked_panel(data, args.out / 'panel.json')
    if args.stage == 'status':
        print(json.dumps({'parity': (args.out / 'batch_parity.json').exists(),
                          'batch_run': (args.out / 'batch_search_run.json').exists(),
                          'search_chunks': len(list((args.out / 'search_chunks').glob('chunk_*.json')))}))
        return
    # Metadata/qualification binding is checked before opening vectors.
    qualification, qualification_sha, supplement = admission(data, args.out, panel, panel_rows)
    data.open_vectors()
    lock_path = args.out / 'batched_search.lock'
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another batched search/parity job owns the output') from exc
        r.require_faiss().omp_set_num_threads(args.threads)
        indexes = r.load_indexes(data, args.out, panel, threads=args.threads)
        if args.stage == 'parity':
            result = parity(data, indexes, panel_rows, args.out, panel, qualification,
                            qualification_sha, supplement, threads=args.threads,
                            batch_queries=args.batch_queries)
            print(json.dumps(result, sort_keys=True))
            return
        _, parity_sha = checked_parity(data, args.out, panel, qualification,
                                       qualification_sha, supplement, threads=args.threads,
                                       batch_queries=args.batch_queries)
        _, run_sha = freeze_run(data, args.out, panel, qualification_sha,
                                parity_sha, supplement, args.query_chunk)
        labels, _ = r.support_strata(data)
        pools = r.control_pools(data, labels)
        n_chunks = math.ceil(data.n / args.query_chunk)
        chunks = range(n_chunks) if args.chunk is None else (args.chunk,)
        started, io0, completed_now = time.monotonic(), r.process_io(), 0
        completed_total = len(list((args.out / 'search_chunks').glob('chunk_*.json')))
        for chunk in chunks:
            if not 0 <= chunk < n_chunks:
                parser.error('Chunk out of range')
            span = r.search_chunk_binding(data, chunk, args.query_chunk)
            target = args.out / 'search_chunks' / f'chunk_{chunk:06d}.json'
            if target.exists():
                existing = json.loads(target.read_text())
                if existing.get('binding_sha256') != data.binding_sha or \
                        existing.get('panel_ids_sha256') != panel['panel_ids_sha256'] or \
                        existing.get('qualification_sha256') != qualification_sha or \
                        existing.get('batch_run_sha256') != run_sha:
                    raise ValueError(f'Stale batch search chunk {target}')
                r.check_search_chunk_binding(existing, span)
                continue
            rows = np.arange(span['start'], span['stop'])
            search_chunk(data, indexes, rows, target, panel, qualification,
                         qualification_sha, supplement, labels, pools, chunk_index=chunk,
                         query_chunk=args.query_chunk, batch_queries=args.batch_queries,
                         run_sha=run_sha)
            completed_now += 1
            completed_total += 1
            elapsed = time.monotonic() - started
            progress = {'schema': 'national_a_batch_search_progress/1',
                        'binding_sha256': data.binding_sha,
                        'batch_run_sha256': run_sha,
                        'target_chunks': n_chunks, 'completed_chunks': completed_total,
                        'completed_this_attempt': completed_now,
                        'elapsed_seconds_this_attempt': elapsed,
                        'estimated_remaining_seconds': elapsed * max(0, n_chunks - chunk - 1) / completed_now if args.chunk is None else None,
                        'process_io_start': io0, 'process_io_now': r.process_io(),
                        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        'last_chunk': chunk, 'last_chunk_bytes': target.stat().st_size}
            r.atomic_json(args.out / 'batch_search_progress.json', progress)
            print(json.dumps({k: progress[k] for k in ('completed_chunks', 'target_chunks',
                                                       'last_chunk', 'elapsed_seconds_this_attempt',
                                                       'estimated_remaining_seconds')}), flush=True)


if __name__ == '__main__':
    main()
