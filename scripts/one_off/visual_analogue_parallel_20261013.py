#!/usr/bin/env python3
"""Resume the unchanged visual-analogue instrument with parallel CPU summaries.

The original producer remains the geometry and resume-identity authority. This
executor only partitions independent query rows for its original summarize().
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import visual_analogue_dispersion_20261013 as instrument


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def snapshot(out):
    return [{'file': str(p.relative_to(out)), 'receipt_sha256': sha(p),
             'output_sha256': json.loads(p.read_text())['sha256']}
            for p in sorted((out/'parts').glob('[0-9][0-9][0-9].json'))]


def make_parallel(original, pool, workers):
    def parallel(indices, d2, reference, random_d2):
        if len(indices) <= 32:
            return original(indices, d2, reference, random_d2)
        edges = np.linspace(0, len(indices), min(workers, len(indices))+1, dtype=int)
        futures = [pool.submit(original, indices[a:b], d2[a:b], reference, random_d2[a:b])
                   for a, b in zip(edges[:-1], edges[1:])]
        pieces = [f.result() for f in futures]
        keys = tuple(pieces[0])
        if any(tuple(p) != keys for p in pieces):
            raise ValueError('Parallel summary fields differ across query batches')
        return {key: np.concatenate([p[key] for p in pieces], axis=0) for key in keys}
    return parallel


def parity_and_timing(out, original, parallel, batch):
    receipts = sorted((out/'parts').glob('[0-9][0-9][0-9].json'))
    if not receipts:
        raise ValueError('A completed original shard is required for executor parity')
    receipt = json.loads(receipts[0].read_text())
    match_path = out/'parts'/receipt['matches_file']
    if sha(match_path) != receipt['matches_sha256']:
        raise ValueError('Completed source matches changed')
    with np.load(match_path) as z:
        indices = z['reference_row']; distances = z['distance_squared'].astype(np.float64)
    supported = np.flatnonzero((indices[:, :32]>=0).all(1))[:batch]
    if not len(supported):
        raise ValueError('No supported batch available for parity')
    indices = indices[supported]; distances = distances[supported]
    reference = pd.read_parquet(out/'prepared/reference.parquet')
    # A positive fixed baseline tests the row-local implementation without another
    # profile scan. This comparison does not reinterpret stored match confidence.
    baseline = np.ones(len(indices), np.float64)
    expected = original(indices, distances, reference, baseline)
    observed = parallel(indices, distances, reference, baseline)
    if tuple(expected) != tuple(observed):
        raise ValueError('Executor changed summary fields')
    for key in expected:
        if not np.array_equal(expected[key], observed[key], equal_nan=True):
            raise ValueError('Executor changed summary values: '+key)
    times = {'sequential': [], 'parallel': []}
    for _ in range(3):
        for label, function in [('sequential', original), ('parallel', parallel)]:
            start = time.perf_counter()
            function(indices, distances, reference, baseline)
            times[label].append(time.perf_counter()-start)
    return {'passed': True, 'source_receipt': str(receipts[0].relative_to(out)),
            'source_receipt_sha256': sha(receipts[0]), 'queries': len(indices),
            'fields': list(expected), 'comparison': 'Exact element equality, including NaN positions, for every summary field.',
            'timing_seconds': times,
            'median_speedup': float(np.median(times['sequential'])/np.median(times['parallel'])),
            'note': 'Independent rows only; recorded distances reused. Positive constant baseline for executor equivalence, not a new metric evaluation.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=instrument.OUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        raise ValueError('Worker and thread counts must be positive')
    out = args.output; inputs_path = out/'INPUTS.json'
    inputs = json.loads(inputs_path.read_text()); binding_sha = sha(inputs_path)
    original_path = Path(instrument.__file__)
    if sha(original_path) != inputs['source_sha256']:
        raise ValueError('Original producer no longer matches bound source identity')
    if args.batch != inputs['batch']:
        raise ValueError('Preserve the original GPU query batch and resume identity')
    original = instrument.summarize
    import torch
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads), ThreadPoolExecutor(max_workers=args.workers) as pool:
        parallel = make_parallel(original, pool, args.workers)
        before = snapshot(out)
        check = parity_and_timing(out, original, parallel, args.batch)
        execution = {'schema': 'visual-analogue-parallel-executor-v1',
            'executor': str(Path(__file__).resolve()), 'executor_sha256': sha(__file__),
            'original_producer': str(original_path.resolve()), 'original_source_sha256': sha(original_path),
            'original_inputs_sha256': binding_sha, 'workers': args.workers,
            'gpu_batch': args.batch, 'cpu_threads': args.threads,
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'completed_before': before, 'parity_and_timing': check,
            'method': 'Partition each summary batch into four contiguous query ranges, call unchanged original summarize concurrently, concatenate in original row order. GPU search and original run are unchanged.',
            'status': 'check_only' if args.check_only else 'running'}
        if args.check_only:
            save(out/'ACCELERATION_CHECK.json', execution)
            print(json.dumps({'check_only': True, 'parity': check}, indent=2), flush=True)
            return
        receipt_path = out/'ACCELERATION.json'
        if receipt_path.exists():
            old = json.loads(receipt_path.read_text())
            execution['previous_executions'] = old.get('previous_executions', []) + [{k:v for k,v in old.items() if k!='previous_executions'}]
        save(receipt_path, execution)
        instrument.summarize = parallel
        try:
            instrument.run(out, batch=args.batch)
            if sha(inputs_path) != binding_sha or sha(original_path) != inputs['source_sha256']:
                raise ValueError('Original identity changed during accelerated execution')
            after = snapshot(out)
            old_names = {p['file'] for p in before}
            after_map = {p['file']:p for p in after}
            if any(after_map.get(p['file']) != p for p in before):
                raise ValueError('Previously completed receipts changed')
            execution['completed_by_executor'] = [p for p in after if p['file'] not in old_names]
            execution['status'] = 'complete'
        except BaseException as error:
            execution['status'] = 'failed_or_interrupted'
            execution['error'] = repr(error)
            raise
        finally:
            instrument.summarize = original
            execution['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
            save(receipt_path, execution)


if __name__ == '__main__':
    main()
