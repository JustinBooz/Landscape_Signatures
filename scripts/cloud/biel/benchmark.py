"""Bounded destination training benchmark; never called during local preparation.

Run under the destination GPU allocation after full checksum verification. Uses
the real grid, frozen data/split/config and batch size; produces a resumable fit
checkpoint, not an empirical-validation receipt or a performance extrapolation.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import pandas as pd
import torch
from common import digest, save_json, verified_manifest
from train_cloud import fit


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--config', default='baseline64.json')
    ap.add_argument('--batches', type=int, default=20)
    a = ap.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable; no benchmark run')
    if a.batches < 2: raise SystemExit('benchmark needs at least two batches')
    man = verified_manifest(a.bundle)
    spec = json.loads((a.bundle / 'tensors.json').read_text())
    T = {k: np.load(a.bundle / p, mmap_mode='r') for k, p in spec.items()}
    part = pd.read_parquet(a.bundle / 'metadata/partition.parquet')
    if not np.array_equal(part.global_index, T['global_index']): raise SystemExit('partition identity mismatch')
    cfg = json.loads((a.bundle / 'configs' / a.config).read_text())
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    fit(T, np.flatnonzero(part.split == 'train'), np.flatnonzero(part.split == 'val'), cfg,
        a.bundle / 'source/place_model', a.out / 'fit', digest(man), device='cuda',
        stop_after_batches=a.batches)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    save_json(a.out / f'benchmark-{time.time_ns()}.json', dict(
        status='benchmark_only', seconds_including_initialization_vocabulary_and_checkpoint=seconds,
        requested_batches=a.batches, batch_size=cfg['batch'], grid=man['grid'],
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        empirical_validation='not_run', manifest=digest(man)))
