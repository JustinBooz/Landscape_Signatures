#!/usr/bin/env python
"""Resume native region arm with exact s44 tests and parallel null scheduling."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO/'scripts/one_off'),str(REPO/'graph_pipeline'),str(REPO/'v2/partition')]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['vitl','7b'])
    ap.add_argument('stage',choices=['regions'])
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310':
        raise RuntimeError('Physical GPU 1 UUID is required')
    os.environ['NATIVE_NULL_WORKERS']=str(a.workers)
    os.environ['NATIVE_NULL_DEVICE']='cuda:0'
    import parallel_native_analyse as P
    import s44_content_regions as S
    P.install()
    from sparse_refine_native import refine_boundaries
    S.refine_boundaries=refine_boundaries
    mod=importlib.import_module('vitl_region_discovery' if a.arm=='vitl' else 'native_7b_region_discovery')
    root=mod.ROOT
    os.environ['NATIVE_NULL_CACHE_DIR']=str(root/'null_draw_checkpoints_v1')
    info={'scheduler_sha256':hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest(),
          'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'gpu_sampler_sha256':hashlib.sha256((REPO/'scripts/one_off/gpu_native_region_runner.py').read_bytes()).hexdigest(),
          'sparse_refiner_sha256':hashlib.sha256((REPO/'scripts/one_off/sparse_refine_native.py').read_bytes()).hexdigest(),
          'workers':a.workers,'device_uuid':os.environ['CUDA_VISIBLE_DEVICES'],
          'scientific_change':'none: same 200 smooth-field draws, Ward, boundary contrast and size-bin thresholds; eligible boundary distances only; per-seed atomic null checkpoints'}
    note=root/'parallel_null_execution.json'
    if note.exists() and json.loads(note.read_text())!=info:
        raise RuntimeError('Interrupted parallel stage used different execution code')
    if not note.exists(): mod.save(note,info)
    print(f'PARALLEL NULLS: {a.workers} workers on physical GPU 1; sampler sha {info["gpu_sampler_sha256"]}',flush=True)
    sys.argv=[str(Path(mod.__file__)),a.stage]
    mod.main()


if __name__=='__main__':main()
