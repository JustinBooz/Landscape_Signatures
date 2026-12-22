#!/usr/bin/env python
"""iso_region_runner — the parallel null scheduler of `parallel_native_region_runner.py` (same scheduler, sampler and sparse
refiner, same 200 smooth-field draws, Ward, boundary contrast and size-bin thresholds) bound to an isolated-signal arm through
`iso_region_discovery.bind()`. Physical GPU 1 (the 4090) is required, as in the original runner. ISO_ARM selects the arm."""
import hashlib, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts/one_off'), str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition')]


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['regions']); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != 'GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310':
        raise RuntimeError('Physical GPU 1 UUID is required')
    os.environ['NATIVE_NULL_WORKERS'] = str(a.workers)
    os.environ['NATIVE_NULL_DEVICE'] = 'cuda:0'
    import parallel_native_analyse as P
    import s44_content_regions as S
    P.install()
    from sparse_refine_native import refine_boundaries
    S.refine_boundaries = refine_boundaries
    import iso_region_discovery as W
    mod = W.bind()
    root = mod.ROOT
    os.environ['NATIVE_NULL_CACHE_DIR'] = str(root / 'null_draw_checkpoints_v1')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    info = {'scheduler_sha256': sha(P.__file__), 'runner_sha256': sha(__file__), 'wrapper_sha256': sha(W.__file__),
            'gpu_sampler_sha256': sha(REPO / 'scripts/one_off/gpu_native_region_runner.py'),
            'sparse_refiner_sha256': sha(REPO / 'scripts/one_off/sparse_refine_native.py'),
            'workers': a.workers, 'device_uuid': os.environ['CUDA_VISIBLE_DEVICES'], 'arm': W.ARM, 'variant': W.VARIANT,
            'scientific_change': 'none: the registered discovery on the arm view; same draws, Ward, boundary contrast and size-bin thresholds'}
    note = root / 'parallel_null_execution.json'
    if note.exists() and json.loads(note.read_text()) != info:
        raise RuntimeError('Interrupted parallel stage used different execution code')
    if not note.exists(): mod.save(note, info)
    print(f'PARALLEL NULLS ({W.VARIANT}): {a.workers} workers on physical GPU 1; sampler sha {info["gpu_sampler_sha256"]}', flush=True)
    sys.argv = [str(Path(mod.__file__)), a.stage]
    mod.main()


if __name__ == '__main__':
    main()
