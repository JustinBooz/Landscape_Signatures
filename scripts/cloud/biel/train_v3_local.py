"""New local generation: unchanged v3 fit with qualified deterministic readers.

The completed thread-based certification adapter remains byte-for-byte intact.
Inject only its reader factory into a PRIVATE clone, recording this wrapper,
reader implementation, backend settings and all reader dependencies in identity.
Training inputs, losses, masks, validation and stopping remain unchanged.
"""
import os
from pathlib import Path

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import torch
import train_v3_cloud as C
from process_v3_reader import ProcessPrefetcher
from common import sha


def fit(T, tr, va, cfg, source, out, identity, device='cpu', **kwargs):
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    trainer = C.import_v3(source)
    config = trainer.CFG if cfg is None else cfg
    if kwargs.get('workers', 6) < 1:
        raise ValueError('local process backend needs at least one reader')
    backend = dict(deterministic_algorithms=True, cublas_workspace_config=':4096:8',
                   torch_threads=1, cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                   cudnn_benchmark=torch.backends.cudnn.benchmark,
                   cuda_version=torch.version.cuda)
    identity = dict(identity, local_process_adapter=dict(
        source={n: sha(Path(__file__).with_name(n)) for n in
                ('train_v3_local.py', 'process_v3_reader.py', 'prefetch.py',
                 'train_v3_cloud.py', 'tensor_store.py', 'common.py')},
        backend=backend, batch_capacity=config['batch'],
        reader='ordered spawn processes, bounded shared slots, same data3 collator',
        qualification='seven exact deterministic GPU pairs; separate from default-backend development fit'))

    def reader(*args, **kw):
        return ProcessPrefetcher(*args, **kw, source=source, batch_capacity=config['batch'])

    original = C.ThreadPrefetcher
    adaptations = dict(C.ADAPTATIONS, readers='bounded ordered spawned processes; no CUDA/RNG in readers')
    local_fit = C._clone(C.fit, dict(C.__dict__, ThreadPrefetcher=reader, ADAPTATIONS=adaptations))
    local_fit.__kwdefaults__ = dict(C.fit.__kwdefaults__)
    result = local_fit(T, tr, va, cfg, source, out, identity, device=device, **kwargs)
    if C.ThreadPrefetcher is not original:
        raise RuntimeError('shared adapter namespace unexpectedly changed')
    return result
