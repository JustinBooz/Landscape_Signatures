"""One registered projection of original fit/selection H, without fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import resource
import time

import numpy as np

from .bodily_fit_inputs import BASE, FIT, STAGE, _identity
from .bodily_project_targets import project_targets

OUT = BASE/'first_estimator_projection_v1'
SEL = FIT.parent/'96c84c3e98e471287c257aaff883e564d41a29d6a752f22a814bf4c61f88d5f6'
REPO = Path(__file__).resolve().parents[3]
POLICY = REPO/'v2/national_bodily_first_estimator_20270102.json'
PROJECTION = BASE/'first_estimator_inputs/H_projection.npy'
UUID = 'GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    os.replace(tmp, path)


def spec():
    meta = json.loads((SEL/'manifest.json').read_text())
    if (meta['identity']['stream'] != 'selection' or meta['meta']['H'] != 2048 or
            meta['identity']['B'] != '22171bbafe160f9adbb43f8838e6a991a6273286b253eeba4cc08e4bc5a04f61'):
        raise ValueError('selection source identity differs')
    stage = json.loads((STAGE/'tiles.json').read_text())
    if stage['status'] != 'complete' or stage['logical_sha256'] != '3c3bec928583c17d372cad75dfbe36a86dbde7417fc12e10c65421921a273235':
        raise ValueError('completed fitting source differs')
    if sha(PROJECTION) != '8d505accd1bca08ae438be2de0f66ebb5e526c4b2b2eb0769548586e90bc8452':
        raise ValueError('frozen projection differs')
    select_path = Path(meta['files']['h']['path'])
    st = select_path.stat()
    if st.st_size != meta['files']['h']['bytes'] or st.st_mtime_ns != meta['files']['h']['mtime_ns']:
        raise ValueError('selection H source changed')
    return dict(schema='bodily_first_estimator_projection/1',
                scientific_policy_sha256=sha(POLICY), projection_sha256=sha(PROJECTION),
                code={Path(__file__).name: sha(__file__),
                      'bodily_project_targets.py': sha(Path(__file__).with_name('bodily_project_targets.py'))},
                sources={'fit': _identity(STAGE/'h_columns.npy'), 'selection': _identity(select_path)},
                rows={'fit': 6707421, 'selection': 965185}, H=2048, Q=64, columns=8,
                source_precision='float32 unchanged', arithmetic='float64',
                gpu_uuid=UUID, feature_block=128, row_block=32768,
                logical_source_H_bytes=(6707421+965185)*2048*4,
                output_bytes=(6707421+965185)*8*8,
                fit_source_receipt_sha256=sha(STAGE/'tiles.json'),
                selection_manifest_sha256=sha(SEL/'manifest.json'),
                rss_limit_bytes=12<<30, host_floor_bytes=24<<30,
                gpu_peak_allocated_limit_bytes=12<<30,
                initial_gpu_free_required_bytes=12<<30,
                recovery='No implicit replay. A diagnosed failure requires a versioned successor registration and at most one targeted retry, retaining partial artifacts and cumulative costs.',
                independent_check='32 evenly distributed rows per population, CPU float64 direct full-width dot; relative L2<=1e-12',
                no_fitting=True, no_protected_outcomes=True)


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable missing')


def io():
    d = dict(line.split(':') for line in Path('/proc/self/io').read_text().splitlines())
    return {k: int(d[k]) for k in ('read_bytes', 'write_bytes')}


def run():
    reg = json.loads((OUT/'registration.json').read_text())
    if reg != spec():
        raise ValueError('frozen registration differs')
    if any(p.name not in ('registration.json',) for p in OUT.iterdir()):
        raise ValueError('output directory contains prior execution; do not overwrite')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        raise ValueError('bind the registered GPU UUID explicitly')
    import torch
    if str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') != UUID.removeprefix('GPU-'):
        raise ValueError('actual CUDA device differs')
    if available() < (40<<30):
        raise MemoryError('launch headroom below40GiB')
    if torch.cuda.mem_get_info(0)[0] < reg['initial_gpu_free_required_bytes']:
        raise MemoryError('registered CUDA free-memory requirement not met')
    torch.cuda.reset_peak_memory_stats(0)
    started, cpu, initial_io = time.monotonic(), time.process_time(), io()
    p = np.load(PROJECTION, allow_pickle=False)
    assert p.shape == (2048, 8) and p.dtype == np.float64
    minimum_available = available()
    records = {}
    def guard():
        nonlocal minimum_available
        a = available(); minimum_available = min(minimum_available, a)
        rss = int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        if a < reg['host_floor_bytes'] or rss > reg['rss_limit_bytes']:
            raise MemoryError(f'projection resource guard available={a} rss={rss}')
        if torch.cuda.max_memory_allocated(0)>reg['gpu_peak_allocated_limit_bytes']:
            raise MemoryError('projection CUDA allocated-memory guard')
    try:
        for population in ('fit', 'selection'):
            x = np.load(reg['sources'][population]['path'], mmap_mode='r', allow_pickle=False)
            if x.shape != (reg['rows'][population], 2112) or x.dtype != np.float32:
                raise ValueError('original H/Q source dimensions differ')
            path = OUT/f'{population}_H8.npy'
            y = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=(len(x),8))
            def progress(info):
                x._mmap.madvise(mmap.MADV_DONTNEED)
                guard()
                save(OUT/'progress.json', dict(population=population, **info))
            receipt = project_targets(x,p,y,device='cuda:0', feature_block=128,
                                      row_block=32768,progress=progress)
            y.flush()
            ids = np.linspace(0,len(x)-1,32,dtype=np.int64)
            reference = np.asarray(x[ids,:2048],np.float64)@p
            observed = np.array(y[ids])
            relative = float(np.linalg.norm(observed-reference)/np.linalg.norm(reference))
            if not np.isfinite(relative) or relative>1e-12:
                raise RuntimeError(f'{population} projection independent CPU check failed: {relative}')
            x._mmap.madvise(mmap.MADV_DONTNEED)
            receipt['independent_cpu_relative_l2'] = relative
            receipt['check_rows'] = ids.tolist()
            receipt['output'] = str(path)
            receipt['file_sha256'] = sha(path)
            receipt['source_identity_after'] = _identity(reg['sources'][population]['path'])
            if receipt['source_identity_after'] != reg['sources'][population]:
                raise RuntimeError('source changed during projection')
            records[population] = receipt
            del x,y
            guard()
        current_io = io()
        save(OUT/'complete.json',dict(status='complete',registration=reg,
             populations=records,wall_s=time.monotonic()-started,cpu_s=time.process_time()-cpu,
             peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
             gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
             minimum_host_available_bytes=minimum_available,
             physical_io={k:current_io[k]-initial_io[k] for k in current_io}))
    except Exception as error:
        save(OUT/'failure.json',dict(status='failed',error=repr(error),populations=records,
             wall_s=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    args=parser.parse_args()
    if args.action=='prepare':
        OUT.mkdir(exist_ok=False)
        save(OUT/'registration.json',spec())
        print(OUT/'registration.json')
    else:
        run()
