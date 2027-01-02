"""Registered one-pass CPU projection of original fit and selection H.

This versioned strategy follows two diagnosed GPU resource-guard failures. It
uses the already tested float64 blocked projection, without changing the
frozen eight-vector projection, scientific policy, population, or source H.
Preparation reads metadata only; national execution requires root admission.
"""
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

from .bodily_fit_inputs import BASE, _identity
from .bodily_project_targets import project_targets


OUT = BASE/'first_estimator_projection_cpu_v1'
PREVIOUS = BASE/'first_estimator_projection_v2/registration.json'
FIRST_GPU = BASE/'first_estimator_projection_v1/registration.json'
PROJECTION = BASE/'first_estimator_inputs/H_projection.npy'
POLICY = Path(__file__).resolve().parents[3]/'v2/national_bodily_first_estimator_20270102.json'
FEATURE_BLOCK = 32
ROW_BLOCK = 8192
RSS_LIMIT = 12 << 30
HOST_FLOOR = 24 << 30
START_AVAILABLE = 40 << 30
DISK_FLOOR = 100_000_000_000


def sha(path, tile=8<<20):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while data:=stream.read(tile):digest.update(data)
    return digest.hexdigest()


def small_json(path, max_bytes=16_000):
    path=Path(path)
    if path.stat().st_size>max_bytes:raise ValueError(f'oversized registration: {path}')
    return json.loads(path.read_text())


def save_new(path, value):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    temporary=path.with_name(path.name+'.tmp')
    if temporary.exists():raise FileExistsError(temporary)
    with temporary.open('x') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.link(temporary,path);temporary.unlink()


def save_progress(path, value):
    temporary=Path(str(path)+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')


def io():
    fields=dict(line.split(':',1) for line in Path('/proc/self/io').read_text().splitlines())
    return {name:int(fields[name]) for name in ('read_bytes','write_bytes')}


def guard(*,initial=False):
    a,r=available(),rss()
    if a<(START_AVAILABLE if initial else HOST_FLOOR) or r>RSS_LIMIT:
        raise MemoryError(f'CPU projection resource guard available={a} rss={r}')
    return dict(available_bytes=a,rss_bytes=r)


def spec():
    prior=small_json(PREVIOUS)
    if (prior.get('schema')!='bodily_first_estimator_projection/1' or
            prior.get('H')!=2048 or prior.get('Q')!=64 or prior.get('columns')!=8 or
            prior.get('rows')!={'fit':6_707_421,'selection':965_185} or
            prior.get('arithmetic')!='float64' or
            prior.get('source_precision')!='float32 unchanged' or
            not prior.get('no_fitting') or not prior.get('no_protected_outcomes') or
            prior.get('projection_sha256')!=sha(PROJECTION) or
            prior.get('scientific_policy_sha256')!=sha(POLICY)):
        raise ValueError('previous frozen projection strategy or scientific policy differs')
    for population in ('fit','selection'):
        if _identity(Path(prior['sources'][population]['path']))!=prior['sources'][population]:
            raise ValueError(f'{population} original H source identity changed')
    fit_receipt=Path(prior['sources']['fit']['path']).parent/'tiles.json'
    selection_manifest=Path(prior['sources']['selection']['path']).parent/'manifest.json'
    if (sha(fit_receipt)!=prior['fit_source_receipt_sha256'] or
            sha(selection_manifest)!=prior['selection_manifest_sha256']):
        raise ValueError('original H source receipt changed')
    p=np.load(PROJECTION,mmap_mode='r',allow_pickle=False)
    if p.shape!=(2048,8) or p.dtype!=np.float64 or not np.isfinite(p).all():
        raise ValueError('frozen projection shape or precision differs')
    fit_tile_bytes=prior['rows']['fit']*FEATURE_BLOCK*4
    fit_tile_cast_bytes=prior['rows']['fit']*FEATURE_BLOCK*8
    fit_accum_bytes=prior['rows']['fit']*8*8
    selection_tile_bytes=ROW_BLOCK*2048*4
    selection_tile_cast_bytes=ROW_BLOCK*2048*8
    return dict(schema='bodily_first_estimator_projection_cpu/1',
        status='registered_before_run',
        previous_gpu_registration_sha256=dict(v1=sha(FIRST_GPU),v2=sha(PREVIOUS)),
        previous_gpu_failures='Two separate measured resource-guard failures; retained unchanged. CPU is a new strategy, not a third GPU retry.',
        prior_gpu_attempt_read_accounting=dict(attempts=2,
            maximum_fit_H_columns_read_each=128,
            maximum_logical_fit_H_bytes_each=6_707_421*128*4,
            cumulative_logical_fit_H_bytes_upper=2*6_707_421*128*4,
            physical_IO_bytes='not measured for prior GPU attempts'),
        scientific_policy_sha256=prior['scientific_policy_sha256'],
        projection_sha256=prior['projection_sha256'],
        code_sha256={Path(__file__).name:sha(__file__),
                     'bodily_project_targets.py':sha(Path(__file__).with_name('bodily_project_targets.py'))},
        sources=prior['sources'],rows=prior['rows'],H=2048,Q=64,columns=8,
        source_precision='float32 unchanged',arithmetic='float64',
        device='CPU only',blas_threads=8,feature_block=FEATURE_BLOCK,row_block=ROW_BLOCK,
        logical_source_H_bytes=prior['logical_source_H_bytes'],
        output_bytes=prior['output_bytes'],
        output_write_and_hash_logical_bytes=2*prior['output_bytes'],
        forecast_peak_host_bytes=5_000_000_000,
        forecast_note='Estimate from F32 source tile, F64 cast, F64 accumulation and mapped pages; actual peak must be measured.',
        fit_working_arrays_bytes=dict(source_tile=fit_tile_bytes,cast_tile=fit_tile_cast_bytes,
                                      accumulation=fit_accum_bytes),
        selection_working_arrays_bytes=dict(source_tile=selection_tile_bytes,
                                            cast_tile=selection_tile_cast_bytes),
        rss_limit_bytes=RSS_LIMIT,host_floor_bytes=HOST_FLOOR,
        start_available_bytes=START_AVAILABLE,disk_floor_bytes=DISK_FLOOR,
        gate_required_available_gib=85,
        independent_check='32 evenly distributed rows per population, CPU float64 direct full-width dot; relative L2<=1e-12',
        no_fitting=True,no_protected_outcomes=True,
        recovery='No implicit replay or overwrite after failure; retain all partials and diagnose before any successor.')


def prepare():
    expected=spec()
    OUT.mkdir(exist_ok=False)
    save_new(OUT/'registration.json',expected)
    return expected


def run():
    reg=small_json(OUT/'registration.json')
    if reg!=spec():raise ValueError('frozen CPU projection registration differs')
    if sorted(p.name for p in OUT.iterdir())!=['registration.json']:
        raise FileExistsError('CPU projection output already started; preserve it')
    # Enforce the declared single BLAS thread policy before any payload read.
    if os.environ.get('OPENBLAS_NUM_THREADS')!='8':
        raise ValueError('set OPENBLAS_NUM_THREADS=8 for registered CPU projection')
    health=guard(initial=True)
    stat=os.statvfs(OUT)
    if stat.f_bavail*stat.f_frsize-reg['output_bytes']<DISK_FLOOR:
        raise OSError('CPU projection output would breach disk floor')
    started,cpu_started,io_before=time.monotonic(),time.process_time(),io()
    p=np.load(PROJECTION,allow_pickle=False)
    minimum_available=health['available_bytes'];peak_rss=health['rss_bytes']
    records={}
    def watch():
        nonlocal minimum_available,peak_rss
        sample=guard()
        minimum_available=min(minimum_available,sample['available_bytes'])
        peak_rss=max(peak_rss,sample['rss_bytes'])
    try:
        for population in ('fit','selection'):
            source=Path(reg['sources'][population]['path'])
            x=np.load(source,mmap_mode='r',allow_pickle=False)
            if x.shape!=(reg['rows'][population],2112) or x.dtype!=np.float32:
                raise ValueError(f'{population} original H/Q source dimensions differ')
            output=OUT/f'{population}_H8.npy'
            y=np.lib.format.open_memmap(output,mode='w+',dtype=np.float64,shape=(len(x),8))
            def progress(info):
                x._mmap.madvise(mmap.MADV_DONTNEED)
                watch()
                save_progress(OUT/'progress.json',dict(population=population,**info))
            receipt=project_targets(x,p,y,device=None,feature_block=FEATURE_BLOCK,
                                    row_block=ROW_BLOCK,progress=progress)
            y.flush()
            ids=np.linspace(0,len(x)-1,32,dtype=np.int64)
            reference=np.asarray(x[ids,:2048],np.float64)@p
            observed=np.asarray(y[ids])
            relative=float(np.linalg.norm(observed-reference)/np.linalg.norm(reference))
            if not np.isfinite(relative) or relative>1e-12:
                raise RuntimeError(f'{population} independent CPU projection check failed: {relative}')
            x._mmap.madvise(mmap.MADV_DONTNEED)
            receipt.update(independent_cpu_relative_l2=relative,check_rows=ids.tolist(),
                           output=str(output),file_sha256=sha(output),
                           source_identity_after=_identity(source))
            if receipt['source_identity_after']!=reg['sources'][population]:
                raise RuntimeError(f'{population} source changed during CPU projection')
            records[population]=receipt
            del x,y
            watch()
        current_io=io()
        save_new(OUT/'complete.json',dict(status='complete',registration=reg,
            populations=records,wall_s=time.monotonic()-started,
            cpu_s=time.process_time()-cpu_started,
            peak_rss_bytes=max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
            minimum_host_available_bytes=min(minimum_available,available()),
            physical_io={key:current_io[key]-io_before[key] for key in current_io}))
    except Exception as error:
        save_new(OUT/'failure.json',dict(status='failed',error=repr(error),
             populations=records,wall_s=time.monotonic()-started,
             peak_rss_bytes=max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    action=parser.parse_args().action
    if action=='prepare':
        print(json.dumps(prepare(),sort_keys=True,indent=2))
    else:run()
