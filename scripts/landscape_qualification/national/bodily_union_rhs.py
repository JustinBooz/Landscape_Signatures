"""Versioned physical H0/Q64 RHS on the complete new bodily graph.

No model fit occurs. This uses the original full-fit g/G and first attachment
moments. Output is caller-owned file-backed float64, verified by one bounded
readback and an independent weighted-H partition identity. A partial phase is
never silently replayed: its temporary output remains for diagnosis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import resource
import time
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.bodily_fit_inputs import (
    FullGraphFitInputs, BASE)


EXPECTED_BINDING = '3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d'
OUT = BASE / 'union_rhs_v1'
INPUT_READ_LIMIT = 16_000_000_000
OUTPUT_READ_LIMIT = 12_500_000_000
ALL_READ_LIMIT = 28_500_000_000
PROCESS_RSS_LIMIT = 20 << 30
START_AVAILABLE = 24 << 30
FLOOR_AVAILABLE = 16 << 30
DISK_FLOOR = 100_000_000_000


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _available() -> int:
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def _rss() -> int:
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')


def _io() -> dict:
    values = {}
    with open('/proc/self/io') as f:
        for line in f:
            key, _, value = line.partition(':')
            if key in ('read_bytes', 'write_bytes'):
                values[key] = int(value.strip())
    return values


def _drop(mapping: np.memmap, *, writable: bool) -> None:
    if writable:
        mapping.flush()
    if not hasattr(mmap, 'MADV_DONTNEED') or not hasattr(mapping._mmap, 'madvise'):
        raise RuntimeError('MADV_DONTNEED required for bounded RHS working set')
    mapping._mmap.madvise(mmap.MADV_DONTNEED)


def _guard(*, initial: bool = False, output: np.memmap | None = None,
           reads: tuple[np.memmap, ...] = ()) -> dict:
    available, rss = _available(), _rss()
    if output is not None and (available < START_AVAILABLE or rss > (18 << 30)):
        _drop(output, writable=True)
        for array in reads:
            _drop(array, writable=False)
        available, rss = _available(), _rss()
    if available < (START_AVAILABLE if initial else FLOOR_AVAILABLE):
        raise MemoryError(f'global available RAM {available} below RHS guard')
    if rss > PROCESS_RSS_LIMIT:
        raise MemoryError(f'RHS process RSS {rss} exceeds 20 GiB')
    return dict(available_bytes=available, rss_bytes=rss)


def _columns(h_column: int, q_first: int, q_width: int, width: int) -> list[int]:
    if not (0 <= h_column < width and 0 <= q_first < width and
            q_width > 0 and q_first + q_width <= width and
            h_column not in range(q_first, q_first + q_width)):
        raise ValueError('registered H/Q columns overlap or leave full width')
    return [h_column] + list(range(q_first, q_first + q_width))


def _planned_reads(adapter: FullGraphFitInputs, ncols: int) -> dict:
    files = adapter.file_identities
    moments = sum(files[f'moment_{i:05d}']['bytes'] for i in range(adapter.chunks))
    fitmaps = sum(files[f'fit_rows_{i:05d}']['bytes'] for i in range(adapter.chunks))
    fitmeta = sum(files[k]['bytes'] for k in ('cells', 'weight', 'delta'))
    # Two RHS passes (H0 and Q64). The independent identity reads selected H
    # columns again and weight/delta once more; no moments or cells that pass.
    selected_h = adapter.fit_rows * ncols * 4
    source = 2*(moments + fitmaps + fitmeta) + 2*selected_h + \
             files['weight']['bytes'] + files['delta']['bytes']
    output = adapter.nodes * ncols * 8
    if source > INPUT_READ_LIMIT or output > OUTPUT_READ_LIMIT or source+output > ALL_READ_LIMIT:
        raise ValueError('registered logical input/output read budget exceeded')
    return dict(input_upper_bytes=source, output_readback_bytes=output,
                combined_upper_bytes=source+output, moment_bytes_each_pass=moments,
                fit_map_bytes_each_pass=fitmaps, fit_metadata_bytes_each_pass=fitmeta,
                selected_H_bytes_each_pass=selected_h)


def _spec(adapter: FullGraphFitInputs, *, h_column: int, q_first: int,
          q_width: int) -> dict:
    cols = _columns(h_column, q_first, q_width, adapter.width)
    return dict(schema='bodily_union_physical_rhs/1',
        status='registered_before_run', fit_input_binding_sha256=adapter.binding_sha256,
        graph_sha256=adapter.binding['graph_sha256'],
        stage_logical_sha256=adapter.binding['stage_logical_sha256'],
        original_G=adapter.G, nodes=adapter.nodes,
        h_column=h_column, q_first=q_first, q_width=q_width, columns=cols,
        code_sha256=dict(union_rhs=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         fit_inputs=hashlib.sha256(Path(__file__).with_name(
                             'bodily_fit_inputs.py').read_bytes()).hexdigest()),
        read_budget=_planned_reads(adapter, len(cols)),
        limits=dict(input_read_bytes=INPUT_READ_LIMIT, output_readback_bytes=OUTPUT_READ_LIMIT,
                    all_read_bytes=ALL_READ_LIMIT, process_rss_bytes=PROCESS_RSS_LIMIT,
                    start_available_bytes=START_AVAILABLE,
                    floor_available_bytes=FLOOR_AVAILABLE,
                    destination_free_after_bytes=DISK_FLOOR),
        identity_gate=dict(rule='sum_nodes(RHS_j)=sum_fit(g_i*h_ij)/G',
                           absolute_error_limit='5e-10*(input_abs_sum+output_abs_sum+1)'))


def prepare(adapter: FullGraphFitInputs, output_dir: Path, *, expected_binding: str,
            h_column: int = 0, q_first: int = 2048, q_width: int = 64) -> dict:
    if adapter.binding_sha256 != expected_binding:
        raise ValueError('full fit-input binding SHA differs from registration')
    spec = _spec(adapter, h_column=h_column, q_first=q_first, q_width=q_width)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError('RHS registration differs; refuse overwrite')
    elif any(output_dir.iterdir()):
        raise ValueError('unregistered RHS output files; refuse overwrite')
    else:
        _atomic_json(path, spec)
    return spec


def _identity_sums(adapter: FullGraphFitInputs, columns: list[int],
                   row_tile: int = 8192) -> tuple[list[float], list[float]]:
    _guard(initial=True)
    cells, weight, delta = adapter._fit_arrays()
    del cells
    adapter._assert_file('stage_target')
    h = np.load(adapter.paths['stage_target'], mmap_mode='r', allow_pickle=False)
    if h.shape != (adapter.fit_rows, adapter.width) or h.dtype != np.float32 or not h.flags.f_contiguous:
        raise ValueError('staged H header/order differs')
    sums, abs_sums = [[] for _ in columns], [[] for _ in columns]
    col_indices = np.asarray(columns, np.int64)
    for lo in range(0, adapter.fit_rows, row_tile):
        _guard(reads=(h, weight, delta))
        hi = min(adapter.fit_rows, lo + row_tile)
        values = np.asarray(h[lo:hi, col_indices], np.float64)
        g = np.asarray(weight[lo:hi], np.float64) * np.asarray(delta[lo:hi], np.float64) / adapter.G
        terms = values * g[:, None]
        for j in range(len(columns)):
            sums[j].append(float(np.sum(terms[:,j], dtype=np.float64)))
            abs_sums[j].append(float(np.sum(np.abs(terms[:,j]), dtype=np.float64)))
    _drop(h, writable=False)
    adapter._assert_file('stage_target')
    return [math.fsum(v) for v in sums], [math.fsum(v) for v in abs_sums]


def _scatter_rhs(adapter: FullGraphFitInputs, target: Path, first_col: int,
                 block: int, *, candidate_tile: int = 8192) -> dict:
    if target.exists():
        raise ValueError('unregistered temporary RHS output exists')
    _guard(initial=True)
    out = np.lib.format.open_memmap(target, mode='w+', dtype='float64',
                                    shape=(adapter.nodes, block), fortran_order=False)
    h = np.load(adapter.paths['stage_target'], mmap_mode='r', allow_pickle=False)
    if h.shape != (adapter.fit_rows, adapter.width) or h.dtype != np.float32 or not h.flags.f_contiguous:
        raise ValueError('staged H header/order differs')
    started = time.monotonic()
    min_available, peak_rss = _available(), _rss()
    candidates = 0
    for i, (chunk, ids) in enumerate(adapter._fit_chunks()):
        ptr = chunk.candidate_ptr
        if ptr[0] != 0 or ptr[-1] != len(chunk.u) or np.any(np.diff(ptr) < 0):
            raise ValueError(f'invalid first-moment candidate offsets at chunk {i}')
        for lo in range(0, len(chunk.u), candidate_tile):
            hi = min(len(chunk.u), lo + candidate_tile)
            row = np.searchsorted(ptr[1:], np.arange(lo, hi), side='right')
            if np.any(row >= len(ids)) or np.any(chunk.u[lo:hi] >= adapter.nodes) or np.any(chunk.v[lo:hi] >= adapter.nodes):
                raise ValueError(f'candidate outside bound fit/node population at chunk {i}')
            values = np.asarray(h[ids[row], first_col:first_col+block], np.float64)
            weighted = values * (chunk.g[row] / adapter.G)[:,None]
            np.add.at(out, chunk.u[lo:hi], weighted * chunk.first[lo:hi,0,None])
            np.add.at(out, chunk.v[lo:hi], weighted * chunk.first[lo:hi,1,None])
            candidates += hi-lo
            if ((lo//candidate_tile) & 31) == 31:
                snap = _guard(output=out, reads=(h,))
                min_available=min(min_available,snap['available_bytes'])
                peak_rss=max(peak_rss,snap['rss_bytes'])
        out.flush()
        snap = _guard(output=out, reads=(h,))
        min_available=min(min_available,snap['available_bytes'])
        peak_rss=max(peak_rss,snap['rss_bytes'])
        print(json.dumps(dict(phase='rhs_scatter',first_column=first_col,
                              chunk=i+1,total_chunks=adapter.chunks,
                              elapsed_s=time.monotonic()-started,
                              available_bytes=snap['available_bytes'],rss_bytes=snap['rss_bytes'])),flush=True)
    out.flush()
    with target.open('rb') as f:
        os.fsync(f.fileno())
    _drop(out,writable=True); _drop(h,writable=False)
    adapter._assert_file('stage_target')
    return dict(chunks=adapter.chunks,candidates=candidates,wall_seconds=time.monotonic()-started,
                minimum_available_bytes=min_available,peak_rss_bytes=peak_rss)


def _readback(target: Path, shape: tuple[int,int], expected: list[float],
              expected_abs: list[float], row_tile: int = 8192) -> dict:
    arr = np.load(target,mmap_mode='r',allow_pickle=False)
    if arr.shape != shape or arr.dtype != np.float64 or not arr.flags.c_contiguous:
        raise ValueError('RHS output shape/order/dtype differs at readback')
    digest = hashlib.sha256()
    sums, abs_sums = [[] for _ in expected], [[] for _ in expected]
    for lo in range(0,shape[0],row_tile):
        _guard(reads=(arr,))
        hi=min(shape[0],lo+row_tile)
        block=np.ascontiguousarray(arr[lo:hi])
        if not np.isfinite(block).all():
            raise ValueError(f'nonfinite RHS output at rows {lo}:{hi}')
        digest.update(block.tobytes(order='C'))
        for j in range(shape[1]):
            sums[j].append(float(np.sum(block[:,j],dtype=np.float64)))
            abs_sums[j].append(float(np.sum(np.abs(block[:,j]),dtype=np.float64)))
    result=[math.fsum(x) for x in sums]
    result_abs=[math.fsum(x) for x in abs_sums]
    errors=[abs(a-b) for a,b in zip(result,expected)]
    limits=[5e-10*(a+b+1) for a,b in zip(expected_abs,result_abs)]
    _drop(arr,writable=False)
    if any(e>limit or not math.isfinite(e) for e,limit in zip(errors,limits)):
        raise ValueError(f'RHS first-moment partition identity failed: max error {max(errors)}')
    return dict(payload_sha256=digest.hexdigest(),node_sums=result,
                node_abs_sums=result_abs,fit_weighted_H_sums=expected,
                fit_weighted_H_abs_sums=expected_abs,
                partition_abs_errors=errors,partition_error_limits=limits,
                max_partition_abs_error=max(errors),readback_payload_bytes=arr.nbytes)


def run(adapter: FullGraphFitInputs, output_dir: Path, *, expected_binding: str,
        h_column: int = 0, q_first: int = 2048, q_width: int = 64) -> dict:
    output_dir=Path(output_dir)
    spec=_spec(adapter,h_column=h_column,q_first=q_first,q_width=q_width)
    if adapter.binding_sha256 != expected_binding or not (output_dir/'registration.json').exists() or \
            json.loads((output_dir/'registration.json').read_text()) != spec:
        raise ValueError('registered RHS code/input/columns differ; refuse run')
    _guard(initial=True)
    planned_bytes=adapter.nodes*(1+q_width)*8+1024
    free=os.statvfs(output_dir).f_bavail*os.statvfs(output_dir).f_frsize
    if free-planned_bytes < DISK_FLOOR:
        raise OSError('RHS outputs would breach destination free-space floor')
    io_start=_io();started=time.monotonic()
    identity_path=output_dir/'identity.json'
    if identity_path.exists():
        identity=json.loads(identity_path.read_text())
        if identity.get('registration') != spec or identity.get('columns') != spec['columns']:
            raise ValueError('independent identity binding differs')
    else:
        expected,expected_abs=_identity_sums(adapter,spec['columns'])
        identity=dict(registration=spec,columns=spec['columns'],
                      expected=expected,expected_abs=expected_abs)
        _atomic_json(identity_path,identity)
    reports={}
    for label,first,block,offset in [('h0',h_column,1,0),('q64',q_first,q_width,1)]:
        final=output_dir/f'{label}.npy';tmp=output_dir/f'{label}.npy.tmp'
        receipt=output_dir/f'{label}.json'
        if final.exists() and receipt.exists() and not tmp.exists():
            prior=json.loads(receipt.read_text())
            if prior.get('registration') != spec or prior.get('identity_sha256') != hashlib.sha256(identity_path.read_bytes()).hexdigest():
                raise ValueError(f'completed {label} binding differs')
            reports[label]=prior
            continue
        if final.exists() or receipt.exists() or tmp.exists():
            raise ValueError(f'partial/unregistered {label} output; preserve and diagnose')
        scatter=_scatter_rhs(adapter,tmp,first,block)
        verified=_readback(tmp,(adapter.nodes,block),
                           identity['expected'][offset:offset+block],
                           identity['expected_abs'][offset:offset+block])
        os.replace(tmp,final)
        report=dict(status='complete',registration=spec,
                    identity_sha256=hashlib.sha256(identity_path.read_bytes()).hexdigest(),
                    output=str(final),shape=[adapter.nodes,block],dtype='float64',
                    columns=spec['columns'][offset:offset+block],
                    scatter=scatter,verification=verified)
        _atomic_json(receipt,report)
        reports[label]=report
    summary=dict(status='complete_both_physical_rhs',registration=spec,
                 h0=reports['h0']['output'],q64=reports['q64']['output'],
                 wall_seconds=time.monotonic()-started,
                 process_io_start=io_start,process_io_end=_io(),
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 logical_read_budget=spec['read_budget'])
    _atomic_json(output_dir/'complete.json',summary)
    return summary


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','run'))
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--expected-binding',default=EXPECTED_BINDING)
    p.add_argument('--h-column',type=int,default=0)
    p.add_argument('--q-first',type=int,default=2048)
    p.add_argument('--q-width',type=int,default=64)
    args=p.parse_args()
    adapter=FullGraphFitInputs()
    if args.mode=='prepare':
        result=prepare(adapter,args.output,expected_binding=args.expected_binding,
                       h_column=args.h_column,q_first=args.q_first,q_width=args.q_width)
    else:
        result=run(adapter,args.output,expected_binding=args.expected_binding,
                   h_column=args.h_column,q_first=args.q_first,q_width=args.q_width)
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':main()
