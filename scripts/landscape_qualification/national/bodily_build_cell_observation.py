"""Build the complete 64-cell observation cache on the original R pattern.

Preparation binds metadata only. A run verifies the R container hash, streams
all original fit attachments once, and leaves any interrupted build untouched
for diagnosis. No H, d1, or fit outcome is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import resource
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_cell_observation import CellMomentBuilder, CELLS
from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs, BASE


OUT = BASE / 'cell_observation_build_v1'
R_PATH = BASE / 'union_domain_operator_v1/observation/R_network.npz'
R_RECEIPT = BASE / 'union_domain_operator_v1/observation/receipt.json'
EXPECTED_FIT_BINDING = '3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d'
EXPECTED_R_SHA256 = 'e642cff748f7f2b8a1c3ed9a6acc0edfb50589d2bfd47a961bd7e98375522174'
START_AVAILABLE = 30 << 30
FLOOR_AVAILABLE = 16 << 30
PROCESS_RSS_LIMIT = 30 << 30
DISK_FLOOR = 100_000_000_000
TILE = 8192


def _sha(path: Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def _identity(path: Path) -> dict:
    s = path.stat()
    return dict(path=str(path.resolve()), bytes=s.st_size, mtime_ns=s.st_mtime_ns,
                device=s.st_dev, inode=s.st_ino)


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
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
    out = {}
    with open('/proc/self/io') as f:
        for line in f:
            key, _, val = line.partition(':')
            if key in ('read_bytes', 'write_bytes'):
                out[key] = int(val.strip())
    return out


def _guard(*, initial: bool = False, values=None) -> dict:
    available, rss = _available(), _rss()
    if values is not None and (available < START_AVAILABLE or rss > (27 << 30)):
        values.flush()
        if not hasattr(mmap, 'MADV_DONTNEED') or not hasattr(values._mmap, 'madvise'):
            raise RuntimeError('MADV_DONTNEED required for national cache')
        values._mmap.madvise(mmap.MADV_DONTNEED)
        available, rss = _available(), _rss()
    if available < (START_AVAILABLE if initial else FLOOR_AVAILABLE):
        raise MemoryError('global RAM headroom below registered cache guard')
    if rss > PROCESS_RSS_LIMIT:
        raise MemoryError('cache process RSS above 30 GiB')
    return dict(available_bytes=available, rss_bytes=rss)


def _spec(adapter: FullGraphFitInputs, r_path: Path, r_receipt: Path,
          expected_fit_binding: str, expected_r_sha256: str) -> dict:
    if adapter.binding_sha256 != expected_fit_binding:
        raise ValueError('full fit-input binding differs')
    if r_receipt.stat().st_size > 64_000:
        raise ValueError('oversized R receipt')
    rec = json.loads(r_receipt.read_text())
    if (rec.get('status') != 'complete_full_observation_system' or
            rec.get('n_nodes') != adapter.nodes or
            rec.get('original_fit_rows') != adapter.fit_rows or
            rec.get('unresolved_fit_rows') != 0 or
            rec.get('unresolved_G') != 0 or
            rec.get('R_sha256') != expected_r_sha256 or
            rec.get('original_G') != adapter.G):
        raise ValueError('original R receipt differs from full-fit registration')
    identity = _identity(r_path)
    if identity['bytes'] != rec.get('R_bytes'):
        raise ValueError('R container size differs from receipt')
    nnz = int(rec['R_nnz']); observed = int(rec['nodes_with_observation_mass'])
    if nnz < 1 or observed < 1 or observed > adapter.nodes:
        raise ValueError('invalid original R pattern dimensions')
    values_bytes = nnz * CELLS * 8
    pattern_bytes = (observed + 1) * 8 + nnz * 4 + observed * 8
    return dict(schema='bodily_cell_observation_cache/1',status='registered_before_run',
                graph_sha256=adapter.binding['graph_sha256'],
                fit_binding_sha256=adapter.binding_sha256,fit_rows=adapter.fit_rows,
                global_nodes=adapter.nodes,original_G=adapter.G,
                R_receipt_sha256=_sha(r_receipt),R_container=identity,
                R_sha256=expected_r_sha256,R_nnz=nnz,observed_nodes=observed,
                values_shape=[nnz,CELLS],values_dtype='float64',
                code_sha256={name:_sha(Path(__file__).with_name(name)) for name in
                    ('bodily_build_cell_observation.py','bodily_cell_observation.py',
                     'bodily_fit_inputs.py','bodily_q_action.py')},
                forecast=dict(input_R_container_bytes=identity['bytes'],
                              input_fit_chunk_bytes=sum(adapter.file_identities[f'moment_{i:05d}']['bytes']+
                                                        adapter.file_identities[f'fit_rows_{i:05d}']['bytes']
                                                        for i in range(adapter.chunks)),
                              input_fit_metadata_bytes=sum(adapter.file_identities[k]['bytes']
                                                           for k in ('cells','weight','delta')),
                              output_values_bytes=values_bytes,
                              output_pattern_bytes=pattern_bytes,
                              output_full_readback_bytes=values_bytes,
                              builder_finish_scans_values=True,
                              symmetry_check_additional_random_read_bytes=values_bytes,
                              floor_available_bytes=FLOOR_AVAILABLE,
                              process_rss_limit_bytes=PROCESS_RSS_LIMIT,
                              disk_floor_bytes=DISK_FLOOR),
                acceptance=dict(all_original_fit_rows=True,all_64_cells=True,
                                same_R_pattern=True,zero_unresolved=True,
                                R_sum_absolute='2e-14',
                                R_entry_absolute='2e-14',
                                R_l1_absolute='2e-9',
                                symmetry_absolute='2e-14'))


def prepare(adapter: FullGraphFitInputs, output_dir: Path, *, r_path: Path = R_PATH,
            r_receipt: Path = R_RECEIPT,
            expected_fit_binding: str = EXPECTED_FIT_BINDING,
            expected_r_sha256: str = EXPECTED_R_SHA256) -> dict:
    spec = _spec(adapter,Path(r_path),Path(r_receipt),expected_fit_binding,expected_r_sha256)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    reg=output_dir/'registration.json'
    if reg.exists():
        if json.loads(reg.read_text()) != spec:
            raise ValueError('registered cache build differs; refuse overwrite')
    elif any(output_dir.iterdir()):
        raise ValueError('unregistered cache files present')
    else:
        _atomic_json(reg,spec)
    prep=dict(status='prepared_not_launched',registration_sha256=_sha(reg),
              prerequisites='root admission and frozen cell-observation API',
              work='one original-fit attachment pass, then full cache verification')
    path=output_dir/'preparation.json'
    if path.exists() and json.loads(path.read_text()) != prep:
        raise ValueError('preparation differs')
    if not path.exists():_atomic_json(path,prep)
    return spec


def _pattern(R: sp.csr_matrix, positive_mass_expected: int):
    if not sp.isspmatrix_csr(R) or R.shape[0] != R.shape[1]:
        raise ValueError('original R must be square CSR')
    if not R.has_sorted_indices or not R.has_canonical_format:
        raise ValueError('original R must be canonical sorted CSR')
    global_nodes=np.flatnonzero(np.diff(R.indptr)).astype(np.int64)
    positive_mass=np.flatnonzero(np.asarray(R.sum(axis=1)).ravel()>0)
    if len(positive_mass)!=positive_mass_expected or len(global_nodes)<len(positive_mass):
        raise ValueError('positive-observation count differs from R receipt')
    if len(positive_mass) and not np.all(np.isin(positive_mass,global_nodes,assume_unique=True)):
        raise ValueError('positive-mass node absent from compact R support')
    local_indices=np.searchsorted(global_nodes,R.indices)
    if np.any(local_indices==len(global_nodes)) or np.any(global_nodes[local_indices]!=R.indices):
        raise ValueError('R columns outside observed support')
    counts=np.diff(R.indptr)[global_nodes]
    ptr=np.empty(len(global_nodes)+1,np.int64);ptr[0]=0
    np.cumsum(counts,out=ptr[1:])
    return global_nodes,ptr,local_indices.astype(np.int32)


def _readback(values, R, ptr, indices, *, tile=TILE) -> dict:
    n=len(ptr)-1; nnz=len(indices)
    rows=np.repeat(np.arange(n,dtype=np.int64),np.diff(ptr))
    keys=rows*n+indices.astype(np.int64)
    reverse=np.searchsorted(keys,indices.astype(np.int64)*n+rows)
    if np.any(reverse==nnz) or np.any(keys[reverse]!=indices.astype(np.int64)*n+rows):
        raise ValueError('R shared pattern is not symmetric')
    sha=hashlib.sha256();max_entry=0.;l1=0.;max_asym=0.;total=0.
    for lo in range(0,nnz,tile):
        hi=min(nnz,lo+tile)
        block=np.asarray(values[lo:hi])
        if not np.isfinite(block).all() or np.any(block < -1e-13):
            raise FloatingPointError('nonfinite/negative cache values')
        sha.update(np.ascontiguousarray(block).tobytes())
        got=np.sum(block,axis=1,dtype=np.float64)
        diff=np.abs(got-R.data[lo:hi])
        max_entry=max(max_entry,float(np.max(diff,initial=0)))
        l1+=float(np.sum(diff,dtype=np.float64))
        total+=float(np.sum(got,dtype=np.float64))
        opposite=np.asarray(values[reverse[lo:hi]])
        max_asym=max(max_asym,float(np.max(np.abs(block-opposite),initial=0)))
        if (lo//tile)%100==0:
            _guard(values=values)
    sum_error=abs(total-float(R.data.sum(dtype=np.float64)))
    if max_entry>2e-14 or l1>2e-9 or sum_error>2e-14 or max_asym>2e-14:
        raise ValueError(f'cell/R verification failed: max={max_entry}, L1={l1}, '
                         f'sum={sum_error}, asym={max_asym}')
    return dict(payload_sha256=sha.hexdigest(),payload_bytes=nnz*CELLS*8,
                max_R_entry_error=max_entry,R_l1_error=l1,R_sum_error=sum_error,
                max_symmetry_error=max_asym,compared_entries=nnz,
                finite_nonnegative=True)


def run(adapter: FullGraphFitInputs, output_dir: Path, *, r_path: Path = R_PATH,
        r_receipt: Path = R_RECEIPT,
        expected_fit_binding: str = EXPECTED_FIT_BINDING,
        expected_r_sha256: str = EXPECTED_R_SHA256) -> dict:
    output_dir=Path(output_dir);r_path=Path(r_path);r_receipt=Path(r_receipt)
    spec=_spec(adapter,r_path,r_receipt,expected_fit_binding,expected_r_sha256)
    reg=output_dir/'registration.json'
    prep_path=output_dir/'preparation.json'
    if not reg.exists() or json.loads(reg.read_text()) != spec or not prep_path.exists():
        raise ValueError('registered cache source/code differs or preparation missing')
    prep=json.loads(prep_path.read_text())
    if prep.get('status')!='prepared_not_launched' or prep.get('registration_sha256')!=_sha(reg):
        raise ValueError('cache preparation binding differs')
    if any((output_dir/name).exists() for name in ('partial','cache','complete.json')):
        raise ValueError('cache output already present; preserve and diagnose')
    _guard(initial=True)
    planned=spec['forecast']['output_values_bytes']+spec['forecast']['output_pattern_bytes']+10_000_000
    fs=os.statvfs(output_dir);free=fs.f_bavail*fs.f_frsize
    if free-planned<DISK_FLOOR:
        raise OSError('cache output would breach disk floor')
    started=time.monotonic();io_start=_io();r_before=_identity(r_path)
    if _sha(r_path)!=spec['R_sha256'] or _identity(r_path)!=r_before:
        raise ValueError('original R container hash/identity differs')
    R=sp.load_npz(r_path)
    if R.shape!=(adapter.nodes,adapter.nodes) or R.nnz!=spec['R_nnz']:
        raise ValueError('original R dimensions differ')
    global_nodes,ptr,indices=_pattern(R,spec['observed_nodes'])
    partial=output_dir/'partial';partial.mkdir()
    for name,arr in [('global_nodes',global_nodes),('indptr',ptr),('indices',indices)]:
        np.save(partial/f'{name}.npy',arr)
    values=np.lib.format.open_memmap(partial/'values.npy',mode='w+',dtype=np.float64,
                                      shape=(R.nnz,CELLS))
    values[:]=0.;values.flush()
    builder=CellMomentBuilder(ptr,indices,values,adapter.nodes,adapter.G,
        source_binding=dict(fit_binding_sha256=adapter.binding_sha256,
                            R_sha256=spec['R_sha256'],graph_sha256=spec['graph_sha256']),
        global_nodes=global_nodes,candidate_tile=TILE)
    min_available=2**63-1;peak_rss=0
    for i,chunk in enumerate(adapter.chunks_factory()):
        builder.add_chunk(chunk)
        health=_guard(values=values)
        min_available=min(min_available,health['available_bytes'])
        peak_rss=max(peak_rss,health['rss_bytes'])
        print(json.dumps(dict(phase='cell_accumulate',chunk=i+1,total_chunks=adapter.chunks,
                              elapsed_s=time.monotonic()-started,**health)),flush=True)
    finish=builder.finish()
    if finish['unresolved_positive_rows'] or not finish['full_model_treatment_complete']:
        raise ValueError('positive fit rows unresolved')
    values.flush()
    verified=_readback(values,R,ptr,indices)
    values.flush()
    if _identity(r_path)!=r_before or _sha(r_path)!=spec['R_sha256']:
        raise ValueError('original R changed during build')
    for key in adapter.file_identities:
        adapter._assert_file(key)
    del values,builder,R
    os.replace(partial,output_dir/'cache')
    pattern_sha256={name:_sha(output_dir/'cache'/f'{name}.npy')
                    for name in ('global_nodes','indptr','indices')}
    result=dict(status='complete',registration=spec,pattern_files={n:str(output_dir/'cache'/f'{n}.npy')
          for n in ('global_nodes','indptr','indices')},
          pattern_sha256=pattern_sha256,
          values_file=str(output_dir/'cache/values.npy'),processed=finish,verified=verified,
          compact_structural_nodes=len(global_nodes),positive_mass_nodes=spec['observed_nodes'],
          wall_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          peak_rss_observed_bytes=peak_rss,minimum_available_bytes=min_available,
          process_io_start=io_start,process_io_end=_io())
    _atomic_json(output_dir/'complete.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','run'))
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--expected-fit-binding',default=EXPECTED_FIT_BINDING)
    p.add_argument('--expected-R-sha256',default=EXPECTED_R_SHA256)
    args=p.parse_args()
    adapter=FullGraphFitInputs()
    fn=prepare if args.mode=='prepare' else run
    result=fn(adapter,args.output,expected_fit_binding=args.expected_fit_binding,
              expected_r_sha256=args.expected_R_sha256)
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':main()
