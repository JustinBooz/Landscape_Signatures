"""Bound float64 compact original-H RHS bank: F @ staged H[:, :2048].

Preparation is metadata-only. ``pilot`` writes only columns 0:128 and checks
the independently saved H0 RHS plus eight CPU CSR columns. ``finish`` requires
that pilot, writes the remaining immutable 128-column shards, and publishes a
complete receipt. Neither command reads Q columns, outcomes, or fit candidates.
The caller-owned output shards are compact O-node arrays, not full graph RHS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

import numpy as np
import psutil
import scipy.sparse as sp

from .bodily_fit_inputs import BASE, _identity
from .bodily_first_moment_map import _seeded_h0_gate


F_ROOT = BASE / 'first_moment_build_v1'
STAGE = BASE / 'fit_rhs_column_cache_v1/h_columns.npy'
H0 = BASE / 'union_rhs_v1/h0.npy'
OUT = BASE / 'compact_H_rhs_v1'
PREPARATION = BASE / 'compact_H_rhs_preparation_v2.json'
GPU_UUID = 'GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef'
FIT_ROWS = 6_707_421
OBS_NODES = 4_214_114
GLOBAL_NODES = 23_816_751
H_COLUMNS = 2048
BLOCK = 128
RSS_LIMIT = 24 << 30
HOST_FLOOR = 24 << 30
GPU_PROCESS_LIMIT = 28 << 30
DISK_FLOOR = 100_000_000_000


def _read_json(path, limit=64_000):
    p = Path(path)
    if p.stat().st_size > limit:
        raise ValueError(f'oversized binding receipt: {p}')
    return json.loads(p.read_text())


def _sha(path, tile=8 << 20):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        while data := source.read(tile):
            digest.update(data)
    return digest.hexdigest()


def _json_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _save_new(path, data):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + '.tmp')
    if temp.exists():
        raise FileExistsError(temp)
    with temp.open('x') as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.link(temp, path)
    temp.unlink()


def _check_memory():
    process = psutil.Process()
    rss = process.memory_info().rss
    available = psutil.virtual_memory().available
    if rss > RSS_LIMIT or available < HOST_FLOOR:
        raise MemoryError(f'compact RHS guard rss={rss}, available={available}')
    return rss, available


def bind_sources(*, f_root=F_ROOT, stage_path=STAGE, h0_path=H0):
    """Bind completed F, staged H and independent H0 by receipts and stat.

    No all-file payload hashes are repeated: the F completion hashes and stage
    logical hash were certified by their respective upstream builders.
    """
    f_root, stage_path, h0_path = map(Path, (f_root, stage_path, h0_path))
    f_receipt_path = f_root / 'complete.json'
    f_reg_path = f_root / 'registration.json'
    stage_receipt_path = stage_path.parent / 'tiles.json'
    h0_receipt_path = h0_path.parent / 'h0.json'
    f, reg = _read_json(f_receipt_path), _read_json(f_reg_path)
    stage, h0 = _read_json(stage_receipt_path), _read_json(h0_receipt_path)
    if (f.get('status') != 'complete' or f.get('fit_rows') != FIT_ROWS or
            f.get('observed_nodes') != OBS_NODES or
            f.get('national_registration_sha256') != _sha(f_reg_path) or
            reg.get('stage_logical_sha256') != stage.get('logical_sha256') or
            reg.get('source_files', {}).get('staged_H') != _identity(stage_path) or
            h0.get('status') != 'complete' or h0.get('columns') != [0] or
            h0.get('shape') != [GLOBAL_NODES, 1] or
            reg.get('source_sha256', {}).get('H0_rhs') !=
            h0.get('verification', {}).get('payload_sha256') or
            reg.get('source_files', {}).get('H0_rhs') != _identity(h0_path)):
        raise ValueError('completed F/stage/independent H0 binding differs')
    cache = f_root / 'cache'
    names = ('global_nodes', 'indptr', 'indices', 'values')
    files = {name: cache / f'{name}.npy' for name in names}
    identities = {name: _identity(path) for name, path in files.items()}
    arrays = {name: np.load(path, mmap_mode='r', allow_pickle=False) for name, path in files.items()}
    if (arrays['global_nodes'].shape != (OBS_NODES,) or
            arrays['global_nodes'].dtype != np.int64 or
            arrays['indptr'].shape != (OBS_NODES + 1,) or
            arrays['indptr'].dtype != np.int64 or
            arrays['indices'].shape != (f['stored_entries'],) or
            arrays['indices'].dtype != np.int32 or
            arrays['values'].shape != (f['stored_entries'],) or
            arrays['values'].dtype != np.float64):
        raise ValueError('completed F cache headers differ')
    h = np.load(stage_path, mmap_mode='r', allow_pickle=False)
    h0_array = np.load(h0_path, mmap_mode='r', allow_pickle=False)
    if (h.shape != (FIT_ROWS, 2112) or h.dtype != np.float32 or
            not h.flags.f_contiguous or h0_array.shape != (GLOBAL_NODES, 1) or
            h0_array.dtype != np.float64):
        raise ValueError('staged H or independent H0 header differs')
    return dict(schema='bodily_compact_H_rhs_binding/1',
                first_moment_receipt_sha256=_sha(f_receipt_path),
                first_moment_registration_sha256=_sha(f_reg_path),
                first_moment_output_sha256=f['output_sha256'],
                stage_receipt_sha256=_sha(stage_receipt_path),
                stage_logical_sha256=stage['logical_sha256'],
                independent_H0_receipt_sha256=_sha(h0_receipt_path),
                source_files=dict(F=identities, staged_H=_identity(stage_path),
                                  independent_H0=_identity(h0_path)),
                fit_rows=FIT_ROWS, observed_nodes=OBS_NODES,
                global_nodes=GLOBAL_NODES, H_columns=H_COLUMNS, block_columns=BLOCK)


def _check_binding(binding, *, f_root=F_ROOT, stage_path=STAGE, h0_path=H0):
    if bind_sources(f_root=f_root, stage_path=stage_path, h0_path=h0_path) != binding:
        raise ValueError('compact RHS source binding changed')


def _canonical_F(indptr, indices, values, shape):
    """Copy raw immutable CSR, sum duplicates and sort for cuSPARSE."""
    matrix = sp.csr_matrix((np.array(values, copy=True),
                            np.array(indices, copy=True),
                            np.array(indptr, copy=True)), shape=shape)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def _cpu_product(F, h):
    return np.asarray(F @ np.asarray(h, dtype=np.float64), dtype=np.float64)


def _gpu_product(F, h, *, gpu_uuid=GPU_UUID):
    """Return a GPU float64 O×block tensor; caller streams it to storage."""
    if os.environ.get('CUDA_VISIBLE_DEVICES') != gpu_uuid:
        raise ValueError(f'set CUDA_VISIBLE_DEVICES={gpu_uuid} before Python start')
    import torch
    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('registered RTX 5090 not visible as cuda:0')
    device = torch.device('cuda:0')
    def device_guard():
        reserved=torch.cuda.memory_reserved(device)
        if reserved>GPU_PROCESS_LIMIT:
            raise MemoryError(f'compact RHS GPU reservation exceeds 28 GiB: {reserved}')
        return reserved
    # Explicitly copy index arrays: the authoritative mmap is never mutated.
    ptr = torch.as_tensor(np.asarray(F.indptr, dtype=np.int32).copy(), device=device)
    index = torch.as_tensor(np.asarray(F.indices, dtype=np.int32).copy(), device=device)
    value = torch.as_tensor(np.asarray(F.data, dtype=np.float64).copy(), device=device)
    sparse = torch.sparse_csr_tensor(ptr, index, value, size=F.shape, device=device)
    device_guard(); _check_memory()
    dense = torch.as_tensor(np.asarray(h), device=device).to(torch.float64)
    device_guard(); _check_memory()
    answer = torch.sparse.mm(sparse, dense)
    torch.cuda.synchronize()
    device_guard(); _check_memory()
    if answer.dtype != torch.float64 or tuple(answer.shape) != (F.shape[0], h.shape[1]):
        raise ValueError('GPU compact product shape or precision differs')
    return answer


def _copy_gpu_rows(answer, target, *, tile=8192):
    for lo in range(0, len(target), tile):
        _check_memory()
        target[lo:lo + tile] = answer[lo:lo + tile].cpu().numpy()


def _compare(got, ref, *, tile=65536):
    max_abs = max_scaled = error_sq = reference_sq = 0.
    if got.shape != ref.shape:
        raise ValueError('comparison shapes differ')
    for lo in range(0, len(got), tile):
        a = np.asarray(got[lo:lo+tile], np.float64)
        b = np.asarray(ref[lo:lo+tile], np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('nonfinite compact RHS comparison')
        diff = np.abs(a-b)
        max_abs = max(max_abs, float(np.max(diff, initial=0.)))
        max_scaled = max(max_scaled, float(np.max(diff/(1e-12+1e-10*np.maximum(np.abs(a),np.abs(b))), initial=0.)))
        error_sq += float(np.sum((a-b)**2, dtype=np.float64))
        reference_sq += float(np.sum(b**2, dtype=np.float64))
    relative_l2 = np.sqrt(error_sq/reference_sq) if reference_sq else (0. if error_sq==0 else float('inf'))
    result = dict(max_absolute=max_abs, max_scaled=max_scaled, relative_l2=float(relative_l2))
    if max_scaled>1. or relative_l2>1e-10:
        raise ValueError(f'compact GPU product differs from independent CPU/reference: {result}')
    return result


def _release_mmap(array):
    array.flush()
    handle = getattr(array, '_mmap', None)
    if handle is not None:
        if not hasattr(handle, 'madvise'):
            raise RuntimeError('madvise required for national compact RHS shard')
        handle.madvise(mmap.MADV_DONTNEED)  # Flush precedes eviction.


def _disk_guard(out, remaining_bytes):
    s = os.statvfs(out)
    if s.f_bavail*s.f_frsize - remaining_bytes < DISK_FLOOR:
        raise OSError('compact RHS bank would breach the registered disk floor')


def prepare(*, out=OUT, f_root=F_ROOT, stage_path=STAGE, h0_path=H0):
    binding = bind_sources(f_root=f_root, stage_path=stage_path, h0_path=h0_path)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('compact RHS output must start empty')
    out.mkdir(parents=True, exist_ok=True)
    bytes_per_shard = OBS_NODES*BLOCK*8+128
    spec = dict(schema='bodily_compact_H_rhs_preparation/1', status='prepared_not_launched',
        binding=binding, binding_sha256=_json_sha(binding), output=str(out),
        code_sha256=_sha(Path(__file__)),
        output_shape=[OBS_NODES,H_COLUMNS], dtype='float64', shard_columns=BLOCK,
        shard_count=H_COLUMNS//BLOCK, bytes_per_shard=bytes_per_shard,
        output_total_bytes=bytes_per_shard*(H_COLUMNS//BLOCK),
        pilot=dict(columns=[0,BLOCK], CPU_reference_columns=list(range(8)),
                   compare_H0_to_independent_full_rhs=True,
                   max_scaled_limit=1., relative_L2_limit=1e-10,
                   must_pass_before_remaining_shards=True),
        resources=dict(gpu_uuid=GPU_UUID, gpu='RTX 5090',
                       host_RSS_limit_bytes=RSS_LIMIT, host_available_floor_bytes=HOST_FLOOR,
                       GPU_process_reservation_limit_bytes=GPU_PROCESS_LIMIT,
                       root_projection_host_RSS_before_completion_bytes=15_340_000_000,
                       root_projection_note='Measured projection before first block completed; bank pilot peak remains unknown.',
                       disk_floor_bytes=DISK_FLOOR,
                       GPU_H_float32_transfer_bytes_per_block=FIT_ROWS*BLOCK*4,
                       H_source_float32_bytes_per_block=FIT_ROWS*BLOCK*4,
                       GPU_H_float64_bytes_per_block=FIT_ROWS*BLOCK*8,
                       GPU_output_float64_bytes_per_block=OBS_NODES*BLOCK*8,
                       GPU_logical_arrays_bytes_per_block=(FIT_ROWS*BLOCK*4+
                           FIT_ROWS*BLOCK*8+OBS_NODES*BLOCK*8+
                           sum(v['bytes'] for v in binding['source_files']['F'].values())),
                       F_raw_CSR_bytes=sum(v['bytes'] for v in binding['source_files']['F'].values()),
                       planned_source_reads_bytes=FIT_ROWS*H_COLUMNS*4,
                       planned_output_write_bytes=OBS_NODES*H_COLUMNS*8,
                       planned_output_readback_bytes=OBS_NODES*H_COLUMNS*8,
                       pilot_extra_CPU_reference_H_bytes=FIT_ROWS*8*4,
                       no_outcome_or_Q_reads=True))
    return spec


def load_block(out, first_column, *, require_complete=False):
    """Read a compact original H RHS shard for a future CompactFitRHS consumer."""
    out = Path(out)
    if first_column % BLOCK or not 0 <= first_column < H_COLUMNS:
        raise ValueError('unaligned original H shard')
    completed=None
    if require_complete:
        completed=_read_json(out/'complete.json')
        if (completed.get('status')!='complete' or
                completed.get('shape')!=[OBS_NODES,H_COLUMNS] or
                len(completed.get('shard_receipt_sha256',[]))!=H_COLUMNS//BLOCK):
            raise ValueError('compact H RHS bank incomplete')
    receipt = _read_json(out/f'block_{first_column:04d}.json')
    data_path = out/f'block_{first_column:04d}.npy'
    if completed is not None and (receipt.get('binding_sha256')!=completed.get('binding_sha256') or
                                  _sha(out/f'block_{first_column:04d}.json')!=
                                  completed['shard_receipt_sha256'][first_column//BLOCK]):
        raise ValueError('compact H RHS completion binding differs')
    if receipt.get('status') != 'complete' or receipt.get('columns') != [first_column,first_column+BLOCK] or receipt.get('identity') != _identity(data_path):
        raise ValueError('compact H RHS shard identity differs')
    array = np.load(data_path,mmap_mode='r',allow_pickle=False)
    if array.shape != (OBS_NODES,BLOCK) or array.dtype != np.float64:
        raise ValueError('compact H RHS shard header differs')
    return array


def fill_compact_rhs(out_array, first_column, *, bank_root=OUT,
                     require_complete=True, expected_binding_sha256=None):
    """Fill caller-owned O×k array from immutable original H shards.

    The adapter supports 32/64-column solver batches without requiring a
    contiguous 69 GB bank read. Only original H columns 0:2048 qualify.
    """
    target=np.asarray(out_array)
    if (target.ndim!=2 or target.dtype!=np.float64 or
            target.shape[0]!=OBS_NODES or target.shape[1]<1 or
            first_column<0 or first_column+target.shape[1]>H_COLUMNS):
        raise ValueError('invalid compact H RHS output request')
    bank_root=Path(bank_root)
    if require_complete and not (bank_root/'complete.json').exists():
        raise ValueError('compact H RHS bank incomplete')
    if expected_binding_sha256 is not None:
        actual=_read_json(bank_root/'complete.json' if require_complete else
                          bank_root/'pilot_complete.json').get('binding_sha256')
        if actual!=expected_binding_sha256:
            raise ValueError('compact H RHS requested binding differs')
    offset=0
    while offset<target.shape[1]:
        absolute=first_column+offset
        shard_first=(absolute//BLOCK)*BLOCK
        shard=load_block(bank_root,shard_first,require_complete=require_complete)
        start=absolute-shard_first
        width=min(BLOCK-start,target.shape[1]-offset)
        # Read each C-order row tile once, including for a narrow H8 request.
        # Column-at-a-time scans would revisit the full 4.3 GB shard 128 times.
        for lo in range(0,len(target),8192):
            target[lo:lo+8192,offset:offset+width]=shard[lo:lo+8192,start:start+width]
        _release_mmap(shard)
        offset+=width
    return target


def _existing_shard(out, first, binding_sha):
    data_path=out/f'block_{first:04d}.npy'
    receipt_path=out/f'block_{first:04d}.json'
    if not data_path.exists() and not receipt_path.exists():
        return None
    if not data_path.exists() or not receipt_path.exists():
        raise FileExistsError('partial shard retained; no implicit overwrite')
    receipt=_read_json(receipt_path)
    if (receipt.get('status')!='complete' or
            receipt.get('binding_sha256')!=binding_sha or
            receipt.get('columns')!=[first,first+BLOCK] or
            receipt.get('identity')!=_identity(data_path) or
            receipt.get('sha256')!=_sha(data_path)):
        raise ValueError('completed compact RHS shard differs on resume')
    return receipt


def build(*, mode, out=OUT, f_root=F_ROOT, stage_path=STAGE, h0_path=H0,
          gpu_product=_gpu_product):
    if mode not in {'pilot','finish'}:
        raise ValueError('pilot or finish required')
    out, f_root, stage_path, h0_path = map(Path,(out,f_root,stage_path,h0_path))
    spec=_read_json(PREPARATION)
    if spec.get('status')!='prepared_not_launched' or spec.get('output')!=str(out):
        raise ValueError('frozen compact RHS preparation differs')
    preparation_sha=_sha(PREPARATION)
    if spec.get('code_sha256')!=_sha(Path(__file__)):
        raise ValueError('compact RHS code changed after preparation')
    if spec['binding'] != bind_sources(f_root=f_root,stage_path=stage_path,h0_path=h0_path):
        raise ValueError('frozen compact RHS source binding differs')
    if mode == 'pilot' and any(out.iterdir()):
        raise FileExistsError('pilot already started; preserve partial output')
    if mode == 'finish' and not (out/'pilot_complete.json').exists():
        raise ValueError('accepted pilot required before remaining H shards')
    if mode == 'finish':
        pilot=_read_json(out/'pilot_complete.json')
        if (pilot.get('binding_sha256')!=spec['binding_sha256'] or
                pilot.get('preparation_sha256')!=preparation_sha or
                pilot.get('shard_receipt_sha256')!=_sha(out/'block_0000.json') or
                _existing_shard(out,0,spec['binding_sha256']) is None or
                (out/'complete.json').exists()):
            raise ValueError('pilot binding or completed bank differs')
    planned = spec['output_total_bytes'] if mode=='pilot' else spec['output_total_bytes']-spec['bytes_per_shard']
    _disk_guard(out,planned)
    _check_memory()
    cache = f_root/'cache'
    p,j,x=(np.load(cache/f'{name}.npy',mmap_mode='r',allow_pickle=False)
           for name in ('indptr','indices','values'))
    F = _canonical_F(p,j,x,(OBS_NODES,FIT_ROWS))
    stage = np.load(stage_path,mmap_mode='r',allow_pickle=False)
    indices = [0] if mode=='pilot' else list(range(BLOCK,H_COLUMNS,BLOCK))
    results=[]
    for first in indices:
        _check_binding(spec['binding'],f_root=f_root,stage_path=stage_path,h0_path=h0_path)
        _check_memory()
        final = out/f'block_{first:04d}.npy'
        receipt_path = out/f'block_{first:04d}.json'
        previous=_existing_shard(out,first,spec['binding_sha256'])
        if previous is not None:
            results.append(previous)
            continue
        part = out/f'block_{first:04d}.partial.npy'
        if part.exists():
            raise FileExistsError('partial compact RHS shard retained for diagnosis')
        start=time.monotonic(); io_before=psutil.Process().io_counters()
        target=np.lib.format.open_memmap(part,mode='w+',dtype=np.float64,shape=(OBS_NODES,BLOCK))
        H=stage[:,first:first+BLOCK]
        answer=gpu_product(F,H)
        # All source bytes have reached the GPU (or CPU result). Evict the
        # read-only staging pages before the next shard so RSS does not grow
        # toward the full 56 GB input over sixteen blocks.
        _release_mmap(stage)
        if isinstance(answer,np.ndarray):
            target[:]=answer
        else:
            _copy_gpu_rows(answer,target)
        _release_mmap(target)
        del answer,target
        result=dict(status='complete',columns=[first,first+BLOCK],
                    binding_sha256=spec['binding_sha256'],
                    preparation_sha256=preparation_sha)
        output=np.load(part,mmap_mode='r',allow_pickle=False)
        if mode=='pilot':
            observed=np.load(cache/'global_nodes.npy',mmap_mode='r',allow_pickle=False)
            h0=np.load(h0_path,mmap_mode='r',allow_pickle=False)
            result['independent_H0']=_compare(output[:,0],h0[observed,0])
            cpu=_cpu_product(F,stage[:,first:first+8])
            result['CPU_8_column']=_compare(output[:,:8],cpu)
            result['original_H0_gate']=_seeded_h0_gate(output[:,0],h0[observed,0])
            _release_mmap(stage)
        result['sha256']=_sha(part)
        _check_binding(spec['binding'],f_root=f_root,stage_path=stage_path,h0_path=h0_path)
        _check_memory()
        del output
        os.replace(part,final)
        result['identity']=_identity(final)
        result['wall_seconds']=time.monotonic()-start
        io_after=psutil.Process().io_counters()
        result['physical_io_bytes']=dict(read=io_after.read_bytes-io_before.read_bytes,
                                         write=io_after.write_bytes-io_before.write_bytes)
        _save_new(receipt_path,result)
        results.append(result)
    if mode=='pilot':
        _save_new(out/'pilot_complete.json',dict(status='complete',binding_sha256=spec['binding_sha256'],
                                                preparation_sha256=preparation_sha,
                                                shard_receipt_sha256=_sha(out/'block_0000.json')))
    else:
        shards=[_read_json(out/f'block_{i:04d}.json') for i in range(0,H_COLUMNS,BLOCK)]
        if any(item['binding_sha256']!=spec['binding_sha256'] for item in shards):
            raise ValueError('compact H shard binding differs')
        _save_new(out/'complete.json',dict(status='complete',schema='bodily_compact_H_rhs_bank/1',
             binding_sha256=spec['binding_sha256'],preparation_sha256=preparation_sha,
             shape=[OBS_NODES,H_COLUMNS],
             shard_receipt_sha256=[_sha(out/f'block_{i:04d}.json') for i in range(0,H_COLUMNS,BLOCK)]))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','pilot','finish'))
    args=parser.parse_args()
    if args.mode=='prepare':
        spec=prepare()
        _save_new(PREPARATION,spec)
        print(json.dumps(dict(status=spec['status'],binding_sha256=spec['binding_sha256'])))
    else:
        print(json.dumps(build(mode=args.mode)))


if __name__=='__main__': main()
