"""Registered national resident-cell CUDA accuracy and cost benchmark.

This is an outcome-blind operator qualification, not a field fit. It requires
a completed exact cell cache and a separate coordinator admission file. It
reads no visual H/d1, M/S, mixed factor, or protected outcomes. Synthetic
Q/H rows are reproducible from global node identities without disk fixtures.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from scripts.landscape_qualification.national.bodily_cell_cuda import ResidentCompactCUDAOperator
from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs
from scripts.landscape_qualification.national.bodily_q_action import QObservationOperator
from scripts.landscape_qualification.national.bodily_joint_cost_probe import load_frozen_B
from scripts.landscape_qualification.national.bodily_completion_factor_probe import start_memory_watchdog


C=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
       'bodily_network_field_20270101/solver_revision/model_completion_20270101')
CACHE=C/'cell_observation_build_v1'
OLD=C/'joint_cost_probe_v1/receipt.json'
OUT=C/'cell_cuda_national_v1'
N=23_816_751
FIT_ROWS=6_707_421
SEED=20270101
DEVICE_UUID='61309012-c7a0-80d7-a6cf-9e2fdc232bef'
MAX_RSS=45<<30
HOST_FLOOR=16<<30
START_AVAILABLE=61<<30  # coordinator forecast: 45 GiB process + 16 GiB floor
GPU_FLOOR=8<<30
TILE=65_536
QQ_RTOL=1e-10
QQ_ATOL=1e-12
ADJOINT_RTOL=1e-10
FROZEN_SPEC=dict(schema='bodily_cell_cuda_national_registration/1',
    status='registered_not_launched',full_graph_nodes=N,original_fit_rows=FIT_ROWS,
    seed=SEED,original_G=1.0000000000000104,original_B_shape=[64,2048,64],
    fit_binding_sha256='3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d',
    cache_registration_sha256='44af2950fd4db35d4b1aed85095de2c64bb5578d5e517230f74905c0ed06a2ef',
    cache_complete_sha256='dff2dc12805efaf405de05e0d32fa9c390468af83a4dda2402774fe955a4f4db',
    cache_values_payload_sha256='5772bb7d04c419e8710e98b021120c63f735d3b8264d1cdc9aff0193da7e564e',
    cache_pattern_sha256=dict(global_nodes='d9c052027b3501c0a39f96af563518ad4991f2d1a581b85adde94f518cdc7ab3',
                              indptr='e8bf0025f753500f155193b26aa27407030c1a95c64a8fdc100b3e85690f9bb7',
                              indices='2f17e50a185702159afe53bd3b5cd089c7d756b46b056012d2df14666aa19cb7'),
    cache_pattern_files={name:str(CACHE/'cache'/f'{name}.npy')
                         for name in ('global_nodes','indptr','indices')},
    cache_values_file=str(CACHE/'cache/values.npy'),
    compact_structural_nodes=4_214_114,
    cache_nnz=11_853_878,cache_values_dtype='float64',
    retained_probe_receipt_sha256='7ddb5fbae3d03edc9aa7fa649a382e34ec406b4e889584216256bae48a607fef',
    expected_device_uuid=DEVICE_UUID,H_benchmark_block=128,
    QQ_relative_tolerance=QQ_RTOL,QQ_max_abs_scale=QQ_RTOL,
    QQ_max_abs_floor=QQ_ATOL,adjoint_relative_tolerance=ADJOINT_RTOL,
    max_process_rss_bytes=MAX_RSS,min_host_available_start_bytes=START_AVAILABLE,
    min_host_available_live_bytes=HOST_FLOOR,min_gpu_free_after_forecast_bytes=GPU_FLOOR,
    original_capture_QQ_passes=1,visual_H_read=False,protected_outcomes_read=False,
    full_fit_resample=False,QQ_input='seeded_dense_splitmix64_by_global_node_and_column',
    H8_and_H128_Q_input='retained_trigonometric_global_node_formula',output=str(OUT))


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(temp,path)


def small_json(path: Path, limit=100_000):
    if not path.exists() or path.stat().st_size>limit:
        raise ValueError(f'missing or oversized receipt: {path}')
    return json.loads(path.read_text())


def mem_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def io_read():
    for line in Path('/proc/self/io').read_text().splitlines():
        if line.startswith('read_bytes:'):
            return int(line.split(':',1)[1])
    raise RuntimeError('physical read accounting unavailable')


def rss_peak():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def synthetic_rows(global_ids, width, kind, seed=SEED):
    """Same formula as retained H8/Q probe, indexed by actual global nodes."""
    ids=np.asarray(global_ids)
    if ids.ndim!=1 or kind not in ('q','h') or width<1:
        raise ValueError('invalid synthetic node/width request')
    row=np.asarray(ids,dtype=np.float64)[:,None]+1.
    col=np.arange(1,width+1,dtype=np.float64)[None,:]
    phase=float(seed%1_000_003)*1e-8
    if kind=='q':
        return np.sin(1e-5*row*col+phase)+0.1*np.cos(3e-6*(row+7)*(col+2))
    return np.cos(7e-6*row*(col+3)+phase)+0.2*np.sin(2e-5*(row+11)*col)


def random_q_rows(global_ids, width=64, seed=SEED):
    """Seeded dense pseudo-random float64, stable by global node and column."""
    ids=np.asarray(global_ids)
    if ids.ndim!=1 or width<1 or np.any(ids<0):
        raise ValueError('invalid random Q node/width request')
    row=(ids.astype(np.uint64)+np.uint64(1))[:,None]
    col=np.arange(1,width+1,dtype=np.uint64)[None,:]
    with np.errstate(over='ignore'):
        x=(row*np.uint64(0x9e3779b97f4a7c15)) ^ (col*np.uint64(0xbf58476d1ce4e5b9))
        x^=np.uint64(seed)
        x^=x>>np.uint64(30);x*=np.uint64(0xbf58476d1ce4e5b9)
        x^=x>>np.uint64(27);x*=np.uint64(0x94d049bb133111eb)
        x^=x>>np.uint64(31)
    return 2.*((x>>np.uint64(11)).astype(np.float64)*(2.**-53))-1.


def populate_global_q(out, tile=TILE):
    if out.shape!=(N,64) or out.dtype!=np.float64:
        raise ValueError('global Q fixture shape differs')
    for lo in range(0,N,tile):
        hi=min(N,lo+tile)
        out[lo:hi]=random_q_rows(np.arange(lo,hi,dtype=np.int64),64)


def compare_qq(cached,original,global_nodes,tile=TILE,global_n=N):
    if cached.shape!=(len(global_nodes),64) or original.shape!=(global_n,64):
        raise ValueError('QQ comparison shape differs')
    ss=rr=0.;max_diff=max_ref=max_offsupport=0.
    for lo in range(0,len(global_nodes),tile):
        hi=min(len(global_nodes),lo+tile)
        ref=original[global_nodes[lo:hi]]
        diff=cached[lo:hi]-ref
        ss+=float(np.einsum('ij,ij->',diff,diff))
        rr+=float(np.einsum('ij,ij->',ref,ref))
        max_diff=max(max_diff,float(np.max(np.abs(diff),initial=0)))
        max_ref=max(max_ref,float(np.max(np.abs(ref),initial=0)))
    support_mask=np.zeros(global_n,dtype=np.bool_)
    support_mask[global_nodes]=True
    for lo in range(0,global_n,tile):
        hi=min(global_n,lo+tile)
        outside=original[lo:hi][~support_mask[lo:hi]]
        max_offsupport=max(max_offsupport,float(np.max(np.abs(outside),initial=0)))
    rel=math.sqrt(ss)/math.sqrt(rr) if rr>0 else math.inf
    passed=bool(np.isfinite(rel) and rel<=QQ_RTOL and
                max_diff<=QQ_RTOL*max_ref+QQ_ATOL and max_offsupport<=QQ_ATOL)
    return dict(status='passed' if passed else 'failed',passed=passed,
                relative_l2=rel,max_abs_difference=max_diff,max_abs_reference=max_ref,
                max_abs_offsupport=max_offsupport,
                tolerance_relative=QQ_RTOL,tolerance_max_abs=QQ_RTOL*max_ref+QQ_ATOL)


def adjoint_comparison(lhs,rhs,retained):
    signal=max(abs(lhs),abs(rhs))
    own_diff=abs(lhs-rhs)
    retained_lhs=float(retained['adjoint']['lhs_h_dot_q_to_h'])
    retained_rhs=float(retained['adjoint']['rhs_q_dot_h_to_q'])
    scale=max(signal,abs(retained_lhs),abs(retained_rhs),1e-30)
    pass_own=signal>1e-12 and own_diff<=ADJOINT_RTOL*signal+1e-14
    pass_retained=(abs(lhs-retained_lhs)<=ADJOINT_RTOL*scale+1e-14 and
                   abs(rhs-retained_rhs)<=ADJOINT_RTOL*scale+1e-14)
    return dict(passed=bool(pass_own and pass_retained),lhs=lhs,rhs=rhs,
                retained_lhs=retained_lhs,retained_rhs=retained_rhs,
                own_difference=own_diff,retained_lhs_difference=abs(lhs-retained_lhs),
                retained_rhs_difference=abs(rhs-retained_rhs),tolerance=ADJOINT_RTOL*scale+1e-14)


def device_tiled_dot(a,b,tile=TILE):
    """Scalar CUDA dot without a full n×width temporary product."""
    if a.shape!=b.shape or a.ndim!=2:
        raise ValueError('device dot shape differs')
    total=0.
    for lo in range(0,a.shape[0],tile):
        hi=min(a.shape[0],lo+tile)
        total+=float(a[lo:hi].reshape(-1).dot(b[lo:hi].reshape(-1)).item())
    return total


def _device_index(expected_uuid: str):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    matches=[]
    for i in range(torch.cuda.device_count()):
        if str(torch.cuda.get_device_properties(i).uuid).lower()==expected_uuid.lower():
            matches.append(i)
    if len(matches)!=1 or '5090' not in torch.cuda.get_device_name(matches[0]):
        raise RuntimeError('registered RTX 5090 UUID unavailable or ambiguous')
    return matches[0]


def _cache_bind(reg):
    build_reg=CACHE/'registration.json';complete_path=CACHE/'complete.json'
    if sha(build_reg)!=reg['cache_registration_sha256']:
        raise ValueError('cache build registration differs')
    complete=small_json(complete_path)
    if (complete.get('status')!='complete' or complete.get('registration')!=small_json(build_reg) or
            not complete.get('verified',{}).get('finite_nonnegative') or
            complete.get('verified',{}).get('compared_entries')!=reg['cache_nnz'] or
            not complete.get('processed',{}).get('full_model_treatment_complete') or
            complete.get('processed',{}).get('unresolved_positive_rows')!=0):
        raise ValueError('cell cache completion or original-R checks incomplete')
    if (sha(complete_path)!=reg['cache_complete_sha256'] or
            complete.get('pattern_files')!=reg['cache_pattern_files'] or
            complete.get('pattern_sha256')!=reg['cache_pattern_sha256'] or
            complete.get('values_file')!=reg['cache_values_file'] or
            complete.get('verified',{}).get('payload_sha256')!=reg['cache_values_payload_sha256'] or
            complete.get('compact_structural_nodes')!=reg['compact_structural_nodes']):
        raise ValueError('completed cache identity differs from registration')
    if complete['registration']['fit_binding_sha256']!=reg['fit_binding_sha256']:
        raise ValueError('cache fit binding differs')
    for name,digest in complete['pattern_sha256'].items():
        if name not in ('global_nodes','indptr','indices') or sha(Path(complete['pattern_files'][name]))!=digest:
            raise ValueError('cache pattern digest differs')
    nodes=np.load(complete['pattern_files']['global_nodes'],mmap_mode='r')
    ptr=np.load(complete['pattern_files']['indptr'],mmap_mode='r')
    col=np.load(complete['pattern_files']['indices'],mmap_mode='r')
    values=np.load(complete['values_file'],mmap_mode='r')
    if (len(nodes)!=complete['compact_structural_nodes'] or len(ptr)!=len(nodes)+1 or
            len(col)!=reg['cache_nnz'] or values.shape!=(len(col),64) or
            nodes.dtype!=np.int64 or ptr.dtype!=np.int64 or col.dtype.kind not in 'iu' or
            values.dtype!=np.float64):
        raise ValueError('cache arrays differ from completed shape/precision')
    # The cache builder hashes the raw row-major payload during readback.
    payload=hashlib.sha256()
    for lo in range(0,len(values),8192):
        payload.update(np.ascontiguousarray(values[lo:lo+8192]).tobytes())
    if payload.hexdigest()!=complete['verified']['payload_sha256']:
        raise ValueError('cell cache payload digest differs')
    return complete,complete_path,nodes,ptr,col,values


def run(registration: Path, admission: Path):
    reg=small_json(registration)
    source_names=('bodily_cell_cuda_national.py','test_bodily_cell_cuda_national.py',
                  'bodily_cell_cuda.py',
                  'bodily_cell_observation.py','bodily_fit_inputs.py','bodily_q_action.py',
                  'bodily_joint_cost_probe.py','bodily_completion_factor_probe.py')
    sources={name:sha(Path(__file__).with_name(name)) for name in source_names}
    if reg!={**FROZEN_SPEC,'source_sha256':sources}:
        raise ValueError('benchmark registration/source changed')
    for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        value=os.environ.get(variable)
        if value is None or not value.isdigit() or not 1<=int(value)<=16:
            raise ValueError(f'{variable} must be explicitly bounded to 1..16')
    admit=small_json(admission,limit=10_000)
    if (admit.get('status')!='admitted' or admit.get('registration_sha256')!=sha(registration) or
            admit.get('cache_complete_sha256')!=reg['cache_complete_sha256']):
        raise ValueError('coordinator admission missing or differs')
    if (OUT/'receipt.json').exists():
        raise FileExistsError('prior national benchmark receipt exists; no automatic retry')
    if mem_available()<START_AVAILABLE:
        raise MemoryError('host available below 45 GiB process forecast plus 16 GiB floor')
    adapter=FullGraphFitInputs()
    if (adapter.nodes!=N or adapter.fit_rows!=FIT_ROWS or adapter.G!=reg['original_G'] or
            adapter.binding_sha256!=reg['fit_binding_sha256']):
        raise ValueError('full national fit binding differs')
    old=small_json(OLD)
    if (old.get('status')!='adjoint_pass' or old.get('fit_binding_sha256')!=adapter.binding_sha256 or
            sha(OLD)!=reg['retained_probe_receipt_sha256']):
        raise ValueError('retained original capture-level H8 probe differs')
    if not CACHE.joinpath('complete.json').exists() or sha(CACHE/'complete.json')!=admit['cache_complete_sha256']:
        raise ValueError('completed cache receipt differs from admission')
    device_index=_device_index(reg['expected_device_uuid'])
    import torch
    device=f'cuda:{device_index}'
    OUT.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();cpu=time.process_time();io0=io_read()
    receipt=dict(schema='bodily_cell_cuda_national_receipt/1',status='admitted',
                 registration_sha256=sha(registration),admission_sha256=sha(admission),
                 cache_complete_sha256=admit['cache_complete_sha256'],
                 fit_binding_sha256=adapter.binding_sha256,global_nodes=N,
                 original_fit_rows=FIT_ROWS,original_G=adapter.G,
                 device=device,device_uuid=reg['expected_device_uuid'],
                 no_outcomes_read=True,no_M_S_factor_read=True,phases={})
    atomic_json(OUT/'receipt.json',receipt)
    guard=start_memory_watchdog(OUT,peak_limit=MAX_RSS,headroom=HOST_FLOOR)
    try:
        phase=time.monotonic();io=io_read()
        complete,complete_path,nodes,ptr,col,values=_cache_bind(reg)
        receipt['cache']=dict(compact_structural_nodes=len(nodes),nnz=len(col),
                              payload_sha256=complete['verified']['payload_sha256'])
        receipt['phases']['cache_bind_hash']=dict(wall_s=time.monotonic()-phase,
                                                 physical_read_bytes=io_read()-io)
        atomic_json(OUT/'receipt.json',receipt)
        support=len(nodes);fullq=8*N*64;compactq=8*support*64;valuebytes=values.nbytes
        host_forecast=2*fullq+2*compactq+valuebytes+(3<<30)
        if host_forecast>MAX_RSS or mem_available()<host_forecast+HOST_FLOOR:
            raise MemoryError('actual compact support exceeds registered host peak/headroom')
        phase=time.monotonic();io=io_read()
        B,original_dtype=load_frozen_B(adapter.frozen_B_state)
        receipt['phases']['frozen_B_load']=dict(wall_s=time.monotonic()-phase,
                                               physical_read_bytes=io_read()-io,
                                               original_dtype=original_dtype)
        torch.cuda.reset_peak_memory_stats(device_index)
        phase=time.monotonic()
        tiny=torch.eye(8,dtype=torch.float64,device=device)
        torch.mm(tiny,tiny);torch.cuda.synchronize(device_index)
        receipt['phases']['cuda_warm']=dict(wall_s=time.monotonic()-phase)
        del tiny
        phase=time.monotonic();io=io_read()
        resident=ResidentCompactCUDAOperator(B,ptr,col,values,nodes,N,
            source_binding=dict(B_sha256=hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest(),
                                global_nodes_sha256=hashlib.sha256(np.ascontiguousarray(nodes).tobytes()).hexdigest(),
                                cache_payload_sha256=complete['verified']['payload_sha256']),
            device=device,expected_device_uuid=reg['expected_device_uuid'],
            max_h_block=reg['H_benchmark_block'],min_free_bytes=GPU_FLOOR)
        torch.cuda.synchronize(device_index)
        receipt['phases']['resident_load']=dict(wall_s=time.monotonic()-phase,
                                               physical_read_bytes=io_read()-io,
                                               memory_contract=resident.memory_contract(reg['H_benchmark_block']))
        atomic_json(OUT/'receipt.json',receipt)
        if rss_peak()>MAX_RSS or mem_available()<HOST_FLOOR:
            raise MemoryError('resource gate after resident load')
        phase=time.monotonic()
        full_q=np.empty((N,64),np.float64)
        populate_global_q(full_q)
        q=np.ascontiguousarray(full_q[nodes])
        cached=np.zeros_like(q)
        receipt['phases']['synthetic_Q_prepare']=dict(wall_s=time.monotonic()-phase,
                                                     global_Q_bytes=full_q.nbytes,
                                                     compact_Q_bytes=q.nbytes,
                                                     temporary_fixture_disk_bytes=0)
        phase=time.monotonic();qdev=torch.as_tensor(q,device=device);torch.cuda.synchronize(device_index)
        receipt['phases']['QQ_input_transfer']=dict(wall_s=time.monotonic()-phase)
        outdev=torch.zeros_like(qdev)
        phase=time.monotonic();resident.action_q(qdev,outdev);torch.cuda.synchronize(device_index)
        receipt['phases']['QQ_cached_action']=dict(wall_s=time.monotonic()-phase)
        phase=time.monotonic();np.copyto(cached,outdev.cpu().numpy());torch.cuda.synchronize(device_index)
        receipt['phases']['QQ_output_transfer']=dict(wall_s=time.monotonic()-phase)
        del outdev,qdev
        original=np.zeros_like(full_q)
        phase=time.monotonic();io=io_read()
        original_op=QObservationOperator(B,N,adapter.G,backend='cuda',device=device,
                                        capture_tile=256,candidate_tile=8192)
        original_op.action_q(full_q,adapter.chunks_factory(),out=original)
        torch.cuda.synchronize(device_index)
        receipt['phases']['QQ_original_capture_action']=dict(wall_s=time.monotonic()-phase,
                                                              physical_read_bytes=io_read()-io,
                                                              diagnostics=original_op.last_action_diagnostics)
        qq=compare_qq(cached,original,nodes)
        receipt['QQ_comparison']=qq
        if (not qq['passed'] or not original_op.last_action_diagnostics['full_model_treatment_complete'] or
                original_op.last_action_diagnostics['unresolved_positive_rows']):
            raise RuntimeError('cached QQ differs from original full-population action')
        del full_q,original,cached,original_op
        gc.collect()
        atomic_json(OUT/'receipt.json',receipt)
        phase=time.monotonic()
        for lo in range(0,support,TILE):
            hi=min(support,lo+TILE)
            q[lo:hi]=synthetic_rows(nodes[lo:hi],64,'q')
        qdev=torch.as_tensor(q,device=device)
        torch.cuda.synchronize(device_index)
        receipt['phases']['retained_formula_Q_rebuild_and_transfer']=dict(
            wall_s=time.monotonic()-phase,compact_Q_bytes=q.nbytes)
        phase=time.monotonic()
        h8=np.empty((support,8),np.float64)
        for lo in range(0,support,TILE):
            hi=min(support,lo+TILE)
            h8[lo:hi]=synthetic_rows(nodes[lo:hi],8,'h')
        h8dev=torch.as_tensor(h8,device=device)
        h8out=torch.zeros_like(h8dev);qback=torch.zeros_like(qdev)
        torch.cuda.synchronize(device_index)
        receipt['phases']['H8_input_transfer']=dict(wall_s=time.monotonic()-phase)
        B8=np.ascontiguousarray(B[:,:8,:])
        phase=time.monotonic();resident.action_q_to_h_block(qdev,B8,h8out)
        resident.action_h_block_to_q(h8dev,B8,qback);torch.cuda.synchronize(device_index)
        receipt['phases']['H8_cross_actions']=dict(wall_s=time.monotonic()-phase)
        lhs=device_tiled_dot(h8dev,h8out);rhs=device_tiled_dot(qdev,qback)
        adj=adjoint_comparison(lhs,rhs,old)
        receipt['H8_adjoint_vs_retained']=adj
        if not adj['passed']:
            raise RuntimeError('cached H8 cross action differs from retained full-population probe')
        del h8,h8dev,h8out,qback
        gc.collect();torch.cuda.empty_cache()
        atomic_json(OUT/'receipt.json',receipt)
        width=int(reg['H_benchmark_block'])
        phase=time.monotonic()
        h=np.empty((support,width),np.float64)
        for lo in range(0,support,TILE):
            hi=min(support,lo+TILE)
            h[lo:hi]=synthetic_rows(nodes[lo:hi],width,'h')
        receipt['phases']['H_block_fixture_prepare']=dict(wall_s=time.monotonic()-phase,
                                                          width=width,host_bytes=h.nbytes)
        Bblock=np.ascontiguousarray(B[:,:width,:])
        hout=torch.zeros((support,width),dtype=torch.float64,device=device)
        phase=time.monotonic();resident.action_q_to_h_block(qdev,Bblock,hout)
        torch.cuda.synchronize(device_index)
        receipt['phases']['Q_to_H_block_action']=dict(wall_s=time.monotonic()-phase)
        phase=time.monotonic();hdev=torch.as_tensor(h,device=device)
        torch.cuda.synchronize(device_index)
        receipt['phases']['H_block_input_transfer']=dict(wall_s=time.monotonic()-phase)
        lhs=device_tiled_dot(hdev,hout)
        del hout,qdev
        torch.cuda.empty_cache()
        qout=torch.zeros((support,64),dtype=torch.float64,device=device)
        phase=time.monotonic();resident.action_h_block_to_q(hdev,Bblock,qout)
        torch.cuda.synchronize(device_index)
        receipt['phases']['H_block_to_Q_action']=dict(wall_s=time.monotonic()-phase)
        del hdev
        phase=time.monotonic();qdev=torch.as_tensor(q,device=device)
        torch.cuda.synchronize(device_index)
        receipt['phases']['H_block_Q_retransfer']=dict(wall_s=time.monotonic()-phase)
        rhs=device_tiled_dot(qdev,qout)
        receipt['H_block_adjoint']=adjoint_comparison(lhs,rhs,dict(adjoint=dict(
            lhs_h_dot_q_to_h=lhs,rhs_q_dot_h_to_q=rhs)))
        if not receipt['H_block_adjoint']['passed']:
            raise RuntimeError('H block adjoint check failed')
        receipt['forecast_full_H_2048_two_cross_actions_s']=float(2048/width)*(
            receipt['phases']['Q_to_H_block_action']['wall_s']+
            receipt['phases']['H_block_to_Q_action']['wall_s'])
        receipt['forecast_caveat']='Linear extrapolation from one H block, not a measured full-2048 solve'
        receipt['status']='passed_operator_accuracy_and_cost_probe'
        return receipt
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        if guard.poll() is None:
            guard.terminate()
            try:guard.wait(timeout=2)
            except Exception:guard.kill();guard.wait(timeout=2)
        receipt.update(wall_s=time.monotonic()-started,cpu_s=time.process_time()-cpu,
                       physical_read_bytes=io_read()-io0,peak_rss_bytes=rss_peak(),
                       MemAvailable_final_bytes=mem_available(),
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device_index),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device_index))
        atomic_json(OUT/'receipt.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--admission',type=Path,required=True)
    args=p.parse_args()
    run(args.registration,args.admission)
