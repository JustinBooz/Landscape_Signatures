"""Gated, outcome-blind full-graph H8/Q64 cross-action cost and adjoint probe.

This never opens H/d1, M/S, a sparse factor, or protected outcomes. The
coordinator launches it separately after checking live memory pressure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

REPO=Path('/home/jubooz/landscape_signatures')
if str(REPO) not in sys.path:
    sys.path.insert(0,str(REPO))
from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs
from scripts.landscape_qualification.national.bodily_q_action import QObservationOperator
from scripts.landscape_qualification.national.bodily_completion_factor_probe import start_memory_watchdog


C = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
         'bodily_network_field_20270101/solver_revision/model_completion_20270101')
BINDING = C/'fit_inputs_bound.json'
OUT = C/'joint_cost_probe_v1'
SEED = 20270101
ROWS = 23_816_751
FIT_ROWS = 6_707_421
RELEASE_ROWS = 9_570_939
QWIDTH = 64
HWIDTH = 8
ROW_TILE = 65_536
MIN_AVAILABLE = 40 << 30  # 24 GiB forecast + 16 GiB floor
MIN_DISK_AVAILABLE = 20_000_000_000
MAX_RSS = 24 << 30
HEADROOM = 16 << 30
SOURCE_LOGICAL_UPPER = 2*(1_722_163_274+76_579_800+3_434_199_680+
                          53_659_496+6_707_549)+84_161_945
REGISTRATION = dict(schema='bodily_joint_cost_registration/1',
    status='registered_not_launched',seed=SEED,full_graph_nodes=ROWS,
    release_rows=RELEASE_ROWS,original_fit_rows=FIT_ROWS,
    H_block_columns=list(range(HWIDTH)),Q_columns=QWIDTH,
    original_G=True,resample=False,protected_outcomes_read=False,
    backend='cuda:0',device_name_contains='5090',capture_tile=256,
    candidate_tile=8192,row_tile=ROW_TILE,
    max_host_rss_bytes=MAX_RSS,min_available_bytes=MIN_AVAILABLE,
    min_disk_available_bytes=MIN_DISK_AVAILABLE,
    source_logical_bytes_upper=SOURCE_LOGICAL_UPPER,
    adjoint_relative_tolerance=1e-10,adjoint_absolute_floor_factor=1e-15,
    minimum_signal_vs_norm_products=1e-12,
    output=str(OUT),binding_receipt=str(BINDING),
    fit_binding_sha256='3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d')


def _atomic_json(path: Path, value: dict) -> None:
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(temp,path)


def _sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def _io_read() -> int:
    for line in Path('/proc/self/io').read_text().splitlines():
        if line.startswith('read_bytes:'):
            return int(line.split(':',1)[1])
    raise RuntimeError('process physical read accounting unavailable')


def _available() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def _rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def deterministic_tile(start: int, stop: int, width: int, *, seed: int = SEED,
                       kind: str) -> np.ndarray:
    """Float64 values regenerate from node/column indices without stored RNG state."""
    if kind not in ('q','h') or start < 0 or stop < start or width < 1:
        raise ValueError('invalid deterministic tile request')
    row=np.arange(start+1,stop+1,dtype=np.float64)[:,None]
    col=np.arange(1,width+1,dtype=np.float64)[None,:]
    phase=float(seed % 1_000_003)*1e-8
    if kind=='q':
        return np.sin(1e-5*row*col+phase)+0.1*np.cos(3e-6*(row+7)*(col+2))
    return np.cos(7e-6*row*(col+3)+phase)+0.2*np.sin(2e-5*(row+11)*col)


def _dot_norm(a: np.ndarray, b: np.ndarray, tile: int) -> tuple[float,float,float]:
    dot=aa=bb=0.0
    for lo in range(0,len(a),tile):
        hi=min(len(a),lo+tile)
        x=np.asarray(a[lo:hi]); y=np.asarray(b[lo:hi])
        dot+=float(np.einsum('ij,ij->',x,y))
        aa+=float(np.einsum('ij,ij->',x,x))
        bb+=float(np.einsum('ij,ij->',y,y))
    return dot,math.sqrt(aa),math.sqrt(bb)


def action_pair(op: QObservationOperator, chunks_factory, B_block: np.ndarray,
                q_storage: np.ndarray, h_input: np.ndarray, h_output: np.ndarray,
                *, seed: int = SEED, row_tile: int = ROW_TILE) -> dict:
    """One Q→H8 and adjoint H8→Q; reuse Q storage only after first dot."""
    n=op.n_nodes
    if (q_storage.shape!=(n,64) or h_input.shape!=(n,8) or
            h_output.shape!=(n,8) or B_block.shape!=(64,8,64) or
            any(a.dtype!=np.float64 for a in (q_storage,h_input,h_output,B_block))):
        raise ValueError('cross-action shape/precision mismatch')
    h_output[:]=0
    t=time.monotonic(); io=_io_read()
    op.action_q_to_h_block(q_storage,B_block,chunks_factory(),out=h_output)
    q_to_h_s=time.monotonic()-t; q_to_h_physical_read=_io_read()-io
    if isinstance(h_output,np.memmap): h_output.flush()
    lhs,hn,houtn=_dot_norm(h_input,h_output,row_tile)
    if _rss()>MAX_RSS or _available()<HEADROOM:
        raise MemoryError('cross-action resource gate after Q to H')
    q_storage[:]=0
    t=time.monotonic(); io=_io_read()
    op.action_h_block_to_q(h_input,B_block,chunks_factory(),out=q_storage)
    h_to_q_s=time.monotonic()-t; h_to_q_physical_read=_io_read()-io
    if isinstance(q_storage,np.memmap): q_storage.flush()
    rhs=qn=qoutn=0.0
    for lo in range(0,n,row_tile):
        hi=min(n,lo+row_tile)
        q=deterministic_tile(lo,hi,64,seed=seed,kind='q')
        y=np.asarray(q_storage[lo:hi])
        rhs+=float(np.einsum('ij,ij->',q,y))
        qn+=float(np.einsum('ij,ij->',q,q))
        qoutn+=float(np.einsum('ij,ij->',y,y))
    qn=math.sqrt(qn);qoutn=math.sqrt(qoutn)
    signal=max(abs(lhs),abs(rhs))
    norm_scale=hn*houtn+qn*qoutn
    relative=abs(lhs-rhs)/signal if signal>0 else float('inf')
    threshold=max(1e-10*signal,1e-15*norm_scale,1e-30)
    informative=bool(signal >= 1e-12*norm_scale and signal>1e-30)
    passed=bool(informative and abs(lhs-rhs)<=threshold and
                all(math.isfinite(v) for v in (lhs,rhs,hn,houtn,qn,qoutn)))
    return dict(status='adjoint_pass' if passed else
                ('adjoint_indeterminate_near_zero' if not informative else 'adjoint_failed'),
                passed=passed, lhs_h_dot_q_to_h=lhs,rhs_q_dot_h_to_q=rhs,
                absolute_difference=abs(lhs-rhs),scaled_relative_difference=relative,
                absolute_floor=1e-15*norm_scale,tolerance=threshold,
                informative_signal=informative,signal_to_norm_products=
                signal/norm_scale if norm_scale else 0.0,
                q_to_h_wall_s=q_to_h_s,h_to_q_wall_s=h_to_q_s,
                q_to_h_physical_read_bytes=q_to_h_physical_read,
                h_to_q_physical_read_bytes=h_to_q_physical_read,
                input_q_regenerated_for_second_dot=True,
                output_q_reused_input_q_storage=True,
                output_h_norm=houtn,output_q_norm=qoutn)


def load_frozen_B(path: Path) -> tuple[np.ndarray,str]:
    """Read the same frozen B state and conversion as national Q readiness."""
    import torch
    state=torch.load(path,map_location='cpu',weights_only=False)
    raw=state['state']['B']
    dtype=str(raw.dtype)
    B=raw.detach().cpu().numpy().astype(np.float64,copy=True)
    del raw,state
    if B.shape!=(64,2048,64) or not np.isfinite(B).all():
        raise ValueError('frozen B shape or finiteness differs')
    return B,dtype


def run(registration: Path) -> dict:
    reg=json.loads(registration.read_text())
    if any(reg.get(k)!=v for k,v in REGISTRATION.items()):
        raise ValueError('cross-action registration differs from frozen template')
    source_paths={name:Path(__file__).parent/name for name in
                  ('bodily_joint_cost_probe.py','bodily_fit_inputs.py',
                   'bodily_q_action.py','bodily_completion_factor_probe.py')}
    if reg.get('source_sha256')!={name:_sha(path) for name,path in source_paths.items()}:
        raise ValueError('cross-action source code changed from registration')
    if OUT.exists():
        raise FileExistsError('existing cross-action output; no automatic retry')
    binding=json.loads(BINDING.read_text())
    if (binding.get('status')!='metadata_bound' or
            binding.get('binding_sha256')!=reg['fit_binding_sha256']):
        raise ValueError('full graph fit binding not complete')
    if _available()<MIN_AVAILABLE:
        raise MemoryError('host MemAvailable below 24 GiB forecast plus 16 GiB floor')
    stat=os.statvfs(C)
    if stat.f_bavail*stat.f_frsize<MIN_DISK_AVAILABLE:
        raise MemoryError('temporary output disk below required free space')
    adapter=FullGraphFitInputs()
    if adapter.binding_sha256!=binding.get('binding_sha256') or adapter.nodes!=ROWS or adapter.G<=0:
        raise ValueError('fit binding changed from registered original full graph')
    import torch
    if not torch.cuda.is_available() or '5090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('registered CUDA:0 5090 unavailable')
    if torch.cuda.mem_get_info(0)[0]<2_000_000_000:
        raise MemoryError('CUDA:0 free memory below 2 GB probe floor')
    OUT.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); cpu=time.process_time(); io=_io_read()
    receipt=dict(schema='bodily_joint_cost_receipt/1',status='loading',
                 registration_sha256=_sha(registration),fit_binding_sha256=adapter.binding_sha256,
                 fit_binding_receipt_sha256=_sha(BINDING),
                 full_graph_nodes=ROWS,release_rows=RELEASE_ROWS,original_fit_rows=FIT_ROWS,
                 original_G=adapter.G,full_model_treatment_complete=None,
                 protected_outcomes_read=False,visual_H_read=False,M_S_factor_read=False,
                 source_logical_upper_bytes=SOURCE_LOGICAL_UPPER,
                 peak_rss_bytes=_rss(),gpu_name=torch.cuda.get_device_name(0))
    _atomic_json(OUT/'receipt.json',receipt)
    guard=start_memory_watchdog(OUT,peak_limit=MAX_RSS,headroom=HEADROOM)
    try:
        B,original_B_dtype=load_frozen_B(adapter.frozen_B_state)
        op=QObservationOperator(B,ROWS,adapter.G,backend='cuda',device='cuda:0',
                                capture_tile=256,candidate_tile=8192)
        q=np.lib.format.open_memmap(OUT/'q_reused.npy',mode='w+',dtype=np.float64,shape=(ROWS,64))
        h=np.lib.format.open_memmap(OUT/'h_input.npy',mode='w+',dtype=np.float64,shape=(ROWS,8))
        h_out=np.lib.format.open_memmap(OUT/'h_output.npy',mode='w+',dtype=np.float64,shape=(ROWS,8))
        for lo in range(0,ROWS,ROW_TILE):
            hi=min(ROWS,lo+ROW_TILE)
            q[lo:hi]=deterministic_tile(lo,hi,64,kind='q')
            h[lo:hi]=deterministic_tile(lo,hi,8,kind='h')
        q.flush();h.flush();h_out.flush()
        receipt.update(status='fixtures_ready',original_B_dtype=original_B_dtype,
                       B_shape=list(B.shape),temporary_fixture_bytes=sum(x.stat().st_size for x in
                       (OUT/'q_reused.npy',OUT/'h_input.npy',OUT/'h_output.npy')),
                       peak_rss_bytes=_rss())
        _atomic_json(OUT/'receipt.json',receipt)
        if _rss()>MAX_RSS or _available()<HEADROOM:
            raise MemoryError('resource gate after fixture generation')
        result=action_pair(op,adapter.chunks_factory,np.ascontiguousarray(B[:,:8,:]),q,h,h_out)
        receipt.update(status=result['status'],adjoint=result,
                       operator_diagnostics=op.last_action_diagnostics,
                       full_model_treatment_complete=bool(op.last_action_diagnostics[
                           'full_model_treatment_complete']))
        if not result['passed']:
            raise RuntimeError(result['status'])
        return receipt
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        if guard.poll() is None:
            guard.terminate()
            try: guard.wait(timeout=2)
            except Exception: guard.kill(); guard.wait(timeout=2)
        receipt.update(elapsed_s=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
                       physical_read_bytes=_io_read()-io,peak_rss_bytes=_rss(),
                       MemAvailable_final=_available(),
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
        _atomic_json(OUT/'receipt.json',receipt)
        for name in ('q_reused.npy','h_input.npy','h_output.npy'):
            (OUT/name).unlink(missing_ok=True)
        receipt['temporary_regenerable_fixtures_removed']=True
        _atomic_json(OUT/'receipt.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)
