"""Bounded GPU resource probe for the saved national P1 alpha-2 operator only.

Reads saved M/S once; no captures, cached visual targets, or landscape fit.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import triton
import triton.language as tl


SOURCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/operator')
EXPECTED_UUID = 'GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310'
UUID_5090 = 'GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef'
KAPPA = 0.001
RTOL = 1e-10
MAXITER = 40


@triton.jit
def _difference_kernel(indptr, indices, data, x, y, N: tl.constexpr, B: tl.constexpr,
                       BC: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BC)
    live = rows < N
    p = tl.load(indptr + rows, live, 0)
    end = tl.load(indptr + rows + 1, live, 0)
    xi = tl.load(x + rows[:, None] * B + cols[None, :], live[:, None] & (cols[None, :] < B), 0)
    acc = tl.full((R, BC), 0., tl.float64)
    while tl.sum((p < end).to(tl.int32), 0) > 0:
        valid = live & (p < end)
        j = tl.load(indices + p, valid, 0)
        v = tl.load(data + p, valid, 0)
        xj = tl.load(x + j[:, None] * B + cols[None, :], valid[:, None] & (cols[None, :] < B), 0)
        acc += tl.where((valid & (j != rows))[:, None], -v[:, None] * (xi - xj), 0.)
        p += 1
    tl.store(y + rows[:, None] * B + cols[None, :], acc, live[:, None] & (cols[None, :] < B))


def _gpu_csr(a, device):
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype(np.int32, copy=True)).to(device),
                                   torch.from_numpy(a.indices.astype(np.int32, copy=True)).to(device),
                                   torch.from_numpy(a.data.copy()).to(device), size=a.shape, device=device)


def _stiff(s, x):
    y = torch.empty_like(x)
    _difference_kernel[(triton.cdiv(x.shape[0], 64),)](s.crow_indices(), s.col_indices(), s.values(),
                                                       x, y, x.shape[0], x.shape[1],
                                                       triton.next_power_of_2(x.shape[1]), 64)
    return y


def _mass_solve(m, diag, b):
    active = diag > 0
    safe = torch.where(active, diag, 1.)
    x = torch.zeros_like(b)
    r = torch.where(active[:, None], b, 0.)
    z = r / safe[:, None]
    p = z.clone()
    rz = torch.sum(r * z, dim=0)
    norms = torch.linalg.vector_norm(b, dim=0).clamp_min(1e-300)
    counts = torch.zeros(b.shape[1], dtype=torch.int32, device=b.device)
    for k in range(MAXITER):
        live = torch.linalg.vector_norm(r, dim=0) > RTOL * norms
        if not bool(torch.any(live)):
            break
        counts += live.to(torch.int32)
        ap = torch.sparse.mm(m, p)
        ap = torch.where(active[:, None], ap, p)
        pap = torch.sum(p * ap, dim=0)
        alpha = torch.where(pap != 0, rz / pap, 0.)
        x.add_(p * alpha[None, :])
        r.sub_(ap * alpha[None, :])
        done = torch.linalg.vector_norm(r, dim=0) <= RTOL * norms
        if bool(torch.all(done)):
            break
        z = r / safe[:, None]
        new_rz = torch.sum(r * z, dim=0)
        beta = torch.where(rz != 0, new_rz / rz, 0.)
        p = z + beta[None, :] * p
        rz = new_rz
    fresh = torch.sparse.mm(m, x) - b
    fresh = torch.where(active[:, None], fresh, 0.)
    residual = (torch.linalg.vector_norm(fresh, dim=0) / norms).cpu().numpy().tolist()
    return x, counts.cpu().numpy().tolist(), residual


def _action(m, s, diag, x):
    sx = _stiff(s, x)
    z, iters, residual = _mass_solve(m, diag, sx)
    mx = torch.sparse.mm(m, x)
    y = KAPPA**4 * mx + 2 * KAPPA**2 * sx + _stiff(s, z)
    return y, iters, residual


def _tiny_oracle(device):
    # Independent hand-assembled parallel-edge, self-loop, isolate example.
    u, v, length = [0, 0, 1, 2], [1, 1, 2, 2], [2., 3., 4., 5.]
    md, sd = np.zeros((4, 4)), np.zeros((4, 4))
    for a, b, ell in zip(u, v, length):
        for i, j, mm, ss in ((a,a,ell/3,1/ell),(a,b,ell/6,-1/ell),
                             (b,a,ell/6,-1/ell),(b,b,ell/3,1/ell)):
            md[i,j] += mm; sd[i,j] += ss
    m, s = _gpu_csr(sp.csr_matrix(md), device), _gpu_csr(sp.csr_matrix(sd), device)
    d = torch.tensor(np.diag(md), dtype=torch.float64, device=device)
    x_np = np.stack(([0.7,-1.1,0.4,2.0],[-0.3,0.9,1.2,-0.7]), axis=1)
    x = torch.tensor(x_np, dtype=torch.float64, device=device)
    k2 = KAPPA**2
    a = k2*md + sd
    expected = a[:,:3] @ np.linalg.solve(md[:3,:3], a[:3,:] @ x_np)
    got, iters, residual = _action(m,s,d,x)
    err = float(np.max(np.abs(got.cpu().numpy()-expected)))
    constant = _stiff(s, torch.ones((4,1),dtype=torch.float64,device=device))
    return {'max_abs_error':err,'constant_stiffness_max_abs':float(constant.abs().max()),
            'iterations':iters,'mass_fresh_residual':residual,'passed':err<1e-10 and
            float(constant.abs().max())==0 and max(residual)<RTOL}


def _gpu_snapshot():
    cmd=['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.free,memory.used',
         '--format=csv,noheader,nounits']
    return subprocess.check_output(cmd,text=True).strip().splitlines()


def select_device(index: int, expected_name: str, expected_uuid: str):
    """Bind a Torch ordinal to its unique physical card before any large allocation."""
    device = torch.device(f'cuda:{index}')
    name = torch.cuda.get_device_name(device)
    snap = _gpu_snapshot()
    physical = [line for line in snap if expected_uuid in line and expected_name in line]
    if name != expected_name or len(physical) != 1:
        raise RuntimeError(f'unexpected device: torch {index}={name}; physical {snap}')
    # Triton's active CUDA driver follows the current device, not merely tensor.device.
    torch.cuda.set_device(device)
    return device, name, snap


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tiny-only',action='store_true')
    p.add_argument('--device-index',type=int,default=0)
    p.add_argument('--expected-name',default='NVIDIA GeForce RTX 4090')
    p.add_argument('--expected-uuid',default=EXPECTED_UUID)
    p.add_argument('--block-columns',type=int,nargs='+',default=[1,4,8])
    p.add_argument('--headroom-gib',type=float,default=4.0)
    p.add_argument('--process-cap-gib',type=float,default=18.0,
                   help='Legacy single-card forecast cap; dual launcher uses live free minus headroom')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'receipt.json').exists():
        raise SystemExit('receipt exists; use a new versioned output')
    device,name,snap=select_device(args.device_index,args.expected_name,args.expected_uuid)
    before_free=torch.cuda.mem_get_info(device)[0]
    tiny=_tiny_oracle(device)
    if not tiny['passed']:
        raise RuntimeError(f'tiny dense oracle failed: {tiny}')
    if args.tiny_only:
        (args.out/'receipt.json').write_text(json.dumps({'status':'tiny_only','tiny':tiny},indent=2)+'\n')
        return
    # Conservative analytic forecast for CSR + 10 block vectors + runtime/scratch.
    n=17136631; csr=1407698008
    blocks=[]
    for b in args.block_columns:
        forecast=csr+10*n*b*8+2*1024**3
        blocks.append({'columns':b,'forecast_bytes':forecast,'allowed':forecast<=args.process_cap_gib*1024**3
                       and forecast+args.headroom_gib*1024**3 <= before_free})
    receipt={'schema':'bodily_gpu_operator_probe/1','status':'running','device_torch':name,
             'expected_physical_uuid':args.expected_uuid,'gpu_snapshot_before':snap,
             'torch_free_bytes_before':before_free,'tiny':tiny,'preflight':blocks,
             'kappa_per_m':KAPPA,'mass_rtol':RTOL,'mass_maxiter':MAXITER,
             'source_files':[str(SOURCE/'M_p1.npz'),str(SOURCE/'S_p1.npz')],
             'source_logical_bytes':sum((SOURCE/f'{x}_p1.npz').stat().st_size for x in ['M','S']),
             'visual_target_bytes_read':0,'blocks':[]}
    t0=time.monotonic()
    m_cpu=sp.load_npz(SOURCE/'M_p1.npz');s_cpu=sp.load_npz(SOURCE/'S_p1.npz')
    if m_cpu.shape!=(n,n) or s_cpu.shape!=(n,n):raise RuntimeError('national matrix shape mismatch')
    m=_gpu_csr(m_cpu,device);s=_gpu_csr(s_cpu,device)
    diag=torch.tensor(m_cpu.diagonal(),dtype=torch.float64,device=device)
    del m_cpu,s_cpu
    torch.cuda.synchronize()
    receipt['load_transfer_s']=time.monotonic()-t0
    receipt['gpu_allocated_after_load']=torch.cuda.memory_allocated(device)
    receipt['gpu_reserved_after_load']=torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    ones=torch.ones((n,1),dtype=torch.float64,device=device)
    s1=_stiff(s,ones)
    receipt['full_constant_stiffness_max_abs']=float(s1.abs().max())
    expected=KAPPA**4*torch.sparse.mm(m,ones)
    got,its,res=_action(m,s,diag,ones)
    receipt['full_constant_Q_relative_error']=float(torch.linalg.vector_norm(got-expected)/torch.linalg.vector_norm(expected).clamp_min(1e-300))
    receipt['full_constant_mass_iterations']=its
    receipt['full_constant_mass_residual']=res
    del ones,s1,expected,got
    if receipt['full_constant_stiffness_max_abs'] != 0 or receipt['full_constant_Q_relative_error']>1e-12:
        raise RuntimeError('full constant identity failed')
    rng=np.random.default_rng(20270101)
    first=rng.standard_normal(n)
    for entry in blocks:
        b=entry['columns']
        if not entry['allowed']:
            receipt['blocks'].append({'columns':b,'status':'omitted_preflight','forecast_bytes':entry['forecast_bytes']})
            continue
        current_free=torch.cuda.mem_get_info(device)[0]
        if entry['forecast_bytes']+args.headroom_gib*1024**3>current_free:
            receipt['blocks'].append({'columns':b,'status':'omitted_live_free','free_bytes':current_free})
            continue
        cols=[first] if b==1 else [first]+[rng.standard_normal(n) for _ in range(b-1)]
        x=torch.from_numpy(np.stack(cols,axis=1)).to(device)
        del cols
        torch.cuda.reset_peak_memory_stats(device)
        start=time.monotonic()
        y,iterations,residual=_action(m,s,diag,x)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        input_norm=torch.linalg.vector_norm(x,dim=0).cpu().numpy().tolist()
        output_norm=torch.linalg.vector_norm(y,dim=0).cpu().numpy().tolist()
        energy=torch.sum(x*y,dim=0).cpu().numpy().tolist()
        block={'columns':b,'status':'complete' if max(residual)<=RTOL else 'failed_residual',
               'wall_s':elapsed,'wall_s_per_column':elapsed/b,'iterations':iterations,
               'fresh_mass_residual':residual,'input_norm':input_norm,'output_norm':output_norm,
               'energy':energy,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
               'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),
               'cpu_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'gpu_snapshot_after':_gpu_snapshot()}
        cpu_reference={'input_norm':4139.435830719375,'output_norm':7930256.871333217,
                       'energy':31603623.452194262,'mass_residual':3.977e-11}
        block['cpu_seeded_reference']=cpu_reference
        block['relative_to_cpu']={key:abs(block[key][0]-value)/max(abs(value),1e-300)
                                  for key,value in cpu_reference.items() if key!='mass_residual'}
        block['mass_residual_cpu_reference']=cpu_reference['mass_residual']
        if max(block['relative_to_cpu'].values())>1e-8:
            block['status']='failed_cpu_reference'
        if block['peak_reserved_bytes']>args.process_cap_gib*1024**3:
            block['status']='stop_peak_over_process_forecast_cap'
        receipt['blocks'].append(block)
        del x,y
        torch.cuda.empty_cache()
        (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        if block['status']!='complete':break
    receipt['status']='complete' if any(z['status']=='complete' for z in receipt['blocks']) and all(
        z['status'] in ('complete','omitted_preflight','omitted_live_free') for z in receipt['blocks']) else 'failed'
    receipt['total_elapsed_s']=time.monotonic()-t0
    receipt['cpu_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':receipt['status'],'blocks':[(z['columns'],z['status']) for z in receipt['blocks']],
                      'total_elapsed_s':receipt['total_elapsed_s']}))


if __name__=='__main__':main()
