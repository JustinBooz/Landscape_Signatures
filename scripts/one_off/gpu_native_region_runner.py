#!/usr/bin/env python
"""GPU implementation of the registered PartitionUnits smooth-field null.

The covariance, torus embedding, FFT normalisation, centroid sample and nugget
are the CPU algorithm. GPU random normals change individual draws, not the null
distribution. A fixed-input CPU/GPU comparison gates production.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy import fft as sfft

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'graph_pipeline'), str(REPO/'v2/partition'), str(REPO/'scripts/one_off')]
from units import PartitionUnits


def prepare(units, device, spacing=None):
    sp = float(spacing or units.GRF_SPACING_M)
    x0, x1, y0, y1 = units.bbox
    W = int((x1-x0)/sp)+2; H = int((y1-y0)/sp)+2
    P,Q = 2*W,2*H
    ix = torch.minimum(torch.arange(P, device=device), P-torch.arange(P, device=device)).float()
    iy = torch.minimum(torch.arange(Q, device=device), Q-torch.arange(Q, device=device)).float()
    h = torch.sqrt(ix[:,None]**2+iy[None,:]**2)*sp
    gi = torch.as_tensor(np.clip(((units.cx-x0)/sp).astype(int),0,W-1), device=device)
    gj = torch.as_tensor(np.clip(((units.cy-y0)/sp).astype(int),0,H-1), device=device)
    return h,gi,gj,P,Q


def gpu_null(units, pars, rng, *, device, spacing=None):
    key = (str(device), float(spacing or units.GRF_SPACING_M))
    cache = getattr(units,'_gpu_grf_cache',None)
    if cache is None or cache[0] != key:
        cache = (key,prepare(units,device,spacing))
        units._gpu_grf_cache=cache
    h,gi,gj,P,Q = cache[1]
    out = np.empty((units.n,len(pars)),np.float32)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(rng.integers(0,2**63-1)))
    for k,(a,c0,c1) in enumerate(pars):
        lam = torch.fft.fft2(float(c1)*torch.exp(-h/float(a))).real.clamp_min_(0)
        z = torch.complex(torch.randn((P,Q),device=device,generator=generator),
                          torch.randn((P,Q),device=device,generator=generator))
        f = torch.fft.fft2(torch.sqrt(lam)*z).real / (P*Q)**.5
        out[:,k] = (f[gi,gj]+torch.randn((units.n,),device=device,generator=generator)*float(c0)**.5).cpu().numpy()
    return out


def smoke(device):
    # Fixed random inputs isolate FFT/formula equivalence from the two RNGs.
    rng=np.random.default_rng(71); P,Q=48,40; a,c0,c1=230.,.2,.8; sp=80.
    ix=np.minimum(np.arange(P),P-np.arange(P));iy=np.minimum(np.arange(Q),Q-np.arange(Q))
    h=np.sqrt(ix[:,None]**2+iy[None,:]**2)*sp
    z=rng.standard_normal((P,Q))+1j*rng.standard_normal((P,Q))
    lam=sfft.fft2(c1*np.exp(-h/a)).real;lam=np.maximum(lam,0)
    cpu=sfft.fft2(np.sqrt(lam)*z).real/(P*Q)**.5
    th=torch.as_tensor(h,dtype=torch.float64,device=device)
    tz=torch.as_tensor(z,dtype=torch.complex128,device=device)
    gl=torch.fft.fft2(c1*torch.exp(-th/a)).real.clamp_min(0)
    gpu=(torch.fft.fft2(torch.sqrt(gl)*tz).real/(P*Q)**.5).cpu().numpy()
    assert np.allclose(cpu,gpu,rtol=1e-9,atol=1e-9)
    # Production float32 is numerically close at the sampled field scale.
    h32=th.float(); z64=torch.complex(tz.real.float(),tz.imag.float())
    gl32=torch.fft.fft2(c1*torch.exp(-h32/a)).real.clamp_min(0)
    gpu32=(torch.fft.fft2(torch.sqrt(gl32)*z64).real/(P*Q)**.5).cpu().numpy()
    rel=np.linalg.norm(cpu-gpu32)/np.linalg.norm(cpu)
    assert rel < 1e-4, rel
    print(f'GPU NULL SMOKE PASS on {torch.cuda.get_device_name(device)}; relative field error {rel:.2g}',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['vitl','7b'])
    ap.add_argument('stage',choices=['smoke','regions','persist','compare','preflight','battery','fields'])
    ap.add_argument('--gpu',type=int,default=1)
    a=ap.parse_args()
    device=torch.device(f'cuda:{a.gpu}')
    if a.stage=='smoke': smoke(device);return
    if a.stage=='regions':
        smoke(device)
        def draw(self,pars,rng,spacing=None):
            return gpu_null(self,pars,rng,device=device,spacing=spacing)
        PartitionUnits.grf_draw=draw
    import importlib
    mod=importlib.import_module('vitl_region_discovery' if a.arm=='vitl' else 'native_7b_region_discovery')
    if a.stage=='regions':
        sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        note=mod.ROOT/'gpu_null_execution.json'
        record={'implementation_sha256':sha,'device':torch.cuda.get_device_name(device),
                'verification':'fixed-input CPU/GPU FFT relative error <1e-4; same covariance and sample rule',
                'randomness':'torch CUDA normals seeded from registered NumPy seed; draws differ but null law is unchanged'}
        if note.exists() and json.loads(note.read_text())!=record:
            raise RuntimeError('GPU null implementation changed during interrupted stage')
        if not note.exists():
            mod.save(note,record)
        print(f'GPU null implementation sha256 {sha}',flush=True)
    sys.argv=[str(Path(mod.__file__)),a.stage]
    mod.main()


if __name__=='__main__':
    main()
