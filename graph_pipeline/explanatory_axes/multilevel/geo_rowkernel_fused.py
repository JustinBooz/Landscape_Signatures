"""Fused float64 evaluation of the sparse feature-row values of geo_local.LocalHead (Codex engineering instruction 1,
2026-10-06; Claude). geo_local.py itself is byte-unchanged: `install()` replaces LocalHead._kernel at runtime with
`fused_kernel`, which keeps the original CSR index arithmetic (crow, col, int64 widths), the centring and missing-coordinate
logic (both live outside _kernel, in LocalHead.rows / pairs) and evaluates only the values

    val = v_b(s) * (1 + z) * exp(-z),   z = sqrt(3) * |s - Z_b[j]| / l,   all float64,

as ONE compiled CUDA kernel (coordinate gather, differences, squared sum, sqrt, Matern-3/2, window weight) instead of
about ten elementwise passes with (nnz, 2) and (nnz,) temporaries. The expression is geo_local's own, in the same order
(d = sqrt(dx*dx + dy*dy); z = SQRT3 * d / l; v * ((1 + z) * exp(-z))). The original method stays callable as
`reference` and is used, with a sticky switch-off and a logged reason, on a CPU tensor, when GEO_ROWKERNEL_COMPILE=0,
when nnz is 0, on any compile or runtime failure, and when the one-time guard on the first fused block finds the fused
values differing from the reference values by more than GUARD_TOL (relative to the largest value). Streamed
initialisation (geo_heads.init_D), the cycle-0 and final streamed verifications (RankProblem.operator / rhs / value),
HStream and the admission audit (omitted_variance) all go through LocalHead._kernel and therefore through this.

Provenance: `identity()` (implementation name, this file's sha256, the reference code's sha256) is recorded by the
runner in the fit's large_route identity (geo_large.ROW_KERNEL) and in status.json; `status()` carries the counters and
any fallback reason into ordinary production output. The feature, cache, statistics and start identities do not change
(the row FUNCTION is unchanged; geo_local.py's sha is what they bind).
"""
import hashlib
import os
import time
from pathlib import Path

import torch

from . import geo_local as GL
from .geo import SQRT3

MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
IMPL = 'rowkernel-fused-1'
GUARD_TOL = 1e-13                      # first fused block vs the reference values, relative to max |val| (float64)
reference = GL.LocalHead._kernel       # the original implementation (never replaced in this module)
STATE = dict(installed=False, on=os.environ.get('GEO_ROWKERNEL_COMPILE', '1') == '1', fn=None, guarded=False,
             fused_calls=0, reference_calls=0, fallback=None, compile_seconds=0.0, guard_max_abs=None)


def _log(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] geo_rowkernel_fused: {msg}', flush=True)


def _val_fn(c, ir, Z, col, vn, length):
    """The row values for gathered pairs: c (N, 2), ir (nnz,) row of each entry, Z (m, 2), col (nnz,), vn (nnz,) v_b."""
    dx = c[ir, 0] - Z[col, 0]
    dy = c[ir, 1] - Z[col, 1]
    z = SQRT3 * torch.sqrt(dx * dx + dy * dy) / length
    return vn * ((1.0 + z) * torch.exp(-z))


def _off(reason):
    STATE['on'] = False
    STATE['fallback'] = reason
    _log(f'fused row kernel off: {reason}; reference _kernel for the rest of this process')


def fused_kernel(self, c, row, win, v):
    """CSR pieces (crow, col, val) of the unwhitened rows, as geo_local.LocalHead._kernel: identical index arithmetic,
    fused float64 value evaluation on CUDA, the reference implementation otherwise."""
    if not (STATE['on'] and c.is_cuda):
        STATE['reference_calls'] += 1
        return reference(self, c, row, win, v)
    N = c.shape[0]
    kb = self.ksize[win]
    nnz = int(kb.sum())
    if nnz == 0:
        STATE['reference_calls'] += 1
        return reference(self, c, row, win, v)
    dev = self.device
    nzp = col = val = crow_ref = col_ref = val_ref = None
    try:
        nzp = torch.repeat_interleave(torch.arange(len(win), device=dev), kb)
        col = self.off[win][nzp] + (torch.arange(nnz, device=dev) - (torch.cumsum(kb, 0) - kb)[nzp])
        first_compile = STATE['fn'] is None
        t = time.time()
        if first_compile:
            STATE['fn'] = torch.compile(_val_fn, dynamic=True)
        val = STATE['fn'](c, row[nzp], self.Z, col, v[nzp], float(self.length))
        if first_compile:
            STATE['compile_seconds'] = time.time() - t
        if not STATE['guarded']:                          # one-time guard: the first fused block against the reference
            crow_ref, col_ref, val_ref = reference(self, c, row, win, v)
            STATE['guarded'] = True
            scale = float(val_ref.abs().max()) if val_ref.numel() else 1.0
            worst = float((val - val_ref).abs().max()) if val_ref.numel() else 0.0
            STATE['guard_max_abs'] = worst
            if not (torch.equal(col, col_ref) and val.shape == val_ref.shape and worst <= GUARD_TOL * max(scale, 1e-300)):
                _off(f'first-block guard failed (max abs diff {worst:.3e} vs max |val| {scale:.3e}, columns equal '
                     f'{bool(torch.equal(col, col_ref))})')
                STATE['reference_calls'] += 1
                return crow_ref, col_ref, val_ref
            _log(f'fused row kernel compiled in {STATE["compile_seconds"]:.1f} s; first block ({nnz} entries) matches '
                 f'the reference to {worst:.2e} absolute (max |val| {scale:.3e})')
    except Exception as error:                            # compile or runtime failure: the reference path, sticky
        _off(f'{type(error).__name__}: {str(error)[:200]}')
        nzp = col = val = crow_ref = col_ref = val_ref = None
        error.__traceback__ = None
        if isinstance(error, torch.cuda.OutOfMemoryError):
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        STATE['reference_calls'] += 1
        return reference(self, c, row, win, v)
    STATE['fused_calls'] += 1
    crow = torch.zeros(N + 1, dtype=torch.int64, device=dev)
    crow[1:] = torch.cumsum(torch.zeros(N, dtype=torch.int64, device=dev).index_add_(0, row, kb), 0)
    return crow, col, val


def identity():
    """What a fit records: the implementation, this code, and the reference code it reproduces."""
    return dict(impl=IMPL, code=MODULE_SHA, reference_code=hashlib.sha256(Path(GL.__file__).read_bytes()).hexdigest())


def status():
    return {k: v for k, v in STATE.items() if k != 'fn'}


def install(log=_log):
    """Replace LocalHead._kernel with the fused implementation (idempotent). Returns identity()."""
    if not STATE['installed']:
        GL.LocalHead._kernel_reference = reference
        GL.LocalHead._kernel = fused_kernel
        STATE['installed'] = True
        log(f'installed {IMPL} ({MODULE_SHA[:12]}) over geo_local.LocalHead._kernel; compile on first CUDA use; '
            f'reference on CPU / GEO_ROWKERNEL_COMPILE=0 / any failure')
    return identity()


def uninstall():
    if STATE['installed']:
        GL.LocalHead._kernel = reference
        STATE['installed'] = False
