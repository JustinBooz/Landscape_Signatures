"""Full-precision blocked projection of frozen H linear statistics.

This module opens no files and selects no population. Callers supply the bound
source, frozen orthonormal projection and writable output. Column-major banks
are read by full column blocks; row-major banks by full row blocks, avoiding
repeated reads of a national bank. Accumulation and multiplication are float64.
"""
from __future__ import annotations

import time
import numpy as np


def project_targets(source, projection, out, *, feature_block=128,
                    row_block=32768, device=None, progress=None):
    x, p, y = map(np.asarray, (source, projection, out))
    if (x.ndim != 2 or x.dtype not in (np.float32, np.float64) or
            p.ndim != 2 or p.dtype != np.float64 or p.shape[0] > x.shape[1] or
            y.shape != (len(x), p.shape[1]) or y.dtype != np.float64 or
            not y.flags.writeable or feature_block < 1 or row_block < 1 or
            np.shares_memory(x, y) or np.shares_memory(p, y) or
            not np.isfinite(p).all()):
        raise ValueError('invalid source, frozen projection or distinct output')
    if not (x.flags.c_contiguous or x.flags.f_contiguous):
        raise ValueError('source must be a contiguous original bank')
    torch = None
    if device is not None:
        import torch
        target_device = torch.device(device)
        if target_device.type != 'cuda':
            raise ValueError('explicit CUDA device required for accelerated path')
        tp = torch.as_tensor(p, device=target_device, dtype=torch.float64)
    started = time.monotonic()
    width = p.shape[0]
    blocks = 0
    column_major = x.flags.f_contiguous and not x.flags.c_contiguous
    if column_major:
        accum = (np.zeros(y.shape, np.float64) if torch is None else
                 torch.zeros(y.shape, device=target_device, dtype=torch.float64))
        for lo in range(0, width, feature_block):
            hi = min(width, lo + feature_block)
            # Copy only this contiguous source tile, retaining its precision.
            tile = np.array(x[:, lo:hi], copy=True, order='F')
            if not np.isfinite(tile).all():
                raise FloatingPointError('nonfinite original H statistic')
            if torch is None:
                accum += tile.astype(np.float64, copy=False) @ p[lo:hi]
            else:
                tx = torch.as_tensor(tile, device=target_device, dtype=torch.float64)
                accum.addmm_(tx, tp[lo:hi])
                del tx
            blocks += 1
            if progress is not None:
                progress(dict(layout='columns', first=lo, stop=hi, blocks=blocks))
        if torch is not None:
            y[:] = accum.cpu().numpy()
        else:
            y[:] = accum
    else:
        for lo in range(0, len(x), row_block):
            hi = min(len(x), lo + row_block)
            tile = np.array(x[lo:hi, :width], copy=True, order='C')
            if not np.isfinite(tile).all():
                raise FloatingPointError('nonfinite original H statistic')
            if torch is None:
                y[lo:hi] = tile.astype(np.float64, copy=False) @ p
            else:
                tx = torch.as_tensor(tile, device=target_device, dtype=torch.float64)
                y[lo:hi] = (tx @ tp).cpu().numpy()
                del tx
            blocks += 1
            if progress is not None:
                progress(dict(layout='rows', first=lo, stop=hi, blocks=blocks))
    if not np.isfinite(y).all():
        raise FloatingPointError('nonfinite projected H statistic')
    return dict(rows=len(x), source_width=x.shape[1], projected_width=width,
                projection_columns=p.shape[1], source_dtype=str(x.dtype),
                arithmetic_dtype='float64', source_layout='F' if column_major else 'C',
                blocks=blocks, wall_s=time.monotonic()-started,
                logical_H_bytes=len(x)*width*x.dtype.itemsize,
                device=str(device) if device is not None else 'CPU')
