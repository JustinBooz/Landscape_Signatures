"""Float64 geography CSR products without a global dense buffer per row block.

Reindex each block onto its active columns. Accumulate its transpose product into
the one global output and apply implicit centring once after the row stream.
The original geographic streamed verification remains independent of this path.
Immutable compact rows may be retained across passes/ridges within a bounded
device budget. Cache identity is the owning immutable RowLayout, not a filename.
"""
import hashlib
import os
import time
from pathlib import Path

import torch

MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
F64 = torch.float64
VERSION = 'compact-csr-float64-1'


def compact_rows(rows):
    csr = rows.csr
    cols, inverse = torch.unique(csr.col_indices(), sorted=True, return_inverse=True)
    local = torch.sparse_csr_tensor(csr.crow_indices(), inverse, csr.values(),
                                    size=(csr.shape[0], len(cols)), check_invariants=False)
    return local, cols, rows.known


class CompactCSROperator:
    mode = 'csr'

    def __init__(self, layout, head, Q, block_elems):
        self.lay, self.head, self.Q = layout, head, int(Q)
        nnz_row = max(1., layout.nnz / max(layout.n, 1))
        self.rows = int(max(256, min(1 << 17, block_elems // (12 * nnz_row))))
        self.passes, self.seconds = 0, 0.
        self.cache_hits, self.cache_misses = 0, 0
        if not hasattr(layout, '_compact_rows_cache'):
            layout._compact_rows_cache = {}
            layout._compact_rows_bytes = 0
        self.cache = layout._compact_rows_cache
        self.max_cache = max(0, int(float(os.environ.get('GEO_CSR_CACHE_GIB', '8')) * 2**30))

    def _blocks(self, check):
        lay, dev = self.lay, self.head.device
        for a in range(0, lay.n, self.rows):
            if check is not None:
                check()
            sl = slice(a, min(lay.n, a + self.rows))
            key = (sl.start, sl.stop)
            compact = self.cache.get(key)
            if compact is None:
                self.cache_misses += 1
                compact = compact_rows(self.head.rows(lay.c[sl].to(dev)))
                csr, cols, known = compact
                size = sum(x.numel() * x.element_size() for x in
                           (csr.crow_indices(), csr.col_indices(), csr.values(), cols, known))
                # Current free memory is checked after factors/iterates exist.
                room = torch.cuda.mem_get_info(dev)[0] // 5 if dev.type == 'cuda' else self.max_cache
                if size <= min(room, self.max_cache - lay._compact_rows_bytes):
                    self.cache[key] = compact
                    lay._compact_rows_bytes += size
            else:
                self.cache_hits += 1
            yield sl, compact, lay.g[sl].to(dev), lay.cells[sl].to(dev)

    def apply(self, L, rp, lam, stats=False, check=None, keep_f=False):
        t0 = time.time()
        hd = self.head
        beta = hd.to_beta(L)
        cb = hd.center_raw @ beta
        R = L.shape[1]
        acc = torch.zeros_like(beta)
        colsum = torch.zeros(R, dtype=F64, device=beta.device)
        GG = torch.zeros(R, R, dtype=F64, device=beta.device) if stats else None
        GGc = torch.zeros(64, R, R, dtype=F64, device=beta.device) if stats and self.Q else None
        Fr = torch.empty(self.lay.n, R, dtype=F64, device=beta.device) if keep_f else None
        for sl, (csr, cols, known), g, cells in self._blocks(check):
            k = known.to(F64)
            f = torch.sparse.mm(csr, beta[cols]) - k[:, None] * cb[None, :]
            y = g[:, None] * rp._Ng(cells, f)
            acc.index_add_(0, cols, torch.sparse.mm(csr.t(), y))
            colsum += k @ y
            if stats:
                wg = g[:, None] * f
                GG += f.T @ wg
                if GGc is not None:
                    GGc += torch.einsum('vc,vr,vs->crs', cells, wg, f)
            if Fr is not None:
                Fr[sl] = f
        acc -= hd.center_raw[:, None] * colsum[None, :]
        out = float(lam) * L + hd.from_rows(acc)
        self.passes += 1
        self.seconds += time.time() - t0
        return out, dict(GG=GG, GGc=GGc, F=Fr) if stats else None

    def rhs_pass(self, Y, check=None):
        hd = self.head
        acc = torch.zeros(hd.m, Y.shape[1], dtype=F64, device=hd.device)
        colsum = torch.zeros(Y.shape[1], dtype=F64, device=hd.device)
        for sl, (csr, cols, known), g, _ in self._blocks(check):
            y = g[:, None] * Y[sl]
            acc.index_add_(0, cols, torch.sparse.mm(csr.t(), y))
            colsum += known.to(F64) @ y
        acc -= hd.center_raw[:, None] * colsum[None, :]
        return hd.from_rows(acc)

    def cache_record(self):
        return dict(implementation=VERSION, code=MODULE_SHA, hits=self.cache_hits,
                    misses=self.cache_misses, bytes=self.lay._compact_rows_bytes,
                    max_bytes=self.max_cache, blocks=len(self.cache))
