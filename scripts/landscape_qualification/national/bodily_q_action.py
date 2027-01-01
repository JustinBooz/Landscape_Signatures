"""Exact tiled Q64 observation and H/Q cross actions for P1 attachment moments.

This is the data Hessian only. The national spatial penalty, fit RHS, and
preconditioner are separate. No model weights, captures, or caches are opened.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np


CELLS = 64
Q = 64


@dataclass(frozen=True)
class AttachmentChunk:
    """Aligned fit rows and saved candidate moments for one source chunk.

    `g` is the original weight×delta; `known_mass` belongs to the whole fit
    population, not this chunk. `first` and `second` already contain each
    candidate's share of its capture's total physical arclength.
    """

    candidate_ptr: np.ndarray
    u: np.ndarray
    v: np.ndarray
    first: np.ndarray
    second: np.ndarray
    cells: np.ndarray
    g: np.ndarray

    @classmethod
    def from_mapping(cls, moments: Mapping[str, np.ndarray], cells: np.ndarray,
                     g: np.ndarray) -> "AttachmentChunk":
        return cls(np.asarray(moments['candidate_ptr'], np.int64),
                   np.asarray(moments['u'], np.int64), np.asarray(moments['v'], np.int64),
                   np.asarray(moments['first'], np.float64),
                   np.asarray(moments['second'], np.float64),
                   np.asarray(cells, np.float64), np.asarray(g, np.float64))


class QObservationOperator:
    """Apply capture-normalized observation Hessian without national dense Grams.

    Input and output node arrays are host float64 arrays or memmaps. With
    `backend='cuda'`, only bounded capture/candidate tiles and global B/Gc
    live on the selected GPU; host state is never copied wholesale to VRAM.
    The Q coordinate action remains fully coupled through every 64×64 C_i.
    """

    def __init__(self, B: np.ndarray, n_nodes: int, known_mass: float, *,
                 backend: str = 'cpu', device: str | None = None,
                 capture_tile: int = 256, candidate_tile: int = 8192,
                 max_auto_output_bytes: int = 256 << 20,
                 allow_unresolved_network_block: bool = False):
        b = np.asarray(B, np.float64)
        if b.ndim != 3 or b.shape[0] != CELLS or b.shape[2] != Q or b.shape[1] < 1:
            raise ValueError('B must have shape (64,H,64) with H>=1')
        if not np.isfinite(b).all():
            raise ValueError('B must be finite')
        if n_nodes < 1 or not np.isfinite(known_mass) or known_mass <= 0:
            raise ValueError('n_nodes and whole-fit known_mass must be positive')
        if capture_tile < 1 or candidate_tile < 1 or max_auto_output_bytes < 0:
            raise ValueError('tile and automatic allocation bounds must be nonnegative')
        if backend not in ('cpu', 'cuda'):
            raise ValueError('backend must be cpu or cuda')
        self.B = np.ascontiguousarray(b)
        self.H = b.shape[1]
        self.n_nodes = int(n_nodes)
        self.known_mass = float(known_mass)
        self.backend = backend
        self.capture_tile = int(capture_tile)
        self.candidate_tile = int(candidate_tile)
        self.max_auto_output_bytes = int(max_auto_output_bytes)
        self.allow_unresolved_network_block = bool(allow_unresolved_network_block)
        self.last_action_diagnostics: dict[str, object] | None = None
        self.Gc = np.einsum('chq,chr->cqr', self.B, self.B, optimize=True)
        self.device = device
        self.torch = None
        if backend == 'cuda':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable')
            self.torch = torch
            self.device = torch.device(device or 'cuda:0')
            self.Gc_gpu = torch.as_tensor(self.Gc, dtype=torch.float64, device=self.device)

    def _node_array(self, name: str, value: np.ndarray, width: int) -> np.ndarray:
        a = np.asarray(value)
        if a.shape != (self.n_nodes, width) or a.dtype != np.float64:
            raise ValueError(f'{name} must be host float64 ({self.n_nodes},{width})')
        return a

    def _output(self, out: np.ndarray | None, width: int) -> np.ndarray:
        if out is None:
            size = self.n_nodes * width * 8
            if size > self.max_auto_output_bytes:
                raise MemoryError(f'explicit host output required for {size} bytes')
            return np.zeros((self.n_nodes, width), np.float64)
        a = self._node_array('out', out, width)
        if not a.flags.writeable:
            raise ValueError('out must be writable')
        return a

    def _validate_chunk(self, chunk: AttachmentChunk):
        ptr, u, v = chunk.candidate_ptr, chunk.u, chunk.v
        n = len(chunk.g)
        if ptr.shape != (n + 1,) or ptr[0] != 0 or ptr[-1] != len(u) or np.any(np.diff(ptr) < 0):
            raise ValueError('invalid candidate_ptr')
        if v.shape != u.shape or chunk.first.shape != (len(u), 2) or chunk.second.shape != (len(u), 3):
            raise ValueError('candidate endpoint or moment shape mismatch')
        if chunk.cells.shape != (n, CELLS) or np.any(~np.isfinite(chunk.cells)) or np.any(chunk.cells < -1e-12):
            raise ValueError('invalid capture cells')
        if not np.allclose(chunk.cells.sum(axis=1), 1., rtol=0, atol=1e-9):
            raise ValueError('capture cells must sum to one')
        if np.any(~np.isfinite(chunk.g)) or np.any(chunk.g < 0):
            raise ValueError('g must be finite and nonnegative')
        if len(u) and (np.any(u < 0) or np.any(v < 0) or np.any(u >= self.n_nodes) or np.any(v >= self.n_nodes)):
            raise ValueError('candidate endpoint outside national node namespace')
        if np.any(~np.isfinite(chunk.first)) or np.any(~np.isfinite(chunk.second)):
            raise ValueError('nonfinite attachment moments')
        if np.any(chunk.first < -1e-12) or np.any(chunk.second < -1e-12):
            raise ValueError('negative attachment moments')
        # Empty rows are allowed only outside the positive fitting population.
        positive = chunk.g > 0
        unresolved = positive & (np.diff(ptr) == 0)
        if np.any(unresolved) and not self.allow_unresolved_network_block:
            raise ValueError('positive-weight unresolved connector requires explicit treatment')
        # Equivalent second-moment partition of unity, including interval variance.
        if len(u):
            row = np.repeat(np.arange(n), np.diff(ptr))
            first_mass = np.bincount(row, weights=chunk.first.sum(axis=1), minlength=n)
            supported = positive & (np.diff(ptr) > 0)
            if np.any(supported & (np.abs(first_mass-1.) > 1e-8)):
                raise ValueError('first moments must be capture-normalized')
            second_mass = np.bincount(row, weights=chunk.second[:,0]+2*chunk.second[:,1]+chunk.second[:,2], minlength=n)
            if np.any(supported & (np.abs(second_mass-1.) > 1e-8)):
                raise ValueError('second moments must be capture-normalized')
        return int(np.count_nonzero(unresolved)), float(np.sum(chunk.g[unresolved]))

    def _tiles(self, chunk: AttachmentChunk):
        ptr = chunk.candidate_ptr
        for a in range(0, len(chunk.g), self.capture_tile):
            b = min(len(chunk.g), a + self.capture_tile)
            for lo in range(int(ptr[a]), int(ptr[b]), self.candidate_tile):
                hi = min(int(ptr[b]), lo + self.candidate_tile)
                row = np.searchsorted(ptr[a+1:b+1], np.arange(lo, hi), side='right')
                yield a, b, lo, hi, row

    def _compute(self, mode: str, source: np.ndarray, chunks: Iterable[AttachmentChunk],
                 out: np.ndarray, B_block: np.ndarray | None):
        torch = self.torch
        if B_block is not None:
            bb = np.asarray(B_block, np.float64)
            if bb.ndim != 3 or bb.shape[0] != CELLS or bb.shape[2] != Q or bb.shape[1] != source.shape[1] and mode == 'hq':
                raise ValueError('B_block shape mismatch')
            if mode == 'qh' and bb.shape[1] != out.shape[1]:
                raise ValueError('B_block H width must equal output width')
            if not np.isfinite(bb).all():
                raise ValueError('B_block must be finite')
            bb_gpu = torch.as_tensor(bb, dtype=torch.float64, device=self.device) if torch else None
        diagnostics={'unresolved_positive_rows':0,'unresolved_g_mass':0.0,
                     'known_mass_full_original':self.known_mass,
                     'network_block_only':self.allow_unresolved_network_block,
                     'full_model_treatment_complete':not self.allow_unresolved_network_block}
        for chunk in chunks:
            missing_n,missing_g=self._validate_chunk(chunk)
            diagnostics['unresolved_positive_rows']+=missing_n
            diagnostics['unresolved_g_mass']+=missing_g
            for a,b,lo,hi,row_local in self._tiles(chunk):
                if hi == lo:
                    continue
                uu, vv = chunk.u[lo:hi], chunk.v[lo:hi]
                m = chunk.second[lo:hi]
                rows = a + row_local
                gu = source[uu]
                gv = source[vv]
                zu = m[:,0,None]*gu + m[:,1,None]*gv
                zv = m[:,1,None]*gu + m[:,2,None]*gv
                weight = chunk.g[rows] / self.known_mass
                cells = chunk.cells[a:b]
                if torch:
                    # The only per-capture C/Bbar arrays are bounded to this tile.
                    cell_t = torch.as_tensor(cells, dtype=torch.float64, device=self.device)
                    row_t = torch.as_tensor(row_local, dtype=torch.long, device=self.device)
                    zu_t = torch.as_tensor(zu, dtype=torch.float64, device=self.device)
                    zv_t = torch.as_tensor(zv, dtype=torch.float64, device=self.device)
                    if mode == 'qq':
                        c_t = torch.einsum('ic,cqr->iqr', cell_t, self.Gc_gpu)[row_t]
                        ou = torch.bmm(c_t, zu_t.unsqueeze(-1)).squeeze(-1)
                        ov = torch.bmm(c_t, zv_t.unsqueeze(-1)).squeeze(-1)
                    else:
                        bar = torch.einsum('ic,chq->ihq', cell_t, bb_gpu)[row_t]
                        if mode == 'qh':
                            ou = torch.bmm(bar, zu_t.unsqueeze(-1)).squeeze(-1)
                            ov = torch.bmm(bar, zv_t.unsqueeze(-1)).squeeze(-1)
                        else:
                            ou = torch.bmm(bar.transpose(1,2), zu_t.unsqueeze(-1)).squeeze(-1)
                            ov = torch.bmm(bar.transpose(1,2), zv_t.unsqueeze(-1)).squeeze(-1)
                    ou = ou.cpu().numpy(); ov = ov.cpu().numpy()
                else:
                    if mode == 'qq':
                        c = np.einsum('ic,cqr->iqr', cells, self.Gc, optimize=True)[row_local]
                        ou = np.einsum('iqr,ir->iq', c, zu, optimize=True)
                        ov = np.einsum('iqr,ir->iq', c, zv, optimize=True)
                    else:
                        bar = np.einsum('ic,chq->ihq', cells, bb, optimize=True)[row_local]
                        if mode == 'qh':
                            ou = np.einsum('ihq,iq->ih', bar, zu, optimize=True)
                            ov = np.einsum('ihq,iq->ih', bar, zv, optimize=True)
                        else:
                            ou = np.einsum('ihq,ih->iq', bar, zu, optimize=True)
                            ov = np.einsum('ihq,ih->iq', bar, zv, optimize=True)
                np.add.at(out, uu, weight[:,None]*ou)
                np.add.at(out, vv, weight[:,None]*ov)
        if diagnostics['unresolved_positive_rows']:
            diagnostics['full_model_treatment_complete']=False
        self.last_action_diagnostics=diagnostics
        return out

    def action_q(self, q_nodes: np.ndarray, chunks: Iterable[AttachmentChunk], *,
                 out: np.ndarray | None = None) -> np.ndarray:
        """Return Σ_i (g_i/G) E[phi phiᵀ] ⊗ C_i acting on node×64 Q."""
        q = self._node_array('q_nodes', q_nodes, Q)
        return self._compute('qq', q, chunks, self._output(out,Q), None)

    def action_q_to_h_block(self, q_nodes: np.ndarray, B_block: np.ndarray,
                            chunks: Iterable[AttachmentChunk], *,
                            out: np.ndarray | None = None) -> np.ndarray:
        """Q→one H block; callers assemble H blocks without full H output."""
        q = self._node_array('q_nodes', q_nodes, Q)
        bb = np.asarray(B_block)
        if bb.ndim != 3:
            raise ValueError('B_block must be (64,Hblock,64)')
        return self._compute('qh', q, chunks, self._output(out,bb.shape[1]), bb)

    def action_h_block_to_q(self, h_block_nodes: np.ndarray, B_block: np.ndarray,
                            chunks: Iterable[AttachmentChunk], *,
                            out: np.ndarray | None = None) -> np.ndarray:
        """One H block→Q; accumulate all H blocks into the same Q output."""
        bb = np.asarray(B_block)
        if bb.ndim != 3:
            raise ValueError('B_block must be (64,Hblock,64)')
        h = self._node_array('h_block_nodes', h_block_nodes, bb.shape[1])
        return self._compute('hq', h, chunks, self._output(out,Q), bb)
