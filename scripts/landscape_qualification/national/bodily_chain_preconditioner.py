"""Exact degree-2-chain static condensation of a supplied SPD B matrix.

Only the auxiliary second-order B system is condensed.  All original node
indices remain addressable, and reconstruction returns one value per node.
The reduced system still needs a qualified solver on national data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from numba import njit


@njit
def _degree_and_diag(indptr, indices, data):
    n = indptr.size - 1
    degree = np.zeros(n, np.int32)
    diag = np.zeros(n, np.float64)
    for i in range(n):
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if j == i:
                diag[i] += data[p]
            elif data[p] != 0.0:
                degree[i] += 1
    return degree, diag


@njit
def _walk(start, first, first_value, indptr, indices, data, retained, seen,
          ptr, nodes, edge_to_next, left, right, edge_from_left,
          chain_count, node_count):
    if retained[first] or seen[first]:
        return chain_count, node_count
    prev = start
    curr = first
    ptr[chain_count] = node_count
    left[chain_count] = start
    edge_from_left[chain_count] = first_value
    while not retained[curr]:
        if seen[curr]:
            raise ValueError('degree-2 traversal encountered an already used interior node')
        seen[curr] = 1
        nodes[node_count] = curr
        nxt = -1
        coeff = 0.0
        for p in range(indptr[curr], indptr[curr + 1]):
            j = indices[p]
            if j != curr and data[p] != 0.0 and j != prev:
                if nxt != -1:
                    raise ValueError('interior node has more than two unique neighbors')
                nxt = j
                coeff = data[p]
        if nxt == -1:
            raise ValueError('degree-2 traversal found a dead end')
        edge_to_next[node_count] = coeff
        node_count += 1
        prev, curr = curr, nxt
        if node_count > nodes.size:
            raise ValueError('chain traversal exceeded node count')
    right[chain_count] = curr
    chain_count += 1
    ptr[chain_count] = node_count
    return chain_count, node_count


@njit
def _extract_chains(indptr, indices, data, degree):
    n = degree.size
    retained = degree != 2
    seen = np.zeros(n, np.uint8)
    ptr = np.empty(n + 1, np.int32)
    nodes = np.empty(n, np.int32)
    edge_to_next = np.empty(n, np.float64)
    left = np.empty(n, np.int32)
    right = np.empty(n, np.int32)
    edge_from_left = np.empty(n, np.float64)
    chain_count = 0
    node_count = 0
    ptr[0] = 0
    # Every path touching a junction/leaf is traced once; marked interiors
    # prevent its other endpoint from repeating it.
    for i in range(n):
        if retained[i]:
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                if j != i and data[p] != 0.0 and not retained[j] and not seen[j]:
                    chain_count, node_count = _walk(i, j, data[p], indptr, indices, data,
                        retained, seen, ptr, nodes, edge_to_next, left, right,
                        edge_from_left, chain_count, node_count)
    # Any unmarked degree-2 component is a cycle.  Keep its first original
    # node as an anchor, then trace the remaining path back to that anchor.
    for i in range(n):
        if degree[i] == 2 and not seen[i]:
            retained[i] = True
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                if j != i and data[p] != 0.0 and not retained[j] and not seen[j]:
                    chain_count, node_count = _walk(i, j, data[p], indptr, indices, data,
                        retained, seen, ptr, nodes, edge_to_next, left, right,
                        edge_from_left, chain_count, node_count)
    for i in range(n):
        if degree[i] == 2 and not retained[i] and not seen[i]:
            raise ValueError('degree-2 node was not assigned to a chain')
    # Slices alone would keep the N-sized work buffers alive for every chain
    # array, obscuring the actual persistent memory cost on the national graph.
    return (retained, ptr[:chain_count + 1].copy(), nodes[:node_count].copy(),
            edge_to_next[:node_count].copy(), left[:chain_count].copy(),
            right[:chain_count].copy(), edge_from_left[:chain_count].copy())


@njit
def _factor_and_boundary(ptr, nodes, edge_to_next, edge_from_left, diag,
                         pivot_guard):
    total = nodes.size
    chains = edge_from_left.size
    piv = np.empty(total, np.float64)
    ell = np.zeros(total, np.float64)
    z_left = np.empty(total, np.float64)
    z_right = np.empty(total, np.float64)
    work = np.empty(total, np.float64)
    aa = np.empty(chains, np.float64)
    bb = np.empty(chains, np.float64)
    ab = np.empty(chains, np.float64)
    for c in range(chains):
        first = ptr[c]
        end = ptr[c + 1]
        if first == end:
            raise ValueError('empty chain is not an interior elimination')
        for j in range(first, end):
            d = diag[nodes[j]]
            if j == first:
                p = d
            else:
                off = edge_to_next[j - 1]
                ell[j] = off / piv[j - 1]
                p = d - ell[j] * off
            if not np.isfinite(p) or p <= 0.0:
                raise ValueError('nonpositive/nonfinite chain elimination pivot')
            if p <= pivot_guard * max(abs(d), 1e-300):
                raise ValueError('chain pivot lost significant digits to cancellation')
            piv[j] = p
        # T^-1 times the left boundary coupling c_first*e_1.
        for j in range(first, end):
            rhs = edge_from_left[c] if j == first else 0.0
            work[j] = (rhs - (edge_to_next[j - 1] * work[j - 1] if j > first else 0.0)) / piv[j]
        for j in range(end - 1, first - 1, -1):
            z_left[j] = work[j] - (ell[j + 1] * z_left[j + 1] if j + 1 < end else 0.0)
        # T^-1 times the right boundary coupling c_last*e_m.
        for j in range(first, end):
            rhs = edge_to_next[end - 1] if j == end - 1 else 0.0
            work[j] = (rhs - (edge_to_next[j - 1] * work[j - 1] if j > first else 0.0)) / piv[j]
        for j in range(end - 1, first - 1, -1):
            z_right[j] = work[j] - (ell[j + 1] * z_right[j + 1] if j + 1 < end else 0.0)
        aa[c] = -edge_from_left[c] * z_left[first]
        bb[c] = -edge_to_next[end - 1] * z_right[end - 1]
        ab_l = -edge_from_left[c] * z_right[first]
        ab_r = -edge_to_next[end - 1] * z_left[end - 1]
        if abs(ab_l - ab_r) > 1e-10 * max(1.0, abs(ab_l), abs(ab_r)):
            raise ValueError('left/right Schur cross terms disagree')
        ab[c] = 0.5 * (ab_l + ab_r)
    return piv, ell, z_left, z_right, aa, bb, ab


@njit
def _condense_rhs(rhs, retained_nodes, old_to_new, ptr, nodes, edge_to_next,
                  edge_from_left, left, right, piv, ell):
    reduced_rhs = rhs[retained_nodes].copy()
    interior_solution = np.empty(nodes.size, np.float64)
    for c in range(left.size):
        first, end = ptr[c], ptr[c + 1]
        for j in range(first, end):
            interior_solution[j] = (rhs[nodes[j]] -
                (edge_to_next[j - 1] * interior_solution[j - 1] if j > first else 0.0)) / piv[j]
        for j in range(end - 2, first - 1, -1):
            interior_solution[j] -= ell[j + 1] * interior_solution[j + 1]
        reduced_rhs[old_to_new[left[c]]] -= edge_from_left[c] * interior_solution[first]
        reduced_rhs[old_to_new[right[c]]] -= edge_to_next[end - 1] * interior_solution[end - 1]
    return reduced_rhs, interior_solution


@njit
def _back_substitute(n, retained_nodes, reduced_solution, ptr, nodes,
                     left, right, old_to_new, z_left, z_right, interior_solution):
    x = np.empty(n, np.float64)
    for j in range(retained_nodes.size):
        x[retained_nodes[j]] = reduced_solution[j]
    for c in range(left.size):
        xl = reduced_solution[old_to_new[left[c]]]
        xr = reduced_solution[old_to_new[right[c]]]
        for j in range(ptr[c], ptr[c + 1]):
            x[nodes[j]] = interior_solution[j] - z_left[j] * xl - z_right[j] * xr
    return x


@dataclass
class CondensedRHS:
    reduced_rhs: np.ndarray
    interior_solution: np.ndarray


class Degree2ChainCondensation:
    """Exact Schur complement of degree-2 interiors in an SPD CSR B.

    This class neither changes B nor approximates its retained-node Schur
    complement.  `solve` uses sparse direct solve for small fixtures; a
    qualified national reduced-system solver is intentionally separate.
    """

    def __init__(self, B: sp.spmatrix, *, pivot_guard: float = 1e-12,
                 check_symmetry: bool = True):
        if not sp.issparse(B) or B.shape[0] != B.shape[1] or B.shape[0] == 0:
            raise ValueError('B must be nonempty sparse square')
        if not 0 <= pivot_guard < 1:
            raise ValueError('invalid pivot guard')
        B = B.tocsr(copy=True).astype(np.float64)
        B.sum_duplicates()
        B.eliminate_zeros()
        B.sort_indices()
        if not np.isfinite(B.data).all():
            raise ValueError('nonfinite B entries')
        if check_symmetry:
            asym = B - B.T
            if asym.nnz and np.max(np.abs(asym.data)) > 1e-12 * max(1e-300, np.max(np.abs(B.data))):
                raise ValueError('B must be symmetric')
        self.B = B
        self.n = B.shape[0]
        degree, diag = _degree_and_diag(B.indptr, B.indices, B.data)
        if np.any(diag <= 0):
            raise ValueError('B needs positive diagonal on every node')
        (retained, self.ptr, self.nodes, self.edge_to_next,
         self.left, self.right, self.edge_from_left) = _extract_chains(
             B.indptr, B.indices, B.data, degree)
        self.retained_nodes = np.flatnonzero(retained).astype(np.int32)
        self.old_to_new = np.full(self.n, -1, np.int32)
        self.old_to_new[self.retained_nodes] = np.arange(self.retained_nodes.size, dtype=np.int32)
        if self.retained_nodes.size + self.nodes.size != self.n:
            raise ValueError('condensation did not partition every original node')
        (self.piv, self.ell, self.z_left, self.z_right,
         aa, bb, ab) = _factor_and_boundary(self.ptr, self.nodes,
             self.edge_to_next, self.edge_from_left, diag, pivot_guard)
        l = self.old_to_new[self.left]
        r = self.old_to_new[self.right]
        correction = sp.coo_matrix((np.concatenate((aa, bb, ab, ab)),
                                    (np.concatenate((l, r, l, r)),
                                     np.concatenate((l, r, r, l)))),
                                   shape=(self.retained_nodes.size, self.retained_nodes.size)).tocsr()
        self.reduced = (B[self.retained_nodes, :][:, self.retained_nodes] + correction).tocsr()
        self.reduced.sum_duplicates()
        self.reduced.sort_indices()
        reduced_diag = self.reduced.diagonal()
        if np.any(reduced_diag <= 0) or not np.isfinite(self.reduced.data).all():
            raise ValueError('condensed B lost positive diagonal or finite entries')
        base_diag = diag[self.retained_nodes]
        if np.any(reduced_diag <= pivot_guard * np.maximum(np.abs(base_diag), 1e-300)):
            raise ValueError('retained Schur diagonal lost significant digits')

    @property
    def chain_count(self) -> int:
        return int(self.left.size)

    def condense_rhs(self, rhs: np.ndarray) -> CondensedRHS:
        rhs = np.asarray(rhs, np.float64)
        if rhs.shape != (self.n,) or not np.isfinite(rhs).all():
            raise ValueError('invalid full B right-hand side')
        reduced_rhs, interior_solution = _condense_rhs(
            rhs, self.retained_nodes, self.old_to_new, self.ptr, self.nodes,
            self.edge_to_next, self.edge_from_left, self.left, self.right,
            self.piv, self.ell)
        return CondensedRHS(reduced_rhs, interior_solution)

    def reconstruct(self, reduced_solution: np.ndarray, condensed: CondensedRHS) -> np.ndarray:
        reduced_solution = np.asarray(reduced_solution, np.float64)
        if reduced_solution.shape != (self.retained_nodes.size,):
            raise ValueError('wrong retained-node solution shape')
        if condensed.interior_solution.shape != (self.nodes.size,):
            raise ValueError('wrong interior RHS state')
        return _back_substitute(self.n, self.retained_nodes, reduced_solution,
            self.ptr, self.nodes, self.left, self.right, self.old_to_new,
            self.z_left, self.z_right, condensed.interior_solution)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Fixture-only exact reduced solve; do not use sparse LU nationally."""
        if self.retained_nodes.size > 100_000:
            raise MemoryError('fixture-only sparse direct solve guard: reduced system exceeds 100,000 nodes')
        condensed = self.condense_rhs(rhs)
        retained_solution = spsolve(self.reduced, condensed.reduced_rhs)
        x = self.reconstruct(retained_solution, condensed)
        fresh = np.linalg.norm(np.asarray(rhs) - self.B @ x) / max(np.linalg.norm(rhs), 1e-300)
        if not np.isfinite(fresh) or fresh > 1e-8:
            raise RuntimeError(f'full original-B fresh residual failed: {fresh}')
        return x

    def memory_count(self) -> dict:
        arrays = [self.ptr, self.nodes, self.edge_to_next, self.left, self.right,
                  self.edge_from_left, self.piv, self.ell, self.z_left,
                  self.z_right, self.retained_nodes, self.old_to_new]
        original_csr_bytes = self.B.data.nbytes + self.B.indices.nbytes + self.B.indptr.nbytes
        reduced_csr_bytes = self.reduced.data.nbytes + self.reduced.indices.nbytes + self.reduced.indptr.nbytes
        chain_array_bytes = sum(a.nbytes for a in arrays)
        return dict(original_nodes=self.n, retained_nodes=int(self.retained_nodes.size),
                    interior_nodes=int(self.nodes.size), chains=self.chain_count,
                    original_csr_bytes=int(original_csr_bytes),
                    chain_array_bytes=int(chain_array_bytes),
                    reduced_csr_bytes=int(reduced_csr_bytes),
                    persistent_total_bytes=int(original_csr_bytes + chain_array_bytes + reduced_csr_bytes),
                    per_rhs_state_bytes=int(8 * (self.n + self.retained_nodes.size + self.nodes.size)))
