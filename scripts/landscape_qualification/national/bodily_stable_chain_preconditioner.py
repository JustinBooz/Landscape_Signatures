"""Stable physical-B action and exact-arithmetic degree-2 chain condensation.

B is auxiliary to the unchanged fourth-order H. Its off-diagonal conductances
and physical grounding are kept separately; an assembled CSR is only a possible
AMG preconditioner, never the authority for a fresh B residual.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from numba import njit

try:
    from .bodily_chain_preconditioner import _extract_chains
except ImportError:
    from bodily_chain_preconditioner import _extract_chains


@njit
def _difference_action(indptr, indices, weights, ground, x):
    y = np.empty(x.size, np.float64)
    for i in range(x.size):
        value = ground[i] * x[i]
        for p in range(indptr[i], indptr[i + 1]):
            value += weights[p] * (x[i] - x[indices[p]])
        y[i] = value
    return y


@njit
def _pair_check(indptr, indices, data):
    max_abs = 0.0
    max_rel = 0.0
    for i in range(indptr.size - 1):
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            lo, hi = indptr[j], indptr[j + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < i:
                    lo = mid + 1
                else:
                    hi = mid
            if lo >= indptr[j + 1] or indices[lo] != i:
                raise ValueError('missing symmetric off-diagonal partner')
            diff = abs(data[p] - data[lo])
            scale = max(abs(data[p]), abs(data[lo]))
            if diff > 32 * 2.220446049250313e-16 * scale:
                raise ValueError('material asymmetric off-diagonal pair')
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, diff / scale)
    return max_abs, max_rel


@njit
def _elimination_degree(indptr, data):
    n = indptr.size - 1
    degree = np.empty(n, np.int32)
    forced_count = 0
    for i in range(n):
        d = indptr[i + 1] - indptr[i]
        forced = False
        for p in range(indptr[i], indptr[i + 1]):
            if data[p] <= 0.0:
                forced = True
        degree[i] = 3 if forced else d
        if forced:
            forced_count += 1
    return degree, forced_count


@njit
def _factor(ptr, nodes, next_weight, left_weight, diagonal):
    piv = np.empty(nodes.size, np.float64)
    ell = np.zeros(nodes.size, np.float64)
    for c in range(left_weight.size):
        first, end = ptr[c], ptr[c + 1]
        for j in range(first, end):
            d = diagonal[nodes[j]]
            if j == first:
                p = d
            else:
                off = -next_weight[j - 1]
                ell[j] = off / piv[j - 1]
                p = d - ell[j] * off
            if not np.isfinite(p) or p <= 0:
                raise ValueError('nonpositive/nonfinite chain pivot')
            piv[j] = p
    return piv, ell


@njit
def _solve_chains(ptr, nodes, next_weight, piv, ell, rhs):
    out = np.empty(nodes.size, np.float64)
    for c in range(ptr.size - 1):
        first, end = ptr[c], ptr[c + 1]
        for j in range(first, end):
            out[j] = (rhs[nodes[j]] + (next_weight[j - 1] * out[j - 1]
                                       if j > first else 0.0)) / piv[j]
        for j in range(end - 2, first - 1, -1):
            out[j] -= ell[j + 1] * out[j + 1]
    return out


@njit
def _boundary_responses(n_full, ptr, nodes, next_weight, left_weight, piv, ell):
    left_rhs = np.zeros(n_full, np.float64)
    right_rhs = np.zeros(n_full, np.float64)
    for c in range(left_weight.size):
        left_rhs[nodes[ptr[c]]] = left_weight[c]
        right_rhs[nodes[ptr[c + 1] - 1]] = next_weight[ptr[c + 1] - 1]
    z_left = _solve_chains(ptr, nodes, next_weight, piv, ell, left_rhs)
    z_right = _solve_chains(ptr, nodes, next_weight, piv, ell, right_rhs)
    return z_left, z_right


@njit
def _schur_chains(retained_ground, old_to_new, ptr, left, right,
                  next_weight, left_weight, z_left, z_right, ground_interior):
    chain_count = left.size
    edge_left = np.empty(2 * chain_count, np.int32)
    edge_right = np.empty(2 * chain_count, np.int32)
    edge_weight = np.empty(2 * chain_count, np.float64)
    count = 0
    max_cross_abs_disagreement = 0.0
    max_cross_rel_disagreement = 0.0
    accumulated_rounding_count = 0
    longest_chain = 0
    for c in range(chain_count):
        first, end = ptr[c], ptr[c + 1]
        length = end - first
        longest_chain = max(longest_chain, length)
        wl, wr = left_weight[c], next_weight[end - 1]
        effective_left = wl * z_right[first]
        effective_right = wr * z_left[end - 1]
        scale = max(abs(effective_left), abs(effective_right))
        difference = abs(effective_left - effective_right)
        relative = difference / scale if scale else 0.0
        base_guard = 64 * 2.220446049250313e-16
        # Each boundary response traverses the full chain recurrence. The
        # O(length*eps) comparison allowance is capped, never absolute, and
        # every acceptance beyond the one-step allowance is reported.
        guard = min(1e-8, base_guard * length)
        if relative > guard:
            raise ValueError('materially asymmetric Schur cross term')
        max_cross_abs_disagreement = max(max_cross_abs_disagreement, difference)
        max_cross_rel_disagreement = max(max_cross_rel_disagreement, relative)
        if relative > base_guard:
            accumulated_rounding_count += 1
        ra, rb = old_to_new[left[c]], old_to_new[right[c]]
        retained_ground[ra] += wl * ground_interior[first]
        retained_ground[rb] += wr * ground_interior[end - 1]
        if ra != rb:
            effective = 0.5 * (effective_left + effective_right)
            edge_left[count], edge_right[count], edge_weight[count] = ra, rb, effective
            count += 1
            edge_left[count], edge_right[count], edge_weight[count] = rb, ra, effective
            count += 1
    return (retained_ground, edge_left[:count].copy(),
            edge_right[:count].copy(), edge_weight[:count].copy(),
            max_cross_abs_disagreement, max_cross_rel_disagreement,
            accumulated_rounding_count, longest_chain)


@njit
def _condense_stable(rhs, retained_nodes, old_to_new, ptr, left, right,
                     next_weight, left_weight, interior):
    reduced = rhs[retained_nodes].copy()
    for c in range(left.size):
        first, end = ptr[c], ptr[c + 1]
        reduced[old_to_new[left[c]]] += left_weight[c] * interior[first]
        reduced[old_to_new[right[c]]] += next_weight[end - 1] * interior[end - 1]
    return reduced


@njit
def _reconstruct_stable(n, retained_nodes, old_to_new, ptr, nodes, left, right,
                        ground, next_weight, piv, ell, z_right, retained_solution, rhs):
    x = np.empty(n, np.float64)
    x[retained_nodes] = retained_solution
    local_rhs = np.zeros(n, np.float64)
    for c in range(left.size):
        xl = retained_solution[old_to_new[left[c]]]
        for j in range(ptr[c], ptr[c + 1]):
            node = nodes[j]
            local_rhs[node] = rhs[node] - ground[node] * xl
    local = _solve_chains(ptr, nodes, next_weight, piv, ell, local_rhs)
    for c in range(left.size):
        xl = retained_solution[old_to_new[left[c]]]
        xr = retained_solution[old_to_new[right[c]]]
        for j in range(ptr[c], ptr[c + 1]):
            x[nodes[j]] = xl + local[j] + z_right[j] * (xr - xl)
    return x


@dataclass
class StableCondensedRHS:
    reduced_rhs: np.ndarray
    interior_rhs: np.ndarray


class StablePhysicalChainB:
    """Physical auxiliary B from P1 M/S, with stable original/reduced applies.

    Off-diagonal B_ij = -w_ij, B 1 = g = kappa² M 1 + shift.
    A chain interior must have exactly two strictly positive incident weights.
    Endpoints of zero/negative weights remain retained.
    """

    def __init__(self, M: sp.spmatrix, S: sp.spmatrix, rdiag: np.ndarray,
                 *, kappa: float, lam: float):
        if not sp.issparse(M) or not sp.issparse(S) or M.shape != S.shape or M.shape[0] != M.shape[1]:
            raise ValueError('M and S must be equal-sized square sparse matrices')
        if not np.isfinite(kappa) or kappa < 0 or not np.isfinite(lam) or lam <= 0:
            raise ValueError('invalid kappa/lambda')
        self.n = M.shape[0]
        if self.n == 0 or self.n >= np.iinfo(np.int32).max:
            raise ValueError('unsupported node count')
        rdiag = np.asarray(rdiag, np.float64)
        if rdiag.shape != (self.n,) or not np.isfinite(rdiag).all() or np.any(rdiag < 0):
            raise ValueError('invalid observation diagonal')
        M = M.tocsr(copy=True).astype(np.float64)
        S = S.tocsr(copy=True).astype(np.float64)
        for A in (M, S):
            A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
            if not np.isfinite(A.data).all():
                raise ValueError('nonfinite P1 matrix')
        mass_row = np.asarray(M.sum(axis=1)).ravel()
        if np.any(mass_row < 0):
            raise ValueError('negative mass row sum')
        safe_mass = np.where(mass_row > 0, mass_row, 1.0)
        shift = np.sqrt(safe_mass * rdiag / lam)
        shift[(mass_row == 0) & (rdiag == 0)] = 1.0
        self.ground = kappa**2 * mass_row + shift
        if not np.isfinite(self.ground).all() or np.any(self.ground <= 0):
            raise ValueError('B requires positive physical grounding')
        # Only off-diagonal coefficients are needed: no large stiffness
        # diagonal is ever combined with tiny physical grounding here.
        W = -(S + kappa**2 * M).tocsr()
        W.setdiag(0)
        W.eliminate_zeros()
        W.sort_indices()
        self.max_pair_asymmetry, self.max_pair_relative_asymmetry = _pair_check(
            W.indptr, W.indices, W.data)
        # Accepted at most 32-ulp pair noise is explicitly recorded above.
        if self.max_pair_asymmetry:
            W = ((W + W.T) * 0.5).tocsr()
            W.eliminate_zeros(); W.sort_indices()
        self.W = W
        self.negative_pair_count = int(np.count_nonzero(W.data < 0) // 2)
        degree, self.forced_endpoint_count = _elimination_degree(W.indptr, W.data)
        # The existing compiled graph walker only uses nonzero off-diagonals;
        # -W has the actual B off-diagonal signs and identical connectivity.
        offdiag_B = -W
        (retained, self.ptr, self.nodes, negative_next,
         self.left, self.right, negative_left) = _extract_chains(
             offdiag_B.indptr, offdiag_B.indices, offdiag_B.data, degree)
        self.next_weight = -negative_next
        self.left_weight = -negative_left
        if np.any(self.next_weight <= 0) or np.any(self.left_weight <= 0):
            raise ValueError('nonpositive edge entered a chain interior')
        self.retained_nodes = np.flatnonzero(retained).astype(np.int32)
        self.old_to_new = np.full(self.n, -1, np.int32)
        self.old_to_new[self.retained_nodes] = np.arange(self.retained_nodes.size, dtype=np.int32)
        if self.retained_nodes.size + self.nodes.size != self.n:
            raise ValueError('chain partition missed original nodes')
        diagonal = np.asarray(W.sum(axis=1)).ravel() + self.ground
        self.piv, self.ell = _factor(self.ptr, self.nodes, self.next_weight,
                                     self.left_weight, diagonal)
        self.z_left, self.z_right = _boundary_responses(self.n, self.ptr, self.nodes,
            self.next_weight, self.left_weight, self.piv, self.ell)
        self.ground_interior = _solve_chains(self.ptr, self.nodes,
            self.next_weight, self.piv, self.ell, self.ground)
        self.reduced_ground = self.ground[self.retained_nodes].copy()
        (self.reduced_ground, edge_left, edge_right, edge_weight,
         self.max_cross_abs_disagreement, self.max_cross_rel_disagreement,
         self.accumulated_rounding_chain_count, self.longest_chain) = _schur_chains(
            self.reduced_ground, self.old_to_new, self.ptr, self.left, self.right,
            self.next_weight, self.left_weight, self.z_left, self.z_right,
            self.ground_interior)
        direct = W[self.retained_nodes, :][:, self.retained_nodes].tocsr()
        paths = sp.coo_matrix((edge_weight, (edge_left, edge_right)), shape=direct.shape).tocsr()
        self.reduced_W = (direct + paths).tocsr()
        self.reduced_W.setdiag(0); self.reduced_W.eliminate_zeros(); self.reduced_W.sort_indices()
        if not np.isfinite(self.reduced_ground).all() or np.any(self.reduced_ground <= 0):
            raise ValueError('invalid grounded reduced operator')
        # This CSR is solely for an AMG hierarchy. Do not use its matvec for
        # acceptance; the diagonal can lose weak constant-mode grounding.
        self.reduced_for_amg = (sp.diags(np.asarray(self.reduced_W.sum(axis=1)).ravel()
                                         + self.reduced_ground, format='csr') - self.reduced_W).tocsr()

    def action(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.n,):
            raise ValueError('wrong full-node vector shape')
        return _difference_action(self.W.indptr, self.W.indices, self.W.data, self.ground, x)

    def reduced_action(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.retained_nodes.size,):
            raise ValueError('wrong retained-node vector shape')
        return _difference_action(self.reduced_W.indptr, self.reduced_W.indices,
                                  self.reduced_W.data, self.reduced_ground, x)

    def condense_rhs(self, rhs: np.ndarray) -> StableCondensedRHS:
        rhs = np.asarray(rhs, np.float64)
        if rhs.shape != (self.n,) or not np.isfinite(rhs).all():
            raise ValueError('invalid full-node right-hand side')
        interior = _solve_chains(self.ptr, self.nodes, self.next_weight,
                                 self.piv, self.ell, rhs)
        reduced = _condense_stable(rhs, self.retained_nodes, self.old_to_new,
            self.ptr, self.left, self.right, self.next_weight, self.left_weight,
            interior)
        return StableCondensedRHS(reduced, interior)

    def reconstruct(self, retained_solution: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        retained_solution = np.asarray(retained_solution, np.float64)
        rhs = np.asarray(rhs, np.float64)
        if retained_solution.shape != (self.retained_nodes.size,) or rhs.shape != (self.n,):
            raise ValueError('wrong solution/RHS shape')
        # Exact-arithmetic identity: x_I=x_left+T^-1(b_I-g_I*x_left)
        # +z_right*(x_right-x_left). The two chain passes are compiled.
        return _reconstruct_stable(self.n, self.retained_nodes, self.old_to_new,
            self.ptr, self.nodes, self.left, self.right, self.ground,
            self.next_weight, self.piv, self.ell, self.z_right,
            retained_solution, rhs)

    def solve_fixture(self, rhs: np.ndarray) -> tuple[np.ndarray, dict]:
        if self.retained_nodes.size > 100_000:
            raise MemoryError('fixture-only direct reduced solve')
        condensed = self.condense_rhs(rhs)
        xr = spsolve(self.reduced_for_amg, condensed.reduced_rhs)
        x = self.reconstruct(xr, rhs)
        b = np.asarray(rhs, np.float64)
        residual = b - self.action(x)
        return x, dict(stable_relative_residual=float(np.linalg.norm(residual) / max(np.linalg.norm(b), 1e-300)),
                       max_absolute_residual=float(np.max(np.abs(residual))))

    def memory_count(self) -> dict:
        arrays = (self.ground, self.ptr, self.nodes, self.next_weight,
                  self.left, self.right, self.left_weight, self.retained_nodes,
                  self.old_to_new, self.piv, self.ell, self.z_left,
                  self.z_right, self.ground_interior, self.reduced_ground)
        csr = (self.W, self.reduced_W, self.reduced_for_amg)
        return dict(original_nodes=self.n,
                    retained_nodes=int(self.retained_nodes.size),
                    interior_nodes=int(self.nodes.size),
                    chains=int(self.left.size),
                    negative_offdiagonal_pairs=self.negative_pair_count,
                    forced_retained_endpoints=self.forced_endpoint_count,
                    max_cross_abs_disagreement=float(self.max_cross_abs_disagreement),
                    max_cross_rel_disagreement=float(self.max_cross_rel_disagreement),
                    accumulated_rounding_chain_count=int(self.accumulated_rounding_chain_count),
                    longest_chain=int(self.longest_chain),
                    array_bytes=int(sum(a.nbytes for a in arrays)),
                    csr_bytes=int(sum(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes for a in csr)),
                    persistent_total_bytes=int(sum(a.nbytes for a in arrays) +
                                               sum(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes for a in csr)))
