"""Sparse low-frequency regional basis for a metric-edge pedestrian field.

This is a deterministic numerical approximation on supplied topology. It is
not fitted to visual outcomes and makes no GP calibration or posterior claim.
Each connected metric component receives its own constant and nonconstant
modes; no basis function crosses a missing pedestrian connection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from pedestrian_metric_graph import MetricGraphSPDE


def _sparse_bytes(matrix: sparse.spmatrix) -> int:
    """Bytes in a CSC/CSR matrix's three primary arrays."""
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


@dataclass(frozen=True)
class MetricGraphBasis:
    """Low generalized modes with a registered frequentist alpha=2 penalty.

    Columns of ``phi`` are ``sqrt(L_c) * u`` on component ``c``, where
    ``K_c u = lambda M_c u`` and ``u.T M_c u = 1``. Thus each column has
    mean-length squared norm one: ``phi.T M phi / L_c = I`` within its
    component. ``L_c`` is the total physical edge length in that component.
    For coefficients ``a``, the dimensionless alpha=2 regularizer is
    ``sum_j (1 + lambda_j / kappa**2)**2 * a_j**2``. This equals each
    component's ``f.T Q f / (L_c * kappa**4)`` for ``f = phi @ a`` and the
    consistent-mass operator. It is a regularized loss term, not a prior or
    posterior.

    A global mode budget is allocated across components by repeatedly giving
    the next mode to the unsaturated component with the largest ``L/(m+1)``.
    Every component first receives one constant mode. An eigensolver requires
    ``m < node_count`` for each component; a full basis is intentionally out
    of scope. The sparse CSR ``phi`` is block-supported across components.
    """

    graph: MetricGraphSPDE
    phi: sparse.csr_matrix
    eigenvalues: np.ndarray
    penalty: np.ndarray
    mode_components: np.ndarray
    component_lengths: np.ndarray
    modes_per_component: np.ndarray
    node_components: np.ndarray
    factor_nnz_per_component: np.ndarray
    factor_storage_bytes_per_component: np.ndarray

    @staticmethod
    def preflight_storage_estimate(
        graph: MetricGraphSPDE, mode_budget: int, *, lu_fill_multiplier: float = 10.0
    ) -> dict[str, int | float | bool]:
        """Cheap planning estimate before sparse shift-invert factorization.

        CSR features can contain at most ``nodes * modes`` entries. LU fill is
        topology-dependent, so the caller-supplied multiplier is a planning
        scenario, not a hard memory bound. Factorization peak memory may be
        materially higher than the stored L/U arrays reported after ``build``.
        """
        if not isinstance(graph, MetricGraphSPDE):
            raise TypeError("graph must be a MetricGraphSPDE")
        if isinstance(mode_budget, (bool, np.bool_)) or not isinstance(
            mode_budget, (int, np.integer)
        ) or mode_budget < 1:
            raise ValueError("mode_budget must be a positive integer")
        if not np.isfinite(lu_fill_multiplier) or lu_fill_multiplier < 1:
            raise ValueError("lu_fill_multiplier must be finite and >= 1")
        # float64 data + int64 index is conservative for SciPy's usual int32
        # sparse indices. This is storage only, not eigsh workspace or peak.
        entries = graph.node_count * int(mode_budget)
        return {
            "basis_csr_upper_storage_bytes": 16 * entries + 8 * (graph.node_count + 1),
            "factor_lu_scenario_storage_bytes": int(
                16 * lu_fill_multiplier * (graph.mass.nnz + graph.stiffness.nnz)
            ),
            "lu_fill_multiplier_assumed": float(lu_fill_multiplier),
            "factor_peak_memory_bounded_by_estimate": False,
        }

    @classmethod
    def build(cls, graph: MetricGraphSPDE, mode_budget: int) -> "MetricGraphBasis":
        """Solve low ``K u=lambda M u`` modes without dense node-pair arrays.

        Shift-invert uses one sparse LU of ``K + epsilon M`` per component
        needing nonconstant modes. The returned factor counts/storage are
        measured after factorization; LU fill and peak memory cannot be
        guaranteed from the input graph's nnz alone. Preflight a regional
        graph's size before requesting 128/256/512 modes.
        """
        if not isinstance(graph, MetricGraphSPDE):
            raise TypeError("graph must be a MetricGraphSPDE")
        if graph.mass_lumped:
            raise ValueError("basis requires consistent FEM mass, not hybrid mass_lumped inverse")
        if len(graph.isolated_nodes):
            raise ValueError("isolated vertices have zero geometric edge length; basis rejects them")
        if isinstance(mode_budget, (bool, np.bool_)) or not isinstance(
            mode_budget, (int, np.integer)
        ) or mode_budget < 1:
            raise ValueError("mode_budget must be a positive integer")

        n = graph.node_count
        i, j = graph.endpoints.T
        adjacency = sparse.coo_matrix(
            (np.ones(2 * len(i)),
             (np.concatenate((i, j)), np.concatenate((j, i)))),
            shape=(n, n),
        ).tocsr()
        component_count, labels = connected_components(adjacency, directed=False)
        component_nodes = [np.flatnonzero(labels == c) for c in range(component_count)]
        lengths = np.bincount(labels[i], weights=graph.lengths, minlength=component_count)
        if np.any(lengths <= 0) or not np.array_equal(labels[i], labels[j]):
            raise ValueError("every component must have positive edge length and valid topology")
        capacity = np.array([len(nodes) - 1 for nodes in component_nodes], dtype=np.int64)
        if mode_budget < component_count:
            raise ValueError("mode_budget must cover every disconnected component")
        if mode_budget > int(capacity.sum()):
            raise ValueError("mode_budget exceeds sparse partial-eigensolver capacity")
        allocated = np.ones(component_count, dtype=np.int64)
        for _ in range(mode_budget - component_count):
            score = np.where(allocated < capacity, lengths / (allocated + 1), -np.inf)
            allocated[int(np.argmax(score))] += 1

        row_parts: list[np.ndarray] = []
        col_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        all_eigenvalues: list[np.ndarray] = []
        mode_components: list[np.ndarray] = []
        factor_nnz = np.zeros(component_count, dtype=np.int64)
        factor_bytes = np.zeros(component_count, dtype=np.int64)
        offset = 0
        for c, nodes in enumerate(component_nodes):
            mc = graph.mass[nodes][:, nodes].tocsc()
            kc = graph.stiffness[nodes][:, nodes].tocsc()
            count = int(allocated[c])
            one = np.ones(len(nodes), dtype=np.float64)
            constant = one / np.sqrt(float(one @ (mc @ one)))
            if count == 1:
                eigenvalues = np.array([0.0])
                modes = constant[:, None]
            else:
                # lambda has inverse-length-squared units. A negative shift
                # avoids the singular zero mode while selecting low modes.
                sigma = -1e-8 * graph.kappa**2
                shifted = (kc - sigma * mc).tocsc()
                lu = splu(shifted)
                factor_nnz[c] = lu.L.nnz + lu.U.nnz
                factor_bytes[c] = _sparse_bytes(lu.L) + _sparse_bytes(lu.U)
                inverse = LinearOperator(shifted.shape, matvec=lu.solve, dtype=np.float64)
                start = np.sin(np.arange(len(nodes), dtype=np.float64) + 1)
                eigenvalues, modes = eigsh(
                    kc, k=count, M=mc, sigma=sigma, which="LM",
                    OPinv=inverse, v0=start, tol=1e-10,
                    maxiter=max(1000, 10 * len(nodes)),
                )
                order = np.argsort(eigenvalues)
                eigenvalues = np.maximum(eigenvalues[order], 0.0)
                modes = modes[:, order]
                if eigenvalues[0] > 1e-6 * graph.kappa**2:
                    raise ArithmeticError("component constant mode was not recovered")
                eigenvalues[0] = 0.0
                modes[:, 0] = constant
                # M-orthogonalize against the exact constant and fix signs for
                # stable serialized features, including near-degenerate modes.
                for col in range(1, count):
                    vector = modes[:, col].copy()
                    for previous in range(col):
                        vector -= float(modes[:, previous] @ (mc @ vector)) * modes[:, previous]
                    norm = np.sqrt(float(vector @ (mc @ vector)))
                    if norm < 1e-10:
                        raise ArithmeticError("generalized eigenbasis lost rank")
                    vector /= norm
                    pivot = int(np.argmax(np.abs(vector)))
                    if vector[pivot] < 0:
                        vector *= -1
                    modes[:, col] = vector

            scaled = np.sqrt(lengths[c]) * modes
            row_parts.append(np.repeat(nodes, count))
            col_parts.append(np.tile(np.arange(offset, offset + count), len(nodes)))
            value_parts.append(scaled.ravel())
            all_eigenvalues.append(eigenvalues)
            mode_components.append(np.full(count, c, dtype=np.int64))
            offset += count

        phi = sparse.coo_matrix(
            (np.concatenate(value_parts),
             (np.concatenate(row_parts), np.concatenate(col_parts))),
            shape=(n, mode_budget),
        ).tocsr()
        eigenvalues_out = np.concatenate(all_eigenvalues)
        return cls(
            graph=graph,
            phi=phi,
            eigenvalues=eigenvalues_out,
            penalty=(1 + eigenvalues_out / graph.kappa**2) ** 2,
            mode_components=np.concatenate(mode_components),
            component_lengths=lengths,
            modes_per_component=allocated,
            node_components=labels,
            factor_nnz_per_component=factor_nnz,
            factor_storage_bytes_per_component=factor_bytes,
        )

    def design(self, edge_indices: np.ndarray, fractions: np.ndarray) -> sparse.csr_matrix:
        """Linear observation design at exact edge index and endpoint fraction.

        Fractions run from zero at the supplied first endpoint to one at the
        second; they are not nearest-node approximations. Rows remain sparse
        and supported only on that edge's connected component.
        """
        edges = np.asarray(edge_indices)
        fractions = np.asarray(fractions, dtype=np.float64)
        if edges.ndim != 1 or not np.issubdtype(edges.dtype, np.integer):
            raise ValueError("edge_indices must be a one-dimensional integer array")
        if fractions.shape != edges.shape or not np.all(np.isfinite(fractions)) \
                or np.any(fractions < 0) or np.any(fractions > 1):
            raise ValueError("fractions must be finite in [0, 1], one per edge")
        if np.any(edges < 0) or np.any(edges >= len(self.graph.lengths)):
            raise ValueError("edge index outside graph")
        starts, ends = self.graph.endpoints[edges].T
        left = sparse.diags(1 - fractions, format="csr") @ self.phi[starts]
        right = sparse.diags(fractions, format="csr") @ self.phi[ends]
        return (left + right).tocsr()

    def storage_bytes(self) -> dict[str, int]:
        """Measured CSR basis and post-factorization sparse LU storage bytes."""
        return {
            "phi_csr": _sparse_bytes(self.phi),
            "factor_lu_total": int(self.factor_storage_bytes_per_component.sum()),
        }
