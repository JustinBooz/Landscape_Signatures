"""Continuous metric-edge, linear-FEM approximation to an alpha=2 SPDE.

This is a numerical operator on a supplied, *untrained* metric graph. It is not
an exact metric-graph Gaussian process at finite mesh resolution, and it does
not infer pedestrian access or visual outcomes. Lengths have physical length
units and ``kappa`` has inverse-length units. The consistent mass ``M`` has
length units, stiffness ``K`` inverse-length units, and the resulting precision
``Q`` has inverse-length-cubed units under this normalization.

For nodal values ``f``, a planted finite-element load is ``h = M @ f``; this
module deliberately does not solve or evaluate an original-model footprint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, splu


@dataclass
class MetricGraphSPDE:
    """Matrix-free ``Q = B M^-1 B``, where ``B = kappa² M + K``.

    ``endpoints[e]`` gives the two node indices of undirected edge ``e`` and
    ``lengths[e]`` its positive physical length. An edge split must be supplied
    as separate edges and a shared node. Parallel duplicate pairs and loops
    are rejected because their topology would otherwise be ambiguous here.

    Isolated vertices have zero metric-edge measure, so their consistent mass
    is singular. By default they raise an error. ``isolated_mass`` explicitly
    assigns each isolated vertex an atomic mass in length units, yielding an
    independent scalar component; this is a modelling convention, not a
    continuous-edge contribution. Disconnected non-isolated components need
    no special handling and remain independent blocks.

    ``mass_lumped=True`` is an explicitly approximate diagonal mass option.
    The default uses a sparse solve with the consistent FEM mass matrix.
    """

    node_count: int
    endpoints: np.ndarray
    lengths: np.ndarray
    kappa: float
    mass_lumped: bool = False
    isolated_mass: float | None = None
    mass: sparse.csc_matrix = field(init=False, repr=False)
    stiffness: sparse.csc_matrix = field(init=False, repr=False)
    b: sparse.csc_matrix = field(init=False, repr=False)
    isolated_nodes: np.ndarray = field(init=False, repr=False)
    _mass_factor: object = field(init=False, repr=False, default=None)
    _mass_diagonal: np.ndarray | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if isinstance(self.node_count, (bool, np.bool_)) or not isinstance(
            self.node_count, (int, np.integer)
        ) or self.node_count < 1:
            raise ValueError("node_count must be a positive integer")
        if not np.isfinite(self.kappa) or self.kappa <= 0:
            raise ValueError("kappa must be finite and positive (inverse length)")
        if not isinstance(self.mass_lumped, (bool, np.bool_)):
            raise ValueError("mass_lumped must be boolean")

        raw = np.asarray(self.endpoints)
        if raw.ndim != 2 or raw.shape[1] != 2 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("endpoints must be an (edges, 2) integer array")
        ends = raw.astype(np.int64, copy=True)
        if np.any(ends < 0) or np.any(ends >= self.node_count):
            raise ValueError("edge endpoint outside node_count")
        if np.any(ends[:, 0] == ends[:, 1]):
            raise ValueError("self-loops are unsupported")
        canonical = np.sort(ends, axis=1)
        if len(canonical) != len({tuple(pair) for pair in canonical.tolist()}):
            raise ValueError("duplicate undirected edge endpoints are unsupported")

        lens = np.asarray(self.lengths, dtype=np.float64)
        if lens.ndim != 1 or len(lens) != len(ends):
            raise ValueError("one physical length is required per edge")
        if not np.all(np.isfinite(lens)) or np.any(lens <= 0):
            raise ValueError("every edge length must be finite and positive")
        if self.isolated_mass is not None and (
            not np.isfinite(self.isolated_mass) or self.isolated_mass <= 0
        ):
            raise ValueError("isolated_mass must be finite and positive (length)")

        degree = np.bincount(ends.ravel(), minlength=self.node_count)
        self.isolated_nodes = np.flatnonzero(degree == 0)
        if len(self.isolated_nodes) and self.isolated_mass is None:
            raise ValueError(
                "isolated vertices have zero edge mass; supply isolated_mass "
                "(length units) explicitly or omit them"
            )
        self.endpoints = ends
        self.lengths = lens.copy()

        # Each local 2x2 block is assembled from the standard linear-element
        # integrals. COO sums contributions at shared vertices without any
        # dense node-by-node allocation.
        i, j = ends.T
        rows = np.concatenate((i, i, j, j))
        cols = np.concatenate((i, j, i, j))
        mass_values = np.concatenate((lens / 3, lens / 6, lens / 6, lens / 3))
        inv_length = 1 / lens
        stiff_values = np.concatenate((inv_length, -inv_length, -inv_length, inv_length))
        shape = (self.node_count, self.node_count)
        mass = sparse.coo_matrix((mass_values, (rows, cols)), shape=shape).tocsc()
        if len(self.isolated_nodes):
            atom = sparse.coo_matrix(
                (np.full(len(self.isolated_nodes), self.isolated_mass),
                 (self.isolated_nodes, self.isolated_nodes)),
                shape=shape,
            ).tocsc()
            mass = mass + atom
        self.mass = mass
        self.stiffness = sparse.coo_matrix(
            (stiff_values, (rows, cols)), shape=shape
        ).tocsc()
        self.b = (self.kappa**2 * self.mass + self.stiffness).tocsc()
        if self.mass_lumped:
            self._mass_diagonal = np.asarray(self.mass.sum(axis=1)).ravel()
        else:
            self._mass_factor = splu(self.mass)

    def solve_mass(self, rhs: np.ndarray) -> np.ndarray:
        """Apply the consistent sparse mass solve, or labelled lumped inverse."""
        vector = np.asarray(rhs, dtype=np.float64)
        if vector.shape != (self.node_count,) or not np.all(np.isfinite(vector)):
            raise ValueError("rhs must be a finite vector with one value per node")
        if self.mass_lumped:
            return vector / self._mass_diagonal
        return self._mass_factor.solve(vector)

    def action(self, values: np.ndarray) -> np.ndarray:
        """Return ``Q @ values`` without forming the generally dense Q."""
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.node_count,) or not np.all(np.isfinite(vector)):
            raise ValueError("values must be a finite vector with one value per node")
        return np.asarray(self.b @ self.solve_mass(self.b @ vector)).ravel()

    def energy(self, values: np.ndarray) -> float:
        """Return the positive quadratic form ``values.T @ Q @ values``."""
        vector = np.asarray(values, dtype=np.float64)
        return float(vector @ self.action(vector))

    def linear_operator(self) -> LinearOperator:
        """Expose the matrix-free precision for sparse iterative solvers."""
        return LinearOperator(
            (self.node_count, self.node_count),
            matvec=self.action,
            dtype=np.float64,
        )

    def interpolate(self, values: np.ndarray, edge: int, distance: float) -> float:
        """Evaluate a nodal field at distance from an edge's first endpoint.

        This is piecewise linear *evaluation*, not a new observation or learned
        value. Distances use the same physical units as ``lengths``.
        """
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.node_count,) or not np.all(np.isfinite(vector)):
            raise ValueError("values must be a finite vector with one value per node")
        if isinstance(edge, (bool, np.bool_)) or not isinstance(edge, (int, np.integer)) \
                or edge < 0 or edge >= len(self.lengths):
            raise ValueError("edge must be a valid edge index")
        length = self.lengths[edge]
        if not np.isfinite(distance) or distance < 0 or distance > length:
            raise ValueError("distance must lie within the physical edge")
        start, end = self.endpoints[edge]
        t = distance / length
        return float((1 - t) * vector[start] + t * vector[end])
