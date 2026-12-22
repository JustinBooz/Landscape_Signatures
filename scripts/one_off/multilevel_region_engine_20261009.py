#!/usr/bin/env python3
"""Memory-bounded spatial fields and exact spatial Ward trees for frozen scores.

Input rows are sufficient statistics for ONE lattice cell and source. ``count``
counts recorded captures, and ``sums`` contains sums of their original unwhitened
scene scores. No axis standardization, variance weighting, PCA truncation, source
balancing, or spatial completion is implicit. All dimensions are retained.

Spatial field computation streams feature chunks; bootstrap/source variants pass
one nonnegative weight per input group and reuse the primary radius map. The CUDA
backend accelerates accumulation, summed-area tables and separable linear FFT
Gaussian convolution in float64. Sparse spatial Ward is sklearn's exact CPU
implementation; disconnected graphs are rejected unless the caller explicitly
requests recorded nearest-component bridges. There is no dense N-by-N matrix.

This module has no import-time jobs and does not modify the older instrument.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree


@dataclass
class GroupData:
    cell_ids: np.ndarray
    source_codes: np.ndarray
    count: np.ndarray
    sums: np.ndarray
    H: int
    W: int
    cell_m: float
    x0: float
    y0: float

    def __post_init__(self):
        self.cell_ids = np.asarray(self.cell_ids, dtype=np.int64)
        self.source_codes = np.asarray(self.source_codes, dtype=np.int64)
        self.count = np.asarray(self.count, dtype=np.float64)
        n = len(self.cell_ids)
        if self.H <= 0 or self.W <= 0 or self.cell_m <= 0:
            raise ValueError("Lattice dimensions and spacing must be positive")
        if self.source_codes.shape != (n,) or self.count.shape != (n,):
            raise ValueError("Group identity/count vectors have inconsistent shapes")
        if getattr(self.sums, 'ndim', 0) != 2 or self.sums.shape[0] != n or self.sums.shape[1] < 1:
            raise ValueError("sums must have shape (number of groups, axes)")
        if not np.isfinite(self.count).all() or np.any(self.count < 0):
            raise ValueError("Counts must be finite and nonnegative")
        if np.any(self.cell_ids < 0) or np.any(self.cell_ids >= self.H * self.W):
            raise ValueError("Group cell index is outside the lattice")
        if not np.isfinite([self.x0, self.y0, self.cell_m]).all():
            raise ValueError("Lattice coordinates must be finite")

    @property
    def axes(self):
        return self.sums.shape[1]


@dataclass
class FieldResult:
    values: np.ndarray
    cells: np.ndarray
    radius_cells: np.ndarray
    support: np.ndarray
    denominator: np.ndarray
    observed: np.ndarray
    H: int
    W: int
    cell_m: float
    x0: float
    y0: float
    method: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def radius_map(self):
        result = np.full(self.H * self.W, -1, dtype=np.int32)
        result[self.cells] = self.radius_cells
        return result.reshape(self.H, self.W)


@dataclass
class WardResult:
    children: np.ndarray
    distances: np.ndarray
    cells: np.ndarray
    components_before: int
    component_sizes: np.ndarray
    bridges: list[dict[str, Any]]


class DisconnectedSupportError(ValueError):
    def __init__(self, sizes):
        self.component_sizes = np.asarray(sizes, dtype=np.int64)
        self.components = len(self.component_sizes)
        super().__init__(f"Supported spatial graph has {self.components} disconnected components; "
                         "implicit graph completion is forbidden")


def _weights(data, weights):
    w = np.ones(len(data.count), np.float64) if weights is None else np.asarray(weights, np.float64)
    if w.shape != data.count.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Weights must be finite nonnegative values, one per group")
    return w


def _counts(data, weights):
    return np.bincount(data.cell_ids, weights=data.count * weights,
                       minlength=data.H * data.W).reshape(data.H, data.W)


def _sat(a):
    out = np.zeros((a.shape[0] + 1, a.shape[1] + 1) + a.shape[2:], np.float64)
    out[1:, 1:] = a
    np.cumsum(out[1:, 1:], axis=0, out=out[1:, 1:])
    np.cumsum(out[1:, 1:], axis=1, out=out[1:, 1:])
    return out


def _box_points(table, cells, radii, H, W):
    row, col = np.divmod(cells, W)
    lower_r = np.maximum(row - radii, 0)
    upper_r = np.minimum(row + radii + 1, H)
    lower_c = np.maximum(col - radii, 0)
    upper_c = np.minimum(col + radii + 1, W)
    return (table[upper_r, upper_c] - table[lower_r, upper_c]
            - table[upper_r, lower_c] + table[lower_r, lower_c])


def _selected(data, analysis_mask=None, selected_cells=None):
    if selected_cells is None:
        selected = np.arange(data.H * data.W, dtype=np.int64)
    else:
        selected = np.asarray(selected_cells, dtype=np.int64)
        if selected.ndim != 1 or len(np.unique(selected)) != len(selected):
            raise ValueError("selected_cells must be a unique one-dimensional index")
        if np.any(selected < 0) or np.any(selected >= data.H * data.W):
            raise ValueError("selected_cells is outside the lattice")
    if analysis_mask is not None:
        mask = np.asarray(analysis_mask, bool).reshape(-1)
        if len(mask) != data.H * data.W:
            raise ValueError("analysis_mask does not match the lattice")
        selected = selected[mask[selected]]
    return selected


def _output(out, shape):
    if out is None:
        result = np.empty(shape, dtype=np.float32)
    elif isinstance(out, (str, Path)):
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        result = np.lib.format.open_memmap(p, mode='w+', dtype=np.float32, shape=shape)
    else:
        result = out
        if result.shape != shape or result.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError("out must have the requested shape and float32/float64 dtype")
    result[:] = np.nan
    return result


class _Accumulator:
    def __init__(self, data, weights, backend):
        self.data, self.weights, self.backend = data, weights, backend
        self.device = None
        if backend == 'cpu':
            self.matrix = sparse.csr_matrix((weights, (data.cell_ids, np.arange(len(weights)))),
                                           shape=(data.H * data.W, len(weights)))
        elif backend.startswith('cuda'):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError(f"Requested {backend}, but CUDA is unavailable")
            self.torch, self.device = torch, torch.device(backend)
            self.index = torch.as_tensor(data.cell_ids, dtype=torch.int64, device=self.device)
            self.weight = torch.as_tensor(weights, dtype=torch.float64, device=self.device)
        else:
            raise ValueError("backend must be 'cpu' or an explicit CUDA device such as 'cuda:0'")

    def chunk(self, first, stop):
        a = np.asarray(self.data.sums[:, first:stop], dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite group score sums in axes {first}:{stop}")
        if self.device is None:
            return np.asarray(self.matrix @ a).reshape(self.data.H, self.data.W, stop - first)
        torch = self.torch
        a = torch.as_tensor(a, dtype=torch.float64, device=self.device)
        a = a * self.weight[:, None]
        result = torch.zeros((self.data.H * self.data.W, stop - first), dtype=torch.float64,
                             device=self.device)
        result.index_add_(0, self.index, a)
        return result.reshape(self.data.H, self.data.W, stop - first)

    def box(self, grid, cells, radii):
        if self.device is None:
            return _box_points(_sat(grid), cells, radii, self.data.H, self.data.W)
        torch = self.torch
        table = torch.zeros((self.data.H + 1, self.data.W + 1, grid.shape[-1]),
                            dtype=torch.float64, device=self.device)
        table[1:, 1:] = grid.cumsum(0).cumsum(1)
        points = torch.as_tensor(cells, dtype=torch.int64, device=self.device)
        radius = torch.as_tensor(radii, dtype=torch.int64, device=self.device)
        row, col = points // self.data.W, points % self.data.W
        r0, r1 = (row - radius).clamp(min=0), (row + radius + 1).clamp(max=self.data.H)
        c0, c1 = (col - radius).clamp(min=0), (col + radius + 1).clamp(max=self.data.W)
        result = table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0]
        return result.cpu().numpy()

    def gaussian(self, grid, sigma, truncate):
        if self.device is None:
            return ndimage.gaussian_filter(grid, (sigma, sigma, 0), mode='constant',
                                           cval=0., truncate=truncate)
        # Exactly the same finite separable kernel as scipy.ndimage, using linear
        # (zero-padded) convolution rather than a circular FFT or periodic field.
        from scipy.fft import next_fast_len
        torch = self.torch
        radius = int(truncate * sigma + .5)
        if radius == 0:
            return grid
        x = torch.arange(-radius, radius + 1, dtype=torch.float64, device=self.device)
        kernel = torch.exp(-.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()
        result = grid
        for axis in (0, 1):
            size = result.shape[axis]
            n_fft = next_fast_len(size + len(kernel) - 1, real=True)
            shape = [1] * result.ndim
            shape[axis] = n_fft // 2 + 1
            k = torch.fft.rfft(kernel, n=n_fft).reshape(shape)
            transformed = torch.fft.rfft(result, n=n_fft, dim=axis)
            result = torch.fft.irfft(transformed * k, n=n_fft, dim=axis)
            result = result.narrow(axis, radius, size).contiguous()
        return result

    def gather(self, grid, cells):
        if self.device is None:
            return grid.reshape(self.data.H * self.data.W, -1)[cells]
        index = self.torch.as_tensor(cells, dtype=self.torch.int64, device=self.device)
        return grid.reshape(self.data.H * self.data.W, -1)[index].cpu().numpy()


def adaptive_field(data: GroupData, min_count: float, max_radius: int,
                   radii=None, *, weights=None, fixed_radii=None,
                   analysis_mask=None, selected_cells=None, out=None,
                   axis_chunk=64, backend='cpu') -> FieldResult:
    """Smallest supported square window, all original score dimensions.

    ``radii`` are integer half-widths; window side is ``(2*r+1)*cell_m``.
    ``fixed_radii`` may be a primary FieldResult or a full-lattice radius map.
    A primary FieldResult preserves its cells and radii even if variant mass is
    zero: these rows remain NaN and must be excluded from agreement calculations.
    ``min_count`` only selects a NEW primary radius; a fixed field requires mass
    strictly greater than zero, not a second support threshold.
    """
    if min_count <= 0 or max_radius < 0 or axis_chunk < 1:
        raise ValueError("Invalid support, radius or feature chunk")
    w = _weights(data, weights)
    count = _counts(data, w)
    table = _sat(count)
    if isinstance(fixed_radii, FieldResult):
        if (fixed_radii.H, fixed_radii.W, fixed_radii.cell_m, fixed_radii.x0, fixed_radii.y0) != (
                data.H, data.W, data.cell_m, data.x0, data.y0):
            raise ValueError("Primary field and variant lattices differ")
        if analysis_mask is not None or selected_cells is not None:
            raise ValueError("A fixed FieldResult already defines the selected cells")
        cells = fixed_radii.cells.copy()
        radius = fixed_radii.radius_cells.copy()
        if np.any(radius < 0):
            raise ValueError("Fixed adaptive field has negative radii")
        denominator = _box_points(table, cells, radius, data.H, data.W)
    else:
        cells = _selected(data, analysis_mask, selected_cells)
        if fixed_radii is not None:
            rm = np.asarray(fixed_radii, dtype=np.int32).reshape(-1)
            if len(rm) != data.H * data.W:
                raise ValueError("Fixed radius map does not match the lattice")
            radius = rm[cells]
            cells, radius = cells[radius >= 0], radius[radius >= 0]
            denominator = _box_points(table, cells, radius, data.H, data.W)
        else:
            ladder = sorted(set(range(max_radius + 1) if radii is None else radii))
            if any(int(r) != r or r < 0 for r in ladder):
                raise ValueError("Adaptive radius ladder must contain nonnegative integers")
            ladder = [int(r) for r in ladder if r <= max_radius]
            radius = np.full(len(cells), -1, dtype=np.int32)
            denominator = np.zeros(len(cells), dtype=np.float64)
            for r in ladder:
                pending = np.flatnonzero(radius < 0)
                if not len(pending):
                    break
                mass = _box_points(table, cells[pending], r, data.H, data.W)
                chosen = mass >= min_count
                radius[pending[chosen]] = r
                denominator[pending[chosen]] = mass[chosen]
            valid = radius >= 0
            cells, radius, denominator = cells[valid], radius[valid], denominator[valid]
    if fixed_radii is not None and len(cells):
        # Subtracting floating cumulative masses can leave roundoff at truly
        # empty variant windows. A separate exact occupied-group count keeps
        # those windows missing, rather than generating huge spurious means.
        occupied = np.bincount(data.cell_ids, weights=(data.count * w > 0).astype(np.int64),
                               minlength=data.H * data.W).reshape(data.H, data.W)
        zero = _box_points(_sat(occupied), cells, radius, data.H, data.W) == 0
        denominator[zero] = 0
        if np.any(denominator[~zero] <= 0):
            raise FloatingPointError('Positive variant window mass lost to summed-area cancellation')
    # Positive-weight mass may be below one: dividing by max(mass,1) would change
    # bootstrap means. Only zero mass is unavailable.
    available = denominator > 0
    values = _output(out, (len(cells), data.axes))
    if available.any():
        accumulator = _Accumulator(data, w, backend)
        for start in range(0, data.axes, axis_chunk):
            stop = min(start + axis_chunk, data.axes)
            grid = accumulator.chunk(start, stop)
            numerator = accumulator.box(grid, cells[available], radius[available])
            values[available, start:stop] = numerator / denominator[available, None]
    if isinstance(values, np.memmap):
        values.flush()
    return FieldResult(values, cells, radius, denominator.copy(), denominator,
                       count.ravel()[cells] > 0, data.H, data.W, data.cell_m,
                       data.x0, data.y0, 'adaptive_square',
                       dict(min_count=float(min_count), max_radius=int(max_radius),
                            radii=None if radii is None else [int(r) for r in radii],
                            fixed_radii=fixed_radii is not None, backend=backend,
                            axis_chunk=axis_chunk, score_metric='original unwhitened coordinates'))


def gaussian_field(data: GroupData, bandwidth_m: float, *, min_support=1.,
                   weights=None, analysis_mask=None, selected_cells=None,
                   out=None, axis_chunk=64, backend='cpu', truncate=4.) -> FieldResult:
    """Normalized Gaussian mean and inherited peak-normalized effective support.

    ``bandwidth_m`` is the Gaussian standard deviation. Its finite square kernel
    truncates at ``truncate`` standard deviations with constant-zero borders.
    Effective support = normalized kernel mass * 2*pi*sigma_cells**2. Explicit
    ``selected_cells`` preserves the primary domain for variants and returns NaN
    only for zero local mass. A new primary field uses ``min_support``.
    """
    if bandwidth_m <= 0 or min_support < 0 or axis_chunk < 1 or truncate <= 0:
        raise ValueError("Invalid Gaussian field parameters")
    w = _weights(data, weights)
    count = _counts(data, w)
    sigma = bandwidth_m / data.cell_m
    denominator_full = ndimage.gaussian_filter(count, sigma, mode='constant', cval=0., truncate=truncate)
    support_full = denominator_full * (2 * np.pi * sigma * sigma)
    cells = _selected(data, analysis_mask, selected_cells)
    if selected_cells is None:
        cells = cells[(support_full.ravel()[cells] >= min_support) &
                      (denominator_full.ravel()[cells] > 0)]
    denominator = denominator_full.ravel()[cells]
    available = denominator > 0
    values = _output(out, (len(cells), data.axes))
    if available.any():
        accumulator = _Accumulator(data, w, backend)
        for start in range(0, data.axes, axis_chunk):
            stop = min(start + axis_chunk, data.axes)
            grid = accumulator.chunk(start, stop)
            smoothed = accumulator.gaussian(grid, sigma, truncate)
            numerator = accumulator.gather(smoothed, cells[available])
            values[available, start:stop] = numerator / denominator[available, None]
    if isinstance(values, np.memmap):
        values.flush()
    return FieldResult(values, cells, np.full(len(cells), -1, np.int32),
                       support_full.ravel()[cells], denominator,
                       count.ravel()[cells] > 0, data.H, data.W, data.cell_m,
                       data.x0, data.y0, 'gaussian',
                       dict(bandwidth_m=float(bandwidth_m), sigma_cells=float(sigma),
                            truncate=float(truncate), min_support=float(min_support),
                            fixed_cells=selected_cells is not None, backend=backend,
                            axis_chunk=axis_chunk, score_metric='original unwhitened coordinates'))


def grid_adjacency(cells, H, W):
    """Eight-neighbour adjacency in exactly the caller's cell order."""
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 1 or len(np.unique(cells)) != len(cells):
        raise ValueError("Spatial cells must be unique")
    if np.any(cells < 0) or np.any(cells >= H * W):
        raise ValueError("Spatial cell index is outside the lattice")
    lookup = np.full(H * W, -1, dtype=np.int64)
    lookup[cells] = np.arange(len(cells))
    row, col = np.divmod(cells, W)
    rows, cols = [], []
    for dr, dc in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        r, c = row + dr, col + dc
        valid = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        source = np.flatnonzero(valid)
        target = lookup[r[valid] * W + c[valid]]
        keep = target >= 0
        rows.append(source[keep]); cols.append(target[keep])
    return sparse.coo_matrix((np.ones(sum(map(len, rows)), np.uint8),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(cells), len(cells))).tocsr()


def ward_hierarchy(values, cells, H, W, *, cell_m=1., bridge_mode='error') -> WardResult:
    """Complete exact full-score Ward merge tree under sparse spatial adjacency.

    Each supported lattice cell has equal Ward weight. This is spatial area
    weighting after capture-weighted field estimation, not capture weighting of
    the partition objective. ``nearest_largest`` is an explicit computational
    sensitivity: one shortest geographical edge connects each smaller component
    to the largest. Every added edge is returned, never silently completed by
    sklearn. City fits should keep the default ``error``.
    """
    from sklearn.cluster import AgglomerativeClustering
    cells = np.asarray(cells, dtype=np.int64)
    values = np.asarray(values)
    if values.ndim != 2 or len(values) != len(cells) or not np.isfinite(values).all():
        raise ValueError("Ward requires finite scores aligned to every supported cell")
    if len(cells) == 0:
        raise ValueError("Ward requires at least one supported cell")
    if bridge_mode not in ('error', 'nearest_largest'):
        raise ValueError("Unknown spatial bridge mode")
    graph = grid_adjacency(cells, H, W)
    n_components, component = sparse.csgraph.connected_components(graph, directed=False)
    sizes = np.bincount(component, minlength=n_components)
    bridges = []
    if n_components > 1:
        if bridge_mode == 'error':
            raise DisconnectedSupportError(sizes)
        main = int(np.argmax(sizes))
        large = np.flatnonzero(component == main)
        xy = np.column_stack((cells % W, cells // W)).astype(np.float64) * cell_m
        tree = cKDTree(xy[large])
        bridge_rows, bridge_cols = [], []
        for small in range(n_components):
            if small == main:
                continue
            members = np.flatnonzero(component == small)
            distances, nearest = tree.query(xy[members], workers=1)
            best = int(np.argmin(distances))
            a, b = int(members[best]), int(large[nearest[best]])
            bridge_rows.extend((a,b)); bridge_cols.extend((b,a))
            bridges.append(dict(from_cell=int(cells[a]), to_cell=int(cells[b]),
                                distance_m=float(distances[best]), component=int(small)))
        graph = graph + sparse.coo_matrix((np.ones(len(bridge_rows), np.uint8),
                                          (bridge_rows, bridge_cols)), shape=graph.shape).tocsr()
    if sparse.csgraph.connected_components(graph, directed=False)[0] != 1:
        raise AssertionError("Explicit spatial graph must be connected before sklearn")
    if len(cells) == 1:
        return WardResult(np.empty((0,2), np.int64), np.empty(0, np.float64), cells,
                          n_components, sizes, bridges)
    estimator = AgglomerativeClustering(n_clusters=None, distance_threshold=0., linkage='ward',
                                       connectivity=graph, compute_full_tree=True,
                                       compute_distances=True)
    estimator.fit(np.asarray(values, dtype=np.float64))
    return WardResult(estimator.children_.astype(np.int64), estimator.distances_, cells,
                      n_components, sizes, bridges)


def cut_children(children, n, ks):
    """Read arbitrary exact K cuts from merge order, including K=1 and K=n.

    Distances need not be monotone under spatial contiguity. Label integers are
    local identifiers and must never determine map colours.
    """
    from numba import njit

    @njit(cache=True)
    def run(tree, total, wanted):
        parent = np.arange(2 * total - 1)
        result = np.empty((len(wanted), total), np.int64)
        slots = np.full(total + 1, -1, np.int64)
        for r in range(len(wanted)):
            slots[wanted[r]] = r
        if slots[total] >= 0:
            result[slots[total]] = np.arange(total)
        for i in range(total - 1):
            new = total + i
            parent[tree[i,0]] = new; parent[tree[i,1]] = new
            active = total - i - 1
            slot = slots[active]
            if slot >= 0:
                for j in range(total):
                    x = j
                    while parent[x] != x:
                        x = parent[x]
                    y = j
                    while parent[y] != x:
                        nxt = parent[y]; parent[y] = x; y = nxt
                    result[slot,j] = x
        return result

    tree = np.asarray(children, dtype=np.int64)
    ks = sorted(set(int(k) for k in ks))
    if n < 1 or tree.shape != (n-1,2) or any(k < 1 or k > n for k in ks):
        raise ValueError("Invalid full hierarchy or K cuts")
    if len(tree) and (np.any(tree < 0) or np.any(tree >= (n + np.arange(n-1))[:,None])):
        raise ValueError("Hierarchy references a node before it is formed")
    raw = run(tree, n, np.asarray(ks, np.int64))
    return {k: np.unique(raw[i], return_inverse=True)[1].astype(np.int32) for i,k in enumerate(ks)}
