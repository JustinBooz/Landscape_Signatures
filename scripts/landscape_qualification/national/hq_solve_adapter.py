"""Reusable fixed-snapshot, visual-only solve tables; CPU synthetic qualification.

This helper opens no parameters or observations, approves no rows, and does not
certify a complete inference worker. The caller must separately verify the exact
state file, frozen basis/constraints, approved input rows and resource contract.
Only the original full [a,q] output is returned: no rotated-score slicing.

An adapter owns a detached state copy and never exposes state/table references.
The public interface cannot replace that snapshot or solver configuration; make
a new adapter for another state/configuration. Deliberate access to Python
private internals, runtime monkeypatching, or concurrent caller input mutation is
outside this ownership contract. There is no whole-table per-batch rehash.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import resource
import threading
import time

import numpy as np
import torch

from graph_pipeline.explanatory_axes.multilevel import model as M


class SolveContractError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise SolveContractError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest_text(value):
    _require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
             "An exact SHA-256 identity is required")


def _chunks(tensor, maximum=1 << 20):
    """Logical C-order slabs, at most maximum bytes before conversion/copy."""
    if tensor.numel() * tensor.element_size() <= maximum:
        yield tensor
        return
    tail = math.prod(tensor.shape[1:]) * tensor.element_size()
    step = max(1, maximum // max(1, tail))
    for start in range(0, tensor.shape[0], step):
        part = tensor[start:start + step]
        if tail > maximum:
            for row in part:
                yield from _chunks(row, maximum)
        else:
            yield part


def state_identity(state):
    """Exact CPU FP64 values, shapes, strides and penalties, not a file identity.

    Bounded temporary slabs avoid a second whole-state contiguous hash copy.
    Caller must keep its input stable throughout identity/construction.
    """
    _require(isinstance(state, M.State) and state.heads is None, "A visual state without geographic heads is required")
    digest = hashlib.sha256()
    digest.update(_json({"schema": "visual_state_values_layout_v1", "penalties": asdict(state.pen),
                         "heads": None}).encode())
    for name in ("W", "B", "mu_c", "mu", "pi"):
        value = getattr(state, name)
        _require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.float64
                 and value.layout == torch.strided, "Only original strided CPU FP64 state tensors are qualified")
        digest.update(_json([name, list(value.shape), list(value.stride()), str(value.dtype), str(value.device)]).encode())
        for slab in _chunks(value):
            _require(bool(torch.isfinite(slab).all()), "Nonfinite visual state")
            digest.update(slab.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SolveConfig:
    """All numerical choices explicit; fixed arrays supported, callables refused.

    A tuple means the original per-view shrink array for every batch, whose
    length must match that batch. 'kappa' and finite nonnegative constants retain
    the original shrink_of semantics. A callable cannot be bound by its name.
    """
    gemm_dtype: str
    device: str
    route: str
    shrink: str | float | tuple

    def __post_init__(self):
        _require(self.gemm_dtype in ("float32", "float64") and self.device == "cpu", "Only explicit CPU FP32/FP64 GEMMs are qualified")
        _require(self.route in ("auto", "pooled", "ybar"), "Unknown original solver route")
        if isinstance(self.shrink, str) and self.shrink == "kappa":
            return
        values = self.shrink if isinstance(self.shrink, tuple) else (self.shrink,)
        _require(bool(values) and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values),
                 "Shrink must be kappa, a finite nonnegative constant, or an immutable tuple of them")


@dataclass(frozen=True)
class SolveLimits:
    max_state_bytes: int
    max_table_logical_bytes: int
    max_views: int
    max_tokens: int
    max_nnz: int
    max_output_bytes: int

    def __post_init__(self):
        _require(all(type(v) is int and v > 0 for v in asdict(self).values()), "Explicit positive integer bounds required")


@dataclass(frozen=True)
class SolveBinding:
    state_source_sha256: str
    state_content_sha256: str
    config: SolveConfig
    limits: SolveLimits
    sources: tuple
    runtime_json: str

    @property
    def digest(self):
        return _sha(_json(asdict(self)).encode())


@dataclass(frozen=True)
class SolvedBatch:
    theta: torch.Tensor
    binding_digest: str
    cholesky_fallback_views: int
    views: int
    status: str


def _runtime():
    return _json(dict(torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
                      interop_threads=torch.get_num_interop_threads(), matmul_precision=torch.get_float32_matmul_precision(),
                      deterministic=torch.are_deterministic_algorithms_enabled(),
                      deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                      cells=M.CELLS, kappa=M.KAPPA, f64=str(M.F64)))


def _table_logical_bytes(D, H, Q, gemm_bytes):
    C = M.CELLS
    size = C * H * 8 + D * H * gemm_bytes
    if Q:
        size += (H*C*Q + D*C*Q + C*C*Q + C*Q + C*C*Q*Q + C*Q*Q) * 8
        size += 2 * D * C * Q * gemm_bytes
    return size


def _storage_bytes(tensors):
    unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors if t.numel()}
    return sum(unique.values())


def _copy_span_bytes(tensor):
    """Preserve non-overlapping original strides, including sliced storage gaps."""
    _require(tensor.layout == torch.strided, "State must use strided storage")
    if not tensor.numel():
        return 0
    span = 1
    for stride, length in sorted(zip(tensor.stride(), tensor.shape)):
        if length > 1:
            _require(stride >= span, "Overlapping/broadcast state storage is not qualified")
            span += (length - 1) * stride
    return span * tensor.element_size()


def _owned_copy(value):
    out = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=value.device)
    out.copy_(value.detach())
    return out


_INTEGER_DTYPES = tuple(getattr(torch, name) for name in
                        ("uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64"))


def _integer_domain(array, name, *, lower=None, upper=None, mask=False):
    """Check exact integer domains before original as_torch can narrow a value.

    CPU NumPy views preserve every supported integer width and unsigned value;
    converting uint64 to int64 first would hide overflow. Full-width signed mask
    bits are an explicit reinterpretation; narrower negative signed masks are
    ambiguous sign extension and are not qualified.
    """
    if isinstance(array, torch.Tensor):
        _require(array.dtype in _INTEGER_DTYPES and array.layout == torch.strided,
                 f"{name} requires an integer dtype")
        values = array.detach().numpy()
    else:
        _require(isinstance(array, np.ndarray) and array.dtype.kind in "iu" and array.dtype.itemsize <= 8,
                 f"{name} requires an integer dtype")
        values = array
    if not values.size:
        return
    low, high = int(values.min()), int(values.max())
    if mask:
        _require(low >= 0 or (values.dtype.kind == "i" and values.dtype.itemsize == 8),
                 "Negative masks require explicit signed int64 bit representation")
    else:
        _require(lower <= low and high <= upper, f"{name} outside the admitted integer domain")


def _support_count_domain(array):
    """Stored integer counts and exact floating representations (Torch TB) work."""
    if isinstance(array, torch.Tensor):
        _require(array.layout == torch.strided and (array.dtype in _INTEGER_DTYPES or array.is_floating_point()),
                 "n_cells requires real numeric counts")
        # BF16 has no NumPy dtype; all legal support counts <=64 are exactly
        # representable in FP64. Integer arrays retain their width until bounded.
        values = array.detach().to(torch.float64).numpy() if array.is_floating_point() else array.detach().numpy()
    else:
        _require(isinstance(array, np.ndarray) and array.dtype.kind in "iuf", "n_cells requires real numeric counts")
        values = array
    _require(bool(np.isfinite(values).all()) and bool((values >= 1).all()) and bool((values <= M.CELLS).all())
             and bool((values == np.floor(values)).all()), "n_cells must be finite integral counts in [1,64]")


class FrozenVisualSolve:
    """One table setup per owned snapshot; no state/config setters or file loader.

    Batch use is serialized by a private lock. Runtime changes, explicit
    invalidation, or a failed/nonfinite solve close the adapter. A rejected input
    shape/mask does not damage its unchanged tables. The source solve is direct;
    there is no invented iterative convergence flag. Its pseudoinverse fallback
    remains available and is reported, not silently certified as scientific fit.
    """
    def __init__(self, state, *, state_source_sha256, expected_state_content_sha256, config, limits):
        _digest_text(state_source_sha256); _digest_text(expected_state_content_sha256)
        _require(isinstance(config, SolveConfig) and isinstance(limits, SolveLimits), "Explicit frozen configuration and limits required")
        _require(isinstance(state, M.State) and state.heads is None, "A visual state without geographic heads is required")
        _require(state.W.ndim == 2 and state.B.ndim == 3, "Malformed visual state dimensions")
        D, H, Q = state.D, state.H, state.Q
        _require(D > 0 and 0 < H <= D and Q >= 0 and state.B.shape == (M.CELLS, H, Q)
                 and state.mu_c.shape == (M.CELLS, D) and state.mu.shape == (D,) and state.pi.shape == (M.CELLS,),
                 "Visual state shapes disagree")
        penalties = asdict(state.pen)
        _require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in penalties.values()),
                 "Visual penalties must be finite and nonnegative")
        _require(state.pen.alpha == state.pen.beta == state.pen.lambda_f == 0,
                 "This qualified visual snapshot requires alpha=beta=lambda_f=0")
        state_bytes = sum(_copy_span_bytes(getattr(state, n)) for n in ("W", "B", "mu_c", "mu", "pi"))
        state_logical = sum(getattr(state, n).numel() * getattr(state, n).element_size() for n in ("W", "B", "mu_c", "mu", "pi"))
        logical_table_bytes = _table_logical_bytes(D, H, Q, 4 if config.gemm_dtype == "float32" else 8)
        _require(state_bytes <= limits.max_state_bytes and logical_table_bytes <= limits.max_table_logical_bytes,
                 "State or table budget exceeded before copying/setup")
        self.__lock = threading.Lock()
        self.__active = False
        self.__metrics = {"stages": {}, "table_setup_calls": 0, "solve_calls": 0, "successful_batches": 0,
                          "cholesky_fallback_views": 0, "state_logical_bytes": state_logical,
                          "state_copy_storage_bytes": state_bytes,
                          "table_logical_bytes": logical_table_bytes, "state_content_hash_passes": 1,
                          "state_copy_count": 1, "per_batch_state_or_table_hash_passes": 0}
        self.__config, self.__limits = config, limits
        self.__gemm = getattr(torch, config.gemm_dtype)
        runtime = _runtime()
        with self.__stage("state_detached_copy"):
            for name in ("W", "B", "mu_c", "mu", "pi"):
                value = getattr(state, name)
                _require(value.device.type == "cpu" and value.dtype == torch.float64 and value.layout == torch.strided,
                         "Only original strided CPU FP64 state tensors are qualified")
            self.__state = M.State(*(_owned_copy(getattr(state, n))
                                    for n in ("W", "B", "mu_c", "mu", "pi")), replace(state.pen), None)
        with self.__stage("owned_state_content_hash"):
            content = state_identity(self.__state)
            _require(content == expected_state_content_sha256, "State content/layout differs from expected exact identity")
        sources = tuple((p.name, _sha(p.read_bytes())) for p in (Path(__file__), Path(M.__file__), Path(M.C.__file__)))
        self.__binding = SolveBinding(state_source_sha256, content, config, limits, sources, runtime)
        with self.__stage("original_table_setup"):
            self.__metrics["table_setup_calls"] += 1
            with torch.no_grad():
                self.__tables = M._tables(self.__state, self.__gemm)
        with self.__stage("table_finiteness_and_storage_census"):
            tensors = [v for v in self.__tables.values() if isinstance(v, torch.Tensor)]
            _require(sum(v.numel() * v.element_size() for v in tensors) == logical_table_bytes,
                     "Original table schema/byte accounting changed")
            for value in tensors:
                for slab in _chunks(value):
                    _require(bool(torch.isfinite(slab).all()), "Nonfinite solve table")
            owned = [getattr(self.__state, n) for n in ("W", "B", "mu_c", "mu", "pi")]
            self.__metrics["unique_state_storage_bytes"] = _storage_bytes(owned)
            self.__metrics["unique_state_and_table_storage_bytes"] = _storage_bytes(owned + tensors)
        _require(_runtime() == runtime, "Numerical runtime changed during setup")
        self.__active = True

    @property
    def binding(self):
        return self.__binding

    @contextmanager
    def __stage(self, name):
        wall, cpu = time.monotonic(), time.process_time()
        try:
            yield
        finally:
            values = self.__metrics["stages"].setdefault(name, {"calls": 0, "wall_seconds": 0., "cpu_seconds": 0.})
            values["calls"] += 1
            values["wall_seconds"] += time.monotonic() - wall
            values["cpu_seconds"] += time.process_time() - cpu

    def invalidate(self):
        with self.__lock:
            self.__active = False
            self.__state = self.__tables = None

    def diagnostics(self):
        """Detached scalar report only; no owned tensor or mutable config leaks."""
        with self.__lock:
            result = json.loads(_json(self.__metrics))
            result.update(active=self.__active, binding_digest=self.__binding.digest,
                          process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                          scope="CPU synthetic helper qualification; no row or worker admission")
            return result

    def solve(self, batch, *, binding_digest):
        with self.__lock:
            _require(self.__active, "Solve adapter is invalidated")
            _require(binding_digest == self.__binding.digest, "Changed state/configuration binding")
            if _runtime() != self.__binding.runtime_json:
                self.__active = False
                raise SolveContractError("Numerical runtime changed; construct a new adapter")
            _require(getattr(batch, "coords", None) is None, "Visual-only batches must omit coordinates")
            lim = self.__limits
            views, tokens, nnz = len(batch.omega), len(batch.tok_view), len(batch.val)
            _require(0 < views <= lim.max_views and 0 < tokens <= lim.max_tokens and nnz <= lim.max_nnz,
                     "Batch exceeds explicit bounded view/token/nonzero budget")
            _require(views * (self.__state.H + self.__state.Q) * 8 <= lim.max_output_bytes, "Output batch budget exceeded")
            for name, length in (("omega", views), ("n_cells", views), ("bits", views), ("tok_view", tokens),
                                 ("tok_cell", tokens), ("indptr", tokens + 1), ("idx", nnz), ("val", nnz)):
                array = getattr(batch, name)
                _require(array.ndim == 1 and len(array) == length, "Unbounded/malformed input array shape")
                _require(not isinstance(array, torch.Tensor) or array.device.type == "cpu", "Only CPU input batches are qualified")
            cached = getattr(batch, "_nz", getattr(batch, "tok_of_nnz", None))
            _require(cached is None or (cached.ndim == 1 and len(cached) == nnz), "Invalid input nonzero-token cache shape")
            _require(not isinstance(cached, torch.Tensor) or cached.device.type == "cpu", "Only CPU input caches are qualified")
            with self.__stage("preconversion_input_domains"):
                for name, upper in (("idx", self.__state.D - 1), ("tok_view", views - 1),
                                    ("tok_cell", M.CELLS - 1), ("indptr", nnz)):
                    _integer_domain(getattr(batch, name), name, lower=0, upper=upper)
                _integer_domain(batch.bits, "bits", mask=True)
                if cached is not None:
                    _integer_domain(cached, "nonzero-token cache", lower=0, upper=tokens - 1)
                _support_count_domain(batch.n_cells)
            with self.__stage("original_as_torch_and_input_checks"):
                tb = M.as_torch(batch, self.__config.device)
                _require(bool(torch.isfinite(tb.val).all()) and bool(torch.isfinite(tb.omega).all())
                         and bool((tb.omega >= 0).all()) and bool((tb.n_cells > 0).all()), "Invalid/nonfinite visual batch")
                _require(bool((tb.indptr[1:] >= tb.indptr[:-1]).all())
                         and (not nnz or (int(tb.idx.min()) >= 0 and int(tb.idx.max()) < self.__state.D)), "Invalid CSR atom/offset")
                if tb._nz is not None:
                    expected = torch.repeat_interleave(torch.arange(tokens), tb.indptr[1:] - tb.indptr[:-1])
                    _require(torch.equal(tb._nz, expected), "Input nonzero-token cache disagrees with CSR")
                shrink = M.shrink_of(self.__config.shrink, tb)
            try:
                with self.__stage("original_visual_solve_and_full_concatenation"), torch.no_grad():
                    self.__metrics["solve_calls"] += 1
                    result = M._solve_views(tb, self.__state, shrink, None, self.__tables, self.__gemm,
                                            need_a=True, route=self.__config.route)
                    theta = torch.cat([result["a"], result["q"]], 1)
                    _require(theta.dtype == torch.float64 and theta.shape == (views, self.__state.H + self.__state.Q)
                             and bool(torch.isfinite(theta).all()), "Visual solve returned invalid/nonfinite full coefficients")
                    fallback = result["chol_fail"]
                    _require(type(fallback) is int and 0 <= fallback <= views, "Invalid source fallback diagnostic")
                    _require(_runtime() == self.__binding.runtime_json, "Numerical runtime changed during solve")
            except BaseException:
                self.__active = False
                raise
            self.__metrics["successful_batches"] += 1
            self.__metrics["cholesky_fallback_views"] += fallback
            return SolvedBatch(theta, self.__binding.digest, fallback, views,
                               "pseudoinverse_fallback" if fallback else "cholesky_or_q_zero")
