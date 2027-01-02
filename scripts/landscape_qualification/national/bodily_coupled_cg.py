"""Restartable, streamed PCG for one coupled node-by-coordinate SPD system.

The operator must include *all* Q cross-coordinate terms. ``action(x, out)``
and ``precondition(r, out)`` must clear/overwrite ``out`` without allocating another
national-sized array. The preconditioner must be one fixed, linear, symmetric
positive-definite map throughout a solve (and after a restart). A changing or
nonlinear scalar factor solver does not satisfy PCG's recurrence assumptions.

Convergence uses a fresh unpreconditioned residual from ``action``. If supplied,
``physical_action`` independently evaluates the original physical operator at
the same represented x when physical and working RHS share coordinates.
Alternatively, ``physical_residual(x)`` returns a fresh scalar relative residual
for an independently bound physical RHS, for transformed coordinates. Without
either callback, a
working-residual pass is reported as unverified, never accepted. An implementation
using structured coefficients must provide callbacks that preserve those
coefficients; this core does not convert them to ordinary nodal float64.

Five internal float64 (n,q) memmaps are live: x, r, z, p, Ap. The caller owns b.
At national n=17,136,631, q=64, each is 8,773,955,072 bytes: internal mapped
workspace 43,869,775,360 bytes, plus b 8,773,955,072 bytes. Checkpoint writes
use only a tile buffer; latest and in-progress snapshots add up to two full
vectors on disk, so peak persistent workspace is seven full vectors, excluding
b and callback scratch. Mapped pages can count toward RSS; this is not a 52.6 GB
RSS guarantee. The callback's own full vectors must be counted separately.
"""
from __future__ import annotations

import json
import hashlib
import math
import mmap
import os
import shutil
import re
from pathlib import Path
from typing import Callable

import numpy as np


class Breakdown(RuntimeError):
    """A nonfinite value or invalid SPD/preconditioner curvature was detected."""


class ResourceStop(MemoryError):
    """A resource floor requires a resumable stop, not numerical rejection."""


def _available_memory_bytes() -> int:
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def _process_io_bytes() -> dict:
    values = {}
    with open('/proc/self/io') as f:
        for line in f:
            key, _, value = line.partition(':')
            if key in ('read_bytes', 'write_bytes'):
                values[key] = int(value.strip())
    return values


class MMapWorkingSetPolicy:
    """Optional pressure-triggered, whole-mapping eviction at safe solve boundaries.

    Register callback-owned memmaps with ``boundary_safe=True`` only if no
    callback retains a view or needs their contents resident between calls.
    Eviction retains exact file bytes; it never changes solver precision.
    This policy accounts for *core* files on ``workspace`` only. Callers must
    separately budget RHS, callback scratch, factors and other disks.
    """

    def __init__(self, *, max_new_disk_bytes: int,
                 trigger_available_bytes: int = 24 << 30,
                 floor_available_bytes: int = 16 << 30,
                 max_resident_bytes: int | None = None,
                 min_disk_free_bytes: int = 0,
                 available_bytes: Callable[[], int] = _available_memory_bytes):
        if (max_new_disk_bytes < 1 or trigger_available_bytes < 1 or
                floor_available_bytes < 1 or
                floor_available_bytes > trigger_available_bytes or
                min_disk_free_bytes < 0 or
                (max_resident_bytes is not None and max_resident_bytes < 1)):
            raise ValueError('invalid mmap working-set limits')
        self.max_new_disk_bytes = int(max_new_disk_bytes)
        self.trigger_available_bytes = int(trigger_available_bytes)
        self.floor_available_bytes = int(floor_available_bytes)
        self.max_resident_bytes = max_resident_bytes
        self.min_disk_free_bytes = int(min_disk_free_bytes)
        self.available_bytes = available_bytes
        self.mappings: dict[str, tuple[np.memmap, bool, bool]] = {}
        self.stats = dict(preflight_required_bytes=None, preflight_disk_free_bytes=None,
                          checks=0, pressure_checks=0, evictions=0,
                          advised_bytes=0, flushes=0, last_stage=None,
                          last_available_bytes=None, last_process_rss_bytes=None,
                          process_io_start=_process_io_bytes(), process_io_end=None)

    def preflight(self, workspace: Path, vector_bytes: int, *, existing_bound=False) -> None:
        # Five live internal vectors plus two snapshot files at commit peak.
        required = 7 * vector_bytes
        free = shutil.disk_usage(workspace).free
        existing=0
        if existing_bound:
            for path in workspace.iterdir():
                if (path.name in {'x.dat','r.dat','z.dat','p.dat','ap.dat'} or
                        re.fullmatch(r'x_[0-9]{8}\.bin(?:\.tmp)?',path.name)):
                    if path.is_file() and not path.is_symlink():
                        existing += min(path.stat().st_size,path.stat().st_blocks*512)
        additional=max(0,required-min(required,existing))
        self.stats.update(preflight_required_bytes=required,
                          preflight_disk_free_bytes=free,
                          preflight_existing_bound_allocated_bytes=existing,
                          preflight_additional_bytes=additional)
        if required > self.max_new_disk_bytes:
            raise ValueError('core workspace exceeds declared max_new_disk_bytes')
        if free - additional < self.min_disk_free_bytes:
            raise ValueError('insufficient physical disk free for core workspace')

    def register(self, name: str, array: np.memmap, *, writable: bool = True,
                 boundary_safe: bool = False) -> None:
        if not isinstance(array, np.memmap) or array._mmap is None:
            raise ValueError('registered working-set array must be a live memmap')
        if not name:
            raise ValueError('empty working-set mapping name')
        if name in self.mappings and self.mappings[name][0] is not array:
            prior = self.mappings[name][0]
            if Path(prior.filename).resolve() != Path(array.filename).resolve():
                raise ValueError('duplicate working-set mapping name')
        self.mappings[name] = (array, writable, boundary_safe)

    @staticmethod
    def _process_rss_bytes() -> int:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')

    def maybe_evict(self, stage: str, names: tuple[str, ...] = ()) -> None:
        available = int(self.available_bytes())
        rss = self._process_rss_bytes()
        self.stats.update(checks=self.stats['checks'] + 1, last_stage=stage,
                          last_available_bytes=available,
                          last_process_rss_bytes=rss, process_io_end=_process_io_bytes())
        pressure = available < self.trigger_available_bytes or (
            self.max_resident_bytes is not None and rss > self.max_resident_bytes)
        if not pressure:
            return
        self.stats['pressure_checks'] += 1
        candidates = set(names) | {name for name, (_, _, safe) in self.mappings.items() if safe}
        if not hasattr(mmap, 'MADV_DONTNEED'):
            raise Breakdown('MADV_DONTNEED unavailable for working-set policy')
        for name in sorted(candidates):
            if name not in self.mappings:
                raise ValueError(f'unknown eviction candidate: {name}')
            array, writable, _ = self.mappings[name]
            if writable:
                array.flush()
                self.stats['flushes'] += 1
            array._mmap.madvise(mmap.MADV_DONTNEED)
            self.stats['evictions'] += 1
            self.stats['advised_bytes'] += array.nbytes
        available_after = int(self.available_bytes())
        rss_after = self._process_rss_bytes()
        self.stats.update(last_available_bytes=available_after,
                          last_process_rss_bytes=rss_after,
                          process_io_end=_process_io_bytes())
        if available_after < self.floor_available_bytes:
            raise ResourceStop('global available memory below registered floor after eviction')
        if self.max_resident_bytes is not None and rss_after > self.max_resident_bytes:
            raise ResourceStop('process RSS exceeds registered limit after eviction')


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _tiles(n: int, rows: int):
    for start in range(0, n, rows):
        yield slice(start, min(start + rows, n))


def _finite(a: np.ndarray, rows: int, label: str) -> None:
    for sl in _tiles(a.shape[0], rows):
        if not np.isfinite(a[sl]).all():
            raise Breakdown(f'nonfinite {label}')


def _dot(a: np.ndarray, b: np.ndarray, rows: int) -> float:
    terms = []
    for sl in _tiles(a.shape[0], rows):
        terms.append(float(np.einsum('ij,ij->', a[sl], b[sl], optimize=False)))
    value = math.fsum(terms)
    if not math.isfinite(value):
        raise Breakdown('nonfinite inner product')
    return value


def _assign(dst: np.ndarray, src: np.ndarray, rows: int) -> None:
    for sl in _tiles(dst.shape[0], rows):
        dst[sl] = src[sl]


def _axpy(dst: np.ndarray, alpha: float, src: np.ndarray, rows: int) -> None:
    for sl in _tiles(dst.shape[0], rows):
        dst[sl] += alpha * src[sl]


def _residual(r: np.ndarray, b: np.ndarray, ax: np.ndarray, rows: int) -> None:
    for sl in _tiles(r.shape[0], rows):
        np.subtract(b[sl], ax[sl], out=r[sl])


def _array_sha256(value: np.ndarray, rows: int) -> str:
    digest = hashlib.sha256()
    for sl in _tiles(value.shape[0], rows):
        digest.update(memoryview(value[sl]).cast('B'))
    return digest.hexdigest()


def _binding_sha256(binding: dict, b: np.ndarray, rows: int, rtol: float,
                    total_maxiter: int, physical_action, physical_residual,
                    working_rtol: float, residual_refresh_interval: int) -> str:
    if not isinstance(binding, dict):
        raise ValueError('explicit system_binding dictionary required')
    required = {'rhs_id', 'rhs_sha256', 'operator_id', 'preconditioner_id',
                'physical_action_id', 'source_sha256', 'rtol', 'total_maxiter'}
    if (working_rtol != rtol or residual_refresh_interval != 1 or
            'working_rtol' in binding or 'residual_refresh_interval' in binding):
        required |= {'working_rtol', 'residual_refresh_interval'}
        if (binding.get('working_rtol') != working_rtol or
                binding.get('residual_refresh_interval') != residual_refresh_interval):
            raise ValueError('registered working tolerance/refresh interval differs')
    if set(binding) != required:
        raise ValueError(f'system_binding keys must equal {sorted(required)}')
    for key in ('rhs_id', 'operator_id', 'preconditioner_id'):
        if not isinstance(binding[key], str) or not binding[key]:
            raise ValueError(f'nonempty {key} required')
    physical_id = binding['physical_action_id']
    if physical_action is not None and physical_residual is not None:
        raise ValueError('physical_action and physical_residual are mutually exclusive')
    if ((physical_action is None and physical_residual is None) != (physical_id is None)):
        raise ValueError('physical_action_id must match physical callback presence')
    if physical_id is not None and (not isinstance(physical_id, str) or not physical_id):
        raise ValueError('nonempty physical_action_id required')
    hashes = binding['source_sha256']
    if not isinstance(hashes, dict) or not hashes or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or
            len(v) != 64 or any(c not in '0123456789abcdef' for c in v)
            for k, v in hashes.items()):
        raise ValueError('nonempty source_sha256 map of lowercase SHA-256 digests required')
    if binding['rtol'] != rtol or binding['total_maxiter'] != total_maxiter:
        raise ValueError('binding tolerance or cumulative iteration cap differs')
    actual_rhs = _array_sha256(b, rows)
    if binding['rhs_sha256'] != actual_rhs:
        raise ValueError('RHS content differs from system binding')
    try:
        canonical = json.dumps(binding, sort_keys=True, separators=(',', ':'),
                               allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ValueError('system binding must be canonical JSON') from exc
    return hashlib.sha256(canonical).hexdigest()


def _checkpoint(path: Path, x: np.ndarray, iteration: int, relative: float | None,
                rows: int, previous: str | None, binding: dict,
                binding_sha256: str, relative_is_fresh: bool | None = None) -> str:
    name = f'x_{iteration:08d}.bin'
    target = path / name
    temp = path / (name + '.tmp')
    digest = hashlib.sha256()
    with temp.open('wb') as f:
        for sl in _tiles(x.shape[0], rows):
            block = np.ascontiguousarray(x[sl]).tobytes()
            f.write(block)
            digest.update(block)
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, target)
    _atomic_json(path / 'checkpoint.json', dict(shape=list(x.shape), dtype='float64',
                iteration=iteration, relative_residual=relative, file=name,
                relative_residual_is_fresh=relative_is_fresh,
                snapshot_sha256=digest.hexdigest(), system_binding=binding,
                binding_sha256=binding_sha256))
    if previous and previous != name:
        (path / previous).unlink(missing_ok=True)
    return name


def _restore(path: Path, x: np.ndarray, meta: dict, rows: int) -> None:
    if meta.get('shape') != list(x.shape) or meta.get('dtype') != 'float64':
        raise ValueError('checkpoint shape/dtype differs from requested system')
    source = path / meta['file']
    if source.stat().st_size != x.nbytes:
        raise ValueError('checkpoint byte count mismatch')
    digest = hashlib.sha256()
    with source.open('rb') as f:
        for sl in _tiles(x.shape[0], rows):
            buf = f.read((sl.stop - sl.start) * x.shape[1] * 8)
            if len(buf) != (sl.stop - sl.start) * x.shape[1] * 8:
                raise ValueError('truncated checkpoint snapshot')
            digest.update(buf)
            x[sl] = np.frombuffer(buf, dtype=np.float64).reshape(-1, x.shape[1])
    if digest.hexdigest() != meta.get('snapshot_sha256'):
        raise ValueError('checkpoint snapshot SHA-256 mismatch')


def solve_coupled_pcg(
    b: np.ndarray, action: Callable[[np.ndarray, np.ndarray], None],
    precondition: Callable[[np.ndarray, np.ndarray], None], workspace: Path, *,
    rtol: float = 1e-8, maxiter: int = 100, tile_rows: int = 8192,
    physical_action: Callable[[np.ndarray, np.ndarray], None] | None = None,
    physical_residual: Callable[[np.ndarray], float] | None = None,
    stop_requested: Callable[[], bool] | None = None,
    working_set: MMapWorkingSetPolicy | None = None,
    system_binding: dict, total_maxiter: int,
    working_rtol: float | None = None, residual_refresh_interval: int = 1,
) -> dict:
    """Solve one coupled SPD system; return status and durable checkpoint path.

    ``maxiter`` counts additional iterations in this invocation, bounded by the
    registered ``total_maxiter`` across resumes. A resume loads
    the last committed x and restarts the CG direction from its fresh residual.
    ``stopped``, ``limit``, ``failed`` and working-only passes are never converged.
    The immutable binding is checked before opening mapped workspace files.
    Optional periodic fresh residuals save one expensive operator application
    per ordinary iteration. A fresh residual is always required before any
    convergence claim. A residual replacement exceeding 10% of its fresh
    norm (or the working tolerance floor) restarts the CG direction.
    """
    b = np.asarray(b)
    if b.ndim != 2 or b.dtype != np.float64 or not b.flags.c_contiguous:
        raise ValueError('b must be contiguous float64 (nodes, coordinates)')
    if b.shape[0] < 1 or b.shape[1] < 2:
        raise ValueError('coupled system requires nodes and at least two coordinates')
    if not (0 < rtol < 1) or maxiter < 0 or tile_rows < 1 or total_maxiter < 1:
        raise ValueError('invalid rtol, maxiter or tile_rows')
    working_rtol = rtol if working_rtol is None else working_rtol
    if (not 0 < working_rtol <= rtol or
            not isinstance(residual_refresh_interval, int) or residual_refresh_interval < 1):
        raise ValueError('working tolerance must be <= physical tolerance; positive refresh interval')
    binding_sha256 = _binding_sha256(system_binding, b, tile_rows, rtol,
                                     total_maxiter, physical_action, physical_residual,
                                     working_rtol, residual_refresh_interval)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    meta_path = workspace / 'checkpoint.json'
    binding_path = workspace / 'binding.json'
    bound = dict(system_binding=system_binding, binding_sha256=binding_sha256)
    meta = None
    if binding_path.exists() and json.loads(binding_path.read_text()) != bound:
        raise ValueError('workspace system binding differs from requested system')
    if meta_path.exists():
        if not binding_path.exists():
            raise ValueError('checkpoint lacks durable workspace binding')
        meta = json.loads(meta_path.read_text())
        if meta.get('system_binding') != system_binding or meta.get('binding_sha256') != binding_sha256:
            raise ValueError('checkpoint system binding differs from requested system')
        if meta.get('shape') != list(b.shape) or meta.get('dtype') != 'float64':
            raise ValueError('checkpoint shape/dtype differs from requested system')
        if not isinstance(meta.get('iteration'), int) or not 0 <= meta['iteration'] <= total_maxiter:
            raise ValueError('checkpoint iteration exceeds registered cumulative cap')
    elif binding_path.exists():
        # A crash before the first committed checkpoint left only transient
        # working files. They are safe to reinitialize under this same binding.
        allowed = {'binding.json', 'x.dat', 'r.dat', 'z.dat', 'p.dat', 'ap.dat',
                   'x_00000000.bin', 'x_00000000.bin.tmp', 'report.json'}
        if any(item.name not in allowed for item in workspace.iterdir()):
            raise ValueError('unexpected files in pre-checkpoint bound workspace')
    elif any(workspace.iterdir()):
        raise ValueError('unbound workspace files; preserve and diagnose before reuse')
    if working_set is not None:
        working_set.preflight(workspace, b.nbytes,existing_bound=binding_path.exists())
    if not binding_path.exists():
        _atomic_json(binding_path, bound)
    x, r, z, p, ap = [np.memmap(workspace / (name + '.dat'), dtype='float64',
                               mode='w+', shape=b.shape)
                      for name in ('x', 'r', 'z', 'p', 'ap')]
    if working_set is not None:
        for name, array in zip(('x', 'r', 'z', 'p', 'ap'), (x, r, z, p, ap)):
            working_set.register(name, array)
    if meta is not None:
        iteration = int(meta['iteration'])
        previous = meta['file']
        _restore(workspace, x, meta, tile_rows)
    else:
        iteration = 0
        previous = None
        x[:] = 0.0
    report = dict(status='failed', converged=False, iteration=iteration,
                  iterations_this_call=0, relative_residual=None,
                  physical_relative_residual=None, reason=None,
                  checkpoint=str(meta_path), shape=list(b.shape),
                  internal_full_vectors=5, external_rhs_full_vectors=1,
                  system_binding_sha256=binding_sha256, physical_verified=False,
                  total_maxiter=total_maxiter, working_rtol=working_rtol,
                  residual_refresh_interval=residual_refresh_interval,
                  fresh_working_actions=0, residual_replacement_restarts=0)
    try:
        if previous is None:
            previous = _checkpoint(workspace, x, iteration, None, tile_rows, None,
                                   system_binding, binding_sha256)
        _finite(b, tile_rows, 'rhs')
        bnorm2 = _dot(b, b, tile_rows)
        if bnorm2 <= 0:
            raise ValueError('zero RHS needs a separately defined relative criterion')
        bnorm = math.sqrt(bnorm2)
        action(x, z)
        report['fresh_working_actions'] += 1
        _finite(z, tile_rows, 'A(x)')
        _residual(r, b, z, tile_rows)
        relative = math.sqrt(_dot(r, r, tile_rows)) / bnorm
        report['relative_residual'] = relative
        report['relative_residual_is_fresh'] = True
        if working_set is not None:
            working_set.maybe_evict('initial_residual', ('z', 'ap'))
        def physical_ok() -> bool:
            report['physical_checked_iteration'] = iteration
            if physical_residual is not None:
                # Callback evaluates the original equation with its own bound
                # physical RHS. It must treat x as read-only and return a
                # dimensionless fresh relative residual.
                phys = float(physical_residual(x))
                if not math.isfinite(phys) or phys < 0:
                    raise Breakdown('invalid physical relative residual')
                report['physical_relative_residual'] = phys
                report['physical_verified'] = True
                return phys <= rtol
            if physical_action is None:
                report['physical_relative_residual'] = None
                report['physical_verified'] = False
                return False
            physical_action(x, z)
            _finite(z, tile_rows, 'physical A(x)')
            _residual(r, b, z, tile_rows)
            phys = math.sqrt(_dot(r, r, tile_rows)) / bnorm
            report['physical_relative_residual'] = phys
            report['physical_verified'] = True
            # Restore the recurrence residual from the working action if needed.
            if phys > rtol:
                action(x, z)
                _finite(z, tile_rows, 'A(x) after physical check')
                _residual(r, b, z, tile_rows)
            return phys <= rtol

        if relative <= working_rtol:
            if physical_ok():
                report.update(status='converged', converged=True)
            elif physical_action is None and physical_residual is None:
                report.update(status='working_converged_unverified',
                              reason='independent physical action absent')
        if report['status'] == 'failed' and stop_requested is not None and stop_requested():
            report.update(status='stopped', reason='user stop')
        if report['status'] == 'failed':
            precondition(r, z)
            _finite(z, tile_rows, 'P(r)')
            rz = _dot(r, z, tile_rows)
            if rz <= 0:
                raise Breakdown('nonpositive preconditioned residual curvature')
            _assign(p, z, tile_rows)
            for _ in range(min(maxiter, total_maxiter-iteration)):
                if stop_requested is not None and stop_requested():
                    report.update(status='stopped', reason='user stop')
                    break
                action(p, ap)
                _finite(ap, tile_rows, 'A(p)')
                pap = _dot(p, ap, tile_rows)
                if pap <= 0:
                    raise Breakdown('nonpositive operator curvature')
                alpha = rz / pap
                if not math.isfinite(alpha) or alpha <= 0:
                    raise Breakdown('invalid step length')
                _axpy(x, alpha, p, tile_rows)
                _finite(x, tile_rows, 'iterate')
                _axpy(r, -alpha, ap, tile_rows)
                relative = math.sqrt(_dot(r, r, tile_rows)) / bnorm
                iteration += 1
                refreshed = (iteration % residual_refresh_interval == 0 or
                             relative <= working_rtol)
                restart_direction = False
                if refreshed:
                    action(x, z)
                    report['fresh_working_actions'] += 1
                    _finite(z, tile_rows, 'fresh A(x)')
                    gap2 = norm2 = 0.0
                    for sl in _tiles(b.shape[0], tile_rows):
                        fresh = b[sl]-z[sl]
                        gap = fresh-r[sl]
                        gap2 += float(np.einsum('ij,ij->',gap,gap))
                        norm2 += float(np.einsum('ij,ij->',fresh,fresh))
                        r[sl] = fresh
                    relative = math.sqrt(norm2)/bnorm
                    restart_direction = (residual_refresh_interval > 1 and
                        math.sqrt(gap2) > 0.1*max(math.sqrt(norm2),working_rtol*bnorm))
                    if restart_direction:
                        report['residual_replacement_restarts'] += 1
                report.update(iteration=iteration,
                              iterations_this_call=report['iterations_this_call'] + 1,
                              relative_residual=relative,
                              relative_residual_is_fresh=refreshed,
                              physical_verified=False,physical_relative_residual=None)
                previous = _checkpoint(workspace, x, iteration, relative, tile_rows,
                                       previous, system_binding, binding_sha256,refreshed)
                if working_set is not None:
                    working_set.maybe_evict('committed_iteration', ('z', 'ap'))
                if refreshed and relative <= working_rtol:
                    if physical_ok():
                        report.update(status='converged', converged=True)
                        break
                    if physical_action is None and physical_residual is None:
                        report.update(status='working_converged_unverified',
                                      reason='independent physical action absent')
                        break
                if stop_requested is not None and stop_requested():
                    report.update(status='stopped', reason='user stop')
                    break
                precondition(r, z)
                _finite(z, tile_rows, 'P(r)')
                rz_new = _dot(r, z, tile_rows)
                if rz_new <= 0:
                    raise Breakdown('nonpositive preconditioned residual curvature')
                beta = 0.0 if restart_direction else rz_new / rz
                if not math.isfinite(beta) or beta < 0:
                    raise Breakdown('invalid CG recurrence')
                for sl in _tiles(b.shape[0], tile_rows):
                    p[sl] *= beta
                    p[sl] += z[sl]
                _finite(p, tile_rows, 'direction')
                rz = rz_new
            else:
                report.update(status='limit', reason=('registered cumulative iteration cap reached'
                    if iteration >= total_maxiter else 'invocation maxiter reached'))
            if maxiter == 0 and report['status'] == 'failed':
                report.update(status='limit', reason='invocation maxiter reached')
    except ResourceStop as exc:
        report.update(status='resource_stopped',reason=f'{type(exc).__name__}: {exc}')
    except Exception as exc:
        report.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
    if working_set is not None:
        report['working_set'] = working_set.stats
    _atomic_json(workspace / 'report.json', report)
    return report
