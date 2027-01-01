"""Native-node continuous P1 metric on every original Swiss network segment.

No access, direction, barrier, or road-class field enters this operator. Each
segment contributes its own length, including parallel segments. For length L,
the endpoint mass is L/6 [[2,1],[1,2]] and stiffness is
1/L [[1,-1],[-1,1]]. A geometric self-loop contributes L to its node's mass
and zero stiffness. Nodes without positive mass remain zero rows.

The alpha-2 precision action is Qx = A M^+ A x, A = kappa^2 M + S,
evaluated as kappa^4 Mx + 2 kappa^2 Sx + S M^+ Sx. S uses off-diagonal
edge differences, so a constant vector has exactly zero stiffness. M^+ is
the inverse on positive-mass nodes and zero on isolates. The mass solve uses
diagonally preconditioned CG, reports its fresh residual, and never assembles
Q. The original node-index -> node_id table stays in nodes.npy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from scipy.sparse import csgraph
from scipy.sparse.linalg import LinearOperator, cg

try:
    from .bodily_network_domain import validate_graph_manifest
except ImportError:
    from bodily_network_domain import validate_graph_manifest


SEGMENTS = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/graph/segments.npy')
NODES = SEGMENTS.with_name('nodes.npy')
OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/operator')


@njit(parallel=True)
def _stiffness_differences(indptr, indices, data, x):
    """Evaluate the Laplacian through edge differences, preserving S 1 = 0."""
    y = np.empty(x.size, np.float64)
    for i in prange(x.size):
        xi = x[i]
        total = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if j != i:
                total += -data[p] * (xi - x[j])
        y[i] = total
    return y


def assemble_p1(u: np.ndarray, v: np.ndarray, length: np.ndarray, n_nodes: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Assemble full float64 M and S; duplicate endpoint pairs sum, not drop."""
    u, v = np.asarray(u, np.int32), np.asarray(v, np.int32)
    length = np.asarray(length, np.float64)
    if u.shape != v.shape or u.shape != length.shape or u.ndim != 1:
        raise ValueError('u, v, length must be matching vectors')
    if n_nodes < 1 or bool((u < 0).any()) or bool((v < 0).any()) or bool((u >= n_nodes).any()) or bool((v >= n_nodes).any()):
        raise ValueError('endpoint index outside original node table')
    if not bool(np.isfinite(length).all()) or bool((length <= 0).any()):
        raise ValueError('every original segment must have finite positive length for P1 stiffness')
    row = np.concatenate((u, v))
    col = np.concatenate((v, u))
    shape = (n_nodes, n_nodes)
    mdiag = np.bincount(u, weights=length / 3.0, minlength=n_nodes)
    mdiag += np.bincount(v, weights=length / 3.0, minlength=n_nodes)
    M = (sp.coo_matrix((np.concatenate((length / 6.0, length / 6.0)), (row, col)), shape=shape).tocsr()
         + sp.diags(mdiag, format='csr')).tocsr()
    del mdiag
    inv = 1.0 / length
    sdiag = np.bincount(u, weights=inv, minlength=n_nodes)
    sdiag += np.bincount(v, weights=inv, minlength=n_nodes)
    S = (sp.coo_matrix((np.concatenate((-inv, -inv)), (row, col)), shape=shape).tocsr()
         + sp.diags(sdiag, format='csr')).tocsr()
    S.eliminate_zeros()
    M.sort_indices()
    S.sort_indices()
    return M, S


class Alpha2Action:
    def __init__(self, M: sp.csr_matrix, S: sp.csr_matrix, kappa_per_m: float):
        if M.shape != S.shape or M.shape[0] != M.shape[1]:
            raise ValueError('M and S must be same-size square matrices')
        if not np.isfinite(kappa_per_m) or kappa_per_m <= 0:
            raise ValueError('kappa_per_m must be finite and positive')
        self.M, self.S, self.kappa = M, S, float(kappa_per_m)
        self.n = M.shape[0]
        self.mass_diag = np.asarray(M.diagonal(), np.float64)
        self.active = self.mass_diag > 0
        self.diag_safe = np.where(self.active, self.mass_diag, 1.0)
        self.last_mass_solve = None

    def A(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.n,):
            raise ValueError('vector size differs from original node count')
        return self.kappa ** 2 * (self.M @ x) + self.stiffness(x)

    def stiffness(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.n,):
            raise ValueError('vector size differs from original node count')
        return _stiffness_differences(self.S.indptr, self.S.indices, self.S.data, x)

    def solve_mass(self, b: np.ndarray, *, rtol: float = 1e-10, maxiter: int = 100) -> np.ndarray:
        b = np.asarray(b, np.float64).copy()
        b[~self.active] = 0.0
        count = 0

        def mv(x):
            y = self.M @ x
            y[~self.active] = x[~self.active]
            return y

        def cb(_):
            nonlocal count
            count += 1

        op = LinearOperator((self.n, self.n), matvec=mv, dtype=np.float64)
        pre = LinearOperator((self.n, self.n), matvec=lambda x: x / self.diag_safe, dtype=np.float64)
        z, info = cg(op, b, M=pre, rtol=rtol, atol=0.0, maxiter=maxiter, callback=cb)
        z[~self.active] = 0.0
        residual = float(np.linalg.norm((self.M @ z) - b) / max(np.linalg.norm(b), 1e-300))
        self.last_mass_solve = dict(iterations=count, scipy_info=int(info), relative_residual=residual,
                                    requested_rtol=float(rtol), converged=bool(info == 0 and residual <= rtol))
        if not self.last_mass_solve['converged']:
            raise RuntimeError(f"mass solve failed its fresh residual: {self.last_mass_solve}")
        return z

    def __call__(self, x: np.ndarray, *, rtol: float = 1e-10, maxiter: int = 100) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.n,):
            raise ValueError('vector size differs from original node count')
        sx = self.stiffness(x)
        z = self.solve_mass(sx, rtol=rtol, maxiter=maxiter)
        # Algebraically A M^+ A. This form avoids a mass solve on kappa^2 Mx,
        # whose cancellation error is amplified by a second stiffness action.
        return self.kappa**4 * (self.M @ x) + 2 * self.kappa**2 * sx + self.stiffness(z)


def load_edges_once(path: Path, n_nodes: int, chunk_rows: int = 400_000):
    """One sequential structured-array read, copying only u, v and length."""
    raw = np.load(path, mmap_mode='r', allow_pickle=False)
    e = len(raw)
    u, v = np.empty(e, np.int32), np.empty(e, np.int32)
    length = np.empty(e, np.float64)
    loops = nonpositive = bad_endpoint = 0
    for a in range(0, e, chunk_rows):
        b = min(e, a + chunk_rows)
        block = np.array(raw[a:b], copy=True)
        u[a:b], v[a:b], length[a:b] = block['u'], block['v'], block['length_m']
        loops += int(np.count_nonzero(block['u'] == block['v']))
        nonpositive += int(np.count_nonzero(~np.isfinite(block['length_m']) | (block['length_m'] <= 0)))
        bad_endpoint += int(np.count_nonzero((block['u'] < 0) | (block['v'] < 0) |
                                               (block['u'] >= n_nodes) | (block['v'] >= n_nodes)))
    return u, v, length, dict(segments=e, geometric_selfloops=loops,
                              invalid_lengths=nonpositive, invalid_endpoints=bad_endpoint)


def _proc_read_bytes() -> int:
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            if line.startswith('read_bytes:'):
                return int(line.split(':', 1)[1])
    except OSError:
        pass
    return -1


def run_full(out: Path, kappa: float = 0.001, rtol: float = 1e-10,
             *, graph: Path | None = None, graph_manifest_sha256: str | None = None) -> dict:
    graph = SEGMENTS.parent if graph is None else Path(graph)
    if graph != SEGMENTS.parent and graph_manifest_sha256 is None:
        raise RuntimeError('new graph generation requires registered manifest SHA256')
    manifest = validate_graph_manifest(graph, graph_manifest_sha256)
    manifest_path = graph/'manifest.json'
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    segments_path, nodes_path = graph/'segments.npy', graph/'nodes.npy'
    graph_binding = dict(graph_root=str(graph), manifest=str(manifest_path),
                         manifest_sha256=manifest_sha256,
                         registered_manifest_sha256=graph_manifest_sha256,
                         manifest_segments=int(manifest['segments']),
                         segments=str(segments_path), nodes=str(nodes_path),
                         segments_bytes=segments_path.stat().st_size,
                         nodes_bytes=nodes_path.stat().st_size)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    io0 = _proc_read_bytes()
    nodes = np.load(nodes_path, mmap_mode='r', allow_pickle=False)
    n = len(nodes)
    u, v, length, census = load_edges_once(segments_path, n)
    t_read = time.monotonic()
    generation_mismatch = census['segments'] != manifest['segments']
    if census['invalid_lengths'] or census['invalid_endpoints'] or generation_mismatch:
        receipt = dict(schema='bodily_metric_operator/1',
                       status=('blocked_graph_generation_mismatch' if generation_mismatch
                               else 'blocked_invalid_original_segment'),
                       node_count=n, census=census, source=str(segments_path),
                       graph_binding=graph_binding)
        (out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        return receipt
    M, S = assemble_p1(u, v, length, n)
    t_assemble = time.monotonic()
    del u, v, length
    comp_count, labels = csgraph.connected_components(S, directed=False)
    component_sizes = np.bincount(labels, minlength=comp_count)
    singleton_components = int(np.count_nonzero(component_sizes == 1))
    del labels, component_sizes
    action = Alpha2Action(M, S, kappa)
    massless_nodes = int(np.count_nonzero(~action.active))
    t_components = time.monotonic()

    # The constant is an analytic identity: S1=0, Q1=kappa^4 M1 on active nodes.
    ones = np.ones(n, dtype=np.float64)
    s1 = S @ ones
    expected = kappa ** 4 * (M @ ones)
    check_error = None
    try:
        actual = action(ones, rtol=rtol)
        constant_check = dict(stiffness_constant_max_abs=float(np.max(np.abs(s1))),
                              Q_constant_relative_error=float(np.linalg.norm(actual - expected) /
                                                              max(np.linalg.norm(expected), 1e-300)),
                              mass_solve=dict(action.last_mass_solve))
    except Exception as exc:
        actual = None
        constant_check = dict(stiffness_constant_max_abs=float(np.max(np.abs(s1))),
                              Q_constant_relative_error=None,
                              mass_solve=action.last_mass_solve,
                              error_type=type(exc).__name__, error=str(exc))
        check_error = f'constant: {type(exc).__name__}: {exc}'
    t_constant = time.monotonic()
    # Counter-based seeded probe, independent of file order and without score values.
    rng = np.random.default_rng(20270101)
    probe = rng.standard_normal(n)
    try:
        q_probe = action(probe, rtol=rtol)
        seeded_check = dict(seed=20270101, input_norm=float(np.linalg.norm(probe)),
                            output_norm=float(np.linalg.norm(q_probe)),
                            mass_solve=dict(action.last_mass_solve))
    except Exception as exc:
        q_probe = None
        seeded_check = dict(seed=20270101, input_norm=float(np.linalg.norm(probe)),
                            output_norm=None, mass_solve=action.last_mass_solve,
                            error_type=type(exc).__name__, error=str(exc))
        check_error = (check_error+'; ' if check_error else '') + f'seeded: {type(exc).__name__}: {exc}'
    t_seeded = time.monotonic()
    del ones, s1, expected, actual, probe, q_probe

    size_est = int(M.data.nbytes + M.indices.nbytes + M.indptr.nbytes +
                   S.data.nbytes + S.indices.nbytes + S.indptr.nbytes)
    saved = {}
    if size_est < 3_000_000_000:
        for name, mat in [('M_p1', M), ('S_p1', S)]:
            path = out/(name+'.npz')
            temp = out/(name+'.tmp.npz')
            sp.save_npz(temp, mat, compressed=False)
            os.replace(temp, path)
            saved[name] = dict(path=str(path), bytes=path.stat().st_size)
    t_save = time.monotonic()
    io1 = _proc_read_bytes()
    checks_passed = (check_error is None and
                     constant_check['Q_constant_relative_error'] is not None and
                     constant_check['Q_constant_relative_error'] <= 1e-8 and
                     bool(seeded_check['mass_solve']['converged']))
    receipt = dict(schema='bodily_metric_operator/1',
                   status='complete' if checks_passed else 'failed_metric_check',
                   check_error=check_error, source=str(segments_path),
                   graph_binding=graph_binding,
                   original_node_table=str(nodes_path), node_index_rule='matrix row i = nodes.npy[i].node_id',
                   policy='all original segments; no access/direction/barrier/road-class filters; parallel contributions retained',
                   node_count=n, census=census, connected_components=int(comp_count),
                   singleton_components=singleton_components, massless_nodes=massless_nodes,
                   M_nnz=int(M.nnz), S_nnz=int(S.nnz), M_data_dtype=str(M.data.dtype),
                   S_data_dtype=str(S.data.dtype), kappa_per_m=kappa, alpha2='Q=(kappa^2 M+S) M^+ (kappa^2 M+S)',
                   Q_materialized=False, constant_check=constant_check, seeded_check=seeded_check,
                   sparse_csr_ram_bytes=size_est, saved=saved,
                   timing_s=dict(source_read=t_read-t0, assemble=t_assemble-t_read,
                                 components=t_components-t_assemble, constant_action=t_constant-t_components,
                                 seeded_action=t_seeded-t_constant, save=t_save-t_seeded, total=t_save-t0),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   process_physical_read_bytes=(io1-io0 if io0 >= 0 and io1 >= 0 else None),
                   visual_target_bytes_read=0)
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def replay_saved_constant(out: Path, kappa: float = 0.001, rtol: float = 1e-14) -> dict:
    """Targeted cancellation check from derived M/S; original segments stay closed."""
    start = time.monotonic()
    M, S = sp.load_npz(out/'M_p1.npz'), sp.load_npz(out/'S_p1.npz')
    op = Alpha2Action(M, S, kappa)
    ones = np.ones(M.shape[0], np.float64)
    expected = kappa**4 * (M @ ones)
    actual = op(ones, rtol=rtol)
    result = dict(schema='bodily_metric_constant_replay/1', source='derived M_p1/S_p1 only',
                  original_segments_read=False, kappa_per_m=kappa, mass_solve=op.last_mass_solve,
                  Q_constant_relative_error=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-300)),
                  elapsed_s=time.monotonic()-start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/'constant_replay.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run_stable_saved(out: Path, kappa: float = 0.001, rtol: float = 1e-10) -> dict:
    """National formulation check using only the previously derived M/S files."""
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    io0 = _proc_read_bytes()
    source = OUTPUT
    M, S = sp.load_npz(source/'M_p1.npz'), sp.load_npz(source/'S_p1.npz')
    t_load = time.monotonic()
    op = Alpha2Action(M, S, kappa)
    n = M.shape[0]
    ones = np.ones(n, np.float64)
    expected = kappa**4 * (M @ ones)
    actual = op(ones, rtol=rtol)
    constant = dict(stiffness_max_abs=float(np.max(np.abs(op.stiffness(ones)))),
                    Q_relative_error=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-300)),
                    mass_solve=dict(op.last_mass_solve))
    t_constant = time.monotonic()
    rng = np.random.default_rng(20270101)
    probe = rng.standard_normal(n)
    q_probe = op(probe, rtol=rtol)
    seeded = dict(seed=20270101, input_norm=float(np.linalg.norm(probe)),
                  output_norm=float(np.linalg.norm(q_probe)),
                  energy=float(np.dot(probe, q_probe)),
                  mass_solve=dict(op.last_mass_solve))
    t_seeded = time.monotonic()
    io1 = _proc_read_bytes()
    passed = (constant['stiffness_max_abs'] == 0.0 and constant['Q_relative_error'] <= 1e-12
              and seeded['energy'] > 0 and seeded['mass_solve']['converged'])
    receipt = dict(schema='bodily_metric_stable_action/2', status='qualified' if passed else 'failed',
                   method='Qx=kappa^4 Mx+2 kappa^2 Sx+S M^+ Sx; Sx via CSR offdiagonal edge differences',
                   prior_failed_receipt=str(source/'qualification.json'),
                   source_M=str(source/'M_p1.npz'), source_S=str(source/'S_p1.npz'),
                   original_segments_read=False, visual_target_bytes_read=0,
                   derived_logical_read_bytes=(source/'M_p1.npz').stat().st_size+(source/'S_p1.npz').stat().st_size,
                   process_physical_read_bytes=io1-io0 if io0 >= 0 and io1 >= 0 else None,
                   node_count=n, M_nnz=int(M.nnz), S_nnz=int(S.nnz), kappa_per_m=kappa,
                   constant=constant, seeded=seeded, Q_materialized=False,
                   timing_s=dict(load=t_load-start, constant_action=t_constant-t_load,
                                 seeded_action=t_seeded-t_constant, total=t_seeded-start),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--replay-saved-constant', action='store_true')
    parser.add_argument('--stable-saved', action='store_true')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--kappa', type=float, default=0.001)
    parser.add_argument('--rtol', type=float, default=1e-10)
    parser.add_argument('--graph', type=Path, help='Full-run graph generation; requires its registered manifest SHA256')
    parser.add_argument('--graph-manifest-sha256', help='Registered SHA256 of the full-run graph manifest')
    args = parser.parse_args()
    if sum((args.full, args.replay_saved_constant, args.stable_saved)) != 1:
        raise SystemExit('Pass exactly one of --full, --replay-saved-constant, --stable-saved')
    protected_outputs = ('M_p1.npz', 'S_p1.npz', 'receipt.json') if args.full else (
        ('constant_replay.json',) if args.replay_saved_constant else ('receipt.json',))
    existing = [str(args.out / name) for name in protected_outputs if (args.out / name).exists()]
    if existing:
        raise SystemExit('Preserve existing outputs; choose a new versioned --out: ' + ', '.join(existing))
    if args.full:
        result = run_full(args.out, args.kappa, args.rtol,
                          graph=args.graph, graph_manifest_sha256=args.graph_manifest_sha256)
    elif args.replay_saved_constant:
        result = replay_saved_constant(args.out, args.kappa, args.rtol)
    else:
        result = run_stable_saved(args.out, args.kappa, args.rtol)
    print(json.dumps(result, indent=2))
    if result.get('status', '').startswith('failed'):
        raise SystemExit(1)
