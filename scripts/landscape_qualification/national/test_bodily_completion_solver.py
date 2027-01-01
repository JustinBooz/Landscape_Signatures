"""Run small independent completion-solver fixtures; no national payload reads.

Usage: python test_bodily_completion_solver.py --output DIR
The receipt retains failed strict-residual cases rather than suppressing them.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import time

import mpmath as mp
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.sparse.linalg import splu

from bodily_completion_solver import (exact_p_pcg, make_p1_fixture,
                                      national_vector_bytes, spectrum_bound)


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def peak_rss_bytes() -> int:
    # On this host ru_maxrss is inconsistent with /proc's VmHWM. Use the
    # kernel's explicit kilobyte peak rather than a platform-unit guess.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def high_precision_rounding_case(op, rhs: np.ndarray) -> dict:
    """Reference represented binary64 inputs, then round the answer to float64."""
    n = op.M.shape[0]
    if n > 8:
        raise ValueError("high precision diagnostic is tiny only")
    mp.mp.dps = 80
    def mp_matrix(a):
        a = a.toarray() if sp.issparse(a) else a
        return mp.matrix([[mp.mpf(float(a[i, j])) for j in range(n)] for i in range(n)])
    mm, sm, rm = mp_matrix(op.M), mp_matrix(op.S), mp_matrix(op.R)
    k, lam = mp.mpf(float(op.kappa)), mp.mpf(float(op.lam))
    hm = rm + lam * (k**4 * mm + 2*k**2 * sm + sm * mp.inverse(mm) * sm)
    bm = mp.matrix([mp.mpf(float(v)) for v in rhs])
    xm = mp.lu_solve(hm, bm)
    xf = np.array([float(v) for v in xm], dtype=np.float64)
    rounded = mp.matrix([mp.mpf(float(v)) for v in xf])
    def norm(v):
        return mp.sqrt(mp.fsum(v[i]**2 for i in range(n)))
    return dict(reference_relative_residual=float(norm(bm-hm*xm)/norm(bm)),
                rounded_reference_high_precision_relative_residual=float(norm(bm-hm*rounded)/norm(bm)),
                rounded_reference_physical_float64_relative_residual=op.fresh_residual(xf, rhs),
                rounded_reference_forward_error=float(norm(rounded-xm)/norm(xm)))


def coupled_q64_case(base) -> dict:
    """Six nodes x 64 coupled channels, with dense channel observation mixing."""
    n, q = base.M.shape[0], 64
    # Same broad coupling a 64-cell observation Gram induces. The off-diagonal
    # channel entries ensure independent columns are not a valid optimizer.
    c = np.eye(q) + np.full((q, q), .08)
    r = sp.kron(base.R, sp.csc_matrix(c), format="csc")
    b = base.B
    d = sp.diags(1/base.d)
    prior_p = base.lam * sp.kron((b @ d @ b).tocsc(), sp.eye(q, format="csc"), format="csc")
    p = (r + prior_p).tocsc()
    m_lu = splu(base.M)
    def h(x):
        xx = x.reshape(n, q)
        sx = np.column_stack([base.stiffness(xx[:, j]) for j in range(q)])
        mass_sx = m_lu.solve(sx)
        fourth = np.column_stack([base.stiffness(mass_sx[:, j]) for j in range(q)])
        return r @ x + base.lam * (base.kappa**4 * (base.M @ xx)
                                  + 2 * base.kappa**2 * sx + fourth).ravel()
    rng = np.random.default_rng(20270101)
    y = rng.normal(size=n*q)
    rhs = r @ y
    x_direct = splu(p).solve(rhs)  # P inverse is an oracle, not the H solution.
    # Dense independent exact-H reference, fixture only.
    eye = np.eye(n*q)
    h_dense = np.column_stack([h(eye[:, j]) for j in range(n*q)])
    x_ref = np.linalg.solve(h_dense, rhs)
    residual = float(np.linalg.norm(rhs-h(x_ref))/np.linalg.norm(rhs))
    independent_column_error = float(np.linalg.norm(x_direct-x_ref)/np.linalg.norm(x_ref))
    # Check P <= H <= 3P on the actual coupled matrix, not per-channel.
    vals = eigh((h_dense+h_dense.T)/2, p.toarray(), eigvals_only=True)
    return dict(nodes=n, channels=q, coupled_unknowns=n*q, nonzero_R_off_channel=int(r.nnz - n*q),
                p_nnz=int(p.nnz), generalized_min=float(vals.min()), generalized_max=float(vals.max()),
                dense_reference_original_relative_residual=residual,
                p_inverse_is_not_h_relative_solution_error=independent_column_error,
                full_state_vector_bytes=int(n*q*8))


def run_prior_only(output: Path) -> dict:
    """One finite comparison: K^-1=B^-1 M B^-1/lambda versus exact P."""
    output.mkdir(parents=True, exist_ok=True)
    registration = dict(schema="bodily_prior_only_fixture_registration/1",
        population="same synthetic six-node short-edge and 49-node branched R-forced fixtures; six-node x64 coupled fixture",
        metric="fresh original expanded-H relative residual <= 1e-8; fresh physical B stages <= 1e-8",
        controls="reuse exact-P fixture receipt; original dense H, known-constant and R-forced cases",
        resources="<=10k nodes, <=1GB peak RAM, 4 CPU threads, <600 seconds, no national payload",
        stop="one prior-only candidate; no parameter sweep or national action",
        formula="K^-1 = B^-1 M B^-1 / lambda; B=S+kappa^2 M, no shift, consistent M",
        kappa=.001, lam=110.0333503301481, seed=20270101)
    atomic_json(output/"prior_registration.json", registration)
    started = time.monotonic()
    short = make_p1_fixture(np.array([.00754, .09, .5, 3., 20.]))
    lengths = np.linspace(1., 5., 47)
    moderate = make_p1_fixture(lengths, branch=True)
    domain = np.r_[0., np.cumsum(lengths), np.sum(lengths)*.55]
    cases = {}
    for name, op, rhs in (
        ("short_observation_Ry", short, short.R @ np.sin(np.linspace(0, 1, 6))),
        ("short_known_constant", short, short.h(np.ones(6))),
        ("moderate_observation_Ry", moderate, moderate.R @ (np.sin(domain/domain.max())+.1)),
    ):
        stages = []
        def inverse(v):
            z = op.prior_inverse(v)
            stages.extend(op.last_prior_stages)
            return z
        try:
            x, info = exact_p_pcg(op, rhs, inverse=inverse, maxiter=30)
            cases[name] = dict(**info, stage_count=len(stages),
                worst_physical_B_relative_residual=max(s["physical_B_relative_residual"] for s in stages),
                original_objective=float(.5*np.dot(x,op.h(x))-np.dot(rhs,x)))
        except Exception as exc:
            cases[name] = dict(status="failed_B_stage_or_curvature", error=str(exc),
                stage_count=len(stages), stages=stages)
    # Full Q64 Hessian contains off-channel R. Prior-only inverse is blockwise,
    # but the PCG search, residual and stopping test are on the coupled system.
    base = make_p1_fixture(np.array([1., 2., 3., 4., 5.]))
    q, n = 64, 6
    c = np.eye(q) + np.full((q,q), .08)
    r = sp.kron(base.R, sp.csc_matrix(c), format="csc").toarray()
    bd = base.B.toarray()
    k_node = base.lam * bd @ np.linalg.solve(base.M.toarray(), bd)
    k = np.kron(k_node, np.eye(q))
    h = k + r
    kfactor = cho_factor((k+k.T)/2, check_finite=True)
    rng = np.random.default_rng(20270101)
    rhs = r @ rng.normal(size=n*q)
    x = np.zeros_like(rhs)
    residual = rhs.copy()
    z = cho_solve(kfactor, residual)
    direction = z.copy()
    rz = float(residual @ z)
    qhistory = []
    for iteration in range(1, 101):
        hd = h @ direction
        alpha = rz / float(direction @ hd)
        x += alpha * direction
        residual = rhs - h @ x
        fresh = float(np.linalg.norm(residual)/np.linalg.norm(rhs))
        qhistory.append(fresh)
        if fresh <= 1e-8:
            break
        z = cho_solve(kfactor, residual)
        next_rz = float(residual @ z)
        direction = z + next_rz/rz * direction
        rz = next_rz
    coupled = dict(nodes=n, channels=q, off_channel_R_nonzeros=int(np.count_nonzero(r)-n*q),
                   iterations=len(qhistory), converged=qhistory[-1]<=1e-8,
                   original_relative_residual=qhistory[-1], history=qhistory,
                   dense_reference_relative_residual=float(np.linalg.norm(rhs-h@np.linalg.solve(h,rhs))/np.linalg.norm(rhs)),
                   prior_generalized_max=float(eigh(h,k,eigvals_only=True).max()))
    result = dict(schema="bodily_prior_only_fixture_receipt/1", status="measured",
                  cases=cases, coupled_q64=coupled,
                  elapsed_s=time.monotonic()-started,
                  peak_rss_bytes=peak_rss_bytes(),
                  national_vector_bytes=national_vector_bytes(),
                  note="Exact B direct factors are fixture oracles. National B-stage cost and H convergence remain to be measured; short-edge toy does not set a national residual floor.")
    atomic_json(output/"prior_fixture_receipt.json", result)
    assert result["elapsed_s"] < 600 and result["peak_rss_bytes"] < 1_000_000_000
    return result


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    registration = dict(schema="bodily_completion_fixture_registration/1",
        population="synthetic 6-node short-edge, 48-node branched and 6-node x 64 coupled fixtures",
        metric="fresh original expanded-H relative Euclidean residual <= 1e-8",
        controls="dense original-H oracle, generalized H/P spectrum, high-precision rounded reference",
        resources="<=10k nodes, <=1GB peak RAM, 4 CPU threads, <600 seconds, no national payload",
        stop="one fixture execution plus at most one diagnosed code correction",
        kappa=.001, lam=110.0333503301481, seed=20270101)
    atomic_json(output/"registration.json", registration)
    started = time.monotonic()
    short = make_p1_fixture(np.array([.00754, .09, .5, 3., 20.]))
    rng = np.random.default_rng(20270101)
    x_probe = rng.normal(size=short.M.shape[0])
    b_dense = short.B.toarray()
    m_dense = short.M.toarray()
    h_dense = short.R.toarray() + short.lam * b_dense @ np.linalg.solve(m_dense, b_dense)
    dense_action_error = float(np.linalg.norm(short.h(x_probe)-h_dense@x_probe)
                               / np.linalg.norm(h_dense@x_probe))
    lengths = np.linspace(1.0, 5.0, 47)
    moderate = make_p1_fixture(lengths, branch=True)
    domain = np.r_[0., np.cumsum(lengths), np.sum(lengths)*.55]
    moderate_y = np.sin(domain / domain.max()) + .1
    cases = {}
    for label, op, rhs in [
        ("short_observation_Ry", short, short.R @ np.sin(np.linspace(0, 1, 6))),
        ("short_known_constant", short, short.h(np.ones(6))),
        ("moderate_observation_Ry", moderate, moderate.R @ moderate_y),
        ("moderate_stiff_planted", moderate, moderate.h(rng.normal(size=48+1)))]:
        x, info = exact_p_pcg(op, rhs, maxiter=30)
        cases[label] = dict(**info, rhs_norm=float(np.linalg.norm(rhs)),
                            p_nnz=int(op.P.nnz), p_lu_nnz=int(op._p_lu.L.nnz+op._p_lu.U.nnz),
                            original_objective=float(.5*np.dot(x, op.h(x))-np.dot(rhs, x)))
    short_smooth = short.R @ np.sin(np.linspace(0, 1, 6))
    high_precision = {
        "short_observation_Ry": high_precision_rounding_case(short, short_smooth),
        "short_known_constant": high_precision_rounding_case(short, short.h(np.ones(6)))
    }
    coupled = coupled_q64_case(make_p1_fixture(np.array([1., 2., 3., 4., 5.])))
    result = dict(schema="bodily_completion_fixture_receipt/1", status="measured",
                  six_node_spectrum=spectrum_bound(short),
                  dense_vs_physical_action_relative_error=dense_action_error,
                  cases=cases, high_precision=high_precision, coupled_q64=coupled,
                  national_vector_bytes=national_vector_bytes(),
                  elapsed_s=time.monotonic()-started,
                  peak_rss_bytes=peak_rss_bytes(),
                  peak_rss_source="/proc/self/status VmHWM",
                  retry_history=[dict(attempt=1, outcome="harness_gate_failure",
                     cause="ill-conditioned six-node generalized eigensolver gave 0.999975; ru_maxrss units misread",
                     preserved="attempt1_fixture_receipt.json"),
                     dict(attempt=2, outcome="corrected_eigen_and_memory_gates")],
                  note="Direct sparse P factor is a fixture oracle. National P nnz/fill/setup and fixed inverse remain unmeasured.")
    atomic_json(output/"fixture_receipt.json", result)
    assert dense_action_error < 1e-10
    # Numerical generalized eigenvalues of this 7.54-mm pencil lose about
    # 3e-5 at the lower edge; the exact P1 mass inequality is checked below.
    md = short.M.toarray()
    dd = np.diag(short.d)
    assert np.linalg.eigvalsh(md-dd/3).min() > -1e-12
    assert np.linalg.eigvalsh(dd-md).min() > -1e-12
    assert 1-1e-4 <= result["six_node_spectrum"]["min"]
    assert result["six_node_spectrum"]["max"] <= 3+1e-9
    assert 1-1e-8 <= coupled["generalized_min"] <= coupled["generalized_max"] <= 3+1e-8
    assert coupled["nonzero_R_off_channel"] > 0
    assert result["peak_rss_bytes"] <= 1_000_000_000
    assert result["elapsed_s"] <= 600
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-only", action="store_true")
    args = parser.parse_args()
    receipt = run_prior_only(args.output) if args.prior_only else run(args.output)
    filename = "prior_fixture_receipt.json" if args.prior_only else "fixture_receipt.json"
    print(json.dumps({"receipt": str(args.output/filename),
                      "elapsed_s": receipt["elapsed_s"],
                      "peak_rss_bytes": receipt["peak_rss_bytes"]}, indent=2))
