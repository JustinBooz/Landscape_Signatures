"""Tiny two-stage CHOLMOD and physical-P admission fixture; no national data."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

import numpy as np

from bodily_completion_solver import make_p1_fixture
from bodily_completion_factor_probe import (factor_symbolic, fresh_P_inverse,
    make_P, memory_snapshot, physical_P_action, run_original_H0,
    start_memory_watchdog)


def main() -> None:
    started = time.monotonic()
    op = make_p1_fixture(np.linspace(1.,5.,47),branch=True)
    M,S,R = op.M.tocsr(),op.S.tocsr(),op.R.tocsr()
    P, formation = make_P(M,S,R,op.kappa,op.lam,
                          max_host_peak_bytes=1_000_000_000)
    assert P.shape == (49,49)
    rng = np.random.default_rng(20270101)
    x = rng.normal(size=49)
    physical = physical_P_action(M,S,R,op.d,op.kappa,op.lam,x)
    action_error = float(np.linalg.norm(P@x-physical)/np.linalg.norm(physical))
    assert action_error < 1e-10
    (factor,scaled), symbolic, scale = factor_symbolic(P,"amd")
    assert symbolic["L_symbolic_nnz"] >= 49
    factor.factorize(scaled)
    y = np.sin(np.linspace(0,1,49)) + .1
    rhs = R@y
    _, fresh_p = fresh_P_inverse(factor,scale,rhs,M,S,R,op.d,op.kappa,op.lam)
    assert fresh_p < 1e-8
    reg = dict(kappa=op.kappa,lambda_=op.lam,mass_rtol=1e-13,mass_maxiter=100,
               physical_P_rtol=1e-8,original_rtol=1e-8,h0_maxiter=36,
               h0_wall_s=120,minimum_headroom_bytes=1_000_000_000)
    reg["lambda"] = reg.pop("lambda_")
    with tempfile.TemporaryDirectory() as temp:
        result = run_original_H0(M,S,R,rhs,factor,scale,op.d,reg,Path(temp),lambda item: None)
        watchdog = start_memory_watchdog(Path(temp),peak_limit=1_000_000_000,
                                         headroom=1_000_000_000)
        time.sleep(.3)
        assert watchdog.poll() is None
        watchdog.terminate(); watchdog.wait(timeout=2)
    assert result["converged"]
    report = dict(schema="bodily_direct_P_fixture/1",nodes=49,channels=1,
                  P_nnz=formation["P_nnz"],L_symbolic_nnz=symbolic["L_symbolic_nnz"],
                  physical_vs_sparse_P_action_relative_error=action_error,
                  fresh_physical_P_inverse_relative_residual=fresh_p,
                  fresh_original_H0_relative_residual=result["final_original_H_relative_residual"],
                  H0_iterations=result["iterations"],elapsed_s=time.monotonic()-started,
                  memory=memory_snapshot())
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
