"""Gated sparse-direct P feasibility probe for the bound national H0 system.

Run only from a coordinator-reviewed registration with the isolated CHOLMOD
launcher. One process retains M/S/R/RHS across the symbolic, numeric and H0
gates. P is a preconditioner; every acceptance check uses the original H.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

try:
    from .bodily_metric_operator import Alpha2Action, _stiffness_differences
except ImportError:
    from bodily_metric_operator import Alpha2Action, _stiffness_differences


NATIONAL_N = 17_136_631
EXPECTED_LAM = 110.0333503301481
EXPECTED_KAPPA = .001
EXPECTED_RHS_NORM = .0002674286424885181
EXPECTED_LOGICAL_SOURCE_BYTES = 2_154_982_327


class CoordinatorStop(Exception):
    """A requested cooperative stop, distinct from numerical failure."""


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def proc_kib(label: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(label + ":"):
            return int(line.split()[1])
    return 0


def mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable unavailable")


def memory_snapshot() -> dict:
    return dict(rss_bytes=proc_kib("VmRSS")*1024,
                peak_rss_bytes=proc_kib("VmHWM")*1024,
                vmsize_bytes=proc_kib("VmSize")*1024,
                host_available_bytes=mem_available_bytes())


WATCHDOG_CODE = r'''
import json, os, pathlib, signal, sys, time
pid=int(sys.argv[1]); out=pathlib.Path(sys.argv[2]); peak=int(sys.argv[3]); head=int(sys.argv[4])
def value(path,key):
    for line in path.read_text().splitlines():
        if line.startswith(key+':'):
            return int(line.split()[1])*1024
    raise RuntimeError(key+' missing')
while True:
    proc=pathlib.Path('/proc')/str(pid)/'status'
    if not proc.exists():
        sys.exit(0)
    try:
        rss=value(proc,'VmRSS'); hwm=value(proc,'VmHWM')
        available=value(pathlib.Path('/proc/meminfo'),'MemAvailable')
    except (FileNotFoundError,ProcessLookupError):
        sys.exit(0)
    if rss>peak or available<head:
        payload=dict(schema='bodily_direct_P_memory_guard/1',status='guard_terminated',
            parent_pid=pid, reason='RSS limit' if rss>peak else 'host headroom',
            limits=dict(peak_limit_bytes=peak,headroom_bytes=head),
            measured=dict(rss_bytes=rss,peak_rss_bytes=hwm,host_available_bytes=available),
            monotonic_s=time.monotonic())
        target=out/'memory_guard_termination.json'; temp=target.with_suffix('.json.tmp')
        temp.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(temp,target)
        try: os.kill(pid,signal.SIGTERM)
        except ProcessLookupError: sys.exit(0)
        time.sleep(2)
        if proc.exists():
            try: os.kill(pid,signal.SIGKILL)
            except ProcessLookupError: pass
        sys.exit(70)
    time.sleep(.25)
'''


def start_memory_watchdog(out: Path, *, peak_limit: int, headroom: int):
    """Separate process can signal the parent while CHOLMOD holds the GIL."""
    return subprocess.Popen([sys.executable,"-c",WATCHDOG_CODE,str(os.getpid()),
                             str(out),str(peak_limit),str(headroom)],
                            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,start_new_session=True)


def csr_storage_bytes(a: sp.spmatrix) -> int:
    return int(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)


def validate_registration(reg: dict) -> None:
    if reg.get("schema") != "bodily_direct_P_probe_registration/1":
        raise ValueError("wrong registration schema")
    if reg.get("n") != NATIONAL_N or reg.get("kappa") != EXPECTED_KAPPA:
        raise ValueError("national domain or kappa differs from bound problem")
    if reg.get("lambda") != EXPECTED_LAM or reg.get("rhs_norm") != EXPECTED_RHS_NORM:
        raise ValueError("lambda or RHS norm differs from bound H0")
    if reg.get("logical_source_bytes") != EXPECTED_LOGICAL_SOURCE_BYTES:
        raise ValueError("logical source binding changed")
    if reg.get("ordering") != "amd" or reg.get("max_host_peak_bytes") != 60_000_000_000:
        raise ValueError("ordering or 60GB host guard changed")
    if reg.get("minimum_headroom_bytes", 0) < 16_000_000_000:
        raise ValueError("16GB host headroom required")
    if reg.get("original_rtol") != 1e-8 or reg.get("physical_P_rtol") != 1e-8:
        raise ValueError("fresh original-H/P targets changed")
    if reg.get("full_training") is not False or reg.get("protected_reads") != 0:
        raise ValueError("this is a scalar solver probe only")
    if not 1 <= reg.get("cpu_threads",0) <= 16:
        raise ValueError("CPU thread registration missing or out of bound")
    if reg.get("mass_rtol") != 1e-13 or reg.get("mass_maxiter") != 100:
        raise ValueError("original mass-action tolerance changed")
    if reg.get("h0_maxiter") != 300 or reg.get("h0_wall_s") != 7200:
        raise ValueError("registered H0 iteration/wall cap changed")
    if not 0 < reg.get("gate_timeout_s",0) <= 3600:
        raise ValueError("gate timeout missing or excessive")
    if reg.get("diagnosis_hold_s") != 1800:
        raise ValueError("diagnosis hold changed")
    sources = reg.get("sources", {})
    if set(sources) != {"M", "S", "R", "rhs"}:
        raise ValueError("source key mismatch")
    for name, entry in sources.items():
        p = Path(entry["path"])
        if not p.is_file() or p.stat().st_size != entry["bytes"]:
            raise ValueError(f"{name} path or size changed")
    if sum(sources[k]["bytes"] for k in sources) > EXPECTED_LOGICAL_SOURCE_BYTES:
        raise ValueError("source inventory exceeds allowance")
    out = Path(reg["output"])
    if out.name != "factor_probe" or out.parent.name != "completion_solver_20270101":
        raise ValueError("output outside designated factor-probe directory")


def make_P(M: sp.csr_matrix, S: sp.csr_matrix, R: sp.csr_matrix,
           kappa: float, lam: float, *, max_host_peak_bytes: int) -> tuple[sp.csc_matrix, dict]:
    """Bound two-hop fill before SpGEMM, then form sparse P only."""
    if M.shape != S.shape or M.shape != R.shape:
        raise ValueError("matrix shape mismatch")
    d = np.asarray(M.sum(axis=1), dtype=np.float64).ravel()
    active = d > 0
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("invalid mass row sums")
    invd = np.zeros_like(d)
    invd[active] = 1 / d[active]
    B = (S + kappa*kappa*M).tocsr()
    B.sort_indices()
    degree = np.diff(B.indptr).astype(np.int64)
    # Symmetric B: sum_j degree(j)^2 bounds all duplicate-inclusive B^2
    # contributions. The bound is computed without a national two-hop product.
    two_hop_upper = int(np.dot(degree, degree))
    nnz_upper = min(M.shape[0]**2, two_hop_upper + R.nnz)
    # SpGEMM has implementation-specific workspace. This deliberately charges
    # three full 16-byte copies plus loaded arrays before attempting it.
    source_live = csr_storage_bytes(M)+csr_storage_bytes(S)+csr_storage_bytes(R)+csr_storage_bytes(B)
    spgemm_forecast = source_live + nnz_upper*48 + M.shape[0]*128
    preflight = dict(n=M.shape[0], M_nnz=int(M.nnz), S_nnz=int(S.nnz),
        R_nnz=int(R.nnz), B_nnz=int(B.nnz), active_mass_nodes=int(active.sum()),
        zero_mass_nodes=int((~active).sum()), two_hop_nnz_upper=two_hop_upper,
        P_nnz_upper=nnz_upper, source_live_csr_bytes=source_live,
        spgemm_forecast_bytes=spgemm_forecast,
        spgemm_forecast_is_certified_bound=False,
        memory_before=memory_snapshot())
    if spgemm_forecast > max_host_peak_bytes:
        raise MemoryError(f"P SpGEMM upper-bound forecast exceeds host guard: {preflight}")
    extra = max(0,spgemm_forecast-preflight["memory_before"]["rss_bytes"])
    if mem_available_bytes() < extra + 16_000_000_000:
        raise MemoryError(f"insufficient available RAM for bounded P formation: {preflight}")
    # Row scale B by D^-1, without a materialized diagonal sparse matrix.
    BD = B.multiply(invd[None, :]).tocsr()
    P = (R + lam*(BD @ B)).tocsc()
    P.sum_duplicates(); P.sort_indices(); P.eliminate_zeros()
    preflight.update(P_nnz=int(P.nnz), P_csc_bytes=csr_storage_bytes(P),
                     B_D_csr_bytes=csr_storage_bytes(BD),
                     memory_after=memory_snapshot())
    return P, preflight


def physical_P_action(M: sp.csr_matrix, S: sp.csr_matrix, R: sp.csr_matrix,
                      d: np.ndarray, kappa: float, lam: float, x: np.ndarray) -> np.ndarray:
    """Evaluate P through physical differences, never through rounded P CSR."""
    sx = _stiffness_differences(S.indptr, S.indices, S.data, x)
    bx = sx + kappa*kappa*(M @ x)
    z = np.divide(bx, d, out=np.zeros_like(bx), where=d > 0)
    sz = _stiffness_differences(S.indptr, S.indices, S.data, z)
    return R @ x + lam*(sz + kappa*kappa*(M @ z))


def factor_symbolic(P: sp.csc_matrix, order: str = "amd") -> tuple[object, dict, np.ndarray]:
    from sksparse import cholmod
    diagonal = P.diagonal()
    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
        raise ValueError("P has nonpositive/nonfinite diagonal; no factor admission")
    scale = 1/np.sqrt(diagonal)
    C = sp.diags(scale, format="csc")
    scaled = (C @ P @ C).tocsc()
    scaled.sum_duplicates(); scaled.sort_indices()
    before = memory_snapshot()
    factor = cholmod.CholeskyFactor(scaled, order=order)
    # Report only the fill count of this explicit AMD factor. The separate
    # symbfact API cannot bind the same ordering, so its flop proxy is omitted.
    lnz = int(factor.nnz)
    if lnz <= 0:
        raise RuntimeError("symbolic factor counts unavailable")
    # CHOLMOD supernodal/frontal buffers are not certified by lnz. Charge a
    # conservative 64 bytes/entry plus 8GB for metadata/workspace, and require
    # a separate numeric admission gate after these measured symbolic counts.
    forecast = memory_snapshot()["rss_bytes"] + lnz*64 + 8_000_000_000
    report = dict(order=order, scaled_P_nnz=int(scaled.nnz),
        scaled_P_csc_bytes=csr_storage_bytes(scaled), L_symbolic_nnz=lnz,
        symbolic_flops="unavailable from chosen AMD factor API; no second ordering analyzed",
        numeric_peak_forecast_bytes=int(forecast),
        forecast_is_certified_bound=False,
        memory_before=before, memory_after=memory_snapshot())
    return (factor, scaled), report, scale


def fresh_P_inverse(factor, scale: np.ndarray, rhs: np.ndarray,
                    M: sp.csr_matrix, S: sp.csr_matrix, R: sp.csr_matrix,
                    d: np.ndarray, kappa: float, lam: float) -> tuple[np.ndarray, float]:
    x = scale * np.asarray(factor.solve(scale * rhs), dtype=np.float64)
    rel = float(np.linalg.norm(rhs-physical_P_action(M,S,R,d,kappa,lam,x)) /
                np.linalg.norm(rhs))
    return x, rel


def run_original_H0(M, S, R, rhs, factor, scale, d, reg, out: Path,
                    progress) -> dict:
    """One fixed-factor PCG; every iterate checked against original H."""
    metric = Alpha2Action(M,S,reg["kappa"])
    def h(x):
        return R @ x + reg["lambda"]*metric(x,rtol=reg["mass_rtol"],maxiter=reg["mass_maxiter"])
    norm = float(np.linalg.norm(rhs))
    x = np.zeros_like(rhs)
    residual = rhs.copy()
    z, p_rel = fresh_P_inverse(factor,scale,residual,M,S,R,d,reg["kappa"],reg["lambda"])
    if p_rel > reg["physical_P_rtol"]:
        raise RuntimeError("first actual-H0 P inverse failed physical residual")
    direction = z.copy()
    rz = float(residual @ z)
    if rz <= 0:
        raise FloatingPointError("nonpositive P residual energy")
    history = []
    started = time.monotonic()
    def save_candidate() -> None:
        temp = out/"actual_H0_candidate.npy.tmp"
        with temp.open("wb") as handle:
            np.save(handle,x,allow_pickle=False)
        os.replace(temp,out/"actual_H0_candidate.npy")
    for iteration in range(1,reg["h0_maxiter"]+1):
        if (out/"STOP").exists():
            raise CoordinatorStop("H0 coordinator STOP file")
        if mem_available_bytes() < reg["minimum_headroom_bytes"]:
            raise MemoryError("H0 lost host headroom")
        if time.monotonic()-started > reg["h0_wall_s"]:
            raise TimeoutError("H0 registered wall limit")
        hd = h(direction)
        curvature = float(direction @ hd)
        if curvature <= 0 or not np.isfinite(curvature):
            raise FloatingPointError("nonpositive or nonfinite H curvature")
        alpha = rz/curvature
        x += alpha*direction
        # Fresh original-system check, not a recurrence or P-system surrogate.
        hx = h(x)
        residual = rhs-hx
        fresh = float(np.linalg.norm(residual)/norm)
        item = dict(iteration=iteration, original_H_relative_residual=fresh,
                    P_inverse_physical_relative_residual=p_rel,
                    objective=float(.5*(x@hx)-rhs@x),
                    elapsed_s=time.monotonic()-started)
        history.append(item)
        progress(item)
        if iteration == 1 or iteration % 25 == 0:
            save_candidate()
        if fresh <= reg["original_rtol"]:
            break
        z, p_rel = fresh_P_inverse(factor,scale,residual,M,S,R,d,reg["kappa"],reg["lambda"])
        if p_rel > reg["physical_P_rtol"]:
            raise RuntimeError(f"iteration {iteration} P inverse failed physical residual: {p_rel}")
        rz_next = float(residual @ z)
        if rz_next <= 0 or not np.isfinite(rz_next):
            raise FloatingPointError("nonpositive or nonfinite preconditioned energy")
        direction = z + (rz_next/rz)*direction
        rz = rz_next
    final = history[-1]
    converged = final["original_H_relative_residual"] <= reg["original_rtol"]
    save_candidate()
    return dict(converged=converged, iterations=len(history), history=history,
                final_original_H_relative_residual=final["original_H_relative_residual"],
                final_objective=final["objective"], elapsed_s=time.monotonic()-started,
                saved_candidate=str(out/"actual_H0_candidate.npy"))


def wait_for_gate(out: Path, name: str, registration: dict, *, timeout_s: float) -> None:
    gate = out / name
    start = time.monotonic()
    while True:
        if (out/"STOP").exists():
            raise CoordinatorStop("coordinator STOP file")
        if gate.exists():
            payload = json.loads(gate.read_text())
            if payload != registration:
                raise ValueError(f"{name} content differs from registered gate token")
            return
        if time.monotonic()-start > timeout_s:
            raise TimeoutError(f"{name} approval gate timed out; national inputs released")
        time.sleep(5)


def hold_failed_factor_for_diagnosis(out: Path, *, timeout_s: float) -> str:
    """Keep the loaded factor available for a manual decision, then release.

    No numerical correction is applied on this path. STOP ends the hold early;
    a later refinement requires a separately reviewed implementation and gate.
    """
    started = time.monotonic()
    while time.monotonic()-started < timeout_s:
        if (out/"STOP").exists():
            return "coordinator_STOP"
        time.sleep(5)
    return "diagnosis_hold_timeout"


def run_registered(registration_path: Path) -> dict:
    reg = json.loads(registration_path.read_text())
    validate_registration(reg)
    out = Path(reg["output"])
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out/"receipt.json"
    if receipt_path.exists():
        raise FileExistsError("factor probe already started; no implicit repeat")
    started = time.monotonic()
    receipt = dict(schema="bodily_direct_P_probe_receipt/1", status="loading",
                   registration=str(registration_path),
                   process_pid=os.getpid(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   registration_sha256=hashlib.sha256(registration_path.read_bytes()).hexdigest(),
                   source_bindings=reg["sources"], full_training=False,
                   protected_reads=0, memory_initial=memory_snapshot())
    atomic_json(receipt_path, receipt)
    guard = start_memory_watchdog(out,peak_limit=reg["max_host_peak_bytes"],
                                  headroom=reg["minimum_headroom_bytes"])
    receipt["watchdog_pid"] = guard.pid
    atomic_json(receipt_path, receipt)
    try:
        src = reg["sources"]
        M, S, R = (sp.load_npz(src[k]["path"]).tocsr() for k in ("M","S","R"))
        if any(a.shape != (NATIONAL_N,NATIONAL_N) for a in (M,S,R)):
            raise ValueError("national matrix shape mismatch")
        mapped = np.load(src["rhs"]["path"], mmap_mode="r", allow_pickle=False)
        if mapped.shape != (NATIONAL_N,4) or mapped.dtype != np.float64:
            raise ValueError("actual H0 RHS shape/precision mismatch")
        rhs = np.array(mapped[:,0], dtype=np.float64)
        del mapped
        if not np.isclose(np.linalg.norm(rhs), reg["rhs_norm"], rtol=1e-12, atol=0):
            raise ValueError("H0 RHS norm mismatch")
        P, formation = make_P(M,S,R,reg["kappa"],reg["lambda"],
                              max_host_peak_bytes=reg["max_host_peak_bytes"])
        receipt.update(status="P_formed", formation=formation)
        atomic_json(receipt_path, receipt)
        (factor, scaled), symbolic, scale = factor_symbolic(P,reg["ordering"])
        del P
        receipt.update(status="symbolic_ready", symbolic=symbolic,
                       memory_symbolic=memory_snapshot())
        atomic_json(receipt_path, receipt)
        if symbolic["numeric_peak_forecast_bytes"] > reg["max_host_peak_bytes"]:
            receipt["status"] = "numeric_not_admitted_memory_forecast"
            return receipt
        wait_for_gate(out,"admit_numeric.json",reg["numeric_gate_token"],
                      timeout_s=reg["gate_timeout_s"])
        if mem_available_bytes() < (reg["minimum_headroom_bytes"] +
                max(0,symbolic["numeric_peak_forecast_bytes"]-memory_snapshot()["rss_bytes"])):
            raise MemoryError("numeric factor admission lost host headroom")
        from threadpoolctl import threadpool_limits
        numeric_started = time.monotonic()
        with threadpool_limits(limits=reg["cpu_threads"]):
            factor.factorize(scaled)
        receipt.update(status="numeric_ready", numeric_factor_seconds=time.monotonic()-numeric_started,
                       factor_rcond=float(factor.rcond), memory_numeric=memory_snapshot())
        atomic_json(receipt_path, receipt)
        d = np.asarray(M.sum(axis=1),dtype=np.float64).ravel()
        cases = {}
        inverse_times = []
        for label, b in (("actual_H0",rhs),
                         ("known_constant_P",physical_P_action(M,S,R,d,reg["kappa"],reg["lambda"],np.ones(NATIONAL_N)))):
            inverse_start = time.monotonic()
            _, fresh = fresh_P_inverse(factor,scale,b,M,S,R,d,reg["kappa"],reg["lambda"])
            inverse_times.append(time.monotonic()-inverse_start)
            cases[label] = fresh
        receipt.update(P_inverse_fresh_relative_residuals=cases,
                       P_inverse_seconds_per_call=max(inverse_times),
                       status="P_inverse_qualified" if max(cases.values()) <= reg["physical_P_rtol"]
                       else "P_inverse_failed_physical_residual")
        atomic_json(receipt_path, receipt)
        if receipt["status"] != "P_inverse_qualified":
            receipt["diagnosis_hold_result"] = hold_failed_factor_for_diagnosis(
                out,timeout_s=reg["diagnosis_hold_s"])
            return receipt
        metric = Alpha2Action(M,S,reg["kappa"])
        pilot_started = time.monotonic()
        pilot = R @ rhs + reg["lambda"]*metric(rhs,rtol=reg["mass_rtol"],maxiter=reg["mass_maxiter"])
        h_time = time.monotonic()-pilot_started
        del pilot
        receipt.update(status="H0_pilot_ready", H0_action_pilot_seconds=h_time,
                       H0_action_pilot_mass=metric.last_mass_solve,
                       H0_forecast_seconds=reg["h0_maxiter"]*(2*h_time+receipt.get("P_inverse_seconds_per_call",0)),
                       memory_before_H0=memory_snapshot())
        atomic_json(receipt_path, receipt)
        wait_for_gate(out,"admit_H0.json",reg["H0_gate_token"],
                      timeout_s=reg["gate_timeout_s"])
        def progress(item):
            receipt.setdefault("H0_progress",[]).append(item)
            atomic_json(receipt_path,receipt)
        with threadpool_limits(limits=reg["cpu_threads"]):
            result = run_original_H0(M,S,R,rhs,factor,scale,d,reg,out,progress)
        receipt.update(status="H0_passed" if result["converged"] else "H0_iteration_limit",
                       H0=result, memory_after_H0=memory_snapshot())
        return receipt
    except CoordinatorStop as exc:
        receipt.update(status="coordinator_stopped", stop_reason=str(exc))
        return receipt
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if guard.poll() is None:
            guard.terminate()
            try:
                guard.wait(timeout=2)
            except subprocess.TimeoutExpired:
                guard.kill(); guard.wait(timeout=2)
        receipt.update(elapsed_s=time.monotonic()-started, memory_final=memory_snapshot())
        atomic_json(receipt_path, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registration",type=Path,required=True)
    run_registered(parser.parse_args().registration)
