"""Isolated short-recurrence candidate for the unchanged SPD original H.

Each step minimizes the quadratic along an A-conjugated preconditioned
direction. With variable preconditioning, conjugacy to *one* prior direction
does not imply global CG conjugacy; fresh residual, curvature, descent and
objective checks are therefore authoritative. This is a candidate, not a
nationally qualified solver. Pass the original consistent-mass H action here.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np


class EnergyStop(Exception):
    """Cooperative STOP, wall or headroom interruption."""


def _atomic_array(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.npy')
    try:
        np.save(temp, x, allow_pickle=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _vector(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'invalid {name}')
    return a


def energy_minimizing_flexible_cg(original_h_action, rhs, preconditioner,
                                  checkpoint: Path, *, maxiter: int,
                                  rtol: float = 1e-8, stop_check=lambda: None,
                                  progress=lambda record: None):
    """Return latest saved x and report; no convergence from preconditioned norm.

    The callable `original_h_action` must be the unchanged SPD consistent-mass
    H action. The preconditioner can vary per call but must give r·z > 0.
    Conjugate z against only the previous p: p=z-(z·Ap_old)/(p_old·Ap_old)p_old.
    If the resulting r·p or p·Ap loses positivity, retry with p=z. A failed
    fallback, nonnegative fresh original-H step energy, or nonfinite state
    stops the candidate without replacing its last accepted checkpoint.
    """
    b = np.asarray(rhs, np.float64)
    if b.ndim != 1 or not np.isfinite(b).all() or maxiter < 0 or not 0 < rtol < 1:
        raise ValueError('invalid rhs or solver bounds')
    path = Path(checkpoint)
    if path.exists():
        raise FileExistsError(f'existing energy checkpoint: {path}')
    x = np.zeros_like(b)
    _atomic_array(path, x)
    bnorm = float(np.linalg.norm(b))
    report = dict(status='running', converged=False, iterations=0,
                  checkpoints=[], saved_checkpoint=str(path))
    if bnorm == 0:
        report.update(status='converged', converged=True)
        return x, report

    previous_p = previous_Ap = None
    try:
        # Fresh original-H evaluation, including the initial candidate.
        Ax = _vector(original_h_action(x), b.shape, 'original H action')
        r = b - Ax
        relative = float(np.linalg.norm(r) / bnorm)
        objective = float(.5 * np.dot(x, Ax) - np.dot(b, x))
        del Ax
        report['initial_relative_residual'] = relative
        if relative <= rtol:
            report.update(status='converged', converged=True)
            return x, report
        for iteration in range(1, maxiter + 1):
            stop_check()
            z = _vector(preconditioner(r), b.shape, 'preconditioned residual').copy()
            rz = float(np.dot(r, z))
            if not np.isfinite(rz) or rz <= 0:
                report['status'] = 'nonpositive_preconditioner_energy'
                break
            Az = _vector(original_h_action(z), b.shape, 'direction action').copy()
            pre_direction_ratio = float(np.dot(z, Az) / rz)
            conjugated = previous_p is not None
            fallback = False
            if conjugated:
                beta = -float(np.dot(z, previous_Ap) / np.dot(previous_p, previous_Ap))
                z += beta * previous_p
                Az += beta * previous_Ap
            rp = float(np.dot(r, z))
            curvature = float(np.dot(z, Az))
            if (not np.isfinite(rp) or not np.isfinite(curvature)
                    or rp <= 0 or curvature <= 0):
                if not conjugated:
                    report['status'] = 'invalid_descent_or_curvature'
                    break
                # Undo the single projection; reuse this same P(r) application.
                z -= beta * previous_p
                Az -= beta * previous_Ap
                fallback = True
                rp, curvature = float(np.dot(r, z)), float(np.dot(z, Az))
                conjugated = False
                if (not np.isfinite(rp) or not np.isfinite(curvature)
                        or rp <= 0 or curvature <= 0):
                    report['status'] = 'invalid_fallback_descent_or_curvature'
                    break
            alpha = rp / curvature
            trial = x + alpha * z
            if np.array_equal(trial, x):
                report['status'] = 'no_representable_progress'
                break
            delta = trial - x
            A_delta = _vector(original_h_action(delta), b.shape,
                              'fresh original H increment action')
            delta_objective = float(-np.dot(r, delta) + .5 * np.dot(delta, A_delta))
            # Compare the small step energy directly; subtracting two nearly
            # equal absolute objectives can falsely reject useful late steps.
            del delta, A_delta
            if not np.isfinite(delta_objective) or delta_objective >= 0:
                report['status'] = 'nondecreasing_original_objective'
                break
            trial_Ax = _vector(original_h_action(trial), b.shape,
                               'fresh original H candidate action')
            trial_r = b - trial_Ax
            trial_relative = float(np.linalg.norm(trial_r) / bnorm)
            trial_objective = float(.5 * np.dot(trial, trial_Ax) - np.dot(b, trial))
            if not np.isfinite(trial_relative) or not np.isfinite(trial_objective):
                report['status'] = 'nonfinite_original_candidate'
                break
            del trial_Ax
            x, r, objective = trial, trial_r, trial_objective
            previous_p, previous_Ap = z, Az
            _atomic_array(path, x)
            item = dict(iteration=iteration,
                        fresh_original_relative_residual=trial_relative,
                        original_objective=objective,
                        original_objective_increment=delta_objective, step=alpha,
                        directional_derivative=-rp, curvature=curvature,
                        one_direction_conjugated=conjugated,
                        fallback_to_steepest=fallback,
                        pre_direction_energy_ratio=pre_direction_ratio)
            report['checkpoints'].append(item)
            report['iterations'] = iteration
            progress(item)
            stop_check()
            if trial_relative <= rtol:
                report.update(status='converged', converged=True)
                break
        else:
            report['status'] = 'iteration_limit'
    except EnergyStop as exc:
        report['status'] = f'stopped:{exc}'
    except Exception as exc:
        report['status'] = f'failed:{type(exc).__name__}:{exc}'
    return x, report
