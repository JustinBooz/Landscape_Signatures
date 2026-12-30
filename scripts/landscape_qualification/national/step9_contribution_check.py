#!/usr/bin/env python3
"""Independent arithmetic check for the frozen Step 9 adequacy diagnostic.

Uses only the previously exposed 48-capture development panel and the saved
coefficient replay. It does not import any fitting or numerical producer code.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_contribution_20261230')
PROTOCOL = ROOT / 'protocol.json'
OUT = ROOT / 'independent' / 'check.json'
REL = 1e-8
ROUND_ULPS = 128


def close(label: str, expected: float, observed: float, scale: float = 0.0) -> float:
    if not all(math.isfinite(v) for v in (expected, observed, scale)) or scale < 0:
        raise AssertionError(json.dumps({'kind': 'nonfinite_or_invalid_scale',
                                         'label': label, 'expected': expected,
                                         'observed': observed, 'scale': scale}))
    error = abs(expected - observed)
    allowance = REL * max(abs(expected), abs(observed)) + ROUND_ULPS * np.finfo(float).eps * scale
    if error > allowance:
        raise AssertionError(json.dumps({'kind': 'numerical_mismatch', 'label': label,
                                         'expected': expected, 'observed': observed,
                                         'error': error, 'scale': scale,
                                         'allowance': allowance}))
    return error


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def file_preflight(paths: list[Path], limit: int) -> int:
    sizes = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(str(p))
        sizes.append(p.stat().st_size)
    total = sum(sizes)
    if total > limit:
        raise RuntimeError(json.dumps({'kind': 'read_budget_exceeded',
                                       'forecast_bytes': total, 'limit_bytes': limit,
                                       'file_count': len(paths)}))
    return total


def load_sources(protocol: dict) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    """Bind source receipts to fit order and average the two frozen phases."""
    development_path = Path(protocol['inputs']['development'])
    fit_path = Path(protocol['inputs']['fit'])
    development = json.loads(development_path.read_text())
    paths = [development_path, fit_path]
    for item in development['arrays']:
        paths.extend((Path(item['path']), Path(item['receipt_path'])))
    forecast = file_preflight(paths, 300_000_000)
    with np.load(fit_path, allow_pickle=False) as fit:
        keys = [str(k) for k in fit['capture_keys']]
        fit_controls = np.array(fit['landmark_controls'])
        landmark_indices = np.array(fit['landmarks'], dtype=int)
    source_phases = defaultdict(dict)
    actual_bytes = development_path.stat().st_size + fit_path.stat().st_size
    for item in development['arrays']:
        receipt_path = Path(item['receipt_path'])
        array_path = Path(item['path'])
        if sha256(receipt_path) != item['receipt_sha256']:
            raise AssertionError(f'receipt_hash_mismatch:{receipt_path}')
        receipt = json.loads(receipt_path.read_text())
        with np.load(array_path, allow_pickle=False) as source:
            dense = np.array(source['primary_unmasked_geometry_dense'], copy=True)
        if dense.shape != (1024, 3, 3) or dense.dtype != np.complex128:
            raise AssertionError(f'dense_shape_or_dtype:{array_path}:{dense.shape}:{dense.dtype}')
        if hashlib.sha256(dense.tobytes()).hexdigest() != item['array_sha256']:
            raise AssertionError(f'array_hash_mismatch:{array_path}')
        if not np.isfinite(dense).all():
            raise AssertionError(f'nonfinite_source:{array_path}')
        phase = 'p000' if '_p000' in receipt['set_id'] else 'p450' if '_p450' in receipt['set_id'] else None
        if phase is None or phase in source_phases[receipt['capture_key']]:
            raise AssertionError(f'invalid_or_duplicate_phase:{receipt_path}')
        source_phases[receipt['capture_key']][phase] = dense
        actual_bytes += receipt_path.stat().st_size + array_path.stat().st_size
    if len(keys) != 48 or set(source_phases) != set(keys):
        raise AssertionError(f'capture_order_or_population_mismatch:{len(keys)}:{len(source_phases)}')
    moments = []
    for key in keys:
        phases = source_phases[key]
        if set(phases) != {'p000', 'p450'}:
            raise AssertionError(f'missing_phase:{key}:{list(phases)}')
        moments.append((phases['p000'] + phases['p450']) / 2)
    m = np.stack(moments)
    z_complex = m[:, :, :, 0].reshape(48, 3072)
    max_imaginary = float(np.max(np.abs(z_complex.imag)))
    if max_imaginary > 1e-10 * max(1.0, float(np.max(np.abs(z_complex.real)))):
        raise AssertionError(f'nonnegligible_control_imaginary:{max_imaginary}')
    z = np.array(z_complex.real, dtype=np.float64)
    for j, idx in enumerate(landmark_indices):
        if keys[idx] != development['final_landmark_keys'][j]:
            raise AssertionError(f'fit_landmark_order:{j}:{idx}')
        close(f'old_fit_landmark_controls_{j}',
              float(np.linalg.norm(z_complex[idx] - fit_controls[j])), 0.0,
              scale=float(np.linalg.norm(z_complex[idx])))
    return keys, z, m, {'source_forecast_bytes': forecast,
                        'source_actual_bytes': actual_bytes,
                        'capture_count': len(keys),
                        'max_control_imaginary': max_imaginary,
                        'old_fit_landmark_count': len(landmark_indices)}


def target_block(m: np.ndarray, rows: np.ndarray, cols: np.ndarray, target: str) -> np.ndarray:
    """Compute a bounded row block of the exact target kernel."""
    if target == 'real_dense_K2':
        a1 = m[rows, :, :, 1].reshape(len(rows), -1)
        b1 = m[cols, :, :, 1].reshape(len(cols), -1)
        a2 = m[rows, :, :, 2].reshape(len(rows), -1)
        b2 = m[cols, :, :, 2].reshape(len(cols), -1)
        return np.abs(a1.conj() @ b1.T) ** 2 + np.abs(a2.conj() @ b2.T) ** 2
    if target == 'deterministic_content_degree2_m1_equals_m0_m2_zero':
        a = m[rows, :, :, 0].reshape(len(rows), -1).real
        b = m[cols, :, :, 0].reshape(len(cols), -1).real
        return (a @ b.T) ** 2
    raise ValueError(f'unknown_target:{target}')


def input_block(z: np.ndarray, rows: np.ndarray, cols: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0:
        raise ValueError(f'nonpositive_input_scale:{scale}')
    return (1 + z[rows] @ z[cols].T / scale) ** 2


def self_target(m: np.ndarray, rows: np.ndarray, target: str) -> np.ndarray:
    # No observation-by-observation matrix is constructed.
    return np.array([target_block(m, np.array([i]), np.array([i]), target)[0, 0]
                     for i in rows], dtype=np.float64)


def prediction_errors(m: np.ndarray, train: np.ndarray, test: np.ndarray,
                      coefficients: np.ndarray, target: str) -> np.ndarray:
    """||phi(test)-sum_j beta_j phi(train_j)||^2, streamed by eight rows."""
    if coefficients.shape != (len(test), len(train)):
        raise AssertionError(f'coefficient_shape:{target}:{coefficients.shape}')
    out = np.empty(len(test), dtype=np.float64)
    self_values = self_target(m, test, target)
    for first in range(0, len(test), 8):
        last = min(first + 8, len(test))
        part = coefficients[first:last]
        test_train = target_block(m, test[first:last], train, target)
        cross = np.sum(part * test_train, axis=1)
        quadratic = np.zeros(last - first, dtype=np.float64)
        for start in range(0, len(train), 8):
            stop = min(start + 8, len(train))
            block = target_block(m, train[start:stop], train, target)
            quadratic += np.sum(part[:, start:stop] * (block @ part.T).T, axis=1)
        out[first:last] = self_values[first:last] - 2 * cross + quadratic
    return out


def prediction_errors_many(m: np.ndarray, train: np.ndarray, test: np.ndarray,
                           coefficients: np.ndarray, target: str) -> np.ndarray:
    """Batch coefficient sets while streaming the target Gram in 8-row blocks."""
    if coefficients.ndim != 3 or coefficients.shape[1:] != (len(test), len(train)):
        raise AssertionError(f'many_coeff_shape:{target}:{coefficients.shape}')
    test_self = self_target(m, test, target)
    cross = target_block(m, test, train, target)
    out = np.broadcast_to(test_self, coefficients.shape[:2]).copy()
    out -= 2 * np.einsum('stn,tn->st', coefficients, cross)
    for first in range(0, len(train), 8):
        last = min(first + 8, len(train))
        block = target_block(m, train[first:last], train, target)
        out += np.einsum('stb,bn,stn->st',
                         coefficients[:, :, first:last], block, coefficients)
    return out


def target_operator(m: np.ndarray, train: np.ndarray, target: str) -> LinearOperator:
    n = len(train)
    def matvec(v):
        result = np.empty(n, dtype=np.float64)
        for first in range(0, n, 8):
            last = min(first + 8, n)
            result[first:last] = target_block(m, train[first:last], train, target) @ v
        return result
    return LinearOperator((n, n), matvec=matvec, dtype=np.float64)


def input_operator(z: np.ndarray, train: np.ndarray, scale: float) -> LinearOperator:
    n = len(train)
    def matvec(v):
        result = np.empty(n, dtype=np.float64)
        for first in range(0, n, 8):
            last = min(first + 8, n)
            result[first:last] = input_block(z, train[first:last], train, scale) @ v
        return result
    return LinearOperator((n, n), matvec=matvec, dtype=np.float64)


def mean_baseline(m: np.ndarray, train: np.ndarray, test: np.ndarray,
                  target: str) -> np.ndarray:
    weights = np.full((len(test), len(train)), 1 / len(train), dtype=np.float64)
    return prediction_errors(m, train, test, weights, target)


def tiny_fixture() -> dict:
    """Explicit quadratic feature fixture, separate from empirical fitting."""
    # k(u,v)=(u.v)^2 has feature map [u0², sqrt(2)u0u1, u1²].
    points = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
    phi = np.column_stack((points[:, 0]**2,
                           np.sqrt(2.) * points[:, 0] * points[:, 1],
                           points[:, 1]**2))
    gram = (points @ points.T)**2
    direct = phi @ phi.T
    max_error = float(np.max(np.abs(gram - direct)))
    close('tiny_explicit_gram', max_error, 0.0, scale=float(np.max(np.abs(gram))))
    beta = np.array([0.3, -0.1, 0.4])
    residual_direct = float(np.sum((phi[3] - beta @ phi[:3])**2))
    residual_kernel = float(gram[3, 3] - 2 * beta @ gram[:3, 3]
                            + beta @ gram[:3, :3] @ beta)
    close('tiny_prediction_error', residual_direct, residual_kernel,
          scale=float(gram[3, 3]))
    coeff = np.linalg.solve(gram[:3, :3], gram[:3, 3])
    projected = float(gram[3, 3] - gram[3, :3] @ coeff)
    explicit_projected = float(np.sum((phi[3] - coeff @ phi[:3])**2))
    close('tiny_oracle_floor', explicit_projected, projected,
          scale=float(gram[3, 3]))
    # A centered, unpenalized intercept exactly preserves the training mean.
    centered = phi[:3] - phi[:3].mean(axis=0)
    close('tiny_centered_intercept',
          float(np.linalg.norm(centered.mean(axis=0))), 0.0,
          scale=float(np.linalg.norm(phi[:3].mean(axis=0))))
    # Six generic 2D observations span the six coefficients of the inhomogeneous
    # degree-two input polynomial. A zero-penalty full-kernel predictor can
    # reconstruct the homogeneous degree-two target at an unseen point.
    train = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.],
                      [2., 1.], [1., 2.]])
    test = np.array([[1.5, -0.5]])
    kx = (1 + train @ train.T) ** 2
    k_test = (1 + test @ train.T) ** 2
    target_gram = (train @ train.T) ** 2
    target_cross = (test @ train.T).ravel() ** 2
    target_self = float((test @ test.T)[0, 0] ** 2)
    if np.linalg.matrix_rank(kx) != 6:
        raise AssertionError('tiny_polynomial_input_not_full_rank')
    beta_uncentered = np.linalg.solve(kx, k_test.ravel())
    error_uncentered = float(target_self - 2 * beta_uncentered @ target_cross
                              + beta_uncentered @ target_gram @ beta_uncentered)
    h = np.eye(6) - np.ones((6, 6)) / 6
    k_centered = h @ kx @ h
    k_test_centered = k_test.ravel() @ h - np.ones(6) @ kx @ h / 6
    beta_centered = np.ones(6) / 6 + k_test_centered @ np.linalg.pinv(k_centered)
    error_centered = float(target_self - 2 * beta_centered @ target_cross
                            + beta_centered @ target_gram @ beta_centered)
    close('tiny_polynomial_zero_penalty_uncentered', error_uncentered, 0.0,
          scale=target_self)
    close('tiny_polynomial_zero_penalty_centered', error_centered, 0.0,
          scale=target_self)
    return {'max_gram_error': max_error, 'prediction_error': residual_kernel,
            'oracle_floor': projected,
            'zero_penalty_uncentered_error': error_uncentered,
            'zero_penalty_centered_error': error_centered}


def replay(protocol: dict, keys: list[str], z: np.ndarray, moments: np.ndarray,
           source: dict, fixture: dict) -> dict:
    run_root = ROOT / 'run'
    result_path = run_root / 'result.json'
    binding_path = run_root / 'input_binding.json'
    replay_files = sorted((run_root / 'replay').glob('*.npz'))
    if len(replay_files) != 20:
        raise AssertionError(f'replay_file_count:{len(replay_files)}')
    output_forecast = file_preflight([result_path, binding_path, *replay_files], 25_000_000)
    result = json.loads(result_path.read_text())
    binding = json.loads(binding_path.read_text())
    if result['status'] != 'complete' or len(result['rows']) != 20:
        raise AssertionError('producer_not_complete_or_wrong_row_count')
    if sha256(PROTOCOL) != result['protocol_sha256'] or sha256(PROTOCOL) != binding['protocol_sha256']:
        raise AssertionError('protocol_binding_hash')
    if sha256(binding_path) != result['input_binding_sha256']:
        raise AssertionError('input_binding_hash')
    if binding['keys'] != keys or binding['moment_array_count'] != 96:
        raise AssertionError('capture_order_or_array_count')
    development = json.loads(Path(protocol['inputs']['development']).read_text())
    if binding['array_sha256'] != [v['array_sha256'] for v in development['arrays']]:
        raise AssertionError('source_array_order_or_hash_binding')
    if sha256(Path(protocol['inputs']['development'])) != binding['development_sha256']:
        raise AssertionError('development_sha256')
    if sha256(Path(protocol['inputs']['fit'])) != binding['fit_sha256']:
        raise AssertionError('fit_sha256')
    close('binding_max_control_imaginary', source['max_control_imaginary'],
          float(binding['m0_max_imaginary']), scale=float(binding['m0_max_real']))

    max_error = defaultdict(float)
    counts = defaultdict(int)
    def check(label: str, expected: float, observed: float, scale: float = 0.0):
        err = close(label, expected, observed, scale)
        kind = label.split(':', 1)[0]
        max_error[kind] = max(max_error[kind], err)
        counts[kind] += 1

    by_group = {f['heldout_group']: f for f in development['folds']}
    all_indices = set(range(48))
    fold_metrics = defaultdict(list)
    source_bytes = source['source_actual_bytes'] + output_forecast
    for row in result['rows']:
        group, target = row['group'], row['target']
        replay_path = Path(row['replay_path'])
        if replay_path not in replay_files or sha256(replay_path) != row['replay_sha256']:
            raise AssertionError(f'replay_hash_or_path:{group}:{target}')
        with np.load(replay_path, allow_pickle=False) as saved:
            data = {name: np.array(saved[name]) for name in saved.files}
        train, test = data['train'].astype(int), data['test'].astype(int)
        land, target_land = data['input_landmark'].astype(int), data['target_landmark'].astype(int)
        if (len(train) + len(test) != 48 or set(train) | set(test) != all_indices
                or set(train) & set(test) or len(land) != 24 or len(target_land) != 24
                or not set(land).issubset(set(train)) or not set(target_land).issubset(set(train))):
            raise AssertionError(f'index_partition:{group}:{target}')
        if list(train) != row['train_indices'] or list(test) != row['test_indices']:
            raise AssertionError(f'fold_order:{group}:{target}')
        if row['test_count'] != len(test) or row['train_count'] != len(train):
            raise AssertionError(f'fold_count:{group}:{target}')
        if [keys[i] for i in test] != [keys[i] for i in row['test_indices']]:
            raise AssertionError(f'capture_key_order:{group}:{target}')
        if group not in by_group or len(test) != by_group[group]['test_count']:
            raise AssertionError(f'development_fold_binding:{group}:{target}')

        scale = float(np.mean(np.sum(z[train] * z[train], axis=1)))
        k_ll = input_block(z, land, land, scale)
        whitening = data['input_whitening']
        if whitening.shape != (24, 24):
            raise AssertionError(f'whitening_shape:{group}:{target}')
        check(f'input_whitening:{group}:{target}',
              float(np.linalg.norm(whitening.T @ k_ll @ whitening - np.eye(24))),
              0.0, scale=float(np.linalg.norm(k_ll)))
        design_train = input_block(z, train, land, scale) @ whitening
        design_test = input_block(z, test, land, scale) @ whitening
        check(f'input_design_train:{group}:{target}',
              float(np.max(np.abs(design_train - data['input_train_design']))),
              0.0, scale=float(np.max(np.abs(design_train))))
        check(f'input_design_test:{group}:{target}',
              float(np.max(np.abs(design_test - data['input_test_design']))),
              0.0, scale=float(np.max(np.abs(design_test))))
        mean_design = np.mean(design_train, axis=0)
        check(f'input_design_mean:{group}:{target}',
              float(np.max(np.abs(mean_design - data['input_train_design_mean']))),
              0.0, scale=float(np.max(np.abs(mean_design))))

        target_self = self_target(moments, test, target)
        target_cross = target_block(moments, test, train, target)
        check(f'target_self:{group}:{target}',
              float(np.max(np.abs(target_self - data['target_self']))),
              0.0, scale=float(np.max(np.abs(target_self))))
        check(f'target_cross:{group}:{target}',
              float(np.max(np.abs(target_cross - data['target_to_train']))),
              0.0, scale=float(np.max(np.abs(target_self))))

        n = len(train)
        coeffs = [np.broadcast_to(np.ones(n)/n, (len(test), n)),
                  data['oracle_full_coeff']]
        labels = ['baseline', 'oracle_full']
        coeff24 = np.zeros((len(test), n), dtype=np.float64)
        location = {int(global_i): local_i for local_i, global_i in enumerate(train)}
        for j, global_i in enumerate(target_land):
            coeff24[:, location[int(global_i)]] += data['oracle24_coeff'][:, j]
        coeffs.append(coeff24)
        labels.append('oracle24')
        for arm in ('24_uncentered', '24_centered', 'full_centered'):
            for pidx, penalty in enumerate(protocol['penalties']):
                coeffs.append(data[f'pred_{arm}_coeff'][pidx])
                labels.append(f'{arm}:{penalty}')
        calculated = prediction_errors_many(moments, train, test,
                                            np.stack(coeffs), target)
        by_label = dict(zip(labels, calculated, strict=True))
        for label, saved_values in (('baseline', data['baseline']),
                                    ('oracle_full', data['oracle_floor_full']),
                                    ('oracle24', data['oracle_floor24'])):
            for j, (expected, observed) in enumerate(zip(by_label[label], saved_values, strict=True)):
                check(f'per_row_error:{group}:{target}:{label}:{j}',
                      float(expected), float(observed), scale=float(target_self[j]))
                if observed < -1e-8 * max(1.0, float(target_self[j])):
                    raise AssertionError(f'substantive_negative_error:{group}:{target}:{label}:{j}')
        for arm in ('24_uncentered', '24_centered', 'full_centered'):
            for pidx, penalty in enumerate(protocol['penalties']):
                observed = data[f'err_{arm}'][pidx]
                for j, (expected, saved_value) in enumerate(zip(by_label[f'{arm}:{penalty}'],
                                                                observed, strict=True)):
                    check(f'per_row_error:{group}:{target}:{arm}:{penalty}:{j}',
                          float(expected), float(saved_value), scale=float(target_self[j]))
                    if saved_value < -1e-8 * max(1.0, float(target_self[j])):
                        raise AssertionError(f'substantive_negative_error:{group}:{target}:{arm}:{j}')

        # Oracle projection must be orthogonal to its chosen target span.
        for j in range(len(test)):
            rhs24 = target_block(moments, target_land, test[j:j+1], target).ravel()
            gram24 = target_block(moments, target_land, target_land, target)
            residual24 = gram24 @ data['oracle24_coeff'][j] - rhs24
            check(f'oracle_orthogonality24:{group}:{target}:{j}',
                  float(np.linalg.norm(residual24)), 0.0,
                  scale=float(np.linalg.norm(rhs24)))
            rhs_full = target_cross[j]
            residual_full = target_operator(moments, train, target).matvec(
                data['oracle_full_coeff'][j]) - rhs_full
            tolerance = 1e-11 * float(np.linalg.norm(rhs_full)) + 1e-13
            if np.linalg.norm(residual_full) > 10 * tolerance:
                raise AssertionError(f'oracle_full_residual:{group}:{target}:{j}:'
                                     f'{np.linalg.norm(residual_full)}:{tolerance}')
            counts['oracle_full_residual'] += 1

        # Full-output landmark-input normal equations, including centering.
        f_centered = design_train - mean_design
        for pidx, penalty in enumerate(protocol['penalties']):
            for arm, design in (('uncentered', design_train),
                                ('centered', f_centered)):
                weight = data[f'input_weights_{arm}'][pidx]
                lhs = (design.T @ design / n + penalty * np.eye(24)) @ weight
                rhs = design.T / n
                if arm == 'centered':
                    rhs = design.T @ (np.eye(n) - np.ones((n, n))/n) / n
                check(f'landmark_normal_equation:{group}:{target}:{arm}:{penalty}',
                      float(np.max(np.abs(lhs-rhs))), 0.0,
                      scale=float(np.max(np.abs(rhs))))
                predicted = ((design_test if arm == 'uncentered' else design_test-mean_design)
                             @ weight)
                if arm == 'centered':
                    predicted += np.ones((len(test), n))/n
                saved_coeff = data[f'pred_24_{arm}_coeff'][pidx]
                check(f'landmark_prediction_operator:{group}:{target}:{arm}:{penalty}',
                      float(np.max(np.abs(predicted-saved_coeff))), 0.0,
                      scale=float(np.max(np.abs(predicted))))

            # Matrix-free centered full-input normal equation; no N×N array.
            op = input_operator(z, train, scale)
            ones = np.ones(n)/n
            col_mean = op.matvec(ones)
            for j in range(len(test)):
                beta = data['pred_full_centered_coeff'][pidx, j]
                deviation = beta - ones
                cross_input = input_block(z, test[j:j+1], train, scale).ravel()
                rhs = cross_input - col_mean
                rhs -= np.mean(rhs)
                left = op.matvec(deviation)
                left -= np.mean(left)
                left += n * penalty * deviation
                resid = np.linalg.norm(left-rhs)
                allowed = 10 * (1e-11 * np.linalg.norm(rhs) + 1e-13)
                if resid > allowed:
                    raise AssertionError(f'full_input_normal_equation:{group}:{target}:'
                                         f'{penalty}:{j}:{resid}:{allowed}')
                counts['full_input_normal_equation'] += 1

        baseline_mean = float(np.mean(by_label['baseline']))
        floor24_mean = float(np.mean(by_label['oracle24']))
        floor_full_mean = float(np.mean(by_label['oracle_full']))
        for name, value in (('mean_baseline', baseline_mean),
                            ('oracle_floor24', floor24_mean),
                            ('oracle_floor_fulltrain', floor_full_mean)):
            check(f'fold_mean:{group}:{target}:{name}', value,
                  float(row[name]), scale=float(np.mean(target_self)))
            fold_metrics[(target, name)].append(value)
        if floor_full_mean > floor24_mean + 1e-8 * max(1.0, baseline_mean):
            raise AssertionError(f'oracle_nesting:{group}:{target}')
        old = by_group[group]
        for pidx, penalty in enumerate(protocol['penalties']):
            pkey = str(penalty)
            for arm, result_arm, label in (
                    ('24_uncentered', '24input_fulltrainingoutput_uncentered', '24_uncentered'),
                    ('24_centered', '24input_fulltrainingoutput_centered_unpenalizedmean', '24_centered'),
                    ('full_centered', 'fullkernel_fulltrainingoutput_centered_unpenalizedmean', 'full_centered')):
                value = float(np.mean(by_label[f'{label}:{penalty}']))
                report = row['arms'][result_arm][pkey]
                check(f'fold_arm_error:{group}:{target}:{result_arm}:{pkey}',
                      value, float(report['error']), scale=float(np.mean(target_self)))
                check(f'fold_arm_ratio:{group}:{target}:{result_arm}:{pkey}',
                      value/baseline_mean, float(report['error_divided_by_mean_baseline']),
                      scale=abs(value/baseline_mean))
                check(f'fold_arm_excess:{group}:{target}:{result_arm}:{pkey}',
                      value-floor_full_mean,
                      float(report['prediction_error_minus_corresponding_floor']),
                      scale=max(abs(value), abs(floor_full_mean)))
                if baseline_mean > floor_full_mean:
                    headroom = (baseline_mean-value)/(baseline_mean-floor_full_mean)
                    check(f'fold_arm_headroom:{group}:{target}:{result_arm}:{pkey}',
                          headroom, float(report['fraction_of_oracle_headroom_closed']),
                          scale=abs(headroom))
                fold_metrics[(target, result_arm, pkey, 'error')].append(value)
                for derived in ('error_divided_by_mean_baseline',
                                'prediction_error_minus_corresponding_floor',
                                'fraction_of_oracle_headroom_closed'):
                    fold_metrics[(target, result_arm, pkey, derived)].append(float(report[derived]))
                if floor_full_mean > value + 1e-8 * max(1.0, baseline_mean):
                    raise AssertionError(f'full_oracle_above_prediction:{group}:{target}:{result_arm}:{pkey}')
            old_error = (old['candidates'][pkey]['error'] if target == 'real_dense_K2'
                         else old['synthetic_degree2']['candidates'][pkey]['error'])
            old_report = row['legacy24input24output_uncentered'][pkey]
            check(f'legacy_frozen_error:{group}:{target}:{pkey}',
                  float(old_error), float(old_report['error']), scale=float(old_error))
            if floor24_mean > old_error + 1e-8 * max(1.0, baseline_mean):
                raise AssertionError(f'landmark_oracle_above_legacy:{group}:{target}:{pkey}')
            fold_metrics[(target, 'legacy24input24output_uncentered', pkey, 'error')].append(float(old_error))
            for derived in ('error_divided_by_mean_baseline',
                            'prediction_error_minus_corresponding_floor',
                            'fraction_of_oracle_headroom_closed'):
                fold_metrics[(target, 'legacy24input24output_uncentered', pkey, derived)].append(
                    float(old_report[derived]))

    ratio_of_aggregate_means = {}
    for target, report in result['summary'].items():
        if report['groups'] != 10:
            raise AssertionError(f'summary_group_count:{target}')
        for name in ('mean_baseline', 'oracle_floor24', 'oracle_floor_fulltrain'):
            values = fold_metrics[(target, name)]
            if len(values) != 10:
                raise AssertionError(f'summary_missing_folds:{target}:{name}')
            check(f'aggregate:{target}:{name}', math.fsum(values)/10,
                  float(report[name]), scale=math.fsum(abs(v) for v in values)/10)
        for arm, by_penalty in report['arms'].items():
            for pkey, metrics in by_penalty.items():
                for metric, saved in metrics.items():
                    values = fold_metrics[(target, arm, pkey, metric)]
                    if len(values) != 10:
                        raise AssertionError(f'aggregate_missing_folds:{target}:{arm}:{pkey}:{metric}')
                    check(f'aggregate:{target}:{arm}:{pkey}:{metric}',
                          math.fsum(values)/10, float(saved),
                          scale=math.fsum(abs(v) for v in values)/10)

        base = math.fsum(fold_metrics[(target, 'mean_baseline')]) / 10
        floor24 = math.fsum(fold_metrics[(target, 'oracle_floor24')]) / 10
        floorfull = math.fsum(fold_metrics[(target, 'oracle_floor_fulltrain')]) / 10
        ratio_of_aggregate_means[target] = {
            'oracle_floor24_divided_by_baseline': floor24/base,
            'oracle_floor_fulltrain_divided_by_baseline': floorfull/base,
            'arms': {}}
        for arm, by_penalty in report['arms'].items():
            for pkey in by_penalty:
                error = math.fsum(fold_metrics[(target, arm, pkey, 'error')])/10
                floor = floor24 if arm == 'legacy24input24output_uncentered' else floorfull
                ratio_of_aggregate_means[target]['arms'].setdefault(arm, {})[pkey] = {
                    'error_divided_by_baseline': error/base,
                    'fraction_of_aggregate_oracle_headroom_closed':
                        (base-error)/(base-floor) if base > floor else None}

    return {'status': 'pass', 'schema': 'step9_contribution_independent_check/1',
            'source': source, 'tiny_fixture': fixture,
            'producer_output_forecast_bytes': output_forecast,
            'total_source_and_output_bytes': source_bytes,
            'check_counts': dict(counts), 'max_absolute_errors': dict(max_error),
            'ratio_of_aggregate_means': ratio_of_aggregate_means,
            'limitations': ['Numerical replay and operator equations only; prediction adequacy and '
                            'content independence are separate scientific judgments.',
                            'Only the previously exposed 48-capture development panel was read.']}


def main() -> None:
    started = time.monotonic()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        if file_preflight([PROTOCOL], 250_000) > 250_000:
            raise AssertionError('protocol_size')
        protocol = json.loads(PROTOCOL.read_text())
        fixture = tiny_fixture()
        keys, z, moments, source = load_sources(protocol)
        result = replay(protocol, keys, z, moments, source, fixture)
    except Exception as exc:
        result = {'status': 'fail', 'schema': 'step9_contribution_independent_check/1',
                  'error': str(exc), 'traceback': traceback.format_exc(limit=8)}
    result['elapsed_seconds'] = time.monotonic() - started
    temp = OUT.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    os.replace(temp, OUT)
    print(json.dumps(result, sort_keys=True))
    if result['status'] == 'fail':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
