#!/usr/bin/env python3
"""Development-only dense K2 predictor for the exposed Step 9 48 captures.

Conservative CV groups are fixed from recorded metadata before outcomes.
No evaluation-panel input is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from step9_augmentation_visual import location, moment_path


INDEX = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_augmentation_20261230/run/input_index.json')
MATRIX = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_A_20261230/panorama_matrix/matrix.json')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/conditional_development')
PENALTIES = (1e-4, 1e-2, 1.0)
SEED = 20261230
MAX_LANDMARKS = 24
REL_EIG_TOL = 1e-10
ABS_EIG_TOL = 1e-14


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def k2(a: np.ndarray, b: np.ndarray) -> float:
    """Full dense horizontal degree-2 RKHS, including every vertical order."""
    c1 = np.vdot(a[:, :, 1].ravel(), b[:, :, 1].ravel())
    c2 = np.vdot(a[:, :, 2].ravel(), b[:, :, 2].ravel())
    return float(abs(c1)**2 + abs(c2)**2)


def control_kernel(a: np.ndarray, b: np.ndarray, scale: float) -> float:
    return float((1.0 + np.vdot(a, b).real / scale)**2)


def psd_basis(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    gram = (gram + gram.T) * 0.5
    values, vectors = np.linalg.eigh(gram)
    largest = max(0.0, float(values[-1]))
    tol = max(ABS_EIG_TOL, REL_EIG_TOL * largest)
    if values[0] < -10 * tol:
        raise ValueError(f'Gram is not PSD: minimum eigenvalue {values[0]}')
    keep = values > tol
    if not np.any(keep):
        raise ValueError('No stable landmark Gram directions')
    return vectors[:, keep] / np.sqrt(values[keep]), values[keep], {
        'rank': int(keep.sum()), 'size': len(values),
        'minimum_eigenvalue': float(values[0]), 'maximum_eigenvalue': largest,
        'threshold': tol, 'discarded': int((~keep).sum())}


def landmark_indices(train: np.ndarray, keys: list[str]) -> np.ndarray:
    """Training-only seeded permutation of lexically ordered capture identities."""
    ordered = np.array(sorted(map(int, train), key=lambda i: keys[i]), dtype=int)
    return np.random.default_rng(SEED).permutation(ordered)[:MAX_LANDMARKS]


def fit_model(moments: np.ndarray, controls: np.ndarray, keys: list[str],
              train: np.ndarray, penalty: float) -> dict:
    land = landmark_indices(train, keys)
    z_train = controls[train]
    scale = float(np.mean(np.sum(abs(z_train)**2, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Nonpositive training-only control scale')
    x_ll = np.array([[control_kernel(controls[i], controls[j], scale)
                      for j in land] for i in land])
    y_ll = np.array([[k2(moments[i], moments[j]) for j in land] for i in land])
    x_inv_sqrt, _, x_rank = psd_basis(x_ll)
    y_inv_sqrt, _, y_rank = psd_basis(y_ll)
    x_tl = np.array([[control_kernel(controls[i], controls[j], scale)
                      for j in land] for i in train])
    y_tl = np.array([[k2(moments[i], moments[j]) for j in land] for i in train])
    design = x_tl @ x_inv_sqrt
    target = y_tl @ y_inv_sqrt
    n = len(train)
    lhs = design.T @ design / n + penalty * np.eye(design.shape[1])
    weights = np.linalg.solve(lhs, design.T @ target / n)
    return {'landmarks': land, 'landmark_controls': controls[land], 'scale': scale, 'x_inv_sqrt': x_inv_sqrt,
            'y_inv_sqrt': y_inv_sqrt, 'weights': weights, 'y_ll': y_ll,
            'x_rank': x_rank, 'y_rank': y_rank, 'penalty': penalty}


def coefficients(model: dict, controls: np.ndarray) -> np.ndarray:
    x = np.array([[control_kernel(z, zl, model['scale']) for zl in model['landmark_controls']]
                  for z in controls])
    return x @ model['x_inv_sqrt'] @ model['weights'] @ model['y_inv_sqrt'].T


def residual_cross(model: dict, moments: np.ndarray, controls: np.ndarray,
                   i: int, j: int, beta: np.ndarray | None = None) -> float:
    """Full target inner product, with only prediction represented by landmarks."""
    if beta is None:
        beta = coefficients(model, controls)
    land = model['landmarks']
    il = np.array([k2(moments[i], moments[k]) for k in land])
    lj = np.array([k2(moments[k], moments[j]) for k in land])
    return float(k2(moments[i], moments[j]) - il @ beta[j] - beta[i] @ lj
                 + beta[i] @ model['y_ll'] @ beta[j])


def prediction_errors(model: dict, moments: np.ndarray, controls: np.ndarray,
                      test: np.ndarray) -> np.ndarray:
    beta = coefficients(model, controls[test])
    land = model['landmarks']
    errors = np.empty(len(test))
    for row, i in enumerate(test):
        cross = np.array([k2(moments[i], moments[j]) for j in land])
        errors[row] = k2(moments[i], moments[i]) - 2 * cross @ beta[row] + beta[row] @ model['y_ll'] @ beta[row]
    return errors


def mean_errors(moments: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    # Mean target feature is the full training mean, not a landmark projection.
    n = len(train)
    mean_self = sum(k2(moments[i], moments[j]) for i in train for j in train) / (n*n)
    return np.array([k2(moments[i], moments[i]) -
                     2*sum(k2(moments[i], moments[j]) for j in train)/n + mean_self
                     for i in test])


def read_bindings() -> tuple[list[str], list[str], dict]:
    if INDEX.stat().st_size > 2_000_000 or MATRIX.stat().st_size > 2_000_000:
        raise ValueError('Named metadata exceeds predeclared 2 MB per-file read limit')
    index = json.loads(INDEX.read_text())
    manifest_path = Path(index['manifest_path'])
    if manifest_path.stat().st_size > 2_000_000:
        raise ValueError('Old input manifest exceeds predeclared 2 MB read limit')
    if sha256(manifest_path) != index['manifest_sha256']:
        raise ValueError('Old input manifest hash mismatch')
    manifest = json.loads(manifest_path.read_text())
    quartets = manifest['first_12_quartets_lexical']
    if len(quartets) != 12 or any(q['matched_width'] < 1024 for q in quartets):
        raise ValueError('Development quartet count/source-resolution mismatch')
    keys = [key for quartet in quartets for key in quartet['keys']]
    if len(keys) != 48 or len(set(keys)) != 48 or any(not k.startswith('google:') for k in keys):
        raise ValueError('Expected 48 unique Google captures')
    # Conservative new development CV partition, fixed from metadata before
    # outcomes: each quartet, recorded place component, and actual 5 km cell
    # induce dependency edges. These are not recovered historic group labels.
    matrix = json.loads(MATRIX.read_text())
    capture_component = {k: row['component_id'] for row in matrix['dependence_components']
                         for k in row['capture_keys']}
    capture_cell = {row['key']: f"{math.floor(row['E']/5000)}:{math.floor(row['N']/5000)}"
                    for row in matrix['captures']}
    if any(k not in capture_component or k not in capture_cell for k in keys):
        raise ValueError('A development capture lacks recorded component or actual 5 km cell')
    parent = list(range(48))
    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i: int, j: int) -> None:
        parent[root(i)] = root(j)
    for q in range(12):
        for c in range(1, 4):
            union(q*4, q*4+c)
    for field in (capture_component, capture_cell):
        first = {}
        for i, key in enumerate(keys):
            value = field[key]
            if value in first:
                union(i, first[value])
            else:
                first[value] = i
    components = sorted({root(i) for i in range(48)})
    labels = {component: f'D{j:02d}' for j, component in enumerate(components)}
    groups = [labels[root(i)] for i in range(48)]
    if len(components) < 2:
        raise ValueError('Development metadata gives fewer than two dependency groups')
    return keys, groups, {'input_index': {'path': str(INDEX), 'sha256': sha256(INDEX)},
                          'manifest': {'path': str(manifest_path), 'sha256': sha256(manifest_path)},
                          'matrix': {'path': str(MATRIX), 'sha256': sha256(MATRIX)},
                          'groups': {'source': 'metadata-frozen union of quartet membership, '
                                     'recorded place dependence component, and actual 5 km cell',
                                     'group_count': len(components),
                                     'capture_to_dependency_group': dict(zip(keys, groups))}}


def preflight() -> dict:
    files = []
    for q in range(12):
        for c in range(4):
            for phase in (0, 450):
                p = moment_path(q, 1024, phase, c)
                r = location(q, 1024, phase, c) / 'receipt.json'
                for f in (p, r):
                    if not f.is_file():
                        raise FileNotFoundError(f)
                    files.append(f)
    return {'files': len(files), 'input_bytes': sum(p.stat().st_size for p in files),
            'maximum_file_bytes': max(p.stat().st_size for p in files)}


def load_moments(keys: list[str]) -> tuple[np.ndarray, list[dict]]:
    out = []
    bindings = []
    for q in range(12):
        for c in range(4):
            phase_arrays = []
            for phase in (0, 450):
                p = moment_path(q, 1024, phase, c)
                r = location(q, 1024, phase, c) / 'receipt.json'
                receipt = json.loads(r.read_text())
                if receipt['status'] != 'complete' or receipt['capture_key'] != keys[q*4+c]:
                    raise ValueError(f'Receipt mismatch: {r}')
                with np.load(p, allow_pickle=False) as z:
                    a = np.asarray(z['primary_unmasked_geometry_dense'], dtype=np.complex128)
                if a.shape != (1024, 3, 3) or not np.isfinite(a).all():
                    raise ValueError(f'Unexpected primary dense moments: {p} {a.shape}')
                phase_arrays.append(a)
                bindings.append({'path': str(p), 'bytes': p.stat().st_size,
                                 'array_sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                                 'receipt_path': str(r), 'receipt_sha256': sha256(r)})
            out.append((phase_arrays[0] + phase_arrays[1]) * 0.5)
    return np.stack(out), bindings


def run() -> None:
    if (OUT/'development.json').exists() and (OUT/'fit.npz').exists():
        print(f'Existing frozen development fit: {OUT}')
        return
    if (OUT/'development.json').exists() or (OUT/'fit.npz').exists():
        raise RuntimeError('Partial development fit; inspect before any retry')
    start = time.monotonic()
    keys, groups, sources = read_bindings()
    inventory = preflight()
    if inventory['input_bytes'] > 4 * 1024**3:
        raise ValueError('Named file reads exceed coordinator forecast')
    moments, arrays = load_moments(keys)
    controls = moments[:, :, :, 0].reshape(48, -1)
    if not np.isfinite(controls).all():
        raise ValueError('Nonfinite controls')
    # Degree-matched known-content control: synthetic K2 is |<m0,m0'>|^2.
    # The polynomial input kernel contains this degree, but finite landmarks
    # and regularization need not reproduce its full high-dimensional feature.
    synthetic = np.zeros_like(moments)
    synthetic[:, :, :, 1] = moments[:, :, :, 0]
    group_ids = sorted(set(groups))
    cv = []
    for group in group_ids:
        test = np.array([i for i, g in enumerate(groups) if g == group], dtype=int)
        train = np.array([i for i, g in enumerate(groups) if g != group], dtype=int)
        baseline = mean_errors(moments, train, test)
        row = {'heldout_group': group, 'train_count': len(train), 'test_count': len(test),
               'mean_predictor_error': float(np.mean(baseline)), 'candidates': {}}
        synth_baseline = mean_errors(synthetic, train, test)
        row['synthetic_degree2'] = {'mean_predictor_error': float(np.mean(synth_baseline)),
                                    'candidates': {}}
        for penalty in PENALTIES:
            model = fit_model(moments, controls, keys, train, penalty)
            error = prediction_errors(model, moments, controls, test)
            row['candidates'][str(penalty)] = {
                'error': float(np.mean(error)), 'landmark_keys': [keys[i] for i in model['landmarks']],
                'control_scale': model['scale'], 'input_rank': model['x_rank'],
                'target_rank': model['y_rank']}
            synth_model = fit_model(synthetic, controls, keys, train, penalty)
            synth_error = prediction_errors(synth_model, synthetic, controls, test)
            row['synthetic_degree2']['candidates'][str(penalty)] = {
                'error': float(np.mean(synth_error)),
                'input_rank': synth_model['x_rank'], 'target_rank': synth_model['y_rank']}
        cv.append(row)
    candidates = {str(p): float(np.mean([row['candidates'][str(p)]['error'] for row in cv]))
                  for p in PENALTIES}
    synthetic_candidates = {
        str(p): float(np.mean([row['synthetic_degree2']['candidates'][str(p)]['error'] for row in cv]))
        for p in PENALTIES}
    chosen = min(PENALTIES, key=lambda p: (candidates[str(p)], p))
    final = fit_model(moments, controls, keys, np.arange(48), chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp_fit = OUT / 'fit.tmp.npz'
    np.savez_compressed(tmp_fit, landmarks=final['landmarks'], scale=final['scale'],
                        landmark_controls=final['landmark_controls'],
                        x_inv_sqrt=final['x_inv_sqrt'], y_inv_sqrt=final['y_inv_sqrt'],
                        weights=final['weights'], target_landmark_gram=final['y_ll'],
                        penalty=chosen, capture_keys=np.array(keys), dependency_groups=np.array(groups))
    os.replace(tmp_fit, OUT/'fit.npz')
    atomic_json(OUT/'development.json', {
        'schema': 'step9_repeat_conditional_development/1', 'status': 'frozen_development_fit',
        'population': '48 EXPOSED Google captures; no confirmation evaluation',
        'measurement': '1024 primary unmasked dense positioned mean of phases 0 and 45',
        'controls': 'all 1024*3 m=0 coefficients; provider Google and matched resolution constant; camera hardware, leveling and campaign unavailable',
        'control_kernel': '(1 + dot(z,zprime)/mean_training_selfnorm)^2',
        'target_kernel': 'dense K2 = |inner(m1,m1prime)|^2 + |inner(m2,m2prime)|^2',
        'fit_objective': 'mean squared full target RKHS error plus penalty times squared whitened input-RKHS coefficient norm',
        'selection': 'minimum equal-dependency-group mean full implicit heldout squared prediction error; tie: smaller penalty',
        'penalties': list(PENALTIES), 'seed': SEED, 'maximum_landmarks': MAX_LANDMARKS,
        'eig_relative_tolerance': REL_EIG_TOL, 'eig_absolute_tolerance': ABS_EIG_TOL,
        'inventory': inventory, 'sources': sources, 'arrays': arrays, 'folds': cv,
        'candidate_equal_group_errors': candidates,
        'mean_predictor_equal_group_error': float(np.mean([row['mean_predictor_error'] for row in cv])),
        'synthetic_degree2': {
            'definition': 'm1=m0 and m2=0 for each capture; target K2 equals squared m0 inner product',
            'candidate_equal_group_errors': synthetic_candidates,
            'mean_predictor_equal_group_error': float(np.mean([
                row['synthetic_degree2']['mean_predictor_error'] for row in cv])),
            'chosen_real_target_penalty_error': synthetic_candidates[str(chosen)],
            'interpretation': 'Finite-landmark regularized degree-matched diagnostic; nonzero residual is allowed.'},
        'chosen_penalty': chosen, 'final_landmark_keys': [keys[i] for i in final['landmarks']],
        'final_control_scale': final['scale'], 'final_input_rank': final['x_rank'],
        'final_target_rank': final['y_rank'], 'fit_sha256': sha256(OUT/'fit.npz'),
        'elapsed_seconds': time.monotonic()-start,
        'limitations': ['Exposed development only; no independent evaluation result.',
                        'Prediction adequacy does not establish content independence.',
                        'All captures Google at matched 1024 resolution; absent camera and campaign controls unresolved.']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.parse_args()
    run()
