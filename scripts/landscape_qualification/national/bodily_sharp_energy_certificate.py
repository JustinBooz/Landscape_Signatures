"""Sharpened, outcome-blind mixed-error certificate for the stored H operator.

This is a prospective companion to bodily_mixed_certificate.py. It does not
change that historical gate. For B=S+kappa**2 M and g=sqrt(lambda), the exact
mixed residuals are r1=b-Rx-gBt and r2=gBx-Mt. With a stored approximate
z≈B^-1 r1, the original H-energy error is bounded by

 (||z||_M + ||r1-Bz||_(M^-1)/kappa**2)/g + ||r2||_(M^-1).

The caller must supply independent componentwise evaluation-error bounds,
stored-mass witnesses M>=diag(d_lower)/3 and nonnegative symmetric M with
row sums <=mass_row_sum_upper, a proven H-coercivity fraction, and a lower bound on
the approximate field's H-energy. No error is silently assumed zero.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np


_U = 2.0**-53
_TILE = 500_000
_WITNESSES = ('mass_lower', 'mass_row_upper', 'mass_nonnegative_symmetric',
              'stiffness_psd', 'r1_evaluation_error',
              'r2_evaluation_error', 'Bz_evaluation_error',
              'approximate_H_energy_lower')


def _up(x):
    return np.nextafter(x, np.inf)


def _down(x):
    return np.nextafter(x, -np.inf)


def _gamma(n: int) -> float:
    t = n*_U
    if t >= .5:
        raise ValueError('vector too large for conservative binary64 reduction')
    return float(_up(t/(1-t)))


def _sqrt_sum_upper(terms, n: int) -> float:
    total = 0.0
    for chunk in terms:
        value = float(np.sum(chunk, dtype=np.float64))
        total = float(_up(total + _up(value)))
    if math.isinf(total):
        return math.inf
    corrected = float(_up(total / float(_down(1-_gamma(n)))))
    return float(_up(math.sqrt(corrected)))


def _inverse_mass_norm_upper(v, error, d):
    n = len(v)
    def terms():
        for lo in range(0, n, _TILE):
            hi = min(n, lo+_TILE)
            mag = _up(np.abs(v[lo:hi]) + error[lo:hi])
            yield _up(_up(3.0 * _up(mag*mag)) / d[lo:hi])
    return _sqrt_sum_upper(terms(), n)


def _defect_inverse_mass_norm_upper(r1, bz, e1, eb, d):
    n = len(r1)
    def terms():
        for lo in range(0, n, _TILE):
            hi = min(n, lo+_TILE)
            difference = r1[lo:hi] - bz[lo:hi]
            if not np.isfinite(difference).all():
                raise ValueError('nonfinite evaluated r1-Bz difference')
            # Enclose exact subtraction of two represented binary64 inputs.
            magnitude = np.maximum(np.abs(_down(difference)),
                                   np.abs(_up(difference)))
            magnitude = _up(_up(magnitude + e1[lo:hi]) + eb[lo:hi])
            yield _up(_up(3.0 * _up(magnitude*magnitude)) / d[lo:hi])
    return _sqrt_sum_upper(terms(), n)


def _mass_norm_upper(z, row_sum_upper):
    n = len(z)
    def terms():
        for lo in range(0, n, _TILE):
            hi = min(n, lo+_TILE)
            magnitude = np.abs(z[lo:hi])
            yield _up(row_sum_upper[lo:hi] * _up(magnitude*magnitude))
    return _sqrt_sum_upper(terms(), n)


def certify_sharpened_energy(
    r1_evaluated: np.ndarray, r2_evaluated: np.ndarray,
    z_stored: np.ndarray, Bz_evaluated: np.ndarray,
    r1_error_upper: np.ndarray, r2_error_upper: np.ndarray,
    Bz_error_upper: np.ndarray, d_lower: np.ndarray,
    mass_row_sum_upper: np.ndarray, *, lam: float, kappa: float,
    approximate_H_energy_lower: float, coercivity_fraction: float = 1.0,
    coefficient_witness: Mapping[str, str],
) -> dict:
    """Return absolute and relative bounds on the exact stored-model error.

    All vectors must be binary64. Error bounds concern the exact residual and
    Bz of the represented coefficients/vectors, not iteration error of z.
    `approximate_H_energy_lower` is a separately proved lower bound for
    ||x_hat||_H; subtracting the error upper bounds ||x_star||_H from below.
    """
    if any(not coefficient_witness.get(key) for key in _WITNESSES):
        raise ValueError(f'nonempty independent witnesses required: {_WITNESSES}')
    if coercivity_fraction == 1.0:
        if not coefficient_witness.get('observation_psd'):
            raise ValueError('alpha=1 requires an observation-PSD witness')
    elif not coefficient_witness.get('H_coercivity'):
        raise ValueError('alpha<1 requires a stored-H coercivity witness')
    arrays = tuple(np.asarray(a) for a in (
        r1_evaluated, r2_evaluated, z_stored, Bz_evaluated,
        r1_error_upper, r2_error_upper, Bz_error_upper,
        d_lower, mass_row_sum_upper))
    n = arrays[0].size
    if n == 0 or arrays[0].ndim != 1 or any(a.shape != (n,) or
            a.dtype != np.float64 or not np.isfinite(a).all() for a in arrays):
        raise ValueError('equal-length finite float64 one-dimensional vectors required')
    r1, r2, z, bz, e1, e2, eb, d, rows = arrays
    if any(np.any(a < 0) for a in (e1, e2, eb)):
        raise ValueError('evaluation-error bounds must be nonnegative')
    if np.any(d <= 0) or np.any(rows <= 0):
        raise ValueError('positive mass lower and row-sum upper bounds required')
    lam, kappa, approx, alpha = (float(lam), float(kappa),
                                float(approximate_H_energy_lower),
                                float(coercivity_fraction))
    if (not all(map(math.isfinite, (lam, kappa, approx, alpha))) or
            min(lam, kappa, approx, alpha) <= 0 or alpha > 1):
        raise ValueError('positive finite lambda, kappa, H-energy lower bound and alpha in (0,1] required')
    g_lower = float(_down(math.sqrt(lam)))
    k2_lower = float(_down(kappa*kappa))
    if min(g_lower, k2_lower) <= 0:
        raise ValueError('coefficient lower bound underflow')
    z_mass = _mass_norm_upper(z, rows)
    defect = _defect_inverse_mass_norm_upper(r1, bz, e1, eb, d)
    second = _inverse_mass_norm_upper(r2, e2, d)
    first = float(_up(_up(z_mass + _up(defect/k2_lower))/g_lower))
    alpha_sqrt_lower = float(_down(math.sqrt(alpha)))
    if alpha_sqrt_lower <= 0:
        raise ValueError('coercivity square-root lower bound underflow')
    energy = float(_up(_up(first + second)/alpha_sqrt_lower))
    if not math.isfinite(energy):
        raise ValueError('nonfinite absolute energy bound')
    normalizer = float(_down(approx - energy))
    if normalizer <= 0:
        raise ValueError('unproved positive true-model H-energy normalizer')
    relative = float(_up(energy/normalizer))
    return {'schema':'bodily_sharpened_energy_certificate/1',
            'absolute_H_energy_error_upper':energy,
            'relative_H_energy_error_upper':relative,
            'z_M_norm_upper':z_mass,
            'r1_minus_Bz_M_inverse_upper':defect,
            'r2_M_inverse_upper':second,
            'g_lower':g_lower,'kappa_squared_lower':k2_lower,
            'coercivity_fraction':alpha,
            'coercivity_sqrt_lower':alpha_sqrt_lower,
            'approximate_H_energy_lower':approx,
            'true_H_energy_normalizer_lower':normalizer,
            'coefficient_witness':dict(coefficient_witness),
            'acceptance_threshold':None}
