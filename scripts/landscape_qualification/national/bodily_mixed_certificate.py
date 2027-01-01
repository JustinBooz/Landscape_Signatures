"""Conservative mixed-residual energy certificate for the stored original operator.

The caller must prove M >= diag(d_lower)/3 > 0, S >= 0, R >= 0 for the
*stored* coefficients and provide componentwise bounds on residual evaluation
error (including sqrt(lambda) rounding). This evaluator never treats a bare
float64 residual as exact. Zero-mass isolates therefore fail explicitly.

For K=[R,gB;gB,-M], B=S+kappa**2 M and g=sqrt(lambda), with
r1=b-Rx-gBt and r2=gBx-Mt, the energy error obeys
  ||x-x*||_H <= ||r1||_{M^-1}/(g*kappa**2) + ||r2||_{M^-1}.
Both M^-1 norms are bounded by sqrt(3 sum_i r_i**2/d_lower_i).
No acceptance threshold is chosen here; the original Euclidean gate remains.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np


_U = 2.0**-53
_REQUIRED = ('mass_bound', 'stiffness_psd', 'observation_psd', 'residual_error')


def _positive_float(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return result


def _up(value):
    return np.nextafter(value, np.inf)


def _mass_inverse_norm_upper(residual: np.ndarray, error: np.ndarray,
                             d_lower: np.ndarray) -> float:
    """One-sided IEEE bound, assuming each input error/d is itself conservative.

    Every component operation rounds upward. The final reduction uses the
    standard gamma_(n-1) bound for n-1 nonnegative binary64 additions.
    Overflow returns infinity, which is valid but uninformative.
    """
    n = residual.size
    gamma = _up((n-1)*_U / (1-(n-1)*_U))
    if not math.isfinite(float(gamma)) or gamma >= 1:
        raise ValueError('vector too large for this reduction error bound')
    magnitude = _up(np.abs(residual) + error)
    square = _up(magnitude * magnitude)
    terms = _up(square / d_lower)
    total = float(np.sum(terms, dtype=np.float64))
    if math.isinf(total):
        return math.inf
    total = float(_up(total / float(np.nextafter(1-gamma, -np.inf))))
    three_total = float(_up(3.0*total))
    return float(_up(math.sqrt(three_total)))


def certify_mixed_energy(
    r1_evaluated: np.ndarray, r2_evaluated: np.ndarray,
    r1_error_upper: np.ndarray, r2_error_upper: np.ndarray,
    d_lower: np.ndarray, *, lam: float, kappa: float,
    coefficient_witness: Mapping[str, str],
) -> dict:
    """Bound true H-energy error of the supplied stored x and t.

    `d_lower` must be a componentwise lower bound on a D for which the exact
    stored M >= D/3. Error arrays bound exact residual minus evaluated
    residual componentwise; zero is permitted only if exactness is proved.
    Witness strings identify the independent coefficient/error checks. This
    function enforces their presence, while those checks remain caller work.
    """
    if any(not coefficient_witness.get(key) for key in _REQUIRED):
        raise ValueError(f'nonempty witnesses required: {_REQUIRED}')
    arrays = [np.asarray(a, dtype=np.float64) for a in
              (r1_evaluated, r2_evaluated, r1_error_upper, r2_error_upper, d_lower)]
    r1, r2, e1, e2, d = arrays
    if r1.ndim != 1 or r1.size == 0 or any(a.shape != r1.shape for a in arrays):
        raise ValueError('all residual, error and mass-bound vectors must have equal nonzero length')
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError('all vector entries must be finite')
    if np.any(e1 < 0) or np.any(e2 < 0):
        raise ValueError('residual error bounds must be nonnegative')
    if np.any(d <= 0):
        raise ValueError('zero-mass isolate or invalid D lower bound')
    lam, kappa = _positive_float(lam, 'lambda'), _positive_float(kappa, 'kappa')
    g_lower = math.nextafter(math.sqrt(lam), -math.inf)
    k2_lower = math.nextafter(kappa*kappa, -math.inf)
    denominator_lower = math.nextafter(g_lower*k2_lower, -math.inf)
    if denominator_lower <= 0:
        raise ValueError('g*kappa**2 lower bound underflowed')
    first = _mass_inverse_norm_upper(r1, e1, d)
    second = _mass_inverse_norm_upper(r2, e2, d)
    first_scaled = float(_up(first/denominator_lower))
    bound = float(_up(first_scaled+second))
    return {'energy_error_upper': bound, 'r1_M_inverse_upper': first,
            'r2_M_inverse_upper': second, 'g_kappa_squared_lower': denominator_lower,
            'normalizer': None, 'acceptance_threshold': None,
            'coefficient_witness': dict(coefficient_witness)}
