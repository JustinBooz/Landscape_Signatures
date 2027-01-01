"""High-precision fixture validity and tightness checks for the energy bound."""
from __future__ import annotations

import math
import unittest

import mpmath as mp
import numpy as np

from bodily_mixed_certificate import certify_mixed_energy
from bodily_mixed_scaling import ComponentCoordinates, ScaledMixedFixture, high_precision_reference
from bodily_mixed_solver import MixedOperator
from test_bodily_mixed_scaling import cases, registered_rhs


def _matrix(sparse):
    dense = sparse.toarray()
    n = dense.shape[0]
    return mp.matrix([[mp.mpf(float(dense[i,j])) for j in range(n)] for i in range(n)])


def _system(fixture, rhs):
    n = len(rhs)
    M, R = _matrix(fixture.M), _matrix(fixture.R)
    S = mp.matrix(n)
    sparse = fixture.S.tocsr()
    for i in range(n):
        for j, value in zip(sparse.indices[sparse.indptr[i]:sparse.indptr[i+1]],
                            sparse.data[sparse.indptr[i]:sparse.indptr[i+1]]):
            if j != i:
                off = mp.mpf(float(value))
                S[i,j] += off
                S[i,i] -= off
    lam, kappa = mp.mpf(float(fixture.lam)), mp.mpf(float(fixture.kappa))
    g = mp.sqrt(lam)
    B = S+kappa*kappa*M
    H = R+lam*B*mp.inverse(M)*B
    b = mp.matrix([mp.mpf(float(v)) for v in rhs])
    return M, R, B, H, b, g


def _rounded_upper(value):
    # A binary64 strictly above the nonnegative high-precision quantity.
    return math.nextafter(float(value), math.inf)


def _mass_lower_witness(M):
    # Exact stored-coefficient symmetric diagonal dominance proves M>=D/3.
    n = M.rows
    result = []
    for i in range(n):
        margin = M[i,i]-sum(abs(M[i,j]) for j in range(n) if j != i)
        if margin <= 0:
            raise ValueError('mass is not strictly diagonally dominant')
        result.append(math.nextafter(float(3*margin), -math.inf))
    return np.array(result)


def measure(name, fixture, mode):
    rhs = registered_rhs(fixture)
    with mp.workdps(90):
        M, R, B, H, b, g = _system(fixture, rhs)
        mp.cholesky(R)  # Exact stored R is SPD in these fixture cases.
        d_lower = _mass_lower_witness(M)
        ref = high_precision_reference(fixture, rhs, dps=90)
        xstar = mp.matrix([mp.mpf(value) for value in ref['x_high_precision_decimal']])
        op = MixedOperator(fixture.M, fixture.R, fixture.stiffness,
                           fixture.lam, fixture.kappa)
        if mode == 'rounded_nodal':
            x_np = np.array([float(v) for v in xstar])
            x = mp.matrix([mp.mpf(float(v)) for v in x_np])
            t = np.array([float(v) for v in mp.lu_solve(M,g*B*x)])
            pair = np.r_[x_np,t]
            residual_float = np.r_[rhs, np.zeros(len(rhs))]-op.action(pair)
        elif mode == 'structured':
            coords = ComponentCoordinates(fixture.S)
            u = coords.encode_high_precision(ref['x_high_precision_decimal'])
            roots = set(coords.roots.tolist())
            x = mp.matrix([mp.mpf(float(u[coords.roots[coords.labels[i]]]))+
                           (mp.mpf(float(u[i])) if i not in roots else 0)
                           for i in range(len(rhs))])
            t = np.array([float(v) for v in mp.lu_solve(M,g*B*x)])
            scaled = ScaledMixedFixture(fixture)
            r1 = rhs-scaled.r_structured(u)-op.g*op.b_action(t)
            r2 = op.g*scaled.b_structured(u)-fixture.M@t
            residual_float = np.r_[r1,r2]
        else:
            raise ValueError(mode)
        n = len(rhs)
        t_mp = mp.matrix([mp.mpf(float(v)) for v in t])
        true = list(b-R*x-g*B*t_mp)+list(g*B*x-M*t_mp)
        eps = np.array([_rounded_upper(abs(z-mp.mpf(float(y))))
                        for z,y in zip(true,residual_float)])
        witness = {'mass_bound':'exact stored M symmetric diagonal dominance; D lower rounded down',
                   'stiffness_psd':'physical S reconstructed from stored negative off-diagonals as edge differences',
                   'observation_psd':'high-precision Cholesky of exact stored R succeeded',
                   'residual_error':'componentwise upper bound from 90-digit exact stored-coefficient residual minus evaluated float64 residual'}
        cert = certify_mixed_energy(residual_float[:n],residual_float[n:],eps[:n],eps[n:],
                                    d_lower,lam=fixture.lam,kappa=fixture.kappa,
                                    coefficient_witness=witness)
        err = x-xstar
        true_energy = float(mp.sqrt((err.T*H*err)[0]))
        ratio = cert['energy_error_upper']/true_energy if true_energy else math.inf
        return {'case':name,'mode':mode,'true_H_energy_error':true_energy,
                'certificate_H_energy_upper':cert['energy_error_upper'],
                'bound_to_true_ratio':ratio,
                'r1_M_inverse_upper':cert['r1_M_inverse_upper'],
                'r2_M_inverse_upper':cert['r2_M_inverse_upper'],
                'max_evaluation_error_upper':float(eps.max()),
                'max_evaluated_residual':float(np.max(np.abs(residual_float))),
                'valid':cert['energy_error_upper']>=true_energy}


class CertificateTests(unittest.TestCase):
    def test_high_precision_energy_bound_for_both_representations(self):
        for name, fixture in cases():
            for mode in ('rounded_nodal','structured'):
                with self.subTest(name=name, mode=mode):
                    result = measure(name,fixture,mode)
                    self.assertTrue(result['valid'],result)
                    self.assertTrue(math.isfinite(result['certificate_H_energy_upper']))
                    self.assertGreaterEqual(result['bound_to_true_ratio'],1)

    def test_fail_closed_missing_witness_and_zero_mass(self):
        vec = np.ones(2)
        witness = {key:'fixture check' for key in
                   ('mass_bound','stiffness_psd','observation_psd','residual_error')}
        with self.assertRaisesRegex(ValueError,'zero-mass'):
            certify_mixed_energy(vec,vec,vec*0,vec*0,np.array([1.,0.]),
                                 lam=1,kappa=1,coefficient_witness=witness)
        with self.assertRaisesRegex(ValueError,'witnesses'):
            certify_mixed_energy(vec,vec,vec*0,vec*0,vec,
                                 lam=1,kappa=1,coefficient_witness={})


if __name__ == '__main__':
    unittest.main()
