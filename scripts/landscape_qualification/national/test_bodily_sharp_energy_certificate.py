"""Independent dense, high-precision checks of the prospective sharp bound."""
from __future__ import annotations

import math
import unittest

import mpmath as mp
import numpy as np

from bodily_sharp_energy_certificate import certify_sharpened_energy


def _mp_array(a):
    return mp.matrix([[mp.mpf(float(v)) for v in row] for row in a])


def _col(a):
    return mp.matrix([mp.mpf(float(v)) for v in a])


def _up(a):
    return math.nextafter(float(a), math.inf)


def _down(a):
    return math.nextafter(float(a), -math.inf)


def _fixture(lengths, kappa, *, alpha=1.0, negative_observation=False):
    with mp.workdps(110):
        n = len(lengths)+1
        M0 = np.zeros((n,n), dtype=np.float64)
        S0 = np.zeros_like(M0)
        for i, length in enumerate(lengths):
            mass = np.float64(length/6)
            stiffness = np.float64(1/length)
            M0[i:i+2,i:i+2] += mass*np.array([[2.,1.],[1.,2.]])
            S0[i,i] += stiffness
            S0[i+1,i+1] += stiffness
            S0[i,i+1] -= stiffness
            S0[i+1,i] -= stiffness
        lam = 110.0333503301481
        if negative_observation:
            # Deliberately indefinite observation term. The tiny coefficient
            # leaves a separately checked alpha-coercive full H.
            R0 = -float(.25*(1-alpha)*lam*kappa**4)*M0
        else:
            R0 = np.diag(np.linspace(.02,.04,n).astype(np.float64))
        M,R,S = map(_mp_array,(M0,R0,S0))
        g = mp.sqrt(mp.mpf(lam))
        k = mp.mpf(kappa)
        B = S+k*k*M
        H = R+g*g*B*mp.inverse(M)*B
        b0 = np.linspace(.6,1.2,n).astype(np.float64)
        b = _col(b0)
        xstar = mp.lu_solve(H,b)
        # A deliberate represented-field perturbation ensures nonzero true error.
        x0 = np.array([float(v) for v in xstar])
        x0[-1] = math.nextafter(x0[-1], math.inf)
        x = _col(x0)
        t0 = np.array([float(v) for v in mp.lu_solve(M,g*B*x)])
        t = _col(t0)
        true_r1 = b-R*x-g*B*t
        true_r2 = g*B*x-M*t
        B0 = S0+kappa*kappa*M0
        g0 = math.sqrt(lam)
        r1 = b0-R0@x0-g0*(B0@t0)
        r2 = g0*(B0@x0)-M0@t0
        e1 = np.array([_up(abs(true_r1[i]-mp.mpf(float(r1[i])))) for i in range(n)])
        e2 = np.array([_up(abs(true_r2[i]-mp.mpf(float(r2[i])))) for i in range(n)])
        ztrue = mp.lu_solve(B,true_r1)
        z0 = np.array([float(v) for v in ztrue])
        Bz = B0@z0
        exact_Bz = B*_col(z0)
        eb = np.array([_up(abs(exact_Bz[i]-mp.mpf(float(Bz[i])))) for i in range(n)])
        d = np.array([_down(3*(M[i,i]-sum(abs(M[i,j]) for j in range(n) if i!=j)))
                      for i in range(n)])
        row = np.array([_up(sum(M[i,j] for j in range(n))) for i in range(n)])
        approx = _down(mp.sqrt((x.T*H*x)[0]))
        witness = {key:'independent 110-digit stored-coefficient fixture' for key in
                   ('mass_lower','mass_row_upper','mass_nonnegative_symmetric',
                    'stiffness_psd','r1_evaluation_error','r2_evaluation_error',
                    'Bz_evaluation_error','approximate_H_energy_lower')}
        if alpha == 1.0:
            mp.cholesky(R)
            witness['observation_psd'] = '110-digit exact stored R Cholesky'
        else:
            mp.cholesky(H-mp.mpf(alpha)*g*g*B*mp.inverse(M)*B)
            witness['H_coercivity'] = '110-digit stored H-alpha lambda B M^-1 B Cholesky'
        cert = certify_sharpened_energy(r1,r2,z0,Bz,e1,e2,eb,d,row,
                   lam=lam,kappa=kappa,approximate_H_energy_lower=approx,
                   coercivity_fraction=alpha,coefficient_witness=witness)
        error = x-xstar
        true_energy = mp.sqrt((error.T*H*error)[0])
        true_relative = true_energy/mp.sqrt((xstar.T*H*xstar)[0])
        return cert, float(true_energy), float(true_relative), (r1,r2,z0,Bz,e1,e2,eb,d,row), witness


class SharpenedEnergyCertificateTests(unittest.TestCase):
    def test_independent_high_precision_well_and_ill_conditioned(self):
        for lengths,kappa in (([1.,2.],.02),([1e-4,.3,2.],.001)):
            with self.subTest(lengths=lengths):
                cert,true_energy,true_relative,_,_ = _fixture(lengths,kappa)
                self.assertGreaterEqual(cert['absolute_H_energy_error_upper'],true_energy)
                self.assertGreaterEqual(cert['relative_H_energy_error_upper'],true_relative)
                self.assertGreater(cert['true_H_energy_normalizer_lower'],0)

    def test_proved_coercivity_fraction(self):
        full,_,_,_,_ = _fixture([1.,2.],.02)
        reduced,exact,relative,_,_ = _fixture([1.,2.],.02,alpha=.5)
        self.assertGreater(reduced['absolute_H_energy_error_upper'],
                           full['absolute_H_energy_error_upper'])
        self.assertGreaterEqual(reduced['absolute_H_energy_error_upper'],exact)
        self.assertGreaterEqual(reduced['relative_H_energy_error_upper'],relative)
        negative,exact_negative,relative_negative,_,_ = _fixture(
            [1.,2.],.02,alpha=.5,negative_observation=True)
        self.assertGreaterEqual(negative['absolute_H_energy_error_upper'],exact_negative)
        self.assertGreaterEqual(negative['relative_H_energy_error_upper'],relative_negative)

    def test_fail_closed_witness_dtype_and_normalizer(self):
        cert,_,_,arrays,witness = _fixture([1.,2.],.02)
        kwargs = dict(lam=110.0333503301481,kappa=.02,
                      approximate_H_energy_lower=cert['approximate_H_energy_lower'],
                      coefficient_witness=witness)
        with self.assertRaisesRegex(ValueError,'witness'):
            certify_sharpened_energy(*arrays,**{**kwargs,'coefficient_witness':{}})
        with self.assertRaisesRegex(ValueError,'float64'):
            certify_sharpened_energy(arrays[0].astype('float32'),*arrays[1:],**kwargs)
        with self.assertRaisesRegex(ValueError,'normalizer'):
            certify_sharpened_energy(*arrays,**{**kwargs,'approximate_H_energy_lower':1e-300})
        with self.assertRaisesRegex(ValueError,'H coercivity'):
            certify_sharpened_energy(*arrays,**{**kwargs,'coercivity_fraction':.5})
        with self.assertRaisesRegex(ValueError,'observation-PSD'):
            certify_sharpened_energy(*arrays,**{**kwargs,'coefficient_witness':
                                    {k:v for k,v in witness.items() if k!='observation_psd'}})


if __name__ == '__main__':
    unittest.main()
