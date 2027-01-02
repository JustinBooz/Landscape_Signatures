"""Tiny algebra and fixed-inverse checks; no national data are read."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).parent))
from bodily_mixed_direct import DirectStructuredMixed
from bodily_mixed_scaling import ScaledMixedFixture
from bodily_mixed_shear import ShearedStructuredMixed
from test_bodily_mixed_direct import cases


def test_exact_shear_and_fixed_polynomial():
    for name, fixture, rhs in cases():
        base = DirectStructuredMixed(fixture.M, fixture.S, fixture.R,
            fixture.stiffness, kappa=fixture.kappa, lam=fixture.lam,
            factorize_now=False)
        shear = ShearedStructuredMixed(base)
        assert shear.root_cross_nnz == 0
        n = base.n
        off = fixture.S.tocsr().copy()
        off.setdiag(0)
        off.eliminate_zeros()
        physical_s = off - sp.diags(np.asarray(off.sum(axis=1)).ravel())
        bmat = physical_s + fixture.kappa**2 * fixture.M
        physical_k = sp.bmat([[fixture.R, base.g*bmat],
                              [base.g*bmat, -fixture.M]], format='csc')
        L = sp.bmat([[shear.T, None],
                     [base.g*base.kappa**2*shear.T, sp.eye(n)]], format='csc')
        independently_congruent = (L.T @ physical_k @ L).toarray()
        # Naive congruence forms root columns by cancellation. Its tiny
        # nonzero root cross is roundoff; the implementation constructs zero.
        relative_congruence = np.linalg.norm(independently_congruent-shear.K.toarray()) / np.linalg.norm(shear.K.toarray())
        assert relative_congruence <= 1e-12, (name, relative_congruence)
        d = sp.diags(shear.equilibration, format='csc')
        factor = splu((d @ shear.K @ d).tocsc())
        original_action = ScaledMixedFixture(fixture).original_action
        working_action = lambda u: base.coords.transpose(original_action(u))
        f2 = lambda r: shear.fixed_polynomial(r, factor, working_action, passes=2)
        probes = [rhs]
        rng = np.random.default_rng(20270102+n)
        probes.extend(rng.normal(size=n) for _ in range(7))
        for physical_rhs in probes:
            u = f2(base.coords.transpose(physical_rhs))
            relative = np.linalg.norm(physical_rhs-original_action(u))/np.linalg.norm(physical_rhs)
            assert relative <= 1e-8, (name, relative)
        p, q = rng.normal(size=(2,n))
        fp, fq = f2(p), f2(q)
        normalized_defect = abs(p@fq-q@fp)/max(abs(p@fq),abs(q@fp),1)
        assert normalized_defect <= 1e-10, (name, normalized_defect)
        assert p@fp > 0, name
        assert np.allclose(f2(2*p-q), 2*fp-fq, rtol=1e-9, atol=1e-9), name
