"""Tiny same-objective no-matching PARDISO64 qualification only."""
import numpy as np

from scripts.landscape_qualification.national.bodily_pardiso64_nomatch import Pardiso64NoMatch
from scripts.landscape_qualification.national.bodily_pardiso_national_nomatch import upper_equilibrated
from scripts.landscape_qualification.national.test_bodily_pardiso64 import upper_csr, cases
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_mixed_scaling import ScaledMixedFixture


def test_indefinite_original_and_returned_permutation():
    a=np.array([[0.,1.,0.,0.],[1.,3.,.2,0.],
                [0.,.2,-2.,.3],[0.,0.,.3,1.5]])
    b=np.array([2.,-1.,3.,.5])
    with Pardiso64NoMatch(upper_csr(a),threads=2) as factor:
        assert (factor.iparm[1],factor.iparm[4],factor.iparm[7],factor.iparm[10],
                factor.iparm[12],factor.iparm[20],factor.iparm[34])==(3,2,0,0,0,3,1)
        factor.analyze()
        report=factor.permutation_report()
        assert report['entries']==4 and report['reuse_admitted'] is False
        assert np.array_equal(np.sort(factor.perm),np.arange(4,dtype=np.int64))
        factor.factorize()
        x=factor.solve(b)
        np.testing.assert_allclose(x,np.linalg.solve(a,b),rtol=1e-12,atol=1e-12)
        assert np.linalg.norm(a@x-b)/np.linalg.norm(b)<1e-12
    assert factor.state=='freed'


def test_short_edge_structured_original_residual():
    name,fixture,rhs=cases()[-1]
    assert name=='edge_0p0001_m'
    solver=DirectStructuredMixed(fixture.M,fixture.S,fixture.R,fixture.stiffness,
        kappa=fixture.kappa,lam=fixture.lam,factorize_now=False)
    upper=upper_equilibrated(solver)
    with Pardiso64NoMatch(upper,threads=2) as factor:
        factor.analyze(); factor.permutation_report(); factor.factorize()
        solver.factor=factor
        target=np.r_[solver.coords.transpose(rhs),np.zeros(solver.n)]
        pair=solver.solve_factor(target)
        original=ScaledMixedFixture(fixture).original_action(pair[:solver.n])
        assert np.linalg.norm(target-solver.action(pair))/np.linalg.norm(target)<1e-8
        assert np.linalg.norm(rhs-original)/np.linalg.norm(rhs)<1e-8
