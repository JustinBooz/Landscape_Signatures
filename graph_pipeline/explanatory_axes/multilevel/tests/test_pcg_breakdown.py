"""True-residual acceptance across PCG breakdowns, without production data."""
import torch
from explanatory_axes.multilevel import geo_large as LG

class Operator:
    def __init__(self, bad=False):
        self.passes = 0
        self.bad = bad
        self.A = torch.diag(torch.tensor([1., 3., 7.], dtype=torch.float64))
    def apply(self, x, rp, lam, stats=False, **kw):
        self.passes += 1
        # Simulate a single broken search product, never corrupt true residuals.
        y = self.A @ x
        if self.bad and not stats:
            self.bad = False
            y = torch.zeros_like(y)
        return y, {} if stats else None

class Preconditioner:
    def __init__(self, zero=False): self.zero = zero
    def set(self, *a): pass
    def __call__(self, r): return torch.zeros_like(r) if self.zero else r.clone()

def solve(b, *, bad=False, zero=False):
    op = Operator(bad)
    solver = LG.LSolver(op, {'C': torch.zeros(3, 1), 'sd1': 10.}, Preconditioner(zero), 1e-8, log=lambda s: None)
    return solver._solve_f64(None, b, None)

def test_spd_matches_direct_and_checks_exact_convergence():
    b = torch.ones(3, 1, dtype=torch.float64)
    x, _, _, rec = solve(b)
    torch.testing.assert_close(x, torch.tensor([[1.], [1/3], [1/7]], dtype=torch.float64))
    assert rec['true_residual'] <= 1e-12

def test_zero_curvature_refreshes_and_recovers():
    x, _, _, rec = solve(torch.ones(3, 1, dtype=torch.float64), bad=True)
    assert rec['breakdowns'] and rec['true_residual'] <= 1e-12

def test_broken_preconditioner_never_claims_convergence():
    _, _, _, rec = solve(torch.ones(3, 1, dtype=torch.float64), zero=True)
    assert rec['breakdowns'] and rec['true_residual'] == 1.
    assert len(rec['history']) <= LG.PCG_RESTARTS + 2

def test_zero_rhs_is_accepted_without_division():
    _, _, _, rec = solve(torch.zeros(3, 1, dtype=torch.float64))
    assert rec['true_residual'] == 0. and rec['iterations'] == 0
