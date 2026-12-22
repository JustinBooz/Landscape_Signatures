# DROP-IN statistic for s37c (spec 2026-09-21; not wired into s37c: only the implementer edits s37c). Pure numpy/scipy,
# sparse presence rows, one-sided throughout. Self-test: `python s37c_stat_dropin.py` (synthetic, < 4 GB).
import numpy as np
from scipy import sparse
from scipy.special import gammaln

C_PRIOR = 0.5      # Haldane-Anscombe pseudo-count per cell (= Jeffreys Beta(1/2, 1/2)); symmetric, no corpus prior, no a0


def logodds_z(y_on, y_off, n_on, n_off, c=C_PRIOR):
    """EFFECT SIZE. Log odds ratio of term presence ON vs OFF with +c in all four cells and its FULL binomial (Woolf)
    standard error. y_on, y_off: counts of crops carrying the term, shape (V,) or (B, V); n_on, n_off: crop counts.
    Returns z = delta / se, delta, se."""
    y_on = np.asarray(y_on, np.float64); y_off = np.asarray(y_off, np.float64)
    a, b, d, e = y_on + c, n_on - y_on + c, y_off + c, n_off - y_off + c
    delta = np.log(a) - np.log(b) - np.log(d) + np.log(e)
    se = np.sqrt(1.0 / a + 1.0 / b + 1.0 / d + 1.0 / e)
    return delta / se, delta, se


def _lnC(a, b):
    ok = (b >= 0) & (b <= a)
    out = gammaln(a + 1.0) - gammaln(np.where(ok, b, 0) + 1.0) - gammaln(np.where(ok, a - b, 0) + 1.0)
    return np.where(ok, out, -np.inf)


def _hyper_pmf(K, N, n):
    """(len(K), n+1) exact pmf of the ON count: Hypergeometric(N crops, K with the term, n ON)."""
    y = np.arange(n + 1, dtype=np.float64)[None, :]; K = np.asarray(K, np.float64)[:, None]
    return np.exp(_lnC(K, y) + _lnC(N - K, n - y) - _lnC(float(N), float(n)))


def _log_sf(pmf):
    sf = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]                       # summed from the top: small tails stay exact
    return np.log(np.clip(sf, 1e-300, 1.0))


def hyper_log_sf(K_s, N_s, n_s):
    """DECISION TABLE. T[w, y] = log P(Y_w >= y) where Y_w is term w's ON count when the ON/OFF labels are permuted
    WITHIN strata: K_s (S, V) crops carrying w per stratum, N_s (S,) crops per stratum, n_s (S,) ON crops per stratum.
    One stratum (S = 1) = the unstratified exact one-sided Fisher test. Several = the exact conditional test given the
    stratum margins (convolution of per-stratum hypergeometrics). Computed once per distinct column pattern of K_s."""
    K_s = np.atleast_2d(np.asarray(K_s, np.int64)); N_s = np.atleast_1d(N_s); n_s = np.atleast_1d(n_s)
    keep = n_s > 0                                                       # strata without ON crops carry no ON count
    K_s, N_s, n_s = K_s[keep], N_s[keep], n_s[keep]
    pat, inv = np.unique(K_s.T, axis=0, return_inverse=True)            # (U, S) distinct patterns
    out = None
    for s in range(len(n_s)):
        q = _hyper_pmf(pat[:, s], int(N_s[s]), int(n_s[s]))
        if out is None:
            out = q; continue
        new = np.zeros((len(pat), out.shape[1] + q.shape[1] - 1))
        for k in range(q.shape[1]):
            new[:, k:k + out.shape[1]] += out * q[:, k:k + 1]
        out = new
    return _log_sf(out)[inv.ravel()]


def perm_on_counts(P_rows, on_mask, B, rng, strata=None):
    """(B, V) ON counts of every term under B label permutations (within strata when given), the SAME draws for all
    terms so the family-wise null keeps the terms' co-occurrence. P_rows: CSR (N, V) 0/1 presence of the ON u OFF crops."""
    N = P_rows.shape[0]; O = np.zeros((N, B), np.float32)
    groups = [np.arange(N)] if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for b in range(B):
        for g in groups:
            k = int(on_mask[g].sum())
            if k:
                O[rng.choice(g, k, replace=False), b] = 1.0
    return np.rint(np.asarray(P_rows.T @ O).T).astype(np.int64)


def enrichment_test(P_rows, on_mask, B, rng, strata=None, alpha=0.05):
    """Per-term one-sided enrichment ON vs OFF with a Westfall-Young single-step minP family-wise null (= maxT on
    s = -log P(Y >= y)). Returns per-term effect sizes, exact p, family-wise p, the validated mask and the null maxima."""
    P_rows = sparse.csr_matrix(P_rows); on_mask = np.asarray(on_mask, bool)
    n_on = int(on_mask.sum()); n_off = int((~on_mask).sum())
    y_on = np.asarray(P_rows[on_mask].sum(0)).ravel().astype(np.int64)
    K = np.asarray(P_rows.sum(0)).ravel().astype(np.int64)
    if strata is None:
        T = hyper_log_sf(K[None, :], np.array([n_on + n_off]), np.array([n_on]))
    else:
        lev = np.unique(strata)
        G = sparse.csr_matrix((np.ones(len(strata)), (np.searchsorted(lev, strata), np.arange(len(strata)))), shape=(len(lev), len(strata)))
        K_s = np.rint((G @ P_rows).toarray()).astype(np.int64)
        N_s = np.array([(strata == s).sum() for s in lev]); n_s = np.array([(on_mask & (strata == s)).sum() for s in lev])
        T = hyper_log_sf(K_s, N_s, n_s)
    w = np.arange(len(K))
    s_obs = -T[w, y_on]
    Y = perm_on_counts(P_rows, on_mask, B, rng, strata)
    s_null = -T[w[None, :], Y]                                           # (B, V), one-sided by construction
    m = np.sort(s_null.max(1))
    p_fwer = (1.0 + B - np.searchsorted(m, s_obs, side="left")) / (B + 1.0)
    z, delta, se = logodds_z(y_on, K - y_on, n_on, n_off)
    sig = (p_fwer <= alpha) & (delta > 0)
    return {"z": z, "delta": delta, "se": se, "delta_lo95": delta - 1.6449 * se, "log10p_exact": s_obs / np.log(10),
            "p_fwer": p_fwer, "sig": sig, "on_rate": y_on / n_on, "off_rate": (K - y_on) / max(n_off, 1),
            "null_max": m, "null_argmax": s_null.argmax(1)}


def z_null_maxT(y_on, y_off, n_on, n_off, Y_on_perm):
    """NOT the recommended decision statistic (kept for the battery comparison): signed one-sided maxT on the
    full-variance z. Never np.abs."""
    z = logodds_z(y_on, y_off, n_on, n_off)[0]
    K = np.asarray(y_on) + np.asarray(y_off)
    zn = logodds_z(Y_on_perm, K[None, :] - Y_on_perm, n_on, n_off)[0]
    m = np.sort(zn.max(1))
    return z, (1.0 + len(m) - np.searchsorted(m, z, side="left")) / (len(m) + 1.0)


if __name__ == "__main__":                                              # self-test
    import resource, time
    from scipy.stats import hypergeom
    rng = np.random.default_rng(1)
    # 1) unstratified table == scipy hypergeom.sf
    K = np.array([0, 1, 5, 20, 110, 3000, 4300]); T = hyper_log_sf(K[None, :], np.array([5100]), np.array([100]))
    ys = np.array([0, 1, 3, 4, 10, 95, 97])
    ref = hypergeom.sf(ys - 1, 5100, K, 100)
    assert np.allclose(np.exp(T[np.arange(len(K)), ys]), ref, rtol=1e-6, atol=1e-300), (np.exp(T[np.arange(len(K)), ys]), ref)
    # 2) stratified convolution == Monte Carlo of restricted permutations
    N_s, n_s, K_s = np.array([300, 60, 900]), np.array([20, 40, 40]), np.array([[30], [6], [90]])
    Ts = hyper_log_sf(K_s, N_s, n_s)
    sim = sum(rng.hypergeometric(K_s[s, 0], N_s[s] - K_s[s, 0], n_s[s], 200000) for s in range(3))
    for y in (5, 10, 15, 20):
        assert abs(np.exp(Ts[0, y]) - (sim >= y).mean()) < 0.004, (y, np.exp(Ts[0, y]), (sim >= y).mean())
    # 3) logodds_z closed form
    z, d, se = logodds_z(30, 100, 100, 5000)
    assert abs(d - (np.log(30.5 / 70.5) - np.log(100.5 / 4900.5))) < 1e-12
    # 4) one atom at the REAL shape: 320k crops x 47k terms sparse, ~40 terms per crop; ON 100, OFF 5000, B 200
    t0 = time.time(); Ncr, V = 320000, 47000
    nnz_per = 40; rows = np.repeat(np.arange(Ncr), nnz_per)
    zipf = 1.0 / np.arange(1, V + 1) ** 0.9; zipf /= zipf.sum()                  # many distinct terms per 5,100 rows
    cols = rng.choice(V, Ncr * nnz_per, p=zipf)
    P = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(Ncr, V)); P.data[:] = 1.0; P.sum_duplicates(); P.data[:] = 1.0
    del rows, cols
    on = rng.choice(Ncr, 100, replace=False); off = rng.choice(np.setdiff1d(np.arange(Ncr), on), 5000, replace=False)
    Pr = P[np.concatenate([on, off])]; mask = np.zeros(5100, bool); mask[:100] = True
    strata = rng.integers(0, 13, 5100)
    r = enrichment_test(Pr, mask, 200, rng); r2 = enrichment_test(Pr, mask, 200, rng, strata=strata)
    print(f"self-test PASS; real-shape atom: unstratified + stratified in {time.time() - t0:.1f} s (incl. building P), "
          f"validated {int(r['sig'].sum())}/{int(r2['sig'].sum())} (null data), maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
