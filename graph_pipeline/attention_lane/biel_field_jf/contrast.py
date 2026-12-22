"""Recurring between-place contrast: estimators, the model's expectation of them, the pair (variogram-type) score and dependence-aware
resampling. Everything lives in a FIXED original measurement space (2 x 2 band configurations unless stated); nothing here is learned.

Observation model (the estimand's assumptions, certified on known-answer worlds in the battery):
  a photograph at place x from campaign k is Y = f(x, k, view, residual); campaigns are independent draws from a campaign population, so two
  photographs of DIFFERENT campaigns are independent given their places, and two of the SAME campaign may share campaign-level effects
  (day, season, weather, light, camera, mounting, operator: none of these is presumed noise; they are simply not shared across campaigns).
  G_x is the campaign-marginal law of a photograph at x (a photograph from a new random campaign). Within one place this is also what the
  unseen-campaign predictive law of a fitted field claims.

Recurring contrast of two areas a, b (sets of photographs with capture weights w, campaign ids k):
  ED_rec(a, b) = 2 C_ab - W_a - W_b,  with  C_ab = E|Y_a - Y_b| over pairs of DIFFERENT campaigns,  W_a = E|Y_a - Y'_a| over pairs of different
  campaigns inside a (likewise W_b), each a weighted mean over the eligible pairs with weights w_i w_j.
  Under the observation model every eligible pair is a draw of the product of the two campaign-marginal laws, so each term is unbiased for
  its expectation (weights fixed by design, not by values) and ED_rec is unbiased for ED(G_a, G_b) up to the ratio-estimator normalisation.
  It can be NEGATIVE (two samples of one law); negative values are kept, never clipped. A side with fewer than two campaigns has no within-
  term: the contrast is UNSUPPORTED (NaN with a reason), never imputed.
  The capture-clustered estimator of r3 (pairs of different captures; same-campaign pairs included) estimates a different quantity: when
  same-campaign photographs share effects, its within-terms are smaller and its contrasts larger than ED(G_a, G_b). Both are reported.

The model's expectation of the observed estimator (what a fitted field predicts the estimator will read): replace every observed pair
distance by the field's expected distance between independent draws from the two photographs' predictive laws, E_{P_i x P_j}|X - X'| =
P_i' D P_j (atoms' fixed distance matrix D), over the SAME eligible pairs with the SAME weights. For different-campaign pairs the
predictive laws of unseen campaigns are independent under the field, so E_model[ED_rec observed] = ED_rec predicted exactly.

Pair score of one pair (i, j) of different campaigns (Scheuerer & Hamill 2015 variogram score of order 1 for two components):
  S_ij = (|y_i - y_j| - P_i' D P_j)^2.
  For the joint law the field states for such a pair (the product of the two predictive laws), E S_ij = Var|Y_i - Y_j| + (E|Y_i - Y_j| -
  P_i' D P_j)^2: minimised exactly when the field's expected pair distance equals the true one (proper, not strictly: it only sees expected
  distances, so it is added to, never substituted for, the strictly proper pointwise energy score)."""
import numpy as np, torch


def _pair_weights(wa, ka, wb, kb, same_side):
    W = wa[:, None] * wb[None, :] * (ka[:, None] != kb[None, :]).to(wa.dtype)
    if same_side: W = W * (1 - torch.eye(len(wa), dtype=wa.dtype, device=wa.device))
    return W


@torch.no_grad()
def recurring_terms(Da_b, Daa, Dbb, wa, ka, wb, kb):
    """Terms of ED_rec from precomputed distance blocks (any space): Da_b (S, T) cross distances, Daa (S, S), Dbb (T, T); weights (S,) / (T,)
    and campaign ids. Returns dict(cross, within_a, within_b, ed, supported, reason, campaigns_a, campaigns_b, cross_pairs)."""
    na, nb = int(torch.unique(ka).numel()), int(torch.unique(kb).numel())
    Wc = _pair_weights(wa, ka, wb, kb, False); Wa = _pair_weights(wa, ka, wa, ka, True); Wb = _pair_weights(wb, kb, wb, kb, True)
    out = dict(campaigns_a=na, campaigns_b=nb, cross_pairs=int((Wc > 0).sum()))
    if na < 2 or nb < 2: return dict(out, cross=float('nan'), within_a=float('nan'), within_b=float('nan'), ed=float('nan'), supported=False, reason='a side has fewer than two campaigns (no within-campaign-independent pair)')
    if float(Wc.sum()) <= 0: return dict(out, cross=float('nan'), within_a=float('nan'), within_b=float('nan'), ed=float('nan'), supported=False, reason='no cross pair of different campaigns')
    c = float((Wc * Da_b).sum() / Wc.sum()); a = float((Wa * Daa).sum() / Wa.sum()); b = float((Wb * Dbb).sum() / Wb.sum())
    return dict(out, cross=c, within_a=a, within_b=b, ed=2 * c - a - b, supported=True, reason=None)


@torch.no_grad()
def recurring_ed(Xa, wa, ka, Xb, wb, kb):
    """ED_rec between two observed areas (vectors (S, D), (T, D))."""
    return recurring_terms(torch.cdist(Xa, Xb), torch.cdist(Xa, Xa), torch.cdist(Xb, Xb), wa, ka, wb, kb)


@torch.no_grad()
def capture_ed(Xa, wa, ca, Xb, wb, cb):
    """The r3 capture-clustered ED (pairs of different captures; same-campaign pairs included) for side-by-side reporting."""
    from biel_field_ms_r3.scores import energy_distance_clustered
    return float(energy_distance_clustered(Xa, wa, ca, Xb, wb, cb))


@torch.no_grad()
def model_recurring_ed(Pa, wa, ka, Pb, wb, kb, D):
    """The field's expectation of ED_rec over the same eligible pairs: Pa (S, M), Pb (T, M) predictive laws at the members' positions."""
    PaD = Pa @ D; return recurring_terms(PaD @ Pb.T, PaD @ Pa.T, (Pb @ D) @ Pb.T, wa, ka, wb, kb)


def expected_pair_distance(Pi, Pj, D):
    """(B,) E_{Pi x Pj}|X - X'| = Pi' D Pj for laws over atoms (differentiable)."""
    return ((Pi @ D) * Pj).sum(-1)


def pair_score(delta, mu):
    """(B,) the order-1 variogram score of a pair: (observed distance - expected distance)^2."""
    return (delta - mu) ** 2


# ------------------------------------------------------------------------------------------------- dependence-aware resampling
# Design (review r1, R1-1). Resampling units are PHYSICAL: 500 m spatial blocks and campaign units (and, where a statistic is indexed by
# lattice nodes, the nodes). Every physical unit draws ONE Poisson(1) multiplicity per replicate, whatever endpoint position it occupies;
# distinct factors (block, unit, node) draw independently. A record whose endpoints touch units u1..uk of the factors has the replicate weight
# (design weight) x the product of those units' multiplicities, a unit occurring twice (a within-unit pair, a self-dyad) contributing its
# multiplicity squared (the product-weight multiway bootstrap of Owen 2007 / Owen and Eckles 2012, applied to dyads). Statistics that are
# not weighted means of records (node-pair contrasts: ratios of weighted sums over photographs inside each node) are RECOMPUTED in every
# replicate from photograph-level weights (block x unit multiplicities), so a photograph shared by several node pairs carries one weight
# everywhere and campaign effects spanning many nodes are resampled. Intervals are percentile intervals; an interval is WITHHELD (estimate
# kept, reason given) when a factor has fewer than MIN_UNITS distinct physical units or when too many replicates are invalid; coverage of
# each design is certified on known-answer worlds (synthetic.py, the battery) or the interval is labelled uncalibrated.
# Ratios (review r1, R1-2): eligible only when the point denominator is positive AND its own lower bound is positive; replicates whose
# denominator is <= 0 are counted invalid; the interval is withheld when their share exceeds MAX_INVALID_RATIO. No denominator is ever
# replaced by an epsilon; the signed numerator, denominator and their difference are always reported.
MIN_UNITS = 10
MAX_INVALID_RATIO = 0.005


def _codes(factors, idx):
    """One namespace PER FACTOR shared by all its endpoint columns (physical identity), offsets across factors. Returns (columns, units, size)."""
    cols, units, off = [], {}, 0
    for name, columns in factors.items():
        arrs = [np.asarray(c, np.int64)[idx] for c in columns]; n = len(arrs[0]); u, inv = np.unique(np.concatenate(arrs), return_inverse=True)
        cols.append([inv[i * n:(i + 1) * n] + off for i in range(len(arrs))]); units[name] = int(len(u)); off += len(u)
    return cols, units, off


def _interval(reps, base, invalid, n_rep, units, min_units, extra=None, max_invalid=0.05):
    out = dict(estimate=base, n_replicates=int(n_rep), valid_replicates=int(len(reps)), invalid=invalid, units=units, **(extra or {}))
    short = {k: v for k, v in units.items() if v < min_units}
    if short: return dict(out, lo=None, hi=None, status='interval withheld', reason=f'insufficient independent units: {short} (< {min_units})')
    bad = sum(invalid.values())
    if bad > max_invalid * n_rep: return dict(out, lo=None, hi=None, status='interval withheld', reason=f'{bad} of {n_rep} replicates invalid ({invalid})')
    return dict(out, lo=float(np.quantile(reps, 0.025)), hi=float(np.quantile(reps, 0.975)), status='ok', reason=None)


def multiway_bootstrap(values, factors, weights=None, n=400, seed=0, stat='mean', denominators=None, min_units=MIN_UNITS, max_invalid_ratio=MAX_INVALID_RATIO):
    """Weighted mean (stat 'mean') or ratio of weighted sums (stat 'ratio': sum w v / sum w d) of records indexed by physical units.
    factors: {factor name: [endpoint id column, ...]} (one column for row records, two for pairs). Non-finite records are excluded (counted).
    Returns estimate, lo, hi (None when withheld), status, reason, units per factor, replicate counts and invalid reasons; for ratios also
    the signed numerator and denominator means."""
    v = np.asarray(values, np.float64); ok = np.isfinite(v)
    if stat == 'ratio':
        if denominators is None: raise ValueError('ratio needs denominators')
        dd = np.asarray(denominators, np.float64); ok &= np.isfinite(dd)
    elif stat != 'mean': raise ValueError(f'unknown stat {stat}')
    w = np.ones(len(v)) if weights is None else np.asarray(weights, np.float64); idx = np.flatnonzero(ok); excluded = int((~ok).sum())
    if not len(idx): return dict(estimate=None, lo=None, hi=None, status='unavailable', reason='no finite record', n=0, excluded=excluded, units={})
    cols, units, size = _codes(factors, idx); g = np.random.default_rng(seed); vv, ww = v[idx], w[idx]; den = dd[idx] if stat == 'ratio' else None
    if stat == 'mean':
        base = float((ww * vv).sum() / ww.sum()); reps, inv = [], {'zero total weight': 0}
        for _ in range(n):
            m = g.poisson(1.0, size).astype(np.float64); pw = ww.copy()
            for f in cols:
                for c in f: pw = pw * m[c]
            t = pw.sum()
            if t <= 0: inv['zero total weight'] += 1; continue
            reps.append(float((pw * vv).sum() / t))
        return dict(_interval(np.asarray(reps), base, inv, n, units, min_units), n=int(len(idx)), excluded=excluded)
    num_s, den_s = float((ww * vv).sum()), float((ww * den).sum()); W = float(ww.sum()); signed = dict(numerator_mean=num_s / W, denominator_mean=den_s / W)
    if not den_s > 0: return dict(estimate=None, lo=None, hi=None, status='withheld', reason=f'denominator not positive ({den_s / W:+.6g})', n=int(len(idx)), excluded=excluded, units=units, **signed)
    reps, dens, inv = [], [], {'zero total weight': 0, 'denominator <= 0 in replicate': 0}
    for _ in range(n):
        m = g.poisson(1.0, size).astype(np.float64); pw = ww.copy()
        for f in cols:
            for c in f: pw = pw * m[c]
        if pw.sum() <= 0: inv['zero total weight'] += 1; continue
        dr = float((pw * den).sum()); dens.append(dr / pw.sum())
        if dr <= 0: inv['denominator <= 0 in replicate'] += 1; continue
        reps.append(float((pw * vv).sum()) / dr)
    dens = np.asarray(dens)
    if len(dens) and float(np.quantile(dens, 0.025)) <= 0: return dict(estimate=None, lo=None, hi=None, status='withheld', reason='denominator interval includes zero (unstable ratio)', n=int(len(idx)), excluded=excluded, units=units, invalid=inv, **signed)
    return dict(_interval(np.asarray(reps), num_s / den_s, inv, n, units, min_units, signed, max_invalid=max_invalid_ratio), n=int(len(idx)), excluded=excluded)


def photo_multiplicities(n, blocks, units, seed, min_units=MIN_UNITS):
    """(n, n_photos) photograph-level replicate weights: Poisson(1) per 500 m block times Poisson(1) per campaign unit (physical identities;
    one draw per unit and replicate) for recomputed statistics. Returns (weights, units per factor)."""
    g = np.random.default_rng(seed); ub, ib = np.unique(np.asarray(blocks, np.int64), return_inverse=True); uu, iu = np.unique(np.asarray(units, np.int64), return_inverse=True)
    mb = g.poisson(1.0, (n, len(ub))).astype(np.float64); mu = g.poisson(1.0, (n, len(uu))).astype(np.float64)
    return mb[:, ib] * mu[:, iu], dict(block=int(len(ub)), unit=int(len(uu)))


def recurring_replicates(blocks_ab, Wrep_a, Wrep_b, wa, wb, ka, kb):
    """Per replicate the recurring ED of one node pair from precomputed distance blocks (Dab, Daa, Dbb) and photograph replicate weights
    (R, S) / (R, T) multiplying the design weights. Returns (R,) values, NaN where a term has no weight (counted by the caller)."""
    Dab, Daa, Dbb = blocks_ab
    Ma = (ka[:, None] != kb[None, :]).astype(np.float64); Aa = (ka[:, None] != ka[None, :]).astype(np.float64); Ab = (kb[:, None] != kb[None, :]).astype(np.float64)
    xa = Wrep_a * wa[None]; xb = Wrep_b * wb[None]
    def term(x, y, mask, D):
        num = np.einsum('rs,st,rt->r', x, mask * D, y); den = np.einsum('rs,st,rt->r', x, mask, y)
        with np.errstate(invalid='ignore', divide='ignore'): return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return 2 * term(xa, xb, Ma, Dab) - term(xa, xa, Aa, Daa) - term(xb, xb, Ab, Dbb)


def summarise_replicates(point, reps, units, min_units=MIN_UNITS, max_invalid=0.05):
    """Interval of a statistic from its replicate values (NaN = invalid replicate) with the support / invalid-share withholding rules."""
    reps = np.asarray(reps, np.float64); bad = int((~np.isfinite(reps)).sum())
    return _interval(reps[np.isfinite(reps)], point, {'undefined in replicate': bad}, len(reps), units, min_units, max_invalid=max_invalid)


def ratio_from_replicates(num_point, den_point, num_reps, den_reps, units, min_units=MIN_UNITS, max_invalid=MAX_INVALID_RATIO):
    """Ratio with the R1-2 eligibility: point denominator > 0, denominator lower bound > 0, replicate denominators <= 0 counted invalid and
    the interval withheld above max_invalid; signed parts always returned."""
    signed = dict(numerator=float(num_point), denominator=float(den_point))
    if not den_point > 0: return dict(estimate=None, lo=None, hi=None, status='withheld', reason=f'denominator not positive ({den_point:+.6g})', units=units, **signed)
    nr, dr = np.asarray(num_reps, np.float64), np.asarray(den_reps, np.float64); fin = np.isfinite(nr) & np.isfinite(dr)
    if fin.any() and float(np.quantile(dr[fin], 0.025)) <= 0: return dict(estimate=None, lo=None, hi=None, status='withheld', reason='denominator interval includes zero (unstable ratio)', units=units, **signed)
    okr = fin & (dr > 0); inv = {'undefined in replicate': int((~fin).sum()), 'denominator <= 0 in replicate': int((fin & (dr <= 0)).sum())}
    return _interval(nr[okr] / dr[okr], float(num_point) / float(den_point), inv, len(nr), units, min_units, signed, max_invalid=max_invalid)
