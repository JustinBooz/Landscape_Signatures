"""G2 sizing v2 (a20; Codex a19 review A19-C1). Supersedes the sizing functions of `g2_plan` (frozen unchanged in generations/a19) for every later
G2-V decision; the G2-D keys and caps (sized by g2_plan.metadata_caps) are unchanged.

What changed:
  * `views_needed` is an EXACT minimum: P(Binomial(n, p) >= target) is nondecreasing in n, so a doubling bracket and a binary search give the
    smallest n. g2_plan.views_needed advanced by n // 200 and could overshoot the minimum by up to that step.
  * Every probability here is a HEURISTIC under a WORKING MODEL: views are treated as independent Bernoulli trials with a common rate. Views
    are not independent: they come in whole dependence groups (captures, components, 15 m links), and the validation acquires whole groups. So a
    "95 %" here is conditional on the working model, not a verified 95 % assurance for whole-group acquisition, and nothing here claims independent
    encounters from views. The d3 minima are never weakened.
  * Group-level evidence is kept and used. For the development diagnostic outcomes, the per-group (ok, n) counts give a ratio estimate, a
    cluster-robust (between-group) variance, the design effect deff = cluster variance / binomial variance (floored at 1: never better than
    independent) and an effective sample size n / deff.
      - The lower bound used is the smaller of the per-view Wilson bound and the Wilson bound at the effective sample size.
      - Views needed are the larger of the exact binomial minimum and the deff-inflated normal requirement n p - z sqrt(deff n p (1 - p)) >= target.
    These remain heuristics: the between-group variance of development groups stands in for that of the validation groups.
  * TA observations per capture pair: the cluster-robust ratio of per-group observations to capture pairs. Its lower bound is the smaller of the
    Garwood bound on the effective count and the normal cluster bound."""
import math
import numpy as np, pandas as pd
from scipy.stats import binom, chi2, norm
from . import g2_plan as G2

FACES = G2.FACES
WORKING_MODEL = ('heuristic working model: views treated as independent Bernoulli trials with a common rate; whole-group dependence is NOT modelled beyond the measured design effect; '
                 'a stated probability is conditional on this model and is not a verified guarantee for whole-group acquisition')


def views_needed_exact(p, target, conf=0.95, n_max=1_000_000):
    """The smallest n with P(Bin(n, p) >= target) >= conf under the working model (None when p <= 0 or beyond n_max)."""
    if p <= 0 or target <= 0: return None if p <= 0 else 0
    f = lambda n: binom.sf(target - 1, n, p) >= conf
    lo, hi = target - 1, max(target, int(math.ceil(target / p)))
    while not f(hi):
        lo, hi = hi, hi * 2
        if hi > n_max: return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid): hi = mid
        else: lo = mid
    return hi


def needed_with_deff(p, target, conf=0.95, deff=1.0):
    """max(exact binomial minimum, smallest n with n p - z sqrt(deff n p (1 - p)) >= target); deff floored at 1."""
    b = views_needed_exact(p, target, conf)
    if b is None: return None
    z = float(norm.ppf(conf)); d = max(1.0, float(deff)); a = z * math.sqrt(d * p * (1 - p))
    s = (a + math.sqrt(a * a + 4 * p * target)) / (2 * p); return max(b, int(math.ceil(s * s)))


def cluster_rate(groups, conf=0.95):
    """groups: [(ok, n)] per dependence group. Ratio estimate, cluster-robust variance, design effect (>= 1), effective n, bounds."""
    g = [(int(k), int(n)) for k, n in groups if int(n) > 0]; G = len(g); K = sum(k for k, _ in g); N = sum(n for _, n in g)
    if N == 0: return dict(groups=G, ok=0, views=0, p_hat=None, deff=None, n_eff=0.0, wilson_views=0.0, wilson_effective=0.0, lower=0.0, group_rates=dict(), model=WORKING_MODEL)
    p = K / N; binvar = p * (1 - p) / N
    cvar = (G / (G - 1)) * sum((k - p * n) ** 2 for k, n in g) / N ** 2 if G > 1 else binvar
    deff = max(1.0, cvar / binvar) if binvar > 0 else 1.0; neff = N / deff; z = float(norm.ppf(1 - (1 - conf) / 2))
    wv = G2.wilson_low(K, N, z); we = G2.wilson_low(p * neff, neff, z) if neff > 0 else 0.0; r = [k / n for k, n in g]
    return dict(groups=G, ok=K, views=N, p_hat=round(p, 6), cluster_var=cvar, deff=round(deff, 4), n_eff=round(neff, 2), wilson_views=round(wv, 6), wilson_effective=round(we, 6), lower=round(min(wv, we), 6),
                group_rates=dict(min=round(min(r), 4), q25=round(float(np.quantile(r, 0.25)), 4), median=round(float(np.median(r)), 4), q75=round(float(np.quantile(r, 0.75)), 4), max=round(max(r), 4)), model=WORKING_MODEL)


def cluster_count_rate(groups, conf=0.95):
    """groups: [(observations, capture_pairs)] per group. Observations per capture pair: ratio, cluster-robust variance, design effect against the
    Poisson working model, Garwood bound on the effective count, normal cluster bound; lower = the smaller."""
    g = [(int(o), int(c)) for o, c in groups if int(c) > 0]; G = len(g); O = sum(o for o, _ in g); C = sum(c for _, c in g)
    if C == 0: return dict(groups=G, observations=0, capture_pairs=0, rate=None, deff=None, lower=0.0, model=WORKING_MODEL)
    r = O / C; pvar = r / C; cvar = (G / (G - 1)) * sum((o - r * c) ** 2 for o, c in g) / C ** 2 if G > 1 else pvar
    deff = max(1.0, cvar / pvar) if pvar > 0 else 1.0; oeff = O / deff; z = float(norm.ppf(1 - (1 - conf) / 2))
    gar = (float(chi2.ppf((1 - conf) / 2, 2 * oeff) / 2) / (C / deff)) if oeff > 0 else 0.0; nrm = max(0.0, r - z * math.sqrt(cvar))
    return dict(groups=G, observations=O, capture_pairs=C, rate=round(r, 6), deff=round(deff, 4), garwood_effective=round(gar, 6), normal_cluster=round(nrm, 6), lower=round(min(gar, nrm), 6), model=WORKING_MODEL)


def frozen_cap_v2(O, p_floor, meta_low, target, conf):
    p = p_floor * meta_low; n = views_needed_exact(p, target, conf); k, reach, unreach = G2.prefix_for(O, {f: n for f in FACES})
    return dict(p_floor=p_floor, metadata_admission_low=round(meta_low, 4), p_effective=round(p, 4), needed_views_by_face={str(int(f)): n for f in FACES}, reachable_faces=[int(f) for f in reach], unreachable_faces=[int(f) for f in unreach], **G2._at(O, k),
                model=WORKING_MODEL, statement='the frozen maximum list for review; a working-model planning number, not an assurance; G2-V uses only a prefix of it, fixed by v_prefix_v2 from development outcomes')


def sizing_table_v2(O, rates, meta_low, target, conf):
    rows = []
    for name, p in rates:
        n = views_needed_exact(p * meta_low, target, conf); k, reach, unreach = G2.prefix_for(O, {f: n for f in FACES})
        rows.append(dict(scenario=name, p=round(p, 4), p_effective=round(p * meta_low, 4), views_needed_per_face=n, unreachable_faces=[int(f) for f in unreach], **G2._at(O, k)))
    return dict(rows=rows, model=WORKING_MODEL)


def v_prefix_v2(O, dev, cap_groups, ta, target=100, conf=0.95):
    """The PREDECLARED G2-V size rule (supersedes g2_plan.v_prefix). `dev` (G2-D / G2-DX outcomes only, per DEPENDENCE GROUP):
      dev['faces'][face] = [(estimator_ok, verified_views)], dev['meta'] = [(admitted_records, keys)], dev['ta'][face] = [(observations, capture_pairs)].
    Per face: p_low = cluster-aware lower bound of the estimator-ok rate x lower bound of the metadata admission rate; views needed =
    needed_with_deff(p_low, target, conf, deff). TA: needed capture pairs from the cluster-aware lower bounds of observations per capture pair.
    The prefix is the smallest whole-group prefix of the frozen order within the cap reaching every face reachable within it. It depends only on
    development outcomes and metadata counts, never on validation outcomes, and it can only shrink the frozen maximum."""
    O = O.iloc[:cap_groups]; meta = cluster_rate(dev['meta'], conf); mlow = meta['lower']; fr = {f: cluster_rate(dev['faces'][f], conf) for f in FACES}
    need = {f: (needed_with_deff(fr[f]['lower'] * mlow, target, conf, fr[f]['deff'] or 1.0) if fr[f]['lower'] * mlow > 0 else None) for f in FACES}
    tr = {f: cluster_count_rate(dev['ta'][f], conf) for f in FACES}; rl = {f: tr[f]['lower'] for f in FACES}
    per = [ta['min_pairs_per_face'] / rl[f] if rl[f] > 0 else math.inf for f in FACES]; tot = ta['min_pairs'] / sum(rl.values()) if sum(rl.values()) > 0 else math.inf; tneed = max(per + [tot])
    k, reach, unreach = G2.prefix_for(O, need, tneed)
    return dict(estimator_ok={str(int(f)): fr[f] for f in FACES}, metadata_admission=meta, needed_views={str(int(f)): v for f, v in need.items()}, ta={str(int(f)): tr[f] for f in FACES},
                ta_needed_capture_pairs=(None if tneed is math.inf else int(math.ceil(tneed))), reachable_faces=[int(f) for f in reach], unreachable_faces=[int(f) for f in unreach], **G2._at(O, k), proceed=bool(k > 0),
                model=WORKING_MODEL, rule='predeclared (g2_sizing.v_prefix_v2): cluster-aware development lower bounds -> exact binomial minimum and deff-inflated normal requirement per face; cluster-aware TA rate bounds -> capture pairs; smallest whole-group prefix of the frozen order within the cap')
