"""Stage `prep_a27` (a27; Codex a26 review, A26-P1). CPU only, existing metadata and results only: no pixel, no request, no GPU, no exposure or
authorization registration.

1. G2-V sizing under uncertainty. This replaces the a26 population-limit and no-finite-path claims.
   - The frozen G2-V rule is re-evaluated unchanged from the executed G2-DX outcomes and must equal the a25 record: v_prefix_v2 at the frozen
     cap, plus the reading-selection-v2 margin and winner cap. It stays FAILED, so the proposed G2-V tranche is not released under it.
   - Beside it, conditional forecasts under stated working models (never a certification, never a threshold change):
       * TE: the worst-face margin under a dependence-group bootstrap of the executed panel, at the panel's size and larger, conditional on a
         population like this panel. Also by recorded-tilt stratum, a metadata covariate: every stratum is reported, exploratory, never a
         selection;
       * estimator-ok views per face at the frozen cap: Beta posterior predictive with the design-effect sample size;
       * TA observations per face: Gamma-Poisson predictive with the measured design effect, faces treated as independent.
   - A zero lower bound means the frozen rule cannot certify a finite tranche. It does not mean the yield is zero.
2. Fresh development inventory over whole closure groups of the accepted a14 closure.
   - The classes are recomputed against the CURRENT exposure history and checked equal to a14 (newly exposed units only inside the T1b
     reservation); the frozen G2-V order is recomputed and checked equal to a19.
   - Each group is classed as: protected (quarantine, exposed, eval-held, role, reservation); held by G2-V at its frozen cap; the order tail
     beyond the cap; or outside the order.
   - Per group: Google producer captures with a provenance-verified view in a positive own block; existing admitted metadata records (P1 screen,
     P4, G2-D); and dependence-unit disjointness from every other group (complete closure).
3. A proposed development metadata tranche (G2-D2) from a predeclared rule, with exact keys, caps and an authorization proposal. It is PROPOSED,
   not registered, and nothing is requested. Also the next concrete plan.
   - The size comes from a conditional forecast: add a candidate tranche to the executed development outcomes, draw its outcomes from the
     predictives, and apply the UNCHANGED sizing formulas at the FROZEN cap (design effects held at their measured values). The forecast is the
     share of draws in which those formulas would certify a G2-V within the cap.
   - The vectorised formulas are checked against the frozen outcome on the existing data before use."""
import json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from scipy.stats import binom, chi2, norm
from . import common as CO, exposure as EX, prep_a14 as PA14, prep_a19 as PA19, g2_plan as G2, g2_sizing as GS, g2_dev as GD, google_ta as GT

STAGE = 'prep_a27'
OUTPUTS = dict(sizing='sizing.json', te_residuals='te_residuals.parquet', groups='groups.parquet', dev_keys='dev_keys.parquet', dev_plan='dev_plan.json', summary='summary.json')
CODE = {**PA19.CODE, **GD.CODE, 'acquisition/prep_a27.py': CO.HERE / 'prep_a27.py'}
PACKAGES = tuple(dict.fromkeys(PA19.PACKAGES + GD.PACKAGES))
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACES = G2.FACES
DIST_BANDS = {'2-6m': (2.0, 6.0), '6-10m': (6.0, 10.0), '10-15m': (10.0, 15.0)}
FORECAST_MODEL = ('conditional working model, not a certification: the development panel is treated as a sample from the population the forecast '
                  'refers to; dependence is represented only by resampling whole dependence groups (TE) or by the measured design effect (rates); '
                  'faces are treated as independent in the joint TA probability; Jeffreys-type priors (+0.5)')


def _canon(x): return json.loads(json.dumps(x, default=CO.MC._default))


# ------------------------------------------------------------------------------------------------------------------------ authentication
def authenticate(recipe):
    p = recipe['prep27']; bp = Path(p['base19']['path'])
    if CO.sha(bp) != p['base19']['sha256']: raise RuntimeError('the a19 preparation recipe differs from its pin: refused')
    base = CO.load_json(bp); paths, ident = PA19.authenticate(base); ident['base19'] = p['base19']['sha256']
    for k, pin in p['records'].items():
        q, i = PA14.accepted_record(pin, k); paths.update({f'{k}.{o}': v for o, v in q.items()}); ident[k] = i
    gp = Path(p['g2dx_recipe']['path'])
    if CO.sha(gp) != p['g2dx_recipe']['sha256'] or CO.load_json(p['records']['g2dx']['record']).get('recipe_sha256') != p['g2dx_recipe']['sha256']: raise RuntimeError('the G2-DX execution recipe differs from its pin or from the executed record: refused')
    ident['g2dx_recipe'] = p['g2dx_recipe']['sha256']; return base, paths, ident


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    base, paths, ident = authenticate(recipe); entries, hstate = PA14.history_exact(recipe['exposure_history']); inputs = dict(identities=ident, exposure_history=hstate)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, base, recipe, entries, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:3000]); return rec


def compute(paths, base, recipe, entries, log=print):
    prm = recipe['prep27']['params']; gr = CO.load_json(recipe['prep27']['g2dx_recipe']['path'])['g2dx']; d3 = CO.load_json(paths['d3_recipe']); thr = d3['camera']
    O19 = pd.read_parquet(paths['prep_a19.g2v_order']); cap = int(gr['g2v']['cap_groups'])
    if CO.sha(paths['prep_a19.g2v_order']) != gr['g2v']['order_sha256']: raise RuntimeError('the frozen G2-V order differs from the one the G2-DX run used: refused')
    sz, R, ctx = sizing(paths, gr, thr, O19, cap, prm, log)
    G, inv, keys_all = inventory(paths, base, entries, O19, cap, log)
    keys, plan = dev_plan(G, keys_all, sz, ctx, base, prm, cap)
    summ = dict(frozen_g2v_rule=sz['frozen_rule']['status'], te_margin=sz['frozen_rule']['te']['margin_deg'], te_bootstrap_same_size=sz['te']['bootstrap'][0], ta_p_minima_met=sz['ta']['p_minima_met'],
                inventory=inv['counts'], proposed=dict(groups=plan['tranche']['groups'], keys=plan['tranche']['keys'], capture_pairs=plan['tranche']['capture_pairs'], forecast=plan['tranche'].get('forecast'), best=plan['forecast']['best'], status=plan['status']))
    return dict(tables=dict(te_residuals=R, groups=G, dev_keys=keys), json=dict(sizing=sz, dev_plan=dict(plan, inventory=inv), summary=summ))


# ------------------------------------------------------------------------------------------------------------------------ 1. sizing under uncertainty
def te_residuals(T, meta, groups):
    """Per verified estimator-ok view: dependence group, recorded panorama tilt (deg) and the residual magnitude of every TE reading (as te_tables)."""
    names = list(GT.TE_READINGS); rows = []
    for x in T.itertuples(index=False):
        m = meta[x.capture]; d = dict(observation_id=x.observation_id, capture=x.capture, group=groups[x.capture], face=float(x.face_deg),
                                      recorded_tilt_deg=math.degrees(math.hypot(math.remainder(m['pitch_rad'], 2 * math.pi), math.remainder(m['roll_rad'], 2 * math.pi))))
        for i, nm in enumerate(names):
            pp, pr = GT.face_tilt(m['heading_deg'], m['pitch_rad'], m['roll_rad'], x.face_deg, nm); d[f'res_{i}'] = math.hypot(x.est_pitch - pp, x.est_roll - pr)
        rows.append(d)
    return pd.DataFrame(rows), names


def te_select(face, res, min_face_views=5, names=None):
    """reading-selection-v2 on arrays: worst-face median residual per reading over faces with >= min_face_views views; (winner, winner score,
    margin) or None. Ties break by reading name, as in te_tables."""
    wf = []
    for i in range(res.shape[1]):
        f = [float(np.median(res[face == fc, i])) for fc in FACES if (face == fc).sum() >= min_face_views]; wf.append(max(f) if f else None)
    rk = sorted((v, names[k] if names else k, k) for k, v in enumerate(wf) if v is not None)
    return (rk[0][2], rk[0][0], rk[1][0] - rk[0][0]) if len(rk) >= 2 else None


def te_bootstrap(R, n_res, sel, m, nb, rng, winner=0):
    """Resample m whole dependence groups with replacement, nb times; share of resamples the frozen selection would accept, margin quantiles."""
    gs = sorted(R.group.unique()); idx = {g: np.flatnonzero(R.group.values == g) for g in gs}; face = R.face.values; res = R[[f'res_{i}' for i in range(n_res)]].values; out = []; nm = list(GT.TE_READINGS)[:n_res]
    for _ in range(nb):
        ii = np.concatenate([idx[g] for g in rng.choice(gs, size=m, replace=True)]); x = te_select(face[ii], res[ii], names=nm); out.append(x if x else (None, None, None))
    o = pd.DataFrame(out, columns=['w', 'b', 'mg']); ok = (o.w == winner) & (o.b <= float(sel['max_median_deg'])) & (o.mg >= float(sel['margin_deg']))
    return dict(groups=int(m), resamples=int(nb), margin_q05=round(float(o.mg.quantile(0.05)), 4), margin_median=round(float(o.mg.median()), 4), margin_q95=round(float(o.mg.quantile(0.95)), 4),
                share_frozen_rule_selects=round(float(ok.mean()), 4), share_winner_applied=round(float((o.w == winner).mean()), 4))


def est_ok_predictive(fr, mr, N, target, nd, rng):
    if not fr['views'] or N <= 0: return None
    p = rng.beta(fr['p_hat'] * fr['n_eff'] + 0.5, (1 - fr['p_hat']) * fr['n_eff'] + 0.5, nd); m = rng.beta(mr['p_hat'] * mr['n_eff'] + 0.5, (1 - mr['p_hat']) * mr['n_eff'] + 0.5, nd); q = p * m
    x = rng.normal(N * q, np.sqrt(np.maximum(N * q * (1 - q) * float(fr['deff']), 1e-12))); return dict(views_at_cap=int(N), point_expected=round(N * fr['p_hat'] * mr['p_hat'], 1), p_at_least_target=round(float((x >= target).mean()), 4))


def ta_draws(tr, N, nd, rng):
    """Gamma-Poisson predictive of TA observations at N capture pairs, from (observations O, capture pairs C, design effect)."""
    d = float(tr['deff'] or 1.0); lam = rng.gamma(tr['observations'] / d + 0.5, d / tr['capture_pairs'], nd); mu = lam * N
    return rng.poisson(mu) if d <= 1.0 + 1e-9 else rng.negative_binomial(np.maximum(mu / (d - 1.0), 1e-12), 1.0 / d)


def ta_probability(trs, N, per_face, total, nd, rng):
    X = np.stack([ta_draws(trs[f], N, nd, rng) for f in FACES]); return float(((X >= per_face).all(axis=0) & (X.sum(axis=0) >= total)).mean())


def raw_count(groups):
    """Unrounded g2_sizing.cluster_count_rate quantities: totals, the measured variance ratio cvar / pvar (unfloored) and the design effect (floored at 1)."""
    g = [(int(o), int(c)) for o, c in groups if int(c) > 0]; G = len(g); O = sum(o for o, _ in g); C = sum(c for _, c in g); r = O / C; pvar = r / C
    cvar = (G / (G - 1)) * sum((o - r * c) ** 2 for o, c in g) / C ** 2 if G > 1 else pvar; ratio = cvar / pvar if pvar > 0 else 1.0
    return dict(O=O, C=C, ratio=ratio, deff=max(1.0, ratio))


def raw_rate(groups):
    """Unrounded g2_sizing.cluster_rate quantities: totals and the design effect (floored at 1)."""
    g = [(int(k), int(n)) for k, n in groups if int(n) > 0]; G = len(g); K = sum(k for k, _ in g); N = sum(n for _, n in g); p = K / N; binvar = p * (1 - p) / N
    cvar = (G / (G - 1)) * sum((k - p * n) ** 2 for k, n in g) / N ** 2 if G > 1 else binvar; return dict(K=K, N=N, deff=max(1.0, cvar / binvar) if binvar > 0 else 1.0)


def ta_lower_vec(O, C, deff, ratio, conf):
    """g2_sizing.cluster_count_rate's lower bound on pooled totals, the measured ratios held fixed: Garwood on O / deff, normal with cvar = ratio * r / C."""
    z = float(norm.ppf(1 - (1 - conf) / 2)); r = O / C; oeff = O / deff
    gar = np.where(oeff > 0, chi2.ppf((1 - conf) / 2, 2 * np.maximum(oeff, 1e-300)) / 2 / (C / deff), 0.0); nrm = np.maximum(0.0, r - z * np.sqrt(ratio * r / C)); return np.minimum(gar, nrm)


def _wilson_vec(k, n, z):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(np.maximum(p * (1 - p) / n + z * z / (4 * n * n), 0.0)); return np.maximum(0.0, (c - r) / d)


def est_lower_vec(K, N, deff, conf):
    """g2_sizing.cluster_rate's lower bound on pooled totals with the design effect held fixed (n_eff = N / deff)."""
    z = float(norm.ppf(1 - (1 - conf) / 2)); neff = N / deff; return np.minimum(_wilson_vec(K, N, z), _wilson_vec(K / N * neff, neff, z))


def est_certifies(lower, mlow, N, target, conf, deff):
    """needed_with_deff(lower * mlow, target, conf, deff) <= N, exactly: P(Bin(N, p) >= target) >= conf and N p - z sqrt(deff N p (1 - p)) >= target."""
    p = np.asarray(lower) * float(mlow); z = float(norm.ppf(conf)); d = max(1.0, float(deff))
    return (p > 0) & (binom.sf(target - 1, N, p) >= conf) & (N * p - z * np.sqrt(d * N * p * (1 - p)) >= target)


def ta_certifies(lowers, C, per_face, total):
    """v_prefix_v2's TA requirement max(per_face / lower_f, total / sum lower) <= C."""
    L = np.stack([np.asarray(lowers[f], float) for f in FACES]); return (L >= per_face / C).all(axis=0) & (L.sum(axis=0) >= total / C)


def certify_forecast(ctx, add_pairs, add_views, cap_pairs=None, cap_views=None):
    """Share of predictive draws in which the UNCHANGED sizing formulas would certify a G2-V (TA and every face). The formulas are applied to
    the executed development outcomes pooled with a development tranche of add_pairs capture pairs and add_views[f] producer views. The G2-V
    capacity is the FROZEN cap by default; cap_pairs / cap_views give another capacity (a forecast for a separately reviewed re-sized G2-V,
    never the frozen rule)."""
    nd, rng = ctx['nd'], ctx['rng']; lt = {}; cp = ctx['pairs_at_cap'] if cap_pairs is None else int(cap_pairs); cv = ctx['views_at_cap'] if cap_views is None else cap_views
    for f in FACES:
        t, q = ctx['trs'][f], ctx['raw_ta'][f]; X = ta_draws(t, add_pairs, nd, rng) if add_pairs > 0 else np.zeros(nd); lt[f] = ta_lower_vec(q['O'] + X, float(q['C'] + add_pairs), q['deff'], q['ratio'], ctx['conf'])
    ta = ta_certifies(lt, cp, ctx['pf'], ctx['tot']); est = {}
    for f in FACES:
        fr, q = ctx['frs'][f], ctx['raw_est'][f]; V = int(add_views.get(f, 0)); d = q['deff']
        if V > 0:
            p = rng.beta(fr['p_hat'] * fr['n_eff'] + 0.5, (1 - fr['p_hat']) * fr['n_eff'] + 0.5, nd); Xe = np.clip(rng.normal(V * p, np.sqrt(np.maximum(V * p * (1 - p) * d, 1e-12))), 0, V)
        else: Xe = np.zeros(nd)
        est[f] = est_certifies(est_lower_vec(q['K'] + Xe, float(q['N'] + V), d, ctx['conf']), ctx['mr']['lower'], int(cv[f]), ctx['target'], ctx['conf'], d)
    allf = ta & np.all(np.stack([est[f] for f in FACES]), axis=0)
    return dict(add_capture_pairs=int(add_pairs), add_views={str(int(f)): int(add_views.get(f, 0)) for f in FACES}, capacity=dict(capture_pairs=cp, views={str(int(f)): int(cv[f]) for f in FACES}),
                p_ta=round(float(ta.mean()), 4), p_views={str(int(f)): round(float(est[f].mean()), 4) for f in FACES}, p_certify=round(float(allf.mean()), 4))


def sizing(paths, gr, thr, O19, cap, prm, log):
    res = CO.load_json(paths['g2dx.results']); T = pd.read_parquet(paths['g2dx.tilt']); meta, _, _, _ = GD.g2d_outcome(gr['g2d'])
    Dk = pd.read_parquet(paths['prep_a19.g2d_keys']); groups = dict(zip(Dk.capture, Dk.group)); yl = res['group_yields']
    dev = dict(faces={f: [tuple(x) for x in yl['faces'][str(int(f))]] for f in FACES}, meta=[tuple(x) for x in yl['meta']], ta={f: [tuple(x) for x in yl['ta'][str(int(f))]] for f in FACES})
    aa, mf = thr['absolute_azimuth'], int(thr['tilt']['min_faces'])
    # ---------------------------------------------------------------- the frozen rule, unchanged
    vp = GS.v_prefix_v2(O19, dev, cap, aa, mf); te = GD.te_tables(T, meta, gr['te_selection'])
    if _canon(vp) != res['g2v_prefix'] or _canon(te) != res['te']: raise RuntimeError('the frozen G2-V rule re-evaluated from the executed G2-DX outcomes differs from the a25 record: refused')
    frozen = dict(status='FAILED: the proposed G2-V tranche is not released under its frozen rule (unchanged cap, margin, minima, lower-bound sizing)', prefix=dict(proceed=vp.get('proceed'), groups=vp.get('groups'), needed_views=vp['needed_views'], ta_needed_capture_pairs=vp['ta_needed_capture_pairs'], reachable_faces=vp['reachable_faces'], unreachable_faces=vp['unreachable_faces']),
                  te=dict(selected=te['selected'], best=te['best'], margin_deg=te['margin_deg'], reason=te['reason']), ta=dict(selected=res['ta']['selected'], reason=res['ta']['reason']), reproduced_from='the executed a25 G2-DX outcomes (equal to the a25 record)')
    # ---------------------------------------------------------------- TE under resampling
    R, names = te_residuals(T, meta, groups); n_res = len(names); winner = names.index(next(k for k in names if k.startswith('applied')))
    full = te_select(R.face.values, R[[f'res_{i}' for i in range(n_res)]].values, names=names)
    if full[0] != names.index(te['best']) or abs(full[2] - te['margin_deg']) > 1e-3: raise RuntimeError('the residual table does not reproduce the frozen TE selection: refused')
    rng = np.random.default_rng(int(prm['seed'])); ng = int(R.group.nunique()); nb = int(prm['bootstrap_resamples'])
    boot = [te_bootstrap(R, n_res, gr['te_selection'], ng * k, nb, rng, winner) for k in prm['bootstrap_size_multipliers']]
    strata = []
    for t in prm['tilt_strata_deg']:
        Sx = R[R.recorded_tilt_deg >= float(t)]; x = te_select(Sx.face.values, Sx[[f'res_{i}' for i in range(n_res)]].values, names=names) if len(Sx) else None; g_ = int(Sx.group.nunique())
        strata.append(dict(min_recorded_tilt_deg=float(t), views=int(len(Sx)), captures=int(Sx.capture.nunique()), groups=g_, views_by_face={str(int(f)): int((Sx.face == f).sum()) for f in FACES},
                           panel=dict(winner=names[x[0]] if x else None, winner_worst_face=round(x[1], 4) if x else None, margin=round(x[2], 4) if x else None),
                           bootstrap=[te_bootstrap(Sx, n_res, gr['te_selection'], g_ * k, nb, rng, winner) for k in (1, 2)] if g_ >= int(prm['min_stratum_groups']) else None))
    tq = R.drop_duplicates('capture').recorded_tilt_deg
    te_out = dict(panel=dict(views=int(len(R)), captures=int(R.capture.nunique()), groups=ng, recorded_tilt_deg_quantiles={str(q): round(float(tq.quantile(q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}), bootstrap=boot, by_recorded_tilt=strata,
                  reading='conditional on a population like this panel: the margin of a same-size panel varies (bootstrap 90 % interval in `bootstrap[0]`), so 0.898 is one realisation, not a population value. The share of larger resamples the frozen rule accepts falls because '
                          'this panel\'s plug-in margin is below 1.0; that is a statement about resampling this panel, not a population limit. Strata are a metadata covariate (recorded panorama tilt): low-tilt captures give the readings almost no separation; every '
                          'stratum is reported, none is selected, and none changes the frozen outcome',
                  model=FORECAST_MODEL)
    # ---------------------------------------------------------------- estimator-ok and TA predictives
    nd = int(prm['predictive_draws']); mr = GS.cluster_rate(dev['meta']); tgt = mf; atcap = O19.iloc[cap - 1]
    est = {str(int(f)): est_ok_predictive(GS.cluster_rate(dev['faces'][f]), mr, int(atcap[f'cum_views_{int(f)}']), tgt, nd, rng) for f in FACES}
    trs = {f: GS.cluster_count_rate(dev['ta'][f]) for f in FACES}; pf, tot = int(aa['min_pairs_per_face']), int(aa['min_pairs'])
    at = {k: round(ta_probability(trs, int(n), pf, tot, nd, rng), 4) for k, n in (('frozen_cap', atcap.cum_capture_pairs), ('whole_order', O19.cum_capture_pairs.iloc[-1]))}
    Mt = pd.read_parquet(paths['g2dx.matches']); Mt['admitted'] = Mt.ok & (Mt.n_inl >= int(aa['min_inliers'])) & (Mt.cy.abs() <= 0.5)
    Mt['band'] = [next((k for k, (lo, hi) in DIST_BANDS.items() if lo <= d_ < hi or (hi == 15.0 and d_ == hi)), 'outside') for d_ in Mt.dist_m]
    adm = {b_: dict(pairs=int((Mt.band == b_).sum()), admitted=int(Mt[Mt.band == b_].admitted.sum())) for b_ in DIST_BANDS}
    if sum(v['admitted'] for v in adm.values()) != int(res['admitted_pairs']): raise RuntimeError('the admitted pairs recomputed from the match records differ from the a25 record: refused')
    ta_out = dict(admission_by_distance=dict(bands=adm, statement='descriptive: 11 admissions among 595 dependent pairs; most Google capture pairs lie 8 - 15 m apart, where matching rarely reaches the inlier minimum; no rate is inferred from it and the frozen pair source (2 - 15 m) is unchanged'),
                  rates={str(int(f)): dict(observations=trs[f]['observations'], capture_pairs=trs[f]['capture_pairs'], rate=trs[f]['rate'], deff=trs[f]['deff'], frozen_lower=trs[f]['lower'],
                                          point_capture_pairs_for_min=(int(math.ceil(pf / trs[f]['rate'])) if trs[f]['rate'] else None)) for f in FACES},
                  minima=dict(per_face=pf, total=tot), p_minima_met=at, p_minima_met_statement='share of predictive draws in which the G2-V observations themselves, at the frozen cap / over the whole order, would reach the minima',
                  reading=f'the frozen rule uses cluster-aware LOWER bounds; faces {[int(f) for f in FACES if not trs[f]["lower"]]} have lower bound 0, so that rule cannot certify any finite tranche. That does not make the yield zero or the order insufficient: '
                          'under the working model the stated probabilities follow from the observed rates and their uncertainty', model=FORECAST_MODEL)
    frs = {f: GS.cluster_rate(dev['faces'][f]) for f in FACES}; conf = 0.95; raw_ta = {f: raw_count(dev['ta'][f]) for f in FACES}; raw_est = {f: raw_rate(dev['faces'][f]) for f in FACES}
    ctx = dict(trs=trs, frs=frs, raw_ta=raw_ta, raw_est=raw_est, mr=mr, views_at_cap={f: int(atcap[f'cum_views_{int(f)}']) for f in FACES}, pairs_at_cap=int(atcap.cum_capture_pairs), pf=pf, tot=tot, target=tgt, conf=conf, nd=nd, rng=rng,
               R=R, n_res=n_res, winner=winner, sel=gr['te_selection'], dev_groups=len(dev['meta']), te_groups=ng)
    # the vectorised unchanged formulas must reproduce the frozen outcome on the existing data
    for f in FACES:
        q, e = raw_ta[f], raw_est[f]
        if abs(float(ta_lower_vec(np.array([q['O']], float), float(q['C']), q['deff'], q['ratio'], conf)[0]) - trs[f]['lower']) > 1e-6: raise RuntimeError('the vectorised TA bound differs from g2_sizing: refused')
        lo = float(est_lower_vec(np.array([e['K']], float), float(e['N']), e['deff'], conf)[0])
        if abs(lo - frs[f]['lower']) > 1e-6: raise RuntimeError('the vectorised estimator-ok bound differs from g2_sizing: refused')
        nv = vp['needed_views'][str(int(f))]; ok = bool(est_certifies(np.array([lo]), mr['lower'], ctx['views_at_cap'][f], tgt, conf, e['deff'])[0])
        if ok != (nv is not None and nv <= ctx['views_at_cap'][f]): raise RuntimeError('the vectorised views rule differs from needed_with_deff at the cap: refused')
    tl = {f: np.array([trs[f]['lower']]) for f in FACES}
    if bool(ta_certifies(tl, ctx['pairs_at_cap'], pf, tot)[0]) != (vp['ta_needed_capture_pairs'] is not None and vp['ta_needed_capture_pairs'] <= ctx['pairs_at_cap']): raise RuntimeError('the vectorised TA rule differs from v_prefix_v2 at the cap: refused')
    return dict(schema='a27-g2v-sizing-uncertainty-v1', frozen_rule=frozen, te=te_out, estimator_ok=dict(target_views_per_face=tgt, per_face=est, model=FORECAST_MODEL), ta=ta_out,
                supersedes=dict(record='a26_g2v_sizing_audit.json', withdrawn=['tilt_margin_bound.reading (population limit near 0.9 deg)', 'conclusion.finite_path_in_existing_data = false', 'the "infinite" / "more than the whole order" wording for zero / small lower bounds'],
                                kept=['every frozen threshold, cap and component split', 'the unmet fields as frozen-rule outcomes', 'the population and provider-outcome counts'])), R, ctx


# ------------------------------------------------------------------------------------------------------------------------ 2. fresh development inventory
def inventory(paths, base, entries, O19, cap, log):
    pr = base['prep19']; S_ = pd.read_parquet(paths['settings_plan.settings']); sset = set(S_.setting.astype(int))
    capt = pd.read_parquet(paths['m6.captures'], columns=['capture', 'provider', 'split', 'setting', 'group', 'e', 'n', 'm6_component', 'm6_quarantined']).rename(columns={'group': 'm6_group'})
    OP = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols'])
    closure = EX.Closure(capt.capture, capt.m6_component, capt.e, capt.n, float(pr['exposure_link_radius_m']), CO.M6_MANIFEST[:12]); exp_units = set().union(*[set(e['units']) for e in entries])
    Gc = capt[['capture', 'provider', 'split', 'setting', 'm6_component', 'e', 'n']].copy(); U = {c_: closure.units(c_, e_, n_) for c_, e_, n_ in Gc[['capture', 'e', 'n']].itertuples(index=False)}
    held_t = set(map(str, prot['represented']['held_out_target_captures'])) | set(map(str, prot['excluded_settings']['held_out_target_captures'])); held_g = set(map(str, prot['represented']['held_out_groups'])) | set(map(str, prot['excluded_settings']['held_out_groups']))
    evp = OP[OP.pair_id.isin(set(prot['represented']['eval']) | set(prot['excluded_settings']['eval']))]
    mem = dict(quarantined=set(capt.capture[capt.m6_quarantined.astype(bool)]), eval_held=held_t | set(evp.context) | set(evp.target) | set(capt.capture[capt.m6_group.astype(str).isin(held_g)]), plan=set(capt.capture[capt.setting.isin(sset)]))
    cu = {k: set().union(*[U[c_] for c_ in v if c_ in U]) if v else set() for k, v in mem.items()}; cu['plan_setting'] = set(cu['plan']); scr = set()
    for r in pd.read_parquet(paths['provider_screen.candidates'])[['provider', 'capture_key', 'e', 'n']].itertuples(index=False):
        if pd.notna(r.e) and pd.notna(r.n): scr |= closure.units(f'{r.provider}:{r.capture_key}', float(r.e), float(r.n))
    cu['plan'] |= scr; cu['plan_screen'] = scr; cu['exposed'] = exp_units
    for k in PA14.CLASSES + ('plan_setting', 'plan_screen'): Gc[k] = [bool(U[c_] & cu[k]) for c_ in Gc.capture]
    G14 = pd.read_parquet(paths['prep_a14.closure_groups']); g14 = G14.set_index('capture').reindex(Gc.capture)
    for k in ('quarantined', 'eval_held', 'plan'):
        if not (g14[k].astype(bool).values == Gc[k].values).all(): raise RuntimeError(f'the recomputed {k} class differs from the accepted a14 class: refused')
    new_exp = Gc.exposed.values & ~g14.exposed.astype(bool).values
    if g14.exposed.astype(bool).values[~Gc.exposed.values].any() or not set(Gc.capture[new_exp]) <= set(G14.capture[G14.reserved_role == 't1b']): raise RuntimeError('exposure changed outside the T1b reservation since a14: refused')
    Gc['bad_role'] = ~Gc.split.isin(['train', 'val']); Gc['group'] = PA14.closure_groups(Gc.capture, Gc.m6_component, Gc[['e', 'n']].to_numpy(float), float(pr['exposure_link_radius_m']))
    if not (g14.group.values == Gc.group.values).all(): raise RuntimeError('the recomputed closure differs from the accepted a14 closure: refused')
    Gc['reserved_role'] = g14.reserved_role.fillna('').values
    # complete closure: no dependence unit belongs to two groups
    owner, shared = {}, set()
    for c_, g_ in zip(Gc.capture, Gc.group):
        for u in U[c_]:
            if owner.setdefault(u, g_) != g_: shared.add(u)
    if shared: raise RuntimeError(f'{len(shared)} dependence units belong to more than one closure group: refused (closure incomplete)')
    GF = PA14.group_flags(Gc, 'group').join(Gc.groupby('group')[['plan_setting', 'plan_screen']].sum()); GF['reserved'] = Gc.groupby('group').reserved_role.agg(lambda s: '|'.join(sorted(set(s) - {''})))
    GF['units'] = Gc.groupby('group').capture.agg(lambda s: len(set().union(*[U[c_] for c_ in s])))
    # Google producer captures (as g2_section), existing admitted records
    LG = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'provider_id', 'generation', 'metadata_json', 'archive_path', 'stored_width', 'stored_height', 'payload_size'], filter=ds.field('provider') == 'google').to_pandas()
    Vw = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_id', 'face_deg', 'block'])
    P = G2.view_provenance(LG); gv = Vw[Vw.provider == 'google'][['observation_id', 'source_capture_group', 'face_deg']].merge(P[['observation_id', 'provider_id', 'provenance_ok']], on='observation_id', how='left'); gv['provenance_ok'] = gv.provenance_ok.fillna(False).astype(bool)
    pf = gv[gv.provenance_ok].groupby('source_capture_group').face_deg.apply(lambda s: frozenset(s)).to_dict(); pid = gv.drop_duplicates('source_capture_group').set_index('source_capture_group').provider_id.to_dict()
    V = pd.read_parquet(paths['m6.views'], columns=['split', 'block']); bl = V.groupby('block').split.agg(lambda s: sorted(set(s))); positive = {b for b, r in bl.items() if len(r) == 1 and r[0] in ('train', 'val')}
    K4 = pd.read_parquet(paths['p4_plan.keys']); rep = CO.load_json(paths['p4_refresh.report']); okrec = {x['capture'] for x in rep['items'] if x.get('admitted_record')}
    gg = Gc[Gc.provider == 'google'][['capture', 'split', 'group', 'reserved_role', 'e', 'n', 'quarantined']].copy(); gg['provider_id'] = gg.capture.map(pid).astype(str); gg['prov_faces'] = gg.capture.map(lambda c: pf.get(c, frozenset())); gg['prov_views'] = gg.prov_faces.map(len)
    gg['refreshed'] = gg.capture.isin(okrec); gg['block'] = [f'{int(math.floor(e / 500))}:{int(math.floor(n / 500))}' for e, n in zip(gg.e, gg.n)]; gg['block_positive'] = gg.block.isin(positive)
    # the frozen order, recomputed under the current history, must equal a19
    g = pr['g2']; cohort_groups = sorted(set(K4[K4.admitted & (K4.scope == 'fresh_validation_cohort')].group)); excl_groups = sorted(set(K4[~K4.admitted & (K4.scope == 'fresh_validation_cohort')].group) - set(cohort_groups))
    resv = set(Gc.group[Gc.reserved_role != '']); pool_groups = sorted(set(GF.index[GF.allocatable_validation]) - resv); gv_ = gg[gg.block_positive].copy()
    O = G2.validation_order(gv_, cohort_groups, pool_groups, g['seed'], GF['captures'].to_dict(), g['pair_min_m'], g['pair_max_m'])
    try: pd.testing.assert_frame_equal(O.reset_index(drop=True), O19.reset_index(drop=True), check_dtype=False)
    except AssertionError: raise RuntimeError('the G2-V order recomputed under the current history differs from the frozen a19 order: refused') from None
    # existing admitted Google metadata records (by exact provider id): P1 screen observations, P4 refresh, G2-D
    so = pd.read_parquet(paths['provider_screen.observations'], columns=['provider', 'provider_id', 'pitch_rad']); p1 = set(so[(so.provider == 'google') & so.pitch_rad.notna()].provider_id.astype(str))
    g2d = {x['capture'] for x in CO.load_json(paths['g2_refresh.report'])['items'] if x.get('admitted_record')}
    gg['existing_record'] = np.select([gg.capture.isin(g2d), gg.refreshed, gg.provider_id.isin(p1)], ['g2d', 'p4', 'p1_screen'], '')
    el = gg[(gg.prov_views > 0) & gg.block_positive]; GF['google_producer_captures'] = el.groupby('group').size(); GF['google_producer_captures'] = GF.google_producer_captures.fillna(0).astype(int)
    for f in FACES: GF[f'views_{int(f)}'] = el[el.prov_faces.map(lambda s, f=f: f in s)].groupby('group').size(); GF[f'views_{int(f)}'] = GF[f'views_{int(f)}'].fillna(0).astype(int)
    xy = el[['e', 'n']].to_numpy(float); gcol = el.group.values; cp, cb = {}, {}
    for i, j in cKDTree(xy).query_pairs(float(g['pair_max_m'])):
        dd = math.hypot(*(xy[i] - xy[j]))
        if gcol[i] == gcol[j] and dd >= float(g['pair_min_m']): cp[gcol[i]] = cp.get(gcol[i], 0) + 1; b_ = next(k for k, (lo, hi) in DIST_BANDS.items() if lo <= dd < hi or (hi == float(g['pair_max_m']) and dd == hi)); cb[(gcol[i], b_)] = cb.get((gcol[i], b_), 0) + 1
    GF['capture_pairs'] = GF.index.map(lambda x: cp.get(x, 0)).astype(int)
    for b_ in DIST_BANDS: GF[f'pairs_{b_}'] = GF.index.map(lambda x, b_=b_: cb.get((x, b_), 0)).astype(int)
    GF['existing_records'] = el[el.existing_record != ''].groupby('group').size(); GF['existing_records'] = GF.existing_records.fillna(0).astype(int)
    rank = dict(zip(O19.group, O19['rank'])); GF['order_rank'] = GF.index.map(lambda x: rank.get(x, -1)).astype(int); GF['excluded_cohort'] = GF.index.isin(set(excl_groups))
    prot_ = (~GF.allocatable_fit) | (GF.reserved != '') | GF.excluded_cohort
    GF['tier'] = np.select([(GF.order_rank >= 0) & (GF.order_rank < cap), prot_, GF.order_rank >= cap, GF.google_producer_captures > 0], ['held_g2v_cap', 'protected', 'order_tail', 'outside_order'], 'no_google_producer_capture')
    GF['why_protected'] = [', '.join(k for k, v in (('quarantined', r.quarantined > 0), ('exposed', r.exposed > 0), ('eval_held', r.eval_held > 0), ('role', r.bad_role > 0), (f'reserved {r.reserved}', r.reserved != ''), ('excluded cohort', r.excluded_cohort)) if v) for r in GF.itertuples()]
    GF = GF.reset_index().rename(columns={'index': 'group'}); GF['group'] = GF['group'].astype(str)
    cnt = {t: dict(groups=int((GF.tier == t).sum()), captures=int(GF[GF.tier == t].captures.sum()), google_producer_captures=int(GF[GF.tier == t].google_producer_captures.sum()), capture_pairs=int(GF[GF.tier == t].capture_pairs.sum()),
                   views={str(int(f)): int(GF[GF.tier == t][f'views_{int(f)}'].sum()) for f in FACES}, pairs_by_distance={b_: int(GF[GF.tier == t][f'pairs_{b_}'].sum()) for b_ in DIST_BANDS}, existing_records=int(GF[GF.tier == t].existing_records.sum()), plan_setting_groups=int(((GF.tier == t) & (GF.plan_setting > 0)).sum()), plan_screen_groups=int(((GF.tier == t) & (GF.plan_screen > 0)).sum()))
           for t in ('protected', 'held_g2v_cap', 'order_tail', 'outside_order', 'no_google_producer_capture')}
    inv = dict(schema='a27-fresh-development-inventory-v1', counts=cnt, closure=dict(groups=int(len(GF)), classes_equal_to_a14=['quarantined', 'eval_held', 'plan'], newly_exposed_captures_since_a14=int(new_exp.sum()), all_in_t1b_reservation=True,
               g2v_order_equal_to_a19=True, shared_units=0, statement='whole groups of the accepted a14 closure; no dependence unit belongs to two groups, so reserving a whole group reserves its complete closure'),
               protected=dict(by_reason={k: int(v) for k, v in pd.Series([w for s in GF[GF.tier == 'protected'].why_protected for w in s.split(', ')]).value_counts().items()}),
               existing_records=dict(p1_screen_google_ids=len(p1), p4_admitted=len(okrec), g2d_admitted=len(g2d), in_fresh_tiers=int(GF[GF.tier.isin(['order_tail', 'outside_order'])].existing_records.sum())),
               outside_order_note='every outside-order group with a Google producer capture carries the plan class through provider-screen candidates (dependence units shared with planned screen captures); development exposure there would expose those planned units, so these groups are inventoried but not proposed',
               t1b_note='the exposed T1b pool is exhausted for development (a26), which does not exhaust other fresh eligible development components: see order_tail')
    keys = el.assign(group=el.group.astype(str)).merge(GF[['group', 'tier', 'order_rank']], on='group')[['capture', 'provider_id', 'group', 'tier', 'order_rank', 'split', 'e', 'n', 'block', 'prov_faces', 'prov_views', 'existing_record']].copy()
    keys['faces'] = keys.prov_faces.map(lambda s: '|'.join(str(int(f)) for f in sorted(s))); keys = keys.drop(columns=['prov_faces'])
    return GF, inv, keys


# ------------------------------------------------------------------------------------------------------------------------ 3. proposed development metadata tranche
def dev_plan(G, keys_all, sz, ctx, base, prm, cap):
    """Predeclared rule (before any metadata): from the END of the frozen G2-V order, whole tail groups in descending rank, leaving the first
    `extension_buffer_groups` ranks after the cap untouched.
    - STAGE 1 is the smallest such set whose capture pairs reach the executed development panel's TA capture pairs, at least doubling the
      development evidence. Keys = every Google producer capture of those groups without an existing admitted record.
    - Every `plan_step_groups` groups, the forecast table reports the share of draws in which the unchanged sizing formulas, applied to the pooled
      development outcomes, would certify a G2-V: within the frozen cap, and within the rest of the order (a re-sized G2-V, a new proposal).
    - Later stages only after a re-forecast from stage-1 outcomes, separately reviewed."""
    buf = int(prm['extension_buffer_groups']); step = int(prm['plan_step_groups']); tgt = float(prm['certify_target_probability'])
    T = G[(G.tier == 'order_tail') & (G.order_rank >= cap + buf)].sort_values('order_rank', ascending=False).reset_index(drop=True); Ord = G[G.order_rank >= 0]
    tot_pairs, tot_views = int(Ord.capture_pairs.sum()), {f: int(Ord[f'views_{int(f)}'].sum()) for f in FACES}
    cpairs, cviews = T.capture_pairs.cumsum().values, {f: T[f'views_{int(f)}'].cumsum().values for f in FACES}; table, k, best = [], None, None
    for n in list(range(step, len(T) + 1, step)) + ([len(T)] if len(T) % step else []):
        add_p, add_v = int(cpairs[n - 1]), {f: int(cviews[f][n - 1]) for f in FACES}
        r = dict(groups=int(n), frozen_cap=certify_forecast(ctx, add_p, add_v), resized_rest_of_order=certify_forecast(ctx, add_p, add_v, tot_pairs - add_p, {f: tot_views[f] - add_v[f] for f in FACES})); table.append(r)
        if best is None or r['resized_rest_of_order']['p_certify'] > best[1]: best = (n, r['resized_rest_of_order']['p_certify'])
    need = max(int(ctx['trs'][f]['capture_pairs']) for f in FACES); k = int(np.argmax(cpairs >= need)) + 1 if len(T) and cpairs[-1] >= need else None
    base_r = dict(frozen_cap=certify_forecast(ctx, 0, {}), whole_order=certify_forecast(ctx, 0, {}, tot_pairs, tot_views)); empty = keys_all.iloc[0:0].assign(order=pd.Series(dtype=int), phase=pd.Series(dtype=str))
    common = dict(forecast=dict(target_probability=tgt, without_tranche=base_r, by_tranche_size=table, best=dict(groups=best[0], p_certify_resized=best[1]) if best else None, model=FORECAST_MODEL,
                                statement='each row adds the predicted outcomes of the last `groups` order groups (outside the buffer) to the executed G2-DX outcomes and applies the unchanged sizing formulas, design effects held at their measured values: '
                                          '`frozen_cap` = within the frozen cap (the frozen G2-V rule; it stays failed whatever this says); `resized_rest_of_order` = within every order group not taken for development, i.e. a G2-V with a larger cap, which would be a NEW proposal for review',
                                reading=f'no split of the existing order reaches the {tgt} target under this model (best {best[1] if best else None} at {best[0] if best else None} groups); that is a statement of uncertainty, not impossibility: the TA rates rest on 22 observations and a fresh development stage changes the forecast'),
                  pool=dict(groups=int(len(T)), capture_pairs=int(T.capture_pairs.sum()), buffer_groups=buf, buffer_ranks=[cap, cap + buf - 1]))
    if k is None: return empty, dict(schema='a27-g2d2-proposal-v1', status='NO TRANCHE PROPOSED: the order tail outside the buffer holds fewer capture pairs than the executed development panel', tranche=dict(groups=0, keys=0, capture_pairs=0), **common)
    fc = dict(groups=k, frozen_cap=certify_forecast(ctx, int(cpairs[k - 1]), {f: int(cviews[f][k - 1]) for f in FACES}), resized_rest_of_order=certify_forecast(ctx, int(cpairs[k - 1]), {f: int(cviews[f][k - 1]) for f in FACES}, tot_pairs - int(cpairs[k - 1]), {f: tot_views[f] - int(cviews[f][k - 1]) for f in FACES}))
    sel = T.iloc[:k]; gs = set(sel.group)
    K = keys_all[keys_all.group.isin(gs) & (keys_all.existing_record == '')].sort_values(['order_rank', 'capture'], ascending=[False, True]).reset_index(drop=True); K.insert(0, 'order', range(len(K))); K['phase'] = 'G2-D2'
    c = base['prep19']['g2']['caps']; att = int(math.ceil(len(K) * (1 + float(c['retry_share'])))); rem = G[(G.tier == 'order_tail') & ~G.group.isin(gs)]
    m = max(2, int(round(k * ctx['te_groups'] / ctx['dev_groups'])))
    te_fc = dict(expected_te_groups=m, same_population=te_bootstrap(ctx['R'], ctx['n_res'], ctx['sel'], m, int(prm['bootstrap_resamples']), ctx['rng'], ctx['winner']),
                 statement='the TE margin is not a size question: under a population like the executed panel the share of fresh panels the frozen rule accepts is low; the fresh panel is an independent replication, and the recorded-tilt strata are predeclared secondary analyses')
    tranche = dict(groups=int(len(sel)), keys=int(len(K)), captures_reserved=int(sel.captures.sum()), units_reserved=int(sel.units.sum()), capture_pairs=int(sel.capture_pairs.sum()), views={str(int(f)): int(sel[f'views_{int(f)}'].sum()) for f in FACES},
                   ranks=dict(min=int(sel.order_rank.min()), max=int(sel.order_rank.max())), existing_records_reused=int(keys_all[keys_all.group.isin(gs) & (keys_all.existing_record != '')].shape[0]), digest=CO.digest(K.capture.tolist()),
                   forecast=dict(frozen_cap=fc['frozen_cap'], resized_rest_of_order=fc['resized_rest_of_order']), te=te_fc)
    caps = dict(requests=len(K), max_attempts=att, per_attempt_bytes=int(c['per_attempt_bytes']), mean_bytes_cap=int(c['mean_bytes_cap']), max_bytes=att * int(c['per_attempt_bytes']), expected_bytes=len(K) * int(c['mean_bytes_cap']),
                deadline_s=float(c['deadline_s']), interval_s=float(c['interval_s']), max_wait_s=float(c['max_wait_s']), wall_forecast_s=round(att * float(c['interval_s']), 1), retry_share=float(c['retry_share']), basis='the a19 G2 caps, unchanged')
    plan = dict(schema='a27-g2d2-proposal-v1', status='PROPOSED (stage 1), not registered; nothing requested; needs review and an explicit release',
                rule=dict(source='the frozen G2-V order tail beyond the cap (seeded, outcome-independent order: the same population as G2-V)', direction='descending rank from the end of the order', extension_buffer_groups=buf, step_groups=step,
                          size=f'STAGE 1: the smallest tail-end whole-group set whose capture pairs reach the executed development panel\'s TA capture pairs ({need}), i.e. at least doubling the development evidence; later stages only after a re-forecast from stage-1 outcomes with the same formulas, separately reviewed',
                          keys='every Google producer capture (provenance-verified view, positive own block) of the selected groups without an existing admitted record',
                          excluded=['held G2-V groups (ranks < cap) and the buffer (cap .. cap + buffer - 1)', 'protected groups', 'outside-order groups (plan class through screen candidates)'], predeclared=True),
                tranche=tranche, caps=caps, remaining_tail=dict(groups=int(len(rem)), capture_pairs=int(rem.capture_pairs.sum()), views={str(int(f)): int(rem[f'views_{int(f)}'].sum()) for f in FACES}),
                authorization=dict(id='predictive-acquisition-a27-g2-d2-development-metadata', tranche='G2', phase='G2-D2', kind='exact-id Google photometa for development', ledger='provider_ledger/g2_d2_development_metadata.jsonl', status='proposed, not registered'),
                role=dict(groups='development (whole groups; every provider capture of each group reserved)', exposure='metadata only: no pixel, no exposure registration; a later pixel development step exposes these units and is reviewed separately',
                          cost='the selected groups leave the G2-V validation population for good; the held cap, the buffer and the remaining tail stay available to a separately reviewed G2-V'),
                g2v_note='a re-sized G2-V (a cap beyond the frozen 586 groups) would be a NEW proposal for review; the frozen G2-V rule, its cap and its failure are kept unchanged',
                next=['review and release G2-D2 (exact keys, caps, new authorization and ledger; network)', 'a separately reviewed G2-DX2 on the historical stored crops of the admitted keys: development exposure registered before the first pixel; predeclared analyses: reading-selection-v2 unchanged on the fresh panel (an independent replication), recorded-tilt strata as predeclared secondary analyses, TA / estimator-ok yields with the cluster-aware bounds',
                      'only then a G2-V proposal sized from the pooled development outcomes, separately reviewed; the frozen G2-V rule stays failed and is not reused'],
                parity_note='G2-P stays FAILED under its criterion; the a27 G2-PJ diagnostic (byte-identical producer-equivalent re-encoding on the 32 crops) is development evidence only; whether historical stored crops may serve G2-DX2 is a reviewer decision', **common)
    return K, plan
