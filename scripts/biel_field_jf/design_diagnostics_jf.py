#!/usr/bin/env python
"""Bounded design diagnostics for the joint visual / geographic field (plan section 3). CPU only; every input read-only; every output a
small JSON under design/diagnostics/ (plus, for `aggregation`, a bounded cell sample on EXTERNAL_2) carrying the code identity, the input
identities, seeds, counts and timings. Target-aware projections and oracles here are LOWER-BOUND DIAGNOSTICS ONLY: never a predictor, a
fitted normalisation for scored rows or an evaluation claim.

  support      (a) fixed-configuration support / quantisation: nearest-atom vs nearest-fit-row distances; per-node oracles (target-aware
               in-sample, and campaign-cross-fitted) over the 4,096 atoms and over an expanded support (atoms + the node's local fit rows);
               the leave-campaign-out local empirical law; the accepted field and its references on the same photographs
  recurring    repeat-campaign recurring contrast of node pairs (campaign-level pairs only, unbiased, negative values kept, single-campaign
               sides UNSUPPORTED) beside the r3 capture-clustered contrast, and the accepted field's expectation of each estimator
  views        (d) capture / view / time variability: photograph-pair distances by relation (same capture other view; same campaign;
               other campaign by time gap and season; other provider) and by separation (other campaigns only)
  capacity     (c) coordinate-field capacity in-sample: per-node in-sample oracles vs the accepted field's in-sample (own campaign code,
               own capture masked) laws at 25 / 50 m
  aggregation  (b) coarse aggregation: 2 x 2 vs 4 x 4 band configurations and image means rebuilt from the retained teacher cells (Q = 64
               row-seeded exterior cells, the cells the fixed targets use; checked against the cached 2 x 2 targets) for the photographs of
               a bounded node sample; recurring contrast relative to within-node cross-campaign dispersion per space
Usage: design_diagnostics_jf.py <subcommand> [--protocol campaign_fold:0] [--nodes N] [--seed S]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_jf import common as C, contrast as K
from biel_field_sc import data as SCDA, stages as SCST, laws as SCLW
from biel_field_ms_r3 import spatial as R3SP, scores as R3S

OUTD = C.WF / 'design' / 'diagnostics'
log = C.logger('jf-diag')


def setup(protocol):
    cfg, rsha = SCST.load_recipe(str(C.SC_RECIPE)); T = SCDA.SCTable(cfg['inputs']['cache'], out=C.SC_OUT, log=log)
    T, pr, ident = SCST.table_and_protocol(cfg, protocol, C.SC_OUT, log, T=T, rsha=rsha); A, am = SCST.load_atoms(C.SC_OUT, protocol)
    return cfg, rsha, T, pr, ident, A, am


def identities(T, pr, am, extra=None):
    return dict(table=T.identity, protocol=pr['protocol'], fit_rows_sha256=pr['fit_rows_sha256'], stop_rows_sha256=pr['stop_rows_sha256'], scored_rows_sha256=pr['scored_rows_sha256'],
                atoms_binding=am['binding'], atoms_npz_sha256=am['atoms_npz_sha256'], sc_recipe_sha256=C.sha_file(C.SC_RECIPE), sc_pooled_sha256=C.sha_file(C.SC_OUT / 'pooled/pooled.json'), **(extra or {}))


def write(name, rec):
    tagp = rec.get('identity', {}).get('protocol'); name = f"{name}_{tagp.replace(':', '_')}" if tagp and name != 'views' else name
    rec.update(code=C.code_hashes(), runtime=C.runtime(), written=C.now(), outer_test_rows_read=0, note='DIAGNOSTIC (bounded, CPU): oracles and target-aware projections are lower bounds, never predictors or evaluation claims')
    C.save_json(OUTD / f'{name}.json', rec); log(f'wrote {OUTD / name}.json')


def sc_rows(protocol):
    """Per-row scores of the accepted run's evaluation of `protocol` (authenticated by its completion record)."""
    from biel_field_sc import release as SCR
    ok, info, c = SCR.authenticate_evaluation(C.SC_OUT, protocol, True)
    if not ok: raise ValueError(f'accepted evaluation of {protocol} refused: {info}')
    with np.load(C.SC_OUT / 'runs' / SCST.tag(protocol) / 'evaluation' / 'rows.npz') as z: return {k: z[k] for k in z.files}


def sc_law(cfg, rsha, protocol, T, A, am, rows, mode, variant='sc'):
    m, st, S = SCST.load_fit(cfg, rsha, protocol, variant, C.SC_OUT, log, T=T, atoms=(A, am)); return SCLW.field_pi(m, T, rows, mode), S


# ------------------------------------------------------------------------------------------------------ simplex oracle (convex)
def oracle_mixture(dbar, D, iters=400, tol=1e-7):
    """argmin over the simplex of f(p) = dbar.p - 1/2 p'Dp (the mean energy score of a constant law over the support against a photograph
    set with mean distances dbar). D is a Euclidean distance matrix (conditionally negative definite), so f is convex on the simplex;
    Frank-Wolfe with exact line search. Returns (p, f(p), iterations)."""
    M = len(dbar); p = np.zeros(M); p[int(np.argmin(dbar))] = 1.0; Dp = D[:, int(np.argmin(dbar))].astype(np.float64).copy()
    f = float(dbar @ p - 0.5 * p @ Dp)
    for it in range(iters):
        g = dbar - Dp; v = int(np.argmin(g)); gap = float(g @ p - g[v])
        if gap < tol: break
        Dv = D[:, v].astype(np.float64); qDq = float(Dv[v] - 2 * (Dv @ p) + p @ Dp)   # (e_v - p)' D (e_v - p) <= 0
        c = -qDq; gq = float(g[v] - g @ p)
        gam = 1.0 if c <= 1e-15 else min(1.0, max(0.0, -gq / c))
        if gam <= 0: break
        p = (1 - gam) * p; p[v] += gam; Dp = (1 - gam) * Dp + gam * Dv; f = float(dbar @ p - 0.5 * p @ Dp)
    return p, f, it + 1


def es_const(p, d, Dp_p):
    """Energy scores of a constant law p against photographs with distances d (S, M) to its support; Dp_p = p'Dp."""
    return d @ p - 0.5 * Dp_p


NODE_LABEL = 'descriptive diagnostic: node-level records, 500 m block resampling only (campaign dependence across nodes not resampled): UNCALIBRATED'


def node_summary(x, blocks, seed):
    r = K.multiway_bootstrap(x, {'block': [blocks]}, n=400, seed=seed); r['calibration'] = NODE_LABEL; return r


def pair_summary(x, bi, bj, ki, kj, seed):
    """Photograph-pair records: dyadic block x campaign-unit product weights (one namespace per factor shared by both photographs)."""
    r = K.multiway_bootstrap(x, {'block': [bi, bj], 'unit': [ki, kj]}, n=400, seed=seed); r['design'] = 'dyadic block x unit product weights (review r1 design; coverage in review_r1_closure_checks.json)'; return r


def campaign_halves(k, g):
    u = np.unique(k); g.shuffle(u); h = set(u[:len(u) // 2].tolist()); return np.array([x in h for x in k])


# ------------------------------------------------------------------------------------------------------ (a) support / quantisation
def cmd_support(a):
    t0 = time.time(); cfg, rsha, T, pr, ident, A, am = setup(a.protocol); g = np.random.default_rng(a.seed); fit, sc = pr['fit'], pr['scored']; unit = pr['unit']
    Db = A['Dpp_bands'].astype(np.float32); near_atom = np.asarray(A['d_bands_scored'], np.float32).min(1)
    samp = np.sort(g.choice(len(sc), min(a.sample, len(sc)), replace=False)); Yq = torch.from_numpy(T.bands(sc[samp])); best = torch.full((len(samp),), float('inf'))
    for s in range(0, len(fit), 16384):
        Yf = torch.from_numpy(T.bands(fit[s:s + 16384])); best = torch.minimum(best, torch.cdist(Yq, Yf).min(1).values)
    near_fit = best.numpy(); log(f'support: nearest fit row for {len(samp)} scored rows ({time.time() - t0:.0f} s)')
    R = sc_rows(a.protocol); pos_sc = np.full(T.n, -1, np.int64); pos_sc[sc] = np.arange(len(sc)); fp = C.load_json(C.FOOTPRINT)
    Si = R3SP.CaptureIndex(T.coords, T.capture, sc, T.campaign, T.provider); Fi = R3SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider)
    Ya_all = T.bands(A['atoms']); out_nodes = {}
    for r in a.radii:
        centres, members, rep = R3SP.lattice_nodes(Si, r, fp, min_captures=a.min_captures)
        ok = [j for j, mm in enumerate(members) if len(np.unique(unit[Si.capture_rows(mm)[0]])) >= 2]; pick = np.sort(g.choice(ok, min(a.nodes, len(ok)), replace=False)) if ok else []
        recs = []
        for j in pick:
            rs, ws = R3SP.sample_members(Si, members[j], a.cap, g); k = unit[rs]; p = pos_sc[rs]; d = np.asarray(A['d_bands_scored'][p], np.float64)
            # target-aware in-sample oracle over the atoms (lower bound) and the campaign-cross-fitted oracle (other campaigns' photographs)
            dbar = (ws[:, None] * d).sum(0); po, fo, _ = oracle_mixture(dbar, Db); Dpo = float(po @ Db.astype(np.float64) @ po)
            half = campaign_halves(k, g); es_x = np.full(len(rs), np.nan)
            for side in (half, ~half):
                if side.all() or (~side).all(): continue
                wtr = ws[~side] / ws[~side].sum(); pt, _, _ = oracle_mixture((wtr[:, None] * d[~side]).sum(0), Db); es_x[side] = es_const(pt, d[side], float(pt @ Db.astype(np.float64) @ pt))
            # expanded support: atoms + fit rows within r of the node centre (<= cap_expand), distances in the fixed band space
            fl = Fi.ball(centres[j][None], r)[0]; fr, fw = Fi.capture_rows(fl)
            if len(fr) > a.cap_expand: fr = fr[np.sort(g.choice(len(fr), a.cap_expand, replace=False))]
            es_in_x = es_cross_x = np.nan
            if len(fr):
                Ya_t = torch.from_numpy(Ya_all); Yl = torch.from_numpy(T.bands(fr)); Ym = torch.from_numpy(T.bands(rs)); Dal = torch.cdist(Ya_t, Yl).numpy(); Dll = torch.cdist(Yl, Yl).numpy()
                Dx = np.block([[Db, Dal], [Dal.T, Dll]]).astype(np.float64)   # the atoms' block is the authenticated precomputed Dpp
                dx = np.concatenate([d, torch.cdist(Ym, Yl).numpy().astype(np.float64)], 1); px, fx, _ = oracle_mixture((ws[:, None] * dx).sum(0), Dx); es_in_x = fx
                ex = np.full(len(rs), np.nan)
                for side in (half, ~half):
                    if side.all() or (~side).all(): continue
                    wtr = ws[~side] / ws[~side].sum(); pt, _, _ = oracle_mixture((wtr[:, None] * dx[~side]).sum(0), Dx); ex[side] = es_const(pt, dx[side], float(pt @ Dx @ pt))
                es_cross_x = float(np.nansum(ws * ex) / ws[np.isfinite(ex)].sum()) if np.isfinite(ex).any() else np.nan
            # leave-campaign-out local empirical law (photographs of the node's OTHER campaigns), pairs of different captures
            Ym = torch.from_numpy(T.bands(rs)).double(); Dmm = torch.cdist(Ym, Ym).numpy(); emp = np.full(len(rs), np.nan); cap = T.capture[rs]
            for i in range(len(rs)):
                o = k != k[i]
                if o.sum() < 2: continue
                wo = ws[o] / ws[o].sum(); Do = Dmm[np.ix_(o, o)]; off = cap[o][:, None] != cap[o][None, :]; Wp = wo[:, None] * wo[None] * off
                emp[i] = float(wo @ Dmm[i, o] - 0.5 * (Wp * Do).sum() / max(Wp.sum(), 1e-12))
            rec = dict(r=float(r), node=int(j), captures=int(len(np.unique(cap))), campaigns=int(len(np.unique(k))), rows=int(len(rs)), oracle_in_atoms=fo, oracle_cross_atoms=float(np.nansum(ws * es_x) / ws[np.isfinite(es_x)].sum()) if np.isfinite(es_x).any() else np.nan,
                       oracle_in_expanded=es_in_x, oracle_cross_expanded=es_cross_x, local_rows=int(len(fr)), empirical_leave_campaign_out=float(np.nansum(ws * emp) / ws[np.isfinite(emp)].sum()) if np.isfinite(emp).any() else np.nan,
                       block=int(T.block[rs[0]]))
            for law in ('sc_pp', 'sc_any', 'sc_shared', 'r3_multires', 'r3_blind', 'blind_provider', 'control'):
                key = f'{law}__es_bands'
                if key in R: rec[law] = float((ws * R[key][p]).sum())
            recs.append(rec)
        out_nodes[str(r)] = dict(lattice=rep, eligible_nodes=int(len(ok)), sampled=int(len(pick)), nodes=recs)
        log(f'support r={r:g}: {len(recs)} nodes ({time.time() - t0:.0f} s)')
    summ = {}
    for r, v in out_nodes.items():
        df = {k: np.array([n[k] for n in v['nodes']], np.float64) for k in v['nodes'][0] if k not in ('r', 'node')} if v['nodes'] else {}
        if not df: continue
        cols = [c for c in ('r3_blind', 'blind_provider', 'r3_multires', 'control', 'sc_any', 'sc_pp', 'sc_shared', 'empirical_leave_campaign_out', 'oracle_cross_expanded', 'oracle_cross_atoms', 'oracle_in_atoms', 'oracle_in_expanded') if c in df]
        summ[r] = {c: node_summary(df[c], df['block'], a.seed) for c in cols}
        summ[r]['gaps'] = dict(sc_pp_minus_oracle_cross_atoms=node_summary(df['sc_pp'] - df['oracle_cross_atoms'], df['block'], a.seed) if 'sc_pp' in df else None,
                               oracle_cross_atoms_minus_expanded=node_summary(df['oracle_cross_atoms'] - df['oracle_cross_expanded'], df['block'], a.seed),
                               oracle_in_atoms_minus_expanded=node_summary(df['oracle_in_atoms'] - df['oracle_in_expanded'], df['block'], a.seed))
    write('support', dict(identity=identities(T, pr, am), seed=a.seed, args=vars(a), seconds=round(time.time() - t0, 1),
                          nearest=dict(atom_all_scored=C.quantiles(near_atom), atom_sample=C.quantiles(near_atom[samp]), fit_row_sample=C.quantiles(near_fit), sample=int(len(samp)),
                                       ratio_atom_over_fit_row_sample=C.quantiles(near_atom[samp] / np.maximum(near_fit, 1e-9))),
                          nodes={r: dict(lattice=v['lattice'], eligible_nodes=v['eligible_nodes'], sampled=v['sampled']) for r, v in out_nodes.items()}, summary=summ,
                          node_records=out_nodes, definitions=dict(oracle_in='target-aware: the best constant law over the support for the node\'s own scored photographs (in-sample lower bound)',
                                                                   oracle_cross='the best constant law over the support fitted to one half of the node\'s campaigns and scored on the other half (and vice versa): a recurring-predictability ceiling for a constant local law',
                                                                   expanded='support = the 4,096 atoms + up to cap_expand fit rows within r of the node centre (real configurations of other campaigns there)',
                                                                   empirical_leave_campaign_out='energy score of the empirical law of the node\'s other-campaign photographs (pairs of different captures)')))


# ------------------------------------------------------------------------------------------------------ recurring contrast
def node_samples(T, idx_rows, unit, r, fp, g, cap, min_captures=2):
    I = R3SP.CaptureIndex(T.coords, T.capture, idx_rows, T.campaign, T.provider); centres, members, rep = R3SP.lattice_nodes(I, r, fp, min_captures=min_captures)
    S = [R3SP.sample_members(I, m, cap, g) for m in members]; return centres, S, rep


def node_pairs(xy, g, max_pairs):
    from scipy.spatial import cKDTree
    n = len(xy); kt = cKDTree(xy); _, nn = kt.query(xy, k=2); pa = np.stack([np.arange(n), nn[:, 1]], 1)
    pr = np.stack([g.integers(0, n, max_pairs), g.integers(0, n, max_pairs)], 1); pr = pr[pr[:, 0] != pr[:, 1]]; pairs = np.unique(np.sort(np.concatenate([pa, pr]), 1), axis=0)
    return pairs[g.choice(len(pairs), max_pairs, replace=False)] if len(pairs) > max_pairs else pairs


NODE_PAIR_DESIGN = ('node-pair records; factors node (both endpoints, one namespace) and the node\'s dominant campaign unit (both endpoints, one namespace); '
                    'certified conservative on overlapping-node known-answer worlds (review_r1_closure_checks.json)')


def node_pair_summary(x, df, sel, seed, stat='mean', den=None):
    fac = {'node': [df['a'][sel], df['b'][sel]], 'unit': [df['dom_a'][sel], df['dom_b'][sel]]}
    r = K.multiway_bootstrap(x, fac, n=400, seed=seed, stat=stat, denominators=den); r['design'] = NODE_PAIR_DESIGN; return r


def block2k(xy, fp): return (np.floor((xy[:, 0] - fp['e_min']) / 2000.0) * 1000 + np.floor((xy[:, 1] - fp['n_min']) / 2000.0)).astype(np.int64)


def cmd_recurring(a):
    t0 = time.time(); cfg, rsha, T, pr, ident, A, am = setup(a.protocol); g = np.random.default_rng(a.seed); sc = pr['scored']; unit = pr['unit']; fp = C.load_json(C.FOOTPRINT)
    laws = {}; pos_sc = np.full(T.n, -1, np.int64); pos_sc[sc] = np.arange(len(sc))
    for name, mode in (('sc_pp', 'provider'), ('sc_any', 'any')): laws[name], _ = sc_law(cfg, rsha, a.protocol, T, A, am, sc, mode)
    from biel_field_ms_r3 import stages as R3ST
    F3 = C.load_json(C.SCC.R3_RECIPE)['field']; m3, _ = R3ST.load_field(C.R3_OUT, a.protocol, 'multires', am['M'], fp, F3); laws['r3_multires'] = SCLW.field_pi(m3, T, sc, 'plain')
    D32 = torch.as_tensor(A['Dpp_bands'], dtype=torch.float32); PD = {}
    for name, P in laws.items():   # P D once per law (a pair's model terms are then small products of rows)
        PD[name] = np.empty_like(P)
        for s0 in range(0, len(P), 4096): PD[name][s0:s0 + 4096] = (torch.from_numpy(P[s0:s0 + 4096]) @ D32).numpy()
    log(f'recurring: laws and P D ready ({time.time() - t0:.0f} s)'); res = {}; saved = {}
    from scipy.stats import spearmanr
    for r in a.radii:
        centres, S, rep = node_samples(T, sc, unit, r, fp, g, a.cap); pairs = node_pairs(centres, g, a.max_pairs); recs = []; bk = block2k(centres, fp)
        dom = lambda rows, w: int(pd_unit_weight(unit[rows], w))
        for ia, ib in pairs:
            ra, wa = S[ia]; rb, wb = S[ib]; keep = ~np.isin(T.capture[rb], T.capture[ra]); rb, wb = rb[keep], wb[keep]
            if len(np.unique(T.capture[rb])) < 2: continue
            wb = wb / wb.sum(); t = lambda x, dt=torch.float64: torch.as_tensor(x, dtype=dt)
            Ya, Yb = t(T.bands(ra)), t(T.bands(rb)); ka, kb = t(unit[ra], torch.long), t(unit[rb], torch.long); ca, cb = t(T.capture[ra], torch.long), t(T.capture[rb], torch.long)
            ob = K.recurring_ed(Ya, t(wa), ka, Yb, t(wb), kb)
            rec = dict(a=int(ia), b=int(ib), sep_m=float(np.linalg.norm(centres[ia] - centres[ib])), obs_capture=K.capture_ed(Ya, t(wa), ca, Yb, t(wb), cb), obs_recurring=ob['ed'], supported=ob['supported'],
                       campaigns_a=ob['campaigns_a'], campaigns_b=ob['campaigns_b'], blk_a=int(bk[ia]), blk_b=int(bk[ib]), dom_a=dom(ra, wa), dom_b=dom(rb, wb))
            for name, P in laws.items():
                Pa, Pb = t(P[pos_sc[ra]]), t(P[pos_sc[rb]]); PaD, PbD = t(PD[name][pos_sc[ra]]), t(PD[name][pos_sc[rb]])
                Mab, Maa, Mbb = PaD @ Pb.T, PaD @ Pa.T, PbD @ Pb.T; rec[f'{name}_recurring'] = K.recurring_terms(Mab, Maa, Mbb, t(wa), ka, t(wb), kb)['ed']
                Wo = lambda w_, c_: (w_[:, None] * w_[None] * (c_[:, None] != c_[None, :]).double()); Wa_ = Wo(t(wa), ca); Wb_ = Wo(t(wb), cb); Wc = t(wa)[:, None] * t(wb)[None] * (ca[:, None] != cb[None, :]).double()
                rec[f'{name}_capture'] = 2 * float((Wc * Mab).sum() / Wc.sum()) - float((Wa_ * Maa).sum() / Wa_.sum()) - float((Wb_ * Mbb).sum() / Wb_.sum())
            recs.append(rec)
        df = {k: np.array([x[k] for x in recs], np.float64) for k in recs[0]} if recs else {}
        for k, v in df.items(): saved[f'r{r:g}_{k}'] = v
        su = df['supported'].astype(bool) if df else np.zeros(0, bool); summ = dict(pairs=int(len(recs)), supported=int(su.sum()), unsupported=int((~su).sum()), unsupported_reason='a node with fewer than two campaign units', lattice=rep)
        if su.any():
            summ['observed'] = dict(recurring=node_pair_summary(df['obs_recurring'][su], df, su, a.seed), recurring_negative_share=float((df['obs_recurring'][su] < 0).mean()),
                                    capture_mean_descriptive=float(df['obs_capture'][su].mean()))
            for name in laws:
                pr_, ob_ = df[f'{name}_recurring'][su], df['obs_recurring'][su]
                summ[name] = dict(recurring=dict(mean=node_pair_summary(pr_, df, su, a.seed), difference_pred_minus_obs=node_pair_summary(pr_ - ob_, df, su, a.seed),
                                                 ratio_of_means=node_pair_summary(pr_, df, su, a.seed, stat='ratio', den=ob_), squared_error=node_pair_summary((pr_ - ob_) ** 2, df, su, a.seed),
                                                 spearman_descriptive=float(spearmanr(ob_, pr_).correlation)),
                                  capture=dict(mean_descriptive=float(df[f'{name}_capture'][su].mean()), ratio_of_means_descriptive=float(df[f'{name}_capture'][su].mean() / df['obs_capture'][su].mean()) if df['obs_capture'][su].mean() > 0 else None,
                                               spearman_descriptive=float(spearmanr(df['obs_capture'][su], df[f'{name}_capture'][su]).correlation)))
                if name != 'sc_pp': summ[name]['squared_error_minus_sc_pp'] = node_pair_summary((pr_ - ob_) ** 2 - (df['sc_pp_recurring'][su] - ob_) ** 2, df, su, a.seed)
        res[str(r)] = summ; log(f'recurring r={r:g}: {len(recs)} pairs, {int(su.sum())} supported ({time.time() - t0:.0f} s)')
    C.save_npz(OUTD / f"recurring_{a.protocol.replace(':', '_')}_records.npz", **saved)
    write('recurring', dict(identity=identities(T, pr, am), seed=a.seed, args=vars(a), seconds=round(time.time() - t0, 1), radii=res,
                            definitions=dict(recurring='node-pair energy distance over pairs of DIFFERENT campaign units only (contrast.recurring_terms); unbiased for the campaign-marginal laws; negative values kept; single-campaign sides unsupported',
                                             capture='the r3 capture-clustered estimator (pairs of different captures, same-campaign pairs included): point means only (descriptive)',
                                             model='a field\'s expectation of the same estimator: each observed pair distance replaced by P_i\' D P_j over the same eligible pairs and weights (unseen-campaign laws at the members\' positions)',
                                             intervals=NODE_PAIR_DESIGN, ratio='review r1 R1-2 eligibility (positive denominator with a positive lower bound; invalid replicates counted; otherwise withheld with a reason)')))


def pd_unit_weight(units, w):
    """The campaign unit carrying the largest member weight (ties: the smallest id)."""
    u, inv = np.unique(units, return_inverse=True); tot = np.bincount(inv, weights=w); return u[int(np.argmax(tot))]


# ------------------------------------------------------------------------------------------------------ (d) capture / view / time
def cmd_views(a):
    t0 = time.time(); cfg, rsha, T, pr, ident, A, am = setup(a.protocol); g = np.random.default_rng(a.seed); dev_rows = np.flatnonzero(T.split == 0); unit = pr['unit']
    import pandas as pd
    t = pd.to_datetime(pd.Series(T.captured_at).astype(str).str.slice(0, 10), format='%Y-%m-%d', errors='coerce'); ym = pd.to_datetime(pd.Series(T.captured_at).astype(str).str.slice(0, 7), format='%Y-%m', errors='coerce')
    day = np.where(t.notna(), (t - pd.Timestamp('2000-01-01')).dt.days, np.where(ym.notna(), (ym - pd.Timestamp('2000-01-01')).dt.days + 14, np.nan)).astype(np.float64)
    mon = np.where(t.notna(), t.dt.month, np.where(ym.notna(), ym.dt.month, 0)).astype(np.int64); season = np.where(mon > 0, np.array([-1, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])[mon], -1)   # 0 DJF, 1 MAM, 2 JJA, 3 SON
    I = R3SP.CaptureIndex(T.coords, T.capture, dev_rows, T.campaign, T.provider); spaces = dict(bands=T.y_bands, image=T.y_img, rel=T.y_rel)
    def one_view(ci): rows, w = I.capture_rows(np.atleast_1d(ci)); return rows[g.integers(len(rows))]
    cats = {}
    def add(cat, i, j):
        cats.setdefault(cat, ([], []))[0].append(i); cats[cat][1].append(j)
    # same capture, different views
    multi = np.flatnonzero(I.count >= 2); pick = g.choice(multi, min(a.pairs, len(multi)), replace=False) if len(multi) else []
    for ci in pick:
        rows, _ = I.capture_rows(np.array([ci])); i, j = g.choice(len(rows), 2, replace=False); add('same_capture_other_view', rows[i], rows[j])
    # pairs within 12.5 m by relation
    anchors = g.choice(I.n_captures, min(4 * a.pairs, I.n_captures), replace=False); nb = I.tree.query_ball_point(I.xy[anchors], 12.5)
    for ci, lst in zip(anchors, nb):
        lst = [c for c in lst if c != ci]
        if not lst: continue
        cj = lst[g.integers(len(lst))]; i, j = one_view(ci), one_view(cj); ui, uj = unit[i], unit[j]
        if T.provider[i] != T.provider[j]: add('lt12.5m_other_provider', i, j)
        elif ui == uj: add('lt12.5m_same_campaign', i, j)
        else:
            gap = abs(day[i] - day[j]) if np.isfinite(day[i]) and np.isfinite(day[j]) else np.nan
            tag = 'gap_unknown' if not np.isfinite(gap) else ('gap_lt_31d' if gap < 31 else ('gap_31_365d' if gap < 366 else 'gap_gt_1y'))
            add(f'lt12.5m_same_provider_other_campaign_{tag}', i, j)
            if season[i] >= 0 and season[j] >= 0: add('lt12.5m_other_campaign_same_season' if season[i] == season[j] else 'lt12.5m_other_campaign_other_season', i, j)
    # other-campaign pairs by separation (rejection sampling of random capture pairs for the coarse bins; balls for fine bins)
    edges = [12.5, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
    for lo, hi in zip(edges[:-1], edges[1:]):
        got = 0; tries = 0
        while got < a.pairs and tries < 40 * a.pairs:
            tries += 1; ci = int(g.integers(I.n_captures))
            if hi <= 400:
                lst = I.tree.query_ball_point(I.xy[ci], hi); lst = [c for c in lst if np.linalg.norm(I.xy[c] - I.xy[ci]) >= lo]
                if not lst: continue
                cj = lst[g.integers(len(lst))]
            else:
                cj = int(g.integers(I.n_captures)); dd = np.linalg.norm(I.xy[cj] - I.xy[ci])
                if not (lo <= dd < hi): continue
            i, j = one_view(ci), one_view(cj)
            if unit[i] == unit[j]: continue
            add(f'other_campaign_{lo:g}_{hi:g}m', i, j); got += 1
    out = {}; saved = {}
    for cat, (ii, jj) in sorted(cats.items()):
        ii, jj = np.asarray(ii), np.asarray(jj); rec = dict(pairs=int(len(ii))); saved[f'{cat}_i'] = ii; saved[f'{cat}_j'] = jj
        for sp, Y in spaces.items():
            dist = np.linalg.norm(np.asarray(Y[ii], np.float32) - np.asarray(Y[jj], np.float32), axis=1); rec[sp] = pair_summary(dist, T.block[ii], T.block[jj], unit[ii], unit[jj], a.seed)
        out[cat] = rec
    C.save_npz(OUTD / 'views_records.npz', **saved)
    write('views', dict(identity=identities(T, pr, am), population='train-split development rows (all campaign folds\' rows; the validation split and the outer test are not used)', seed=a.seed, args=vars(a), seconds=round(time.time() - t0, 1), categories=out,
                        definitions=dict(distance='Euclidean distance between the two photographs\' fixed targets (bands 4 x 1024, image 1024, relation profile 42)', view='one view per capture drawn uniformly; same_capture_other_view: two views of one panorama position and time',
                                         season='meteorological season of the capture month (Google: month resolution); campaign = the protocol\'s campaign unit', intervals='dyadic block x campaign-unit product weights, one namespace per factor shared by both photographs (review r1 design)')))


# ------------------------------------------------------------------------------------------------------ (c) capacity (in-sample)
def cmd_capacity(a):
    t0 = time.time(); cfg, rsha, T, pr, ident, A, am = setup(a.protocol); g = np.random.default_rng(a.seed); fit = pr['fit']; unit = pr['unit']; fp = C.load_json(C.FOOTPRINT)
    with np.load(C.SC_OUT / 'runs' / SCST.tag(a.protocol) / 'evaluation' / 'description_rows.npz') as z: Dz = {k: z[k] for k in z.files}
    if not np.array_equal(Dz['rows'], T.rows[fit]): raise ValueError('description rows differ from the protocol fit rows')
    pos_fit = np.full(T.n, -1, np.int64); pos_fit[fit] = np.arange(len(fit)); Db = A['Dpp_bands'].astype(np.float32); Fi = R3SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); res = {}
    for r in a.radii:
        centres, members, rep = R3SP.lattice_nodes(Fi, r, fp, min_captures=a.min_captures); ok = [j for j, m in enumerate(members) if len(np.unique(unit[Fi.capture_rows(m)[0]])) >= 2]
        pick = np.sort(g.choice(ok, min(a.nodes, len(ok)), replace=False)) if ok else []; recs = []
        for j in pick:
            rs, ws = R3SP.sample_members(Fi, members[j], a.cap, g); p = pos_fit[rs]; d = np.asarray(A['d_bands_fit'][p], np.float64)
            po, fo, _ = oracle_mixture((ws[:, None] * d).sum(0), Db); rec = dict(r=float(r), captures=int(len(np.unique(T.capture[rs]))), campaigns=int(len(np.unique(unit[rs]))), oracle_in_atoms=fo, block=int(T.block[rs[0]]))
            for law in ('sc_full_capture', 'sc_full', 'sc_shared_capture', 'sc_pp_unseen', 'control_capture', 'r3_multires_capture', 'r3_blind_capture'):
                key = f'{law}__es_bands'
                if key in Dz: rec[law] = float((ws * Dz[key][p]).sum())
            recs.append(rec)
        df = {k: np.array([x[k] for x in recs], np.float64) for k in recs[0]} if recs else {}
        res[str(r)] = dict(lattice=rep, eligible=int(len(ok)), sampled=int(len(pick)), summary={k: node_summary(df[k], df['block'], a.seed) for k in df if k not in ('r', 'block', 'captures', 'campaigns')},
                           gap_field_minus_oracle=node_summary(df['sc_full_capture'] - df['oracle_in_atoms'], df['block'], a.seed) if df else None, calibration=NODE_LABEL)
        log(f'capacity r={r:g}: {len(recs)} nodes ({time.time() - t0:.0f} s)')
    curves = {}
    for v in ('control', 'sc', 'sc_free', 'sc_weak'):
        cf = C.SC_OUT / 'runs' / SCST.tag(a.protocol) / 'fits' / v / 'curves.json'
        if cf.exists(): cc = C.load_json(cf); curves[v] = [dict(epoch=c['epoch'], train_obs=c['train']['obs'], train_nbr=c['train'].get('nbr'), stop=c['stop']) for c in cc]
    write('capacity', dict(identity=identities(T, pr, am), seed=a.seed, args=vars(a), seconds=round(time.time() - t0, 1), radii=res, training_curves=curves,
                           definitions=dict(oracle_in_atoms='target-aware: the best constant law over the atoms for the node\'s own FIT photographs (in-sample lower bound)', field='the accepted field\'s in-sample laws (description panel of the accepted run: own campaign code, own capture masked)')))


# ------------------------------------------------------------------------------------------------------ (b) aggregation (bounded bundle read)
class CellReader:
    """Retained teacher cells of cache rows from the verified bundle copy: the row's Q = 64 cached cell indices -> unit DINO.txt-aligned vectors
    (normalize(al_q); the per-cell scale al_s is a positive factor and drops out of unit vectors)."""
    def __init__(self):
        import json as js
        self.index = js.load(open(C.BUNDLE / 'teacher_index.json'))

    def cells(self, T, rows, workers=6):
        from concurrent.futures import ThreadPoolExecutor
        rows = np.asarray(rows, np.int64); by_file = {}
        for i, r in enumerate(rows):
            e = self.index[int(T.rows[r])]
            if e['observation_id'] != T.observation_id[r]: raise ValueError(f'bundle row {int(T.rows[r])}: observation identity differs from the cache')
            by_file.setdefault(e['file'], []).append((i, e['array_row']))
        U = np.zeros((len(rows), 64, 1024), np.float16)
        def load(item):
            f, lst = item
            with np.load(C.BUNDLE / f) as z:
                for i, ar in lst:
                    q = z[f'{ar}/al_q'][np.asarray(T.cells[rows[i]], np.int64)].astype(np.float32); n = np.linalg.norm(q, axis=1, keepdims=True); U[i] = (q / np.maximum(n, 1e-12)).astype(np.float16)
            return len(lst)
        with ThreadPoolExecutor(workers) as ex: n = sum(ex.map(load, by_file.items()))
        return U, dict(rows=int(len(rows)), files=int(len(by_file)))


def band_layout(U, ok, cells, grid=33, k=2):
    """k x k band means of unit cell vectors: the fixed-target rule (biel_field.targets.band_of: row / column >= grid // 2) generalised to
    band = min(k - 1, index // (grid // k)) per axis; k = 2 reproduces the cached 2 x 2 bands exactly (checked)."""
    r, c = cells // grid, cells % grid; s = grid // k; b = np.minimum(r // s, k - 1) * k + np.minimum(c // s, k - 1); out = np.zeros((len(U), k * k, U.shape[-1]), np.float32)
    for j in range(k * k):
        m = (ok & (b == j)).astype(np.float32); out[:, j] = (U.astype(np.float32) * m[..., None]).sum(1) / np.maximum(m.sum(1, keepdims=True), 1)
    return out.reshape(len(U), -1)


def cmd_aggregation(a):
    t0 = time.time(); cfg, rsha, T, pr, ident, A, am = setup(a.protocol); g = np.random.default_rng(a.seed); sc = pr['scored']; unit = pr['unit']; fp = C.load_json(C.FOOTPRINT)
    import biel_field.codes as CD
    Cc = CD.Cache(C.CACHE_ROOT / cfg['inputs']['cache']).load(['rows', 'cells', 'cells_ok'])   # the cached cell indices the fixed targets used (payload digests verified per chunk)
    if not np.array_equal(Cc['rows'], T.rows): raise ValueError('cache cell rows differ from the table rows')
    T.cells, T.cells_ok = Cc['cells'], Cc['cells_ok']
    res = {}; reader = CellReader(); saved = {}
    for r in a.radii:
        centres, S, rep = node_samples(T, sc, unit, r, fp, g, a.cap); ok = [j for j, (rs, ws) in enumerate(S) if len(np.unique(unit[rs])) >= 2]
        nodes = np.sort(g.choice(ok, min(a.nodes, len(ok)), replace=False)) if ok else np.zeros(0, int); pairs = node_pairs(centres[nodes], g, a.max_pairs); pairs = nodes[pairs] if len(pairs) else pairs
        rows = np.unique(np.concatenate([S[j][0] for j in nodes])) if len(nodes) else np.zeros(0, np.int64); t1 = time.time(); U, rrec = reader.cells(T, rows); read_s = time.time() - t1
        ok_c = np.asarray(T.cells_ok[rows], bool); ce = np.asarray(T.cells[rows], np.int64); B2 = band_layout(U, ok_c, ce, k=2); B4 = band_layout(U, ok_c, ce, k=4)
        img = (U.astype(np.float32) * ok_c[..., None]).sum(1) / np.maximum(ok_c.sum(1, keepdims=True), 1); chk = float(np.abs(B2 - T.bands(rows)).max()); chk_i = float(np.abs(img - T.img(rows)).max())
        pos = {int(x): i for i, x in enumerate(rows)}; spaces = dict(bands2=B2, bands4=B4, image=img, rel=T.rel(rows)); recs = []
        for ia, ib in pairs:
            ra, wa = S[ia]; rb, wb = S[ib]; keep = ~np.isin(T.capture[rb], T.capture[ra]); rb, wb = rb[keep], wb[keep]
            if len(rb) < 1: continue
            wb = wb / wb.sum(); pa_ = [pos[int(x)] for x in ra]; pb_ = [pos[int(x)] for x in rb]; bk = block2k(centres[[ia, ib]], fp)
            rec = dict(a=int(ia), b=int(ib), sep_m=float(np.linalg.norm(centres[ia] - centres[ib])), blk_a=int(bk[0]), blk_b=int(bk[1]), dom_a=int(pd_unit_weight(unit[ra], wa)), dom_b=int(pd_unit_weight(unit[rb], wb)))
            ka, kb = torch.as_tensor(unit[ra]), torch.as_tensor(unit[rb]); twa, twb = torch.as_tensor(wa, dtype=torch.float64), torch.as_tensor(wb, dtype=torch.float64)
            for sp, Y in spaces.items():
                Ya, Yb = torch.as_tensor(np.asarray(Y[pa_], np.float64)), torch.as_tensor(np.asarray(Y[pb_], np.float64)); o = K.recurring_ed(Ya, twa, ka, Yb, twb, kb)
                rec[f'{sp}_ed'] = o['ed']; rec[f'{sp}_disp'] = 0.5 * (o['within_a'] + o['within_b']); rec['supported'] = o['supported']
            recs.append(rec)
        df = {k: np.array([x[k] for x in recs], np.float64) for k in recs[0]} if recs else {}; su = df['supported'].astype(bool) if df else np.zeros(0, bool); summ = dict(pairs=int(len(recs)), supported=int(su.sum()), rows_read=rrec, read_seconds=round(read_s, 1),
                                                                                                                                                                 check_bands2_max_abs_vs_cache=chk, check_image_max_abs_vs_cache=chk_i, lattice=rep)
        if su.any():
            from scipy.stats import spearmanr
            for sp in spaces:
                summ[sp] = dict(contrast_to_dispersion=node_pair_summary(df[f'{sp}_ed'][su], df, su, a.seed, stat='ratio', den=df[f'{sp}_disp'][su]), mean_ed=node_pair_summary(df[f'{sp}_ed'][su], df, su, a.seed),
                                spearman_with_bands2_descriptive=float(spearmanr(df['bands2_ed'][su], df[f'{sp}_ed'][su]).correlation))
        for k, v in df.items(): saved[f'r{r:g}_{k}'] = v
        res[str(r)] = summ; log(f'aggregation r={r:g}: {len(recs)} pairs, {len(rows)} rows read in {read_s:.0f} s (2x2 check {chk:.2e})')
    C.save_npz(OUTD / f"aggregation_{a.protocol.replace(':', '_')}_records.npz", **saved)
    write('aggregation', dict(identity=identities(T, pr, am, dict(bundle_manifest_sha256=C.sha_file(C.BUNDLE / 'manifest.json'))), seed=a.seed, args=vars(a), seconds=round(time.time() - t0, 1), radii=res,
                              definitions=dict(bands4='4 x 4 band means of the same Q = 64 unit cell vectors (about 4 cells per band; empty bands are zero vectors as in the fixed-target rule)', contrast_to_dispersion='mean recurring ED of node pairs / mean within-node cross-campaign dispersion (a scale-free share of recurring between-place difference)')))


# ------------------------------------------------------------------------------------------------------ held-out pair variogram
def cmd_variogram(a):
    """Held-out photograph pairs of DIFFERENT campaign units (scored rows of the fold) by separation: observed pair distance delta vs each law's
    expected pair distance mu = P_i' D P_j (unseen-campaign laws, independent across campaigns), and the pair score (delta - mu)^2: a preview of
    the registered pair objective's target on held-out data (a diagnostic, not a selection)."""
    t0 = time.time(); cfg, rsha, T, pr, ident, A, am = setup(a.protocol); g = np.random.default_rng(a.seed); sc = pr['scored']; unit = pr['unit']; fp = C.load_json(C.FOOTPRINT)
    laws = {}
    for name, mode in (('sc_pp', 'provider'), ('sc_any', 'any'), ('sc_shared', 'shared')): laws[name], _ = sc_law(cfg, rsha, a.protocol, T, A, am, sc, mode)
    for name, v in (('control', 'control'), ('free', 'sc_free')): laws[name], _ = sc_law(cfg, rsha, a.protocol, T, A, am, sc, 'shared' if v != 'control' else 'plain', variant=v)
    from biel_field_ms_r3 import stages as R3ST
    F3 = C.load_json(C.SCC.R3_RECIPE)['field']
    for v3, name in (('multires', 'r3_multires'), ('blind', 'r3_blind')): m3, _ = R3ST.load_field(C.R3_OUT, a.protocol, v3, am['M'], fp, F3); laws[name] = SCLW.field_pi(m3, T, sc, 'plain')
    D32 = torch.as_tensor(A['Dpp_bands'], dtype=torch.float32); I = R3SP.CaptureIndex(T.coords, T.capture, sc, T.campaign, T.provider); pos = np.full(T.n, -1, np.int64); pos[sc] = np.arange(len(sc))
    edges = [0.0, 12.5, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]; bins = {}; saved = {}
    laws = dict([('sc_pp', laws.pop('sc_pp'))] + list(laws.items()))   # sc_pp first: its mu is the paired reference
    for lo, hi in zip(edges[:-1], edges[1:]):
        P_ = []; tries = 0
        while len(P_) < a.pairs and tries < 30 * a.pairs:
            tries += 1; ci = int(g.integers(I.n_captures))
            if hi <= 400:
                lst = [c for c in I.tree.query_ball_point(I.xy[ci], hi) if c != ci and np.linalg.norm(I.xy[c] - I.xy[ci]) >= lo]
                if not lst: continue
                cj = lst[g.integers(len(lst))]
            else:
                cj = int(g.integers(I.n_captures)); dd = np.linalg.norm(I.xy[cj] - I.xy[ci])
                if not (lo <= dd < hi): continue
            ri, _ = I.capture_rows(np.array([ci])); rj, _ = I.capture_rows(np.array([cj])); i, j = ri[g.integers(len(ri))], rj[g.integers(len(rj))]
            if unit[i] == unit[j]: continue
            P_.append((i, j))
        if not P_: bins[f'{lo:g}_{hi:g}'] = dict(pairs=0, status='no different-unit held-out pair in this band'); continue
        ii, jj = np.array([p_[0] for p_ in P_]), np.array([p_[1] for p_ in P_]); delta = np.linalg.norm(T.bands(ii) - T.bands(jj), axis=1); ps = lambda x: pair_summary(x, T.block[ii], T.block[jj], unit[ii], unit[jj], a.seed)
        rec = dict(pairs=int(len(ii)), delta=ps(delta)); saved[f'bin{len(bins)}_i'] = ii; saved[f'bin{len(bins)}_j'] = jj; saved[f'bin{len(bins)}_delta'] = delta
        for name, P in laws.items():
            Pi = torch.from_numpy(P[pos[ii]]); Pj = torch.from_numpy(P[pos[jj]]); mu = K.expected_pair_distance(Pi, Pj, D32).numpy()
            ps_ = K.pair_score(torch.from_numpy(delta), torch.from_numpy(mu)).numpy(); rec[name] = dict(mu=ps(mu), pair_score=ps(ps_)); saved[f'bin{len(bins)}_mu_{name}'] = mu
            if name != 'sc_pp' and 'sc_pp' in laws: rec[name]['pair_score_minus_sc_pp'] = ps(ps_ - K.pair_score(torch.from_numpy(delta), torch.from_numpy(mu_pp)).numpy())
            if name == 'sc_pp': mu_pp = mu
        bins[f'{lo:g}_{hi:g}'] = rec; log(f'variogram {lo:g}-{hi:g} m: {len(ii)} pairs ({time.time() - t0:.0f} s)')
    C.save_npz(OUTD / f"variogram_{a.protocol.replace(':', '_')}_records.npz", **saved)
    write('variogram', dict(identity=identities(T, pr, am), seed=a.seed, args=vars(a), seconds=round(time.time() - t0, 1), bins=bins,
                            definitions=dict(delta='|y_i - y_j| of two held-out photographs of different campaign units (fixed band targets; one view per capture)', mu='a law\'s expected pair distance P_i\' D P_j (independent draws, as the unseen-campaign laws state for different campaigns)',
                                             pair_score='(delta - mu)^2, the order-1 variogram score of the pair', intervals='dyadic block x campaign-unit product weights, one namespace per factor shared by both photographs (review r1 design)')))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['support', 'recurring', 'views', 'capacity', 'aggregation', 'variogram']); ap.add_argument('--protocol', default='campaign_fold:0'); ap.add_argument('--seed', type=int, default=20261021)
    ap.add_argument('--nodes', type=int, default=300); ap.add_argument('--cap', type=int, default=32); ap.add_argument('--min-captures', type=int, default=4); ap.add_argument('--cap-expand', type=int, default=1500); ap.add_argument('--sample', type=int, default=3000)
    ap.add_argument('--max-pairs', type=int, default=3000); ap.add_argument('--pairs', type=int, default=4000); ap.add_argument('--radii', type=float, nargs='+', default=None)
    a = ap.parse_args(); torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', '4')))
    if a.radii is None: a.radii = dict(support=[50.0, 200.0], recurring=[50.0, 200.0, 800.0], views=[], capacity=[25.0, 50.0], aggregation=[50.0, 200.0], variogram=[])[a.cmd]
    dict(support=cmd_support, recurring=cmd_recurring, views=cmd_views, capacity=cmd_capacity, aggregation=cmd_aggregation, variogram=cmd_variogram)[a.cmd](a)


if __name__ == '__main__':
    main()
