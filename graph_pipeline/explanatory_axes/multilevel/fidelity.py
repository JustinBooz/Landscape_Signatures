"""Fidelity table of the full-fit PCA ladder under the amended denominator (amendment §3): stage `fidelity`.

"For each evaluated population use its own capture-weighted global mean only to calculate the descriptive denominator
D_eval = A_eval||x - mu_eval||^2. Predictions and their errors always use training mu_c / W; an evaluation mean is never a
scoring input." "Define R_T = 1 - T_eval / D_eval. The primary numerical fidelity target is R_T >= .95." "A model's framing
baseline contribution is 1 - A_eval||x - mu_c,train||^2 / D_eval; disclose it separately from the extra projection gain due
to W. Also report cell-centered retention and token-weighted retention with their own denominators." "The initial decisive
H is the smallest measured full-fit PCA rung reaching .95 on selection." "Preserve the .90 crossing as a separately labelled
cheaper sensitivity."

Pure algebra on the products of moments.spectra (ladders.npz holds T(H) for H = 0..K with the training means and basis, for
the capture and token weightings) and on the selection moments; no data pass. The raw Grams and the pre-amendment ladder
tables of the spectra receipt are untouched (amendment §7: "Bind the descriptive denominator change when creating new
fidelity tables, not by invalidating the original raw Grams").
"""
from __future__ import annotations
import json
import time

import numpy as np

from . import config as C
from .store import atomic_json, atomic_npz, log, require, rss_gb

TOL = 1e-12                    # D_eval at or below this is "zero within the documented accumulation tolerance": undefined ratio


def retention(T, D):
    """R = 1 - T / D per rank; None when the denominator is zero within tolerance (undefined, never fabricated)."""
    if not np.isfinite(D) or D <= TOL:
        return None
    return 1.0 - np.asarray(T, np.float64) / float(D)


def crossing(ret, target):
    """Smallest H (index, ret[0] = H 0) whose retention reaches the target, else None."""
    if ret is None:
        return None
    i = np.flatnonzero(np.asarray(ret) >= target)
    return int(i[0]) if i.size else None


def doubling_rungs(start, K):
    """The doubling schedule from the starting capacity up to the largest computed rank K (amendment §3: "doubling is a
    search schedule and can continue past the present configuration lists, up to the full observed rank")."""
    out, h = [], int(start)
    while h <= K:
        out.append(h)
        h *= 2
    return out


def own_cell_denominator(trace, cs, pi):
    """A_eval||x - mu_c,eval||^2 = tr - sum_c ||s_c||^2 / pi_c for the evaluation's own cell means (s_c = A_eval-weighted
    cell sums, pi_c its cell mass; cells without mass contribute nothing)."""
    pi = np.asarray(pi, np.float64)
    ok = pi > 0
    return float(trace - np.sum(np.sum(np.asarray(cs, np.float64)[ok] ** 2, 1) / pi[ok]))


def ladder_table(T, den, rungs, target, sensitivity, label):
    """One ladder under the amended denominator. T: T_eval(H), H = 0..K (training means and basis); den: dict with D_eval,
    D3 (= A_eval||x - mu_c,train||^2 = T(0)), D2 (pre-amendment denominator, kept for comparison) and optionally D3_own."""
    K = len(T) - 1
    R = retention(T, den['D_eval'])
    out = dict(label=label, K=K, D_eval=float(den['D_eval']), T_at_zero=float(T[0]),
               pre_amendment_D2=float(den['D2']) if 'D2' in den else None, defined=R is not None)
    if R is None:
        out.update(note='D_eval is zero within tolerance: the retention is undefined; absolute losses reported',
                   T_at_rungs={str(h): float(T[h]) for h in rungs if h <= K})
        return out, None
    base = float(R[0])
    hcov = next((h for h in rungs if h <= K and R[h] >= target), None)
    hsen = next((h for h in rungs if h <= K and R[h] >= sensitivity), None)
    out.update(framing_baseline=base, R_T_at_rungs={str(h): float(R[h]) for h in rungs if h <= K},
               projection_gain_at_rungs={str(h): float(R[h] - base) for h in rungs if h <= K},
               T_at_rungs={str(h): float(T[h]) for h in rungs if h <= K}, R_T_at_K=float(R[K]),
               crossing_target=crossing(R, target), crossing_sensitivity=crossing(R, sensitivity),
               H_cov=hcov, H_cov_sensitivity=hsen, fidelity_target_met=hcov is not None,
               best_retention_computed=float(R.max()))
    cc = {}
    r3 = retention(T, den['D3'])
    if r3 is not None:
        cc['training_cell_means'] = dict(denominator=float(den['D3']), what='A_eval||x - mu_c,train||^2 (the projection alone)',
                                         at_rungs={str(h): float(r3[h]) for h in rungs if h <= K},
                                         crossing_target=crossing(r3, target))
    if den.get('D3_own') is not None:
        ro = retention(T, den['D3_own'])
        if ro is not None:
            cc['own_cell_means'] = dict(denominator=float(den['D3_own']), what='A_eval||x - mu_c,eval||^2 (the evaluated '
                                        'population\'s own cell means)', at_rungs={str(h): float(ro[h]) for h in rungs if h <= K},
                                        crossing_target=crossing(ro, target))
    out['cell_centred'] = cc
    return out, R


def build(store):
    """The fidelity tables from the verified spectra products; returns (json dict, arrays for fidelity.npz)."""
    from . import moments
    sp = json.loads((store.out / 'spectra' / 'spectra.json').read_text())
    z = np.load(store.out / 'spectra' / 'ladders.npz')
    target = float(C.CONTRACT['fidelity_target']['value'])
    sens = float(C.CONTRACT['fidelity_sensitivity']['value'])
    start = int(store.gen.H_rungs[0])
    sel = moments.load_moments(store, 'selection')          # capture-weighted sums, and the token-weighted ones (cs_tok, pi_tok)
    tables, arrays = {}, {}
    for title, basis in (('production', 'fit_cell'), ('development', 'dev_cell')):
        den = dict(sp['ladders'][title]['denominators']['capture'])
        den['D3_own'] = own_cell_denominator(den['trace'], sel['cs'], sel['pi'])
        T = np.asarray(z[f'{basis}__capture__T_cell'], np.float64)
        require(abs(T[0] - den['D3']) <= 1e-9 * max(1.0, abs(den['D3'])), f'{title}: T(0) differs from A_eval||x - mu_c,train||^2')
        rungs = doubling_rungs(start, len(T) - 1)
        tab, R = ladder_table(T, den, rungs, target, sens,
                              f'{basis} basis and training means, evaluated on the selection stream, capture weights')
        # token-weighted companions with their own denominator (the selection's token-weighted own-mean variance)
        dtok = sp['ladders'][title]['denominators']
        comp = {}
        for name, key, dkey, what in (
                ('model_centres', f'{basis}__token__T_cell', 'token_capture_centres',
                 'token weights; the model\'s training cell means (capture-weighted) and basis (amendment §3: "Predictions '
                 'and their errors always use training mu_c/W")'),
                ('token_training_means', f'{basis}__token_own__T_cell', 'token_own_mean',
                 'token weights; training token-weighted cell means (spec §3 "with its own mean"; reading R62)')):
            Tt = np.asarray(z[key], np.float64)
            dd = dict(D_eval=dtok[dkey]['D_eval'], D3=float(Tt[0]), D2=dtok[dkey]['D2'],
                      D3_own=own_cell_denominator(dtok[dkey]['trace'], sel['cs_tok'], sel['pi_tok']))
            ct, Rt = ladder_table(Tt, dd, rungs, target, sens, what)
            comp[name] = ct
            if Rt is not None:
                arrays[f'{title}__token__{name}__R_T'] = Rt
        tab['token_weighted'] = comp
        tab['rungs'] = rungs
        tables[title] = tab
        arrays[f'{title}__T'] = T
        if R is not None:
            arrays[f'{title}__R_T'] = R
    prod = tables['production']
    out = dict(generation=store.gen.name, smoke=store.gen.smoke, rule=dict(target=target, sensitivity=sens,
               denominator=C.CONTRACT['fidelity_denominator'], partial=C.CONTRACT['partial_fidelity'], reading='R67'),
               amendment_sha256=C.amendment_sha256(), ladders=tables,
               decisive=dict(H=prod.get('H_cov'), fidelity_target_met=bool(prod.get('fidelity_target_met')),
                             crossing=prod.get('crossing_target'), sensitivity_H=prod.get('H_cov_sensitivity'),
                             sensitivity_crossing=prod.get('crossing_sensitivity'), best_retention_computed=prod.get('best_retention_computed'),
                             largest_computed_rank=prod['K'],
                             note='the initial decisive H: the smallest rung of the doubling schedule whose selection R_T reaches '
                                  'the target on the full-fit PCA ladder; a joint candidate is fidelity-compatible if it reaches '
                                  'the target itself'),
               streams=dict(selection=dict(n_captures=int(sel['n_captures']), n_views=int(sel['n_views']),
                                           n_tokens=int(sel['n_tokens']))),
               source=dict(spectra='spectra/spectra.json', ladders='spectra/ladders.npz',
                           note='T(H) and the denominators come from the verified moments.spectra products; only the '
                                'descriptive denominator differs from that receipt\'s own tables (R12 there, R67 here)'))
    return out, arrays


def run(store, args):
    """Stage `fidelity` (amendment §3): the decisive capacity and the fidelity tables under D_eval."""
    rule = C.require_amendment('fidelity_constraint', store.gen)
    t0 = time.time()
    store.verify('moments.spectra')
    out, arrays = build(store)
    out['uncertified'] = bool(rule.get('placeholder'))
    out['elapsed_s'] = time.time() - t0
    out['memory'] = rss_gb()
    d = store.out / 'fidelity'
    d.mkdir(parents=True, exist_ok=True)
    atomic_json(d / 'fidelity.json', out)
    atomic_npz(d / 'fidelity.npz', **arrays)
    store.write_receipt('fidelity', [d / 'fidelity.json', d / 'fidelity.npz'], started=t0,
                        split_sha256=(store.read_receipt('partitions') or {}).get('split_sha256'),
                        counts=dict(decisive=out['decisive']))
    dec = out['decisive']
    log('fidelity', f"decisive H {dec['H']} (target met: {dec['fidelity_target_met']}; exact crossing {dec['crossing']}; "
                    f".90 rung {dec['sensitivity_H']}); framing baseline {out['ladders']['production'].get('framing_baseline')}")


def load(store):
    """The fidelity table of a verified `fidelity` stage."""
    store.verify('fidelity')
    return json.loads((store.out / 'fidelity' / 'fidelity.json').read_text())
