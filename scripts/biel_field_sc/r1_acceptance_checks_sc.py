#!/usr/bin/env python
"""Review r1 acceptance evidence: the reviewer's four probes (reviews/r1/independent_checks.py, release_checks.py) replayed against the
corrected code with its current interfaces, CPU only, synthetic data and fixtures plus the generation's real measurement record. Writes
<gen>/certify/r1_acceptance_checks.json; exit 0 only if every check passes. No production artefact is read or written; the sealed outer test
is never touched.
Usage: r1_acceptance_checks_sc.py --gen <engineering generation>"""
import argparse, copy, hashlib, importlib.util, json, sys, tempfile
from pathlib import Path
import numpy as np, torch

REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
from biel_field_sc import scfield as SF, synthetic as SY, overlap as OV, common as CM
from biel_field_sc.query import SCQuery
from biel_field_ms_r3.scores import es_mixture
from biel_field_ms_r3.spatial import CaptureIndex
import pandas as pd


def r1_1():
    """The reviewer's residual probe (same seeds, sizes, codes and priors) against the all-row centred objective."""
    torch.manual_seed(3); g = np.random.default_rng(2); M, n, q = 9, 60, 2; cp = np.array([0, 0, 1, 1]); op, ok = np.array([.5, .5]), np.array([.5] * 4)
    m = SF.SharedCampaignField(M, SY.FOOT, [250., 125.], 2, 8, np.log(np.ones(M) / M), cp, op, ok, q=q, seed=4)
    with torch.no_grad(): m.mu.normal_(0, .15); m.e.normal_(0, .15); m.lam_e.fill_(.3); m.lam_mu.fill_(.2)
    X = g.uniform(0, 1000, (n, 2)); kidx = np.arange(n) % 4; Y, atoms = g.normal(size=(n, 4)), g.normal(size=(M, 4))
    d = np.linalg.norm(Y[:, None] - atoms[None], axis=-1); D = np.linalg.norm(atoms[:, None] - atoms[None], axis=-1); w = g.uniform(.3, 1, n); cap, unit = np.arange(n), kidx.copy(); ac, au = np.arange(100, 100 + M), np.arange(M) % 4
    rep, rep_p = SF.residual_diagnostics(m, X, d, w, cap, unit, kidx, ac, au, D, 'own_campaign')
    with torch.no_grad(): base = m.logits(torch.from_numpy(X)).double(); U = m.U().double(); e0, mu0 = m.e.double().clone(), m.mu.double().clone()
    om = m.omega_k.double(); ki, cp_t = torch.from_numpy(kidx), torch.from_numpy(cp); mask = SF.own_mask(torch.from_numpy(ac), torch.from_numpy(au), torch.from_numpy(cap), torch.from_numpy(unit), 'own_campaign')
    def total(delta, kind, index):
        e, mu = e0.clone(), mu0.clone()
        if kind == 'campaign': e[index] = e[index] + delta
        else: mu[index] = mu[index] + delta
        codes = mu[cp_t] + e; centred = codes - (om @ codes)[None]
        return (torch.from_numpy(w) * es_mixture(torch.softmax((base + centred[ki] @ U.T).masked_fill(mask, -torch.inf), -1), torch.from_numpy(d), torch.from_numpy(D))).sum()
    out = []
    for kind, count, lam, R in (('campaign', 4, .3, rep), ('provider', 2, .2, rep_p)):
        for k in range(count):
            H = torch.autograd.functional.hessian(lambda zz: total(zz, kind, k), torch.zeros(q, dtype=torch.float64)).numpy(); shrink = 2 * lam / (max(np.linalg.eigvalsh((H + H.T) / 2).max(), 0) + 2 * lam)
            out.append(dict(kind=kind, index=k, full_objective_H_trace=float(np.trace(H)), reported_H_trace=float(R['H_trace'][k]), full_objective_shrinkage=float(shrink), reported_shrinkage=float(R['shrinkage'][k]),
                            agree=bool(abs(np.trace(H) - R['H_trace'][k]) < 1e-6 * max(1, abs(np.trace(H))) and abs(shrink - R['shrinkage'][k]) < 1e-6)))
    passed = all(x['agree'] for x in out) and bool(np.all(np.isnan(rep['sd_rms'])))
    return dict(passed=passed, checks=out, sd_rms='withheld (all NaN)' if np.all(np.isnan(rep['sd_rms'])) else 'REPORTED', definition=SF.DIAGNOSTICS_DEFINITION,
                reviewer_values_iteration_1=dict(campaign_0_full=4.8054366713, campaign_0_reported=2.8446108140, note='iteration 1 reported the own-row restriction; the corrected values above equal the full objective'))


def r1_2():
    """The reviewer's two disconnected groups, plus a third group and a weak bridge, through the export / query support rule."""
    def setup(xs, camp, prov):
        xy = np.array([[x, 250.] for x in xs]); n = len(xy); T = SY.SynthTable(xy, np.arange(n), np.asarray(prov), np.asarray(camp), np.ones((n, 32)), D=8)
        rep, arr = OV.inventory(T, np.arange(n), radii=(50.,), log=lambda _: None); ctx = OV.component_context(arr, 50.)
        q = SCQuery.__new__(SCQuery); I = CaptureIndex(T.coords, T.capture, np.arange(n), T.campaign, T.provider); ck = arr['capture_campaign']
        q.index = I; q.main = ctx['main']; q.cap_campaign = ck; q.cap_provider = arr['capture_provider']; q.cap_comp = ctx['comp'][ck]; q.cap_comp_r = ctx['comp_robust'][ck]; q.cap_size = ctx['size'][ck]
        return rep, q
    rep, q = setup([250 + i for i in range(6)] + [350 + i for i in range(6)], list(np.tile([0, 1, 0, 1, 0, 1], 2) + np.repeat([0, 2], 6)), [0] * 12)   # the reviewer's layout
    both = q._support(np.arange(12)); grp2 = q._support(np.flatnonzero(q.cap_comp != q.main))   # the group outside the main component
    rep3, q3 = setup([250 + i for i in range(6)] + [350 + i for i in range(6)] + [450 + i for i in range(6)], list(np.tile([0, 1], 9) + np.repeat([0, 2, 4], 6)), [0] * 18)
    mixed = q3._support(np.flatnonzero(q3.cap_comp != q3.main))   # the two groups outside the main component
    repb, qb = setup([250 + 4 * i for i in range(10)] + [360] + [400 + 4 * i for i in range(10)], [0, 1] * 5 + [1] + [2, 3] * 5, [0] * 21)
    weak = qb._support(qb.index.ball(np.array([[375., 250.]]), 75.)[0])
    res = dict(reviewer_layout=dict(components_50m=rep['radii']['50.0']['components_any'], robust_components_50m=rep['radii']['50.0']['components_robust'], neighbourhood_with_both=dict(flag=both['flag'], comparability=both['comparability'],
                                                                                                                                                                                   decomposed_captures=int(both['decompose'].sum()), other_component_captures=both['n_other_captures']),
                                   second_group_alone=dict(flag=grp2['flag'], comparability=grp2['comparability'], comparable_with_main=grp2['comparability'] in OV.COMPARABLE)),
               three_groups_two_non_main=dict(flag=mixed['flag'], comparability=mixed['comparability'], withheld=mixed['flag'] in OV.WITHHELD),
               weak_bridge=dict(components_any=repb['radii']['50.0']['components_any'], components_robust=repb['radii']['50.0']['components_robust'], comparability=weak['comparability'], bridge=weak['bridge']))
    res['passed'] = bool(both['comparability'] == 'main_other_excluded' and both['decompose'].sum() == 6 and both['n_other_captures'] == 6 and grp2['comparability'] == 'other_component'
                         and mixed['flag'] == 'mixed_components' and mixed['flag'] in OV.WITHHELD and weak['bridge'] == 'weak')
    return res


def r1_3(G):
    sys.path.insert(0, str(REPO / 'scripts/biel_field_sc')); import forecast_sc as FC
    cfg = json.loads((REPO / 'config/biel_field_sc_recipe_20261020.json').read_text()); M = json.loads((G / 'certify' / 'timing_measurements.json').read_text())
    ident = json.loads((G / 'inputs' / 'identity.json').read_text()); isha = hashlib.sha256((G / 'inputs' / 'identity.json').read_bytes()).hexdigest()
    base = FC.forecast(cfg, M, ident, isha); muts = []
    for value in ('missing', 0, -1, float('nan'), 0.5, '27105'):
        for drop_area in (True, False):
            m2 = copy.deepcopy(M)
            for p, z in m2['protocol_sizes'].items():
                if p.startswith('campaign_fold:'):
                    if value == 'missing': z.pop('scored', None)
                    else: z['scored'] = value
            if drop_area: m2['evaluation_seconds_per_row'].pop('area')
            try: r = FC.forecast(cfg, m2, ident, isha); muts.append(dict(scored_count=repr(value), area_timing='missing' if drop_area else 'present', accepted=r['complete'], hours=r['two_lane_end_to_end_hours']))
            except FC.Incomplete as e: muts.append(dict(scored_count=repr(value), area_timing='missing' if drop_area else 'present', accepted=False, reasons=len(e.args[0])))
    try: FC.forecast(cfg, M); without = 'accepted'
    except FC.Incomplete: without = 'refused'
    return dict(passed=bool(base['complete'] and not any(x['accepted'] for x in muts) and without == 'refused'), original_hours=base['two_lane_end_to_end_hours'], mutations=muts, call_without_identity=without)


def r1_4():
    spec = importlib.util.spec_from_file_location('battery', REPO / 'scripts/biel_field_sc/test_biel_field_sc.py'); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    scratch = Path(tempfile.mkdtemp(prefix='r1_4_')); out, r3, cfg = t._fixture(scratch / 'fixture'); t.RL.R3_OUT = r3
    t.RL.pooled_stage(cfg, 'r', out, lambda _: None, production=True); path = out / 'pooled/pooled.json'; before = path.read_bytes(); data = json.loads(before)
    data['accepted'] = not data['accepted']; data['reading'] = 'ALTERED verdict for the negative test'; path.write_text(json.dumps(data)); ok_alt, info_alt = t.RL.verify_pooled(cfg, out, True, 'r'); path.write_bytes(before)
    ok_int, _ = t.RL.verify_pooled(cfg, out, True, 'r')
    drv = scratch / 'driver'; drv.mkdir(); first, logs = t._drive(drv, plan='required setup inputs'); b0 = (drv / 'budget.json').read_text()
    (drv / 'pooled' / 'pooled.json').unlink(); (drv / 'receipt.json').unlink()
    second, logs = t._drive(drv, plan='required setup inputs')
    res = dict(pooled_verdict_flip=dict(verifier_accepted=bool(ok_alt), verifier_info=info_alt), intact_verdict_verifies=bool(ok_int),
               stale_final_marker=dict(first_returncode=first.returncode, second_returncode=second.returncode, pooled_regenerated=(drv / 'pooled' / 'pooled.json').exists(), receipt_regenerated=(drv / 'receipt.json').exists(),
                                       final_marker_matches=json.loads((logs / 'final.done').read_text()).get('pooled_sha256') == hashlib.sha256((drv / 'pooled' / 'pooled.json').read_bytes()).hexdigest(),
                                       same_persisted_deadline=(drv / 'budget.json').read_text() == b0, log_tail=(logs / 'lane_A.log').read_text().splitlines()[-4:]), scratch=str(scratch))
    sm = res['stale_final_marker']; res['passed'] = bool(not ok_alt and ok_int and first.returncode == 0 and second.returncode == 0 and sm['pooled_regenerated'] and sm['receipt_regenerated'] and sm['final_marker_matches'] and sm['same_persisted_deadline'])
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); a = ap.parse_args(); G = Path(a.gen); torch.set_num_threads(4)
    out = dict(review='r1', review_sha256='1e9e00cfcbc44dd4ae1151e8801dfcdace7b2aacd723d15ccab7f9b31cb624db', checks={})
    for k, fn in (('R1-1', r1_1), ('R1-2', r1_2), ('R1-3', lambda: r1_3(G)), ('R1-4', r1_4)): out['checks'][k] = fn(); print(k, 'passed' if out['checks'][k]['passed'] else 'FAILED')
    out['passed'] = all(v['passed'] for v in out['checks'].values()); out['written'] = CM.now(); CM.save_json(G / 'certify' / 'r1_acceptance_checks.json', out); sys.exit(0 if out['passed'] else 1)


if __name__ == '__main__':
    main()
