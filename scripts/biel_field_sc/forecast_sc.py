#!/usr/bin/env python
"""Forecast of the COMPLETE executable plan of the shared geography / campaign variation generation, failing closed.

The required timing list is derived from the recipe plan (never from what happens to exist on disk): every lane's setup, every protocol's
pre stages (overlap, atoms), every planned fit variant (priced at its epoch cap; patience may stop it earlier and a capped fit is not
converged), the post-fit residual diagnostics of residual variants, every protocol's evaluation (law panels on the evaluated rows, the
in-sample description panel on the fit rows, area-level parts on held-out protocols, fixed per-process overhead), the export and its
examples, the pooled acceptance stage, its verification, the receipt, verification hashing, and the fault / stall / retry allowances of the
driver. Every value must be present, finite and positive; otherwise the forecast is INCOMPLETE and reports no total (exit 2).
Which work a protocol requires is decided by its REGISTRATION (review r1, R1-3), never by a measurement: every registered campaign fold is a
held-out protocol (law panels on its scored rows, area-level parts), descriptive_campaign is the one declared descriptive protocol; the
fit / stop / scored counts of every plan protocol must be integer counts (fit, stop > 0; scored > 0, or exactly 0 only for the declared
descriptive protocol) and must equal the sizes of the authenticated inputs identity (its sha256 bound in the measurement record).

Labels: measured (timed on this machine in the bounded engineering runs), transferred (a measured time moved by a stated factor: the
4090 / 5090 ratio from campaign-2 read-outs on identical work; per-row and per-fit-row rates scaled to each protocol's row counts), assumed
(fault and stall counts). It is a forecast with stated uncertainty, not a wall-clock bound.
Usage: forecast_sc.py --measurements <json> --identity <inputs/identity.json> [--recipe <json>] [--out <json>]"""
import argparse, copy, json, math, sys
from pathlib import Path

RATIO_4090 = (1.40, 1.48)   # campaign-2 region-fold read-outs on identical work (transferred)
RETRY_SLEEP_S, STALL_S, CHECKPOINT_S, KILL_S = 90.0, 1800.0, 300.0, 10.0
GATE_S = 2 * 45.0 + 300.0   # the memory gate: two 45 s RAM checks, then at most the other lane's 300 s settle while it holds the start lock
WAIT_POLL_S = 60.0          # a lane without the setup stage polls for lane A's inputs identity every 60 s
RESIDUAL_VARIANTS = ('sc', 'sc_weak')
DESCRIPTIVE = ('descriptive_campaign',)   # the one declared descriptive protocol (scored rows: none)


class Incomplete(Exception): pass


def _ok(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _count(x): return isinstance(x, int) and not isinstance(x, bool)   # JSON integer counts only: fractional, string, NaN and boolean values are refused


def registered_role(cfg, g):
    """'held_out' for a registered campaign fold, 'descriptive' for the declared descriptive protocol, None otherwise (refused)."""
    if g not in cfg['protocol']['all']: return None
    if g.startswith('campaign_fold:'): return 'held_out'
    return 'descriptive' if g in DESCRIPTIVE else None


def check_sizes(cfg, M, ident):
    """Problems with the protocol sizes of the plan: registration, integer counts, roles, equality with the authenticated inputs identity."""
    bad = []; sizes = M.get('protocol_sizes') or {}
    if not isinstance(ident, dict) or not isinstance(ident.get('protocols'), dict): return ['inputs identity missing or malformed']
    for lane, L in cfg['plan']['lanes'].items():
        for p in L['protocols']:
            g = p['protocol']; role = registered_role(cfg, g); z = sizes.get(g)
            if role is None: bad.append(f'protocol {g} of the plan is not a registered held-out or declared descriptive protocol'); continue
            if not isinstance(z, dict): bad.append(f'protocol_sizes.{g} missing'); continue
            for k in ('fit', 'stop', 'scored'):
                v = z.get(k)
                if not _count(v): bad.append(f'protocol_sizes.{g}.{k} is not an integer count ({v!r})'); continue
                if not (v == 0 if (k == 'scored' and role == 'descriptive') else v > 0): bad.append(f'protocol_sizes.{g}.{k} = {v} is invalid for a {role} protocol')
            ref = (ident['protocols'].get(g) or {}).get('sizes') or {}
            if any(z.get(k) != ref.get(k) for k in ('fit', 'stop', 'scored')): bad.append(f'protocol_sizes.{g} differ from the authenticated inputs identity ({ref})')
    return bad


def required(cfg, M, ident=None, ident_sha=None):
    """(missing / invalid list, plan items) for the plan of the recipe against the measurement record M and the authenticated inputs identity."""
    miss = []; items = []
    def need(path, val):
        if not _ok(val): miss.append(path)
        return val
    miss += check_sizes(cfg, M, ident)
    if not M.get('inputs_identity_sha256') or M.get('inputs_identity_sha256') != ident_sha: miss.append('inputs_identity_sha256: the measurement record is not bound to the authenticated inputs identity')
    sizes = M.get('protocol_sizes', {}); E = M.get('evaluation_seconds_per_row', {}); ep = M.get('epoch_seconds', {})
    need('epoch_reference_fit_rows', M.get('epoch_reference_fit_rows')); need('fit_setup_seconds', M.get('fit_setup_seconds')); need('evaluation_overhead_seconds', M.get('evaluation_overhead_seconds'))
    need('evaluation_reference_rows', M.get('evaluation_reference_rows'))
    for lane, L in cfg['plan']['lanes'].items():
        for s in L['setup']: need(f'setup_seconds.{s}', M.get('setup_seconds', {}).get(s))
        for p in L['protocols']:
            g = p['protocol']; held = registered_role(cfg, g) == 'held_out'   # from the registration, never from a measurement
            for s in p.get('pre', []): need(f'pre_seconds.{s}.{g}' if s == 'overlap' else f'pre_seconds.{s}', (M.get('pre_seconds', {}).get(s, {}) or {}).get(g) if s == 'overlap' else M.get('pre_seconds', {}).get(s))
            for v in p['required_fits'] + p.get('optional_fits', []):
                need(f'epoch_seconds.{v}', ep.get(v))
                if v in RESIDUAL_VARIANTS: need('residual_diagnostics_seconds_per_fit_row', M.get('residual_diagnostics_seconds_per_fit_row'))
            need('evaluation_seconds_per_row.law', E.get('law')); need('evaluation_seconds_per_row.description_law', E.get('description_law'))
            if held: need('evaluation_seconds_per_row.area', E.get('area'))
            items.append((lane, g, p, held))
        for it in L['post']: need(f'post_seconds.{it[0]}', M.get('post_seconds', {}).get(it[0]))
    F = M.get('finalisation') or {}
    for k in ('pooled_seconds', 'verify_pooled_seconds', 'receipt_seconds', 'sha256_gb_per_s', 'atoms_npz_gb'): need(f'finalisation.{k}', F.get(k))
    return miss, items


def laws_on_evaluated_rows(p):
    """Law panels the evaluation computes for a protocol's fits (evaluate.SCORED_LAWS + the references)."""
    f = set(p['required_fits'] + p.get('optional_fits', [])); n = 1   # blind_provider
    n += ('control' in f) + 3 * ('sc' in f) + ('sc_free' in f) + 2 * ('sc_weak' in f)
    if not p['protocol'].startswith('campaign_fold:'): n += 1   # marginal_empirical computed (r3 panels are read, not recomputed, for campaign folds)
    return n


def description_laws(p):
    f = set(p['required_fits'] + p.get('optional_fits', [])); n = 4 * ('sc' in f) + ('control' in f) + ('sc_free' in f)
    n += 2 if p['protocol'].startswith('campaign_fold:') else 1   # r3 multires + blind on the fit rows, or the in-sample empirical blind law
    return n


def forecast(cfg, M, ident=None, ident_sha=None, faults_per_lane=3, stalls_per_lane=1):   # without the authenticated identity: refused (fail closed)
    miss, items = required(cfg, M, ident, ident_sha)
    if miss: raise Incomplete(sorted(set(miss)))
    E = cfg['field']['epochs']; ep = M['epoch_seconds']; ref = M['epoch_reference_fit_rows']; Er = M['evaluation_seconds_per_row']; F = M['finalisation']; sizes = M['protocol_sizes']
    fault_s = CHECKPOINT_S + M['fit_setup_seconds'] + RETRY_SLEEP_S; stall_s = STALL_S + KILL_S + RETRY_SLEEP_S + CHECKPOINT_S + M['fit_setup_seconds']
    mr = M.get('ratio_4090'); measured_ratio = isinstance(mr, (list, tuple)) and len(mr) == 2 and all(_ok(x) for x in mr); r4 = tuple(mr) if measured_ratio else RATIO_4090
    lanes = {}
    for lane, L in cfg['plan']['lanes'].items():
        r = r4 if L.get('card') == '4090' else (1.0, 1.0); card = 0.0; cpu = sum(M['setup_seconds'][s] for s in L['setup']); rows = []
        start = GATE_S + (0.0 if L['setup'] else M['setup_seconds']['inputs'] + WAIT_POLL_S); cpu += start
        for (ln, g, p, held) in items:
            if ln != lane: continue
            z = sizes[g]; nf = z['fit']; fits = p['required_fits'] + p.get('optional_fits', []); fit_s = 0.0; by_fit = {}
            for v in fits:
                by_fit[v] = M['fit_setup_seconds'] + E * ep[v] * nf / ref + (M['residual_diagnostics_seconds_per_fit_row'] * nf if v in RESIDUAL_VARIANTS else 0.0); fit_s += by_fit[v]
            pre_card = M['pre_seconds']['atoms'] if 'atoms' in p.get('pre', []) else 0.0; pre_cpu = M['pre_seconds']['overlap'][g] if 'overlap' in p.get('pre', []) else 0.0
            # the per-process overhead (table load, the fields' laws on the evaluated rows, r3 authentication, strata, calibration, bootstraps) grows
            # with the evaluated rows: scaled up (never down) from the measured fold
            n_ev = z['scored'] if held else z['stop']; ovh = M['evaluation_overhead_seconds'] * max(1.0, n_ev / M['evaluation_reference_rows'])
            ev = ovh + laws_on_evaluated_rows(p) * Er['law'] * n_ev + description_laws(p) * Er['description_law'] * nf + (Er['area'] * n_ev if held else 0.0)
            card += fit_s + pre_card; cpu += pre_cpu + ev
            law1, desc1, area = Er['law'] * n_ev, Er['description_law'] * nf, (Er['area'] * n_ev if held else 0.0)
            roles = dict(primary_endpoint=law1, preservation=law1 + 2 * desc1 + area, diagnostics=(laws_on_evaluated_rows(p) - 2) * law1 + (description_laws(p) - 2) * desc1, process_overhead=ovh)
            rows.append(dict(protocol=g, fits=fits, fit_hours_5090=(fit_s + pre_card) / 3600, fit_hours_5090_by_variant={v: x / 3600 for v, x in by_fit.items()}, evaluation_hours=ev / 3600,
                             evaluation_hours_by_role={k: x / 3600 for k, x in roles.items()}, evaluated_rows=n_ev, fit_rows=nf))
        post_card = sum(M['post_seconds'][it[0]] for it in L['post'] if it[0] == 'export'); post_cpu = sum(M['post_seconds'][it[0]] for it in L['post'] if it[0] != 'export'); card += post_card; cpu += post_cpu
        verify_s = 3 * (F['atoms_npz_gb'] * len([1 for (ln, g, p, h) in items if ln == lane]) * 1.05) / F['sha256_gb_per_s']
        allowance = faults_per_lane * fault_s + stalls_per_lane * stall_s
        lanes[lane] = dict(card=L.get('card'), ratio=r, card_hours=[card * r[0] / 3600, card * r[1] / 3600], cpu_hours=cpu / 3600, start_hours=start / 3600, verification_hours=verify_s / 3600, allowance_hours=allowance / 3600,
                           total_hours=[(card * r[0] + cpu + verify_s + allowance) / 3600, (card * r[1] + cpu + verify_s + allowance) / 3600], items=rows)
    final_s = F['pooled_seconds'] + F['verify_pooled_seconds'] + F['receipt_seconds'] + sum(F['atoms_npz_gb'] * len([1 for (ln, g, p, h) in items if ln == l]) * 1.05 for l in lanes) / F['sha256_gb_per_s']
    two = max(v['total_hours'][1] for v in lanes.values()) + final_s / 3600
    one = sum(v['card_hours'][0] / v['ratio'][0] + v['cpu_hours'] + v['verification_hours'] + v['allowance_hours'] for v in lanes.values()) + final_s / 3600
    # every plan protocol, planned fit and mandatory evaluation role must carry a positive cost (nothing is dropped silently)
    zero = [f"{v['card']} {it['protocol']} {k}" for v in lanes.values() for it in v['items'] for k, x in list(it['fit_hours_5090_by_variant'].items()) + [('evaluation', it['evaluation_hours'])] if not _ok(x)]
    zero += [f"{it['protocol']} {k}" for v in lanes.values() for it in v['items'] for k in (('primary_endpoint', 'preservation', 'diagnostics', 'process_overhead') if registered_role(cfg, it['protocol']) == 'held_out' else ('diagnostics', 'process_overhead'))
             if not _ok(it['evaluation_hours_by_role'][k])]
    planned = {p['protocol'] for L in cfg['plan']['lanes'].values() for p in L['protocols']}; priced = {it['protocol'] for v in lanes.values() for it in v['items']}
    if zero or planned != priced: raise Incomplete(sorted(set(zero)) + ([f'unpriced protocols {sorted(planned - priced)}'] if planned != priced else []))
    budget = cfg.get('budget_hours', 24); role_tot = {}; var_tot = {}
    for v in lanes.values():
        for it in v['items']:
            for k, x in it['evaluation_hours_by_role'].items(): role_tot[k] = role_tot.get(k, 0.0) + x
            for k, x in it['fit_hours_5090_by_variant'].items(): var_tot[k] = var_tot.get(k, 0.0) + x
    return dict(complete=True, epochs_cap=E, epoch_seconds=ep, measurements=M.get('labels'), ratio_4090=dict(value=list(r4), label='measured on identical bounded fits' if measured_ratio else 'transferred (campaign-2 read-outs)'), lanes=lanes, finalisation_hours=final_s / 3600, two_lane_end_to_end_hours=two, one_card_sequential_hours=one,
                protocol_sizes=dict(source='the authenticated inputs identity (sha256 bound in the measurement record)', inputs_identity_sha256=ident_sha, roles={g: registered_role(cfg, g) for g in sorted(priced)}),
                finalisation_labels=dict(pooled_seconds='transferred: measured on the bounded fold-3 evaluation, scaled by rows to every campaign fold', verify_pooled_seconds='transferred: measured on the bounded fold-3 evaluation (the verdict is recomputed), scaled by rows',
                                         receipt_seconds='measured (engineering receipt writer; the production receipt adds the lane verification priced by the hashing rate)', sha256_gb_per_s='measured: the slower of a cold and a warm read of an r3 atoms archive'),
                budget_hours=budget, within_budget=bool(two <= budget), allowances=dict(faults_per_lane=faults_per_lane, seconds_per_fault=fault_s, stalls_per_lane=stalls_per_lane, seconds_per_stall=stall_s, label='assumed counts'),
                labels=dict(measured='fit epochs (5090) per variant at a reference fit size, per-fit setup, residual diagnostics per fit row, overlap per protocol, inputs, atoms, per-row evaluation rates, export, examples, pooled, receipt, hashing',
                            constants='the memory gate (two 45 s RAM checks + one 300 s settle of the other lane) and the 60 s inputs poll of a lane without the setup stage (script constants; included in the lane CPU hours)',
                            transferred='4090 / 5090 ratio (campaign-2 read-outs); epochs and per-row rates scaled to each protocol\'s fit / evaluated rows', assumed='fault and stall counts per lane'),
                cost_by_role=dict(evaluation_cpu_hours=role_tot, fit_hours_5090_equivalent=var_tot,
                                  roles=dict(primary_endpoint='the sc_pp law panel on the evaluated rows (E1, U1; r3 panels are read, not recomputed)',
                                             preservation='the blind_provider panel (P0), the image / relation spaces of the sc_pp panel (P1, P2: no extra cost), the area parts (P3) and the two description panels of D1',
                                             diagnostics='the other law and description panels',
                                             process_overhead='shared by every role: table load, the fields\' laws on the evaluated rows, r3 authentication, strata, calibration, separation, bootstraps, writing'),
                                  fits=dict(sc='the registered field (primary); its residual curvature proxies included', control='the one matched control', sc_free='identifiability sensitivity (residual-free limit)', sc_weak='identifiability sensitivity (weak prior)')),
                not_an_upper_bound=True, note='fits are priced at their epoch cap; the area parts are priced per evaluated row of the measured fold (transferred)')


def example_measurements(cfg):
    """A complete, positive measurement record (for the fail-closed tests only; not a measurement)."""
    sizes = {p: dict(fit=130000, stop=12000, scored=35000) for p in cfg['protocol']['all'] if p.startswith('campaign_fold:')}; sizes['descriptive_campaign'] = dict(fit=166197, stop=12487, scored=0)
    return dict(epoch_seconds={v: 10.0 for v in ('control', 'sc', 'sc_free', 'sc_weak')}, epoch_reference_fit_rows=130000, fit_setup_seconds=60.0, residual_diagnostics_seconds_per_fit_row=1e-4, evaluation_overhead_seconds=120.0, evaluation_reference_rows=27105, inputs_identity_sha256='example',
                setup_seconds=dict(inputs=60.0), pre_seconds=dict(overlap={p: 30.0 for p in cfg['protocol']['all']}, atoms=150.0), evaluation_seconds_per_row=dict(law=1e-3, description_law=4e-4, area=0.02),
                post_seconds=dict(export=600.0, examples=60.0), protocol_sizes=sizes, finalisation=dict(pooled_seconds=30.0, verify_pooled_seconds=10.0, receipt_seconds=20.0, sha256_gb_per_s=2.0, atoms_npz_gb=5.2), labels='synthetic example')


def example_identity(M):
    """The inputs identity matching example_measurements (for the fail-closed tests only)."""
    return dict(protocols={g: dict(sizes=dict(z)) for g, z in M['protocol_sizes'].items()})


if __name__ == '__main__':
    import hashlib
    ap = argparse.ArgumentParser(); ap.add_argument('--measurements', required=True); ap.add_argument('--identity', required=True, help='the generation\'s inputs/identity.json (authenticated sizes)')
    ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_sc_recipe_20261020.json'); ap.add_argument('--out')
    ap.add_argument('--faults-per-lane', type=int, default=3); ap.add_argument('--stalls-per-lane', type=int, default=1); a = ap.parse_args()
    cfg = json.load(open(a.recipe)); M = json.load(open(a.measurements)); ident = json.load(open(a.identity)); ident_sha = hashlib.sha256(open(a.identity, 'rb').read()).hexdigest()
    try: res = forecast(cfg, M, ident, ident_sha, a.faults_per_lane, a.stalls_per_lane)
    except Incomplete as e: res = dict(complete=False, missing=e.args[0], note='forecast INCOMPLETE: required timing evidence or registered work is missing or invalid; no total is reported')
    if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'lanes'}, indent=1)); sys.exit(0 if res['complete'] else 2)
