#!/usr/bin/env python
"""Forecast of the COMPLETE executable plan of the joint visual / geographic field: runtime, host memory, card memory and disk, failing
closed (adapted from the accepted generation's scripts/biel_field_sc/forecast_sc.py, which is bound and unchanged).

The required work is derived from the recipe plan (never from what exists on disk): every lane's setup (cells, inputs), every protocol's
pre stages (pairs, lambda, adapter pretraining priced at its epoch cap), every planned fit (the four arm-B grid weights and the C arms,
priced at the field's epoch cap; patience may stop earlier and a capped fit is not converged) with the residual diagnostics of residual
arms, the weight selection, every campaign fold's evaluation (rates measured on a FULL-row fold-3 evaluation: laws, expected-distance
products, panels and area parts scale with evaluated rows; held-out pairs, recurring node pairs and representation parts are fixed-size;
descriptions scale with fit rows; the process overhead scales up, never down), the export and its examples, the pooled verdict, its
verification, the receipt and verification hashing, and the driver's fault / stall / retry allowances. Every value must be present, finite
and positive; otherwise the forecast is INCOMPLETE and reports no total (exit 2). The protocol sizes come from, and must equal, the
authenticated inputs identity (its sha256 bound in the measurement record).
Memory: per lane the peak host RSS and the peak card memory of every stage kind the lane runs (measured per step); the worst case of both
lanes at their peaks together, plus the declared reservations of other lanes still running (the national lane reserves 24 GiB per unit),
against the host's measured total; the card peak against each card's capacity. Disk: per protocol the pair pools, the adapter, every
planned fit folder (model, residual diagnostics, checkpoint, curves), the evaluation scaled by evaluated rows, the export and the inputs,
against EXTERNAL_2's measured free space and the declared 100 GiB floor. Every item must be measured; otherwise the forecast is incomplete.
Resource waiting (card admission while another lane owns a card) is a declared, separately reported term: it is not forecastable from this
machine's measurements and is never folded into the totals.
Labels: measured (bounded runs on this machine), transferred (the 4090 / 5090 ratio measured on identical bounded fits; rates scaled to each
protocol's rows), assumed (fault and stall counts). The reference card (reference_card, 5090 or 4090) is the card whose bounded fold-3 plan
priced every arm; the other card's lane is scaled by the measured ratio (4090 = 5090 x ratio, so a 5090 lane priced from a 4090 reference
is 4090 / ratio).
Execution: 'cards' (the registered plan: lane A on the 4090, lane B on the 5090; card stages must be priced from fits measured ON A CARD,
never from CPU timings) or 'cpu' (the same plan with every stage on the CPU, one stage at a time, priced from fits measured on the CPU:
the fallback while no card is released; both lanes run one after the other because concurrent CPU lanes would share the same cores).
Usage: forecast_jf.py --measurements <json> --identity <inputs/identity.json> [--execution cards|cpu] [--recipe <json>] [--out <json>]"""
import argparse, json, math, sys
from pathlib import Path

RETRY_SLEEP_S, STALL_S, CHECKPOINT_S, KILL_S = 90.0, 1800.0, 300.0, 10.0
GATE_S = 2 * 45.0 + 300.0; WAIT_POLL_S = 60.0
DESCRIPTIVE = ('descriptive_campaign',)
GRID = ('B_rho0.1', 'B_rho0.3', 'B_rho1', 'B_rho3')
CARD_GB = {'4090': 24.0, '5090': 32.0}; DISK_FLOOR_GB = 100.0; OTHER_LANE_RESERVE_GB = 24.0
HOST_KINDS = ('inputs', 'pairs', 'lambda', 'pretrain', 'fit', 'select', 'evaluate', 'export', 'examples'); CARD_KINDS = ('lambda', 'pretrain', 'fit')   # the r2 driver runs the export on the CPU


class Incomplete(Exception): pass


def _ok(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _count(x): return isinstance(x, int) and not isinstance(x, bool)


def role(cfg, g):
    if g not in cfg['protocol']['all']: return None
    return 'held_out' if g.startswith('campaign_fold:') else ('descriptive' if g in DESCRIPTIVE else None)


def residual_arm(a): return a in GRID or a in ('C_b', 'C_f', 'C', 'C_weak')


def check_sizes(cfg, M, ident):
    bad = []; sizes = M.get('protocol_sizes') or {}
    if not isinstance(ident, dict) or not isinstance(ident.get('protocols'), dict): return ['inputs identity missing or malformed']
    for L in cfg['plan']['lanes'].values():
        for p in L['protocols']:
            g = p['protocol']; r = role(cfg, g); z = sizes.get(g)
            if r is None: bad.append(f'protocol {g} of the plan is not registered'); continue
            if not isinstance(z, dict): bad.append(f'protocol_sizes.{g} missing'); continue
            for k in ('fit', 'stop', 'scored'):
                v = z.get(k)
                if not _count(v): bad.append(f'protocol_sizes.{g}.{k} is not an integer count ({v!r})'); continue
                if not (v == 0 if (k == 'scored' and r == 'descriptive') else v > 0): bad.append(f'protocol_sizes.{g}.{k} = {v} is invalid for a {r} protocol')
            ref = (ident['protocols'].get(g) or {}).get('sizes') or {}
            if any(z.get(k) != ref.get(k) for k in ('fit', 'stop', 'scored')): bad.append(f'protocol_sizes.{g} differ from the authenticated inputs identity')
    return bad


def epoch_key(M, a):
    """Every planned arm needs an explicit measured or labelled transferred cost."""
    return (M.get('epoch_seconds') or {}).get(a)


def required(cfg, M, ident, ident_sha, execution='cards'):
    miss = []; want = 'cuda' if execution == 'cards' else 'cpu'
    if M.get('fit_device') != want: miss.append(f"fit_device: a {execution} forecast is priced from fits measured on {want} (the measurements were taken on {M.get('fit_device')!r})")
    def need(path, val):
        if not _ok(val): miss.append(path)
        return val
    miss += check_sizes(cfg, M, ident)
    if not M.get('inputs_identity_sha256') or M.get('inputs_identity_sha256') != ident_sha: miss.append('inputs_identity_sha256: the measurement record is not bound to the authenticated inputs identity')
    need('epoch_reference_fit_rows', M.get('epoch_reference_fit_rows')); need('fit_setup_seconds', M.get('fit_setup_seconds')); need('residual_diagnostics_seconds_per_fit_row', M.get('residual_diagnostics_seconds_per_fit_row'))
    need('pretrain_epoch_seconds', M.get('pretrain_epoch_seconds')); need('pretrain_setup_seconds', M.get('pretrain_setup_seconds'))
    need('card_stage_seconds.lambda_', (M.get('card_stage_seconds') or {}).get('lambda_')); need('cpu_stage_seconds.pairs', (M.get('cpu_stage_seconds') or {}).get('pairs')); need('cpu_stage_seconds.select', (M.get('cpu_stage_seconds') or {}).get('select'))
    r4 = M.get('ratio_4090')
    if execution == 'cards' and not (isinstance(r4, (list, tuple)) and len(r4) == 2 and all(_ok(x) for x in r4)): miss.append('ratio_4090 (measured on identical bounded fits on both cards)')
    if execution == 'cards' and M.get('reference_card') not in ('5090', '4090'): miss.append('reference_card (the card whose bounded plan priced every arm: 5090 or 4090)')
    for lane, L in cfg['plan']['lanes'].items():
        for s in L.get('setup', []): need(f'setup_seconds.{s}', (M.get('setup_seconds') or {}).get(s))
        for p in L['protocols']:
            for a in p.get('arms', []):
                if a != 'select': need(f'epoch_seconds.{a}', epoch_key(M, a))
            if p.get('evaluate', True) and p['protocol'].startswith('campaign_fold:'):
                E = M.get('evaluation') or {}
                if not E.get('full_rows'): miss.append('evaluation: a FULL-row fold-3 evaluation is required (a bounded-row evaluation does not price fixed-size parts)')
                for k in ('law', 'pd', 'panel', 'check', 'pairs', 'recurring', 'area', 'desc', 'representation'): need(f'evaluation.seconds_by_kind.{k}', (E.get('seconds_by_kind') or {}).get(k))
                need('evaluation.overhead', E.get('overhead')); need('evaluation.rows', E.get('rows'))
        for it in L.get('post', []): need(f'cpu_stage_seconds.{it[0]}', (M.get('cpu_stage_seconds') or {}).get(it[0]))   # export and examples run on the CPU
    F = M.get('finalisation') or {}
    for k in ('pooled_seconds_per_fold', 'verify_pooled_seconds_per_fold', 'receipt_seconds', 'sha256_gb_per_s', 'evaluation_gb_per_fold'): need(f'finalisation.{k}', F.get(k))
    Mm = M.get('memory') or {}; Dk = M.get('disk') or {}; H = M.get('host') or {}
    for k in HOST_KINDS: need(f'memory.host_peak_gb.{k}', (Mm.get('host_peak_gb') or {}).get(k))
    if execution == 'cards':
        for k in CARD_KINDS: need(f'memory.card_peak_gb.{k}', (Mm.get('card_peak_gb') or {}).get(k))
    for k in ('pairs_bytes', 'adapter_bytes', 'evaluation_full_rows_bytes', 'export_bytes', 'inputs_bytes'): need(f'disk.{k}', Dk.get(k))
    for lane, L in cfg['plan']['lanes'].items():
        for p in L['protocols']:
            for a in p.get('arms', []):
                if a != 'select': need(f'disk.fit_bytes.{a}', (Dk.get('fit_bytes') or {}).get(a))
    need('host.total_gb', H.get('total_gb')); need('host.external2_free_gb', H.get('external2_free_gb'))
    return miss


def forecast(cfg, M, ident=None, ident_sha=None, faults_per_lane=3, stalls_per_lane=1, execution='cards'):
    if execution not in ('cards', 'cpu'): raise ValueError(f'unknown execution {execution!r}')
    miss = required(cfg, M, ident, ident_sha, execution)
    if miss: raise Incomplete(sorted(set(miss)))
    cpu_x = execution == 'cpu'; CAP = cfg['field']['epochs']; PCAP = cfg['adapter']['pretrain']['epochs']; ref = M['epoch_reference_fit_rows']; sizes = M['protocol_sizes']; E = M.get('evaluation') or {}; F = M['finalisation']
    r4 = (1.0, 1.0) if cpu_x else tuple(M['ratio_4090']); ref_card = None if cpu_x else M['reference_card']
    def mult(card):   # (low, high) factor from reference-card seconds to this lane's card
        if cpu_x or card == ref_card: return (1.0, 1.0)
        return r4 if card == '4090' else (1.0 / r4[1], 1.0 / r4[0])
    fault_s = CHECKPOINT_S + M['fit_setup_seconds'] + RETRY_SLEEP_S; stall_s = STALL_S + KILL_S + RETRY_SLEEP_S + CHECKPOINT_S + M['fit_setup_seconds']
    ev_ref = sizes['campaign_fold:3']; lanes = {}
    for lane, L in cfg['plan']['lanes'].items():
        r = mult(L.get('card')); card = 0.0; cpu = sum(M['setup_seconds'][s] for s in L.get('setup', [])); items = []
        start = GATE_S + (0.0 if L.get('setup') else M['setup_seconds']['inputs'] + WAIT_POLL_S); cpu += start
        for p in L['protocols']:
            g = p['protocol']; z = sizes[g]; nf = z['fit']; by = {}
            pre_card = M['card_stage_seconds']['lambda_'] + M['pretrain_setup_seconds'] + PCAP * M['pretrain_epoch_seconds'] * nf / ref; pre_cpu = M['cpu_stage_seconds']['pairs']
            for a in p.get('arms', []):
                if a == 'select': continue
                by[a] = M['fit_setup_seconds'] + CAP * epoch_key(M, a) * nf / ref + (M['residual_diagnostics_seconds_per_fit_row'] * nf if residual_arm(a) else 0.0)
            sel = M['cpu_stage_seconds']['select'] if 'select' in p.get('arms', []) else 0.0; ev = 0.0; ev_parts = {}
            if p.get('evaluate', True) and g.startswith('campaign_fold:'):
                s = E['seconds_by_kind']; k_rows = z['scored'] / ev_ref['scored']; k_fit = nf / ev_ref['fit']
                ev_parts = dict(per_row=(s['law'] + s['pd'] + s['panel'] + s['check'] + s['area']) * k_rows, fixed=s['pairs'] + s['recurring'] + s['representation'], per_fit_row=s['desc'] * k_fit,
                                overhead=E['overhead'] * max(1.0, k_rows))
                ev = sum(ev_parts.values())
            card += pre_card + sum(by.values()); cpu += pre_cpu + sel + ev
            items.append(dict(protocol=g, fit_rows=nf, scored_rows=z['scored'], pre_card_hours=pre_card / 3600, fit_hours_by_arm={a: x / 3600 for a, x in by.items()}, fit_hours=sum(by.values()) / 3600,
                              selection_hours=sel / 3600, evaluation_hours=ev / 3600, evaluation_hours_by_part={k: x / 3600 for k, x in ev_parts.items()}))
        cpu += sum(M['cpu_stage_seconds'][it[0]] for it in L.get('post', [])); n_ev = len([1 for p in L['protocols'] if p.get('evaluate', True) and p['protocol'].startswith('campaign_fold:')])
        verify_s = 3 * F['evaluation_gb_per_fold'] * n_ev / F['sha256_gb_per_s']; allowance = faults_per_lane * fault_s + stalls_per_lane * stall_s
        lanes[lane] = dict(card=L.get('card'), ratio=list(r), card_hours=[card * r[0] / 3600, card * r[1] / 3600], cpu_hours=cpu / 3600, start_hours=start / 3600, verification_hours=verify_s / 3600, allowance_hours=allowance / 3600,
                           total_hours=[(card * r[0] + cpu + verify_s + allowance) / 3600, (card * r[1] + cpu + verify_s + allowance) / 3600], items=items)
    nf_ = len(cfg['plan']['final']['pooled']); final_s = nf_ * (F['pooled_seconds_per_fold'] + F['verify_pooled_seconds_per_fold']) + F['receipt_seconds'] + 2 * nf_ * F['evaluation_gb_per_fold'] / F['sha256_gb_per_s']
    two = None if cpu_x else max(v['total_hours'][1] for v in lanes.values()) + final_s / 3600
    one = sum(v['card_hours'][0] / v['ratio'][0] + v['cpu_hours'] + v['verification_hours'] + v['allowance_hours'] for v in lanes.values()) + final_s / 3600
    zero = [f"{it['protocol']} {a}" for v in lanes.values() for it in v['items'] for a, x in it['fit_hours_by_arm'].items() if not _ok(x)]
    planned = {p['protocol'] for L in cfg['plan']['lanes'].values() for p in L['protocols']}; priced = {it['protocol'] for v in lanes.values() for it in v['items']}
    if zero or planned != priced: raise Incomplete(sorted(set(zero)) + ([f'unpriced protocols {sorted(planned - priced)}'] if planned != priced else []))
    budget = cfg.get('budget_hours', 24); arm_tot = {}
    for v in lanes.values():
        for it in v['items']:
            for a, x in it['fit_hours_by_arm'].items(): arm_tot[a] = arm_tot.get(a, 0.0) + x
    Mm, Dk, H = M['memory'], M['disk'], M['host']; mem = {}
    for lane, L in cfg['plan']['lanes'].items():
        kinds = set(L.get('setup', [])) | {'pairs', 'lambda', 'pretrain', 'fit', 'select'} | ({'evaluate'} if any(p.get('evaluate', True) and p['protocol'].startswith('campaign_fold:') for p in L['protocols']) else set()) | {it[0] for it in L.get('post', [])}
        kinds = {('inputs' if k == 'cells' else k) for k in kinds}
        if cpu_x: mem[lane] = dict(card=None, host_peak_gb=max(Mm['host_peak_gb'][k] for k in kinds), card_peak_gb=None, card_capacity_gb=None, card_fits=None); continue
        mem[lane] = dict(card=L.get('card'), host_peak_gb=max(Mm['host_peak_gb'][k] for k in kinds), card_peak_gb=max(Mm['card_peak_gb'][k] for k in kinds if k in CARD_KINDS), card_capacity_gb=CARD_GB.get(L.get('card')))
        mem[lane]['card_fits'] = bool(mem[lane]['card_peak_gb'] <= CARD_GB.get(L.get('card'), 0.0) - 1.0)
    both = max(v['host_peak_gb'] for v in mem.values()) if cpu_x else sum(v['host_peak_gb'] for v in mem.values()); others = int(M.get('other_lane_units', 2)) * OTHER_LANE_RESERVE_GB
    memory = dict(lanes=mem, both_lanes_at_peak_gb=both, other_lanes_reserved_gb=others, host_total_gb=H['total_gb'], headroom_gb=H['total_gb'] - both - others, host_fits=bool(both + others <= H['total_gb'] - 8.0),
                  note=('one stage at a time (CPU execution): the largest single step, plus the declared reservations of other lanes still running' if cpu_x else
                        'worst case: both lanes at their single largest step at the same time, plus the declared reservations of other lanes still running; the driver admits card stages only above its host-memory floor'))
    eref = sizes['campaign_fold:3']['scored']; per_protocol = {}
    for lane, L in cfg['plan']['lanes'].items():
        for p in L['protocols']:
            g = p['protocol']; arms = [a for a in p.get('arms', []) if a != 'select']; fb = Dk['fit_bytes']
            b = Dk['pairs_bytes'] + Dk['adapter_bytes'] + sum(fb[a] for a in arms) * sizes[g]['fit'] / sizes['campaign_fold:3']['fit']
            if p.get('evaluate', True) and g.startswith('campaign_fold:'): b += Dk['evaluation_full_rows_bytes'] * sizes[g]['scored'] / eref
            per_protocol[g] = b / 1e9
    total = sum(per_protocol.values()) + Dk['export_bytes'] / 1e9 + Dk['inputs_bytes'] / 1e9
    disk = dict(per_protocol_gb=per_protocol, export_gb=Dk['export_bytes'] / 1e9, total_gb=total, external2_free_gb=H['external2_free_gb'], floor_gb=DISK_FLOOR_GB, after_run_free_gb=H['external2_free_gb'] - total, disk_fits=bool(H['external2_free_gb'] - total >= DISK_FLOOR_GB),
                note='fit folders scaled by fit rows from fold 3 (they hold a checkpoint and residual diagnostics that grow with rows); evaluations by evaluated rows; pair pools and the adapter are fixed-size')
    end = one if cpu_x else two
    return dict(complete=True, execution=execution, reference_card=ref_card, priced_on='the CPU (one stage at a time)' if cpu_x else f'the {ref_card}; the other lane scaled by the measured 4090 / 5090 ratio', epochs_cap=CAP, pretrain_epochs_cap=PCAP, epoch_seconds=M['epoch_seconds'], memory=memory, disk=disk,
                resources_fit=bool(memory['host_fits'] and (cpu_x or all(v['card_fits'] for v in mem.values())) and disk['disk_fits']), ratio_4090=None if cpu_x else dict(value=list(r4), label='measured on identical bounded fits'), lanes=lanes, finalisation_hours=final_s / 3600,
                two_lane_end_to_end_hours=two, one_card_sequential_hours=None if cpu_x else one, cpu_sequential_hours=one if cpu_x else None, end_to_end_hours=end, budget_hours=budget, within_budget=bool(end <= budget), fit_hours_by_arm=arm_tot,
                resource_wait=dict(status='declared, not forecast', note='card admission waits while another lane owns a card (the national lane held both cards during this engineering); the launch starts only on released cards and the wait is reported separately'),
                allowances=dict(faults_per_lane=faults_per_lane, seconds_per_fault=fault_s, stalls_per_lane=stalls_per_lane, seconds_per_stall=stall_s, label='assumed counts'),
                labels=dict(measured='fit epochs per arm, per-fit setup, residual diagnostics per fit row, pretraining epochs and setup, lambda, pairs, selection, the full-row fold-3 evaluation parts and overhead, the CPU export, examples, finalisation and hashing',
                            transferred=('epochs scaled to each protocol\'s fit rows; evaluation parts scaled by evaluated or fit rows (fixed-size parts unscaled)' if cpu_x else 'the 4090 / 5090 ratio (identical bounded fits); epochs scaled to each protocol\'s fit rows; evaluation parts scaled by evaluated or fit rows (fixed-size parts unscaled)'), assumed='fault and stall counts per lane'),
                provenance=M.get('provenance', {}), protocol_sizes=dict(source='the authenticated inputs identity', inputs_identity_sha256=ident_sha), not_an_upper_bound=True, note='fits are priced at their epoch caps; transferred costs are itemised in provenance')


if __name__ == '__main__':
    import hashlib
    ap = argparse.ArgumentParser(); ap.add_argument('--measurements', required=True); ap.add_argument('--identity', required=True)
    ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'); ap.add_argument('--out')
    ap.add_argument('--faults-per-lane', type=int, default=3); ap.add_argument('--stalls-per-lane', type=int, default=1); ap.add_argument('--execution', default='cards', choices=['cards', 'cpu']); a = ap.parse_args()
    cfg = json.load(open(a.recipe)); M = json.load(open(a.measurements)); ident = json.load(open(a.identity)); ident_sha = hashlib.sha256(open(a.identity, 'rb').read()).hexdigest()
    try: res = forecast(cfg, M, ident, ident_sha, a.faults_per_lane, a.stalls_per_lane, a.execution)
    except Incomplete as e: res = dict(complete=False, execution=a.execution, missing=e.args[0], note='forecast INCOMPLETE: required timing evidence or registered work is missing or invalid; no total is reported')
    if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'lanes'}, indent=1)); sys.exit(0 if res['complete'] else 2)
