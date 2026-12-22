#!/usr/bin/env python
"""Forecast of the substantive run from MEASURED artefacts, failing closed (reviews r3 and r4, finding R4-1).

The REQUIRED timing list is derived from the executable plan and recipe, never from what happens to exist on disk:
  per fit variant in the plan        a per-epoch time (measured on the 5090, or a declared proxy variant that is itself measured)
  per protocol evaluation            every evaluation part the evaluation stage produces for that protocol's fit set (field laws, every
                                     reference rung, restricted / matched / reassigned / quantised / capture-mean references, the marginal)
                                     and every area radius (held-out protocols); unmeasured field laws use a declared measured proxy part
  setup, atoms, ladder at the registered size, export, examples, pair selection, comparison, comparison verification, receipt, hashing
Every value must be finite and positive; any missing or invalid one makes the forecast INCOMPLETE (complete = false, exit 2, no total).

Labels: measured (timed on this machine in the bounded runs), transferred (a measured time moved by a stated factor: the 4090 / 5090 ratio
from campaign-2 read-outs on identical work; per-row parts by scored rows; area parts carried from the measured capture fold, scaled up for
protocols evaluating more field laws), proxy (an unmeasured variant costed as a named measured one), assumed (fault / stall counts).
Fits are costed at their epoch cap; patience may stop them earlier and a capped fit is not converged. This is a forecast with stated
uncertainty, not a wall-clock upper bound: more faults or stalls than allowed, or an external-disk outage, can exceed it.
Usage: forecast_r3.py --gpu-bounded <dir> --fullrow <dir> --recipe <json> --bounded-log <GPU log> --cpu-log <CPU log> --finalisation <json> --pairs <json>
                      [--cpu-bounded <dir>] [--faults-per-lane 3] [--stalls-per-lane 1] [--out <json>]"""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np

FIT_PROXIES = dict(fourier='multires', multires_obs='multires', multires_reassigned='multires', multires_zgeom_detached='multires', multires_zgeom_control='multires')
EVAL_PROXIES = {f'field_{k}': f'field_{v}' for k, v in FIT_PROXIES.items()}   # an atom-field law's evaluation part costs as the measured atom field's
NEIGHBOUR_KINDS = ('neighbour', 'neighbour_reassigned', 'neighbour_nbr')
RATIO_4090 = (1.40, 1.48)   # campaign-2 region-fold read-outs on identical work: wall 1.40, GPU-bound heads 1.45-1.48 (transferred)
RETRY_SLEEP_S, STALL_S, CHECKPOINT_S, KILL_S = 90.0, 1800.0, 300.0, 10.0   # the driver's settings (stall watchdog, retry wait, checkpoint interval)


class Incomplete(Exception): pass


def required_parts(cfg, fits, held_out):
    """Evaluation part names the evaluation stage produces for a protocol with these fits (mirrors stages.evaluate_stage)."""
    E = cfg['evaluation']; p = [f'field_{v}' for v in fits]
    if 'neighbour' in fits: p.append('field_neighbour_other_campaign')
    p += [f'ref_r{r:g}' for r in E['reference_radii_m']] + [f'ref_k{k}' for k in E['reference_k']]
    p += [f'ref_k{k}_{x}' for x in ('other_campaign', 'other_provider') for k in E['restricted_k']]
    for r in E['matched_radii_m']:
        p += [f'ref_r{r:g}_{x}' for x in ('other_campaign', 'support_matched', 'other_campaign_same_provider', 'same_provider_support_matched', 'distance_matched', 'same_provider_distance_matched')]
    p += [f'ref_k{k}_reassigned' for k in E['restricted_k']] + ['ref_k16_capture_means', 'ref_k16_quantised', 'marginal_empirical']
    area = [f'area_r{r:g}' for r in E['area_radii_m']] if held_out else []
    return p, area


def _valid(x): return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def forecast(gpu_bounded, fullrow, recipe, bounded_log, finalisation, pairs, cpu_log, cpu_bounded=None, faults_per_lane=3, stalls_per_lane=1):
    B, F = Path(gpu_bounded), Path(fullrow); cfg = json.load(open(recipe)); E = int(cfg['field']['epochs']); missing = []
    try: sizes = {p: v['sizes'] for p, v in json.load(open(B / 'inputs/identity.json'))['protocols'].items()}
    except FileNotFoundError: raise Incomplete(['inputs/identity.json (protocol sizes)'])
    # ---- fit epochs and per-fit overhead (GPU fits: curves + walls in the bounded log)
    glog = Path(bounded_log).read_text() if Path(bounded_log).exists() else ''
    ep, epoch_sum = {}, {}
    for p in ('capture_fold_0', 'campaign_fold_0'):
        for f in sorted((B / 'runs' / p / 'fits').glob('*')) if (B / 'runs' / p / 'fits').exists() else []:
            try: c = json.load(open(f / 'curves.json')); rec = json.load(open(f / 'fit_record.json'))
            except FileNotFoundError: continue
            if not str(rec.get('device', '')).startswith('cuda'): continue
            s = [x['seconds'] for x in c]; ep.setdefault(f.name, []).append(float(np.diff([0.0] + s)[-1])); epoch_sum[(p, f.name)] = float(s[-1])
    ep = {k: float(np.mean(v)) for k, v in ep.items()}
    setup = [float(m.group(3)) - epoch_sum[(m.group(1).replace(':', '_'), m.group(2))] for m in re.finditer(r'== \[gpu\] fit --protocol (\S+) --variant (\S+) --epochs \d+[^\n]*\n(?:.*\n)*?   wall ([0-9.]+) s', glog)
             if (m.group(1).replace(':', '_'), m.group(2)) in epoch_sum]
    setup_s = float(np.median(setup)) if setup else None
    if not _valid(setup_s): missing.append('per-fit overhead (GPU fit walls matched to their curves)')
    lanes_cfg = cfg['plan']['lanes']; variants = sorted({v for L in lanes_cfg.values() for p in L['protocols'] for v in p['required_fits'] + p['optional_fits']}); epoch_s = {}
    for v in variants:
        if _valid(ep.get(v)): epoch_s[v] = (ep[v], 'measured (5090)')
        elif v in FIT_PROXIES and _valid(ep.get(FIT_PROXIES[v])): epoch_s[v] = (ep[FIT_PROXIES[v]], f'proxy: {FIT_PROXIES[v]} epoch (5090)')
        else: missing.append(f'epoch time of {v}')
    atoms = [float(x) for x in re.findall(r'== \[gpu\] atoms .*\n(?:.*\n)*?   wall ([0-9.]+) s', glog)]
    atoms_s = float(np.mean(atoms)) if atoms else None
    if not _valid(atoms_s): missing.append('atoms wall (GPU)')
    # ---- evaluation parts (full-row CPU evaluation of capture_fold:0)
    parts = {}
    pdir = F / 'runs/capture_fold_0/evaluation/parts'
    for pj in pdir.glob('*.json') if pdir.exists() else []:
        try: parts[pj.stem] = float(json.load(open(pj))['seconds'])
        except (KeyError, ValueError, json.JSONDecodeError): parts[pj.stem] = None
    S = F / 'runs/capture_fold_0/evaluation/scores.json'; full = json.load(open(S)) if S.exists() else None
    if full is None or full.get('bounded'): missing.append('full-row evaluation of capture_fold:0 (unbounded scores.json)')
    measured_area_laws = len(next(iter(full['area'].values()))['persistence']) if full and full.get('area') else None
    n0 = sizes.get('capture_fold:0', {}).get('scored') or 0
    def part_time(name):
        if _valid(parts.get(name)): return parts[name], 'measured'
        if name in EVAL_PROXIES and _valid(parts.get(EVAL_PROXIES[name])): return parts[EVAL_PROXIES[name]], f'proxy: {EVAL_PROXIES[name]}'
        return None, None
    # ---- per-stage walls (bounded CPU log), finalisation and pair selection
    def wall(pat):
        m = re.findall(pat + r'.*\n(?:.*\n)*?   wall ([0-9.]+) s', glog_cpu); return float(m[-1]) if m else None
    glog_cpu = Path(cpu_log).read_text() if Path(cpu_log).exists() else ''
    ladder, export, examples, inputs_s = wall(r'== \[cpu\] ladder'), wall(r'== \[cpu\] export'), wall(r'== \[cpu\] examples'), wall(r'== \[cpu\] inputs')
    fin = json.load(open(finalisation)) if Path(finalisation).exists() else {}
    pr_ = json.load(open(pairs)) if Path(pairs).exists() else {}
    pair_s = max([v['seconds'] for v in pr_.values() if isinstance(v, dict) and 'seconds' in v], default=None)
    for name, val in (('ladder at the registered size', ladder), ('export', export), ('examples', examples), ('inputs', inputs_s), ('comparison', fin.get('compare_seconds')),
                      ('comparison verification', fin.get('verify_compare_seconds')), ('receipt', fin.get('receipt_seconds')), ('sha256 throughput', fin.get('sha256_gb_per_s')),
                      ('atoms archive size', fin.get('atoms_npz_gb')), ('pair selection', pair_s)):
        if not _valid(val): missing.append(f'{name} timing')
    # ---- every protocol's evaluation from its required part list
    evals = {}
    for L in lanes_cfg.values():
        for p in L['protocols']:
            g = p['protocol']; fits = p['required_fits'] + p['optional_fits']; held = (sizes.get(g, {}).get('scored') or 0) > 0
            point, area = required_parts(cfg, fits, held); n = sizes[g]['scored'] if held else sizes.get(g, {}).get('stop', 0); f_rows = n / n0 if n0 else None
            t_point, labels = 0.0, {}
            for name in point:
                t, lab = part_time(name)
                if t is None: missing.append(f'{g}: evaluation part {name}'); continue
                t_point += t * f_rows; labels[name] = lab
            t_area = 0.0
            if held:
                for name in area:
                    t, lab = part_time(name)
                    if t is None: missing.append(f'{g}: area part {name}'); continue
                    t_area += t
                n_laws = 2 + len(fits)   # fit, fit_quantised + one per fitted field law
                area_scale = max(1.0, n_laws / measured_area_laws) if measured_area_laws else None
                if area_scale is None: missing.append('measured area law count')
                else: t_area *= area_scale
            else: area_scale = None
            evals[g] = dict(point_seconds=t_point, area_seconds=t_area, rows_factor=f_rows, area_law_scale=area_scale, proxied_parts=sorted(k for k, v in labels.items() if v != 'measured'),
                            seconds=t_point + t_area + 60.0 + (pair_s or 0.0))   # + table load / index build per evaluation process (fixed, inside the measured walls)
    if missing: raise Incomplete(sorted(set(missing)))
    # ---- lanes
    def hash_s(gb): return gb / fin['sha256_gb_per_s']
    fault_s = CHECKPOINT_S + setup_s + 60.0 + RETRY_SLEEP_S; stall_s = STALL_S + KILL_S + RETRY_SLEEP_S + CHECKPOINT_S + setup_s + 60.0
    lanes = {}
    for lane, L in lanes_cfg.items():
        card = L.get('card'); r = (1.0, 1.0) if card == '5090' else RATIO_4090; card_s = cpu_s = 0.0; items = []
        for s in L['setup']: cpu_s += ladder if s == 'ladder' else inputs_s
        for p in L['protocols']:
            g = p['protocol']; fits = p['required_fits'] + p['optional_fits']; f = sum(setup_s + E * epoch_s[v][0] for v in fits) + atoms_s; card_s += f; cpu_s += evals[g]['seconds']
            items.append(dict(protocol=g, fits=fits, fit_hours_5090=f / 3600, evaluation_hours=evals[g]['seconds'] / 3600, fit_timing={v: epoch_s[v][1] for v in fits}, evaluation=evals[g]))
        for it in L['post']: cpu_s += export if it[0] == 'export' else examples
        verify_s = 3 * hash_s(fin['atoms_npz_gb'] * len(L['protocols']) * 1.05)   # lane-end verify, final-step verify, receipt verify; atoms dominate the hashed bytes
        allowance = faults_per_lane * fault_s + stalls_per_lane * stall_s
        lanes[lane] = dict(card=card, ratio=r, card_hours=[card_s * r[0] / 3600, card_s * r[1] / 3600], cpu_hours=cpu_s / 3600, verification_hours=verify_s / 3600, fault_and_stall_allowance_hours=allowance / 3600,
                           total_hours=[(card_s * r[0] + cpu_s + verify_s + allowance) / 3600, (card_s * r[1] + cpu_s + verify_s + allowance) / 3600], items=items)
    final_s = fin['compare_seconds'] + fin['verify_compare_seconds'] + fin['receipt_seconds'] + sum(3 * hash_s(fin['atoms_npz_gb'] * len(L['protocols']) * 1.05) for L in lanes_cfg.values()) / 3
    two = max(v['total_hours'][1] for v in lanes.values()) + final_s / 3600
    one = sum(v['card_hours'][0] / v['ratio'][0] + v['cpu_hours'] + v['verification_hours'] + v['fault_and_stall_allowance_hours'] for v in lanes.values()) + final_s / 3600
    out = dict(complete=True, epochs_cap=E, epoch_seconds=epoch_s, fit_setup_seconds=setup_s, atoms_seconds=atoms_s, ladder_seconds=ladder, export_seconds=export, examples_seconds=examples,
               pair_selection_seconds=pair_s, finalisation=dict(seconds=final_s, compare=fin['compare_seconds'], verify_compare=fin['verify_compare_seconds'], receipt=fin['receipt_seconds'], sha256_gb_per_s=fin['sha256_gb_per_s']),
               allowances=dict(faults_per_lane=faults_per_lane, seconds_per_fault=fault_s, stalls_per_lane=stalls_per_lane, seconds_per_stall=stall_s, label='assumed counts; per-event costs from the driver settings and measured setup'),
               measured_area_laws=measured_area_laws, lanes=lanes, two_gpu_end_to_end_hours=two, one_card_sequential_hours=one,
               labels=dict(measured='fit epochs (5090) and overhead, atoms, every full-row evaluation part of capture_fold:0, ladder, export, examples, pair selection, comparison, verification hashing, receipt',
                           transferred='4090 / 5090 ratio (campaign-2 read-outs); per-row parts by scored rows; area parts from the capture fold, scaled up by the number of field laws',
                           proxy=FIT_PROXIES, assumed='fault and stall counts per lane'), not_an_upper_bound=True)
    if cpu_bounded:
        cep = {}
        for p in ('capture_fold_0', 'campaign_fold_0'):
            for f in sorted((Path(cpu_bounded) / 'runs' / p / 'fits').glob('*')):
                try: c = json.load(open(f / 'curves.json')); rec = json.load(open(f / 'fit_record.json'))
                except FileNotFoundError: continue
                if str(rec.get('device', '')).startswith('cpu'): s = [x['seconds'] for x in c]; cep.setdefault(f.name, []).append(float(np.diff([0.0] + s)[-1]))
        cep = {k: float(np.mean(v)) for k, v in cep.items()}; miss = [v for v in variants if not _valid(cep.get(v)) and not _valid(cep.get(FIT_PROXIES.get(v, '')))]
        if miss: out['cpu_only'] = dict(complete=False, missing=[f'CPU epoch time of {v}' for v in miss])
        else:
            lh = {lane: (sum(setup_s + E * cep.get(v, cep.get(FIT_PROXIES.get(v, ''), 0.0)) for p in L['protocols'] for v in p['required_fits'] + p['optional_fits']) + 240.0 * len(L['protocols'])
                         + lanes[lane]['cpu_hours'] * 3600 + lanes[lane]['verification_hours'] * 3600 + lanes[lane]['fault_and_stall_allowance_hours'] * 3600) / 3600 for lane, L in lanes_cfg.items()}
            out['cpu_only'] = dict(complete=True, epoch_seconds_cpu=cep, lane_hours=lh, end_to_end_hours=max(lh.values()) + final_s / 3600, basis='CPU fit epochs measured with 4 threads at nice 19 beside the live campaign; atoms 4 min each on CPU')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu-bounded', required=True); ap.add_argument('--fullrow', required=True); ap.add_argument('--recipe', required=True); ap.add_argument('--bounded-log', required=True); ap.add_argument('--cpu-log', required=True)
    ap.add_argument('--finalisation', required=True); ap.add_argument('--pairs', required=True); ap.add_argument('--cpu-bounded'); ap.add_argument('--faults-per-lane', type=int, default=3); ap.add_argument('--stalls-per-lane', type=int, default=1); ap.add_argument('--out')
    a = ap.parse_args()
    try: res = forecast(a.gpu_bounded, a.fullrow, a.recipe, a.bounded_log, a.finalisation, a.pairs, a.cpu_log, a.cpu_bounded, a.faults_per_lane, a.stalls_per_lane)
    except Incomplete as e: res = dict(complete=False, missing=e.args[0], note='forecast INCOMPLETE: required timing evidence is missing or invalid; no total is reported')
    if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)); sys.exit(0 if res['complete'] else 2)
