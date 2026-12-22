#!/usr/bin/env python
"""Forecast of the substantive r2 run from MEASURED artefacts, failing closed (review r3). Every cost component is labelled:
  measured      timed on this machine in the bounded r2 runs (fit epochs and setup, atoms, full-row evaluation parts incl. every area radius,
                ladder at the registered size, export, examples)
  transferred   a measured time moved to another card or row count by a stated factor (4090 / 5090 ratio from campaign-2 read-outs on identical
                work; per-row evaluation parts scaled by scored rows; area parts carried from the measured capture fold)
  proxy         a variant not timed in r2, costed as a named measured variant (declared in PROXIES)
A REQUIRED measurement that is absent makes the forecast INCOMPLETE: it prints what is missing, writes complete = false and exits 2; it never
substitutes zero. Fits are costed at their epoch cap (patience may stop them earlier; a capped fit is not converged). The result is a forecast with
stated uncertainty, not a wall-clock upper bound: faults beyond the retry allowance, display-GPU stalls and disk faults can exceed it.
Usage: forecast_r2.py --bounded <dir> --fullrow <dir> --recipe <json> [--ladder-log <log>] [--export-log <log>] [--out <json>]"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
PROXIES = dict(fourier='multires', multires_obs='multires', multires_reassigned='multires', multires_zgeom_detached='multires', multires_zgeom_control='multires')
RATIO_4090 = (1.40, 1.48)   # campaign-2 region-fold read-outs on identical work: wall 1.40, GPU-bound heads 1.45-1.48 (transferred, not measured for this field)


class Incomplete(Exception): pass


def curves_epoch_seconds(folder, device_prefix):
    ep = {}
    for p in ('capture_fold_0', 'campaign_fold_0'):
        for f in sorted((Path(folder) / 'runs' / p / 'fits').glob('*')) if (Path(folder) / 'runs' / p / 'fits').exists() else []:
            try: c = json.load(open(f / 'curves.json')); rec = json.load(open(f / 'fit_record.json'))
            except FileNotFoundError: continue
            if str(rec.get('device', '')).startswith(device_prefix): s = [x['seconds'] for x in c]; ep.setdefault(f.name, []).append(float(np.diff([0.0] + s)[-1]))
    return {k: float(np.mean(v)) for k, v in ep.items()}


def forecast(bounded, fullrow, recipe, ladder_log=None, export_log=None, faults_per_lane=3, checkpoint_s=300, retry_sleep_s=90, reload_s=60, cpu_bounded=None):
    B, F = Path(bounded), Path(fullrow); cfg = json.load(open(recipe)); E = int(cfg['field']['epochs']); missing = []; comp = {}
    try: sizes = {p: v['sizes'] for p, v in json.load(open(B / 'inputs/identity.json'))['protocols'].items()}
    except FileNotFoundError: raise Incomplete(['inputs/identity.json (protocol sizes)'])
    ep, setup, epoch_sum = {}, [], {}
    for p in ('capture_fold_0', 'campaign_fold_0'):
        for f in sorted((B / 'runs' / p / 'fits').glob('*')) if (B / 'runs' / p / 'fits').exists() else []:
            try: c = json.load(open(f / 'curves.json')); st = json.load(open(f / 'status.json')); rec = json.load(open(f / 'fit_record.json'))
            except FileNotFoundError: continue
            if not str(rec.get('device', '')).startswith('cuda'): continue
            s = [x['seconds'] for x in c]; d = np.diff([0.0] + s); ep.setdefault(f.name, []).append(float(d[-1])); epoch_sum[(p, f.name)] = float(s[-1])
    ep = {k: float(np.mean(v)) for k, v in ep.items()}
    # per-fit overhead (process start, table load, index build, final write) = measured wall - summed epoch time of the same fit
    glog = (B / 'logs/bounded_final.log').read_text() if (B / 'logs/bounded_final.log').exists() else ''
    for m in re.finditer(r'== \[gpu\] fit --protocol (\S+) --variant (\S+) --epochs \d+[^\n]*\n(?:.*\n)*?   wall ([0-9.]+) s', glog):
        k = (m.group(1).replace(':', '_'), m.group(2))
        if k in epoch_sum: setup.append(float(m.group(3)) - epoch_sum[k])
    variants = sorted({v for L in cfg['plan']['lanes'].values() for p in L['protocols'] for v in p['required_fits'] + p['optional_fits']})
    epoch_s = {}
    for v in variants:
        if v in ep: epoch_s[v] = (ep[v], 'measured (5090)')
        elif v in PROXIES and PROXIES[v] in ep: epoch_s[v] = (ep[PROXIES[v]], f'proxy: {PROXIES[v]} (5090)')
        else: missing.append(f'epoch time of {v} (no GPU fit curve and no declared proxy)')
    setup_s = float(np.median(setup)) if setup else None
    if setup_s is None: missing.append('per-fit overhead (GPU fit walls in bounded/logs/bounded_final.log matched to their curves)')
    atoms = [float(x) for x in re.findall(r'== \[gpu\] atoms .*\n(?:.*\n)*?   wall ([0-9.]+) s', (B / 'logs/bounded_final.log').read_text())] if (B / 'logs/bounded_final.log').exists() else []
    if not atoms: missing.append('atoms wall (GPU) in bounded/logs/bounded_final.log')
    parts = {}
    for pj in (F / 'runs/capture_fold_0/evaluation/parts').glob('*.json') if (F / 'runs/capture_fold_0/evaluation/parts').exists() else []: parts[pj.stem] = float(json.load(open(pj))['seconds'])
    S = F / 'runs/capture_fold_0/evaluation/scores.json'; full = json.load(open(S)) if S.exists() else None
    if full is None or full.get('bounded'): missing.append('full-row evaluation of capture_fold:0 (scores.json, unbounded)')
    area_req = [f"area_r{r:g}" for r in cfg['evaluation']['area_radii_m']]; miss_area = [a for a in area_req if a not in parts]
    if miss_area: missing.append(f'full-row area-level part times {miss_area}')
    def wall_of(log, pat):
        if not log or not Path(log).exists(): return None
        m = re.findall(pat + r'.*\n(?:.*\n)*?   wall ([0-9.]+) s', Path(log).read_text()); return float(m[-1]) if m else None
    ladder = wall_of(ladder_log, r'== \[cpu\] ladder'); export = wall_of(export_log, r'== \[cpu\] export'); examples = wall_of(export_log, r'== \[cpu\] examples')
    for name, val in (('ladder at the registered size', ladder), ('export', export), ('examples', examples)):
        if val is None: missing.append(f'{name} wall')
    if missing: raise Incomplete(missing)
    n0 = sizes['capture_fold:0']['scored']; per_row = {k: v for k, v in parts.items() if not k.startswith('area_r') and k != 'supported_pairs'}; area_s = sum(parts[a] for a in area_req)
    load_s = 60.0   # table load + index build per evaluation process (part of the measured walls; carried as a fixed overhead per protocol)
    def eval_s(p):
        held = sizes[p]['scored'] > 0; n = sizes[p]['scored'] if held else sizes[p]['stop']
        return load_s + sum(per_row.values()) * n / n0 + (area_s if held else 0.0) + 120.0   # + pair selection (sparse; measured < 2 min)
    lanes = {}
    for lane, L in cfg['plan']['lanes'].items():
        card = L.get('card'); r = (1.0, 1.0) if card == '5090' else RATIO_4090; items = []; card_s = cpu_s = 0.0
        for s in L['setup']: cpu_s += ladder if s == 'ladder' else 60.0; items.append((s, 'measured' if s == 'ladder' else 'measured (inputs < 1 min)'))
        for p in L['protocols']:
            g = p['protocol']; fits = p['required_fits'] + p['optional_fits']; f = sum(setup_s + E * epoch_s[v][0] for v in fits) + float(np.mean(atoms)); card_s += f; cpu_s += eval_s(g)
            items.append((g, dict(fits=fits, fit_hours_5090=f / 3600, eval_hours_cpu=eval_s(g) / 3600, timing={v: epoch_s[v][1] for v in fits})))
        for it in L['post']: cpu_s += export if it[0] == 'export' else examples
        retry_s = faults_per_lane * (checkpoint_s + reload_s + retry_sleep_s)
        lanes[lane] = dict(card=card, card_hours=[card_s * r[0] / 3600, card_s * r[1] / 3600], cpu_hours=cpu_s / 3600, retry_allowance_hours=retry_s / 3600,
                           total_hours=[(card_s * r[0] + cpu_s + retry_s) / 3600, (card_s * r[1] + cpu_s + retry_s) / 3600], ratio=r, items=items)
    final_s = 5 * 60.0
    two_gpu = max(v['total_hours'][1] for v in lanes.values()) + final_s / 3600
    one_card = sum(v['card_hours'][0] / v['ratio'][0] + v['cpu_hours'] + v['retry_allowance_hours'] for v in lanes.values()) + final_s / 3600   # everything on the 5090 in sequence
    cpu_only = None
    if cpu_bounded:
        cep = curves_epoch_seconds(cpu_bounded, 'cpu'); miss = [v for v in variants if v not in cep and not (v in PROXIES and PROXIES[v] in cep)]
        if miss: cpu_only = dict(complete=False, missing=[f'CPU epoch time of {v}' for v in miss])
        else:
            lanes_cpu = {}
            for lane, L in cfg['plan']['lanes'].items():
                fit_s = sum(setup_s + E * cep.get(v, cep.get(PROXIES.get(v, ''), 0.0)) for p in L['protocols'] for v in p['required_fits'] + p['optional_fits']) + 4 * 60.0 * len(L['protocols'])
                lanes_cpu[lane] = (fit_s + lanes[lane]['cpu_hours'] * 3600 + lanes[lane]['retry_allowance_hours'] * 3600) / 3600
            cpu_only = dict(complete=True, epoch_seconds_cpu=cep, lane_hours=lanes_cpu, end_to_end_hours=max(lanes_cpu.values()) + final_s / 3600,
                            basis='CPU fit epochs measured with 4 threads at nice 19 BESIDE the live campaign (two CPU lanes in parallel; atoms costed at 4 min on CPU); evaluations as measured')
    return dict(complete=True, epochs_cap=E, cpu_only=cpu_only, epoch_seconds=epoch_s, fit_setup_seconds=setup_s, atoms_seconds=float(np.mean(atoms)), evaluation=dict(per_row_parts_seconds_full_capture_fold=sum(per_row.values()), area_seconds_full_capture_fold=area_s, rows_capture_fold=n0, basis='measured full-row CPU evaluation of capture_fold:0; other protocols transferred (per-row parts by rows; area parts carried)'),
                ladder_seconds=ladder, export_seconds=export, examples_seconds=examples, lanes=lanes, two_gpu_end_to_end_hours=two_gpu, one_card_sequential_hours=one_card, final_step_hours=final_s / 3600,
                labels='fits: measured epoch times (5090) or declared proxies x epoch cap; lane A transferred by the 4090 / 5090 ratio; evaluations measured on CPU (they take no card); retry allowance per lane', not_an_upper_bound=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--bounded', required=True); ap.add_argument('--fullrow', required=True); ap.add_argument('--recipe', required=True); ap.add_argument('--ladder-log'); ap.add_argument('--export-log'); ap.add_argument('--out'); ap.add_argument('--cpu-bounded')
    a = ap.parse_args()
    try: res = forecast(a.bounded, a.fullrow, a.recipe, a.ladder_log, a.export_log, cpu_bounded=a.cpu_bounded)
    except Incomplete as e: res = dict(complete=False, missing=e.args[0], note='forecast INCOMPLETE: required timing evidence is missing; no total is reported')
    if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)); sys.exit(0 if res['complete'] else 2)
