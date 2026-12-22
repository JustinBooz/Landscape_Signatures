#!/usr/bin/env python
"""Assemble the joint-field forecast's measurement record from bounded engineering artefacts (never typed by hand). Every value is read from a
file a bounded run wrote on this machine; an absent item stays absent, so the forecast fails closed.

  card stages        the measured card folder (--gen, plan fold3 of bounded_steps_jf.py) and its logs/steps.jsonl: per arm the mean epoch seconds
                     after the first epoch (curves.json) at fold 3's fit rows (the reference size); per-fit setup = step wall - epochs -
                     residual diagnostics; residual diagnostics per fit row; pretraining per epoch and setup; lambda wall; per-step peak
                     host RSS and peak card memory
  descriptive        --desc: a folder holding the descriptive fits (C, C_free, C_weak: their epoch RATIOS price the siblings) and the CPU export
                     and examples steps (plan export of bounded_steps_jf.py: wall, peak RSS, export bytes)
  reference card     --reference (5090 default, or 4090): the card of --gen; --other is the other card's folder (identical bounded fits:
                     fold-3 plan or plan ratio)
  4090 / 5090 ratio  epoch seconds of identical bounded fits on both cards and of the identical pretraining (min, max over them)
  CPU stages         pairs, selection, examples walls; the evaluation from a FULL-row fold-3 evaluation (--eval: a bounded run of the identical
                     package code whose evaluation ran on all scored rows; its log is bounded_cpu.log or steps.jsonl): part seconds by kind and
                     the process overhead = evaluation wall - parts; its peak RSS when recorded (else the systemd unit's peak, labelled)
  disk               bytes per artefact kind (pairs, adapter, each fit folder, the full-row evaluation, the export) from the folders themselves
  finalisation       release_mutation_check timing (pooled, verify-pooled, hashing rate) and the timed receipt run
Usage: timing_jf.py --gen <card folder> [--reference 5090|4090] [--desc <card folder>] [--other <folder>] [--eval <folder>] [--eval-unit-peak-gb X]
       [--final <json>] [--receipt <json>] --out <json>"""
import argparse, json, re
from pathlib import Path
import numpy as np

STEP = re.compile(r'^== (\d\d:\d\d:\d\d) (cpu|gpu) (.+?) rc=(\d+)\n\s+wall ([0-9.]+) s', re.M)


def steps(folder):
    """{label: record} of the successful steps from logs/steps.jsonl, or from the older bounded_*.log format: the FIRST successful occurrence
    of each label (a plan re-run re-enters completed stages only to verify them; that re-entry is not the stage's cost)."""
    f = Path(folder) / 'logs' / 'steps.jsonl'; out = {}
    if f.exists():
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r.get('rc') == 0 and r['step'] not in out: out[r['step']] = r
        return out
    for lg in sorted((Path(folder) / 'logs').glob('bounded_*.log')):
        for m in STEP.finditer(lg.read_text()):
            if m.group(4) == '0' and m.group(3).strip() not in out: out[m.group(3).strip()] = dict(step=m.group(3).strip(), wall=float(m.group(5)), peak_rss_gb=None, peak_card_gb=None)
    return out


def find(S, *keys):
    for k, v in S.items():
        if all(x in k for x in keys): return v
    return None


def fit_step(S, protocol, arm):
    """The step record of one fit: exact label 'fit <protocol> <arm>' (steps.jsonl) or 'fit --protocol <protocol> --arm <arm> ...' (older log)."""
    for k, v in S.items():
        t = k.split()
        if t[:3] == ['fit', protocol, arm] or (t[:5] == ['fit', '--protocol', protocol, '--arm', arm]): return v
    return None


def du(p):
    p = Path(p)
    if not p.exists(): return None
    return int(sum(x.stat().st_size for x in p.rglob('*') if x.is_file() and not x.is_symlink())) if p.is_dir() else p.stat().st_size


def fit_timing(root, protocol, S):
    out = {}
    for f in sorted((Path(root) / 'runs' / protocol.replace(':', '_') / 'fits').glob('*')):
        try: c = json.load(open(f / 'curves.json')); st = json.load(open(f / 'status.json')); rec = json.load(open(f / 'fit_record.json'))
        except FileNotFoundError: continue
        s = [x['seconds'] for x in c]; ep = np.diff([0.0] + s); per = float(np.mean(ep[1:])) if len(ep) > 1 else float(ep[0]); r = fit_step(S, protocol, f.name)
        wall = (r or {}).get('wall'); diag = float(st.get('residual_diagnostics_seconds') or 0.0)
        out[f.name] = dict(epoch_seconds=per, epochs=len(ep), fit_seconds=float(s[-1]), diagnostics_seconds=diag, wall=wall, setup_seconds=(wall - float(s[-1]) - diag) if wall else None, device=rec.get('device'),
                           peak_rss_gb=(r or {}).get('peak_rss_gb'), peak_card_gb=(r or {}).get('peak_card_gb'), gpu_peak_allocated_gb=rec.get('gpu_peak_allocated_gb'), bytes=du(f), bounded=bool(st.get('bounded')))
    return out


def eval_timing(root, protocol, S):
    ev = Path(root) / 'runs' / protocol.replace(':', '_') / 'evaluation'
    try: c = json.load(open(ev / 'complete.json')); Sc = json.load(open(ev / 'scores.json'))
    except FileNotFoundError: return None
    kinds = {k: [] for k in ('law', 'pd', 'panel', 'check', 'pairs', 'recurring', 'area', 'desc', 'representation')}
    for p in (ev / 'parts').glob('*.json'):
        s = json.load(open(p)).get('seconds')
        if s is None: continue
        key = next((x for x in ('law', 'pd', 'panel', 'check', 'pairs', 'recurring', 'area', 'desc') if p.stem.startswith(x + '_')), 'representation'); kinds[key].append(float(s))
    r = find(S, 'evaluate', protocol) or {}; wall = r.get('wall')
    return dict(rows=Sc.get('rows'), rows_of=Sc.get('rows_of'), full_rows=bool(Sc.get('rows') == Sc.get('rows_of')), arms=Sc.get('arms'), wall=wall, seconds_by_kind={k: float(sum(v)) for k, v in kinds.items()},
                overhead=(wall - sum(sum(v) for v in kinds.values())) if wall else None, peak_rss_gb=r.get('peak_rss_gb'), bytes=du(ev))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--reference', default='5090', choices=['5090', '4090']); ap.add_argument('--desc'); ap.add_argument('--other'); ap.add_argument('--eval'); ap.add_argument('--eval-unit-peak-gb', type=float)
    ap.add_argument('--final'); ap.add_argument('--receipt'); ap.add_argument('--out', required=True); a = ap.parse_args()
    import hashlib
    G = Path(a.gen); S5 = steps(G); ident = json.load(open(G / 'inputs' / 'identity.json')); sizes = {p: v['sizes'] for p, v in ident['protocols'].items()}
    M = dict(protocol_sizes=sizes, inputs_identity_sha256=hashlib.sha256((G / 'inputs' / 'identity.json').read_bytes()).hexdigest(), reference_card=a.reference, sources=dict(gen=str(G), reference=a.reference, desc=a.desc, other=a.other, eval=a.eval, final=a.final, receipt=a.receipt))
    f5 = fit_timing(G, 'campaign_fold:3', S5); M['fits_reference'] = f5; M['epoch_seconds'] = {k: v['epoch_seconds'] for k, v in f5.items()}; M['epoch_reference_fit_rows'] = sizes['campaign_fold:3']['fit']
    SD = steps(a.desc) if a.desc else {}; fd = fit_timing(a.desc, 'descriptive_campaign', SD) if a.desc else {}; M['fits_descriptive'] = fd
    devs = {r['device'] for r in f5.values()}; M['fit_device'] = devs.pop() if len(devs) == 1 else None   # one device for every reference fit, or none (mixed / absent)
    M['descriptive_fit_device'] = sorted({str(r['device']) for r in fd.values()})   # the descriptive fits enter only as the ratios C_free / C and C_weak / C
    for x in ('C_free', 'C_weak'):
        if x in fd and 'C' in fd and 'C' in f5: M['epoch_seconds'][x] = fd[x]['epoch_seconds'] * f5['C']['epoch_seconds'] / fd['C']['epoch_seconds']   # scaled to fold 3's reference rows through C
    setups = [r['setup_seconds'] for r in list(f5.values()) + list(fd.values()) if r['setup_seconds']]; M['fit_setup_seconds'] = float(np.max(setups)) if setups else None
    diags = [r['diagnostics_seconds'] / sizes[p]['fit'] for p, d in (('campaign_fold:3', f5), ('descriptive_campaign', fd)) for r in d.values() if r['diagnostics_seconds'] > 0]
    M['residual_diagnostics_seconds_per_fit_row'] = float(np.max(diags)) if diags else None
    ad = G / 'runs' / 'campaign_fold_3' / 'adapter'; pr = find(S5, 'pretrain', 'campaign_fold:3')
    try:
        c = json.load(open(ad / 'curves.json')); s = [x['seconds'] for x in c]; ep = np.diff([0.0] + s); M['pretrain_epoch_seconds'] = float(np.mean(ep[1:])) if len(ep) > 1 else float(ep[0])
        M['pretrain_setup_seconds'] = (pr['wall'] - float(s[-1])) if pr else None
    except FileNotFoundError: M['pretrain_epoch_seconds'] = M['pretrain_setup_seconds'] = None
    M['card_stage_seconds'] = dict(lambda_=(find(S5, 'lambda', 'campaign_fold:3') or {}).get('wall'))
    ex = find(SD, 'export') or {}
    M['cpu_stage_seconds'] = dict(pairs=(find(S5, 'pairs', 'campaign_fold:3') or {}).get('wall'), select=(find(S5, 'select', 'campaign_fold:3') or {}).get('wall'), examples=(find(SD, 'examples') or {}).get('wall'),
                                  export=ex.get('wall') if ex.get('card', 'cpu') == 'cpu' else None)   # the r2 driver runs the export on the CPU: only a CPU measurement prices it
    M['setup_seconds'] = dict(inputs=(find(S5, 'inputs') or {}).get('wall'), cells=(find(S5, 'inputs') or {}).get('wall'))   # the cells stage verifies the immutable store: priced as an inputs pass
    if a.other:
        GO = Path(a.other); fo = fit_timing(GO, 'campaign_fold:3', steps(GO)); t4, t5 = (fo, f5) if a.reference == '5090' else (f5, fo); both = sorted(set(t4) & set(t5))   # f5 stays the reference card's fits
        r = {k: t4[k]['epoch_seconds'] / t5[k]['epoch_seconds'] for k in both}
        def pre_epoch(root):
            try: c = json.load(open(Path(root) / 'runs' / 'campaign_fold_3' / 'adapter' / 'curves.json')); ep = np.diff([0.0] + [x['seconds'] for x in c]); return float(np.mean(ep[1:])) if len(ep) > 1 else None
            except FileNotFoundError: return None
        p4, p5 = (pre_epoch(GO), pre_epoch(G)) if a.reference == '5090' else (pre_epoch(G), pre_epoch(GO))
        if p4 and p5: r['pretrain'] = p4 / p5
        M['fits_other'] = fo; M['ratio_4090'] = [float(min(r.values())), float(max(r.values()))] if r else None; M['ratio_4090_basis'] = r
        M['ratio_4090_note'] = 'measured on the bounded runs as they ran: concurrent CPU work on the host (other bounded runs, the national lane) enters the epochs of both cards (CPU-side batch preparation); the range spans every identical item'
    if a.eval: M['evaluation'] = eval_timing(Path(a.eval), 'campaign_fold:3', steps(a.eval)); M['evaluation_source'] = dict(folder=a.eval, unit_peak_gb=a.eval_unit_peak_gb, note='a bounded run of the identical package code (sources differ only in reporting / measurement scripts; see the generation report)')
    # memory: peaks by stage kind (host RSS per step; card memory per card step)
    allsteps = list(S5.values()) + list(SD.values()) + (list(steps(a.other).values()) if a.other else [])
    def peak(kind, field): v = [r.get(field) for r in allsteps if r.get(field) is not None and r['step'].split()[0] == kind]; return float(max(v)) if v else None
    M['memory'] = dict(host_peak_gb={k: peak(k, 'peak_rss_gb') for k in ('inputs', 'pairs', 'lambda', 'pretrain', 'fit', 'select', 'export', 'examples')}, card_peak_gb={k: peak(k, 'peak_card_gb') for k in ('lambda', 'pretrain', 'fit')})
    if M.get('evaluation'): M['memory']['host_peak_gb']['evaluate'] = M['evaluation'].get('peak_rss_gb') or a.eval_unit_peak_gb
    # disk: bytes per artefact kind (reference fold 3; descriptive for the export)
    rd = G / 'runs' / 'campaign_fold_3'
    M['disk'] = dict(pairs_bytes=du(rd / 'pairs'), adapter_bytes=du(rd / 'adapter'), fit_bytes={k: v['bytes'] for k, v in f5.items()}, evaluation_full_rows_bytes=(M.get('evaluation') or {}).get('bytes') if (M.get('evaluation') or {}).get('full_rows') else None,
                     export_bytes=du(Path(a.desc) / 'export') if a.desc else None, inputs_bytes=du(G / 'inputs'))
    for arm in ('C_free', 'C_weak'):
        if arm in fd: M['disk']['fit_bytes'][arm] = fd[arm]['bytes'] * sizes['campaign_fold:3']['fit'] / sizes['descriptive_campaign']['fit']
    if a.final and Path(a.final).exists():
        F = json.load(open(a.final)); rc_ = json.load(open(a.receipt)) if a.receipt and Path(a.receipt).exists() else {}
        M['finalisation'] = dict(pooled_seconds_per_fold=F.get('pooled_seconds_one_fold'), verify_pooled_seconds_per_fold=F.get('verify_pooled_seconds_one_fold'), receipt_seconds=rc_.get('seconds') if rc_.get('rc') == 0 else None,
                                 sha256_gb_per_s=F.get('sha256_gb_per_s'), evaluation_gb_per_fold=(M['disk']['evaluation_full_rows_bytes'] or 0) / 1e9 or None, source=a.final)
    import shutil, subprocess
    tot = next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemTotal')) / 1048576; free = shutil.disk_usage('/media/jubooz/EXTERNAL_2').free / 2 ** 30
    units = subprocess.run(['systemctl', '--user', 'list-units', '--type=service', '--state=active', '--no-legend', 'gp-*'], capture_output=True, text=True).stdout.split()
    M['host'] = dict(total_gb=tot, external2_free_gb=free, measured_at=__import__('time').strftime('%Y-%m-%dT%H:%M:%S%z'))
    M['other_lane_units'] = max(2, sum(1 for u in units if u.endswith('.service') and 'slice-anchor' not in u))   # at least the national lane's two card units (declared)
    M['provenance'] = dict(epoch_seconds_C_free_C_weak='proxy: descriptive CPU sibling/C epoch ratio transferred onto measured reference GPU C epoch; not direct GPU sibling timing',
                           setup_cells='proxy: measured inputs-pass time for immutable cell-store verification',
                           sibling_fit_bytes='proxy: measured descriptive fit-folder bytes scaled to reference fit-row count',
                           protocol_scaling='transfer: fit-row and scored-row ratios from authenticated inputs; card ratio measured on both cards',
                           finalisation='measured pooled/verify/hash rates; receipt path must be costed explicitly from its verification work',
                           retries='assumed three faults and one stall per lane')
    M['labels'] = dict(measured='bounded engineering artefacts named in sources, except the explicit proxies/transfers in provenance', note='absent required values stay absent: the forecast fails closed')
    Path(a.out).write_text(json.dumps(M, indent=1)); print(json.dumps({k: v for k, v in M.items() if k not in ('fits_reference', 'fits_descriptive', 'fits_other', 'protocol_sizes')}, indent=1, default=str)[:5000])


if __name__ == '__main__':
    main()
