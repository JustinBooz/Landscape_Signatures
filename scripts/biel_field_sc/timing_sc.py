#!/usr/bin/env python
"""Assemble the forecast's measurement record from the bounded engineering artefacts (never typed by hand). Every value comes from a file
written by a bounded run on this machine; an item that is absent stays absent, so the forecast fails closed.

  fit epochs per variant      curves.json of the bounded fits (5090 in the generation folder; 4090 in timing_4090/): the mean epoch time
                              after the first epoch where available, at that protocol's fit-row count (the reference size)
  per-fit setup               wall of the fit process (bounded-run log) minus its epochs and its residual diagnostics
  residual diagnostics        seconds recorded at fit completion, per fit row
  4090 / 5090 ratio           measured on the identical bounded fits (both cards)
  overlap, inputs, atoms      process walls from the bounded-run logs (overlap.log per protocol, inputs.log, atoms_descriptive.log)
  evaluation                  part seconds of the bounded full-row evaluation: law parts per evaluated row per law, description parts per fit
                              row per law, area parts per evaluated row; the process overhead = evaluation wall - parts
  export, examples            walls from their logs; finalisation (pooled, verification, receipt) and hashing from certify/finalisation_timing.json
Usage: timing_sc.py --gen <engineering generation> [--out <json>]"""
import argparse, json, re
from datetime import datetime
from pathlib import Path
import numpy as np

STAMP = re.compile(r'^\[sc (\d\d-\d\d \d\d:\d\d:\d\d)\]')


def _wall(log, pattern):
    """Wall seconds recorded by a bounded-run wrapper line '== [...] <pattern> rc=0' followed by '   wall X s'."""
    if not Path(log).exists(): return None
    t = Path(log).read_text(); m = re.findall(re.escape(pattern) + r'[^\n]*rc=0\n\s+wall ([0-9.]+) s', t); return float(m[-1]) if m else None


def _span(log):
    """Seconds between the first and the last '[sc mm-dd HH:MM:SS]' stamps of a log."""
    if not Path(log).exists(): return None
    st = [STAMP.match(l).group(1) for l in Path(log).read_text().splitlines() if STAMP.match(l)]
    if len(st) < 2: return None
    f = lambda s: datetime.strptime('2026-' + s, '%Y-%m-%d %H:%M:%S'); return (f(st[-1]) - f(st[0])).total_seconds()


def fit_timing(root, protocol, log):
    out = {}
    for f in sorted((Path(root) / 'runs' / protocol.replace(':', '_') / 'fits').glob('*')):
        try: c = json.load(open(f / 'curves.json')); st = json.load(open(f / 'status.json')); rec = json.load(open(f / 'fit_record.json'))
        except FileNotFoundError: continue
        s = [x['seconds'] for x in c]; ep = np.diff([0.0] + s); per = float(np.mean(ep[1:])) if len(ep) > 1 else float(ep[0])
        wall = _wall(log, f'fit --protocol {protocol} --variant {f.name} ')
        diag = float(st.get('residual_diagnostics_seconds') or 0.0)
        out[f.name] = dict(epoch_seconds=per, epochs=len(ep), first_epoch_seconds=float(ep[0]), fit_seconds=float(s[-1]), diagnostics_seconds=diag, wall=wall, device=rec.get('device'),
                           setup_seconds=(wall - float(s[-1]) - diag) if wall else None, fit_rows=None)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--out'); a = ap.parse_args(); G = Path(a.gen); L = G / 'logs'
    ident = json.load(open(G / 'inputs' / 'identity.json')); sizes = {p: v['sizes'] for p, v in ident['protocols'].items()}
    import hashlib
    M = dict(protocol_sizes=sizes, inputs_identity_sha256=hashlib.sha256((G / 'inputs' / 'identity.json').read_bytes()).hexdigest(), labels={})   # the sizes come from, and are bound to, the inputs identity
    f5 = fit_timing(G, 'campaign_fold:3', L / 'bounded_fits_5090.log'); f4 = fit_timing(G / 'timing_4090', 'campaign_fold:3', L / 'timing_4090.log'); fd = fit_timing(G, 'descriptive_campaign', L / 'bounded_fits_5090.log')
    M['epoch_seconds'] = {v: r['epoch_seconds'] for v, r in f5.items()}; M['epoch_reference_fit_rows'] = sizes['campaign_fold:3']['fit']
    setups = [r['setup_seconds'] for r in list(f5.values()) + list(f4.values()) + list(fd.values()) if r['setup_seconds']]
    M['fit_setup_seconds'] = float(np.max(setups)) if setups else None
    diags = [r['diagnostics_seconds'] / sizes[p]['fit'] for p, d in (('campaign_fold:3', f5), ('descriptive_campaign', fd)) for v, r in d.items() if r['diagnostics_seconds'] > 0]
    M['residual_diagnostics_seconds_per_fit_row'] = float(np.max(diags)) if diags else None
    ratios = [f4[v]['epoch_seconds'] / f5[v]['epoch_seconds'] for v in f5 if v in f4]
    if ratios: M['ratio_4090'] = [float(min(ratios)), float(max(ratios))]; M['labels']['ratio_4090'] = 'measured on the identical bounded fits of campaign_fold:3 (both cards)'
    M['bounded_fits'] = dict(c5090=f5, c4090=f4, descriptive_5090=fd)
    ov = {p: _wall(L / 'overlap.log', f'overlap --protocol {p}') for p in sizes}; ov = {p: v for p, v in ov.items() if v is not None}
    M['pre_seconds'] = dict(overlap=ov, atoms=_wall(L / 'atoms_descriptive.log', 'atoms --protocol descriptive_campaign'))
    M['setup_seconds'] = dict(inputs=_wall(L / 'inputs.log', '] inputs'))
    ev = G / 'runs' / 'campaign_fold_3' / 'evaluation'; parts = {}
    for pj in (ev / 'parts').glob('*.json') if (ev / 'parts').exists() else []: parts[pj.stem] = float(json.load(open(pj))['seconds'])
    S = json.load(open(ev / 'scores.json')) if (ev / 'scores.json').exists() else None; n_ev = S['rows'] if S else None; n_fit = sizes['campaign_fold:3']['fit']
    law = [v for k, v in parts.items() if not k.startswith(('desc_', 'area_'))]; desc = [v for k, v in parts.items() if k.startswith('desc_')]; area = [v for k, v in parts.items() if k.startswith('area_')]
    M['evaluation_seconds_per_row'] = dict(law=(float(np.max(law)) / n_ev) if law and n_ev else None, description_law=(float(np.max(desc)) / n_fit) if desc else None, area=(float(np.sum(area)) / n_ev) if area and n_ev else None)
    ew = _wall(L / 'evaluate_fold3.log', 'evaluate --protocol campaign_fold:3'); M['evaluation_overhead_seconds'] = (ew - sum(parts.values())) if ew else None; M['evaluation_reference_rows'] = n_ev
    M['evaluation_parts_campaign_fold_3'] = parts; M['evaluation_wall_campaign_fold_3'] = ew
    M['post_seconds'] = dict(export=_wall(L / 'export.log', 'export --protocol descriptive_campaign'), examples=_wall(L / 'export.log', 'examples --export-name'))
    fin = json.load(open(G / 'certify' / 'finalisation_timing.json')) if (G / 'certify' / 'finalisation_timing.json').exists() else {}
    M['finalisation'] = {k: fin.get(k) for k in ('pooled_seconds', 'verify_pooled_seconds', 'receipt_seconds', 'sha256_gb_per_s', 'atoms_npz_gb')} if fin else None
    M['labels'].update(measured='every value above, from the files named in this record', reference='campaign_fold:3 (the largest fit set) for epochs, evaluation rates and setup')
    if a.out: Path(a.out).write_text(json.dumps(M, indent=1))
    print(json.dumps({k: v for k, v in M.items() if k not in ('bounded_fits', 'evaluation_parts_campaign_fold_3')}, indent=1))


if __name__ == '__main__':
    main()
