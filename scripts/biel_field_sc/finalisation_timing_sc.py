#!/usr/bin/env python
"""Finalisation timings on a SCRATCH generation (symlinks to the engineering generation's inputs and runs, read-only; the pooled verdict and
the receipt are written into the scratch folder only; protected files are re-hashed before and after): the pooled acceptance stage and its
verification on the available full-row evaluations, in bounded mode because the engineering fits are bounded cohorts (the same computation;
the plan's five folds are priced by scaling the measured pooled time by rows: label 'transferred'), the engineering receipt writer, and sha256 throughput on an r3 atoms archive (cold and warm reads).
Usage: finalisation_timing_sc.py --gen <engineering generation> --scratch <empty folder> [--folds campaign_fold:3 ...] [--out <json>]"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_sc import release as RL, common as CM
PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--scratch', required=True); ap.add_argument('--folds', nargs='+', default=['campaign_fold:3']); ap.add_argument('--out'); a = ap.parse_args()
    G, S = Path(a.gen), Path(a.scratch)
    if S.exists() and any(S.iterdir()): raise SystemExit('scratch folder must be empty')
    S.mkdir(parents=True, exist_ok=True); os.symlink((G / 'inputs').resolve(), S / 'inputs'); os.symlink((G / 'runs').resolve(), S / 'runs')
    prot = {str(p): CM.sha_file(p) for f in a.folds for p in sorted((G / 'runs' / f.replace(':', '_') / 'evaluation').glob('*')) if p.is_file() and not p.name.endswith('.lock')}
    cfg = json.load(open(CM.REPO / 'config/biel_field_sc_recipe_20261020.json')); rsha = CM.sha_file(CM.REPO / 'config/biel_field_sc_recipe_20261020.json'); cfg['plan']['final']['pooled'] = list(a.folds)
    t0 = time.time(); RL.pooled_stage(cfg, rsha, S, print, production=False); t_pool = time.time() - t0
    t0 = time.time(); ok, info = RL.verify_pooled(cfg, S, False, rsha); t_ver = time.time() - t0   # includes the verdict's recomputation
    rows = {f: json.load(open(G / 'runs' / f.replace(':', '_') / 'evaluation' / 'scores.json'))['rows'] for f in a.folds}; ident = json.load(open(G / 'inputs' / 'identity.json'))
    all_rows = sum(ident['protocols'][p]['sizes']['scored'] for p in cfg['protocol']['all'] if p.startswith('campaign_fold:'))
    t0 = time.time(); r = subprocess.run([PY, str(CM.REPO / 'scripts/biel_field_sc/write_receipt_sc.py'), '--out', str(S), '--certify', str(G), '--not-applicable', 'forecast=timed before the forecast exists',
                                          '--not-applicable', 'finalisation_timing=this measurement', '--not-applicable', 'release_mutation_check=timed independently', '--not-applicable', 'bounded_real_row_checks=timed independently',
                                          '--not-applicable', 'gpu_usage=timed independently', '--not-applicable', 'battery=timed independently', '--not-applicable', 'timing_measurements=timed before the measurements are assembled', '--not-applicable', 'review_r1_acceptance=timed independently'], capture_output=True, text=True); t_rec = time.time() - t0
    atoms = CM.R3_OUT / 'runs' / 'campaign_fold_3' / 'atoms' / 'atoms.npz'; gb = atoms.stat().st_size / 1e9
    os.system(f'dd if={atoms} iflag=nocache count=0 2>/dev/null'); t0 = time.time(); CM.sha_file(atoms); t_h1 = time.time() - t0; t0 = time.time(); CM.sha_file(atoms); t_h2 = time.time() - t0
    after = {k: CM.sha_file(k) for k in prot}
    res = dict(folds_measured=a.folds, pooled_seconds_measured=t_pool, pooled_rows_measured=sum(rows.values()), pooled_seconds=t_pool * all_rows / max(sum(rows.values()), 1), pooled_label='transferred: measured on the listed folds, scaled to every campaign-fold row of the plan',
               verify_pooled_seconds=max(t_ver, 1e-3) * all_rows / max(sum(rows.values()), 1), verify_pooled_ok=bool(ok), verify_pooled_folds=(info.get('folds') if isinstance(info, dict) else None),
               note='a timing run: the pooled stage ran in bounded mode on engineering fits capped at 3 epochs and on the measured folds only; its verdict is not recorded here and is not a result',
               receipt_seconds=t_rec, receipt_rc=r.returncode, receipt_stdout=r.stdout[-400:], sha256_gb_per_s=gb / max(t_h1, t_h2), sha256_seconds=dict(first=t_h1, second=t_h2), atoms_npz_gb=gb,
               protected_unchanged=prot == after, scratch=str(S), written=CM.now())
    if a.out: CM.save_json(a.out, res)
    print(json.dumps(res, indent=1)); sys.exit(0 if res['protected_unchanged'] and r.returncode == 0 else 1)


if __name__ == '__main__':
    main()
