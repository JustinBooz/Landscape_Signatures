"""CLI of the encounter-field experiment (graph_pipeline/attention_lane/encounter_field), revision r2. Every stage is resumable and bound; every entry
re-authenticates its inputs; nothing here downloads, extracts or deploys. Heavy stages go through the memory-gated queue by user decision.

  run_encounter_field.py --recipe R --out OUT preflight
  run_encounter_field.py --recipe R --out OUT manifest
  run_encounter_field.py --recipe R --out OUT cohort    --protocol P --kind principal|diagnostic
  run_encounter_field.py --recipe R --out OUT prior|inliers|evaluate|panorama --protocol P --kind K
  run_encounter_field.py --recipe R --out OUT fit       --protocol P --kind K --arm spatial --budget 256 [--stop-after-steps N]
  run_encounter_field.py --recipe R --out OUT predict   --protocol P --kind K --arm spatial --budget 256 [--intervention reassigned|reassigned_positions|reassigned_directions|wrong_place]
  run_encounter_field.py --recipe R --out OUT metadata_copy|qualified_copy|positional_mean --protocol P --kind K
  run_encounter_field.py --recipe R --out OUT chain     --protocol P --kind K        (cohort, prior, inliers, fits / predictions / references, evaluate, panorama; resumable)"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_field import stages as ST


def log(m): print(f'[ef {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def chain(cfg, rsha, out, protocol, kind, stop_after_steps=None):
    rec = ST.cohort_stage(cfg, rsha, out, protocol, kind, log)
    if rec['status'] != 'ok': log(f'chain {protocol}/{kind}: cohort not evaluable ({rec["shortfall"]}); nothing fitted'); return rec
    ST.prior_stage(cfg, rsha, out, protocol, kind, log); ST.split_stage(cfg, rsha, out, protocol, kind, log)
    if kind == 'principal': ST.inlier_stage(cfg, rsha, out, protocol, kind, log)
    for arm, budgets in (('prior', [cfg['decision']['reference_budget']]), ('pooled', cfg['budgets']), ('spatial', cfg['budgets'])):
        for b in budgets:
            r = ST.fit_stage(cfg, rsha, out, protocol, kind, arm, b, log, stop_after_steps=stop_after_steps)
            if r.get('stopped'): return r
            ST.predict_stage(cfg, rsha, out, protocol, kind, arm, b, log)
            if arm == 'spatial':
                for iv in cfg['evaluate']['interventions']: ST.predict_stage(cfg, rsha, out, protocol, kind, arm, b, log, intervention=iv)
    for ref in cfg['evaluate'].get('references', ('metadata_copy', 'qualified_copy', 'registration_copy', 'positional_mean')): ST.reference_stage(cfg, rsha, out, protocol, kind, ref, log)
    ev = ST.evaluate_stage(cfg, rsha, out, protocol, kind, log)
    if cfg['panorama'].get('enabled'): ST.panorama_stage(cfg, rsha, out, protocol, kind, log)
    return ev


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('stage', choices=['preflight', 'manifest', 'cohort', 'prior', 'split', 'inliers', 'fit', 'predict', 'metadata_copy', 'qualified_copy', 'registration_copy', 'positional_mean', 'evaluate', 'panorama', 'chain'])
    ap.add_argument('--protocol'); ap.add_argument('--kind', choices=list(ST.KINDS)); ap.add_argument('--arm'); ap.add_argument('--budget', type=int); ap.add_argument('--intervention'); ap.add_argument('--stop-after-steps', type=int); a = ap.parse_args()
    cfg, rsha = ST.load_recipe(a.recipe); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'preflight': r = ST.preflight(cfg, rsha, out, log); sys.exit(0 if r['states'].get('engineering_ready') else 3)
    if a.stage == 'manifest': ST.manifest_stage(cfg, rsha, out, log); return
    if a.protocol not in cfg['protocols'] or a.kind is None: sys.exit(f'--protocol must be one of {cfg["protocols"]} and --kind one of {ST.KINDS}')
    P = (cfg, rsha, out, a.protocol, a.kind)
    if a.stage == 'cohort': ST.cohort_stage(*P, log)
    elif a.stage == 'prior': ST.prior_stage(*P, log)
    elif a.stage == 'split': ST.split_stage(*P, log)
    elif a.stage == 'inliers': ST.inlier_stage(*P, log)
    elif a.stage == 'fit': ST.fit_stage(*P, a.arm, a.budget, log, stop_after_steps=a.stop_after_steps)
    elif a.stage == 'predict': ST.predict_stage(*P, a.arm, a.budget, log, intervention=a.intervention)
    elif a.stage in ('metadata_copy', 'qualified_copy', 'registration_copy', 'positional_mean'): ST.reference_stage(*P, a.stage, log)
    elif a.stage == 'evaluate': ST.evaluate_stage(*P, log)
    elif a.stage == 'panorama': ST.panorama_stage(*P, log)
    elif a.stage == 'chain': chain(cfg, rsha, out, a.protocol, a.kind, a.stop_after_steps)


if __name__ == '__main__': main()
