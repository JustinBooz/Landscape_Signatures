#!/usr/bin/env python
"""Biel observed-territory multiscale field, repair generation r2 (review 2026-10-18 r2, findings F1-F6). Stages with independent entry
points, bound and resumable:
    inputs | ladder | atoms | fit | evaluate | export | examples | compare | plan | verify | budget
Recipe: config/biel_field_ms_recipe_20261019_r3.json (registered in v2/biel_field_multiscale_recipe_20261019_r3.md). Outputs under
v2_data/biel_field_multiscale_20261019_r3/ (or --out). The outer test is never read (the caches hold only frozen train / validation rows).
Exit codes: 0 done | 1 failed | 3 stopped by the generation deadline at a checkpoint / before a part (resumable, NOT complete).
Bounded options (--rows, --epochs, --stop-after-batches) make engineering cohorts; their outputs are labelled bounded."""
import argparse, json, os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(k, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np, torch
from biel_field_ms_r3.common import OUT, logger, deterministic, load_json, save_json, now
from biel_field_ms_r3 import stages as ST, release as RL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['inputs', 'ladder', 'atoms', 'fit', 'evaluate', 'export', 'examples', 'compare', 'plan', 'verify', 'budget'])
    ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_ms_recipe_20261019_r3.json'); ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--protocol', default='capture_fold:0'); ap.add_argument('--variant', default='multires', choices=list(ST.VARIANTS)); ap.add_argument('--device', default='cpu')
    ap.add_argument('--rows', type=int, help='evaluate: bounded seeded subsample of scored rows (engineering cohort)'); ap.add_argument('--epochs', type=int, help='fit: bounded epoch cap (engineering)')
    ap.add_argument('--stop-after-batches', type=int, help='fit: stop after this many batches (resumable; exact-resume check)'); ap.add_argument('--export-name', help='export / examples: folder name under --out/export')
    ap.add_argument('--lane', help='plan / verify: lane name of the recipe plan'); ap.add_argument('--bounded-ok', action='store_true', help='verify: accept bounded evaluations (engineering checks only)')
    ap.add_argument('--deadline-unix', type=float, help='stop at a checkpoint (fit) or before a new evaluation part once this time passes (exit 3)'); ap.add_argument('--hours', type=float, help='budget: deadline hours (first call only)')
    a = ap.parse_args(); out = __import__('pathlib').Path(a.out); cfg, rsha = ST.load_recipe(a.recipe)
    if a.stage == 'plan':
        for kind, g, st, args in RL.plan_lines(cfg, a.lane): print(kind, g, st, *args)
        return 0
    if a.stage == 'budget': print(json.dumps(RL.budget(out, a.hours))); return 0
    log = logger('ms'); deterministic(cfg['protocol']['seed']); torch.set_num_threads(int(os.environ['OMP_NUM_THREADS'])); ST.DEADLINE_UNIX = a.deadline_unix
    if a.stage == 'verify':
        r = RL.verify(cfg, out, a.lane, production=not a.bounded_ok); save_json(out / 'logs' / f'verify_{a.lane}.json', r)
        log(f"verify lane {a.lane}: {'OK' if r['ok'] else 'FAILED'}; missing required: {len(r['missing_required'])}; optional absent: {len(r['optional_absent'])}")
        for m in r['missing_required']: log(f'  missing: {m}')
        return 0 if r['ok'] else 1
    try:
        if a.stage == 'inputs': return ST.inputs_stage(cfg, out, log)
        if a.stage == 'ladder': return ST.ladder_stage(cfg, out, log, a.device)
        if a.stage == 'atoms': return ST.atoms_stage(cfg, rsha, a.protocol, out, log, a.device)
        if a.stage == 'fit': return ST.fit_stage(cfg, rsha, a.protocol, a.variant, out, log, a.device, a.stop_after_batches, a.epochs, a.deadline_unix)
        if a.stage == 'evaluate': return ST.evaluate_stage(cfg, rsha, a.protocol, out, log, a.device, a.rows)
        if a.stage == 'export': return ST.export_stage(cfg, rsha, a.protocol, a.variant, out, log, a.export_name)
        if a.stage == 'examples': return ST.examples_stage(cfg, out, log, a.export_name)
        if a.stage == 'compare': return RL.compare_stage(cfg, out, log, production=not a.bounded_ok)
    except ST.DeadlineReached as e: log(f'DEADLINE: {e}'); return 3


if __name__ == '__main__':
    sys.exit(main())
