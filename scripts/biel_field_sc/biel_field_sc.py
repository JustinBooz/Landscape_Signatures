#!/usr/bin/env python
"""Biel shared geography / campaign variation field (generation 2026-10-20). Stages with independent entry points, bound and resumable:
    inputs | overlap | atoms | fit | evaluate | pooled | export | examples | plan | verify | verify-pooled | verify-final | budget
verify-final authenticates the whole final bundle (pooled verdict recomputed, production receipt, final.done digests); with --mark it writes
final.done only after the bundle verifies without it.
Recipe: config/biel_field_sc_recipe_20261020.json (registered in v2/biel_field_shared_campaign_recipe_20261020.md). Outputs under --out
(default: the engineering generation v2_data/biel_field_shared_campaign_20261020_r2/). The outer test is never read.
Exit codes: 0 done | 1 failed | 3 stopped by the generation deadline at a checkpoint / before a part (resumable, NOT complete).
Bounded options (--rows, --epochs, --stop-after-batches) make engineering cohorts; their outputs are labelled bounded and refused in production."""
import argparse, json, os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(k, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import torch
from biel_field_sc.common import OUT, logger, deterministic, save_json
from biel_field_sc import stages as ST, release as RL, evaluate as EV


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['inputs', 'overlap', 'atoms', 'fit', 'evaluate', 'pooled', 'export', 'examples', 'plan', 'verify', 'verify-pooled', 'verify-final', 'budget'])
    ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_sc_recipe_20261020.json'); ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--protocol', default='campaign_fold:0'); ap.add_argument('--variant', default='sc', choices=list(ST.VARIANTS)); ap.add_argument('--device', default='cpu')
    ap.add_argument('--rows', type=int, help='evaluate: bounded seeded subsample of evaluated rows (engineering cohort)'); ap.add_argument('--epochs', type=int, help='fit: bounded epoch cap (engineering)')
    ap.add_argument('--stop-after-batches', type=int, help='fit: stop after this many batches (resumable)'); ap.add_argument('--export-name', help='export / examples: folder name under --out/export')
    ap.add_argument('--lane', help='plan / verify: lane of the recipe plan'); ap.add_argument('--bounded-ok', action='store_true', help='verify / pooled: accept bounded evaluations (engineering checks only)')
    ap.add_argument('--deadline-unix', type=float, help='stop at a checkpoint (fit) or before a new evaluation part once this time passes (exit 3)'); ap.add_argument('--hours', type=float, help='budget: deadline hours (first call only)')
    ap.add_argument('--view-source', help='inputs: generation folder to copy the verified view sidecar from (production)')
    ap.add_argument('--mark', action='store_true', help='verify-final: write final.done after the final bundle verifies (without the marker)')
    a = ap.parse_args(); out = __import__('pathlib').Path(a.out); cfg, rsha = ST.load_recipe(a.recipe)
    if a.stage == 'plan':
        for kind, g, st, args in RL.plan_lines(cfg, a.lane): print(kind, g, st, *args)
        return 0
    if a.stage == 'budget': print(json.dumps(RL.budget(out, a.hours))); return 0
    log = logger('sc'); deterministic(cfg['protocol']['seed']); torch.set_num_threads(int(os.environ['OMP_NUM_THREADS'])); EV.DEADLINE_UNIX = a.deadline_unix
    if a.stage == 'verify':
        r = RL.verify(cfg, out, a.lane, production=not a.bounded_ok); save_json(out / 'logs' / f'verify_{a.lane}.json', r)
        log(f"verify lane {a.lane}: {'OK' if r['ok'] else 'FAILED'}; missing required: {len(r['missing_required'])}; optional absent: {len(r['optional_absent'])}")
        for m in r['missing_required']: log(f'  missing: {m}')
        return 0 if r['ok'] else 1
    if a.stage == 'verify-pooled':
        ok, info = RL.verify_pooled(cfg, out, production=not a.bounded_ok, rsha=rsha); log(f'verify pooled: {"OK" if ok else "FAILED"}: {info}'); return 0 if ok else 1
    if a.stage == 'verify-final':
        ok, info = RL.verify_final(cfg, out, rsha, production=not a.bounded_ok, check_marker=not a.mark)
        if ok and a.mark: RL.write_final_marker(out); ok, info = RL.verify_final(cfg, out, rsha, production=not a.bounded_ok, check_marker=True)
        log(f'verify final bundle: {"OK" if ok else "FAILED"}: {info}'); return 0 if ok else 1
    try:
        if a.stage == 'inputs': return ST.inputs_stage(cfg, rsha, out, log, a.view_source)
        if a.stage == 'overlap': return ST.overlap_stage(cfg, rsha, a.protocol, out, log)
        if a.stage == 'atoms': return ST.atoms_stage(cfg, rsha, a.protocol, out, log, a.device)
        if a.stage == 'fit': return ST.fit_stage(cfg, rsha, a.protocol, a.variant, out, log, a.device, a.stop_after_batches, a.epochs, a.deadline_unix)
        if a.stage == 'evaluate': return EV.evaluate_stage(cfg, rsha, a.protocol, out, log, a.device, a.rows)
        if a.stage == 'pooled': return RL.pooled_stage(cfg, rsha, out, log, production=not a.bounded_ok)
        if a.stage == 'export': return ST.export_stage(cfg, rsha, a.protocol, out, log, a.export_name, a.device)
        if a.stage == 'examples': return ST.examples_stage(cfg, out, log, a.export_name)
    except EV.DeadlineReached as e: log(f'DEADLINE: {e}'); return 3


if __name__ == '__main__':
    sys.exit(main())
