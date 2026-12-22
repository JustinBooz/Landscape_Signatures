#!/usr/bin/env python
"""Biel joint visual / geographic field (engineering 2026-10-21). Stages with independent entry points, bound and resumable:
    inputs | cells | pairs | lambda | pretrain | fit | select | evaluate | pooled | export | examples | plan | verify | verify-pooled | verify-final | budget
('fit --arm B_rho<r>' fits one weight of arm B's registered grid; 'select' picks arm B's weight from the grid on the stop campaigns.)
Recipe: config/biel_field_jf_recipe_20261021.json. Outputs under --out (an engineering generation or, only after a separate user
authorisation, the production folder). The sealed outer test is never read (the table refuses any row outside the train / validation splits).
Exit codes: 0 done | 1 failed | 3 stopped by the generation deadline at a checkpoint / before a part (resumable, NOT complete).
Bounded options (--rows, --epochs, --stop-after-batches, --limit) make engineering cohorts; their outputs are labelled bounded and refused in production."""
import argparse, json, os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(k, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import torch
from biel_field_jf.common import logger, deterministic, save_json
from biel_field_jf import stages as ST, release as RL, evaluate as EV


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['inputs', 'cells', 'pairs', 'lambda', 'pretrain', 'fit', 'select', 'evaluate', 'pooled', 'export', 'examples', 'plan', 'verify', 'verify-pooled', 'verify-final', 'budget'])
    ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'); ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default='campaign_fold:0'); ap.add_argument('--arm', default='C', choices=[k for k in ST.ARMS if k != 'B']); ap.add_argument('--device', default='cpu')
    ap.add_argument('--rows', type=int, help='evaluate: bounded seeded subsample of held-out rows (engineering)'); ap.add_argument('--epochs', type=int, help='fit / pretrain: bounded epoch cap (engineering)')
    ap.add_argument('--stop-after-batches', type=int, help='fit / pretrain: stop after this many batches (resumable)'); ap.add_argument('--limit', type=int, help='cells: bounded row prefix (engineering)')
    ap.add_argument('--export-name', help='export / examples: folder name under --out/export'); ap.add_argument('--lane', help='plan / verify: lane of the recipe plan')
    ap.add_argument('--bounded-ok', action='store_true', help='verify / pooled: accept bounded artefacts (engineering checks only)'); ap.add_argument('--no-cells', action='store_true', help='inputs: do not bind the cell store (engineering of the B arm only)')
    ap.add_argument('--deadline-unix', type=float, help='stop at a checkpoint (fit) or before a new evaluation part once this time passes (exit 3)'); ap.add_argument('--hours', type=float, help='budget: deadline hours (first call only)')
    ap.add_argument('--mark', action='store_true', help='verify-final: write final.done after the final bundle verifies (without the marker), never once the persisted deadline (or --deadline-unix) has passed (exit 3)'); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(); out = __import__('pathlib').Path(a.out); cfg, rsha = ST.load_recipe(a.recipe)
    if a.stage == 'plan':
        for kind, g, st, args in RL.plan_lines(cfg, a.lane): print(kind, g, st, *args)
        return 0
    if a.stage == 'budget':
        from biel_field_sc import release as SCR
        print(json.dumps(SCR.budget(out, a.hours))); return 0
    log = logger('jf'); deterministic(cfg['field']['seed']); torch.set_num_threads(int(os.environ['OMP_NUM_THREADS'])); EV.DEADLINE_UNIX = a.deadline_unix
    if a.stage == 'verify':
        r = RL.verify(cfg, out, a.lane, production=not a.bounded_ok); save_json(out / 'logs' / f'verify_{a.lane}.json', r)
        log(f"verify lane {a.lane}: {'OK' if r['ok'] else 'FAILED'}; missing required: {len(r['missing_required'])}")
        for m in r['missing_required']: log(f'  missing: {m}')
        return 0 if r['ok'] else 1
    if a.stage == 'verify-pooled':
        ok, info = RL.verify_pooled(cfg, out, production=not a.bounded_ok, rsha=rsha); log(f'verify pooled: {"OK" if ok else "FAILED"}: {info}'); return 0 if ok else 1
    if a.stage == 'verify-final':
        def expired():   # the one persisted budget (budget.json) and the deadline the driver passed: the earlier of the two decides
            import time
            from biel_field_sc import release as SCR
            try: dl = float(SCR.budget(out, None)['deadline_unix'])
            except Exception as e: return f'budget unreadable: {e}'
            if a.deadline_unix is not None: dl = min(dl, float(a.deadline_unix))
            return f'the persisted deadline passed ({dl:.0f} <= {time.time():.0f})' if time.time() >= dl else None
        if a.mark:
            why = expired()
            if why: log(f'verify final bundle: NOT MARKED: {why}; the final bundle stays incomplete (finalisation resumes after an explicit extension)'); return 3
        ok, info = RL.verify_final(cfg, out, rsha, production=not a.bounded_ok, check_marker=not a.mark)
        if ok and a.mark:
            why = expired()
            if why: log(f'verify final bundle: NOT MARKED: {why}; verified but crossed the deadline during verification'); return 3
            RL.write_final_marker(out); ok, info = RL.verify_final(cfg, out, rsha, production=not a.bounded_ok, check_marker=True)
            why = expired()
            if why:
                RL.final_marker_path(out).unlink(missing_ok=True)
                log(f'verify final bundle: deadline crossed in final verification: {why}'); return 3
        log(f'verify final bundle: {"OK" if ok else "FAILED"}: {info}'); return 0 if ok else 1
    try:
        if a.stage == 'inputs': return ST.inputs_stage(cfg, rsha, out, log, require_cells=not a.no_cells)
        if a.stage == 'cells': return ST.cells_stage(cfg, rsha, out, log, a.limit, a.workers)
        if a.stage == 'pairs': return ST.pairs_stage(cfg, rsha, a.protocol, out, log)
        if a.stage == 'lambda': return ST.lambda_stage(cfg, rsha, a.protocol, out, log, a.device)
        if a.stage == 'pretrain': return ST.pretrain_stage(cfg, rsha, a.protocol, out, log, a.device, a.stop_after_batches, a.epochs, a.deadline_unix)
        if a.stage == 'fit': return ST.fit_stage(cfg, rsha, a.protocol, a.arm, out, log, a.device, a.stop_after_batches, a.epochs, a.deadline_unix)
        if a.stage == 'select': return ST.select_stage(cfg, rsha, a.protocol, out, log, a.device)
        if a.stage == 'evaluate': return EV.evaluate_stage(cfg, rsha, a.protocol, out, log, a.device, a.rows)
        if a.stage == 'pooled': return RL.pooled_stage(cfg, rsha, out, log, production=not a.bounded_ok)
        if a.stage == 'export':
            from biel_field_jf import query as QY
            return QY.export_stage(cfg, rsha, a.protocol, out, log, a.export_name, a.device)
        if a.stage == 'examples':
            from biel_field_jf import query as QY
            return QY.examples_stage(cfg, out, log, a.export_name)
    except EV.DeadlineReached as e: log(f'DEADLINE: {e}'); return 3


if __name__ == '__main__':
    sys.exit(main())
