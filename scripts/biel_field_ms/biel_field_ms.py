#!/usr/bin/env python
"""Biel observed-territory multiscale field (engineering generation 2026-10-18). Stages with independent entry points, bound, resumable:
    inputs | ladder | atoms | fit | evaluate | export | examples
Recipe: config/biel_field_ms_recipe_20261018.json (registered in v2/biel_field_multiscale_recipe_20261018.md). Outputs under
v2_data/biel_field_multiscale_20261018/ (or --out). The outer test is never read (the caches hold only frozen train / validation rows).
Bounded options (--rows, --epochs, --stop-after-batches) make engineering cohorts; their outputs are labelled bounded."""
import argparse, json, os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(k, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np, torch
from biel_field_ms.common import OUT, logger, deterministic, load_json, save_json, now
from biel_field_ms import stages as ST


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['inputs', 'ladder', 'atoms', 'fit', 'evaluate', 'export', 'examples'])
    ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_ms_recipe_20261018.json'); ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--protocol', default='capture_fold:0'); ap.add_argument('--variant', default='multires', choices=list(ST.VARIANTS)); ap.add_argument('--device', default='cpu')
    ap.add_argument('--rows', type=int, help='evaluate: bounded seeded subsample of scored rows (engineering cohort)'); ap.add_argument('--epochs', type=int, help='fit: bounded epoch cap (engineering)')
    ap.add_argument('--stop-after-batches', type=int, help='fit: stop after this many batches (resumable; exact-resume check)'); ap.add_argument('--export-name', help='export: folder name under --out/export')
    a = ap.parse_args(); out = __import__('pathlib').Path(a.out); cfg, rsha = ST.load_recipe(a.recipe); log = logger('ms'); deterministic(cfg['protocol']['seed'])
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    if a.stage == 'inputs': return ST.inputs_stage(cfg, out, log)
    if a.stage == 'ladder': return ST.ladder_stage(cfg, out, log, a.device)
    if a.stage == 'atoms': return ST.atoms_stage(cfg, rsha, a.protocol, out, log, a.device)
    if a.stage == 'fit': return ST.fit_stage(cfg, rsha, a.protocol, a.variant, out, log, a.device, a.stop_after_batches, a.epochs)
    if a.stage == 'evaluate': return ST.evaluate_stage(cfg, rsha, a.protocol, out, log, a.device, a.rows)
    if a.stage == 'export': return ST.export_stage(cfg, rsha, a.protocol, a.variant, out, log, a.export_name)
    if a.stage == 'examples': return ST.examples_stage(cfg, out, log, a.export_name)


if __name__ == '__main__':
    sys.exit(main())
