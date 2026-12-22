#!/usr/bin/env python
"""Biel field engineering commands (handoff 2026-10-14; extended 2026-10-16). Stages with independent entry points and bound, resumable receipts:
    inventory | cache | certify | benchmark | fit | evaluate | export | reproduce          (2026-10-14)
    codes | diagnose | readout-fit | readout-evaluate | readout-reproduce | readout-export  (2026-10-16: fixed-code read-outs)
Every stage writes under v2_data/biel_field_engineering_20261014/ (or --out). No stage reads the sealed outer test. `fit` is the
runnable production command but this handoff never launches it beyond a bounded engineering cohort (--max-train-rows / --epochs)."""
import argparse, os, sys, time
from pathlib import Path
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(k, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.common import OUT, save_json, load_json, logger, code_hashes, Receipt, now
from biel_field import frozen as FZ


def deps(extra=None):
    d = dict(seal=FZ.seal(), code=code_hashes()); d.update(extra or {}); return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['inventory', 'cache', 'certify', 'benchmark', 'fit', 'evaluate', 'export', 'reproduce', 'codes', 'diagnose', 'readout-fit', 'readout-evaluate', 'readout-reproduce', 'readout-export'])
    ap.add_argument('--out', default=str(OUT)); ap.add_argument('--recipe', default='/home/jubooz/landscape_signatures/config/biel_field_recipe_20261014.json')
    ap.add_argument('--run', help='fit / evaluation folder name under --out (default from the recipe name and variant)'); ap.add_argument('--variant', default='joint', help='joint | geo_detached | no_geography | no_language | frozen_v3_heads')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--epochs', type=int); ap.add_argument('--max-train-rows', type=int); ap.add_argument('--val-limit', type=int); ap.add_argument('--stop-after-batches', type=int)
    ap.add_argument('--checkpoint-seconds', type=int, default=300); ap.add_argument('--rows', type=int, help='evaluate / benchmark: validation rows to use (bounded engineering cohort)')
    ap.add_argument('--train-rows', type=int, help='evaluate: training rows for the location-baseline bank'); ap.add_argument('--batches', type=int, default=60, help='benchmark batches')
    ap.add_argument('--force', action='store_true', help='ignore a matching complete receipt')
    ap.add_argument('--territory-fold', type=int, help='development fit on the bound territory folds: hold out this fold (stop-rule set), train on the rest'); ap.add_argument('--capture-fold', type=int, help='development fit on the bound capture folds'); ap.add_argument('--region-fold', type=int, help='development fit holding out one connected footprint quadrant (0 SW, 1 NW, 2 SE, 3 NE)'); ap.add_argument('--benchmark-seed', type=int, default=0, help='benchmark: offset of the row permutation seed (disjoint rows for concurrent benchmarks)'); ap.add_argument('--fold-stop-share', type=float, help='development fit: withhold this capture-grouped share of the KEPT rows as the stop set and exclude the held fold from fitting and stopping (independent roles)')
    # engineering generation 2026-10-16: codes cache, diagnostics, read-out heads on fixed codes
    ap.add_argument('--campaign', default='/home/jubooz/landscape_signatures/v2_data/biel_field_campaign_20261015', help='codes / readout: the completed campaign root (models, development folds, inventory)')
    ap.add_argument('--name', help='codes / diagnose: cache name under --out/cache (default: the run name, _bounded when rows are limited)'); ap.add_argument('--val-rows', type=int, help='codes: bounded validation rows (seeded)'); ap.add_argument('--chunk-rows', type=int, default=2048)
    ap.add_argument('--estimate-only', action='store_true', help='codes: build the first chunk, write the size / read-cost estimate, stop'); ap.add_argument('--max-chunks', type=int); ap.add_argument('--seed', type=int, default=20261016); ap.add_argument('--sample-rows', type=int, default=2000, help='diagnose: sampled rows for bounded pair statistics')
    ap.add_argument('--cache', help='readout-fit: cache name'); ap.add_argument('--protocol', default='readout_only', help='readout_only | capture_fold:<k> | territory_fold:<k> | region_fold:<k>'); ap.add_argument('--heads', default='incumbent_k8_ambient,decoded_k8,unconditional_k8_decoded,single_decoded', help='comma-separated registry names')
    ap.add_argument('--registry', default='/home/jubooz/landscape_signatures/config/biel_field_readout_registry_20261016.json'); ap.add_argument('--out-name', help='readout-*: folder name under --out/readout'); ap.add_argument('--stop-share', type=float, default=0.1, help='share of training-side captures withheld for stopping')
    ap.add_argument('--pairs', type=int, default=256, help='supported co-occurrence pairs (training side)'); ap.add_argument('--pair-min-count', type=int, default=20); ap.add_argument('--bank-rows', type=int, help='readout-evaluate: bounded bank (training side)'); ap.add_argument('--samples', type=int, default=32)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = logger('field'); t0 = time.time()
    if a.stage in ('codes', 'diagnose', 'readout-fit', 'readout-evaluate', 'readout-reproduce', 'readout-export'):
        from biel_field import stages_20261016 as S16
        return dict(codes=S16.cache_stage16, diagnose=S16.diagnose_stage)[a.stage](a, out, log) if a.stage in ('codes', 'diagnose') else getattr(S16, a.stage.replace('-', '_') + '_stage')(a, out, log)
    if a.stage == 'inventory':
        from biel_field import contract as CT
        rc = Receipt(out, 'inventory'); d = deps()
        if rc.complete(d) and not a.force: log('inventory complete (receipt matches)'); return 0
        T, tr, va, identity, part = FZ.load_data(log); d['identity'] = identity
        rec = CT.inventory(T, tr, va, identity, part, out, log); rc.write(d, seconds=time.time() - t0, rows=rec['rows']); return 0
    if a.stage == 'cache':
        from biel_field import train as TRN
        return TRN.cache_stage(a, out, log)
    if a.stage == 'certify':
        from biel_field import train as TRN
        return TRN.certify_stage(a, out, log)
    if a.stage == 'benchmark':
        from biel_field import train as TRN
        return TRN.benchmark_stage(a, out, log)
    if a.stage == 'fit':
        from biel_field import train as TRN
        return TRN.fit_stage(a, out, log)
    if a.stage == 'evaluate':
        from biel_field import evaluate as EV
        return EV.evaluate_stage(a, out, log)
    if a.stage == 'reproduce':
        from biel_field import evaluate as EV
        return EV.reproduce_stage(a, out, log)
    if a.stage == 'export':
        from biel_field import export as EX
        return EX.export_stage(a, out, log)


if __name__ == '__main__':
    sys.exit(main())
