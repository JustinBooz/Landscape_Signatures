#!/usr/bin/env python3
"""Write the prep_a27 recipe (a27; Codex a26 review A26-P1). Metadata and existing results only: no pixel, request, GPU or registration.
Pins, every one stored as a resolved absolute path (a24 finding):
  - the a19 preparation recipe (every a19 input is re-authenticated through it);
  - the frozen a25 copies of the a19 preparation, G2-D run and G2-DX run records;
  - the a25 G2-DX execution recipe;
  - the CURRENT exposure history state.
The parameters are predeclared here, before the stage runs: bootstrap seed and sizes, recorded-tilt strata, predictive draws, TA target, and the
G2-D2 extension buffer.

  make_prep_a27_recipe.py --out acquisition_recipe_a27_prep.json [--history-events N --history-head H]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK
A25 = (W / 'generations/a25', 'd1a5784c2dc7bd9c2cc56b359253ebe1106b127a4210482597eee022c6ebd402')
PARAMS = dict(seed=20261029, bootstrap_resamples=2000, bootstrap_size_multipliers=[1, 2, 4, 8], tilt_strata_deg=[0.5, 1.0, 1.5, 2.0, 3.0], min_stratum_groups=5,
              predictive_draws=20000, extension_buffer_groups=100, plan_step_groups=25, certify_target_probability=0.8)


def pin(p): p = Path(p).resolve(); return dict(path=str(p), sha256=CO.sha(p))


def record(rel, live, stage): return dict(generation=str(A25[0]), manifest_sha256=A25[1], frozen_record=rel, record=str(Path(live).resolve()), stage=stage)


def make(out, history=None):
    out = Path(out)
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    if CO.sha(A25[0] / 'source_manifest.json') != A25[1]: raise SystemExit('refused: the a25 generation manifest differs from its pin')
    base = CO.load_json(W / 'acquisition_recipe_a19_prep.json'); h = dict(base['exposure_history'])
    if history is None:
        H = EX.History(h['root'], h['anchors']); H.__enter__()
        try: H.load(); history = H.state()
        finally: H.__exit__()
    h['expected'] = dict(events=int(history['events']), head=history['head'])
    r = dict(schema='acquisition-recipe-v1', revision='a27', written=CO.now(), review=pin(W / 'reviews/a26/review.md'), m6=base['m6'], d3=base['d3'], exposure_history=h,
             prep27=dict(base19=pin(W / 'acquisition_recipe_a19_prep.json'), g2dx_recipe=pin(W / 'acquisition_recipe_a25_g2dx_execution.json'),
                         records=dict(prep_a19=record('outputs/prep_a19/prep_a19.json', B / 'a19/prep_a19/prep_a19.json', 'prep_a19'), g2dx=record('outputs/g2dx/g2dx.json', B / 'a25_g2dx/g2dx/g2dx.json', 'g2dx'),
                                      g2_refresh=record('outputs/g2_refresh/g2_refresh.json', B / 'a21_g2d/g2_refresh/g2_refresh.json', 'g2_refresh')),
                         params=PARAMS),
             statement='prep_a27: G2-V sizing under uncertainty (the frozen G2-V rule re-evaluated unchanged and kept FAILED), fresh development inventory, proposed G2-D2 metadata tranche; existing records only; no pixel, request, GPU or registration')
    CO.save_json(out, r); return out, CO.sha(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--history-events', type=int); ap.add_argument('--history-head'); a = ap.parse_args()
    print(*make(a.out, dict(events=a.history_events, head=a.history_head) if a.history_events is not None else None))
