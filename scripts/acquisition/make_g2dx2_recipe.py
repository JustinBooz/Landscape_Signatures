#!/usr/bin/env python3
"""Write the preflight-only G2-DX2 base recipe (a31; Codex a30 review). Metadata only: no pixel, no request, nothing registered.

Pins:
  * the executed G2-D2 run: its record frozen in generations/a30 and its execution recipe; through them, the reviewed key table;
  * the development allocation `dev_g2d2_46380e7d…`: its identity, full-entry digest and the register state after a30;
  * the accepted a14 closure, the m6 / d3 / images-ledger pins and the exposure-history state, all as the executed G2-DX used them, plus the
    history's current state;
  * the executed G2-DX (a25 frozen record and execution recipe): the pooled diagnostic only;
  * unchanged from the executed G2-DX recipe: the reading-selection rules and thresholds, the pair distances, the link radius, the workers and
    the cost basis;
  * the current feature binding, which must equal the executed G2-DX binding;
  * new: the recorded-tilt strata (secondary), the per-attempt resource caps and the attempt cap.
`expected` is the membership computed by the stage's own context (check=False), so the stage reproduces it.

  make_g2dx2_recipe.py --out acquisition_recipe_a31_g2dx2.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA, g2_dev2 as M

W, B = CO.WORK, CO.BULK
ALLOCATION = 'dev_g2d2_46380e7d3f7c3727'
STRATA_DEG = [1.0, 1.5, 2.0, 3.0]
CAPS = dict(cpu_seconds=3600.0, wall_seconds=1800.0, storage_bytes=512 * 2 ** 20, max_attempts=3,
            basis='the executed G2-DX (686 views, 595 pairs) took 77.7 CPU s and 1.07 GiB peak RSS; these caps are about 40x that per attempt, and finite in total')


def pin_record(gen, rel, record, stage):
    g = W / 'generations' / gen; return dict(generation=str(g), manifest_sha256=CO.sha(g / 'source_manifest.json'), frozen_record=rel, record=str(record), stage=stage)


def pin_file(p): p = Path(p).resolve(); return dict(path=str(p), sha256=CO.sha(p))


def make(out):
    out = Path(out)
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    x25 = CO.load_json(W / 'acquisition_recipe_a25_g2dx_execution.json'); g25 = x25['g2dx']; e30 = CO.load_json(W / 'acquisition_recipe_a30_g2d2_execution.json'); acfg = e30['g2']['allocation']
    reg = dict(root=acfg['root'], anchors=acfg['anchors'], expected=dict(events=0, head=EX.GENESIS)); st, s, ents = DA.peek(reg); reg['expected'] = s
    hit = [e for e in ents if e['name'] == ALLOCATION]
    if st != 'present' or len(hit) != 1: raise SystemExit('refused: the development allocation is not registered exactly once')
    h = copy.deepcopy(x25['exposure_history']); H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); h['expected'] = H.state()
    finally: H.__exit__()
    g = dict(stage='preflight', pixels_released=False,
             g2d2=dict(run=pin_record('a30', 'outputs/g2d2_refresh/g2d2_refresh.json', B / 'a30_g2d2/g2d2_refresh/g2d2_refresh.json', 'g2d2_refresh'), execution_recipe=pin_file(W / 'acquisition_recipe_a30_g2d2_execution.json')),
             allocation=dict(register=reg, name=ALLOCATION, identity=hit[0]['identity'], full_digest=DA.full_digest(hit[0])), prep_a14=g25['prep_a14'], images_ledger=g25['images_ledger'],
             prior_g2dx=dict(run=pin_record('a25', 'outputs/g2dx/g2dx.json', B / 'a25_g2dx/g2dx/g2dx.json', 'g2dx'), recipe=pin_file(W / 'acquisition_recipe_a25_g2dx_execution.json')),
             **{k: g25[k] for k in ('pair_min_m', 'pair_max_m', 'exposure_link_radius_m', 'workers', 'match_workers', 'match_chunk', 'lock_timeout_s', 'te_selection', 'ta_selection')},
             tilt_strata_deg=STRATA_DEG, feature_binding_sha256=None,
             resources=dict(bulk_root=g25['resources']['bulk_root'], min_free_gib=150, forecast_bytes=g25['resources']['forecast_bytes'], ram_gate=g25['resources']['ram_gate'], cost=g25['resources']['cost'], caps=CAPS), expected=None)
    r = dict(schema='a31-g2dx2-recipe-v1', revision='a31', written=CO.now(), m6=x25['m6'], d3=x25['d3'], exposure_history=h, g2dx2=g,
             statement=('G2-DX2: the development diagnostic on the historical stored producer crops of the 375 G2-D2 captures (100 whole development groups). The fresh panel is the decision '
                        '(reading-selection-v2, unchanged); the tilt strata and the pooled panel are secondary. Development only: no face is qualified; not held-out validation; not a verified independent campaign'))
    from encounter_data import camera as CM
    b = CM.feature_binding()['sha256']; f25 = CO.load_json(B / 'a25_g2dx/g2dx/features_manifest.json')['binding']['sha256']
    if b != f25: raise SystemExit(f'refused: the current feature binding {b[:12]} differs from the executed G2-DX binding {f25[:12]}')
    g['feature_binding_sha256'] = b; ctx = M.context(r, check=False); g['expected'] = ctx['summary']
    CO.save_json(out, r); return out, CO.sha(out), ctx['summary']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); print(*make(W / a.out if not Path(a.out).is_absolute() else a.out))


if __name__ == '__main__': main()
